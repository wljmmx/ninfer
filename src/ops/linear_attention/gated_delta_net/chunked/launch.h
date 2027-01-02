#pragma once

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/numeric/math.h"
#include "ops/linear_attention/gated_delta_net/common.h"

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail::gated_delta_net::chunked {

// Ledger 182: the chunk width is a TEMPLATE parameter, not a global constant.
//
// The recurrence is a serial scan over chunks, so the width sets the chain length: 4050 tokens at 16
// is 254 dependent steps, at 32 it is 127. Strata's gdn_chunk uses CH=64 for the same reason, and its
// per-chunk Gram/solve matrices are 64x64 (16 mma tiles) against our 16x16 (one). The old shape pinned
// the width with `static_assert(kChunkSize == 16)`, which is why every experiment had to rewrite the
// kernels; the width now flows through QkChunk/ControlChunk/square_index/workspace and the two
// kernels, so 16 / 32 / 64 are a choice at launch time.
//
// 16 stays the default so the shipped numerics are untouched until an A/B says otherwise; NINFER_GDN_CHUNK
// selects another width. The shared-memory budget is what caps it on sm_89: 2 x (CH*256 half + CH*CH
// floats) double-buffered is 49 KB at CH=32 and about 130 KB at CH=64, so 64 needs the ControlChunk out
// of the double buffer first.
inline constexpr int kMinTokens = 16;
inline constexpr float kNormEps = 1.0e-6F;

struct Arguments {
    const __nv_bfloat16 *q, *k, *v;
    const float *g, *beta, *state_in;
    float* state_out;
    __nv_bfloat16* out;
    int qk_heads, value_heads, tokens;
    // Batch form: the tensors above address a [.., W, B] rectangle batch-major (row b's token t
    // at flat column b*W + t), `tokens` is every row's dense width, and `valid_columns` gives the
    // live prefix of each row. The single-lane callers pass width == tokens, batch == 1, a null
    // mask and zero state stride, for which every row offset below is zero - that is what keeps a
    // batched launch bit-identical, per row, to the single-lane launch of the same data.
    int width;
    int batch;
    const std::int32_t* valid_columns;
    const std::int32_t* source_state_slots;
    const std::int32_t* destination_state_slots;
    std::int64_t state_slot_stride;
    float scale;
};

// Q/K are independent of value-head gates. One packet is shared by the entire Q/K group.
template <int CH>
struct alignas(256) QkChunk {
    __nv_bfloat16 q[CH * kStateDim];
    __nv_bfloat16 k[CH * kStateDim];
};

// Ledger 220: a chunk solve is a block lower-triangular system with 16-row diagonal blocks, so every
// width uses the same representation and the same MMA:
//   X_i = S_i (R_i - sum_{j<i} L_ij X_j),   S_i = (I + L_ii)^-1 diag(beta_i)
// Folding the coupling into C_ij = -S_i L_ij keeps the recurrence at 1 + i products per block:
//   X_i = S_i R_i + sum_{j<i} C_ij X_j
// CH=16 has one block and no cross band, CH=32 has two blocks and one, CH=64 four blocks and six.
template <int CH>
struct SolvePlanes {
    static constexpr int kBlocks = CH / 16;
    static constexpr int kPairs  = kBlocks > 1 ? kBlocks * (kBlocks - 1) / 2 : 1;
    __host__ __device__ static constexpr int kPairIndex(int i, int j) { return i * (i - 1) / 2 + j; }
    float diag[kBlocks][16 * 16];
    float cross[kPairs][16 * 16];
};

template <int CH>
struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i.
    float mqk[CH * CH];
    float prefix[CH]; // exp(G_i)
    float suffix[CH]; // exp(G_last-G_i)
    std::uint32_t padding[32];
    // Last, so the whole solve representation follows the part every arm reads.
    SolvePlanes<CH> solve;
};

template <int CH>
__host__ __device__ inline int chunk_count(int tokens) {
    return div_up(tokens, CH);
}

// LD/ST swizzle for a 128-wide BF16 row. The XOR operand is confined to the row's own 16-row
// period: `row * 8` reaches 128 at row 16, which pushed the address past the end of the row, so a
// 32-row chunk aliased rows 16..31 onto 17..32 and spilled the last one into the next array. For
// 16-row chunks `row & 15` is the identity, so the original layout is untouched.
__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ ((row & 15) * 8));
}

// Resolve one row's view of the batched arguments: rebased input/output pointers into row `row`'s
// slice of the [.., width, batch] rectangle, that row's live token count, and (when the call uses
// a state pool) the row's source/destination state slots. The single-lane callers pass batch=1
// with dense width and zero state stride, for which every offset is zero and the resolved view IS
// the call's arguments - that identity is what makes the batched launch bit-identical, per row,
// to a single-lane launch of the same data.
__host__ __device__ inline Arguments resolve_row_arguments(const Arguments& args, int row) {
    Arguments local      = args;
    const std::int64_t column_base = static_cast<std::int64_t>(row) * args.width;
    local.q    = args.q + column_base * args.qk_heads * kStateDim;
    local.k    = args.k + column_base * args.qk_heads * kStateDim;
    local.v    = args.v + column_base * args.value_heads * kStateDim;
    local.g    = args.g + column_base * args.value_heads;
    local.beta = args.beta + column_base * args.value_heads;
    local.out  = args.out + column_base * args.value_heads * kStateDim;
    if (args.state_slot_stride != 0) {
        local.state_in = args.state_in +
                         static_cast<std::int64_t>(args.source_state_slots[row]) *
                             args.state_slot_stride;
        local.state_out = args.state_out +
                          static_cast<std::int64_t>(args.destination_state_slots[row]) *
                              args.state_slot_stride;
    }
    local.tokens = args.valid_columns != nullptr ? args.valid_columns[row] : args.tokens;
    return local;
}

// The XOR group count follows CH: 16 keeps the original (& 3), 32 uses & 7. XOR only touches bits
// 2..4 of a value below 32, so the result stays inside the row.
template <int CH>
__host__ __device__ constexpr int square_index(int row, int col) {
    return row * CH + (col ^ (((row >> 1) & (CH / 4 - 1)) * 4));
}

// Opt-in dynamic shared memory per block on the current device. sm_89 exposes 101376 B and
// sm_80+ at least that; Turing (sm_75, the rtx2080ti target) exposes 64 KB (65536). The CH=32
// recurrence arm needs ~97 KB at DV=64, so it only fits on sm_80+; the CH=16 arm fits a DV=64
// stripe (64000 B).
inline int device_optin_shared_bytes() {
    static const int ceiling = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 101376;
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
                cudaSuccess ||
            optin <= 0)
            return 101376;
        return optin;
    }();
    return ceiling;
}

// Which width this launch uses. 16 is the shipped default; the environment override exists so the
// arms can be compared on one binary.
// Ledger 220: 16 / 32 / 64 are all implemented. 128 is not: its qk stage alone is 64 KB and its mqk
// matrix another 64 KB, so no arrangement fits sm_89's 101376 B.
inline int choose_chunk(int tokens) {
    // The CH=32/64 arms assume sm_89's 101376 B opt-in shared memory. On a device that exposes
    // less (Turing sm_75: 64 KB) only the CH=16 arm fits, so it becomes the pick there.
    const bool wide_ok = device_optin_shared_bytes() >= 101376;
    if (const char* v = std::getenv("NINFER_GDN_CHUNK")) {
        const int c = std::atoi(v);
        if (c == 16 || c == 32 || c == 64) {
            if (c == 16 || wide_ok) { return c; }
        }
    }
    (void)tokens;
    // Ledger 221: 32 is the default. It is bit-exact on the 24-id gate, nan-free at 4K, and its
    // recurrence is 20% faster per layer than 16 (477 vs 595 us); 16 stays selectable for bisecting.
    return wide_ok ? 32 : 16;
}

struct WorkspaceLayout {
    TensorRegion qk;
    TensorRegion control;
    std::size_t total_bytes;
};

namespace detail {
template <int CH>
WorkspaceLayout workspace_layout_impl(int qk_heads, int value_heads, int tokens, int batch) {
    LayoutBuilder builder;
    const int chunks = chunk_count<CH>(tokens);
    WorkspaceLayout layout;
    layout.qk = builder.add_tensor(DType::U8, {int(sizeof(QkChunk<CH>)), chunks, qk_heads, batch},
                                   256, "gdn.qk");
    layout.control = builder.add_tensor(
        DType::U8, {int(sizeof(ControlChunk<CH>)), chunks, value_heads, batch}, 256, "gdn.control");
    layout.total_bytes = builder.finish(256, "GDN chunk workspace");
    return layout;
}
} // namespace detail

inline WorkspaceLayout workspace_layout(int ch, int qk_heads, int value_heads, int tokens,
                                        int batch = 1) {
    if (batch <= 0) {
        throw std::invalid_argument("GDN chunk workspace: batch must be positive");
    }
    if (ch == 32) { return detail::workspace_layout_impl<32>(qk_heads, value_heads, tokens, batch); }
    if (ch == 64) { return detail::workspace_layout_impl<64>(qk_heads, value_heads, tokens, batch); }
    // Anything else resolves to 16, never to a width only half the pipeline knows.
    return detail::workspace_layout_impl<16>(qk_heads, value_heads, tokens, batch);
}

void launch_prepare(int ch, const Arguments& args, char* qk, char* control, bool normalize_qk,
                    cudaStream_t stream);
void launch_recurrence(int ch, const Arguments& args, const char* qk, const char* control,
                       DeviceExecutionView execution);
int value_tile(int value_heads, int multiprocessor_count);

} // namespace ninfer::ops::detail::gated_delta_net::chunked
