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

// Ledger 218: how a chunk's triangular solve is represented. The 16-token arm stores the whole
// (I+L)^-1 diag(beta) and multiplies by it in one MMA. The 32-token arm splits the chunk into two
// 16-row blocks so it can use the same MMA instead of a serial substitution:
//   X1 = S1 R1,   X2 = S2 R2 - (S2 L21) X1
// so it stores the two 16x16 diagonal inverses plus the single cross block. That is 768 floats
// against the 1024 of the full `lower` plus the 1024 the 32x32 inverse would cost.
template <int CH>
struct SolvePlanes {
    float inverse[CH * CH];
};
template <>
struct SolvePlanes<32> {
    float lo[16 * 16];    // (I + L11)^-1 diag(beta_lo)
    float hi[16 * 16];    // (I + L22)^-1 diag(beta_hi)
    float cross[16 * 16]; // -(I + L22)^-1 diag(beta_hi) L21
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

// Which width this launch uses. 16 is the shipped default; the environment override exists so the
// arms can be compared on one binary.
// Ledger 219: only widths that both launchers instantiate are accepted. 64 used to pass this check,
// which sized the workspace for 64-token chunks and then ran the 16-token kernels over it - a silent
// out-of-bounds write (4 MB of packets into a 2 MB region at 4K), the same mismatch class as ledger
// 190 in the opposite direction. 64 does not fit anyway: measured 214528 B as the structure stands,
// and 107.5 KB even as a 4-block solve with a single stage buffer, against sm_89's 101376.
inline int choose_chunk(int tokens) {
    if (const char* v = std::getenv("NINFER_GDN_CHUNK")) {
        const int c = std::atoi(v);
        if (c == 16 || c == 32) { return c; }
    }
    (void)tokens;
    return 16;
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
    // Ledger 219: no CH=64 arm - the launchers do not instantiate it and the stage does not fit in
    // shared memory. Anything else resolves to 16, never to a width only half the pipeline knows.
    return detail::workspace_layout_impl<16>(qk_heads, value_heads, tokens, batch);
}

void launch_prepare(int ch, const Arguments& args, char* qk, char* control, bool normalize_qk,
                    cudaStream_t stream);
void launch_recurrence(int ch, const Arguments& args, const char* qk, const char* control,
                       DeviceExecutionView execution);
int value_tile(int value_heads, int multiprocessor_count);

} // namespace ninfer::ops::detail::gated_delta_net::chunked
