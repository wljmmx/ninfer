// The GGML-encoded routed SwiGLU: the expert banks read in their stored blocks.
//
// Shape of the work, per token: the routes are walked serially (no atomics, no route-order
// dependence), each route's gate/up rows are decoded in place, the SiLU product is rounded to BF16,
// and the down pass accumulates the coefficient-weighted result. The shared expert, when the layer has
// one, appends its own term inside the same CTA.
//
// Two work items serve the gate/up pass. Above `kGroupedFirstTokens` the rows are grouped by expert
// first (a JOB is a run of up to `columns` rows that all address one bank, so a bank's encoded rows
// are read once for the run instead of once per row); below it, and whenever
// `NINFER_MOE_ROW_BLOCK=1`, the item is the single (token, route) pair. Both forms compute every
// output element with the same lane-to-group mapping and the same shuffle tree, so the arithmetic is
// identical and the golden ids do not move.
//
// Numerics: gate/up accumulate in binary32; the product is rounded to BF16 before the down pass, which
// is the operand the native family hands the down matrix too. `out` is BF16 [H, T].
// tests/ops/test_ggml_experts.cu bounds it against a host reference built on core/ggml_dequant.h
// (itself pinned to gguf-py).

#include "ops/moe/ggml/ggml_experts.h"

#include "core/device.h"
#include "ops/common/host/kernel_census.h"
#include "core/ggml_types.h"
#include "ops/linear/ggml/ggml_gemv.cuh"

#include "ops/moe/kernels/cuda/groupwise_int/launch.h"

#include <cuda_bf16.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::ggml {
namespace {

// --- route blocking ---------------------------------------------------------------------------
//
// A layer's routed rows are `tokens * top_k` (token, route) pairs against `experts` banks, and most
// of those pairs share a bank: 1024 columns of 10 routes over 512 banks reads each bank's gate/up
// rows about twenty times. The unit of work here is therefore a JOB - a run of rows that all address
// the same expert, capped at `columns` rows - so a bank's encoded rows are read once for the run.
//
// The grouping is the one the integer expert path already uses (count per expert, prefix scan to
// offsets, index to packed order: `ops/moe/kernels/cuda/groupwise_int/grouping.cu`), and the row cap
// reuses its `GroupedPlan::columns` policy (32 columns below 768, 64 at or above; the same threshold
// list as `routed_swiglu/cuda/q4_q5/shapes/h2560_i640_e512_k10/dispatch.cpp`).
constexpr int kGroupedFirstTokens = 47;  // the integer path's own grouped/decode threshold
constexpr int kGroupedShapeExperts = 512;
constexpr int kGroupedShapeTopK    = 10;

int row_block_from_env() noexcept {
    static const int value = [] {
        const char* v = std::getenv("NINFER_MOE_ROW_BLOCK");
        long t        = (v != nullptr && *v != '\0') ? std::strtol(v, nullptr, 10) : 64;
        if (t < 1) { t = 1; }
        if (t > 256) { t = 256; }
        return int(t);
    }();
    return value;
}

// The grouping kernels are written against one (experts, top_k) shape; anything else keeps the
// per-row item rather than reading past a table.
bool row_block_applies(int top_k, int experts, int tokens) noexcept {
    return row_block_from_env() > 1 && tokens >= kGroupedFirstTokens &&
           experts == kGroupedShapeExperts && top_k == kGroupedShapeTopK;
}

int grouped_tiles(int top_k, int tokens) noexcept {
    const int per_tile = 8 * top_k;
    const int rows     = tokens * top_k;
    return (rows + per_tile - 1) / per_tile;
}

// The grouping tables' size, in ints: ranks, per-tile counts and bases, expert offsets, the inverse
// index, the packed token list and the job list (whose bound is one job a row).
std::size_t grouped_ints(int top_k, int experts, int tokens) noexcept {
    const std::size_t rows  = std::size_t(tokens) * std::size_t(top_k);
    const std::size_t tiles = std::size_t(grouped_tiles(top_k, tokens));
    const std::size_t banks = std::size_t(experts);
    return rows + tiles * banks + tiles * banks + (banks + 1) + rows + rows + rows + rows;
}

std::size_t grouped_bytes(int top_k, int experts, int tokens) noexcept {
    return grouped_ints(top_k, experts, tokens) * sizeof(int) +
           sizeof(moe_cuda::groupwise_int::GroupedInfo);
}

moe_cuda::groupwise_int::GroupedStorage carve_grouped(void* base, int top_k, int experts,
                                                     int tokens) noexcept {
    auto* cursor             = static_cast<int*>(base);
    const std::size_t rows   = std::size_t(tokens) * std::size_t(top_k);
    const std::size_t tiles  = std::size_t(grouped_tiles(top_k, tokens));
    const std::size_t banks  = std::size_t(experts);
    moe_cuda::groupwise_int::GroupedStorage out;
    out.local_ranks = cursor;
    cursor += rows;
    out.tile_counts = cursor, cursor += tiles * banks;
    out.tile_bases  = cursor, cursor += tiles * banks;
    out.offsets     = cursor, cursor += banks + 1;
    out.inverse     = cursor, cursor += rows;
    out.tokens      = cursor, cursor += rows;
    out.job_experts = cursor, cursor += rows;
    out.job_columns = cursor, cursor += rows;
    out.info        = reinterpret_cast<moe_cuda::groupwise_int::GroupedInfo*>(cursor);
    return out;
}

int type_index(QType format) {
    switch (format) {
    case QType::GGML_Q4_K: return 0;
    case QType::GGML_Q5_K: return 1;
    case QType::GGML_Q6_K: return 2;
    case QType::GGML_Q2_0: return 3;
    case QType::GGML_IQ4_NL: return 4;
    case QType::GGML_IQ4_XS: return 5;
    case QType::GGML_IQ2_XXS: return 6;
    case QType::GGML_IQ2_XS: return 7;
    case QType::GGML_IQ2_S: return 8;
    case QType::GGML_IQ3_XXS: return 9;
    case QType::GGML_IQ3_S: return 10;
    default: throw std::invalid_argument("routed swiglu: not a GGML block encoding");
    }
}

// One 32-value group of the same dot the serial path takes, reachable at run time.
__device__ __forceinline__ float dot32_at(int type, const std::uint8_t* block, int group_in_block,
                                          const X32& xw) {
    switch (type) {
    case 0: return dot32<0>(block, group_in_block, xw);
    case 1: return dot32<1>(block, group_in_block, xw);
    case 2: return dot32<2>(block, group_in_block, xw);
    case 3: return dot32<3>(block, group_in_block, xw);
    case 4: return dot32<4>(block, group_in_block, xw);
    case 5: return dot32<5>(block, group_in_block, xw);
    case 6: return dot32<6>(block, group_in_block, xw);
    case 7: return dot32<7>(block, group_in_block, xw);
    case 8: return dot32<8>(block, group_in_block, xw);
    case 9: return dot32<9>(block, group_in_block, xw);
    case 10: return dot32<10>(block, group_in_block, xw);
    }
    return 0.0f;
}

// One row dot cooperatively: the 32 lanes take every 32-value group in turn, so a lane reads a
// contiguous span of the row's block instead of a thread sweeping the whole encoded row serially.
// Every lane returns the same value, so the caller stores from lane 0.
__device__ __forceinline__ float warp_row_dot(int type, const std::uint8_t* row,
                                              const __nv_bfloat16* x, int k, int groups_per_block,
                                              int type_bytes) {
    const int lane   = threadIdx.x & 31;
    const int groups = k / 32;
    float acc        = 0.0f;
    for (int group = lane; group < groups; group += 32) {
        const std::uint8_t* block =
            row + std::size_t(group / groups_per_block) * std::size_t(type_bytes);
        acc += dot32_at(type, block, group % groups_per_block, load_x32(x + std::size_t(group) * 32));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return __shfl_sync(0xffffffffu, acc, 0);
}

// gate and up over one row, on one pass over the activation.
//
// port (sm_89): the pair is two dots of the same row of `x`, so the group loop is shared and the 64
// bytes of activation are read once instead of twice; the two accumulators also give the scheduler a
// second independent chain to issue while the first waits on a weight load, which is the other half
// of the stall this family used to show. Each accumulator still adds its groups in lane order, so
// both values are bit for bit what two separate warp_row_dot calls produced.
__device__ __forceinline__ void warp_row_dot_pair(int type_gate, const std::uint8_t* gate_row,
                                                  int type_up, const std::uint8_t* up_row,
                                                  const __nv_bfloat16* x, int k, int gpb_gate,
                                                  int bytes_gate, int gpb_up, int bytes_up,
                                                  float& gv, float& uv) {
    const int lane   = threadIdx.x & 31;
    const int groups = k / 32;
    float ga         = 0.0f;
    float ua         = 0.0f;
    for (int group = lane; group < groups; group += 32) {
        const int slot = group % gpb_gate;
        const X32 xw   = load_x32(x + std::size_t(group) * 32);
        ga += dot32_at(type_gate,
                       gate_row + std::size_t(group / gpb_gate) * std::size_t(bytes_gate), slot,
                       xw);
        ua += dot32_at(type_up, up_row + std::size_t(group / gpb_up) * std::size_t(bytes_up),
                       group % gpb_up, xw);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ga += __shfl_down_sync(0xffffffffu, ga, o);
        ua += __shfl_down_sync(0xffffffffu, ua, o);
    }
    gv = __shfl_sync(0xffffffffu, ga, 0);
    uv = __shfl_sync(0xffffffffu, ua, 0);
}

__device__ __forceinline__ float row_dot(int type, const std::uint8_t* row,
                                         const __nv_bfloat16* x, int k, int groups_per_block,
                                         int type_bytes) {
    switch (type) {
    case 0: return lane_dot<0>(row, x, k, groups_per_block, type_bytes);
    case 1: return lane_dot<1>(row, x, k, groups_per_block, type_bytes);
    case 2: return lane_dot<2>(row, x, k, groups_per_block, type_bytes);
    case 3: return lane_dot<3>(row, x, k, groups_per_block, type_bytes);
    case 4: return lane_dot<4>(row, x, k, groups_per_block, type_bytes);
    case 5: return lane_dot<5>(row, x, k, groups_per_block, type_bytes);
    case 6: return lane_dot<6>(row, x, k, groups_per_block, type_bytes);
    case 7: return lane_dot<7>(row, x, k, groups_per_block, type_bytes);
    case 8: return lane_dot<8>(row, x, k, groups_per_block, type_bytes);
    case 9: return lane_dot<9>(row, x, k, groups_per_block, type_bytes);
    case 10: return lane_dot<10>(row, x, k, groups_per_block, type_bytes);
    }
    return 0.0f;
}

// The first row of expert `expert` in this bank, on whichever leg serves it.
__device__ __forceinline__ const std::uint8_t* expert_base(const ExpertBank& bank, int expert,
                                                           int64_t& row_bytes_out) {
    row_bytes_out = bank.row_bytes;
    if (bank.host_flags != nullptr && bank.host_flags[expert] != 0) {
        return bank.host_codes + (bank.host_offsets != nullptr
                                      ? bank.host_offsets[expert]
                                      : std::uint64_t(expert) * bank.expert_stride);
    }
    return bank.codes + (bank.offsets != nullptr ? bank.offsets[expert]
                                                 : std::uint64_t(expert) * bank.expert_stride);
}

__device__ __forceinline__ bool participates(ExpertSubsetKind kind, const std::int32_t* mask,
                                             int expert) noexcept {
    switch (kind) {
    case ExpertSubsetKind::All: return true;
    case ExpertSubsetKind::None: return false;
    case ExpertSubsetKind::MaskOnes: return mask[expert] == 1;
    case ExpertSubsetKind::MaskZeros: return mask[expert] == 0;
    }
    return false;
}

// SiLU(g) * u, rounded exactly as the down matrix's operand is rounded on the native family.
__device__ __forceinline__ __nv_bfloat16 swiglu(float g, float u) {
    return __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void routed_swiglu_kernel(const __nv_bfloat16* x, int hidden, int intermediate,
                                     ExpertBanks banks, const std::int32_t* ids,
                                     const float* coefficients, int top_k, int tokens, int experts,
                                     ExpertSubsetKind subset_kind, const std::int32_t* mask,
                                     MoeEpilogue mode, SharedExpert shared, void* out_any,
                                     int out_fp32, float* scratch,
                                     std::size_t scratch_per_token) {
    // The split path's term buffer is FP32 (its Host half writes float), while a resident layer's
    // output is BF16. `out` is typed once here rather than at every store.
    __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
    float* out_f32          = static_cast<float*>(out_any);
    // Scratch layout: top_k * intermediate BF16 products, then top_k coefficients, then (when the
    // layer has a shared expert) intermediate products and one coefficient for it.
    const int slots        = top_k + (shared.gate_up != nullptr ? 1 : 0);
    // One CTA per token, so each token takes its own slice: the CTAs run at the same
    // time, and a shared staging area let them overwrite each other's products.
    __nv_bfloat16* product = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<std::uint8_t*>(scratch) +
        std::size_t(blockIdx.x) * scratch_per_token);
    float* weights = reinterpret_cast<float*>(product + std::size_t(slots) * std::size_t(intermediate));

    const int token         = blockIdx.x;
    const int thread        = threadIdx.x;
    const int threads       = blockDim.x;
    const __nv_bfloat16* xt = x + std::size_t(token) * std::size_t(hidden);

    // One pass over `slots` rows of products: the token's routes, then the shared expert.
    for (int slot = 0; slot < slots; ++slot) {
        __nv_bfloat16* dst = product + std::size_t(slot) * std::size_t(intermediate);
        if (slot == top_k) {
            const float coef      = shared.coefficients->data != nullptr
                                        ? static_cast<const float*>(shared.coefficients->data)[token]
                                        : 0.0f;
            weights[slot]         = coef;
            int64_t gate_row      = 0;
            const std::uint8_t* gu = expert_base(*shared.gate_up, 0, gate_row);
            const std::uint8_t* up = gu + std::uint64_t(intermediate) * std::uint64_t(gate_row);
            for (int i = thread; i < intermediate; i += threads) {
                const float g = row_dot(shared.gate_up->type,
                                        gu + std::size_t(i) * std::size_t(gate_row), xt, hidden,
                                        shared.gate_up->groups_per_block, shared.gate_up->type_bytes);
                const float u = row_dot(shared.gate_up->type,
                                        up + std::size_t(i) * std::size_t(gate_row), xt, hidden,
                                        shared.gate_up->groups_per_block, shared.gate_up->type_bytes);
                dst[i]        = swiglu(g, u);
            }
            __syncthreads();
            continue;
        }
        const int expert   = ids[token * top_k + slot];
        const float coef   = coefficients[token * top_k + slot];
        weights[slot]      = coef;
        const bool valid   = expert >= 0 && expert < experts &&
                           participates(subset_kind, mask, expert);
        for (int i = thread; i < intermediate; i += threads) {
            if (!valid) {
                dst[i] = __float2bfloat16(0.0f);
                continue;
            }
            int64_t gate_row      = 0;
            int64_t up_row        = 0;
            const std::uint8_t* g = expert_base(banks.gate, expert, gate_row);
            const std::uint8_t* u = expert_base(banks.up, expert, up_row);
            const float gv = row_dot(banks.gate.type, g + std::size_t(i) * std::size_t(gate_row), xt,
                                     hidden, banks.gate.groups_per_block, banks.gate.type_bytes);
            const float uv = row_dot(banks.up.type, u + std::size_t(i) * std::size_t(up_row), xt,
                                     hidden, banks.up.groups_per_block, banks.up.type_bytes);
            dst[i]         = swiglu(gv, uv);
        }
        __syncthreads();
    }

    for (int d = thread; d < hidden; d += threads) {
        float acc = 0.0f;
        for (int slot = 0; slot < slots; ++slot) {
            const __nv_bfloat16* src = product + std::size_t(slot) * std::size_t(intermediate);
            if (slot == top_k) {
                int64_t down_row      = 0;
                const std::uint8_t* r = expert_base(*shared.down, 0, down_row);
                acc += weights[slot] * row_dot(shared.down->type,
                                               r + std::size_t(d) * std::size_t(down_row), src,
                                               intermediate, shared.down->groups_per_block,
                                               shared.down->type_bytes);
                continue;
            }
            const int expert = ids[token * top_k + slot];
            if (expert < 0 || expert >= experts ||
                !participates(subset_kind, mask, expert)) {
                continue;
            }
            int64_t down_row      = 0;
            const std::uint8_t* r = expert_base(banks.down, expert, down_row);
            acc += weights[slot] * row_dot(banks.down.type,
                                           r + std::size_t(d) * std::size_t(down_row), src,
                                           intermediate, banks.down.groups_per_block,
                                           banks.down.type_bytes);
        }
        const std::size_t index = std::size_t(token) * std::size_t(hidden) + d;
        const bool add          = mode == MoeEpilogue::AddResidual;
        if (out_fp32) {
            out_f32[index] = add ? out_f32[index] + acc : acc;
        } else {
            out_bf16[index] = add ? __float2bfloat16(__bfloat162float(out_bf16[index]) + acc)
                                  : __float2bfloat16(acc);
        }
    }
}


// The routed pass split across CTAs. `blockIdx.x` takes a slice of `blockDim.x` rows, `blockIdx.y`
// is (token*top_k) for gate/up and token for down, and inside a slice each warp owns one row so the
// k axis is read by 32 lanes of contiguous bytes. One thread still accumulates one output element in
// the same serial order over k, so the arithmetic is the fused kernel's; what changes is that a
// token's rows now spread over many SMs and each row is read coalesced. The split works for a single
// decode step, a full prefill, or a continuous-batching slice without asking which.
__global__ void routed_swiglu_gate_up_kernel(const __nv_bfloat16* x, int hidden, int intermediate,
                                             ExpertBanks banks, const std::int32_t* ids,
                                             int top_k, int experts, ExpertSubsetKind subset_kind,
                                             const std::int32_t* mask, __nv_bfloat16* products,
                                             int tile) {
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int expert = ids[route];
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int begin = blockIdx.x * tile;
    const int end   = min(begin + tile, intermediate);
    __nv_bfloat16* dst = products + std::size_t(route) * std::size_t(intermediate);
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    const __nv_bfloat16* xt = x + std::size_t(token) * std::size_t(hidden);
    // port (sm_89): the shared-memory copy of the activation row is gone. It was measured as neutral
    // when the group was read one value at a time, and with the 64-byte group load it would make every
    // lane's first word land on the same bank group (64-byte lane stride), which is a worse stall than
    // the read it saves. The pair dot below already turns the row's two uses into one read.
    int64_t gate_row        = 0;
    int64_t up_row          = 0;
    const std::uint8_t* g   = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* u   = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    for (int i = begin + warp; i < end; i += warps) {
        float gv = 0.0f;
        float uv = 0.0f;
        if (valid) {
            warp_row_dot_pair(banks.gate.type, g + std::size_t(i) * std::size_t(gate_row),
                              banks.up.type, u + std::size_t(i) * std::size_t(up_row), xt, hidden,
                              banks.gate.groups_per_block, banks.gate.type_bytes,
                              banks.up.groups_per_block, banks.up.type_bytes, gv, uv);
        }
        if (lane == 0) {
            dst[i] = valid ? swiglu(gv, uv) : __float2bfloat16(0.0f);
        }
    }
}


// The same gate/up tile, with the ROW as the unit of work instead of the pair: `blockIdx.y` selects a
// job (a run of rows that all address one expert), and every row of that job is served from one fetch
// of the expert's encoded rows - the pair kernel re-reads them once per row. Rows are packed by
// `grouping.cu`, so `route_tokens[p]` is the token of packed row `p` and a row's product still lands
// at `p`, which is where the down pass looks for it through the same inverse index.
//
// The fetch is a single one because the row is staged: the warp copies the gate and up rows into shared
// memory once, then every row of the job dots against that copy. Reading the same addresses again per
// row would only be a cache argument (and a host-served bank is not cached at all), which is why the
// staging is here and not left to L1.
//
// Numerics: each (row, i) is the same `warp_row_dot_pair` on the same bytes and the same arguments, so
// the lane-to-group mapping and the shuffle tree - and therefore the value - are the pair kernel's.
extern __shared__ std::uint8_t staged_rows[];

__global__ void routed_swiglu_gate_up_grouped_kernel(
    const __nv_bfloat16* x, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
    const std::int32_t* job_experts, const std::int32_t* job_columns,
    const moe_cuda::groupwise_int::GroupedInfo* info, int columns, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, __nv_bfloat16* products, int tile,
    int gate_bytes, int up_bytes) {
    const int job = blockIdx.y;
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int warps  = blockDim.x >> 5;
    const int begin  = blockIdx.x * tile;
    const int end    = min(begin + tile, intermediate);
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; } // a job only exists for an expert the mask names, so this is a guard
    int64_t gate_row       = 0;
    int64_t up_row         = 0;
    const std::uint8_t* g  = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* u  = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    std::uint8_t* stage_g  = staged_rows + std::size_t(warp) * std::size_t(gate_bytes + up_bytes);
    std::uint8_t* stage_u  = stage_g + gate_bytes;
    for (int i = begin + warp; i < end; i += warps) {
        const std::uint8_t* row_g = g + std::size_t(i) * std::size_t(gate_row);
        const std::uint8_t* row_u = u + std::size_t(i) * std::size_t(up_row);
        for (int b = lane; b < gate_bytes; b += 32) { stage_g[b] = row_g[b]; }
        for (int b = lane; b < up_bytes; b += 32) { stage_u[b] = row_u[b]; }
        __syncwarp();
        for (int p = first; p < last; ++p) {
            __nv_bfloat16* dst      = products + std::size_t(p) * std::size_t(intermediate);
            const __nv_bfloat16* xt = x + std::size_t(route_tokens[p]) * std::size_t(hidden);
            float gv = 0.0f;
            float uv = 0.0f;
            warp_row_dot_pair(banks.gate.type, stage_g, banks.up.type, stage_u, xt, hidden,
                              banks.gate.groups_per_block, banks.gate.type_bytes,
                              banks.up.groups_per_block, banks.up.type_bytes, gv, uv);
            if (lane == 0) { dst[i] = swiglu(gv, uv); }
        }
        __syncwarp();
    }
}


// Two weight rows against one activation row: the same two dots `warp_row_dot` would run one after
// the other, with the activation group loaded once and two accumulators giving the scheduler a
// second independent chain. Each accumulator still adds its groups in lane order and runs the same
// shuffle tree, so both values are bit for bit what two separate calls produce. This is the down
// pass's ILP lever: K = 640 is 20 groups over 32 lanes, so one row leaves the warp with a single
// dependent chain (ncu: 8.7 cycles of warp latency per issued instruction, 48.5% warps active).
__device__ __forceinline__ void warp_row_dot_two(int type, const std::uint8_t* row_a,
                                                 const std::uint8_t* row_b,
                                                 const __nv_bfloat16* x, int k, int groups_per_block,
                                                 int type_bytes, float& va, float& vb) {
    const int lane   = threadIdx.x & 31;
    const int groups = k / 32;
    float a          = 0.0f;
    float b          = 0.0f;
    for (int group = lane; group < groups; group += 32) {
        const X32 xw            = load_x32(x + std::size_t(group) * 32);
        const std::size_t block = std::size_t(group / groups_per_block) * std::size_t(type_bytes);
        a += dot32_at(type, row_a + block, group % groups_per_block, xw);
        b += dot32_at(type, row_b + block, group % groups_per_block, xw);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, offset);
        b += __shfl_down_sync(0xffffffffu, b, offset);
    }
    va = __shfl_sync(0xffffffffu, a, 0);
    vb = __shfl_sync(0xffffffffu, b, 0);
}

__global__ void routed_swiglu_down_kernel(const __nv_bfloat16* products, int hidden,
                                          int intermediate, ExpertBanks banks,
                                          const std::int32_t* ids, const float* coefficients,
                                          int top_k, int experts, ExpertSubsetKind subset_kind,
                                          const std::int32_t* mask, MoeEpilogue mode, void* out_any,
                                          int out_fp32, int tile,
                                          const std::int32_t* route_index) {
    const int token = blockIdx.y;
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int begin = blockIdx.x * tile;
    const int end   = min(begin + tile, hidden);
    for (int d = begin + warp; d < end; d += warps) {
        float acc = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = ids[token * top_k + slot];
            if (expert < 0 || expert >= experts || !participates(subset_kind, mask, expert)) {
                continue;
            }
            int64_t down_row      = 0;
            const std::uint8_t* r = expert_base(banks.down, expert, down_row);
            const std::size_t row     = std::size_t(token) * top_k + slot;
            const std::size_t packed  = route_index != nullptr ? std::size_t(route_index[row]) : row;
            const __nv_bfloat16* src  = products + packed * std::size_t(intermediate);
            acc += coefficients[token * top_k + slot] *
                   warp_row_dot(banks.down.type, r + std::size_t(d) * std::size_t(down_row), src,
                                intermediate, banks.down.groups_per_block,
                                banks.down.type_bytes);
        }
        if (lane != 0) { continue; }
        const std::size_t index = std::size_t(token) * std::size_t(hidden) + d;
        const bool add          = mode == MoeEpilogue::AddResidual;
        if (out_fp32) {
            float* out_f32 = static_cast<float*>(out_any);
            out_f32[index] = add ? out_f32[index] + acc : acc;
        } else {
            __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
            out_bf16[index]         = add ? __float2bfloat16(__bfloat162float(out_bf16[index]) + acc)
                                          : __float2bfloat16(acc);
        }
    }
}


// --- the down pass, grouped by expert (ledger 106) ----------------------------------------------
//
// The kernel above is one CTA per token and `top_k` DOTS PER TOKEN: each (token, route) re-reads its
// expert's whole down matrix, so at 3493 columns a layer reads 21.9 GiB of expert bytes where the
// chunk's expert union is 337 MB. The gate/up pass stopped doing that in ledger 101 by making the
// work item a run of rows that all address one expert. The down pass cannot copy that shape
// directly, because its output is not a product but a TERM of the token's slot-ordered sum:
//
//     acc_d = 0; for slot = 0..top_k-1: acc_d += coef[slot] * dot(down[expert_slot][d], product[slot])
//
// and a run of routes that share one expert holds routes from different slots. Adding the terms in
// expert order would rotate that sum - a different rounding, which the golden gate exists to refuse.
// So the grouping keeps the arithmetic and splits the pass in two:
//
//   * `routed_swiglu_down_grouped_kernel` dots an expert's staged down rows against every route of
//     the run and writes the raw dot (one float, no coefficient) to `contrib[packed route][d]`;
//   * `routed_swiglu_down_reduce_kernel` rebuilds each element in slot order with one fused multiply
//     add per term: `sum = __fmaf_rn(coef[slot], contrib[slot], sum)`.
//
// That is bit for bit the reference kernel's `acc += coefficients[..] * warp_row_dot(..)`: the
// sm_89 SASS of `routed_swiglu_down_kernel` has that statement as a single `FFMA R18, R16, R4, R18`
// (cubin 0x15580 of build-win/.../ggml_experts.cu.obj), so storing the dot and re-issuing the same
// fused multiply add gives the same rounded value, not a two-rounding "multiply then add". The dot
// itself is the same `warp_row_dot` on the same bytes: staging only moves the row into shared
// memory, it does not change which lane owns which group or the shuffle tree.
//
// `contrib` is materialised one d-slice (`kDownContribColumns`) at a time: the down rows of a slice
// are its own rows of the expert matrix, so slicing d does not re-read a single weight byte, it only
// bounds the scratch. 3493 columns cost 71 MiB of contrib against 357 MB for the whole row.
constexpr int kDownContribColumns = 512;
constexpr int kDownContribAlign   = 16;

std::size_t down_contrib_bytes(int top_k, int hidden, int tokens) noexcept {
    const int columns = hidden < kDownContribColumns ? hidden : kDownContribColumns;
    return std::size_t(top_k) * std::size_t(tokens > 0 ? tokens : 1) * std::size_t(columns) *
           sizeof(float);
}

__global__ void routed_swiglu_down_grouped_kernel(
    const __nv_bfloat16* products, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* expert_offsets, const std::int32_t* job_experts,
    const std::int32_t* job_columns, const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
    int experts, ExpertSubsetKind subset_kind, const std::int32_t* mask, float* contrib, int tile,
    int d0, int slice, int down_bytes) {
    const int job = blockIdx.y;
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const int warp   = threadIdx.x >> 5;
    const int warps  = blockDim.x >> 5;
    const int lane   = threadIdx.x & 31;
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; } // a job only exists for an expert the mask names, so this is a guard
    const int slice_end = min(d0 + slice, hidden);
    const int begin     = d0 + blockIdx.x * tile;
    const int end       = min(begin + tile, slice_end);
    int64_t down_row    = 0;
    const std::uint8_t* r = expert_base(banks.down, expert, down_row);
    std::uint8_t* stage   = staged_rows + std::size_t(warp) * std::size_t(2 * down_bytes);
    std::uint8_t* stage_b = stage + down_bytes;
    // One staged down row serves every route of the run: that is the whole point of the grouping.
    // Two rows a warp: the second gives the dot a second independent chain and shares the activation
    // load. `contrib` is route-major over the slice, so the block's warps write neighbouring columns
    // of one 32-byte sector for the same route.
    for (int i = begin + 2 * warp; i < end; i += 2 * warps) {
        const bool two          = (i + 1) < end;
        const std::uint8_t* row = r + std::size_t(i) * std::size_t(down_row);
        for (int b = lane; b < down_bytes; b += 32) { stage[b] = row[b]; }
        if (two) {
            const std::uint8_t* row_b = row + std::size_t(down_row);
            for (int b = lane; b < down_bytes; b += 32) { stage_b[b] = row_b[b]; }
        }
        __syncwarp();
        float* dst = contrib + std::size_t(i - d0);
        for (int p = first; p < last; ++p) {
            const __nv_bfloat16* src =
                products + std::size_t(p) * std::size_t(intermediate);
            float a = 0.0f, b = 0.0f;
            warp_row_dot_two(banks.down.type, stage, two ? stage_b : stage, src, intermediate,
                             banks.down.groups_per_block, banks.down.type_bytes, a, b);
            if (lane == 0) {
                float* out = dst + std::size_t(p) * std::size_t(slice);
                out[0]     = a;
                if (two) { out[1] = b; }
            }
        }
        __syncwarp();
    }
}

// The token's slice of `hidden`, rebuilt from its routes' dots in slot order. `inverse` is -1 for a
// route the mask excluded, which is the reference kernel's `continue`.
__global__ void routed_swiglu_down_reduce_kernel(const float* contrib, int hidden, int d0,
                                                 int slice, const std::int32_t* inverse,
                                                 const float* coefficients, int top_k,
                                                 MoeEpilogue mode, void* out_any, int out_fp32) {
    const int token = blockIdx.x;
    const int tid   = threadIdx.x;
    __shared__ std::int32_t columns[kGroupedShapeTopK];
    __shared__ float weights[kGroupedShapeTopK];
    if (tid < top_k) {
        columns[tid] = inverse[token * top_k + tid];
        weights[tid] = coefficients[token * top_k + tid];
    }
    __syncthreads();
    __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
    float* out_f32          = static_cast<float*>(out_any);
    const bool add          = mode == MoeEpilogue::AddResidual;
    for (int local = tid * 4; local < slice; local += blockDim.x * 4) {
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int slot = 0; slot < top_k; ++slot) {
            const std::int32_t column = columns[slot];
            if (column < 0) { continue; }
            const float4 value =
                *reinterpret_cast<const float4*>(contrib + std::size_t(column) *
                                                               std::size_t(slice) +
                                                 local);
            const float weight = weights[slot];
            sum[0]             = __fmaf_rn(weight, value.x, sum[0]);
            sum[1]             = __fmaf_rn(weight, value.y, sum[1]);
            sum[2]             = __fmaf_rn(weight, value.z, sum[2]);
            sum[3]             = __fmaf_rn(weight, value.w, sum[3]);
        }
        const std::size_t index = std::size_t(token) * std::size_t(hidden) + std::size_t(d0 + local);
        if (out_fp32) {
            out_f32[index + 0] = add ? out_f32[index + 0] + sum[0] : sum[0];
            out_f32[index + 1] = add ? out_f32[index + 1] + sum[1] : sum[1];
            out_f32[index + 2] = add ? out_f32[index + 2] + sum[2] : sum[2];
            out_f32[index + 3] = add ? out_f32[index + 3] + sum[3] : sum[3];
        } else {
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                out_bf16[index + item] =
                    add ? __float2bfloat16(__bfloat162float(out_bf16[index + item]) + sum[item])
                        : __float2bfloat16(sum[item]);
            }
        }
    }
}

} // namespace

ExpertBank bank_from(const ExpertMatrixDeviceView& view, int k, QType qtype) {
    const auto geometry = core::ggml_block_geometry(qtype);
    if (k <= 0 || view.codes == nullptr) {
        throw std::invalid_argument("routed swiglu: an expert bank has no width or no payload");
    }
    if (std::int64_t(k) % std::int64_t(geometry.block) != 0 || geometry.block % 32 != 0) {
        throw std::invalid_argument("routed swiglu: a bank's width is not whole GGML blocks");
    }
    ExpertBank bank{};
    bank.codes            = reinterpret_cast<const std::uint8_t*>(view.codes);
    bank.host_codes       = reinterpret_cast<const std::uint8_t*>(view.host_codes);
    bank.offsets          = view.offsets;
    bank.host_offsets     = view.host_offsets;
    bank.host_flags       = view.host_flags;
    bank.expert_stride    = view.code_stride;
    bank.groups_per_block = std::int32_t(geometry.block) / 32;
    bank.type_bytes       = std::int32_t(geometry.type_bytes);
    bank.type             = type_index(qtype);
    // One row of k values, in this encoding.
    bank.row_bytes = std::int32_t(std::int64_t(k) / std::int64_t(geometry.block) *
                                  std::int64_t(geometry.type_bytes));
    return bank;
}

std::size_t products_bytes(int top_k, int intermediate, int tokens) {
    // top_k slots: one BF16 product per (token, route) row. The gate/up pass writes them and the down
    // pass reads them back, so the size follows the launch's token count.
    const std::size_t per_token = std::size_t(top_k) * std::size_t(intermediate) * 2;
    return ((per_token + 255) / 256) * 256 * std::size_t(tokens > 0 ? tokens : 1);
}

std::size_t routed_swiglu_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                          int tokens) {
    if (top_k <= 0 || intermediate <= 0) { return 0; }
    const std::size_t products = products_bytes(top_k, intermediate, tokens);
    // The blocked form needs its grouping tables beside the products, and the down pass its per-route
    // contributions (ledger 106); priced here for the same reason the products are - the plan and the
    // launch have to ask for the same shape.
    if (!row_block_applies(top_k, experts, tokens)) { return products; }
    const std::size_t tables = grouped_bytes(top_k, experts, tokens);
    const std::size_t aligned = (products + tables + (kDownContribAlign - 1)) / kDownContribAlign *
                                kDownContribAlign;
    return aligned + down_contrib_bytes(top_k, hidden, tokens);
}

void launch_routed_swiglu(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                          int experts, int top_k, const ExpertSubset& subset, MoeEpilogue mode,
                          const Tensor& ids, const Tensor& coefficients, const SharedExpert* shared,
                          Tensor& out, MemoryArena& workspace, cudaStream_t stream) {
    if (experts <= 0 || top_k <= 0 || hidden <= 0 || intermediate <= 0) {
        throw std::invalid_argument("routed swiglu: empty profile");
    }
    if (banks.gate.codes == nullptr || banks.up.codes == nullptr || banks.down.codes == nullptr) {
        throw std::invalid_argument("routed swiglu: a bank has no payload");
    }
    const int tokens = x.ne[1];
    if (tokens <= 0 || x.ne[0] != hidden) {
        throw std::invalid_argument("routed swiglu: the activation does not match the profile");
    }

    SharedExpert prepared{};
    if (shared != nullptr) {
        if (shared->gate_up == nullptr || shared->down == nullptr ||
            shared->coefficients == nullptr) {
            throw std::invalid_argument("routed swiglu: an incomplete shared term");
        }
        prepared = *shared;
    }

    // The pricer asks for `peak_bytes(1)`, so the request has to be the same shape: an extra
    // alignment pad here would exceed the arena the plan reserved. The helper already pads its own
    // 256-byte boundaries, and the arena base is aligned by the caller.
    const auto scratch = workspace.alloc_bytes(
        routed_swiglu_workspace_bytes(top_k, intermediate, hidden, experts, tokens), 1);
    auto* products = static_cast<__nv_bfloat16*>(scratch.data);
    const int rows = 128;
    const auto* mask_ptr =
        subset.mask.data != nullptr ? static_cast<const std::int32_t*>(subset.mask.data) : nullptr;
    // port (sm_89): how many rows one CTA covers. At a prefill's width the old tile (one row per
    // thread of the block) is right - the CTA's 128 threads cover 128 outputs and each warp walks
    // 32 of them, which keeps the block's work long enough to hide its own latency. A decode step is
    // the opposite problem: 10 routes and one token give the grid almost no CTAs to fill 128 SMs
    // (measured: down 20 CTAs, 407 us for 12.8 MB = 31 GB/s, 3% of the card). One row per *warp*
    // multiplies the CTAs by the warps in the block (gate/up 40 -> 1280, down 20 -> 640) and each
    // warp's dot order is untouched, so the arithmetic is bit for bit the fused kernel's.
    const int warps_per_block = rows / 32;
    const int tile = tokens <= 8 ? warps_per_block : rows;
    const auto* ids_ptr = static_cast<const std::int32_t*>(ids.data);

    // Ledger 101: the blocked gate/up. The grouping tables sit behind the products, in the same
    // span the pricer quoted. One staging slot per warp per bank has to fit beside them; a row pair
    // that does not fit keeps the pair kernel rather than silently reading per row.
    const int block      = row_block_from_env();
    const int gate_bytes = banks.gate.row_bytes;
    const int up_bytes   = banks.up.row_bytes;
    const std::size_t staged = std::size_t(warps_per_block) * std::size_t(gate_bytes + up_bytes);
    const bool grouped = row_block_applies(top_k, experts, tokens) && staged <= 48u * 1024u;
    moe_cuda::groupwise_int::GroupedStorage groups{};
    const int jobs = tokens * top_k / block + experts;
    if (grouped) {
        auto* tables = static_cast<void*>(reinterpret_cast<std::uint8_t*>(products) +
                                          products_bytes(top_k, intermediate, tokens));
        groups       = carve_grouped(tables, top_k, experts, tokens);
        moe_cuda::groupwise_int::GroupedPlan plan;
        plan.columns = block; // a job's rows: the integer path's `columns`, not a new knob
        const ExpertRoutes routes{ids, coefficients};
        const CudaExecutionView grouping{stream, 0, Device{}};
        moe_cuda::groupwise_int::launch_group_count_scan(routes, subset, plan,
                                                         moe_cuda::ShapeKind::H2560, groups,
                                                         grouping, nullptr);
        moe_cuda::groupwise_int::launch_group_index(routes, moe_cuda::ShapeKind::H2560, groups,
                                                   grouping);
    }

    static const bool block_debug = [] {
        const char* v = std::getenv("NINFER_MOE_BLOCK_DEBUG");
        return v != nullptr && *v != '\0';
    }();
    static cudaEvent_t s_events[3] = {nullptr, nullptr, nullptr};
    if (block_debug && s_events[0] == nullptr) {
        for (auto& event : s_events) { (void)cudaEventCreate(&event); }
    }
    if (block_debug) { (void)cudaEventRecord(s_events[0], stream); }

    if (grouped) {
        const dim3 grid((intermediate + tile - 1) / tile, jobs);
        kernel_census_note("ggml::routed_swiglu_gate_up_grouped", tokens, grid.x * jobs);
        routed_swiglu_gate_up_grouped_kernel<<<grid, rows, staged, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks, groups.tokens,
            groups.offsets, groups.job_experts, groups.job_columns, groups.info, block, experts,
            subset.kind, mask_ptr, products, tile, gate_bytes, up_bytes);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 gate_grid((intermediate + tile - 1) / tile, tokens * top_k);
        kernel_census_note("ggml::routed_swiglu_gate_up", tokens, gate_grid.x * gate_grid.y);
        routed_swiglu_gate_up_kernel<<<gate_grid, rows, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks, ids_ptr, top_k,
            experts, subset.kind, mask_ptr, products, tile);
        CUDA_CHECK(cudaGetLastError());
    }
    if (block_debug) { (void)cudaEventRecord(s_events[1], stream); }
    if (grouped) {
        // Ledger 106: the down pass on the same `groups` table, one d-slice at a time. Every byte of
        // the slice's down rows is read once per expert and served to all of the expert's routes; the
        // per-route dots land in `contrib` and the reduce rebuilds the slot-ordered sum.
        const int slice = hidden < kDownContribColumns ? hidden : kDownContribColumns;
        const std::size_t contrib_offset =
            (products_bytes(top_k, intermediate, tokens) + grouped_bytes(top_k, experts, tokens) +
             (kDownContribAlign - 1)) /
            kDownContribAlign * kDownContribAlign;
        auto* contrib = reinterpret_cast<float*>(
            reinterpret_cast<std::uint8_t*>(products) + contrib_offset);
        const int down_threads = 256; // eight warps: eight neighbouring d columns of one route per store
        const std::size_t down_stage =
            std::size_t(2 * (down_threads / 32)) * std::size_t(banks.down.row_bytes);
        for (int d0 = 0; d0 < hidden; d0 += slice) {
            const int dcols = std::min(slice, hidden - d0);
            const dim3 dgrid((dcols + tile - 1) / tile, jobs);
            kernel_census_note("ggml::routed_swiglu_down_grouped", tokens, dgrid.x * jobs);
            routed_swiglu_down_grouped_kernel<<<dgrid, down_threads, down_stage, stream>>>(
                products, hidden, intermediate, banks, groups.offsets, groups.job_experts,
                groups.job_columns, groups.info, block, experts, subset.kind, mask_ptr, contrib,
                tile, d0, dcols, banks.down.row_bytes);
            CUDA_CHECK(cudaGetLastError());
            kernel_census_note("ggml::routed_swiglu_down_reduce", tokens, tokens);
            routed_swiglu_down_reduce_kernel<<<tokens, dcols / 4, 0, stream>>>(
                contrib, hidden, d0, dcols, groups.inverse,
                static_cast<const float*>(coefficients.data), top_k, mode, out.data,
                out.dtype == DType::FP32 ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        const dim3 down_grid((hidden + tile - 1) / tile, tokens);
        kernel_census_note("ggml::routed_swiglu_down", tokens, down_grid.x * down_grid.y);
        routed_swiglu_down_kernel<<<down_grid, rows, 0, stream>>>(
            products, hidden, intermediate, banks, ids_ptr,
            static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr,
            mode, out.data, out.dtype == DType::FP32 ? 1 : 0, tile, nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
    if (block_debug) {
        (void)cudaEventRecord(s_events[2], stream);
        (void)cudaEventSynchronize(s_events[2]);
        float up_ms = 0.0f, down_ms = 0.0f;
        (void)cudaEventElapsedTime(&up_ms, s_events[0], s_events[1]);
        (void)cudaEventElapsedTime(&down_ms, s_events[1], s_events[2]);
        // The job count is the reuse factor (rows per expert fetch) and it only exists on the device;
        // reading it here is free because this branch has already synchronised.
        int actual = 0;
        // The down pass's expert bytes, counted rather than assumed: one run of down rows per expert
        // the launch routes to (the same table the kernel walks), so bytes = experts x H x row bytes.
        double down_mb = 0.0;
        int used       = 0;
        int routed     = 0;
        if (grouped) {
            (void)cudaMemcpyAsync(&actual, groups.info, sizeof(int), cudaMemcpyDeviceToHost, stream);
            (void)cudaStreamSynchronize(stream);
            std::int32_t offsets[kGroupedShapeExperts + 1];
            (void)cudaMemcpy(offsets, groups.offsets, sizeof(offsets), cudaMemcpyDeviceToHost);
            for (int e = 0; e < kGroupedShapeExperts; ++e) {
                if (offsets[e + 1] > offsets[e]) { ++used; }
            }
            routed  = offsets[kGroupedShapeExperts];
            down_mb = double(used) * double(hidden) * double(banks.down.row_bytes) / 1e6;
        }
        const double down_gbs = down_ms > 0.0f ? down_mb / double(down_ms) : 0.0;
        // MACs the down pass owed this call: one dot of `intermediate` per (routed row, output row).
        const double down_tmacs = down_ms > 0.0f
                                      ? double(routed) * double(hidden) *
                                            double(intermediate) / double(down_ms) / 1e9
                                      : 0.0;
        std::printf("[moe-block] tokens=%d rows=%d row_block=%d grouped=%d jobs<=%d jobs=%d "
                    "tile=%d gate_up_us=%.1f down_us=%.1f down_mb=%.1f down_gbs=%.2f experts=%d "
                    "routed=%d down_tmacs=%.2f\n",
                    tokens, tokens * top_k, block, int(grouped), jobs, actual, tile, up_ms * 1000.0f,
                    down_ms * 1000.0f, down_mb, down_gbs, used, routed, down_tmacs);
        std::fflush(stdout);
    }
}

} // namespace ninfer::ops::detail::ggml
