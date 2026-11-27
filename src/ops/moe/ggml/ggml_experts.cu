// The GGML-encoded routed SwiGLU: one CTA per token, the expert banks read in their stored blocks.
//
// Shape of the work, per token: the routes are walked serially (no atomics, no route-order
// dependence), each route's gate/up rows are decoded in place, the SiLU product is rounded to BF16,
// and the down pass accumulates the coefficient-weighted result. The shared expert, when the layer has
// one, appends its own term inside the same CTA.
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

#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::ggml {
namespace {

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


__global__ void routed_swiglu_down_kernel(const __nv_bfloat16* products, int hidden,
                                          int intermediate, ExpertBanks banks,
                                          const std::int32_t* ids, const float* coefficients,
                                          int top_k, int experts, ExpertSubsetKind subset_kind,
                                          const std::int32_t* mask, MoeEpilogue mode, void* out_any,
                                          int out_fp32, int tile) {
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
            const __nv_bfloat16* src =
                products + (std::size_t(token) * top_k + slot) * std::size_t(intermediate);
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

std::size_t routed_swiglu_workspace_bytes(int top_k, int intermediate, int tokens) {
    if (top_k <= 0 || intermediate <= 0) { return 0; }
    // top_k + 1 slots: the routes, plus the shared expert's product when a layer has one.
    // One BF16 product per (token, route) row: the gate/up pass writes them and the down
    // pass reads them back, so the size follows the launch's token count.
    const std::size_t per_token = std::size_t(top_k) * std::size_t(intermediate) * 2;
    return ((per_token + 255) / 256) * 256 * std::size_t(tokens > 0 ? tokens : 1);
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
    const auto scratch =
        workspace.alloc_bytes(routed_swiglu_workspace_bytes(top_k, intermediate, tokens), 1);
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
    const dim3 gate_grid((intermediate + tile - 1) / tile, tokens * top_k);
    kernel_census_note("ggml::routed_swiglu_gate_up", tokens, gate_grid.x * gate_grid.y);
    routed_swiglu_gate_up_kernel<<<gate_grid, rows, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks,
        static_cast<const std::int32_t*>(ids.data), top_k, experts, subset.kind, mask_ptr,
        products, tile);
    CUDA_CHECK(cudaGetLastError());
    const dim3 down_grid((hidden + tile - 1) / tile, tokens);
    kernel_census_note("ggml::routed_swiglu_down", tokens, down_grid.x * down_grid.y);
    routed_swiglu_down_kernel<<<down_grid, rows, 0, stream>>>(
        products, hidden, intermediate, banks, static_cast<const std::int32_t*>(ids.data),
        static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr, mode,
        out.data, out.dtype == DType::FP32 ? 1 : 0, tile);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::ggml
