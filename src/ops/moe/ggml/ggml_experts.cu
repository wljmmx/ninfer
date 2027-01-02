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
#include "ops/moe/ggml/ggml_grouped_prefill.h"

#include "core/device.h"
#include "ops/common/host/kernel_census.h"
#include "core/ggml_types.h"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/linear/ggml/ggml_gemv.cuh"

#include "ops/moe/kernels/cuda/groupwise_int/launch.h"

#include "ops/moe/ggml/ggml_native_q8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

// P4.4g route-residency probe: counts, per MoE call, how many routed experts are served by the
// host-tier leg (banks.gate.host_flags[expert] != 0) instead of the Device pool. The dark truth this
// settles: the decode warm-up ramp is concentrated in the MoE kernels (router/linear_group/down), and
// the hypothesis is that early tokens route more experts to the host tier than late ones. Device
// globals keep the hot kernels unchanged: one branch on a device flag, and the count is only taken
// when the host probe is armed (NINFER_HOST_ROUTE_PROBE). The take/reset live next to the symbol so
// there is no cross-TU device-symbol linkage (this image is built without relocatable device code).
__device__ unsigned long long g_host_route_probe_host  = 0;
__device__ unsigned long long g_host_route_probe_total = 0;
__device__ int                g_host_route_probe_on    = 0;

extern "C" void moe_host_route_probe_enable() {
    const int on = 1;
    CUDA_CHECK(cudaMemcpyToSymbol(g_host_route_probe_on, &on, sizeof(on)));
}

extern "C" void moe_host_route_probe_reset(cudaStream_t stream) {
    void* host_addr  = nullptr;
    void* total_addr = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&host_addr, g_host_route_probe_host));
    CUDA_CHECK(cudaGetSymbolAddress(&total_addr, g_host_route_probe_total));
    CUDA_CHECK(cudaMemsetAsync(host_addr, 0, sizeof(unsigned long long), stream));
    CUDA_CHECK(cudaMemsetAsync(total_addr, 0, sizeof(unsigned long long), stream));
}

extern "C" void moe_host_route_probe_take(unsigned long long* host, unsigned long long* total,
                                          cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyFromSymbol(host, g_host_route_probe_host, sizeof(*host)));
    CUDA_CHECK(cudaMemcpyFromSymbol(total, g_host_route_probe_total, sizeof(*total)));
    moe_host_route_probe_reset(stream);
}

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
constexpr int kGroupedFirstTokens = 47;
constexpr int kGroupedExpertCapacity = 512;
constexpr int kGroupedTopKCapacity = 16;  // the integer path's own grouped/decode threshold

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
// The grouped form is written for the two GGML expert geometries the artifact lines use:
// Qwen4Exp (H=2560, E=512, K=10) and Qwen4-35B-A3B (H=2048, E=256, K=8). The 35B geometry stays
// opt-in for now: its scalar grouped kernels measured *slower* than the item launches at prefill
// (661 vs 1020 tok/s on a 1303-token prompt), so D3.4's K-quant MMA form has to land before the
// grouped scheduling earns its keep there. `NINFER_GGML_GROUPED_H2048=1` enables it for that work.
bool row_block_applies(int top_k, int experts, int tokens) noexcept {
    static const bool h2048_grouped = [] {
        const char* value = std::getenv("NINFER_GGML_GROUPED_H2048");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    const bool known_shape = (experts == 512 && top_k == 10) ||
                             (h2048_grouped && experts == 256 && top_k == 8);
    return row_block_from_env() > 1 && tokens >= kGroupedFirstTokens && known_shape;
}

moe_cuda::ShapeKind grouped_shape_kind(int hidden) noexcept {
    return hidden == 2048 ? moe_cuda::ShapeKind::H2048 : moe_cuda::ShapeKind::H2560;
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
    case QType::GGML_Q8_0: return 11;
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

// ---- native q8_1 expert path (D3.3): the stored GGUF blocks dotted against q8_1 activations ----
namespace native_q8g = native_q8;

// An A8 decode arm can be switched off individually so the warm bench can price the gate/up half
// and the down half separately (NINFER_GGML_DECODE_A8_UP / _DOWN = 0).
inline bool a8_env_off(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) == 0;
}

// `nb` counts the type's own encoded blocks along the dot: a K-quant super-block is 256 values,
// GGML's Q8_0 block is 32.
__device__ __forceinline__ int native_blocks(int type, int k) noexcept {
    return type == 11 ? k / 32 : k / native_q8g::kQK_K;
}

__device__ __forceinline__ float native_row_dot(int type, const std::uint8_t* row,
                                                const native_q8g::BlockQ81* xq, int nb, int lane);

// One warp per route, a band of `tile` hidden rows per CTA: the q4native / Strata down shape.
// Shared layout: [top_k][intermediate/32] q8_1 activation blocks, then [top_k][tile] floats.
// Multi-row warp dots for the down matrix's two encodings: the activation words of one (kbx, iqs)
// item are loaded once and applied to every row of the band.
template <int Rows>
__device__ __forceinline__ void native_rows_q5(const std::uint8_t* const* rows,
                                               const native_q8g::BlockQ81* xq, int nb, int lane,
                                               float (&out)[Rows]) {
    using namespace native_q8g;
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    for (int k = lane; k < nb * Fmt<13>::ipb; k += 32) {
        const int kbx = k / Fmt<13>::ipb;
        const int iqs = Fmt<13>::step * (k % Fmt<13>::ipb);
        const BlockQ81* blk = xq + kbx * (Fmt<13>::qk / 32);
        const int bq8_offset = kQR5_K * ((iqs / 2) / (kQI8_1 / 2));
        int u[2 * kQR5_K];
        float d8[kQR5_K];
#pragma unroll
        for (int i = 0; i < kQR5_K; ++i) {
            const BlockQ81* bq8i = blk + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const BlockQ5K* bq5 = reinterpret_cast<const BlockQ5K*>(rows[r]) + kbx;
            const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
            const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
            const int vl[2] = {ql[0], ql[4]};
            const int vh[2] = {qh[0] >> bq8_offset, qh[4] >> bq8_offset};
            uint16_t aux[2];
            k_scale_min(bq5->scales, bq8_offset, aux);
            const std::uint8_t* sc = reinterpret_cast<const std::uint8_t*>(aux);
            const std::uint8_t* m = sc + 2;
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < kQR5_K; ++i) {
                const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
                const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
                const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
                const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
                const int dot1 = dp4a(vl0i | vh0i, u[2 * i + 0], dp4a(vl1i | vh1i, u[2 * i + 1], 0));
                const int dot2 =
                    dp4a(0x01010101, u[2 * i + 0], dp4a(0x01010101, u[2 * i + 1], 0));
                sumf_d += d8[i] * (dot1 * sc[i]);
                sumf_m += d8[i] * (dot2 * m[i]);
            }
            const float2 dm = __half22float2(bq5->dm);
            acc[r] += dm.x * sumf_d - dm.y * sumf_m;
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) out[r] = warp_sum(acc[r]);
}

template <int Rows>
__device__ __forceinline__ void native_rows_q6(const std::uint8_t* const* rows,
                                               const native_q8g::BlockQ81* xq, int nb, int lane,
                                               float (&out)[Rows]) {
    using namespace native_q8g;
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    for (int k = lane; k < nb * Fmt<14>::ipb; k += 32) {
        const int kbx = k / Fmt<14>::ipb;
        const int iqs = Fmt<14>::step * (k % Fmt<14>::ipb);
        const BlockQ81* blk = xq + kbx * (Fmt<14>::qk / 32);
        const int bq8_offset = 2 * kQR6_K * (iqs / (kQI6_K / 2)) + (iqs % (kQI6_K / 2)) / (kQI6_K / 4);
        int u[kQR6_K];
        float d8[kQR6_K];
#pragma unroll
        for (int i = 0; i < kQR6_K; ++i) {
            u[i] = get_int_b4(blk[bq8_offset + 2 * i].qs, iqs % kQI8_1);
            d8[i] = __low2float(blk[bq8_offset + 2 * i].ds);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const BlockQ6K* bq6 = reinterpret_cast<const BlockQ6K*>(rows[r]) + kbx;
            const int scale_offset =
                (kQI6_K / 4) * (iqs / (kQI6_K / 2)) + (iqs % (kQI6_K / 2)) / (kQI6_K / 8);
            const int vh_shift = 2 * ((iqs % (kQI6_K / 2)) / (kQI6_K / 4));
            const int vl = get_int_b2(bq6->ql, iqs);
            const int vh =
                get_int_b2(bq6->qh, (kQI6_K / 4) * (iqs / (kQI6_K / 2)) + iqs % (kQI6_K / 4)) >>
                vh_shift;
            const int8_t* scales = bq6->scales + scale_offset;
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < kQR6_K; ++i) {
                const int sc = scales[4 * i];
                const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                const int vi = __vsubss4(vil | vih, 0x20202020);
                sumf += d8[i] * (dp4a(vi, u[i], 0) * sc);
            }
            acc[r] += __half2float(bq6->d) * sumf;
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) out[r] = warp_sum(acc[r]);
}

template <int Rows>
__device__ __forceinline__ void native_rows_dot(int type, const std::uint8_t* const* rows,
                                                const native_q8g::BlockQ81* xq, int nb, int lane,
                                                float (&out)[Rows]) {
    if (type == 13) {
        native_rows_q5<Rows>(rows, xq, nb, lane, out);
    } else {
        native_rows_q6<Rows>(rows, xq, nb, lane, out);
    }
}

template <int Rows>
__global__ void native_q8_down_rows_kernel(const __nv_bfloat16* products, int hidden,
                                           int intermediate, ExpertBanks banks,
                                           const std::int32_t* ids, const float* coefficients,
                                           int top_k, int experts, ExpertSubsetKind subset_kind,
                                           const std::int32_t* mask, void* out_any, int out_fp32,
                                           int add_residual) {
    extern __shared__ __align__(16) std::uint8_t native_down_rows_smem[];
    auto* hq = reinterpret_cast<native_q8g::BlockQ81*>(native_down_rows_smem);
    const int token = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int h_groups = intermediate / 32;
    for (int b = threadIdx.x; b < top_k * h_groups; b += blockDim.x) {
        const int slot = b / h_groups;
        const int group = b % h_groups;
        const __nv_bfloat16* src =
            products + (std::size_t(token) * top_k + slot) * intermediate + group * 32;
        float vals[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vals[k] = __bfloat162float(src[k]);
        native_q8g::store_q8_1(vals, hq + std::size_t(slot) * h_groups, group);
    }
    __syncthreads();
    const int band = warps * Rows;
    const int first = blockIdx.x * band + warp * Rows;
    int64_t down_row = 0;
    const uint8_t* base[Rows];
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    const int nb = native_blocks(banks.down.type, intermediate);
    for (int slot = 0; slot < top_k; ++slot) {
        const int expert = ids[token * top_k + slot];
        if (expert < 0 || expert >= experts || !participates(subset_kind, mask, expert)) continue;
        const std::uint8_t* expert_rows = expert_base(banks.down, expert, down_row);
        const float coef = coefficients != nullptr ? coefficients[token * top_k + slot] : 1.0f;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int d = first + r;
            base[r] = d < hidden ? expert_rows + std::size_t(d) * std::size_t(down_row) : nullptr;
        }
        float dots[Rows];
        native_rows_dot<Rows>(banks.down.type, base, hq + std::size_t(slot) * h_groups, nb, lane,
                              dots);
#pragma unroll
        for (int r = 0; r < Rows; ++r) acc[r] = __fmaf_rn(coef, dots[r], acc[r]);
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int d = first + r;
        if (d >= hidden) continue;
        const std::size_t at = std::size_t(token) * std::size_t(hidden) + d;
        if (out_fp32) {
            float* out_f32 = static_cast<float*>(out_any);
            out_f32[at] = add_residual ? out_f32[at] + acc[r] : acc[r];
        } else {
            __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
            out_bf16[at] = add_residual ? __float2bfloat16(__bfloat162float(out_bf16[at]) + acc[r])
                                        : __float2bfloat16(acc[r]);
        }
    }
}

extern __shared__ __align__(16) std::uint8_t native_down_slot_smem[];

__global__ void native_q8_down_warp_slot_kernel(const __nv_bfloat16* products, int hidden,
                                                int intermediate, ExpertBanks banks,
                                                const std::int32_t* ids, const float* coefficients,
                                                int top_k, int experts, ExpertSubsetKind subset_kind,
                                                const std::int32_t* mask, void* out_any, int out_fp32,
                                                int add_residual, int tile) {
    auto* hq = reinterpret_cast<native_q8g::BlockQ81*>(native_down_slot_smem);
    auto* values = reinterpret_cast<float*>(native_down_slot_smem +
                                            std::size_t(top_k) * std::size_t(intermediate / 32) *
                                                sizeof(native_q8g::BlockQ81));
    const int token = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_groups = intermediate / 32;
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, hidden);
    const int slot = warp;
    const bool active = slot < top_k;
    const int expert = active ? ids[token * top_k + slot] : -1;
    const bool valid = active && expert >= 0 && expert < experts &&
                       participates(subset_kind, mask, expert);
    if (active) {
        float coef = coefficients != nullptr ? coefficients[token * top_k + slot] : 1.0f;
        // Only this route's product row is quantised, by its own warp (no cross-warp dependency).
        for (int g = lane; g < h_groups; g += 32) {
            const __nv_bfloat16* src =
                products + (std::size_t(token) * top_k + slot) * intermediate + g * 32;
            float vals[32];
#pragma unroll
            for (int k = 0; k < 32; ++k) vals[k] = __bfloat162float(src[k]);
            native_q8g::store_q8_1(vals, hq + std::size_t(slot) * h_groups, g);
        }
        __syncwarp();
        int64_t down_row = 0;
        const std::uint8_t* r = valid ? expert_base(banks.down, expert, down_row) : nullptr;
        const int nb = native_blocks(banks.down.type, intermediate);
        const native_q8g::BlockQ81* hqr = hq + std::size_t(slot) * h_groups;
        for (int d = begin; d < end; ++d) {
            float v = 0.0f;
            if (valid) {
                v = native_row_dot(banks.down.type, r + std::size_t(d) * std::size_t(down_row), hqr,
                                   nb, lane);
            }
            if (lane == 0) values[std::size_t(slot) * std::size_t(tile) + (d - begin)] = coef * v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (int d = begin + lane; d < end; d += 32) {
            float acc = 0.0f;
            for (int sl = 0; sl < top_k; ++sl) {
                acc += values[std::size_t(sl) * std::size_t(tile) + (d - begin)];
            }
            const std::size_t at = std::size_t(token) * std::size_t(hidden) + d;
            if (out_fp32) {
                float* out_f32 = static_cast<float*>(out_any);
                out_f32[at] = add_residual ? out_f32[at] + acc : acc;
            } else {
                __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
                out_bf16[at] = add_residual ? __float2bfloat16(__bfloat162float(out_bf16[at]) + acc)
                                            : __float2bfloat16(acc);
            }
        }
    }
}

// The route-split down pass writes one coefficient-weighted contribution per (token, route, d) and a
// tiny reduce sums the routes. One CTA per (route, hidden tile) quantises only its own product row.
__global__ void native_q8_down_route_kernel(const __nv_bfloat16* products, int hidden,
                                            int intermediate, ExpertBanks banks,
                                            const std::int32_t* ids, const float* coefficients,
                                            int top_k, int experts, ExpertSubsetKind subset_kind,
                                            const std::int32_t* mask, float* contrib, int tile) {
    extern __shared__ __align__(16) std::uint8_t native_q8_route_smem[];
    auto* hq = reinterpret_cast<native_q8g::BlockQ81*>(native_q8_route_smem);
    const int route = blockIdx.y;
    const int expert = ids[route];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int h_groups = intermediate / 32;
    const __nv_bfloat16* src = products + std::size_t(route) * std::size_t(intermediate);
    for (int g = threadIdx.x; g < h_groups; g += blockDim.x) {
        float values[32];
        const __nv_bfloat16* p = src + std::size_t(g) * 32;
#pragma unroll
        for (int k = 0; k < 32; ++k) values[k] = __bfloat162float(p[k]);
        native_q8g::store_q8_1(values, hq, g);
    }
    __syncthreads();
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t down_row = 0;
    const std::uint8_t* r = valid ? expert_base(banks.down, expert, down_row) : nullptr;
    const int nb = native_blocks(banks.down.type, intermediate);
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, hidden);
    float* row_out = contrib + std::size_t(route) * std::size_t(hidden);
    for (int d = begin + warp; d < end; d += warps) {
        float v = 0.0f;
        if (valid) {
            v = native_row_dot(banks.down.type, r + std::size_t(d) * std::size_t(down_row), hq, nb,
                               lane);
        }
        if (lane == 0) row_out[d] = coefficients != nullptr ? coefficients[route] * v : v;
    }
}

__global__ void native_q8_down_reduce_kernel(const float* contrib, int hidden, int top_k,
                                             int tokens, void* out_any, int out_fp32,
                                             int add_residual) {
    const int token = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hidden) return;
    float acc = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        acc += contrib[(std::size_t(token) * top_k + slot) * std::size_t(hidden) + index];
    }
    const std::size_t at = std::size_t(token) * std::size_t(hidden) + index;
    if (out_fp32) {
        float* out_f32 = static_cast<float*>(out_any);
        out_f32[at] = add_residual ? out_f32[at] + acc : acc;
    } else {
        __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
        out_bf16[at] = add_residual ? __float2bfloat16(__bfloat162float(out_bf16[at]) + acc)
                                    : __float2bfloat16(acc);
    }
}

float* native_q8_contrib(int tokens, int hidden, int top_k) {
    static float* buffer = nullptr;
    static std::size_t capacity = 0;
    const std::size_t need = std::size_t(tokens) * std::size_t(top_k) * std::size_t(hidden) *
                             sizeof(float);
    if (need > capacity) {
        if (buffer != nullptr) { (void)cudaFree(buffer); }
        void* fresh = nullptr;
        const std::size_t grown = (need + 255) / 256 * 256;
        CUDA_CHECK(cudaMalloc(&fresh, grown));
        buffer = static_cast<float*>(fresh);
        capacity = grown;
    }
    return buffer;
}

__device__ __forceinline__ float native_row_dot(int type, const std::uint8_t* row,
                                                const native_q8g::BlockQ81* xq, int nb, int lane) {
    switch (type) {
    case 0: return native_q8g::row_dot<12>(row, xq, nb, lane);  // engine index 0 = GGML_Q4_K
    case 1: return native_q8g::row_dot<13>(row, xq, nb, lane);  // engine index 1 = GGML_Q5_K
    case 2: return native_q8g::row_dot<14>(row, xq, nb, lane);  // engine index 2 = GGML_Q6_K
    case 11: return native_q8g::row_dot<8>(row, xq, nb, lane);  // engine index 11 = GGML_Q8_0
    default: return 0.0f;
    }
}

// The activation row (BF16) as q8_1 blocks, one thread per 32-value group.
__global__ void native_q8_quantize_x_kernel(const __nv_bfloat16* x, int hidden, int tokens,
                                            native_q8g::BlockQ81* out) {
    const int groups = hidden / 32;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(tokens) * groups) return;
    const int token = static_cast<int>(i / groups);
    const int group = static_cast<int>(i % groups);
    const __nv_bfloat16* src = x + static_cast<long long>(token) * hidden + group * 32;
    float values[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) values[k] = __bfloat162float(src[k]);
    native_q8g::store_q8_1(values, out + static_cast<long long>(token) * groups, group);
}

__global__ void native_q8_gate_up_kernel(const __nv_bfloat16* x, int hidden, int intermediate,
                                         ExpertBanks banks, const std::int32_t* ids, int top_k,
                                         int experts, ExpertSubsetKind subset_kind,
                                         const std::int32_t* mask, __nv_bfloat16* products,
                                         int tile) {
    extern __shared__ __align__(16) std::uint8_t native_q8_x_smem[];
    auto* xq = reinterpret_cast<native_q8g::BlockQ81*>(native_q8_x_smem);
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int expert = ids[route];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int groups = hidden / 32;
    const __nv_bfloat16* xt = x + std::size_t(token) * std::size_t(hidden);
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        float values[32];
        const __nv_bfloat16* src = xt + std::size_t(g) * 32;
#pragma unroll
        for (int k = 0; k < 32; ++k) values[k] = __bfloat162float(src[k]);
        native_q8g::store_q8_1(values, xq, g);
    }
    __syncthreads();
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, intermediate);
    __nv_bfloat16* dst = products + std::size_t(route) * std::size_t(intermediate);
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t gate_row = 0;
    int64_t up_row = 0;
    const std::uint8_t* g = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* u = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    const int nb = native_blocks(banks.gate.type, hidden);
    for (int i = begin + warp; i < end; i += warps) {
        float gv = 0.0f;
        float uv = 0.0f;
        if (valid) {
            gv = native_row_dot(banks.gate.type, g + std::size_t(i) * std::size_t(gate_row), xq, nb,
                                lane);
            uv = native_row_dot(banks.up.type, u + std::size_t(i) * std::size_t(up_row), xq, nb,
                                lane);
        }
        if (lane == 0) dst[i] = valid ? swiglu(gv, uv) : __float2bfloat16(0.0f);
    }
}

__global__ void native_q8_down_kernel(const __nv_bfloat16* products, int hidden, int intermediate,
                                      ExpertBanks banks, const std::int32_t* ids,
                                      const float* coefficients, int top_k, int experts,
                                      ExpertSubsetKind subset_kind, const std::int32_t* mask,
                                      void* out_any, int out_fp32, int add_residual, int tile) {
    extern __shared__ __align__(16) std::uint8_t native_q8_h_smem[];
    auto* hq = reinterpret_cast<native_q8g::BlockQ81*>(native_q8_h_smem);
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int h_groups = intermediate / 32;
    // The SwiGLU products of this token's routes as q8_1 blocks, in slot order.
    for (int b = threadIdx.x; b < top_k * h_groups; b += blockDim.x) {
        const int slot = b / h_groups;
        const int group = b % h_groups;
        const __nv_bfloat16* src =
            products + (std::size_t(token) * top_k + slot) * intermediate + group * 32;
        float values[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) values[k] = __bfloat162float(src[k]);
        native_q8g::store_q8_1(values, hq + std::size_t(slot) * h_groups, group);
    }
    __syncthreads();
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, hidden);
    const int nb = native_blocks(banks.down.type, intermediate);
    for (int d = begin + warp; d < end; d += warps) {
        float acc = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = ids[token * top_k + slot];
            if (expert < 0 || expert >= experts || !participates(subset_kind, mask, expert)) continue;
            int64_t down_row = 0;
            const std::uint8_t* r = expert_base(banks.down, expert, down_row);
            acc = __fmaf_rn(coefficients[token * top_k + slot],
                            native_row_dot(banks.down.type, r + std::size_t(d) * std::size_t(down_row),
                                           hq + std::size_t(slot) * h_groups, nb, lane),
                            acc);
        }
        if (lane != 0) continue;
        const std::size_t index = std::size_t(token) * std::size_t(hidden) + d;
        if (out_fp32) {
            float* out_f32 = static_cast<float*>(out_any);
            out_f32[index] = add_residual != 0 ? out_f32[index] + acc : acc;
        } else {
            __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
            out_bf16[index] = add_residual != 0
                                  ? __float2bfloat16(__bfloat162float(out_bf16[index]) + acc)
                                  : __float2bfloat16(acc);
        }
    }
}

bool native_q8_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_GGML_NATIVE_Q8");
        return v != nullptr && *v != '\0' && v[0] != '0';
    }();
    return enabled;
}

struct NativeQ8Tuning {
    // Measured on the final artifact (RTX 4090, nsys per-segment averages):
    //   128 threads / tile 4   : gate/up 141 us, down 172 us
    //   256 / 32 / 64          : gate/up 112-115 us, down 150-156 us   <- default
    //   384 / 8 / 16, 512/16/32: worse on both
    int threads = 256;
    int gate_tile = 32;
    int down_tile = 64;
};

int native_env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    const long parsed = std::strtol(value, nullptr, 10);
    return parsed > 0 ? static_cast<int>(parsed) : fallback;
}

const NativeQ8Tuning& native_q8_tuning() {
    static const NativeQ8Tuning tuning = [] {
        NativeQ8Tuning out;
        out.threads = native_env_int("NINFER_NATIVE_THREADS", 128);
        out.gate_tile = native_env_int("NINFER_NATIVE_GATE_TILE", 0);
        out.down_tile = native_env_int("NINFER_NATIVE_DOWN_TILE", 0);
        return out;
    }();
    return tuning;
}

bool native_q8_banks(const ExpertBanks& banks, int hidden, int intermediate) noexcept {
    const bool q8 = banks.gate.type == 11 || banks.down.type == 11;
    const bool gu = (banks.gate.type == 0 || banks.gate.type == 1 || banks.gate.type == 11) &&
                    banks.gate.type == banks.up.type;
    const bool d = banks.down.type == 1 || banks.down.type == 2 || banks.down.type == 11;
    const int unit = q8 ? 32 : native_q8g::kQK_K;
    return gu && d && hidden % unit == 0 && intermediate % unit == 0 &&
           banks.gate.row_bytes > 0 && banks.down.row_bytes > 0;
}

// Q8_0 banks take the native q8_1 kernels even without the experiment env: it is the only path
// with a Q8_0 decode, and it is the shape the MTP draft block runs at decode.
bool native_q8_wanted(const ExpertBanks& banks) noexcept {
    return native_q8_enabled() || banks.gate.type == 11 || banks.down.type == 11;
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
// ---- decode-specific GGML expert kernels (S1.21) -------------------------------------------
//
// One lane owns one 32-value group of a row, so a warp's 32 lanes read 32 consecutive groups:
// lanes 0..31 cover 1,024 contiguous values of the encoding (the coalescing the item kernels
// miss), and each lane reuses the group's 32 x values for the whole 32-value dot. The gate/up
// CTA caches x in shared once; the down CTA caches the token's top_k product rows once and folds
// the route terms in registers, so the down pass writes its own output.

__device__ __forceinline__ float ggml_half_at(const std::uint8_t* p) noexcept {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// K-quant six-bit scale/min pair (upstream's get_scale_min_k4), as raw integers.
__device__ __forceinline__ void ggml_scale_min(int j, const std::uint8_t* q, int& sc,
                                               int& m) noexcept {
    if (j < 4) {
        sc = int(q[j] & 63u);
        m  = int(q[j + 4] & 63u);
    } else {
        sc = int((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        m  = int((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <int T>
__device__ __forceinline__ float ggml_group_dot32_vals(const std::uint8_t* row, int group,
                                                       const float* x) noexcept {
    const int block = group >> 3;
    const int gb    = group & 7;
    if constexpr (T == 0 || T == 1) {
        const int bytes = T == 0 ? 144 : 176;
        const std::uint8_t* base = row + std::size_t(block) * std::size_t(bytes);
        const float d  = ggml_half_at(base);
        const float mn = ggml_half_at(base + 2);
        int sc = 0, m = 0;
        ggml_scale_min(gb, base + 4, sc, m);
        const std::uint8_t* q = base + (T == 0 ? 16 : 48) + 32 * (gb >> 1);
        const std::uint8_t* qh = T == 1 ? base + 16 : nullptr;
        float acc = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int code = (q[l] >> (4 * (gb & 1))) & 0x0f;
            if (T == 1) { code |= ((qh[l] >> gb) & 1) << 4; }
            const float xv = x[l];
            acc            = fmaf(float(code), xv, acc);
            sum += xv;
        }
        return (d * float(sc)) * acc - (mn * float(m)) * sum;
    } else {
        const std::uint8_t* base = row + std::size_t(block) * 210u;
        const float d            = ggml_half_at(base + 208);
        const int half           = gb >> 2;
        const int qg             = gb & 3;
        const std::uint8_t* ql   = base + 64 * half;
        const std::uint8_t* qh   = base + 128 + 32 * half;
        const std::int8_t* sc    = reinterpret_cast<const std::int8_t*>(base + 192 + 8 * half);
        const int shift          = qg < 2 ? 0 : 4;
        const int byte_off       = 32 * (qg & 1);
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int code = ((ql[l + byte_off] >> shift) & 0x0f) | (((qh[l] >> (2 * qg)) & 3) << 4);
            code -= 32;
            const float xv = x[l];
            if (l < 16) {
                lo = fmaf(float(code), xv, lo);
            } else {
                hi = fmaf(float(code), xv, hi);
            }
        }
        const float s0 = float(sc[2 * qg]);
        const float s1 = float(sc[2 * qg + 1]);
        return d * (s0 * lo + s1 * hi);
    }
}

template <int T>
__device__ __forceinline__ float ggml_group_dot32(const std::uint8_t* row, int group,
                                                  const __nv_bfloat16* x) noexcept {
    if constexpr (T == 9 || T == 10) {
        // Round 20: the IQ3 host-leg/token kernel. Inline the same dot32<T> the generic token
        // path selects at run time, so the v2 decode templates read an IQ3_XXS/IQ3_S bank with
        // the SAME arithmetic (bit-identical products) while keeping the decode layout: the
        // activation row staged once in shared memory and one warp per row.
        constexpr int kSuperBytes = T == 9 ? 98 : 110;
        const int block = group >> 3;
        const int gb    = group & 7;
        return dot32<T>(row + std::size_t(block) * std::size_t(kSuperBytes), gb, load_x32(x));
    }
    float xv[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) { xv[j] = __bfloat162float(x[j]); }
    return ggml_group_dot32_vals<T>(row, group, xv);
}

template <int T>
__device__ __forceinline__ float ggml_row_dot_v2(const std::uint8_t* row,
                                                 const __nv_bfloat16* x, int k,
                                                 int lane) noexcept {
    const int groups = k / 32;
    float acc        = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        acc += ggml_group_dot32<T>(row, g, x + std::size_t(g) * 32);
    }
    return native_q8g::warp_sum(acc);
}

// q4native-style token_down: CTA = 8 hidden rows of one token, one warp per route. Each half warp
// decodes four rows for its group (16 groups cover k=512), so one warp carries Rows=8 independent
// accumulators; coefficients are applied per route before the CTA reduce.
template <int T>
__global__ __launch_bounds__(256, 4) void ggml_decode_down_token_kernel(
    const __nv_bfloat16* products, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, const float* coefficients, int top_k, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, void* out_any, int out_fp32,
    int add_residual) {
    __shared__ std::int32_t slot_list[16];
    __shared__ int nvalid_shared;
    __shared__ float part[8][8];
    __shared__ native_q8g::BlockQ81 hq[8 * 32];
    const int token   = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int h_groups = intermediate / 32;
    constexpr int NT  = T == 0 ? 12 : (T == 1 ? 13 : 14);
    if (tid == 0) {
        int n = 0;
        for (int slot = 0; slot < top_k && n < 8; ++slot) {
            const int expert = ids[token * top_k + slot];
            if (expert >= 0 && expert < experts && participates(subset_kind, mask, expert)) {
                slot_list[n++] = slot;
            }
        }
        nvalid_shared = n;
    }
    __syncthreads();
    const int nvalid = nvalid_shared;
    // One CTA-wide pass quantises every route's activation row into shared q8_1 blocks; the
    // per-route warps then run the dp4a row dots against them.
    for (int i = tid; i < nvalid * h_groups; i += blockDim.x) {
        const int route = i / h_groups;
        const int g     = i % h_groups;
        const int slot  = slot_list[route];
        const __nv_bfloat16* hrow =
            products + (std::size_t(token) * top_k + slot) * std::size_t(intermediate);
        float vals[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) { vals[j] = __bfloat162float(hrow[std::size_t(g) * 32 + j]); }
        native_q8g::store_q8_1(vals, hq + std::size_t(route) * std::size_t(h_groups), g);
    }
    __syncthreads();
    const int d0   = blockIdx.x * 8;
    const int rows = min(8, hidden - d0);
    const int nb   = native_blocks(T, intermediate);
    if (warp < 8 && warp < nvalid) {
        const int slot   = slot_list[warp];
        const int expert = ids[token * top_k + slot];
        const float coef = coefficients != nullptr ? coefficients[token * top_k + slot] : 1.0f;
        int64_t down_row = 0;
        const std::uint8_t* r = expert_base(banks.down, expert, down_row);
        const native_q8g::BlockQ81* xq = hq + std::size_t(warp) * std::size_t(h_groups);
        for (int i = 0; i < 8; ++i) {
            float v = 0.0f;
            if (i < rows) {
                v = native_q8g::row_dot<NT>(r + std::size_t(d0 + i) * std::size_t(down_row), xq,
                                            nb, lane);
            }
            if (lane == 0) { part[warp][i] = v * coef; }
        }
    }
    __syncthreads();
    const int i = tid;
    if (i < 8 && d0 + i < hidden) {
        float value = 0.0f;
        for (int r = 0; r < 8 && r < nvalid; ++r) { value += part[r][i]; }
        const std::size_t at = std::size_t(token) * std::size_t(hidden) + std::size_t(d0 + i);
        if (out_fp32) {
            float* out_f32 = static_cast<float*>(out_any);
            out_f32[at]    = add_residual ? out_f32[at] + value : value;
        } else {
            __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
            out_bf16[at] = add_residual ? __float2bfloat16(__bfloat162float(out_bf16[at]) + value)
                                        : __float2bfloat16(value);
        }
    }
}

// ---- Strata decode_mv-shaped A8 decode (rule-E activation image + dp4a) -----------------------
// The weights keep their GGML K-quant encoding; the token's activation row is quantised per 32
// values into int8 with d = amax/127 and s = d * sum(q) (rule E), and the row dot runs as int32
// dp4a products scaled by the weight's own d*sc (min term: -dmin*m*s). Opt-in until the decode
// gate baseline is re-cut (NINFER_GGML_DECODE_A8=1).

__device__ __forceinline__ void a8_quantize_row(const __nv_bfloat16* src, int k, std::int8_t* qimg,
                                                float* dimg, float* simg) {
    const int blocks = k / 32;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const __nv_bfloat16* s = src + std::size_t(b) * 32;
        float v[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = __bfloat162float(s[i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        const bool live = amax > 0.0f;
        const float d   = live ? amax / 127.0f : 0.0f;
        const float id  = live ? 127.0f / amax : 0.0f;
        int sumq        = 0;
        int packed[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i  = 4 * w + j;
                float r      = v[i] * id;
                r            = r >= 0.0f ? floorf(r + 0.5f) : -floorf(-r + 0.5f);
                r            = fminf(127.0f, fmaxf(-127.0f, r));
                const int qi = static_cast<int>(r);
                sumq += qi;
                word |= (static_cast<unsigned>(qi) & 0xffu) << (8 * j);
            }
            packed[w] = word;
        }
        int* qo = reinterpret_cast<int*>(qimg + std::size_t(b) * 32);
#pragma unroll
        for (int w = 0; w < 8; ++w) qo[w] = packed[w];
        dimg[b] = d;
        simg[b] = d * static_cast<float>(sumq);
    }
}

// Q6_K blocks are 210 B, so a block (and its ql/qh windows) can sit at 2 mod 4: the four-byte
// loads used for the other two encodings are illegal there and read through two u16 halves.
__device__ __forceinline__ unsigned a8_ld_u32h(const void* p) noexcept {
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
    return static_cast<unsigned>(q[0]) | (static_cast<unsigned>(q[1]) << 16);
}
__device__ __forceinline__ float a8_h2f(unsigned bits) noexcept {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ void a8_quantize_block32(const __nv_bfloat16* src, std::int8_t* qout,
                                                    float* dout, float* sout) {
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __bfloat162float(src[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const bool live = amax > 0.0f;
    const float d   = live ? amax / 127.0f : 0.0f;
    const float id  = live ? 127.0f / amax : 0.0f;
    int sumq        = 0;
    int packed[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        int word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i  = 4 * w + j;
            float r      = v[i] * id;
            r            = r >= 0.0f ? floorf(r + 0.5f) : -floorf(-r + 0.5f);
            r            = fminf(127.0f, fmaxf(-127.0f, r));
            const int qi = static_cast<int>(r);
            sumq += qi;
            word |= (static_cast<unsigned>(qi) & 0xffu) << (8 * j);
        }
        packed[w] = word;
    }
    int* qo = reinterpret_cast<int*>(qout);
#pragma unroll
    for (int w = 0; w < 8; ++w) qo[w] = packed[w];
    *dout = d;
    *sout = d * static_cast<float>(sumq);
}
template <int T>
__device__ __forceinline__ float a8_group_dot(const std::uint8_t* row, int group,
                                              const std::int8_t* xq, float dx, float sx) noexcept {
    const int block = group >> 3;
    const int gb    = group & 7;
    float d = 0.0f, dmin = 0.0f;
    int sc  = 0, m = 0;
    int acc = 0;
    if constexpr (T == 0) {
        const std::uint8_t* base = row + std::size_t(block) * 144u;
        d                        = ggml_half_at(base);
        dmin                     = ggml_half_at(base + 2);
        ggml_scale_min(gb, base + 4, sc, m);
        const std::uint8_t* q = base + 16 + 32 * (gb >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(q + 4 * i);
            const int codes        = (gb & 1) ? static_cast<int>((wv >> 4) & 0x0f0f0f0fu)
                                              : static_cast<int>(wv & 0x0f0f0f0fu);
            acc = __dp4a(codes, *reinterpret_cast<const int*>(xq + 4 * i), acc);
        }
        return (d * static_cast<float>(sc)) * (dx * static_cast<float>(acc)) -
               (dmin * static_cast<float>(m)) * sx;
    } else if constexpr (T == 1) {
        const std::uint8_t* base = row + std::size_t(block) * 176u;
        d                        = ggml_half_at(base);
        dmin                     = ggml_half_at(base + 2);
        ggml_scale_min(gb, base + 4, sc, m);
        const std::uint8_t* ql = base + 48 + 32 * (gb >> 1);
        const std::uint8_t* qh = base + 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t wv = *reinterpret_cast<const std::uint32_t*>(ql + 4 * i);
            int codes              = (gb & 1) ? static_cast<int>((wv >> 4) & 0x0f0f0f0fu)
                                              : static_cast<int>(wv & 0x0f0f0f0fu);
            const std::uint32_t hw = *reinterpret_cast<const std::uint32_t*>(qh + 4 * i);
            codes |= static_cast<int>(((hw >> gb) & 0x01010101u) << 4);
            acc = __dp4a(codes, *reinterpret_cast<const int*>(xq + 4 * i), acc);
        }
        return (d * static_cast<float>(sc)) * (dx * static_cast<float>(acc)) -
               (dmin * static_cast<float>(m)) * sx;
    } else {
        const std::uint8_t* base = row + std::size_t(block) * 210u;
        d                        = ggml_half_at(base + 208);
        const int half           = gb >> 2;
        const int qg             = gb & 3;
        const std::uint8_t* ql   = base + 64 * half;
        const std::uint8_t* qh   = base + 128 + 32 * half;
        const std::int8_t* scs   = reinterpret_cast<const std::int8_t*>(base + 192 + 8 * half);
        const int shift          = qg < 2 ? 0 : 4;
        const int boff           = 32 * (qg & 1);
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t wl = a8_ld_u32h(ql + boff + 4 * i);
            const std::uint32_t wh = a8_ld_u32h(qh + 4 * i);
            int codes              = static_cast<int>(((wl >> shift) & 0x0f0f0f0fu) |
                                         (((wh >> (2 * qg)) & 0x03030303u) << 4));
            codes                  = __vsubss4(codes, 0x20202020);
            lo                     = __dp4a(codes, *reinterpret_cast<const int*>(xq + 4 * i), lo);
        }
#pragma unroll
        for (int i = 4; i < 8; ++i) {
            const std::uint32_t wl = a8_ld_u32h(ql + boff + 4 * i);
            const std::uint32_t wh = a8_ld_u32h(qh + 4 * i);
            int codes              = static_cast<int>(((wl >> shift) & 0x0f0f0f0fu) |
                                         (((wh >> (2 * qg)) & 0x03030303u) << 4));
            codes                  = __vsubss4(codes, 0x20202020);
            hi                     = __dp4a(codes, *reinterpret_cast<const int*>(xq + 4 * i), hi);
        }
        const float s0 = static_cast<float>(scs[2 * qg]);
        const float s1 = static_cast<float>(scs[2 * qg + 1]);
        return d * (s0 * static_cast<float>(lo) + s1 * static_cast<float>(hi));
    }
}

// Strata decode_mv-shaped lane mapping: a lane owns the 16-element half `hf` of the two sub-blocks
// (2g, 2g+1) of superblock sb, so every load is a 16-byte int4 and the two sub-blocks give two
// independent dp4a chains; a warp iteration covers four superblocks. R gate rows and R up rows are
// accumulated together (2R streams) so one activation load serves every stream.
// ---- Strata decode_mv port (K-quant gate/up, single-token decode) -------------------------------
// One warp computes R=2 gate rows and the same R up rows of one route (2R streams) against the
// rule-E activation image. Per super-block iteration the four streams' weight registers are loaded
// first, then the shared activation words, then the dp4a arithmetic: the load/compute split is the
// structural difference from the interleaved v2/A8 forms and is what the port is testing.
constexpr int kDmWarps     = 4;
constexpr int kDmBlock     = 128;
constexpr int kDmRowsPerWarp = 2;

__device__ __forceinline__ float dm_butterfly(float v) noexcept {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

template <int T>
__global__ __launch_bounds__(kDmBlock, 4) void ggml_decode_dm_gate_up_kernel(
    const __nv_bfloat16* x, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, int top_k, int experts, ExpertSubsetKind subset_kind,
    const std::int32_t* mask, __nv_bfloat16* products) {
    extern __shared__ __align__(16) std::uint8_t dm_smem[];
    auto* qimg = reinterpret_cast<std::int8_t*>(dm_smem);
    auto* dimg = reinterpret_cast<float*>(qimg + hidden);
    auto* simg = dimg + hidden / 32;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int lane  = int(threadIdx.x) & 31;
    a8_quantize_row(x + std::size_t(token) * std::size_t(hidden), hidden, qimg, dimg, simg);
    __syncthreads();
    const int expert = ids[route];
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* gb = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* ub = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    __nv_bfloat16* dst    = products + std::size_t(route) * std::size_t(intermediate);
    const int row0 = (int(blockIdx.x) * kDmWarps + int(threadIdx.x >> 5)) * kDmRowsPerWarp;
    if (row0 >= intermediate) { return; }
    constexpr int R = kDmRowsPerWarp;
    constexpr int S = 2 * R;
    const int nsb = hidden / 256;
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const int sh  = (g & 1) * 16;
    const bool hi = g >= 2;
    constexpr int kBytes = T == 0 ? 144 : 176;
    constexpr int kQsOff = T == 0 ? 16 : 48;
    float acc[S] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb >= nsb) { continue; }
        unsigned dd[S], w0[S], w1[S], w2[S];
        int4 qs[S];
        int4 qh[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int r   = s % R;
            const int row = min(row0 + r, intermediate - 1);
            const std::uint8_t* base = (s < R ? gb : ub) +
                                       std::size_t(row) * std::size_t(s < R ? gate_row : up_row);
            const std::uint8_t* p = base + std::size_t(kBytes) * sb;
            dd[s] = *reinterpret_cast<const unsigned*>(p);
            w0[s] = *reinterpret_cast<const unsigned*>(p + 4);
            w1[s] = *reinterpret_cast<const unsigned*>(p + 8);
            w2[s] = *reinterpret_cast<const unsigned*>(p + 12);
            qs[s] = *reinterpret_cast<const int4*>(p + kQsOff + 32 * g + 16 * hf);
            if constexpr (T == 1) {
                qh[s] = *reinterpret_cast<const int4*>(p + 16 + 16 * hf);
            }
        }
        const int blk   = 8 * sb + 2 * g;
        const int4 qa   = *reinterpret_cast<const int4*>(qimg + std::size_t(32) * blk + 16 * hf);
        const int4 qb   = *reinterpret_cast<const int4*>(qimg + std::size_t(32) * (blk + 1) + 16 * hf);
        const float2 ds = *reinterpret_cast<const float2*>(dimg + blk);
        const float2 ss = *reinterpret_cast<const float2*>(simg + blk);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const unsigned a0 = w0[s] >> sh, a1 = w1[s] >> sh, a2 = w2[s] >> sh;
            const float d    = a8_h2f(dd[s] & 0xffffu);
            const float dmin = a8_h2f(dd[s] >> 16);
            const unsigned scp =
                hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
            const unsigned mnp =
                hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
            const float dsc0 = d * static_cast<float>(scp & 0xffu);
            const float dsc1 = d * static_cast<float>((scp >> 8) & 0xffu);
            const float mm0  = hf == 0 ? dmin * static_cast<float>(mnp & 0xffu) : 0.0f;
            const float mm1  = hf == 0 ? dmin * static_cast<float>((mnp >> 8) & 0xffu) : 0.0f;
            int i0, i1;
            if constexpr (T == 0) {
                i0 = __dp4a(static_cast<int>(qs[s].x & 0x0f0f0f0fu), qa.x, 0);
                i0 = __dp4a(static_cast<int>(qs[s].y & 0x0f0f0f0fu), qa.y, i0);
                i0 = __dp4a(static_cast<int>(qs[s].z & 0x0f0f0f0fu), qa.z, i0);
                i0 = __dp4a(static_cast<int>(qs[s].w & 0x0f0f0f0fu), qa.w, i0);
                i1 = __dp4a(static_cast<int>((qs[s].x >> 4) & 0x0f0f0f0fu), qb.x, 0);
                i1 = __dp4a(static_cast<int>((qs[s].y >> 4) & 0x0f0f0f0fu), qb.y, i1);
                i1 = __dp4a(static_cast<int>((qs[s].z >> 4) & 0x0f0f0f0fu), qb.z, i1);
                i1 = __dp4a(static_cast<int>((qs[s].w >> 4) & 0x0f0f0f0fu), qb.w, i1);
            } else {
                const int hb0 = 2 * g;
                const int hb1 = 2 * g + 1;
                const int h0 = static_cast<int>(((static_cast<unsigned>(qh[s].x) >> hb0) & 0x01010101u) << 4);
                const int h1 = static_cast<int>(((static_cast<unsigned>(qh[s].y) >> hb0) & 0x01010101u) << 4);
                const int h2 = static_cast<int>(((static_cast<unsigned>(qh[s].z) >> hb0) & 0x01010101u) << 4);
                const int h3 = static_cast<int>(((static_cast<unsigned>(qh[s].w) >> hb0) & 0x01010101u) << 4);
                const int k0 = static_cast<int>(((static_cast<unsigned>(qh[s].x) >> hb1) & 0x01010101u) << 4);
                const int k1 = static_cast<int>(((static_cast<unsigned>(qh[s].y) >> hb1) & 0x01010101u) << 4);
                const int k2 = static_cast<int>(((static_cast<unsigned>(qh[s].z) >> hb1) & 0x01010101u) << 4);
                const int k3 = static_cast<int>(((static_cast<unsigned>(qh[s].w) >> hb1) & 0x01010101u) << 4);
                i0 = __dp4a(static_cast<int>(qs[s].x & 0x0f0f0f0fu) | h0, qa.x, 0);
                i0 = __dp4a(static_cast<int>(qs[s].y & 0x0f0f0f0fu) | h1, qa.y, i0);
                i0 = __dp4a(static_cast<int>(qs[s].z & 0x0f0f0f0fu) | h2, qa.z, i0);
                i0 = __dp4a(static_cast<int>(qs[s].w & 0x0f0f0f0fu) | h3, qa.w, i0);
                i1 = __dp4a(static_cast<int>((qs[s].x >> 4) & 0x0f0f0f0fu) | k0, qb.x, 0);
                i1 = __dp4a(static_cast<int>((qs[s].y >> 4) & 0x0f0f0f0fu) | k1, qb.y, i1);
                i1 = __dp4a(static_cast<int>((qs[s].z >> 4) & 0x0f0f0f0fu) | k2, qb.z, i1);
                i1 = __dp4a(static_cast<int>((qs[s].w >> 4) & 0x0f0f0f0fu) | k3, qb.w, i1);
            }
            float a = acc[s];
            a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0, ds.x), a);
            a = __fmaf_rn(-mm0, ss.x, a);
            a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1, ds.y), a);
            a = __fmaf_rn(-mm1, ss.y, a);
            acc[s] = a;
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) { acc[s] = dm_butterfly(acc[s]); }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < intermediate) {
                dst[row] = valid ? swiglu(acc[r], acc[R + r]) : __float2bfloat16(0.0f);
            }
        }
    }
}


template <int T>
__global__ __launch_bounds__(512, 2) void ggml_decode_a8_gate_up_kernel(
    const __nv_bfloat16* x, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, int top_k, int experts, ExpertSubsetKind subset_kind,
    const std::int32_t* mask, __nv_bfloat16* products, int tile) {
    extern __shared__ __align__(16) std::uint8_t a8_up_smem[];
    auto* qimg = reinterpret_cast<std::int8_t*>(a8_up_smem);
    auto* dimg = reinterpret_cast<float*>(qimg + hidden);
    auto* simg = dimg + hidden / 32;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int warp  = int(threadIdx.x) >> 5;
    const int lane  = int(threadIdx.x) & 31;
    a8_quantize_row(x + std::size_t(token) * std::size_t(hidden), hidden, qimg, dimg, simg);
    __syncthreads();
    const int expert = ids[route];
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* gb = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* ub = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    __nv_bfloat16* dst = products + std::size_t(route) * std::size_t(intermediate);
    const int nsb      = hidden / 256;
    const int sbl      = lane >> 3;
    const int hf       = (lane >> 2) & 1;
    const int g        = lane & 3;
    const int sh       = (g & 1) * 16;
    const bool hi      = g >= 2;
    const int warps    = int(blockDim.x) >> 5;
    if (warps == 0) { return; }
    const int rows_per_warp = tile / warps > 0 ? tile / warps : 1;
    constexpr int kR = 4;
    for (int c = 0; c < rows_per_warp; c += kR) {
        const int rows  = min(kR, rows_per_warp - c);
        const int first = blockIdx.x * tile + warp * rows_per_warp + c;
        float acc[2 * kR];
#pragma unroll
        for (int s = 0; s < 2 * kR; ++s) { acc[s] = 0.0f; }
        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            const int sb = sb0 + sbl;
            if (sb >= nsb) { continue; }
            const int blk = 8 * sb + 2 * g;
            const int4 qa = *reinterpret_cast<const int4*>(qimg + std::size_t(32) * blk + 16 * hf);
            const int4 qb =
                *reinterpret_cast<const int4*>(qimg + std::size_t(32) * (blk + 1) + 16 * hf);
            const float2 ds = *reinterpret_cast<const float2*>(dimg + blk);
            const float2 ss = *reinterpret_cast<const float2*>(simg + blk);
            if (!valid) { continue; }
#pragma unroll
            for (int s = 0; s < 2 * kR; ++s) {
                const int r = s < kR ? s : s - kR;
                if (r >= rows) { continue; }
                const bool is_up = s >= kR;
                const int i      = first + r;
                const std::uint8_t* rowp =
                    (is_up ? ub : gb) +
                    std::size_t(i) * std::size_t(is_up ? up_row : gate_row);
                const std::uint8_t* p;
                unsigned dd, w0, w1, w2;
                int qs0, qs1, qs2, qs3;
                const std::uint8_t* qsv;
                if constexpr (T == 0) {
                    p   = rowp + std::size_t(144) * sb;
                    dd  = *reinterpret_cast<const unsigned*>(p);
                    w0  = *reinterpret_cast<const unsigned*>(p + 4);
                    w1  = *reinterpret_cast<const unsigned*>(p + 8);
                    w2  = *reinterpret_cast<const unsigned*>(p + 12);
                    qsv = p + 16 + 32 * g + 16 * hf;
                    const int4 q4 = *reinterpret_cast<const int4*>(qsv);
                    qs0 = q4.x; qs1 = q4.y; qs2 = q4.z; qs3 = q4.w;
                } else {
                    p   = rowp + std::size_t(176) * sb;
                    dd  = *reinterpret_cast<const unsigned*>(p);
                    w0  = *reinterpret_cast<const unsigned*>(p + 4);
                    w1  = *reinterpret_cast<const unsigned*>(p + 8);
                    w2  = *reinterpret_cast<const unsigned*>(p + 12);
                    qsv = p + 48 + 32 * g + 16 * hf;
                    const int4 q4 = *reinterpret_cast<const int4*>(qsv);
                    qs0 = q4.x; qs1 = q4.y; qs2 = q4.z; qs3 = q4.w;
                }
                const unsigned a0 = w0 >> sh, a1 = w1 >> sh, a2 = w2 >> sh;
                const float d     = a8_h2f(dd & 0xffffu);
                const float dmin  = a8_h2f(dd >> 16);
                const unsigned scp =
                    hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
                const unsigned mnp =
                    hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
                const float dsc0 = d * static_cast<float>(scp & 0xffu);
                const float dsc1 = d * static_cast<float>((scp >> 8) & 0xffu);
                const float mm0  = hf == 0 ? dmin * static_cast<float>(mnp & 0xffu) : 0.0f;
                const float mm1  = hf == 0 ? dmin * static_cast<float>((mnp >> 8) & 0xffu) : 0.0f;
                int i0, i1;
                if constexpr (T == 0) {
                    i0 = __dp4a(static_cast<int>(qs0 & 0x0f0f0f0fu), qa.x, 0);
                    i0 = __dp4a(static_cast<int>(qs1 & 0x0f0f0f0fu), qa.y, i0);
                    i0 = __dp4a(static_cast<int>(qs2 & 0x0f0f0f0fu), qa.z, i0);
                    i0 = __dp4a(static_cast<int>(qs3 & 0x0f0f0f0fu), qa.w, i0);
                    i1 = __dp4a(static_cast<int>((qs0 >> 4) & 0x0f0f0f0fu), qb.x, 0);
                    i1 = __dp4a(static_cast<int>((qs1 >> 4) & 0x0f0f0f0fu), qb.y, i1);
                    i1 = __dp4a(static_cast<int>((qs2 >> 4) & 0x0f0f0f0fu), qb.z, i1);
                    i1 = __dp4a(static_cast<int>((qs3 >> 4) & 0x0f0f0f0fu), qb.w, i1);
                } else {
                    const std::uint8_t* qh = p + 16 + 16 * hf;
                    const int4 h4 = *reinterpret_cast<const int4*>(qh);
                    const int hbit0 = 2 * g;
                    const int hbit1 = 2 * g + 1;
                    const int h0 = static_cast<int>(((static_cast<unsigned>(h4.x) >> hbit0) & 0x01010101u) << 4);
                    const int h1 = static_cast<int>(((static_cast<unsigned>(h4.y) >> hbit0) & 0x01010101u) << 4);
                    const int h2 = static_cast<int>(((static_cast<unsigned>(h4.z) >> hbit0) & 0x01010101u) << 4);
                    const int h3 = static_cast<int>(((static_cast<unsigned>(h4.w) >> hbit0) & 0x01010101u) << 4);
                    const int k0 = static_cast<int>(((static_cast<unsigned>(h4.x) >> hbit1) & 0x01010101u) << 4);
                    const int k1 = static_cast<int>(((static_cast<unsigned>(h4.y) >> hbit1) & 0x01010101u) << 4);
                    const int k2 = static_cast<int>(((static_cast<unsigned>(h4.z) >> hbit1) & 0x01010101u) << 4);
                    const int k3 = static_cast<int>(((static_cast<unsigned>(h4.w) >> hbit1) & 0x01010101u) << 4);
                    i0 = __dp4a(static_cast<int>(qs0 & 0x0f0f0f0fu) | h0, qa.x, 0);
                    i0 = __dp4a(static_cast<int>(qs1 & 0x0f0f0f0fu) | h1, qa.y, i0);
                    i0 = __dp4a(static_cast<int>(qs2 & 0x0f0f0f0fu) | h2, qa.z, i0);
                    i0 = __dp4a(static_cast<int>(qs3 & 0x0f0f0f0fu) | h3, qa.w, i0);
                    i1 = __dp4a(static_cast<int>((qs0 >> 4) & 0x0f0f0f0fu) | k0, qb.x, 0);
                    i1 = __dp4a(static_cast<int>((qs1 >> 4) & 0x0f0f0f0fu) | k1, qb.y, i1);
                    i1 = __dp4a(static_cast<int>((qs2 >> 4) & 0x0f0f0f0fu) | k2, qb.z, i1);
                    i1 = __dp4a(static_cast<int>((qs3 >> 4) & 0x0f0f0f0fu) | k3, qb.w, i1);
                }
                float a = acc[s];
                a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0, ds.x), a);
                a = __fmaf_rn(-mm0, ss.x, a);
                a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1, ds.y), a);
                a = __fmaf_rn(-mm1, ss.y, a);
                acc[s] = a;
            }
        }
#pragma unroll
        for (int s = 0; s < 2 * kR; ++s) {
            float v = acc[s];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            acc[s] = v;
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            if (r < rows) {
                const int i = first + r;
                if (lane == 0) {
                    dst[i] = valid ? swiglu(acc[r], acc[kR + r]) : __float2bfloat16(0.0f);
                }
            }
        }
    }
}


template <int T>
__global__ __launch_bounds__(512, 2) void ggml_decode_a8_down_kernel(
    const __nv_bfloat16* products, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, const float* coefficients, int top_k, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, void* out_any, int out_fp32,
    int add_residual, int tile) {
    extern __shared__ __align__(16) std::uint8_t a8_down_smem[];
    auto* slot_list  = reinterpret_cast<std::int32_t*>(a8_down_smem);
    auto* nvalid_ptr = slot_list + top_k;
    const int blocks = intermediate / 32;
    auto* qimg       = reinterpret_cast<std::int8_t*>(nvalid_ptr + 2);
    auto* dimg       = reinterpret_cast<float*>(qimg + std::size_t(top_k) * blocks * 32);
    auto* simg       = dimg + std::size_t(top_k) * blocks;
    const int token  = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    if (tid == 0) {
        int n = 0;
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = ids[token * top_k + slot];
            if (expert >= 0 && expert < experts && participates(subset_kind, mask, expert)) {
                slot_list[n++] = slot;
            }
        }
        *nvalid_ptr = n;
    }
    __syncthreads();
    const int nvalid = *nvalid_ptr;
    for (int idx = tid; idx < nvalid * blocks; idx += blockDim.x) {
        const int slot = slot_list[idx / blocks];
        const int b    = idx - (idx / blocks) * blocks;
        const __nv_bfloat16* src =
            products + (std::size_t(token) * top_k + slot) * std::size_t(intermediate) + b * 32;
        a8_quantize_block32(src, qimg + std::size_t(idx) * 32, dimg + idx, simg + idx);
    }
    __syncthreads();
    const int d0   = blockIdx.x * tile;
    const int rows = min(tile, hidden - d0);
    const int d    = d0 + warp;
    if (d < d0 + rows) {
        float acc = 0.0f;
        for (int idx = 0; idx < nvalid; ++idx) {
            const int slot   = slot_list[idx];
            const int expert = ids[token * top_k + slot];
            const float coef = coefficients != nullptr ? coefficients[token * top_k + slot] : 1.0f;
            int64_t down_row = 0;
            const std::uint8_t* r = expert_base(banks.down, expert, down_row);
            float v               = 0.0f;
            if (lane < blocks) {
                v = a8_group_dot<T>(r + std::size_t(d) * std::size_t(down_row), lane,
                                    qimg + std::size_t(idx) * blocks * 32 + std::size_t(lane) * 32,
                                    dimg[std::size_t(idx) * blocks + lane],
                                    simg[std::size_t(idx) * blocks + lane]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            v   = __shfl_sync(0xffffffffu, v, 0);
            acc = fmaf(coef, v, acc);
        }
        if (lane == 0) {
            const std::size_t at = std::size_t(token) * std::size_t(hidden) + std::size_t(d);
            if (out_fp32) {
                float* out_f32 = static_cast<float*>(out_any);
                out_f32[at]    = add_residual ? out_f32[at] + acc : acc;
            } else {
                __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
                out_bf16[at] = add_residual
                                   ? __float2bfloat16(__bfloat162float(out_bf16[at]) + acc)
                                   : __float2bfloat16(acc);
            }
        }
    }
}


// ---- split-K prototype for the token gate/up pass ----------------------------------------------
// The decode gate/up kernel is one launch of `intermediate/tile * routes` CTAs, i.e. one CTA per SM
// on this box, and each warp walks a row's K serially: the measured 75-100 us per layer is a
// memory-level-parallelism bound, not an instruction bound (audit 221). This prototype splits K
// across `ksplit` CTAs per row tile (each computes f32 partial sums for its half/quarter), then a
// combine kernel adds the partials in ascending split order and applies SiLU(g)*u. It changes the
// decode summation order on purpose (new decode baseline must be recorded; prefill/PPL is untouched
// because it uses the grouped path), and is env-gated for A/B.

// ---- wide-load row dot (numerically identical to the scalar form) -------------------------------
// The scalar group dot reads the 32-quant window one byte at a time inside the fmaf loop, so every
// value waits on an L1/L2 access: this is the per-byte latency the split-K/tiling experiments could
// not remove (audit 222). The wide form fetches the whole window with int4 loads first and then runs
// exactly the same code/fmaf/sum sequence from registers, so the arithmetic and its order are the
// same and the decode gate stays bit-identical.
template <int T>
__device__ __forceinline__ float ggml_group_dot32_wide(const std::uint8_t* row, int group,
                                                       const __nv_bfloat16* x) noexcept {
    float xv[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) { xv[j] = __bfloat162float(x[j]); }
    const int block = group >> 3;
    const int gb    = group & 7;
    if constexpr (T == 0 || T == 1) {
        const int bytes          = T == 0 ? 144 : 176;
        const std::uint8_t* base = row + std::size_t(block) * std::size_t(bytes);
        const float d            = ggml_half_at(base);
        const float mn           = ggml_half_at(base + 2);
        int sc = 0, m = 0;
        ggml_scale_min(gb, base + 4, sc, m);
        const std::uint8_t* q = base + (T == 0 ? 16 : 48) + 32 * (gb >> 1);
        const int4 w0 = *reinterpret_cast<const int4*>(q);
        const int4 w1 = *reinterpret_cast<const int4*>(q + 16);
        unsigned words[8] = {static_cast<unsigned>(w0.x), static_cast<unsigned>(w0.y),
                             static_cast<unsigned>(w0.z), static_cast<unsigned>(w0.w),
                             static_cast<unsigned>(w1.x), static_cast<unsigned>(w1.y),
                             static_cast<unsigned>(w1.z), static_cast<unsigned>(w1.w)};
        unsigned hwords[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if constexpr (T == 1) {
            const std::uint8_t* qh = base + 16;
            const int4 h0 = *reinterpret_cast<const int4*>(qh);
            const int4 h1 = *reinterpret_cast<const int4*>(qh + 16);
            hwords[0] = static_cast<unsigned>(h0.x);
            hwords[1] = static_cast<unsigned>(h0.y);
            hwords[2] = static_cast<unsigned>(h0.z);
            hwords[3] = static_cast<unsigned>(h0.w);
            hwords[4] = static_cast<unsigned>(h1.x);
            hwords[5] = static_cast<unsigned>(h1.y);
            hwords[6] = static_cast<unsigned>(h1.z);
            hwords[7] = static_cast<unsigned>(h1.w);
        }
        float acc = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int code = static_cast<int>((words[l >> 2] >> (8 * (l & 3) + 4 * (gb & 1))) & 0x0f);
            if constexpr (T == 1) {
                code |= static_cast<int>((hwords[l >> 2] >> (8 * (l & 3) + gb)) & 1) << 4;
            }
            const float xl = xv[l];
            acc            = fmaf(static_cast<float>(code), xl, acc);
            sum += xl;
        }
        return (d * static_cast<float>(sc)) * acc - (mn * static_cast<float>(m)) * sum;
    } else {
        const std::uint8_t* base = row + std::size_t(block) * 210u;
        const float d            = ggml_half_at(base + 208);
        const int half           = gb >> 2;
        const int qg             = gb & 3;
        const std::uint8_t* ql   = base + 64 * half;
        const std::uint8_t* qh   = base + 128 + 32 * half;
        const std::int8_t* sc    = reinterpret_cast<const std::int8_t*>(base + 192 + 8 * half);
        const int shift          = qg < 2 ? 0 : 4;
        const int byte_off       = 32 * (qg & 1);
        const int4 l0 = *reinterpret_cast<const int4*>(ql + byte_off);
        const int4 l1 = *reinterpret_cast<const int4*>(ql + byte_off + 16);
        const int4 h0 = *reinterpret_cast<const int4*>(qh);
        const int4 h1 = *reinterpret_cast<const int4*>(qh + 16);
        unsigned lw[8] = {static_cast<unsigned>(l0.x), static_cast<unsigned>(l0.y),
                          static_cast<unsigned>(l0.z), static_cast<unsigned>(l0.w),
                          static_cast<unsigned>(l1.x), static_cast<unsigned>(l1.y),
                          static_cast<unsigned>(l1.z), static_cast<unsigned>(l1.w)};
        unsigned hw[8] = {static_cast<unsigned>(h0.x), static_cast<unsigned>(h0.y),
                          static_cast<unsigned>(h0.z), static_cast<unsigned>(h0.w),
                          static_cast<unsigned>(h1.x), static_cast<unsigned>(h1.y),
                          static_cast<unsigned>(h1.z), static_cast<unsigned>(h1.w)};
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int low  = static_cast<int>((lw[l >> 2] >> (8 * (l & 3) + shift)) & 0x0f);
            const int high = static_cast<int>((hw[l >> 2] >> (8 * (l & 3) + 2 * qg)) & 0x03);
            int code       = (low | (high << 4)) - 32;
            const float xl = xv[l];
            if (l < 16) {
                lo = fmaf(static_cast<float>(code), xl, lo);
            } else {
                hi = fmaf(static_cast<float>(code), xl, hi);
            }
        }
        const float s0 = static_cast<float>(sc[2 * qg]);
        const float s1 = static_cast<float>(sc[2 * qg + 1]);
        return d * (s0 * lo + s1 * hi);
    }
}

template <int T>
__device__ __forceinline__ float ggml_row_dot_v2_wide(const std::uint8_t* row,
                                                      const __nv_bfloat16* x, int k,
                                                      int lane) noexcept {
    const int groups = k / 32;
    float acc        = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        acc += ggml_group_dot32_wide<T>(row, g, x + std::size_t(g) * 32);
    }
    return native_q8g::warp_sum(acc);
}


template <int T>
__device__ __forceinline__ float ggml_row_dot_v2_range(const std::uint8_t* row,
                                                       const __nv_bfloat16* x, int lane,
                                                       int group_begin, int group_end) noexcept {
    float acc = 0.0f;
    for (int g = group_begin + lane; g < group_end; g += 32) {
        acc += ggml_group_dot32<T>(row, g, x + std::size_t(g) * 32);
    }
    return native_q8g::warp_sum(acc);
}

template <int T>
__global__ __launch_bounds__(512, 2) void ggml_decode_splitk_gate_up_kernel(
    const __nv_bfloat16* x, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, int top_k, int experts, ExpertSubsetKind subset_kind,
    const std::int32_t* mask, float* partial, int tile, int ksplit) {
    extern __shared__ __align__(16) std::uint8_t splitk_up_smem[];
    auto* xs        = reinterpret_cast<__nv_bfloat16*>(splitk_up_smem);
    const int route = blockIdx.y / ksplit;
    const int split = blockIdx.y - route * ksplit;
    const int token = route / top_k;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    for (int i = tid; i < hidden; i += blockDim.x) {
        xs[i] = x[std::size_t(token) * std::size_t(hidden) + i];
    }
    __syncthreads();
    const int expert = ids[route];
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* g = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* u = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    const int chunk_groups = (hidden / ksplit) / 32;
    const int group_begin  = split * chunk_groups;
    const int group_end    = group_begin + chunk_groups;
    const int begin        = blockIdx.x * tile;
    const int end          = min(begin + tile, intermediate);
    const int warps        = int(blockDim.x) >> 5;
    const int rows_w       = tile / warps > 0 ? tile / warps : 1;
#pragma unroll
    for (int t = 0; t < rows_w; ++t) {
        const int i = begin + warp + warps * t;
        if (i >= end) { break; }
        float gv = 0.0f, uv = 0.0f;
        if (valid) {
            gv = ggml_row_dot_v2_range<T>(g + std::size_t(i) * std::size_t(gate_row), xs, lane,
                                          group_begin, group_end);
            uv = ggml_row_dot_v2_range<T>(u + std::size_t(i) * std::size_t(up_row), xs, lane,
                                          group_begin, group_end);
        }
        if (lane == 0) {
            float* dst = partial +
                         ((std::size_t(route) * std::size_t(intermediate) + std::size_t(i)) * 2) *
                             std::size_t(ksplit) +
                         std::size_t(split) * 2;
            dst[0] = gv;
            dst[1] = uv;
        }
    }
}

__global__ void ggml_decode_splitk_combine_kernel(const float* partial, int total_rows,
                                                  int ksplit, __nv_bfloat16* products) {
    const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_rows) { return; }
    float g = 0.0f, u = 0.0f;
    const float* base = partial + std::size_t(idx) * 2 * std::size_t(ksplit);
    for (int s = 0; s < ksplit; ++s) {
        g += base[s * 2];
        u += base[s * 2 + 1];
    }
    products[std::size_t(idx)] = swiglu(g, u);
}


template <int T>
__global__ __launch_bounds__(512, 2) void ggml_decode_gate_up_kernel(const __nv_bfloat16* x, int hidden, int intermediate,
                                           ExpertBanks banks, const std::int32_t* ids, int top_k,
                                           int experts, ExpertSubsetKind subset_kind,
                                           const std::int32_t* mask, __nv_bfloat16* products, int debug, int tile, int wide) {
    extern __shared__ __align__(16) std::uint8_t decode_up_smem[];
    auto* xs          = reinterpret_cast<__nv_bfloat16*>(decode_up_smem);
    const int route   = blockIdx.y;
    const int token   = route / top_k;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    for (int i = tid; i < hidden; i += blockDim.x) {
        xs[i] = x[std::size_t(token) * std::size_t(hidden) + i];
    }
    __syncthreads();
    const int expert = ids[route];
    const bool valid =
        expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* g = valid ? expert_base(banks.gate, expert, gate_row) : nullptr;
    const std::uint8_t* u = valid ? expert_base(banks.up, expert, up_row) : nullptr;
    __nv_bfloat16* dst = products + std::size_t(route) * std::size_t(intermediate);
    const int begin    = blockIdx.x * tile;
    const int end      = min(begin + tile, intermediate);
    const int warps    = int(blockDim.x) >> 5;
    const int rows_w   = tile / warps;
#pragma unroll
    for (int t = 0; t < rows_w; ++t) {
        const int i = begin + warp + warps * t;
        if (i >= end) { break; }
        float gv = 0.0f, uv = 0.0f;
        if (valid) {
            gv = ggml_row_dot_v2<T>(g + std::size_t(i) * std::size_t(gate_row), xs, hidden, lane);
            uv = ggml_row_dot_v2<T>(u + std::size_t(i) * std::size_t(up_row), xs, hidden, lane);
        }
        if (lane == 0) {
            dst[i] = valid ? swiglu(gv, uv) : __float2bfloat16(0.0f);
        }
        if (debug != 0 && valid && route == 0 && blockIdx.x == 0 && warp == 0 && i == begin) {
            const std::uint8_t* r0 = g;
            const int groups       = hidden / 32;
            int bad                = 0;
            for (int gg = lane; gg < groups; gg += 32) {
                const float mine = ggml_group_dot32<T>(r0, gg, xs + std::size_t(gg) * 32);
                const std::uint8_t* blockp =
                    r0 + std::size_t(gg / banks.gate.groups_per_block) *
                             std::size_t(banks.gate.type_bytes);
                const float ref = dot32_at(banks.gate.type, blockp,
                                           gg % banks.gate.groups_per_block,
                                           load_x32(xs + std::size_t(gg) * 32));
                if (fabsf(mine - ref) > 1.0e-2f) {
                    if (bad < 3) {
                        printf("[v2chk] T=%d g=%d mine=%.6f ref=%.6f\n", T, gg, mine, ref);
                    }
                    ++bad;
                }
            }
            if (bad != 0) { printf("[v2chk] T=%d bad_groups=%d of %d\n", T, bad, groups); }
        }
    }
}

// Two rows at once for a short-K dot: the low half of the warp owns row A's groups, the high half
// row B's, so a 16-group row keeps every lane busy instead of idling half the warp.
template <int T>
__device__ __forceinline__ void ggml_row_dot_v2_pair(const std::uint8_t* row_a,
                                                     const std::uint8_t* row_b,
                                                     const __nv_bfloat16* x, int k, int lane,
                                                     float& va, float& vb) noexcept {
    const int groups  = k / 32;
    const bool second = lane >= 16;
    const int g0      = lane & 15;
    float acc         = 0.0f;
    for (int g = g0; g < groups; g += 16) {
        acc += ggml_group_dot32<T>(second ? row_b : row_a, g, x + std::size_t(g) * 32);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    va = __shfl_sync(0xffffffffu, acc, 0);
    vb = __shfl_sync(0xffffffffu, acc, 16);
}

template <int T>
__global__ __launch_bounds__(512, 2) void ggml_decode_down_kernel(
    const __nv_bfloat16* products, int hidden, int intermediate, ExpertBanks banks,
    const std::int32_t* ids, const float* coefficients, int top_k, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, void* out_any, int out_fp32,
    int add_residual, int debug, int tile, int wide) {
    extern __shared__ __align__(16) std::uint8_t decode_down_smem[];
    auto* slot_list  = reinterpret_cast<std::int32_t*>(decode_down_smem);
    auto* nvalid_ptr = slot_list + top_k;
    const int token  = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    if (tid == 0) {
        int n = 0;
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = ids[token * top_k + slot];
            if (expert >= 0 && expert < experts && participates(subset_kind, mask, expert)) {
                slot_list[n++] = slot;
            }
        }
        *nvalid_ptr = n;
    }
    __syncthreads();
    const int nvalid = *nvalid_ptr;
    const int d0     = blockIdx.x * tile;
    const int rows   = min(tile, hidden - d0);
    const int d      = d0 + warp;
    float acc        = 0.0f;
    if (d < d0 + rows) {
        for (int idx = 0; idx < nvalid; ++idx) {
            const int slot   = slot_list[idx];
            const int expert = ids[token * top_k + slot];
            const float coef = coefficients != nullptr ? coefficients[token * top_k + slot] : 1.0f;
            int64_t down_row = 0;
            const std::uint8_t* r = expert_base(banks.down, expert, down_row);
            const __nv_bfloat16* hrow =
                products + (std::size_t(token) * top_k + slot) * std::size_t(intermediate);
            const float v = ggml_row_dot_v2<T>(r + std::size_t(d) * std::size_t(down_row), hrow,
                                               intermediate, lane);
            acc = fmaf(coef, v, acc);
        }
    }
    if (lane == 0 && d < d0 + rows) {
        const std::size_t at = std::size_t(token) * std::size_t(hidden) + std::size_t(d);
        if (out_fp32) {
            float* out_f32 = static_cast<float*>(out_any);
            out_f32[at]    = add_residual ? out_f32[at] + acc : acc;
        } else {
            __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_any);
            out_bf16[at] = add_residual
                               ? __float2bfloat16(__bfloat162float(out_bf16[at]) + acc)
                               : __float2bfloat16(acc);
        }
    }
}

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
    // P4.4g probe: one lane per route counts whether this route's expert is served from the host tier.
    // Off by default; the branch is a single device-global load.
    if (g_host_route_probe_on != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        const bool on_host = banks.gate.host_flags != nullptr && expert >= 0 && expert < experts &&
                             banks.gate.host_flags[expert] != 0;
        atomicAdd(&g_host_route_probe_total, 1ull);
        if (on_host) { atomicAdd(&g_host_route_probe_host, 1ull); }
    }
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

// Two row dots from DIFFERENT slots in flight: unlike `warp_row_dot_two` the dots do not share an
// activation, so each keeps its own x pointer, but each lane still walks its groups in the same
// lane order and the shuffle trees are the same, so both values are bit for bit what two serial
// `warp_row_dot` calls produce. This is the decode down pass's ILP lever: K = intermediate = 640
// is 20 groups over 32 lanes, so one dot is one dependent chain plus a 5-step shuffle; two slots'
// chains interleave and the slot loop's serial depth halves. The caller folds the two values with
// the same fused multiply adds in the same slot order (`__fmaf_rn`, matching the serial statement's
// sm_89 SASS FFMA), so the sum is unchanged to the last bit.
__device__ __forceinline__ void warp_row_dot_two_slots(int type, const std::uint8_t* row_a,
                                                       const std::uint8_t* row_b,
                                                       const __nv_bfloat16* xa,
                                                       const __nv_bfloat16* xb, int k,
                                                       int groups_per_block, int type_bytes,
                                                       float& va, float& vb) {
    const int lane   = threadIdx.x & 31;
    const int groups = k / 32;
    float a          = 0.0f;
    float b          = 0.0f;
    for (int group = lane; group < groups; group += 32) {
        const std::size_t block = std::size_t(group / groups_per_block) * std::size_t(type_bytes);
        a += dot32_at(type, row_a + block, group % groups_per_block,
                      load_x32(xa + std::size_t(group) * 32));
        b += dot32_at(type, row_b + block, group % groups_per_block,
                      load_x32(xb + std::size_t(group) * 32));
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
                                          const std::int32_t* route_index, int down_ilp) {
    const int token = blockIdx.y;
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int begin = blockIdx.x * tile;
    const int end   = min(begin + tile, hidden);
    // Opt-in (NINFER_MOE_DOWN_ILP, decided on the host): two slots' dots in flight. Bit-exact by
    // construction - each dot keeps warp_row_dot's lane->group map and shuffle tree, and the two
    // values are folded with the same slot-ordered fused multiply adds the serial loop performs
    // (`__fmaf_rn` is the FFMA the serial statement compiles to). Default off: one-binary A/B.
    for (int d = begin + warp; d < end; d += warps) {
        float acc = 0.0f;
        if (down_ilp != 0) {
            const std::size_t base = std::size_t(token) * std::size_t(top_k);
            int slot = 0;
            for (; slot + 1 < top_k; slot += 2) {
                const int expert_a = ids[base + slot];
                const int expert_b = ids[base + slot + 1];
                const bool valid_a = expert_a >= 0 && expert_a < experts &&
                                     participates(subset_kind, mask, expert_a);
                const bool valid_b = expert_b >= 0 && expert_b < experts &&
                                     participates(subset_kind, mask, expert_b);
                if (!valid_a && !valid_b) { continue; }
                if (valid_a && valid_b) {
                    int64_t row_a          = 0;
                    int64_t row_b          = 0;
                    const std::uint8_t* ra = expert_base(banks.down, expert_a, row_a);
                    const std::uint8_t* rb = expert_base(banks.down, expert_b, row_b);
                    const std::size_t pa =
                        route_index != nullptr ? std::size_t(route_index[base + slot]) : base + slot;
                    const std::size_t pb =
                        route_index != nullptr ? std::size_t(route_index[base + slot + 1])
                                               : base + slot + 1;
                    float va = 0.0f;
                    float vb = 0.0f;
                    warp_row_dot_two_slots(
                        banks.down.type, ra + std::size_t(d) * std::size_t(row_a),
                        rb + std::size_t(d) * std::size_t(row_b),
                        products + pa * std::size_t(intermediate),
                        products + pb * std::size_t(intermediate), intermediate,
                        banks.down.groups_per_block, banks.down.type_bytes, va, vb);
                    acc = __fmaf_rn(coefficients[base + slot], va, acc);
                    acc = __fmaf_rn(coefficients[base + slot + 1], vb, acc);
                    continue;
                }
                const int expert = valid_a ? expert_a : expert_b;
                const int use    = valid_a ? slot : slot + 1;
                int64_t down_row = 0;
                const std::uint8_t* r = expert_base(banks.down, expert, down_row);
                const std::size_t packed = route_index != nullptr
                                               ? std::size_t(route_index[base + use])
                                               : base + use;
                acc = __fmaf_rn(coefficients[base + use],
                                warp_row_dot(banks.down.type,
                                             r + std::size_t(d) * std::size_t(down_row),
                                             products + packed * std::size_t(intermediate),
                                             intermediate, banks.down.groups_per_block,
                                             banks.down.type_bytes),
                                acc);
            }
            if (slot < top_k) {
                const int expert = ids[base + slot];
                if (expert >= 0 && expert < experts && participates(subset_kind, mask, expert)) {
                    int64_t down_row = 0;
                    const std::uint8_t* r = expert_base(banks.down, expert, down_row);
                    const std::size_t packed = route_index != nullptr
                                                   ? std::size_t(route_index[base + slot])
                                                   : base + slot;
                    acc = __fmaf_rn(coefficients[base + slot],
                                    warp_row_dot(banks.down.type,
                                                 r + std::size_t(d) * std::size_t(down_row),
                                                 products + packed * std::size_t(intermediate),
                                                 intermediate, banks.down.groups_per_block,
                                                 banks.down.type_bytes),
                                    acc);
                }
            }
        } else {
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
    __shared__ std::int32_t columns[kGroupedTopKCapacity];
    __shared__ float weights[kGroupedTopKCapacity];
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

// --- the down pass on int8 tensor cores (ledger 107) -------------------------------------------
//
// The scalar pass above stopped at 42.9 ms/layer at 3493 columns because its dot costs 7.4 lane
// instructions per MAC (ledger 106 D: `sm__inst_executed` 560.4 M for 2.43 GMAC, `sm__throughput`
// 26.4%, 8.7 cycles of warp latency per issued instruction) while the byte side was already done
// (215.7 MB/layer, 5.03 GB/s of a 22.7 GB/s link). 20 ms needs 2.82 TMAC/s and the scalar dot holds
// 1.31, so the arithmetic had to change rather than be nudged.
//
// What runs here is the reference's shape (strata `engine/src/prefill/moe_fused_iq.cu:849-863`,
// `:1341-1419`): a work item is one expert's run of up to `columns` routes against a block of
// kDownMmaRows down rows; the expert's encoded down rows are read ONCE (the 64 rows are contiguous)
// and decoded out of shared into mma A fragments one k64 stage ahead, and every route of the run
// multiplies against that copy; the products land per route in `contrib` with no cross-route
// accumulation, so the reduce kernel above (slot-ordered fused multiply add) is unchanged.
//
// This is deliberately NOT bit-exact with the scalar pass, and the decision to accept that is
// ledger 107's: `mma.sync m16n8k32` sums 32 products in one int32 (C preloaded with 1.5*2^23, the
// reference's 0x4B400000, so the int32 dot converts to a float by dropping the bias - `:107-116`),
// where the scalar pass ran 32 float fmas and rounded 32 times. The integer dot is exact; the
// difference is the per-32-value folding order the scales are applied in.
constexpr int kDownMmaRows    = 64;  // down rows of the slice one block covers (four m16 tiles)
constexpr int kDownMmaRoutes  = 64;  // routes one job holds (eight n8 tiles, one per warp)
constexpr int kDownMmaStage   = 64;  // k values staged per step: two k32 mma steps
constexpr int kDownMmaPitch   = 80;  // shared bytes a staged row occupies: 64 codes + 16 (bank spread)
constexpr int kDownMmaThreads = 256;
constexpr unsigned kMmaMagic  = 0x4B400000u;  // the bits of 1.5 * 2^23
constexpr float kMmaMagicF    = 12582912.0f;

__device__ __forceinline__ float mma_bias(int c) noexcept {
    return __int_as_float(c) - kMmaMagicF;
}

// Q2_0: 64 values to a block, 18 bytes {fp16 d; 16 bytes of 2-bit codes, four to a byte in value
// order}. Sixteen values are one 32-bit read of codes; each code becomes `code - 1` in an int8 byte.
// The transposition is the same one the scalar `dot32<3>` walks (`(code) - 1` per value), only done
// four values at a time: bytes 0-3 of the word hold values 0-15 in bit pairs, so the four 2-bit
// planes are split by shifts and re-interleaved with byte permutes. The row bytes are read out of the
// block's shared copy, never from the bank: a host-served expert is not in any cache, and the first
// version of this kernel read four bytes at a time straight from it (measured 1.75 GB/s, worse than
// the scalar pass's 6.9 - ledger 107).
__device__ __forceinline__ uint4 decode_q2_0_16(const std::uint8_t* row, int k, float& scale) noexcept {
    const std::uint8_t* block = row + std::size_t(k >> 6) * 18u;
    const std::uint32_t w     = load_u32(block + 2 + ((k & 63) >> 2));
    const std::uint32_t c0    = w & 0x03030303u;
    const std::uint32_t c1    = (w >> 2) & 0x03030303u;
    const std::uint32_t c2    = (w >> 4) & 0x03030303u;
    const std::uint32_t c3    = (w >> 6) & 0x03030303u;
    uint4 v;
    v.x = std::uint32_t(__vsubss4(int(__byte_perm(__byte_perm(c0, c1, 0x0040),
                                                  __byte_perm(c2, c3, 0x0040), 0x5410)),
                                  0x01010101));
    v.y = std::uint32_t(__vsubss4(int(__byte_perm(__byte_perm(c0, c1, 0x0051),
                                                  __byte_perm(c2, c3, 0x0051), 0x5410)),
                                  0x01010101));
    v.z = std::uint32_t(__vsubss4(int(__byte_perm(__byte_perm(c0, c1, 0x0062),
                                                  __byte_perm(c2, c3, 0x0062), 0x5410)),
                                  0x01010101));
    v.w = std::uint32_t(__vsubss4(int(__byte_perm(__byte_perm(c0, c1, 0x0073),
                                                  __byte_perm(c2, c3, 0x0073), 0x5410)),
                                  0x01010101));
    scale = half_at(block);
    return v;
}

// Eight nibbles through the 16-entry int8 table: `lo` is the four low nibbles' values in byte order,
// `hi` the four high ones'. Same form as the reference's `table16` (moe_fused_iq.cu:494-505).
__device__ __forceinline__ void nib8(std::uint32_t q4, const std::uint32_t (&t)[4], std::uint32_t& lo,
                                     std::uint32_t& hi) noexcept {
    const std::uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    std::uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::uint32_t sh = 16u * std::uint32_t(i);
        const std::uint32_t l  = __byte_perm(t[0], t[1], q4 >> sh);
        const std::uint32_t h  = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i]                 = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

__device__ __forceinline__ void iq4nl_table(std::uint32_t (&t)[4]) noexcept {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        t[i >> 2] |= std::uint32_t(std::uint8_t(kIq4nlValues[i])) << (8 * (i & 3));
    }
}

// IQ4_NL: 32 values to a block, 18 bytes {fp16 d; 16 bytes of nibbles}. Value j is the low nibble of
// byte j and value j + 16 its high nibble, which is the layout the scalar `dot32<4>` reads. Sixteen
// consecutive values are therefore the SAME sixteen bytes' low nibbles (first half of the block) or
// their high nibbles (second half), so a thread writes one sixteen-byte span either way.
__device__ __forceinline__ void decode_iq4nl_16(const std::uint8_t* row, int k,
                                                const std::uint32_t (&t)[4], std::int8_t* dst,
                                                float& scale) noexcept {
    const std::uint8_t* block = row + std::size_t(k >> 5) * 18u;
    const bool high           = (k & 31) != 0;
    std::uint32_t word[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        std::uint32_t lo = 0, hi = 0;
        nib8(load_u32(block + 2 + 4 * i), t, lo, hi);
        word[i] = high ? hi : lo;
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(word[0], word[1], word[2], word[3]);
    scale                          = half_at(block);
}

// The activations the down pass multiplies: the SwiGLU product quantised to int8, one scale per 32
// values, in the same [row][k] order the mma B fragments want. The reference produces this inside the
// gate/up epilogue (`:1341-1403`); here it is one pass over the packed route rows, because our
// gate/up warp owns one (row, i) at a time and a 32-value group spans 32 of its iterations.
constexpr int kHQuantItems = 32;

__global__ void quantize_h_i8_kernel(const __nv_bfloat16* products, int rows, int intermediate,
                                     std::int8_t* codes, float* scales) {
    const int groups = intermediate / kHQuantItems;
    const int index  = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * groups) { return; }
    const int row   = index / groups;
    const int group = index - row * groups;
    const __nv_bfloat16* src = products + std::size_t(row) * std::size_t(intermediate) +
                               std::size_t(group) * kHQuantItems;
    float amax = 0.0f;
    float v[kHQuantItems];
#pragma unroll
    for (int j = 0; j < kHQuantItems; ++j) {
        v[j]   = __bfloat162float(src[j]);
        amax   = fmaxf(amax, fabsf(v[j]));
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
    std::int8_t* dst  = codes + std::size_t(row) * std::size_t(intermediate) +
                       std::size_t(group) * kHQuantItems;
#pragma unroll
    for (int j = 0; j < kHQuantItems; j += 4) {
        const std::uint32_t word =
            std::uint32_t(std::uint8_t(std::int8_t(__float2int_rn(v[j] * inv)))) |
            std::uint32_t(std::uint8_t(std::int8_t(__float2int_rn(v[j + 1] * inv)))) << 8 |
            std::uint32_t(std::uint8_t(std::int8_t(__float2int_rn(v[j + 2] * inv)))) << 16 |
            std::uint32_t(std::uint8_t(std::int8_t(__float2int_rn(v[j + 3] * inv)))) << 24;
        *reinterpret_cast<std::uint32_t*>(dst + j) = word;
    }
    scales[std::size_t(row) * std::size_t(groups) + std::size_t(group)] = scale;
}

// One work item: a job (expert + run of up to `columns` packed routes) against kDownMmaRows down rows
// of the layer's `hidden`. Warp w owns routes nb = 8 w and all four m16 row tiles, so per k32 step it
// issues four mma with one ldsm4 of weights each and one ldsm2 of activations. The block's 64 down
// rows are one contiguous run of the bank and are copied into shared by a single coalesced sweep;
// each k64 stage is then decoded out of that copy by four threads a row, sixteen values each, one
// stage ahead of the mma and reused by all eight warps - the reuse the scalar pass got from
// `staged_rows`, here over the tensor core's larger tile.
// P1-A′ (ledger 140): the work item is (job, d-block) claimed inside one launch, so the body
// serves both the static grid and the item grid. Extracted from the kernel below so the two
// launches share one implementation of the staging, the mma pipeline and the contrib write.
template <int DTYPE, int Routes>
__device__ void down_mma_item(const std::int8_t* h_codes, const float* h_scales, int hidden,
                              int intermediate, ExpertBanks banks, const std::int32_t* expert_offsets,
                              const std::int32_t* job_experts, const std::int32_t* job_columns,
                              const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
                              int experts, ExpertSubsetKind subset_kind, const std::int32_t* mask,
                              const std::int32_t* ready, float* contrib, int d0, int slice, int job,
                              int dbase, std::uint8_t* down_mma_smem) {
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    if (ready != nullptr && (expert < 0 || expert >= experts || ready[expert] == 0)) { return; }
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; }

    const int slice_end = min(d0 + slice, hidden);
    if (dbase >= slice_end) { return; }
    const int drows  = min(kDownMmaRows, slice_end - dbase);
    const int routes = last - first;
    const int chunks = min(routes, Routes);

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int g     = lane >> 2;   // mma row inside a 16-row tile
    const int c     = lane & 3;    // column pair inside an 8-route tile
    const int nb    = 8 * warp;    // the warp's first route column
    const int lm    = lane >> 3;   // ldmatrix address group
    const int l8    = lane & 7;

    int64_t down_row       = 0;
    const std::uint8_t* dr = expert_base(banks.down, expert, down_row);
    const int down_bytes   = int(down_row);

    // The block's rows are CONSECUTIVE rows of the expert's down matrix, so the whole 64-row span is one
    // contiguous run (`kDownMmaRows * down_bytes`: 11,520 B for Q2_0 at I = 640, 23,040 for IQ4_NL).
    // It is copied into shared with a single coalesced sweep - 128 bytes a warp instruction, every
    // sector used - and every stage is then decoded out of shared. Copying it a stage at a time
    // straight from the bank was the first version and cost 1.75 GB/s (ledger 107).
    const int raw_bytes = kDownMmaRows * down_bytes;
    std::uint32_t* raww = reinterpret_cast<std::uint32_t*>(down_mma_smem);
    std::int8_t* wstage = reinterpret_cast<std::int8_t*>(down_mma_smem + raw_bytes);
    std::int8_t* astage = wstage + 2 * kDownMmaRows * kDownMmaPitch;
    float* wscale       = reinterpret_cast<float*>(astage + 2 * Routes * kDownMmaPitch);
    float* ascale       = wscale + 2 * 2 * kDownMmaRows;
    const int raw_words = raw_bytes / 4;
    {
        const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(
            dr + std::size_t(dbase) * std::size_t(down_bytes));
        for (int i = tid; i < raw_words; i += kDownMmaThreads) { raww[i] = src[i]; }
    }
    // Four threads a staged row, sixteen values each; the activation stage is the same split over the
    // quantised H rows, so both use the same thread -> (row, chunk) map.
    const int srow   = tid >> 2;
    const int schunk = tid & 3;
    std::uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (DTYPE == 4) { iq4nl_table(kv); }
    const int groups = intermediate / 32;
    __syncthreads();

    const auto stage = [&](int step, int buf) {
        const int k = step * kDownMmaStage;
        // weights: staged row `srow` of the block, sixteen values at k + 16 schunk
        const std::uint8_t* wrow = down_mma_smem + std::size_t(srow) * std::size_t(down_bytes);
        std::int8_t* wdst        = &wstage[(buf * kDownMmaRows + srow) * kDownMmaPitch + schunk * 16];
        float wsc                = 0.0f;
        if constexpr (DTYPE == 3) {
            const uint4 v = decode_q2_0_16(wrow, k + schunk * 16, wsc);
            *reinterpret_cast<uint4*>(wdst) = v;
        } else {
            decode_iq4nl_16(wrow, k + schunk * 16, kv, wdst, wsc);
        }
        wscale[(buf * 2 + (schunk >> 1)) * kDownMmaRows + srow] = wsc;
        // activations: packed route `first + srow`, the same sixteen values. Routes above 64 need
        // more than one pass over the block's 256 threads.
#pragma unroll
        for (int r = srow; r < Routes; r += kDownMmaThreads / 4) {
            const int p = first + min(r, chunks - 1);
            *reinterpret_cast<uint4*>(&astage[(buf * Routes + r) * kDownMmaPitch + schunk * 16]) =
                *reinterpret_cast<const uint4*>(h_codes + std::size_t(p) * std::size_t(intermediate) +
                                                k + schunk * 16);
            ascale[(buf * 2 + (schunk >> 1)) * Routes + r] =
                h_scales[std::size_t(p) * std::size_t(groups) +
                         std::size_t(step * 2 + (schunk >> 1))];
        }
    };

    // Ledger 224: one accumulator tile per 64-route n-slab, as in the gate/up item.
    constexpr int kNT = Routes / (8 * (kDownMmaThreads / 32));
    float acc[kNT][4][4]{};
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);

    const int steps = intermediate / kDownMmaStage;
    stage(0, 0);
    __syncthreads();
    int buf = 0;
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) { stage(step + 1, buf ^ 1); }
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
                const int nb    = 8 * warp + 64 * nt;
            const int b_row = nb + l8;
            unsigned bf0 = 0, bf1 = 0;
            common::ldmatrix_x2(bf0, bf1,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &astage[(buf * Routes + b_row) * kDownMmaPitch +
                                            g32 * 32 + b_kt])));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                common::ldmatrix_x4(f0, f1, f2, f3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &wstage[(buf * kDownMmaRows + 16 * i + a_row) *
                                                    kDownMmaPitch +
                                                g32 * 32 + a_kt])));
                int d[4] = {int(kMmaMagic), int(kMmaMagic), int(kMmaMagic), int(kMmaMagic)};
                common::mma_s8(d[0], d[1], d[2], d[3], f0, f1, f2, f3, bf0, bf1);
                const float wg  = wscale[(buf * 2 + g32) * kDownMmaRows + 16 * i + g];
                const float wg8 = wscale[(buf * 2 + g32) * kDownMmaRows + 16 * i + g + 8];
                const float ac0 = ascale[(buf * 2 + g32) * Routes + nb + 2 * c];
                const float ac1 = ascale[(buf * 2 + g32) * Routes + nb + 2 * c + 1];
                acc[nt][i][0]   = fmaf(wg * ac0, mma_bias(d[0]), acc[nt][i][0]);
                acc[nt][i][1]   = fmaf(wg * ac1, mma_bias(d[1]), acc[nt][i][1]);
                acc[nt][i][2]   = fmaf(wg8 * ac0, mma_bias(d[2]), acc[nt][i][2]);
                acc[nt][i][3]   = fmaf(wg8 * ac1, mma_bias(d[3]), acc[nt][i][3]);
            }
        }
        }
        if (step + 1 < steps) {
            __syncthreads();
            buf ^= 1;
        }
    }

    // Per-route terms, no cross-route accumulation: `contrib[packed route][slice]`, which is what the
    // reduce kernel expects and why it did not have to change.
    const int local = dbase - d0;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int nb = 8 * warp + 64 * nt;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0   = 16 * i + g;
        const int col0 = nb + 2 * c;
        if (col0 < chunks) {
            if (r0 < drows) {
                contrib[std::size_t(first + col0) * std::size_t(slice) + local + r0] = acc[nt][i][0];
            }
            if (r0 + 8 < drows) {
                contrib[std::size_t(first + col0) * std::size_t(slice) + local + r0 + 8] =
                    acc[nt][i][2];
            }
        }
        if (col0 + 1 < chunks) {
            if (r0 < drows) {
                contrib[std::size_t(first + col0 + 1) * std::size_t(slice) + local + r0] = acc[nt][i][1];
            }
            if (r0 + 8 < drows) {
                contrib[std::size_t(first + col0 + 1) * std::size_t(slice) + local + r0 + 8] =
                    acc[nt][i][3];
            }
        }
    }
    }
}

// P1-A′: one launch per d-slice claiming (job, d-block) items dynamically. The static grid
// hands every SM the same number of CTAs, so an expert with one route-run and another with thirty
// leave the grid imbalanced; claiming evens it out. This is also the pull side the ring will later
// drive per expert - what is missing to make that a ring is that the item space is filled by the
// upload leg rather than by the launch, which is P1-B.
template <int DTYPE, int Routes>
__global__ void routed_swiglu_down_item_kernel(
    const std::int8_t* h_codes, const float* h_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* expert_offsets, const std::int32_t* job_experts,
    const std::int32_t* job_columns, const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
    int experts, ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    float* contrib, int d0, int slice) {
    extern __shared__ __align__(16) std::uint8_t down_mma_smem[];
    const int slice_end = min(d0 + slice, hidden);
    const int d_blocks  = (slice_end - d0 + kDownMmaRows - 1) / kDownMmaRows;
    const int total     = info->jobs * d_blocks;
    for (int c = blockIdx.x; c < total; c += gridDim.x) {
        down_mma_item<DTYPE, Routes>(h_codes, h_scales, hidden, intermediate, banks, expert_offsets,
                          job_experts, job_columns, info, columns, experts, subset_kind, mask, ready,
                          contrib, d0, slice, c / d_blocks, d0 + (c % d_blocks) * kDownMmaRows,
                          down_mma_smem);
    }
}

template <int DTYPE>
__global__ void routed_swiglu_down_mma_kernel(
    const std::int8_t* h_codes, const float* h_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* expert_offsets, const std::int32_t* job_experts,
    const std::int32_t* job_columns, const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
    int experts, ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    float* contrib, int d0, int slice) {
    extern __shared__ __align__(16) std::uint8_t down_mma_smem[];
    down_mma_item<DTYPE, kDownMmaRoutes>(h_codes, h_scales, hidden, intermediate, banks,
                      expert_offsets, job_experts, job_columns, info, columns, experts, subset_kind,
                      mask, ready, contrib, d0, slice, blockIdx.y, d0 + blockIdx.x * kDownMmaRows,
                      down_mma_smem);
}

// --- the gate/up pass on int8 tensor cores (ledger 114) -----------------------------------------
//
// The grouped scalar gate/up stopped at ~65 ms/layer at 3493 columns because it is a warp dot per
// (route, i) - 7.4 lane instructions per MAC (ledger 106 D, and the same arithmetic argument ledger 107
// used for `down`). The shape that moved `down` onto `mma.sync m16n8k32` applies here, but this model's
// gate/up are not Q2_0/IQ4_NL: the 48 layers split over IQ2_XXS (9), IQ2_XS (10), IQ2_S (10),
// IQ3_XXS (6) and IQ3_S (13), read from the artifact's `ffn_gate_exps`/`ffn_up_exps` formats. Those are
// 256-value superblocks whose 8-value groups are codebook entries plus a sign byte, so the int8 operand
// is `+/- grid value` (the shipped tables top out at 62, measured over ggml_codebook.inc) and the
// group scale is folded out exactly as `decode_q2_0_16` folds Q2_0's.
//
// The work item is the down pass's: a job (one expert + up to `columns` packed routes) against
// kUpMmaRows rows of `intermediate`, times BOTH matrices, because SiLU needs the gate and the up value
// of one (route, i) in the same thread and register. Warp w owns routes 8w..8w+7 and all four m16
// i-tiles, so per k32 step it loads one activation fragment and four weight fragments per matrix and
// issues eight mma (sixteen when the encoding's scale is per 16 values, see `up_per16_scale`).
//
// The activations are the layer's input quantised to int8 once per call - the same quantiser, the same
// 32-value groups and the same int8 H the down pass consumes (ledger 107), just applied to `x`.
constexpr int kUpMmaRows    = 64;  // i rows of the block (four m16 tiles)
constexpr int kUpMmaRoutes  = 64;  // routes one job holds (eight n8 tiles, one per warp)
constexpr int kUpMmaStage   = 64;  // k values staged per step: two k32 mma steps
constexpr int kUpMmaPitch   = 80;  // shared bytes a staged row occupies: 64 codes + 16 (bank spread)
constexpr int kUpMmaThreads0 = 256;  // threads of one i-block's thread map
// Ledger 230: two i-blocks per CTA. A 256-thread block cannot get a second block onto the SM (ledger
// 229: the register limit stayed at one block even at 120 registers with no spill), so warps per SM
// only grow by enlarging the block: 512 threads = 16 warps = 33% occupancy, the first half of the
// threads on i-block 0 and the second on i-block 1, sharing one activation stage.
constexpr int kUpMmaIBlocks = 1;  // measured: 2 gives 33% occupancy but is slower at 4K (1.11k vs 1.17k)
constexpr int kUpMmaThreads = kUpMmaThreads0 * kUpMmaIBlocks;
constexpr int kUpActStages  = 4;   // activation cp.async buffers (1 or 2 fault: the slot reuse needs 4)

// Ledger 224/225: which routed-row tile a launch takes. 64 is the tile the fused item kernels have
// always used; 128 halves the per-route weight decode but only pays once an expert's run is long
// enough to fill it. Strata's fused prompt experts choose between 128 and 64 the same way, from their
// measured crossover tables (128 wins from about 120-160 rows an expert on their cards).
//
// Measured here (one binary, interleaved pairs, 4090 / 24 GB):
//   prompt  rows/expert   tile 64        tile 128
//   4,050   63            1.07-1.08k     919-926 tok/s   (-14%)
//   8,052   125           1.45k          1.16-1.17k      (-20%)
//   16,052  125 per 8K    1.96-1.97k     1.68-1.69k      (-14%)
// so the 64-row tile wins at every density this card can reach: a prefill chunk wider than 8,192
// runs out of host memory at 16K prompts, which caps the density at 8192*top_k/experts ~= 128 rows an
// expert. The 128 tile stays available for measurement, but the rule does not pick it - an automatic
// threshold anywhere below that cap would have cost 14-20% on 8K prompts.
inline int expert_row_tile(int tokens, int top_k, int experts) noexcept {
    // The wide tile only exists on the item path; the static-grid kernel keeps 64 routes.
    static const bool item = [] {
        const char* v = std::getenv("NINFER_EXPERT_ITEM");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!item) { return kUpMmaRoutes; }
    if (const char* v = std::getenv("NINFER_EXPERT_TILE")) {
        const int c = std::atoi(v);
        if (c == 64 || c == 128) { return c; }
    }
    (void)tokens;
    (void)top_k;
    (void)experts;
    return kUpMmaRoutes;
}

// The 256-value superblock's size in bytes, per encoding.
template <int DTYPE>
__host__ __device__ constexpr int up_sb_bytes() noexcept {
    if constexpr (DTYPE == 6) { return 66; }   // IQ2_XXS
    if constexpr (DTYPE == 7) { return 74; }   // IQ2_XS
    if constexpr (DTYPE == 8) { return 82; }   // IQ2_S
    if constexpr (DTYPE == 9) { return 98; }   // IQ3_XXS
    return 110;                               // IQ3_S
}

// IQ2_XS and IQ2_S carry one scale nibble per SIXTEEN values, so their k32 mma has to run as two
// half-masked dots (A = the low/high register pair, B = the matching half) with each half's own scale
// applied to its own int32; the other three fold a single scale into the whole k32.
template <int DTYPE>
__host__ __device__ constexpr bool up_per16_scale() noexcept {
    return DTYPE == 7 || DTYPE == 8;
}

// Eight codebook bytes with the group's sign bits applied. The value is `sign * grid`, both integral,
// so the int8 operand is exact; `signs` is the encoding's own sign byte (bits 4..7 sign the high four).
//
// Ledger 231: a `(v ^ m) - m` / `__vsub4` form (two xor/sub pairs and two word stores instead of eight
// shift-test-negate-store rounds, ~14 instructions against ~48) was measured and is bit-identical, but
// it runs 0.9% SLOWER on the 4090: this kernel is not ALU-bound, and the wider mask arithmetic costs
// registers that the load pipeline would rather have. The byte loop stays.
__device__ __forceinline__ void up_store8(std::uint64_t entry, std::uint8_t signs,
                                          std::int8_t* dst) noexcept {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = int(std::uint8_t(entry >> (8 * j)));
        dst[j]      = std::int8_t(((signs >> j) & 1u) != 0 ? -v : v);
    }
}

// Ledger 232: the blob's two-byte fields never became two-byte loads. `load_u16` in the shared header
// is written as `p[0] | p[1] << 8`, and ptxas does not merge the pair - the SASS for the 10-bit
// instance issues nineteen LDG.E.U8 per 32 values - so ledger 228's source-level u16 merge never
// reached the hardware. The bank is two-byte aligned by construction (device allocation, even row
// stride, 110-byte superblocks, even field offsets), so a real 16-bit load is legal at every site here.
__device__ __forceinline__ std::uint32_t load_u16a(const std::uint8_t* p) noexcept {
    return std::uint32_t(*reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ float half_at_a(const std::uint8_t* p) noexcept {
    return half_to_float(std::uint16_t(load_u16a(p)));
}

// The 32 values of one k32 step, decoded out of the row's current 256-value superblock into int8 codes.
// `row` is the row's first byte and `k` an absolute k offset (a multiple of 32). The scale - or, for the
// per-16 encodings, the two halves' scales - comes back by reference.
template <int DTYPE>
__device__ __forceinline__ void decode_up32(const std::uint8_t* row, int k, std::int8_t* dst,
                                           float& slo, float& shi) noexcept {
    const std::uint8_t* sb = row + std::size_t(k >> 8) * std::size_t(up_sb_bytes<DTYPE>());
    const int g            = (k & 255) >> 5;
    const float d          = half_at_a(sb);
    if constexpr (DTYPE == 6) { // IQ2_XXS: eight bytes a group, the top four carry signs and scale
        const std::uint8_t* aux8 = sb + 2 + 8 * g;
        const std::uint32_t aux1 = load_u32(aux8 + 4);
        slo = shi = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        // Ledger 228: two u16 cover the four index bytes.
        const std::uint32_t ix[2] = {load_u16a(aux8), load_u16a(aux8 + 2)};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t idx = (ix[l >> 1] >> (8 * (l & 1))) & 0xffu;
            up_store8(kIq2xxsGrid[idx], kIq2xsSigns[(aux1 >> (7 * l)) & 127u], dst + 8 * l);
        }
    } else if constexpr (DTYPE == 7) { // IQ2_XS: a uint16 a group, 9-bit grid index + 7-bit signs
        const std::uint8_t* qs   = sb + 2 + 8 * g;
        const std::uint8_t scale = sb[66 + g];
        slo                      = d * (0.5f + float(scale & 0x0f)) * 0.25f;
        shi                      = d * (0.5f + float(scale >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t w = load_u16a(qs + 2 * l);
            up_store8(kIq2xsGrid[w & 511u], kIq2xsSigns[w >> 9], dst + 8 * l);
        }
    } else if constexpr (DTYPE == 8) { // IQ2_S: 10-bit grid index, one sign byte a group
        const std::uint8_t qh = sb[66 + g];
        const std::uint8_t sc = sb[74 + g];
        slo                   = d * (0.5f + float(sc & 0x0f)) * 0.25f;
        shi                   = d * (0.5f + float(sc >> 4)) * 0.25f;
        // Ledger 228: four index bytes and four sign bytes are each two u16 loads.
        const std::uint32_t ix[2] = {load_u16a(sb + 2 + 4 * g), load_u16a(sb + 4 + 4 * g)};
        const std::uint32_t sg[2] = {load_u16a(sb + 34 + 4 * g), load_u16a(sb + 36 + 4 * g)};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t index =
                ((ix[l >> 1] >> (8 * (l & 1))) & 0xffu) |
                ((std::uint32_t(qh) << (8 - 2 * l)) & 0x300u);
            up_store8(kIq2sGrid[index], std::uint8_t((sg[l >> 1] >> (8 * (l & 1))) & 0xffu),
                      dst + 8 * l);
        }
    } else if constexpr (DTYPE == 9) { // IQ3_XXS: two four-value grid bytes an eight-value group
        const std::uint8_t* q   = sb + 2 + 8 * g;
        const std::uint32_t aux = load_u32(sb + 66 + 4 * g);
        slo = shi = d * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = kIq2xsSigns[(aux >> (7 * l)) & 127u];
            const std::uint32_t g1   = kIq3xxsGrid[q[2 * l + 0]];
            const std::uint32_t g2   = kIq3xxsGrid[q[2 * l + 1]];
            up_store8(std::uint64_t(g1) | (std::uint64_t(g2) << 32), signs, dst + 8 * l);
        }
    } else { // IQ3_S: one 9-bit index a four-value group, the scale a nibble per 32 values
        const std::uint8_t* q = sb + 2 + 8 * g;
        const std::uint8_t h  = sb[66 + g];
        const std::uint8_t sc = sb[106 + (g >> 1)];
        slo = shi = d * float(1 + 2 * int((g & 1) != 0 ? (sc >> 4) : (sc & 0x0f)));
        // Ledger 228: the blob is only guaranteed two-byte aligned (110-byte superblocks, even row
        // stride), so a u16 is the widest safe load: eight index bytes become four u16 and four
        // selector bytes become two, six global loads where the byte form issued twelve.
        const std::uint32_t qq[4] = {load_u16a(q), load_u16a(q + 2), load_u16a(q + 4),
                                    load_u16a(q + 6)};
        const std::uint32_t ss[2] = {load_u16a(sb + 74 + 4 * g), load_u16a(sb + 74 + 4 * g + 2)};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t pair = qq[l];
            const std::uint32_t i1   = (pair & 0xffu) | ((std::uint32_t(h) << (8 - 2 * l)) & 256u);
            const std::uint32_t i2 =
                ((pair >> 8) & 0xffu) | ((std::uint32_t(h) << (7 - 2 * l)) & 256u);
            up_store8(std::uint64_t(kIq3sGrid[i1]) | (std::uint64_t(kIq3sGrid[i2]) << 32),
                      std::uint8_t((ss[l >> 1] >> (8 * (l & 1))) & 0xffu), dst + 8 * l);
        }
    }
}

// The block's staging area: two buffers of int8 prefixes for both matrices, two of the activation
// codes, and the per-k32 (per-16 for the split encodings) scale pairs. 36 KiB at the 64-route tile, so
// two blocks an SM; 47 KiB at 128, which still fits one.
// Ledger 224: `Routes` is the job's route width and the tile's route dimension. It has to match
// `columns` on the host side (the job table's stride), because a tile narrower than the job would
// silently leave the surplus routes unprocessed.
template <int Routes>
__host__ __device__ constexpr std::size_t up_mma_smem_bytes() noexcept {
    // Ledger 230: the weight stage holds kUpMmaIBlocks * kUpMmaRows rows; the activation stage is
    // shared by both i-blocks and stays at one copy.
    return std::size_t(2 * 2) * (kUpMmaRows * kUpMmaIBlocks) * kUpMmaPitch +
           std::size_t(kUpActStages * Routes) * kUpMmaPitch +
           std::size_t(2 * 2 * 2) * (kUpMmaRows * kUpMmaIBlocks) * sizeof(float2) +
           std::size_t(kUpActStages * 2) * Routes * sizeof(float2);
}

// P1-A′ (ledger 140): the work item is (job, i-block) claimed inside one launch, so the body
// serves both the static grid and the item grid. Extracted from the kernel below so the two
// launches share one implementation of the staging, the mma pipeline and the products write.
template <int DTYPE, int Routes>
__device__ void gate_up_mma_item(const std::int8_t* x_codes, const float* x_scales, int hidden,
                                int intermediate, ExpertBanks banks, const std::int32_t* route_tokens,
                                const std::int32_t* expert_offsets, const std::int32_t* job_experts,
                                const std::int32_t* job_columns,
                                const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
                                int experts, ExpertSubsetKind subset_kind,
                                const std::int32_t* mask, const std::int32_t* ready,
                                __nv_bfloat16* products, int job, int ibase,
                                std::uint8_t* up_mma_smem) {
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    if (ready != nullptr && (expert < 0 || expert >= experts || ready[expert] == 0)) { return; }
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; }
    if (ibase >= intermediate) { return; }
    const int routes = last - first;
    const int chunks = min(routes, Routes);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2; // mma row inside a 16-row tile
    const int c    = lane & 3;  // column pair inside an 8-route tile
    const int lm   = lane >> 3; // ldmatrix address group
    const int l8   = lane & 7;

    int64_t gate_row       = 0;
    int64_t up_row         = 0;
    const std::uint8_t* gr = expert_base(banks.gate, expert, gate_row);
    const std::uint8_t* ur = expert_base(banks.up, expert, up_row);
    const int gate_bytes   = int(gate_row);
    const int up_bytes     = int(up_row);

    std::int8_t* aw = reinterpret_cast<std::int8_t*>(up_mma_smem);
    std::int8_t* ab =
        aw + std::size_t(2 * 2) * (kUpMmaRows * kUpMmaIBlocks) * kUpMmaPitch;
    float2* wsc = reinterpret_cast<float2*>(ab + std::size_t(kUpActStages * Routes) * kUpMmaPitch);
    float2* asc = wsc + std::size_t(2 * 2 * 2) * (kUpMmaRows * kUpMmaIBlocks);

    // Thread -> work map for the stage: two threads a weight row per matrix (one k32 each), four
    // threads an activation route (sixteen values each).
    // Ledger 230: the CTA carries kUpMmaIBlocks i-blocks, one per 256-thread half. `ltid` is the
    // thread's position inside its half, so the stage map itself is unchanged; only the weight row
    // index carries the half's offset.
    const int half        = tid / kUpMmaThreads0;
    const int ltid        = tid % kUpMmaThreads0;
    const int irow        = half * kUpMmaRows;
    const int amat        = (ltid >> 7) & 1;
    const int arow        = (ltid & 127) >> 1;
    const int ahalf       = ltid & 1;
    const int brow        = ltid >> 2;
    const int bchunk      = ltid & 3;
    const int groups      = hidden / 32;
    const std::uint8_t* arowp =
        amat == 0 ? gr + std::size_t(ibase + irow + arow) * std::size_t(gate_bytes)
                  : ur + std::size_t(ibase + irow + arow) * std::size_t(up_bytes);

    // Ledger 227: activations go through a 4-deep cp.async pipeline, weights stay double buffered
    // because their staging is a synchronous decode rather than a copy. The census showed the gate/up
    // pass moving ~105 GB/s against the down pass's 324 GB/s, and ncu puts 30% of the stall cycles on
    // short scoreboard: the activation copy used to be a plain load+store whose latency landed on the
    // critical path once per stage, 20 i-blocks deep.
    constexpr int kActStages = 4;
    constexpr int kPrologue  = kActStages - 1;
    const auto stage_weights = [&](int step, int buf) {
        const int k = step * kUpMmaStage;
        float slo = 0.0f, shi = 0.0f;
        decode_up32<DTYPE>(
            arowp, k + 32 * ahalf,
            &aw[((buf * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + irow + arow) * kUpMmaPitch +
                32 * ahalf],
            slo, shi);
        wsc[((buf * 2 + ahalf) * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + irow + arow] =
            make_float2(slo, shi);
    };

    // Ledger 232: the IQ3_S blob is read one stage ahead of its use. The decode used to load the
    // bytes and consume them inside the same call, so the head of its eight-load chain sat on the
    // stage's critical path; with ncu showing 30.2% short scoreboard and 59.9% no-eligible at two
    // warps an SM (ledgers 229/230 killed occupancy as the lever, 231 killed instruction count),
    // latency cover - not fewer instructions - is what is missing. So the bytes for step+1 are now
    // latched into registers at the top of step, the step's own mma (about 54 shared/ldmatrix/mma
    // instructions, eight i/g32 passes) runs in between, and the decode that consumes them runs at
    // the bottom of the step, one buffer ahead.
    //
    // A rides along: `d` and the superblock's four scale bytes are read once per 256 values instead
    // of once per 32, taking the per-superblock load count from 72 (32 q + 16 signs + 8 h/sc/d each)
    // to 62. The refresh is a uniform predicate: every lane of the warp is on the same step, so the
    // branch has no divergence, and `step & 3` is the scale byte's index inside the superblock.
    constexpr bool kPrefetchW = (DTYPE == 10);
    struct UpRaw {
        std::uint32_t q[4]; // the group's eight index bytes as four u16
        std::uint32_t s[2]; // its four sign bytes as two u16
        std::uint32_t h;    // its high-index byte
    };
    float sb_d          = 0.0f;
    std::uint32_t sb_sc = 0;
    int sb_seen         = -1;
    const auto w_load = [&](int step) {
        const int k = step * kUpMmaStage + 32 * ahalf;
        const int g = (k & 255) >> 5;
        const std::uint8_t* sb =
            arowp + std::size_t(k >> 8) * std::size_t(up_sb_bytes<DTYPE>());
        if ((k >> 8) != sb_seen) {
            sb_d    = half_at_a(sb);
            sb_sc   = load_u16a(sb + 106) | (load_u16a(sb + 108) << 16);
            sb_seen = k >> 8;
        }
        const std::uint8_t* q = sb + 2 + 8 * g;
        UpRaw r;
        r.q[0] = load_u16a(q);
        r.q[1] = load_u16a(q + 2);
        r.q[2] = load_u16a(q + 4);
        r.q[3] = load_u16a(q + 6);
        r.s[0] = load_u16a(sb + 74 + 4 * g);
        r.s[1] = load_u16a(sb + 76 + 4 * g);
        r.h    = sb[66 + g];
        return r;
    };
    const auto w_decode = [&](const UpRaw& r, int step, int buf) {
        const int k           = step * kUpMmaStage + 32 * ahalf;
        const int g           = (k & 255) >> 5;
        const std::uint8_t sc = std::uint8_t((sb_sc >> (8 * (step & 3))) & 0xffu);
        const float d = sb_d * float(1 + 2 * int((g & 1) != 0 ? (sc >> 4) : (sc & 0x0f)));
        std::int8_t* dst =
            &aw[((buf * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + irow + arow) * kUpMmaPitch +
                32 * ahalf];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t pair = r.q[l];
            const std::uint32_t i1   = (pair & 0xffu) | ((r.h << (8 - 2 * l)) & 256u);
            const std::uint32_t i2   = ((pair >> 8) & 0xffu) | ((r.h << (7 - 2 * l)) & 256u);
            up_store8(std::uint64_t(kIq3sGrid[i1]) | (std::uint64_t(kIq3sGrid[i2]) << 32),
                      std::uint8_t((r.s[l >> 1] >> (8 * (l & 1))) & 0xffu), dst + 8 * l);
        }
        wsc[((buf * 2 + ahalf) * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + irow + arow] =
            make_float2(d, d);
    };
    const auto stage_acts = [&](int step, int slot) {
        // Ledger 230: both i-blocks read the same activations, so only the first half stages them;
        // the second half still commits so every thread's group count stays aligned.
        if (half != 0) { cp_commit(); return; }
        const int k = step * kUpMmaStage;
#pragma unroll
        for (int r = brow; r < Routes; r += kUpMmaThreads0 / 4) {
            const int p   = first + min(r, chunks - 1);
            const int tok = route_tokens[p];
            cp_async<16, Cache::cg>(&ab[(slot * Routes + r) * kUpMmaPitch + 16 * bchunk],
                                    x_codes + std::size_t(tok) * std::size_t(hidden) + k +
                                        16 * bchunk);
            const float s =
                x_scales[std::size_t(tok) * std::size_t(groups) + step * 2 + (bchunk >> 1)];
            asc[(slot * 2 + (bchunk >> 1)) * Routes + r] = make_float2(s, s);
        }
        cp_commit();
    };

    // Ledger 224: one accumulator tile per 64-route n-slab. Routes=64 keeps the original shape; 128
    // gives each warp two n8 tiles per pass, 32 more registers of accumulators.
    constexpr int kNT = Routes / (8 * (kUpMmaThreads0 / 32));
    float accg[kNT][4][4]{};
    float accu[kNT][4][4]{};
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);
    constexpr bool kSplit = up_per16_scale<DTYPE>();
    // Ledger 230: 16 warps over two i-blocks. Warps 0..7 own i-block 0's four m16 tiles and 8..15
    // i-block 1's; inside a group the warp index is the n8 route tile, as before.
    constexpr int kWarpsPerIBlock = kUpMmaThreads0 / 32;
    const int i_blk  = (warp / kWarpsPerIBlock) * kUpMmaRows;
    const int warp_n = warp % kWarpsPerIBlock;

    const int steps = hidden / kUpMmaStage;
    const bool pipelined = steps >= kActStages;
    for (int s = 0; s < kPrologue && s < steps; ++s) { stage_acts(s, s % kActStages); }
    UpRaw pend{}; // step+1's blob bytes: latched before this step's mma, decoded after it
    if constexpr (kPrefetchW) {
        const UpRaw first = w_load(0);
        w_decode(first, 0, 0);
    } else {
        stage_weights(0, 0);
    }
    __syncthreads();
    int buf = 0;
    for (int step = 0; step < steps; ++step) {
        // Ledger 227: the activation copies run kPrologue stages ahead, so waiting for at most
        // kActStages-2 groups leaves the oldest one complete; near the tail everything drains.
        if (pipelined && step + kPrologue < steps) {
            cp_wait<kActStages - 2>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const int aslot = step % kActStages;
        if (step + 1 < steps) {
            if constexpr (kPrefetchW) {
                pend = w_load(step + 1);
            } else {
                stage_weights(step + 1, buf ^ 1);
            }
        }
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int nb    = 8 * warp_n + 64 * nt;
            const int b_row = nb + l8;
            unsigned bf0 = 0, bf1 = 0;
            common::ldmatrix_x2(bf0, bf1,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &ab[(aslot * Routes + b_row) * kUpMmaPitch + g32 * 32 +
                                        b_kt])));
            // Ledger 226: software-pipeline the scale reads (see the note inside the i loop).
            float2 next_wg0 = wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g];
            float2 next_wg8 =
                wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g + 8];
            float2 next_wu0 = wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g];
            float2 next_wu8 =
                wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g + 8];
            const float2 ac_pair0 = asc[(aslot * 2 + g32) * Routes + nb + 2 * c];
            const float2 ac_pair1 = asc[(aslot * 2 + g32) * Routes + nb + 2 * c + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                unsigned e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                common::ldmatrix_x4(f0, f1, f2, f3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &aw[((buf * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk +
                                              16 * i + a_row) *
                                                kUpMmaPitch +
                                            g32 * 32 + a_kt])));
                common::ldmatrix_x4(e0, e1, e2, e3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &aw[((buf * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk +
                                              16 * i + a_row) *
                                                kUpMmaPitch +
                                            g32 * 32 + a_kt])));
                // Ledger 226: ncu puts 30.2% of this kernel's stall cycles on short scoreboard (a
                // shared-memory load feeding the next instruction). The four weight scale pairs are
                // read one i ahead so their latency overlaps the previous i's mma, and the two
                // activation scales - which do not depend on i at all - are hoisted out of the loop.
                const float2 wg0 = next_wg0;
                const float2 wg8 = next_wg8;
                const float2 wu0 = next_wu0;
                const float2 wu8 = next_wu8;
                if (i + 1 < 4) {
                    const int in = i_blk + 16 * (i + 1) + g;
                    next_wg0    = wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + in];
                    next_wg8 =
                        wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + in + 8];
                    next_wu0 = wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + in];
                    next_wu8 =
                        wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + in + 8];
                }
                const float2 ac0 = ac_pair0;
                const float2 ac1 = ac_pair1;
                int dg[2][4], du[2][4];
                if constexpr (kSplit) {
                    // Each half of the k32 is its own dot: A's low register pair against B's low half,
                    // then the high pair, each with the scale its sixteen values carry. The half has to
                    // stay on its own k coordinates: the low half is a0/a1 (k 0..15) with B's b0, the
                    // high half is a2/a3 (k 16..31) with B's b1.
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        dg[h][0] = dg[h][1] = dg[h][2] = dg[h][3] = int(kMmaMagic);
                        du[h][0] = du[h][1] = du[h][2] = du[h][3] = int(kMmaMagic);
                        const unsigned g0 = h == 0 ? f0 : 0u;
                        const unsigned g1 = h == 0 ? f1 : 0u;
                        const unsigned g2 = h == 0 ? 0u : f2;
                        const unsigned g3 = h == 0 ? 0u : f3;
                        const unsigned c0 = h == 0 ? e0 : 0u;
                        const unsigned c1 = h == 0 ? e1 : 0u;
                        const unsigned c2 = h == 0 ? 0u : e2;
                        const unsigned c3 = h == 0 ? 0u : e3;
                        const unsigned b0 = h == 0 ? bf0 : 0u;
                        const unsigned b1 = h == 0 ? 0u : bf1;
                        common::mma_s8(dg[h][0], dg[h][1], dg[h][2], dg[h][3], g0, g1, g2, g3, b0, b1);
                        common::mma_s8(du[h][0], du[h][1], du[h][2], du[h][3], c0, c1, c2, c3, b0, b1);
                    }
                } else {
                    dg[0][0] = dg[0][1] = dg[0][2] = dg[0][3] = int(kMmaMagic);
                    du[0][0] = du[0][1] = du[0][2] = du[0][3] = int(kMmaMagic);
                    common::mma_s8(dg[0][0], dg[0][1], dg[0][2], dg[0][3], f0, f1, f2, f3, bf0, bf1);
                    common::mma_s8(du[0][0], du[0][1], du[0][2], du[0][3], e0, e1, e2, e3, bf0, bf1);
                }
                const int halves = kSplit ? 2 : 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h >= halves) { continue; }
                    const float gs0 = h == 0 ? wg0.x : wg0.y;
                    const float gs8 = h == 0 ? wg8.x : wg8.y;
                    const float us0 = h == 0 ? wu0.x : wu0.y;
                    const float us8 = h == 0 ? wu8.x : wu8.y;
                    accg[nt][i][0] = fmaf(gs0 * ac0.x, mma_bias(dg[h][0]), accg[nt][i][0]);
                    accg[nt][i][1] = fmaf(gs0 * ac1.x, mma_bias(dg[h][1]), accg[nt][i][1]);
                    accg[nt][i][2] = fmaf(gs8 * ac0.x, mma_bias(dg[h][2]), accg[nt][i][2]);
                    accg[nt][i][3] = fmaf(gs8 * ac1.x, mma_bias(dg[h][3]), accg[nt][i][3]);
                    accu[nt][i][0] = fmaf(us0 * ac0.x, mma_bias(du[h][0]), accu[nt][i][0]);
                    accu[nt][i][1] = fmaf(us0 * ac1.x, mma_bias(du[h][1]), accu[nt][i][1]);
                    accu[nt][i][2] = fmaf(us8 * ac0.x, mma_bias(du[h][2]), accu[nt][i][2]);
                    accu[nt][i][3] = fmaf(us8 * ac1.x, mma_bias(du[h][3]), accu[nt][i][3]);
                }
            }
        }
        }
        if (step + 1 < steps) {
            if constexpr (kPrefetchW) { w_decode(pend, step + 1, buf ^ 1); }
            __syncthreads();
            buf ^= 1;
        }
        // Ledger 227: refill the slot this step's predecessor used, kPrologue stages ahead.
        if (step + kPrologue < steps) {
            stage_acts(step + kPrologue, (step + kPrologue) % kActStages);
        }
    }

    // SiLU(gate) * up per (route, i), written where the scalar pass wrote it: one bf16 product a
    // (packed route, i), the operand the down pass and the int8 H quantiser both read.
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int nb = 8 * warp_n + 64 * nt;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0   = 16 * i + g;
            const int col0 = nb + 2 * c;
            __nv_bfloat16* row0 = products +
                                   std::size_t(first + col0) * std::size_t(intermediate) + ibase +
                                   i_blk;
            if (col0 < chunks) {
                row0[r0]     = swiglu(accg[nt][i][0], accu[nt][i][0]);
                row0[r0 + 8] = swiglu(accg[nt][i][2], accu[nt][i][2]);
            }
            if (col0 + 1 < chunks) {
                __nv_bfloat16* row1 = row0 + std::size_t(intermediate);
                row1[r0]            = swiglu(accg[nt][i][1], accu[nt][i][1]);
                row1[r0 + 8]        = swiglu(accg[nt][i][3], accu[nt][i][3]);
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Ledger 234: the warp-specialised form of the same pass, `NINFER_GATEUP_WS=1`, default off.
//
// ncu on the int8 item kernel (4K prefill, qwen4exp IQ2_XS, the dominant instantiation) puts it at
// 4.84-5.06 ms a launch, Compute(SM) 38%, L2 64%, DRAM 6.2% and 59.9% of cycles with no eligible
// warp, while the staging - a synchronous weight decode and a four-deep activation copy - runs on
// the very threads that then issue the mma. Strata's native_ws_kernel hides exactly that by giving
// the decode warps of its own (moe_fused_iq.cu: STRATA_WS_PROD/SLOTS/KS), and their 4K prefill is
// 1.09 s warm against this pass's 434.7 ms of 1290 ms. This is the same split at the same shared
// footprint: the CTA doubles to 512 threads and divides at the warp boundary.
//
//   threads [0,256)    consumers: the original mma/route mapping, untouched. Eight n8 warps, one
//                      i-block, the same accumulator layout, the same SiLU epilogue, so the
//                      products are the same bytes the single-body kernel writes.
//   threads [256,512)  producers: the original `stage` map (ltid = tid - 256 keeps every row, half
//                      and chunk index identical), run one step ahead of the consumers.
//
// The handoff cannot be __syncthreads(): the halves meet at different points of a step, so a CTA
// barrier at either one would serialise the pair that has to overlap. Four named barriers carry the
// two directions, one pair per buffer slot:
//   ready[slot] = 1 + slot   producer arrives after staging the slot; the consumer syncs on it
//   free[slot]  = 3 + slot   the consumer arrives after its last read; the producer syncs on it
// Each pair is one split-phase barrier over all 512 threads: `bar.arrive` does not block, so only
// the consumer ever waits on `ready` and only the producer on `free`. Both sides arrive once per
// step on ids 1/2 and 3/4 in strict alternation, so a slot's round can never be confused with the
// next one (no ABA), and the item loop drains the two `free` barriers on exit: that both balances
// the last arrivals - the producer is two steps behind at the end - and keeps the next item's
// first store out of a slot the previous item's consumer was still reading.
constexpr int kUpWsThreads = 2 * kUpMmaThreads0;  // 512 threads: eight consumer and eight producer warps
constexpr int kUpWsReadyB0 = 1;                   // named barrier id of ready[slot 0]
constexpr int kUpWsFreeB0  = 3;                   // named barrier id of free[slot 0]

// bar.arrive/bar.sync with an explicit count of the whole CTA. `bar.arrive` is the non-blocking
// half, so the two sides never share a stall point.
__device__ __forceinline__ void up_ws_arrive(int id) noexcept {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(kUpWsThreads) : "memory");
}
__device__ __forceinline__ void up_ws_sync(int id) noexcept {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(kUpWsThreads) : "memory");
}

template <int DTYPE, int Routes>
__device__ void gate_up_mma_item_ws(const std::int8_t* x_codes, const float* x_scales, int hidden,
                                    int intermediate, ExpertBanks banks,
                                    const std::int32_t* route_tokens,
                                    const std::int32_t* expert_offsets,
                                    const std::int32_t* job_experts,
                                    const std::int32_t* job_columns,
                                    const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
                                    int experts, ExpertSubsetKind subset_kind,
                                    const std::int32_t* mask, const std::int32_t* ready,
                                    __nv_bfloat16* products, int job, int ibase,
                                    std::uint8_t* up_mma_smem) {
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    if (ready != nullptr && (expert < 0 || expert >= experts || ready[expert] == 0)) { return; }
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; }
    if (ibase >= intermediate) { return; }
    const int routes = last - first;
    const int chunks = min(routes, Routes);

    const int tid  = threadIdx.x;
    const bool consumer = tid < kUpMmaThreads0;
    // `ltid` is the thread's position inside its half, so the producer's row, half and chunk
    // indices are the single-body kernel's with no arithmetic change at all.
    const int ltid = consumer ? tid : tid - kUpMmaThreads0;

    int64_t gate_row       = 0;
    int64_t up_row         = 0;
    const std::uint8_t* gr = expert_base(banks.gate, expert, gate_row);
    const std::uint8_t* ur = expert_base(banks.up, expert, up_row);
    const int gate_bytes   = int(gate_row);
    const int up_bytes     = int(up_row);

    // The staging area is the single-body kernel's, byte for byte.
    std::int8_t* aw = reinterpret_cast<std::int8_t*>(up_mma_smem);
    std::int8_t* ab =
        aw + std::size_t(2 * 2) * (kUpMmaRows * kUpMmaIBlocks) * kUpMmaPitch;
    float2* wsc = reinterpret_cast<float2*>(ab + std::size_t(kUpActStages * Routes) * kUpMmaPitch);
    float2* asc = wsc + std::size_t(2 * 2 * 2) * (kUpMmaRows * kUpMmaIBlocks);

    const int steps = hidden / kUpMmaStage;

    // The split is the CTA's own second half, so there is exactly one i-block here; a second one
    // would have to claim threads this thread map has already given to the producers.
    static_assert(kUpMmaIBlocks == 1, "the warp-specialised gate/up splits one i-block in two");

    // --- producer half: the original stage map, one step ahead of the consumers -------------------
    if (!consumer) {
        const int amat   = (ltid >> 7) & 1;
        const int arow   = (ltid & 127) >> 1;
        const int ahalf  = ltid & 1;
        const int brow   = ltid >> 2;
        const int bchunk = ltid & 3;
        const int groups = hidden / 32;
        const std::uint8_t* arowp =
            amat == 0 ? gr + std::size_t(ibase + arow) * std::size_t(gate_bytes)
                      : ur + std::size_t(ibase + arow) * std::size_t(up_bytes);
        const auto stage_weights = [&](int step, int buf) {
            const int k = step * kUpMmaStage;
            float slo = 0.0f, shi = 0.0f;
            decode_up32<DTYPE>(arowp, k + 32 * ahalf,
                               &aw[((buf * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + arow) *
                                        kUpMmaPitch +
                                    32 * ahalf],
                               slo, shi);
            wsc[((buf * 2 + ahalf) * 2 + amat) * (kUpMmaRows * kUpMmaIBlocks) + arow] =
                make_float2(slo, shi);
        };
        const auto stage_acts = [&](int step, int slot) {
            const int k = step * kUpMmaStage;
#pragma unroll
            for (int r = brow; r < Routes; r += kUpMmaThreads0 / 4) {
                const int p   = first + min(r, chunks - 1);
                const int tok = route_tokens[p];
                cp_async<16, Cache::cg>(
                    &ab[(slot * Routes + r) * kUpMmaPitch + 16 * bchunk],
                    x_codes + std::size_t(tok) * std::size_t(hidden) + k + 16 * bchunk);
                const float s =
                    x_scales[std::size_t(tok) * std::size_t(groups) + step * 2 + (bchunk >> 1)];
                asc[(slot * 2 + (bchunk >> 1)) * Routes + r] = make_float2(s, s);
            }
            cp_commit();
        };
        // The activation copy of a step is issued one producer step early (its slot is 1 ahead of
        // the consumer's, and 4 slots deep), so the copy's latency is covered by the next step's
        // weight decode instead of landing on the handoff.
        if (steps > 0) { stage_acts(0, 0); }
        for (int step = 0; step < steps; ++step) {
            const int slot = step & 1;
            if (step >= 2) { up_ws_sync(kUpWsFreeB0 + slot); }
            stage_weights(step, slot);
            cp_wait<0>();
            // The consumer reads these bytes after the barrier; `bar.arrive` carries no fence of
            // its own, so each producer thread orders its own shared stores before arriving.
            __threadfence_block();
            up_ws_arrive(kUpWsReadyB0 + slot);
            if (step + 1 < steps) { stage_acts(step + 1, (step + 1) & 3); }
        }
        // Balance the two `free` barriers (the consumer's last one or two arrivals are still
        // outstanding) and keep the next item's first stores away from this item's last reads.
        if (steps >= 1) { up_ws_sync(kUpWsFreeB0); }
        if (steps >= 2) { up_ws_sync(kUpWsFreeB0 + 1); }
        return;
    }

    // --- consumer half: the original mma/route mapping ------------------------------------------
    const int lane = ltid & 31;
    const int warp = ltid >> 5;
    const int g    = lane >> 2; // mma row inside a 16-row tile
    const int c    = lane & 3;  // column pair inside an 8-route tile
    const int lm   = lane >> 3; // ldmatrix address group
    const int l8   = lane & 7;

    constexpr int kNT = Routes / (8 * (kUpMmaThreads0 / 32));
    float accg[kNT][4][4]{};
    float accu[kNT][4][4]{};
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);
    constexpr bool kSplit = up_per16_scale<DTYPE>();
    constexpr int kWarpsPerIBlock = kUpMmaThreads0 / 32;
    const int i_blk  = (warp / kWarpsPerIBlock) * kUpMmaRows;
    const int warp_n = warp % kWarpsPerIBlock;

    int buf = 0;
    for (int step = 0; step < steps; ++step) {
        // Wait on the producer's ready arrival for this slot, never on __syncthreads.
        up_ws_sync(kUpWsReadyB0 + buf);
        const int aslot = step % kUpActStages;
#pragma unroll
        for (int g32 = 0; g32 < 2; ++g32) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int nb    = 8 * warp_n + 64 * nt;
            const int b_row = nb + l8;
            unsigned bf0 = 0, bf1 = 0;
            common::ldmatrix_x2(bf0, bf1,
                                static_cast<unsigned>(__cvta_generic_to_shared(
                                    &ab[(aslot * Routes + b_row) * kUpMmaPitch + g32 * 32 +
                                        b_kt])));
            float2 next_wg0 = wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g];
            float2 next_wg8 =
                wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g + 8];
            float2 next_wu0 = wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g];
            float2 next_wu8 =
                wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk + g + 8];
            const float2 ac_pair0 = asc[(aslot * 2 + g32) * Routes + nb + 2 * c];
            const float2 ac_pair1 = asc[(aslot * 2 + g32) * Routes + nb + 2 * c + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                unsigned e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                common::ldmatrix_x4(f0, f1, f2, f3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &aw[((buf * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + i_blk +
                                               16 * i + a_row) *
                                                kUpMmaPitch +
                                            g32 * 32 + a_kt])));
                common::ldmatrix_x4(e0, e1, e2, e3,
                                    static_cast<unsigned>(__cvta_generic_to_shared(
                                        &aw[((buf * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + i_blk +
                                               16 * i + a_row) *
                                                kUpMmaPitch +
                                            g32 * 32 + a_kt])));
                const float2 wg0 = next_wg0;
                const float2 wg8 = next_wg8;
                const float2 wu0 = next_wu0;
                const float2 wu8 = next_wu8;
                if (i + 1 < 4) {
                    const int in = i_blk + 16 * (i + 1) + g;
                    next_wg0    = wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + in];
                    next_wg8 =
                        wsc[((buf * 2 + g32) * 2 + 0) * (kUpMmaRows * kUpMmaIBlocks) + in + 8];
                    next_wu0 = wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + in];
                    next_wu8 =
                        wsc[((buf * 2 + g32) * 2 + 1) * (kUpMmaRows * kUpMmaIBlocks) + in + 8];
                }
                const float2 ac0 = ac_pair0;
                const float2 ac1 = ac_pair1;
                int dg[2][4], du[2][4];
                if constexpr (kSplit) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        dg[h][0] = dg[h][1] = dg[h][2] = dg[h][3] = int(kMmaMagic);
                        du[h][0] = du[h][1] = du[h][2] = du[h][3] = int(kMmaMagic);
                        const unsigned g0 = h == 0 ? f0 : 0u;
                        const unsigned g1 = h == 0 ? f1 : 0u;
                        const unsigned g2 = h == 0 ? 0u : f2;
                        const unsigned g3 = h == 0 ? 0u : f3;
                        const unsigned c0 = h == 0 ? e0 : 0u;
                        const unsigned c1 = h == 0 ? e1 : 0u;
                        const unsigned c2 = h == 0 ? 0u : e2;
                        const unsigned c3 = h == 0 ? 0u : e3;
                        const unsigned b0 = h == 0 ? bf0 : 0u;
                        const unsigned b1 = h == 0 ? 0u : bf1;
                        common::mma_s8(dg[h][0], dg[h][1], dg[h][2], dg[h][3], g0, g1, g2, g3, b0, b1);
                        common::mma_s8(du[h][0], du[h][1], du[h][2], du[h][3], c0, c1, c2, c3, b0, b1);
                    }
                } else {
                    dg[0][0] = dg[0][1] = dg[0][2] = dg[0][3] = int(kMmaMagic);
                    du[0][0] = du[0][1] = du[0][2] = du[0][3] = int(kMmaMagic);
                    common::mma_s8(dg[0][0], dg[0][1], dg[0][2], dg[0][3], f0, f1, f2, f3, bf0, bf1);
                    common::mma_s8(du[0][0], du[0][1], du[0][2], du[0][3], e0, e1, e2, e3, bf0, bf1);
                }
                const int halves = kSplit ? 2 : 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h >= halves) { continue; }
                    const float gs0 = h == 0 ? wg0.x : wg0.y;
                    const float gs8 = h == 0 ? wg8.x : wg8.y;
                    const float us0 = h == 0 ? wu0.x : wu0.y;
                    const float us8 = h == 0 ? wu8.x : wu8.y;
                    accg[nt][i][0] = fmaf(gs0 * ac0.x, mma_bias(dg[h][0]), accg[nt][i][0]);
                    accg[nt][i][1] = fmaf(gs0 * ac1.x, mma_bias(dg[h][1]), accg[nt][i][1]);
                    accg[nt][i][2] = fmaf(gs8 * ac0.x, mma_bias(dg[h][2]), accg[nt][i][2]);
                    accg[nt][i][3] = fmaf(gs8 * ac1.x, mma_bias(dg[h][3]), accg[nt][i][3]);
                    accu[nt][i][0] = fmaf(us0 * ac0.x, mma_bias(du[h][0]), accu[nt][i][0]);
                    accu[nt][i][1] = fmaf(us0 * ac1.x, mma_bias(du[h][1]), accu[nt][i][1]);
                    accu[nt][i][2] = fmaf(us8 * ac0.x, mma_bias(du[h][2]), accu[nt][i][2]);
                    accu[nt][i][3] = fmaf(us8 * ac1.x, mma_bias(du[h][3]), accu[nt][i][3]);
                }
            }
        }
        }
        // Every shared read of this slot is behind us: hand it back to the producer.
        up_ws_arrive(kUpWsFreeB0 + buf);
        buf ^= 1;
    }

    // SiLU(gate) * up per (route, i), written where the scalar pass wrote it.
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int nb = 8 * warp_n + 64 * nt;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0   = 16 * i + g;
            const int col0 = nb + 2 * c;
            __nv_bfloat16* row0 = products +
                                   std::size_t(first + col0) * std::size_t(intermediate) + ibase +
                                   i_blk;
            if (col0 < chunks) {
                row0[r0]     = swiglu(accg[nt][i][0], accu[nt][i][0]);
                row0[r0 + 8] = swiglu(accg[nt][i][2], accu[nt][i][2]);
            }
            if (col0 + 1 < chunks) {
                __nv_bfloat16* row1 = row0 + std::size_t(intermediate);
                row1[r0]            = swiglu(accg[nt][i][1], accu[nt][i][1]);
                row1[r0 + 8]        = swiglu(accg[nt][i][3], accu[nt][i][3]);
            }
        }
    }
}

// P1-A′: one launch claiming (job, i-block) items dynamically. The static grid hands every SM
// the same number of CTAs, so an expert with one route-run and another with thirty leave it
// imbalanced; claiming evens it out. This is also the pull side the ring will later drive per
// expert - what is missing to make that a ring is that the item space is filled by the upload
// leg rather than by the launch, which is P1-B.
// Ledger 222: ncu on this kernel (the single largest consumer, 15.1% of 4K prefill GPU time) shows
// 146 registers/thread, so only one 256-thread block fits per SM: 16.7% occupancy, 2.01 active warps
// per scheduler, 57.6% of cycles with nothing eligible to issue, while DRAM sits at 10.7% and SM at
// 38.9% - latency-bound on occupancy, not bandwidth or math. Capping registers at 128 lets two blocks
// co-reside and took the 10-bit instance from 7058 to 5999 us. The narrower instantiations decode
// more per element and lose more than they gain from the cap, so it is applied only to DTYPE 10.
template <int DTYPE, int Routes>
// Ledger 229: `__launch_bounds__(256, 2)` alone left the 10-bit instantiation at 128 registers, and
// 2 blocks * 256 threads * 128 = 65536 is exactly the register file, so the hardware still scheduled
// one block per SM (ncu: Block Limit Registers 1). 124 leaves the margin that actually buys the second
// block; the other instantiations stay unconstrained until their own reduction lands.
__global__ __launch_bounds__(kUpMmaThreads, 1)
    __maxnreg__((DTYPE == 9 || DTYPE == 10 || DTYPE == 6 || DTYPE == 7 || DTYPE == 8) ? 124 : 255) void routed_swiglu_gate_up_item_kernel(
    const std::int8_t* x_codes, const float* x_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
    const std::int32_t* job_experts, const std::int32_t* job_columns,
    const moe_cuda::groupwise_int::GroupedInfo* info, int columns, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    __nv_bfloat16* products) {
    extern __shared__ __align__(16) std::uint8_t up_mma_smem[];
    // Ledger 230: an item is (job, pair of i-blocks); one 512-thread CTA covers both.
    constexpr int kRowsPerItem = kUpMmaRows * kUpMmaIBlocks;
    const int i_pairs = intermediate / kRowsPerItem;
    const int total   = info->jobs * i_pairs;
    for (int c = blockIdx.x; c < total; c += gridDim.x) {
        gate_up_mma_item<DTYPE, Routes>(x_codes, x_scales, hidden, intermediate, banks, route_tokens,
                             expert_offsets, job_experts, job_columns, info, columns, experts,
                             subset_kind, mask, ready, products, c / i_pairs,
                             (c % i_pairs) * kRowsPerItem, up_mma_smem);
    }
}

// Ledger 234: the warp-specialised launcher, `NINFER_GATEUP_WS=1`. 512 threads, one block an SM -
// the same 16 warps the 256-thread form already runs there at two blocks - so the register budget
// is the same 128 a thread and the shared bytes are unchanged.
template <int DTYPE, int Routes>
__global__ __launch_bounds__(kUpWsThreads, 1) void routed_swiglu_gate_up_item_ws_kernel(
    const std::int8_t* x_codes, const float* x_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
    const std::int32_t* job_experts, const std::int32_t* job_columns,
    const moe_cuda::groupwise_int::GroupedInfo* info, int columns, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    __nv_bfloat16* products) {
    extern __shared__ __align__(16) std::uint8_t up_mma_smem[];
    constexpr int kRowsPerItem = kUpMmaRows * kUpMmaIBlocks;
    const int i_pairs = intermediate / kRowsPerItem;
    const int total   = info->jobs * i_pairs;
    for (int c = blockIdx.x; c < total; c += gridDim.x) {
        gate_up_mma_item_ws<DTYPE, Routes>(x_codes, x_scales, hidden, intermediate, banks,
                                           route_tokens, expert_offsets, job_experts, job_columns,
                                           info, columns, experts, subset_kind, mask, ready,
                                           products, c / i_pairs,
                                           (c % i_pairs) * kRowsPerItem, up_mma_smem);
    }
}

// -------------------------------------------------------------------------------------------------
// Ledger 233: the f16 form of the routed gate/up mma, `NINFER_GATEUP_F16=1`, IQ3_XXS only.
//
// The int8 form above stages the codebook's codes as int8 and multiplies them with
// `mma.sync.m16n8k32.s8`. This form stages the same codes as halves and multiplies them with
// `mma.sync.m16n8k16.f32.f16.f16.f32`, which needs no int accumulator and therefore no
// `kMmaMagic` bias term: the product is read straight out of the mma as floats.
//
// Numerics are the same integers, exactly. A code is |value| <= 255 with a sign and satisfies the
// int8 operand the other form uses; a half holds any integer up to 2^11 exactly, the f16 product of
// two such codes is exact in f32 (22 bits), and a 32-term sum of them is an integer below 2^19 - so
// the f32 accumulator's partial sums are exact whatever order the tensor core adds them in, and the
// epilogue's `scale_gate * scale_act * sum` is the same `fmaf` the int8 form performs on its
// `int32` partial. The switch is off by default and the other encodings keep the int8 form.
//
// Why a 32-value step instead of the int8 form's 64: the group scale is a 32-value unit, so one step
// is exactly one scale, one `ltid` thread decodes one 32-group's half, and the ring below can stage a
// step ahead with a single `__syncthreads`. The staged row is 32 halves plus 8 halves of pad: 80
// bytes, the same bank spread the int8 stage uses (20 banks a row, so the eight rows of an `ldmatrix`
// land on disjoint banks), and 16-byte aligned at both k16 offsets.
constexpr int kUpF16Stage   = 32;  // k values staged per step: one 32-value group
constexpr int kUpF16Slots   = 3;   // ring depth: step+1 is loaded and decoded while step multiplies
constexpr int kUpF16PitchH  = 40;  // halves a staged row occupies: 32 values + 8 (bank spread)
constexpr int kUpF16Pitch   = kUpF16PitchH * 2;
constexpr int kUpF16Threads = 256;

// Two weight stages (gate, up) a slot, three slots, the route stage, and one float a scale.
constexpr std::size_t up_f16_smem_bytes() noexcept {
    return std::size_t(kUpF16Slots * 2) * kUpMmaRows * kUpF16Pitch +
           std::size_t(kUpF16Slots) * kUpMmaRoutes * kUpF16Pitch +
           std::size_t(kUpF16Slots * 2) * kUpMmaRows * sizeof(float) +
           std::size_t(kUpF16Slots) * kUpMmaRoutes * sizeof(float);
}

// Eight codebook bytes with the group's sign bits applied, as halves. Same values `up_store8` writes.
__device__ __forceinline__ void up_store8_f16(std::uint64_t entry, std::uint8_t signs,
                                              __half* dst) noexcept {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = int(std::uint8_t(entry >> (8 * j)));
        dst[j]      = __int2half_rn(((signs >> j) & 1u) != 0 ? -v : v);
    }
}

// The bytes one thread needs for its 16 values of an IQ3_XXS 32-value group: the superblock's scale,
// the group's sign selectors and scale nibble, and the four index bytes of the thread's half. Latched
// before the step's mma and consumed after it, the same one-step lookahead the int8 path uses.
struct UpF16Raw {
    std::uint32_t d;
    std::uint32_t aux;
    std::uint32_t qp;
};

__device__ __forceinline__ UpF16Raw up_f16_load(const std::uint8_t* row, int k, int h) noexcept {
    const std::uint8_t* sb = row + std::size_t(k >> 8) * 98;
    const int g            = (k & 255) >> 5;
    UpF16Raw r;
    r.d   = load_u16a(sb);
    r.aux = load_u32(sb + 66 + 4 * g);
    r.qp  = load_u32(sb + 2 + 8 * g + 4 * h);
    return r;
}

__device__ __forceinline__ void up_f16_decode(const UpF16Raw& r, int h, __half* dst,
                                              float& scale) noexcept {
    scale = half_to_float(std::uint16_t(r.d)) * (0.5f + float(r.aux >> 28)) * 0.5f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int l              = 2 * h + j;
        const std::uint8_t signs = kIq2xsSigns[(r.aux >> (7 * l)) & 127u];
        const std::uint32_t g1   = kIq3xxsGrid[(r.qp >> (8 * (2 * j))) & 0xffu];
        const std::uint32_t g2   = kIq3xxsGrid[(r.qp >> (8 * (2 * j + 1))) & 0xffu];
        up_store8_f16(std::uint64_t(g1) | (std::uint64_t(g2) << 32), signs, dst + 8 * j);
    }
}

// One i-block of one job in the f16 form: 64 i rows against the job's 64 routes, 32 k values a step.
// Warp `w` owns routes 8w..8w+7 (one n8 tile), and inside it the thread map is the int8 kernel's:
// `g`/`c` pick the two rows and the two-route pair of the four f32 accumulators, `lm`/`l8` address the
// 16x16 A tiles. The weight and route stages are loaded for step+1 at the top of step and written to
// the ring's free slot after the mma, so one `__syncthreads` at the bottom of the step both publishes
// the new slot and releases the one two steps back.
__device__ void gate_up_f16_item(const std::int8_t* x_codes, const float* x_scales, int hidden,
                                 int intermediate, ExpertBanks banks,
                                 const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
                                 const std::int32_t* job_experts, const std::int32_t* job_columns,
                                 const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
                                 int experts, ExpertSubsetKind subset_kind, const std::int32_t* mask,
                                 const std::int32_t* ready, __nv_bfloat16* products, int job, int ibase,
                                 std::uint8_t* up_f16_smem) {
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    if (ready != nullptr && (expert < 0 || expert >= experts || ready[expert] == 0)) { return; }
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    const bool valid = expert >= 0 && expert < experts && participates(subset_kind, mask, expert);
    if (!valid) { return; }
    if (ibase >= intermediate) { return; }
    const int routes = last - first;
    const int chunks = min(routes, kUpMmaRoutes);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int c    = lane & 3;
    const int lm   = lane >> 3;
    const int l8   = lane & 7;

    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* gr = expert_base(banks.gate, expert, gate_row);
    const std::uint8_t* ur = expert_base(banks.up, expert, up_row);
    const int gate_bytes   = int(gate_row);
    const int up_bytes     = int(up_row);

    __half* aw = reinterpret_cast<__half*>(up_f16_smem);
    __half* ab =
        aw + std::size_t(kUpF16Slots * 2) * kUpMmaRows * kUpF16PitchH;
    float* wsc =
        reinterpret_cast<float*>(ab + std::size_t(kUpF16Slots) * kUpMmaRoutes * kUpF16PitchH);
    float* asc = wsc + std::size_t(kUpF16Slots * 2) * kUpMmaRows;

    // Two threads a weight row (one 16-value half of the k32 each), four threads a route (eight codes
    // each). One i-block per CTA, so the maps cover the block exactly.
    const int amat  = (tid >> 7) & 1;
    const int arow  = (tid & 127) >> 1;
    const int ahalf = tid & 1;
    const std::uint8_t* arowp = amat == 0 ? gr + std::size_t(ibase + arow) * std::size_t(gate_bytes)
                                          : ur + std::size_t(ibase + arow) * std::size_t(up_bytes);
    const int brow   = tid >> 2;
    const int bchunk = tid & 3;
    const int groups = hidden / 32;

    // The route's own token row is fixed for the whole item, so its int8 codes and scales are read
    // once from the quantised layer input - the same operands the int8 form's cp.async copies.
    const int p_r             = first + min(brow, chunks - 1);
    const int tok             = route_tokens[p_r];
    const std::int8_t* x_row  = x_codes + std::size_t(tok) * std::size_t(hidden);
    const float* x_row_s      = x_scales + std::size_t(tok) * std::size_t(groups);

    const auto a_store = [&](std::uint64_t codes, float s, int slot) {
        __align__(16) __half hv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hv[j] = __int2half_rn(int(std::int8_t(std::uint8_t(codes >> (8 * j)))));
        }
        __half* dst = ab + std::size_t(slot * kUpMmaRoutes + brow) * kUpF16PitchH + 8 * bchunk;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(hv);
        asc[slot * kUpMmaRoutes + brow] = s;
    };
    const auto w_store = [&](const UpF16Raw& r, int slot) {
        __align__(16) __half hv[16];
        float scale = 0.0f;
        up_f16_decode(r, ahalf, hv, scale);
        __half* dst = aw + std::size_t(slot * 2 + amat) * kUpMmaRows * kUpF16PitchH +
                      std::size_t(arow) * kUpF16PitchH + 16 * ahalf;
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(hv);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(hv + 8);
        wsc[(slot * 2 + amat) * kUpMmaRows + arow] = scale;
    };

    float accg[4][4]{};
    float accu[4][4]{};
    const int a_row  = 8 * (lm & 1) + l8;
    const int a_kt   = 8 * (lm >> 1);
    const int b_kt   = 8 * ((lane >> 3) & 1);
    const int warp_n = warp;

    const int steps = hidden / kUpF16Stage;
    {
        const UpF16Raw w0 = up_f16_load(arowp, 0, ahalf);
        const std::uint64_t c0 =
            *reinterpret_cast<const std::uint64_t*>(x_row + 8 * bchunk);
        w_store(w0, 0);
        a_store(c0, x_row_s[0], 0);
    }
    __syncthreads();

    for (int step = 0; step < steps; ++step) {
        const int slot = step % kUpF16Slots;
        const int next = step + 1;
        UpF16Raw wr{};
        std::uint64_t cr = 0;
        float sr         = 0.0f;
        if (next < steps) {
            wr = up_f16_load(arowp, next * kUpF16Stage, ahalf);
            cr = *reinterpret_cast<const std::uint64_t*>(x_row + next * kUpF16Stage + 8 * bchunk);
            sr = x_row_s[next];
        }

        const __half* wg = aw + std::size_t(slot * 2 + 0) * kUpMmaRows * kUpF16PitchH;
        const __half* wu = aw + std::size_t(slot * 2 + 1) * kUpMmaRows * kUpF16PitchH;
        const __half* bb = ab + std::size_t(slot) * kUpMmaRoutes * kUpF16PitchH;
        const int b_row  = 8 * warp_n + l8;
        const auto bs = [&](int col) {
            return static_cast<unsigned>(
                __cvta_generic_to_shared(&bb[b_row * kUpF16PitchH + col]));
        };
        const auto as = [&](const __half* w, int row, int col) {
            return static_cast<unsigned>(
                __cvta_generic_to_shared(&w[row * kUpF16PitchH + col]));
        };
        unsigned b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        common::ldmatrix_x2(b0, b1, bs(b_kt));
        common::ldmatrix_x2(b2, b3, bs(16 + b_kt));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 16 * i + a_row;
            unsigned g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            unsigned e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            common::ldmatrix_x4(g0, g1, g2, g3, as(wg, row, a_kt));
            common::ldmatrix_x4(e0, e1, e2, e3, as(wu, row, a_kt));
            float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            common::mma_f16(dg[0], dg[1], dg[2], dg[3], g0, g1, g2, g3, b0, b1);
            common::mma_f16(du[0], du[1], du[2], du[3], e0, e1, e2, e3, b0, b1);
            common::ldmatrix_x4(g0, g1, g2, g3, as(wg, row, 16 + a_kt));
            common::ldmatrix_x4(e0, e1, e2, e3, as(wu, row, 16 + a_kt));
            common::mma_f16(dg[0], dg[1], dg[2], dg[3], g0, g1, g2, g3, b2, b3);
            common::mma_f16(du[0], du[1], du[2], du[3], e0, e1, e2, e3, b2, b3);
            const int r0    = 16 * i + g;
            const int n0    = 8 * warp_n + 2 * c;
            const float wg0 = wsc[(slot * 2 + 0) * kUpMmaRows + r0];
            const float wg8 = wsc[(slot * 2 + 0) * kUpMmaRows + r0 + 8];
            const float wu0 = wsc[(slot * 2 + 1) * kUpMmaRows + r0];
            const float wu8 = wsc[(slot * 2 + 1) * kUpMmaRows + r0 + 8];
            const float ag0 = asc[slot * kUpMmaRoutes + n0];
            const float ag1 = asc[slot * kUpMmaRoutes + n0 + 1];
            accg[i][0] = fmaf(wg0 * ag0, dg[0], accg[i][0]);
            accg[i][1] = fmaf(wg0 * ag1, dg[1], accg[i][1]);
            accg[i][2] = fmaf(wg8 * ag0, dg[2], accg[i][2]);
            accg[i][3] = fmaf(wg8 * ag1, dg[3], accg[i][3]);
            accu[i][0] = fmaf(wu0 * ag0, du[0], accu[i][0]);
            accu[i][1] = fmaf(wu0 * ag1, du[1], accu[i][1]);
            accu[i][2] = fmaf(wu8 * ag0, du[2], accu[i][2]);
            accu[i][3] = fmaf(wu8 * ag1, du[3], accu[i][3]);
        }
        if (next < steps) {
            const int nslot = next % kUpF16Slots;
            w_store(wr, nslot);
            a_store(cr, sr, nslot);
        }
        __syncthreads();
    }

    // SiLU(gate) * up per (route, i), where the int8 form writes it: one bf16 product a (packed route,
    // i), the operand the down pass and the int8 H quantiser both read.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0   = 16 * i + g;
        const int col0 = 8 * warp_n + 2 * c;
        __nv_bfloat16* row0 =
            products + std::size_t(first + col0) * std::size_t(intermediate) + ibase;
        if (col0 < chunks) {
            row0[r0]     = swiglu(accg[i][0], accu[i][0]);
            row0[r0 + 8] = swiglu(accg[i][2], accu[i][2]);
        }
        if (col0 + 1 < chunks) {
            __nv_bfloat16* row1 = row0 + std::size_t(intermediate);
            row1[r0]            = swiglu(accg[i][1], accu[i][1]);
            row1[r0 + 8]        = swiglu(accg[i][3], accu[i][3]);
        }
    }
}

// The item launcher: one launch claiming (job, i-block) items, the same claim the int8 form makes.
// 124 registers is the margin that actually buys two 256-thread blocks (ledger 229: 128 exactly fills
// the file and the hardware still schedules one); `__launch_bounds__` cannot be combined with it.
__global__ __maxnreg__(124) void
routed_swiglu_gate_up_item_f16_kernel(
    const std::int8_t* x_codes, const float* x_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
    const std::int32_t* job_experts, const std::int32_t* job_columns,
    const moe_cuda::groupwise_int::GroupedInfo* info, int columns, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    __nv_bfloat16* products) {
    extern __shared__ __align__(16) std::uint8_t up_f16_smem[];
    const int i_pairs = intermediate / kUpMmaRows;
    const int total   = info->jobs * i_pairs;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        gate_up_f16_item(x_codes, x_scales, hidden, intermediate, banks, route_tokens,
                         expert_offsets, job_experts, job_columns, info, columns, experts,
                         subset_kind, mask, ready, products, item / i_pairs,
                         (item % i_pairs) * kUpMmaRows, up_f16_smem);
    }
}

template <int DTYPE>
__global__ void routed_swiglu_gate_up_mma_kernel(
    const std::int8_t* x_codes, const float* x_scales, int hidden, int intermediate,
    ExpertBanks banks, const std::int32_t* route_tokens, const std::int32_t* expert_offsets,
    const std::int32_t* job_experts, const std::int32_t* job_columns,
    const moe_cuda::groupwise_int::GroupedInfo* info, int columns, int experts,
    ExpertSubsetKind subset_kind, const std::int32_t* mask, const std::int32_t* ready,
    __nv_bfloat16* products) {
    extern __shared__ __align__(16) std::uint8_t up_mma_smem[];
    gate_up_mma_item<DTYPE, kUpMmaRoutes>(x_codes, x_scales, hidden, intermediate, banks,
                         route_tokens, expert_offsets, job_experts, job_columns, info, columns,
                         experts, subset_kind, mask, nullptr, products, blockIdx.y,
                         blockIdx.x * (kUpMmaRows * kUpMmaIBlocks), up_mma_smem);
}

// Diagnostic (ledger 114): the scalar grouped pass's own value for a sampled set of (route, i) pairs,
// written beside the mma pass's, so the tensor-core gate/up can be bounded against the arithmetic it
// replaced rather than only against the token ids. One warp an element, `blockIdx.x` the job and
// `blockIdx.y` the sample. Enabled only by NINFER_MOE_GATE_UP_CHECK.
__global__ void check_gate_up_kernel(const __nv_bfloat16* x, int hidden, int intermediate,
                                     ExpertBanks banks, const std::int32_t* route_tokens,
                                     const std::int32_t* expert_offsets,
                                     const std::int32_t* job_experts, const std::int32_t* job_columns,
                                     const moe_cuda::groupwise_int::GroupedInfo* info, int columns,
                                     int experts, ExpertSubsetKind subset_kind,
                                     const std::int32_t* mask, const __nv_bfloat16* products,
                                     int stride, float* out) {
    const int job = blockIdx.x;
    if (info->direct != 0 || job >= info->jobs) { return; }
    const int expert = job_experts[job];
    const int base   = expert_offsets[expert];
    const int count  = expert_offsets[expert + 1] - base;
    const int first  = base + job_columns[job];
    const int last   = min(first + columns, base + count);
    if (expert < 0 || expert >= experts || !participates(subset_kind, mask, expert)) { return; }
    const int p    = first + (blockIdx.y % (last - first));
    const int i    = (blockIdx.y * stride) % intermediate;
    const int lane = threadIdx.x & 31;
    int64_t gate_row = 0;
    int64_t up_row   = 0;
    const std::uint8_t* g = expert_base(banks.gate, expert, gate_row);
    const std::uint8_t* u = expert_base(banks.up, expert, up_row);
    float gv = 0.0f, uv = 0.0f;
    warp_row_dot_pair(banks.gate.type, g + std::size_t(i) * std::size_t(gate_row), banks.up.type,
                      u + std::size_t(i) * std::size_t(up_row),
                      x + std::size_t(route_tokens[p]) * std::size_t(hidden), hidden,
                      banks.gate.groups_per_block, banks.gate.type_bytes,
                      banks.up.groups_per_block, banks.up.type_bytes, gv, uv);
    if (lane != 0) { return; }
    const float ref = __bfloat162float(swiglu(gv, uv));
    const float got =
        __bfloat162float(products[std::size_t(p) * std::size_t(intermediate) + std::size_t(i)]);
    float* slot = out + (std::size_t(blockIdx.x) * gridDim.y + blockIdx.y) * 3;
    slot[0]     = ref;
    slot[1]     = got;
    slot[2]     = float(banks.gate.type);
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

// The int8 copy of the products the mma down pass multiplies: one code a value and one scale a 32-value
// group, over the same `top_k * tokens` packed rows the products are priced for.
std::size_t down_h_i8_bytes(int top_k, int intermediate, int tokens) {
    if (intermediate <= 0) { return 0; }
    const std::size_t groups = std::size_t(intermediate) / 32;
    const std::size_t rows   = std::size_t(top_k) * std::size_t(tokens > 0 ? tokens : 1);
    return rows * (std::size_t(intermediate) + groups * sizeof(float));
}

// The down pass can only take the tensor-core form when the bank's encoding has one scale a 32-value
// group and the geometry stages whole k64 steps: Q2_0 (64-value blocks, the model's majority) and
// IQ4_NL (32-value blocks). Anything else keeps the scalar grouped pass.
// Ledger 224: the down stage's shared-memory footprint, templated on the job's route width.
template <int Routes>
__host__ __device__ constexpr std::size_t down_mma_smem_bytes(const ExpertBank& down) noexcept {
    return std::size_t(kDownMmaRows) * std::size_t(down.row_bytes) +
           2 * std::size_t(kDownMmaRows + Routes) * std::size_t(kDownMmaPitch) +
           4 * std::size_t(kDownMmaRows + Routes) * sizeof(float);
}

bool down_mma_applies(const ExpertBank& down, int hidden, int intermediate,
                      int routes = kDownMmaRoutes) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_MOE_DOWN_MMA");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    const std::size_t bytes =
        routes == 128 ? down_mma_smem_bytes<128>(down) : down_mma_smem_bytes<64>(down);
    return enabled && (down.type == 3 || down.type == 4) && hidden % kDownMmaRows == 0 &&
           intermediate % kDownMmaStage == 0 && down.row_bytes > 0 && down.row_bytes % 4 == 0 &&
           bytes <= 99u * 1024u;
}

// The int8 copy of the token rows the mma gate/up pass multiplies: one code a value and one scale a
// 32-value group, over the call's own tokens (not the packed routes: a route reads its token's row, so
// the layer's input is quantised once and shared by every route that names it).
std::size_t routed_x_i8_bytes(int hidden, int tokens) {
    if (hidden <= 0 || tokens <= 0) { return 0; }
    const std::size_t groups = std::size_t(hidden) / 32;
    return std::size_t(tokens) * (std::size_t(hidden) + groups * sizeof(float));
}

// Where that copy starts: behind the products, the grouping tables, the contributions and the int8 H,
// in the order `routed_swiglu_workspace_bytes` prices them.
std::size_t routed_x_i8_offset(int top_k, int intermediate, int hidden, int experts, int tokens) {
    const std::size_t contrib_offset =
        (products_bytes(top_k, intermediate, tokens) + grouped_bytes(top_k, experts, tokens) +
         (kDownContribAlign - 1)) /
        kDownContribAlign * kDownContribAlign;
    const std::size_t h_offset = (contrib_offset + down_contrib_bytes(top_k, hidden, tokens) +
                                  kDownContribAlign - 1) /
                                 kDownContribAlign * kDownContribAlign;
    const std::size_t h_bytes = (down_h_i8_bytes(top_k, intermediate, tokens) + kDownContribAlign - 1) /
                                kDownContribAlign * kDownContribAlign;
    return h_offset + h_bytes;
}

// The gate/up pass can take the tensor-core form when both matrices are one of the 256-value
// superblock encodings the int8 decode covers, the same type, and the geometry stages whole steps.
// Anything else keeps the scalar grouped pass; `NINFER_MOE_GATE_UP_MMA=0` is the A/B switch.
bool gate_up_mma_applies(const ExpertBanks& banks, int hidden, int intermediate) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_MOE_GATE_UP_MMA");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    const int type = banks.gate.type;
    return enabled && type == banks.up.type && type >= 6 && type <= 10 &&
           banks.gate.row_bytes == banks.up.row_bytes && hidden % kUpMmaStage == 0 &&
           intermediate % kUpMmaRows == 0 && banks.gate.row_bytes > 0;
}

std::size_t routed_swiglu_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                          int tokens) {
    if (top_k <= 0 || intermediate <= 0) { return 0; }
    // The grouped resident prefill keeps its own scratch (route lists, gated rows, down
    // contributions). Price it in both the plan and the launch so the arena hands out one span.
    const std::size_t grouped_prefill =
        std::getenv("NINFER_GGML_GROUPED") != nullptr
            ? grouped_prefill_workspace_bytes(top_k, intermediate, hidden, experts, tokens)
            : 0;
    // Audit 235 (P1): the Strata-style int8-IQ path has its own scratch (xa int8, H int8, sliced
    // FP32 contributions, route/tile tables); price it when its env switch is on.
    const std::size_t grouped_iq_int8 =
        std::getenv("NINFER_GGML_GROUPED_IQINT8") != nullptr
            ? grouped_iq_int8_workspace_bytes(top_k, intermediate, hidden, experts, tokens)
            : 0;
    const std::size_t products = products_bytes(top_k, intermediate, tokens);
    // The blocked form needs its grouping tables beside the products, and the down pass its per-route
    // contributions (ledger 106) and the int8 products the mma form reads (ledger 107); priced here for
    // the same reason the products are - the plan and the launch have to ask for the same shape. The
    // int8 activation the mma gate/up reads (ledger 114) is priced the same way, unconditionally: the
    // pricer cannot see the bank's encoding, and one formula for both sides is what keeps the arena
    // from being asked for two spans.
    if (!row_block_applies(top_k, experts, tokens)) {
        return std::max(std::max(products, grouped_prefill), grouped_iq_int8);
    }
    const std::size_t tables = grouped_bytes(top_k, experts, tokens);
    const std::size_t aligned = (products + tables + (kDownContribAlign - 1)) / kDownContribAlign *
                                kDownContribAlign;
    const std::size_t contrib = down_contrib_bytes(top_k, hidden, tokens);
    const std::size_t h_i8    = (down_h_i8_bytes(top_k, intermediate, tokens) + kDownContribAlign - 1) /
                             kDownContribAlign * kDownContribAlign;
    const std::size_t x_i8 = (routed_x_i8_bytes(hidden, tokens) + kDownContribAlign - 1) /
                             kDownContribAlign * kDownContribAlign;
    return std::max(std::max(aligned + contrib + h_i8 + x_i8, grouped_prefill), grouped_iq_int8);
}

// P1-C (ledger 141): the streaming workspace's own size - the same carve as the one-shot form, so
// both layouts agree byte for byte. The caller allocates it once per layer and the segment calls
// share it: products at the base, the grouped tables behind them, the contributions and the int8
// product stages after, exactly where the one-shot carve puts them.
std::size_t moe_stream_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                       int tokens) {
    if (top_k <= 0 || intermediate <= 0 || !row_block_applies(top_k, experts, tokens)) { return 0; }
    const std::size_t products = products_bytes(top_k, intermediate, tokens);
    const std::size_t tables   = grouped_bytes(top_k, experts, tokens);
    const std::size_t aligned  = (products + tables + (kDownContribAlign - 1)) / kDownContribAlign *
                               kDownContribAlign;
    const std::size_t contrib = down_contrib_bytes(top_k, hidden, tokens);
    const std::size_t h_i8    = (down_h_i8_bytes(top_k, intermediate, tokens) + kDownContribAlign - 1) /
                             kDownContribAlign * kDownContribAlign;
    const std::size_t x_i8 = (routed_x_i8_bytes(hidden, tokens) + kDownContribAlign - 1) /
                             kDownContribAlign * kDownContribAlign;
    return aligned + contrib + h_i8 + x_i8;
}

MoeStreamWorkspace carve_moe_stream_workspace(void* base, int top_k, int intermediate, int hidden,
                                              int experts, int tokens) {
    MoeStreamWorkspace out;
    out.products = base;
    out.tables   = reinterpret_cast<std::uint8_t*>(base) + products_bytes(top_k, intermediate, tokens);
    const std::size_t contrib_offset =
        (products_bytes(top_k, intermediate, tokens) + grouped_bytes(top_k, experts, tokens) +
         (kDownContribAlign - 1)) /
        kDownContribAlign * kDownContribAlign;
    out.contrib = reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(base) + contrib_offset);
    return out;
}

// P1-C v2 fix: the public carve of the tables alone (the internal carve_grouped keeps its name).
moe_cuda::groupwise_int::GroupedStorage carve_grouped_tables(void* base, int top_k, int experts,
                                                              int tokens) {
    return carve_grouped(base, top_k, experts, tokens);
}

void launch_routed_swiglu(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                          int experts, int top_k, const ExpertSubset& subset, MoeEpilogue mode,
                          const Tensor& ids, const Tensor& coefficients, const SharedExpert* shared,
                          Tensor& out, MemoryArena& workspace, cudaStream_t stream,
                          MoeStreamWorkspace* ws, bool defer_reduce) {

    // Audit 235 (P1): the Strata-style fused int8-IQ prompt-expert path.  Opt-in via
    // NINFER_GGML_GROUPED_IQINT8=1; the Flash-Next geometry and the 5 IQ gate/up + 2 down types
    // only.  Everything else (other families, other shapes, small token counts) falls through to
    // the existing paths unchanged.
    static const bool iq_int8_on = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_IQINT8");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    if (iq_int8_on && shared == nullptr && subset.kind == ExpertSubsetKind::All && ws == nullptr &&
        !defer_reduce && x.ne[1] >= 64 &&
        grouped_iq_int8_supported(banks, hidden, intermediate, experts, top_k)) {
        launch_grouped_iq_int8(x, banks, hidden, intermediate, experts, top_k, mode, ids,
                               coefficients, out, workspace, stream);
        return;
    }

    // NINFER_GGML_GROUPED=1: the resident expert-major prefill. The token form runs one GEMV per
    // route, so an expert's rows are re-read by every route that names it (~32x at a 1024-token
    // chunk); the grouped form reads them once per tile and reuses the tile across the expert's
    // routes. Opt-in, and only for the all-route form the resident prefill uses.
    if (std::getenv("NINFER_GGML_GROUPED") != nullptr && shared == nullptr &&
        subset.kind == ExpertSubsetKind::All && ws == nullptr && !defer_reduce &&
        x.ne[1] >= 64 && grouped_prefill_supported(banks, hidden, intermediate, experts, top_k)) {
        launch_grouped_prefill(x, banks, hidden, intermediate, experts, top_k, mode, ids,
                               coefficients, out, workspace, stream);
        return;
    }
    if (std::getenv("NINFER_RING_PROBE") != nullptr) {
        std::fprintf(stderr, "[ring-probe] launch tokens=%d grouped=%d ws=%p defer=%d\n",
                     x.ne[1], int(row_block_applies(top_k, experts, x.ne[1])), ws != nullptr,
                     int(defer_reduce));
        std::fflush(stderr);
    }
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
    void* scratch_base = nullptr;
    if (ws == nullptr) {
        scratch_base = workspace.alloc_bytes(
                               routed_swiglu_workspace_bytes(top_k, intermediate, hidden, experts, tokens),
                               1)
                           .data;
    }
    auto* products = ws != nullptr ? static_cast<__nv_bfloat16*>(ws->products)
                                  : static_cast<__nv_bfloat16*>(scratch_base);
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
    // Ledger 224: the routed-row tile, chosen the way Strata's fused prompt experts do - by the
    // average routed rows an expert carries this launch (`tokens*top_k/experts`). Their measured
    // crossovers put the 128-row tile ahead only once an expert's run fills it (about 120 rows an
    // expert and up), so below that the 64-row tile the kernel has always used is kept. The tile is
    // also the job width: a narrower tile would leave a wider job's surplus routes unprocessed.
    const int route_tile = expert_row_tile(tokens, top_k, experts);
    const int block      = route_tile > kUpMmaRoutes ? route_tile : std::min(row_block_from_env(), route_tile);
    const int gate_bytes = banks.gate.row_bytes;
    const int up_bytes   = banks.up.row_bytes;
    const std::size_t staged = std::size_t(warps_per_block) * std::size_t(gate_bytes + up_bytes);
    const bool grouped = row_block_applies(top_k, experts, tokens) && staged <= 48u * 1024u;
    moe_cuda::groupwise_int::GroupedStorage groups{};
    const int jobs = tokens * top_k / block + experts;
    if (grouped) {
        auto* tables = ws != nullptr ? ws->tables
                                     : static_cast<void*>(reinterpret_cast<std::uint8_t*>(products) +
                                                            products_bytes(top_k, intermediate, tokens));
        groups       = carve_grouped(tables, top_k, experts, tokens);
        if (ws == nullptr || !ws->tables_grouped) {
            moe_cuda::groupwise_int::GroupedPlan plan;
            plan.columns = block; // a job's rows: the integer path's `columns`, not a new knob
            const ExpertRoutes routes{ids, coefficients};
            const CudaExecutionView grouping{stream, 0, Device{}};
            const auto shape_kind = grouped_shape_kind(hidden);
            moe_cuda::groupwise_int::launch_group_count_scan(routes, subset, plan, shape_kind,
                                                             groups, grouping, nullptr);
            moe_cuda::groupwise_int::launch_group_index(routes, shape_kind, groups, grouping);
            if (ws != nullptr) { ws->tables_grouped = true; }
        }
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

    const bool gate_up_mma =
        grouped && gate_up_mma_applies(banks, hidden, intermediate);
    // P1-A′ (ledger 140): the item launches' switch, at function scope so both passes see it.
    static const bool expert_item = [] {
        const char* v = std::getenv("NINFER_EXPERT_ITEM");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    // P1-C v2 (ledger 142): the ring's ready bitmap, null in the one-shot form.
    const std::int32_t* ready = ws != nullptr ? ws->ready : nullptr;
    if (gate_up_mma) {
        // Ledger 114: the tensor-core gate/up. The layer's input is quantised to int8 once per call
        // (one scale a 32-value group, the quantiser the int8 H copy already uses), then each job's
        // block stages its 64 i rows of gate and up out of shared into mma A fragments and multiplies
        // an activation fragment shared by both matrices and all four m16 tiles.
        const std::size_t x_offset = routed_x_i8_offset(top_k, intermediate, hidden, experts, tokens);
        auto* x_codes =
            reinterpret_cast<std::int8_t*>(reinterpret_cast<std::uint8_t*>(products) + x_offset);
        auto* x_scales =
            reinterpret_cast<float*>(x_codes + std::size_t(tokens) * std::size_t(hidden));
        const int x_groups  = hidden / 32;
        const int h_threads = 128;
        kernel_census_note("ggml::quantize_x_i8", tokens, tokens);
        quantize_h_i8_kernel<<<(tokens * x_groups + h_threads - 1) / h_threads, h_threads, 0,
                               stream>>>(static_cast<const __nv_bfloat16*>(x.data), tokens, hidden,
                                         x_codes, x_scales);
        CUDA_CHECK(cudaGetLastError());
        // Ledger 230: an item is (job, pair of i-blocks); both the item and the static grid count pairs.
        constexpr int kRowsPerItem = kUpMmaRows * kUpMmaIBlocks;
        const int up_i_pairs = intermediate / kRowsPerItem;
        const int up_items   = jobs * up_i_pairs;
        const std::size_t up_smem =
            route_tile == 128 ? up_mma_smem_bytes<128>() : up_mma_smem_bytes<64>();
        if (expert_item && up_items > 0) {
            // P1-A′: one launch claiming (job, i-block) items; see the kernel's note.
            const dim3 ugrid(std::min(up_items, 4096), 1, 1);
            // Ledger 233: the f16 form, an opt-in experiment over IQ3_XXS only (see the kernel's
            // note). Everything else, and the default, keeps the int8 mma the rest of the file uses.
            static const bool gate_f16 = [] {
                const char* v = std::getenv("NINFER_GATEUP_F16");
                return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
            }();
            // Ledger 289: default OFF again. The ncu single-launch win (13.26M -> 12.16M cycles) does
            // not survive the real 4K mix: a same-session nsys A/B over all 144 launches reads
            // gate_up 566.5 ms (256-thread) vs 605.3 ms (warp-specialised), i.e. +6.9%. =1 keeps it
            // for further work on the consumer-side mma pipeline.
            static const bool gate_ws = [] {
                const char* v = std::getenv("NINFER_GATEUP_WS");
                return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
            }();
            if (gate_ws && route_tile == 64) {
                kernel_census_note("ggml::routed_swiglu_gate_up_item_ws", tokens, up_items);
#define NINFER_LAUNCH_UP_MMA_WS(T, R, G)                                                           \
    do {                                                                                           \
        static const bool reserved = [] {                                                          \
            CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_ws_kernel<T, R>,             \
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,           \
                                            int(up_mma_smem_bytes<R>())));                         \
            CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_ws_kernel<T, R>,             \
                                            cudaFuncAttributePreferredSharedMemoryCarveout,         \
                                            100));                                                 \
            return true;                                                                           \
        }();                                                                                       \
        (void)reserved;                                                                            \
        routed_swiglu_gate_up_item_ws_kernel<T, R><<<G, kUpWsThreads, up_smem, stream>>>(           \
            x_codes, x_scales, hidden, intermediate, banks, groups.tokens, groups.offsets,          \
            groups.job_experts, groups.job_columns, groups.info, block, experts, subset.kind,       \
            mask_ptr, ready, products);                                                            \
    } while (0)
                switch (banks.gate.type) {
                case 6: NINFER_LAUNCH_UP_MMA_WS(6, 64, ugrid); break;
                case 7: NINFER_LAUNCH_UP_MMA_WS(7, 64, ugrid); break;
                case 8: NINFER_LAUNCH_UP_MMA_WS(8, 64, ugrid); break;
                case 9: NINFER_LAUNCH_UP_MMA_WS(9, 64, ugrid); break;
                case 10: NINFER_LAUNCH_UP_MMA_WS(10, 64, ugrid); break;
                default: break;
                }
#undef NINFER_LAUNCH_UP_MMA_WS
                CUDA_CHECK(cudaGetLastError());
            } else if (gate_f16 && banks.gate.type == 9 && route_tile == 64) {
                const std::size_t f16_smem = up_f16_smem_bytes();
                static const bool f16_reserved = [f16_smem] {
                    CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_f16_kernel,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    int(f16_smem)));
                    CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_f16_kernel,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    100));
                    return true;
                }();
                (void)f16_reserved;
                kernel_census_note("ggml::routed_swiglu_gate_up_item_f16", tokens, up_items);
                routed_swiglu_gate_up_item_f16_kernel<<<ugrid, kUpF16Threads, f16_smem, stream>>>(
                    x_codes, x_scales, hidden, intermediate, banks, groups.tokens, groups.offsets,
                    groups.job_experts, groups.job_columns, groups.info, block, experts, subset.kind,
                    mask_ptr, ready, products);
                CUDA_CHECK(cudaGetLastError());
            } else {
                kernel_census_note("ggml::routed_swiglu_gate_up_item", tokens, up_items);
#define NINFER_LAUNCH_UP_MMA(T, R, G)                                                             \
    do {                                                                                             \
        static const bool reserved = [] {                                                            \
            CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_kernel<T, R>,                 \
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,             \
                                            int(up_mma_smem_bytes<R>())));                           \
            CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_gate_up_item_kernel<T, R>,                 \
                                            cudaFuncAttributePreferredSharedMemoryCarveout,          \
                                            100));                                                   \
            return true;                                                                             \
        }();                                                                                         \
        (void)reserved;                                                                              \
        routed_swiglu_gate_up_item_kernel<T, R><<<G, kUpMmaThreads, up_smem, stream>>>(               \
            x_codes, x_scales, hidden, intermediate, banks, groups.tokens, groups.offsets,            \
            groups.job_experts, groups.job_columns, groups.info, block, experts, subset.kind,         \
            mask_ptr, ready, products);                                                               \
    } while (0)
                if (route_tile == 128) {
                    switch (banks.gate.type) {
                    case 6: NINFER_LAUNCH_UP_MMA(6, 128, ugrid); break;
                    case 7: NINFER_LAUNCH_UP_MMA(7, 128, ugrid); break;
                    case 8: NINFER_LAUNCH_UP_MMA(8, 128, ugrid); break;
                    case 9: NINFER_LAUNCH_UP_MMA(9, 128, ugrid); break;
                    case 10: NINFER_LAUNCH_UP_MMA(10, 128, ugrid); break;
                    default: break;
                    }
                } else {
                    switch (banks.gate.type) {
                    case 6: NINFER_LAUNCH_UP_MMA(6, 64, ugrid); break;
                    case 7: NINFER_LAUNCH_UP_MMA(7, 64, ugrid); break;
                    case 8: NINFER_LAUNCH_UP_MMA(8, 64, ugrid); break;
                    case 9: NINFER_LAUNCH_UP_MMA(9, 64, ugrid); break;
                    case 10: NINFER_LAUNCH_UP_MMA(10, 64, ugrid); break;
                    default: break;
                    }
                }
#undef NINFER_LAUNCH_UP_MMA
            }
        } else {
            const dim3 ugrid(up_i_pairs, jobs);
            kernel_census_note("ggml::routed_swiglu_gate_up_mma", tokens, ugrid.x * jobs);
#define NINFER_LAUNCH_UP_MMA(T, K, G)                                                             \
    K<T><<<G, kUpMmaThreads, up_smem, stream>>>(x_codes, x_scales, hidden, intermediate,       \
        banks, groups.tokens, groups.offsets, groups.job_experts, groups.job_columns,          \
        groups.info, block, experts, subset.kind, mask_ptr, ready, products)
            switch (banks.gate.type) {
            case 6: NINFER_LAUNCH_UP_MMA(6, routed_swiglu_gate_up_mma_kernel, ugrid); break;
            case 7: NINFER_LAUNCH_UP_MMA(7, routed_swiglu_gate_up_mma_kernel, ugrid); break;
            case 8: NINFER_LAUNCH_UP_MMA(8, routed_swiglu_gate_up_mma_kernel, ugrid); break;
            case 9: NINFER_LAUNCH_UP_MMA(9, routed_swiglu_gate_up_mma_kernel, ugrid); break;
            case 10: NINFER_LAUNCH_UP_MMA(10, routed_swiglu_gate_up_mma_kernel, ugrid); break;
            default: break; // unreachable: `gate_up_mma_applies` admitted only these
            }
#undef NINFER_LAUNCH_UP_MMA
        }
        CUDA_CHECK(cudaGetLastError());
        static const bool check = std::getenv("NINFER_MOE_GATE_UP_CHECK") != nullptr;
        if (check) {
            // The scalar pass's value for a sample of (route, i) pairs, beside the mma pass's, so the
            // int8 operands' error is a number and not a token divergence.
            constexpr int kSamples = 8;
            float* out = nullptr;
            if (cudaMalloc(&out, std::size_t(jobs) * kSamples * 3 * sizeof(float)) == cudaSuccess) {
                // All ones is a NaN, so a slot no block wrote is skipped instead of read as a match.
                (void)cudaMemsetAsync(out, 0xFF, std::size_t(jobs) * kSamples * 3 * sizeof(float),
                                      stream);
                check_gate_up_kernel<<<dim3(jobs, kSamples), 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks,
                    groups.tokens, groups.offsets, groups.job_experts, groups.job_columns,
                    groups.info, block, experts, subset.kind, mask_ptr, products, 37, out);
                CUDA_CHECK(cudaGetLastError());
                std::vector<float> host(std::size_t(jobs) * kSamples * 3);
                (void)cudaMemcpy(host.data(), out, host.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost);
                (void)cudaFree(out);
                double worst = 0.0, abs_ref = 0.0, abs_err = 0.0;
                int n = 0, at = -1, type_at = -1;
                for (std::size_t s = 0; s + 2 < host.size(); s += 3) {
                    if (host[s] != host[s]) { continue; } // never written
                    const double ref = host[s], got = host[s + 1];
                    const double err = std::fabs(got - ref);
                    abs_ref += std::fabs(ref);
                    abs_err += err;
                    ++n;
                    if (err > worst) {
                        worst   = err;
                        at      = int(s / 3);
                        type_at = int(host[s + 2]);
                    }
                }
                std::printf("[up-check] tokens=%d type=%d pairs=%d mean_ref=%.6f mean_abs_err=%.6f "
                            "max_abs_err=%.6f worst_at=%d ref=%.6f got=%.6f\n",
                            tokens, type_at, n, n > 0 ? abs_ref / n : 0.0, n > 0 ? abs_err / n : 0.0,
                            worst, at, at >= 0 ? host[std::size_t(at) * 3] : 0.0,
                            at >= 0 ? host[std::size_t(at) * 3 + 1] : 0.0);
                std::fflush(stdout);
            }
        }
    } else if (grouped) {
        const dim3 grid((intermediate + tile - 1) / tile, jobs);
        kernel_census_note("ggml::routed_swiglu_gate_up_grouped", tokens, grid.x * jobs);
        routed_swiglu_gate_up_grouped_kernel<<<grid, rows, staged, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks, groups.tokens,
            groups.offsets, groups.job_experts, groups.job_columns, groups.info, block, experts,
            subset.kind, mask_ptr, products, tile, gate_bytes, up_bytes);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const bool native_q8_gu = native_q8_wanted(banks) && native_q8_banks(banks, hidden, intermediate);
        // Default on (round 27 numeric gate): PPL 14.529463 identical to the legacy path and the
        // 24-token ids prefix coincides. NINFER_GGML_UP_V2=0 opts out for the A/B.
        static const bool decode_up_v2 = [] {
            const char* value = std::getenv("NINFER_GGML_UP_V2");
            return value == nullptr || (*value != '\0' && std::strtol(value, nullptr, 10) != 0);
        }();
        // Round 20: IQ3_XXS (9) / IQ3_S (10) join the v2 decode token kernel for decode-width
        // steps (tokens <= 8: single-token decode and the speculative verify rectangle). Wide
        // prefill keeps its existing grouped/mma path.
        const bool iq3_decode = tokens <= 8 && (banks.gate.type == 9 || banks.gate.type == 10);
        const bool v2_up = decode_up_v2 &&
                           ((banks.gate.type >= 0 && banks.gate.type <= 2) || iq3_decode) &&
                           banks.gate.type == banks.up.type && hidden % 32 == 0 &&
                           intermediate % 32 == 0;
        const auto& native_tuning = native_q8_tuning();
        const int native_tile = native_tuning.gate_tile > 0 ? native_tuning.gate_tile : tile;
        const int native_threads = native_q8_gu ? native_tuning.threads : rows;
        const dim3 gate_grid((intermediate + native_tile - 1) / native_tile, tokens * top_k);
        kernel_census_note("ggml::routed_swiglu_gate_up", tokens, gate_grid.x * gate_grid.y);
        if (v2_up) {
            static const int v2_debug = std::getenv("NINFER_V2_SELFCHECK") != nullptr ? 1 : 0;
            static const int up_tile = native_env_int("NINFER_GGML_UP_TILE", 32);
            static const int up_threads = native_env_int("NINFER_GGML_UP_THREADS", 256);
            static const int decode_wide = native_env_int("NINFER_GGML_DECODE_WIDE", 0);
            const std::size_t v2_smem = std::size_t(hidden) * sizeof(__nv_bfloat16);
            const dim3 v2_grid((intermediate + up_tile - 1) / up_tile, tokens * top_k);
            kernel_census_note("ggml::decode_v2_gate_up", tokens, v2_grid.x * v2_grid.y);
            const __nv_bfloat16* v2x = static_cast<const __nv_bfloat16*>(x.data);
            bool up_done = false;
            /* split-K prototype */
            {
                const char* splitk_env = std::getenv("NINFER_GGML_DECODE_SPLITK");
                const int splitk = splitk_env != nullptr
                                       ? std::max(2, std::min(8, int(std::strtol(splitk_env, nullptr, 10))))
                                       : 0;
                if (splitk > 1 && (banks.gate.type == 0 || banks.gate.type == 1) &&
                    banks.gate.type == banks.up.type && hidden % (256 * splitk) == 0 &&
                    up_tile % (up_threads / 32) == 0) {
                    static float* splitk_partial = nullptr;
                    static std::size_t splitk_cap = 0;
                    const std::size_t need = std::size_t(tokens) * std::size_t(top_k) *
                                             std::size_t(intermediate) * 2 * std::size_t(splitk) *
                                             sizeof(float);
                    if (need > splitk_cap) {
                        if (splitk_partial != nullptr) { (void)cudaFree(splitk_partial); }
                        if (cudaMalloc(reinterpret_cast<void**>(&splitk_partial), need) != cudaSuccess) {
                            splitk_partial = nullptr;
                            splitk_cap = 0;
                            throw std::runtime_error("splitk partial allocation failed");
                        }
                        splitk_cap = need;
                    }
                    const std::size_t sk_smem = std::size_t(hidden) * sizeof(__nv_bfloat16);
                    const dim3 sk_grid(v2_grid.x, tokens * top_k * splitk);
                    const __nv_bfloat16* skx = static_cast<const __nv_bfloat16*>(x.data);
                    if (banks.gate.type == 0) {
                        ggml_decode_splitk_gate_up_kernel<0><<<sk_grid, up_threads, sk_smem, stream>>>(
                            skx, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                            mask_ptr, splitk_partial, up_tile, splitk);
                    } else {
                        ggml_decode_splitk_gate_up_kernel<1><<<sk_grid, up_threads, sk_smem, stream>>>(
                            skx, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                            mask_ptr, splitk_partial, up_tile, splitk);
                    }
                    const int total_rows = tokens * top_k * intermediate;
                    ggml_decode_splitk_combine_kernel<<<(total_rows + 255) / 256, 256, 0, stream>>>(
                        splitk_partial, total_rows, splitk, products);
                    CUDA_CHECK(cudaGetLastError());
                    up_done = true;
                }
            }
            if (up_done) { } else if (std::getenv("NINFER_GGML_DECODE_DM") != nullptr &&
                (banks.gate.type == 0 || banks.gate.type == 1) && hidden % 256 == 0 &&
                !a8_env_off("NINFER_GGML_DECODE_DM_UP")) {
                constexpr int dm_rows = kDmWarps * kDmRowsPerWarp;
                const dim3 dm_grid((intermediate + dm_rows - 1) / dm_rows, tokens * top_k);
                const std::size_t dm_smem =
                    std::size_t(hidden) + std::size_t(hidden / 32) * 8;
                const __nv_bfloat16* dmx = static_cast<const __nv_bfloat16*>(x.data);
                if (banks.gate.type == 0) {
                    ggml_decode_dm_gate_up_kernel<0><<<dm_grid, kDmBlock, dm_smem, stream>>>(
                        dmx, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                        mask_ptr, products);
                } else {
                    ggml_decode_dm_gate_up_kernel<1><<<dm_grid, kDmBlock, dm_smem, stream>>>(
                        dmx, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                        mask_ptr, products);
                }
            } else if (std::getenv("NINFER_GGML_DECODE_A8") != nullptr && !a8_env_off("NINFER_GGML_DECODE_A8_UP") &&
                (banks.gate.type == 0 || banks.gate.type == 1)) {
                const __nv_bfloat16* v2x = static_cast<const __nv_bfloat16*>(x.data);
                if (banks.gate.type == 0) {
                    ggml_decode_a8_gate_up_kernel<0><<<v2_grid, up_threads, v2_smem, stream>>>(
                        v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                        mask_ptr, products, up_tile);
                } else {
                    ggml_decode_a8_gate_up_kernel<1><<<v2_grid, up_threads, v2_smem, stream>>>(
                        v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                        mask_ptr, products, up_tile);
                }
            } else switch (banks.gate.type) {
            case 0:
                ggml_decode_gate_up_kernel<0><<<v2_grid, up_threads, v2_smem, stream>>>(
                    v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                    mask_ptr, products, v2_debug, up_tile, decode_wide);
                break;
            case 1:
                ggml_decode_gate_up_kernel<1><<<v2_grid, up_threads, v2_smem, stream>>>(
                    v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                    mask_ptr, products, v2_debug, up_tile, decode_wide);
                break;
            case 9:
                ggml_decode_gate_up_kernel<9><<<v2_grid, up_threads, v2_smem, stream>>>(
                    v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                    mask_ptr, products, v2_debug, up_tile, decode_wide);
                break;
            case 10:
                ggml_decode_gate_up_kernel<10><<<v2_grid, up_threads, v2_smem, stream>>>(
                    v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                    mask_ptr, products, v2_debug, up_tile, decode_wide);
                break;
            default:
                ggml_decode_gate_up_kernel<2><<<v2_grid, up_threads, v2_smem, stream>>>(
                    v2x, hidden, intermediate, banks, ids_ptr, top_k, experts, subset.kind,
                    mask_ptr, products, v2_debug, up_tile, decode_wide);
                break;
            }
        } else if (native_q8_gu) {
            const std::size_t smem = std::size_t(hidden / 32) * sizeof(native_q8g::BlockQ81);
            native_q8_gate_up_kernel<<<gate_grid, native_threads, smem, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks, ids_ptr,
                top_k, experts, subset.kind, mask_ptr, products, native_tile);
        } else {
            routed_swiglu_gate_up_kernel<<<gate_grid, rows, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), hidden, intermediate, banks, ids_ptr,
                top_k, experts, subset.kind, mask_ptr, products, tile);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (block_debug) { (void)cudaEventRecord(s_events[1], stream); }
    const bool down_mma = grouped && down_mma_applies(banks.down, hidden, intermediate, route_tile);
    if (down_mma) {
        // Ledger 107: the tensor-core down pass. The products are quantised to int8 once per layer (one
        // scale a 32-value group) and each d-slice of the expert's down rows is then decoded into mma
        // fragments inside the block; the terms still land per route in `contrib`, so the reduce above
        // is the same call it was.
        const int slice = hidden < kDownContribColumns ? hidden : kDownContribColumns;
        const std::size_t contrib_offset =
            (products_bytes(top_k, intermediate, tokens) + grouped_bytes(top_k, experts, tokens) +
             (kDownContribAlign - 1)) /
            kDownContribAlign * kDownContribAlign;
        auto* contrib = reinterpret_cast<float*>(
            reinterpret_cast<std::uint8_t*>(products) + contrib_offset);
        const std::size_t h_offset = (contrib_offset + down_contrib_bytes(top_k, hidden, tokens) +
                                      kDownContribAlign - 1) /
                                     kDownContribAlign * kDownContribAlign;
        auto* h_codes  = reinterpret_cast<std::int8_t*>(reinterpret_cast<std::uint8_t*>(products) +
                                                       h_offset);
        auto* h_scales = reinterpret_cast<float*>(h_codes + std::size_t(tokens) * std::size_t(top_k) *
                                                                std::size_t(intermediate));
        const int h_rows   = tokens * top_k;
        const int h_groups = intermediate / kHQuantItems;
        kernel_census_note("ggml::quantize_h_i8", tokens, h_rows);
        const int h_threads = 128;
        quantize_h_i8_kernel<<<(h_rows * h_groups + h_threads - 1) / h_threads, h_threads, 0,
                               stream>>>(products, h_rows, intermediate, h_codes, h_scales);
        CUDA_CHECK(cudaGetLastError());
        for (int d0 = 0; d0 < hidden; d0 += slice) {
            const int dcols = std::min(slice, hidden - d0);
            const int d_blocks = (dcols + kDownMmaRows - 1) / kDownMmaRows;
            const int down_items = jobs * d_blocks;
            // The block reads its 64 rows of the bank as one run, then decodes them stage by stage:
            // raw span, two int8 stages of weights, two of activations, the scale pairs.
            const std::size_t mma_smem = route_tile == 128 ? down_mma_smem_bytes<128>(banks.down)
                                                      : down_mma_smem_bytes<64>(banks.down);
            if (expert_item && down_items > 0) {
                // P1-A′: one launch per d-slice claiming (job, d-block) items.
                const dim3 dgrid(std::min(down_items, 4096), 1, 1);
                kernel_census_note("ggml::routed_swiglu_down_item", tokens, down_items);
#define NINFER_LAUNCH_DOWN_MMA(T, R, G)                                                             \
    do {                                                                                             \
        static const bool reserved = [&] {                                                            \
            CUDA_CHECK(cudaFuncSetAttribute(routed_swiglu_down_item_kernel<T, R>,                     \
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,             \
                                            int(down_mma_smem_bytes<R>(banks.down))));                 \
            return true;                                                                              \
        }();                                                                                          \
        (void)reserved;                                                                               \
        routed_swiglu_down_item_kernel<T, R><<<G, kDownMmaThreads, mma_smem, stream>>>(                \
            h_codes, h_scales, hidden, intermediate, banks, groups.offsets, groups.job_experts,        \
            groups.job_columns, groups.info, block, experts, subset.kind, mask_ptr, ready, contrib,    \
            d0, dcols);                                                                                \
    } while (0)
                (void)0;
                if (banks.down.type == 3) {
                    if (route_tile == 128) {
                        NINFER_LAUNCH_DOWN_MMA(3, 128, dgrid);
                    } else {
                        NINFER_LAUNCH_DOWN_MMA(3, 64, dgrid);
                    }
                } else {
                    if (route_tile == 128) {
                        NINFER_LAUNCH_DOWN_MMA(4, 128, dgrid);
                    } else {
                        NINFER_LAUNCH_DOWN_MMA(4, 64, dgrid);
                    }
                }
#undef NINFER_LAUNCH_DOWN_MMA
            } else {
                const dim3 dgrid(d_blocks, jobs);
                kernel_census_note("ggml::routed_swiglu_down_mma", tokens, dgrid.x * jobs);
#define NINFER_LAUNCH_DOWN_MMA(T, K, G)                                                             \
    K<T><<<G, kDownMmaThreads, mma_smem, stream>>>(h_codes, h_scales, hidden, intermediate,     \
        banks, groups.offsets, groups.job_experts, groups.job_columns, groups.info, block,     \
        experts, subset.kind, mask_ptr, ready, contrib, d0, dcols)
                if (banks.down.type == 3) {
                    NINFER_LAUNCH_DOWN_MMA(3, routed_swiglu_down_mma_kernel, dgrid);
                } else {
                    NINFER_LAUNCH_DOWN_MMA(4, routed_swiglu_down_mma_kernel, dgrid);
                }
#undef NINFER_LAUNCH_DOWN_MMA
            }
            CUDA_CHECK(cudaGetLastError());
            if (!defer_reduce) {
                kernel_census_note("ggml::routed_swiglu_down_reduce", tokens, tokens);
                routed_swiglu_down_reduce_kernel<<<tokens, dcols / 4, 0, stream>>>(
                    contrib, hidden, d0, dcols, groups.inverse,
                    static_cast<const float*>(coefficients.data), top_k, mode, out.data,
                    out.dtype == DType::FP32 ? 1 : 0);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    } else if (grouped) {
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
            if (!defer_reduce) {
                kernel_census_note("ggml::routed_swiglu_down_reduce", tokens, tokens);
                routed_swiglu_down_reduce_kernel<<<tokens, dcols / 4, 0, stream>>>(
                    contrib, hidden, d0, dcols, groups.inverse,
                    static_cast<const float*>(coefficients.data), top_k, mode, out.data,
                    out.dtype == DType::FP32 ? 1 : 0);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    } else {
        // The serial pass is the reference; the ILP pass above is the opt-in arm for the A/B.
        static const bool down_ilp = [] {
            const char* value = std::getenv("NINFER_MOE_DOWN_ILP");
            return value != nullptr && *value != '\0' && value[0] != '0';
        }();
        const bool native_q8_dn =
            native_q8_wanted(banks) && !down_ilp && native_q8_banks(banks, hidden, intermediate);
        const auto& native_tuning = native_q8_tuning();
        const int native_tile = native_tuning.down_tile > 0 ? native_tuning.down_tile : tile;
        const int native_threads = native_q8_dn ? native_tuning.threads : rows;
        const dim3 down_grid((hidden + native_tile - 1) / native_tile, tokens);
        kernel_census_note("ggml::routed_swiglu_down", tokens, down_grid.x * down_grid.y);
        // Opt-in: the route-split form measured slower (166-192 us vs 150-156 us for the slot loop),
        // because the extra launch and the reduce cost more than the saved quantisation.
        // Default on after the round-27 numeric gate (PPL identical, 24-token ids prefix equal).
        // NINFER_GGML_DOWN_V2=0 opts out.
        static const bool decode_down_v2 = [] {
            const char* value = std::getenv("NINFER_GGML_DOWN_V2");
            return value == nullptr || (*value != '\0' && std::strtol(value, nullptr, 10) != 0);
        }();
        // Round 20: the IQ3 down token kernel uses the same v2 decode layout for decode-width
        // steps (tokens <= 8); wider prefill keeps the grouped/mma path.
        const bool iq3_down_decode =
            tokens <= 8 && (banks.down.type == 9 || banks.down.type == 10);
        const bool v2_down = decode_down_v2 &&
                             ((banks.down.type >= 0 && banks.down.type <= 2) || iq3_down_decode) &&
                             intermediate % 32 == 0;
        static const bool down_token = [] {
            const char* value = std::getenv("NINFER_GGML_DOWN_TOKEN");
            return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
        }();
        if (down_token && banks.down.type >= 0 && banks.down.type <= 2 && tokens <= 2 &&
            intermediate % 32 == 0 && top_k <= 8) {
            static const bool dbg = false;
            (void)dbg;
            const dim3 grid((hidden + 7) / 8, tokens);
            const float* tcoef = static_cast<const float*>(coefficients.data);
            kernel_census_note("ggml::decode_down_token", tokens, grid.x * grid.y);
            switch (banks.down.type) {
            case 0:
                ggml_decode_down_token_kernel<0><<<grid, 256, 0, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, tcoef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0);
                break;
            case 1:
                ggml_decode_down_token_kernel<1><<<grid, 256, 0, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, tcoef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0);
                break;
            default:
                ggml_decode_down_token_kernel<2><<<grid, 256, 0, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, tcoef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0);
                break;
            }
            CUDA_CHECK(cudaGetLastError());
        } else if (v2_down) {
            static const int v2_debug = std::getenv("NINFER_V2_SELFCHECK") != nullptr ? 1 : 0;
            static const int dn_tile = native_env_int("NINFER_GGML_DOWN_TILE", 8);
            static const int dn_threads = native_env_int("NINFER_GGML_DOWN_THREADS", 256);
            static const int decode_wide = native_env_int("NINFER_GGML_DECODE_WIDE", 0);
            const std::size_t v2d_smem =
                std::size_t(top_k) * std::size_t(intermediate) * sizeof(__nv_bfloat16) +
                std::size_t(top_k + 1) * sizeof(std::int32_t);
            const dim3 v2d_grid((hidden + dn_tile - 1) / dn_tile, tokens);
            kernel_census_note("ggml::decode_v2_down", tokens, v2d_grid.x * v2d_grid.y);
            const float* v2coef = static_cast<const float*>(coefficients.data);
            if (std::getenv("NINFER_GGML_DECODE_A8") != nullptr && !a8_env_off("NINFER_GGML_DECODE_A8_DOWN") &&
                (banks.down.type == 1 || banks.down.type == 2) && intermediate % 32 == 0 &&
                top_k <= 8) {
                static const int a8_dn_tile = native_env_int("NINFER_GGML_DOWN_TILE", 8);
                const int a8_blocks = intermediate / 32;
                const std::size_t a8_smem =
                    std::size_t(top_k) * a8_blocks * 32 + std::size_t(top_k) * a8_blocks * 8 +
                    (std::size_t(top_k) + 2) * sizeof(std::int32_t);
                const dim3 a8_grid((hidden + a8_dn_tile - 1) / a8_dn_tile, tokens);
                const float* a8coef = static_cast<const float*>(coefficients.data);
                if (banks.down.type == 1) {
                    ggml_decode_a8_down_kernel<1><<<a8_grid, dn_threads, a8_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr, a8coef, top_k, experts,
                        subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0, a8_dn_tile);
                } else {
                    ggml_decode_a8_down_kernel<2><<<a8_grid, dn_threads, a8_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr, a8coef, top_k, experts,
                        subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0, a8_dn_tile);
                }
            } else switch (banks.down.type) {
            case 0:
                ggml_decode_down_kernel<0><<<v2d_grid, dn_threads, v2d_smem, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, v2coef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0, v2_debug, dn_tile, decode_wide);
                break;
            case 1:
                ggml_decode_down_kernel<1><<<v2d_grid, dn_threads, v2d_smem, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, v2coef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0, v2_debug, dn_tile, decode_wide);
                break;
            case 9:
                ggml_decode_down_kernel<9><<<v2d_grid, dn_threads, v2d_smem, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, v2coef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0, v2_debug, dn_tile, decode_wide);
                break;
            case 10:
                ggml_decode_down_kernel<10><<<v2d_grid, dn_threads, v2d_smem, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, v2coef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0, v2_debug, dn_tile, decode_wide);
                break;
            default:
                ggml_decode_down_kernel<2><<<v2d_grid, dn_threads, v2d_smem, stream>>>(
                    products, hidden, intermediate, banks, ids_ptr, v2coef, top_k, experts,
                    subset.kind, mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                    mode == MoeEpilogue::AddResidual ? 1 : 0, v2_debug, dn_tile, decode_wide);
                break;
            }
        } else {
        static const int native_down_mode = [] {
            const char* value = std::getenv("NINFER_NATIVE_DOWN_MODE");
            return (value != nullptr && *value != '\0') ? static_cast<int>(std::strtol(value, nullptr, 10))
                                                         : 0;
        }();
        if (native_q8_dn && native_down_mode == 3) {
            const int rows = std::max(1, std::min(8, native_env_int("NINFER_NATIVE_DOWN_ROWS", 4)));
            const std::size_t rows_smem =
                std::size_t(top_k) * std::size_t(intermediate / 32) * sizeof(native_q8g::BlockQ81);
            const int band = (native_threads / 32) * rows;
            const dim3 rows_grid((hidden + band - 1) / band, tokens);
            switch (rows) {
            case 1: native_q8_down_rows_kernel<1><<<rows_grid, native_threads, rows_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr,
                        static_cast<const float*>(coefficients.data), top_k, experts, subset.kind,
                        mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0); break;
            case 2: native_q8_down_rows_kernel<2><<<rows_grid, native_threads, rows_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr,
                        static_cast<const float*>(coefficients.data), top_k, experts, subset.kind,
                        mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0); break;
            case 4: native_q8_down_rows_kernel<4><<<rows_grid, native_threads, rows_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr,
                        static_cast<const float*>(coefficients.data), top_k, experts, subset.kind,
                        mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0); break;
            case 8: native_q8_down_rows_kernel<8><<<rows_grid, native_threads, rows_smem, stream>>>(
                        products, hidden, intermediate, banks, ids_ptr,
                        static_cast<const float*>(coefficients.data), top_k, experts, subset.kind,
                        mask_ptr, out.data, out.dtype == DType::FP32 ? 1 : 0,
                        mode == MoeEpilogue::AddResidual ? 1 : 0); break;
            default: break;
            }
        } else if (native_q8_dn && native_down_mode == 2) {
            const int warp_tile = native_tuning.down_tile > 0 ? native_tuning.down_tile : 8;
            const std::size_t slot_smem =
                std::size_t(top_k) * std::size_t(intermediate / 32) * sizeof(native_q8g::BlockQ81) +
                std::size_t(top_k) * std::size_t(warp_tile) * sizeof(float);
            const dim3 slot_grid((hidden + warp_tile - 1) / warp_tile, tokens);
            native_q8_down_warp_slot_kernel<<<slot_grid, 256, slot_smem, stream>>>(
                products, hidden, intermediate, banks, ids_ptr,
                static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr,
                out.data, out.dtype == DType::FP32 ? 1 : 0,
                mode == MoeEpilogue::AddResidual ? 1 : 0, warp_tile);
        } else if (native_q8_dn && native_down_mode == 1) {
            float* contrib = native_q8_contrib(tokens, hidden, top_k);
            const std::size_t route_smem = std::size_t(intermediate / 32) *
                                           sizeof(native_q8g::BlockQ81);
            const dim3 route_grid((hidden + native_tile - 1) / native_tile, tokens * top_k);
            native_q8_down_route_kernel<<<route_grid, native_threads, route_smem, stream>>>(
                products, hidden, intermediate, banks, ids_ptr,
                static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr,
                contrib, native_tile);
            const dim3 reduce_grid((hidden + 255) / 256, tokens);
            native_q8_down_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
                contrib, hidden, top_k, tokens, out.data,
                out.dtype == DType::FP32 ? 1 : 0, mode == MoeEpilogue::AddResidual ? 1 : 0);
        } else if (native_q8_dn) {
            const std::size_t smem = std::size_t(top_k) * std::size_t(intermediate / 32) *
                                     sizeof(native_q8g::BlockQ81);
            native_q8_down_kernel<<<down_grid, native_threads, smem, stream>>>(
                products, hidden, intermediate, banks, ids_ptr,
                static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr,
                out.data, out.dtype == DType::FP32 ? 1 : 0,
                mode == MoeEpilogue::AddResidual ? 1 : 0, native_tile);
        } else {
            routed_swiglu_down_kernel<<<down_grid, rows, 0, stream>>>(
                products, hidden, intermediate, banks, ids_ptr,
                static_cast<const float*>(coefficients.data), top_k, experts, subset.kind, mask_ptr,
                mode, out.data, out.dtype == DType::FP32 ? 1 : 0, tile, nullptr, down_ilp ? 1 : 0);
        }
        }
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
            std::int32_t offsets[kGroupedExpertCapacity + 1];
            (void)cudaMemcpy(offsets, groups.offsets, sizeof(offsets), cudaMemcpyDeviceToHost);
            for (int e = 0; e < kGroupedExpertCapacity; ++e) {
                if (offsets[e + 1] > offsets[e]) { ++used; }
            }
            routed  = offsets[kGroupedExpertCapacity];
            down_mb = double(used) * double(hidden) * double(banks.down.row_bytes) / 1e6;
        } else {
            // Decode / small-T form: one job per route and every route names its own expert, so the
            // job count, the expert count and the routed row count are the same number. This is the
            // arm the decode warm-up tilt is measured on (host-budget §17 F); the old block left
            // these at zero there, which is why its GB/s read 0.00 on every decode line.
            routed  = tokens * top_k;
            used    = routed;
            actual  = routed;
            down_mb = double(used) * double(hidden) * double(banks.down.row_bytes) / 1e6;
        }
        const double down_gbs = down_ms > 0.0f ? down_mb / double(down_ms) : 0.0;
        // The same count at the job granularity: each job re-reads its expert's `hidden` down rows, so
        // an expert served by two jobs is read twice. This is the traffic a job of `block` routes costs,
        // which is what the link actually carries.
        const double down_jobs_mb =
            double(actual) * double(hidden) * double(banks.down.row_bytes) / 1e6;
        const double down_jobs_gbs = down_ms > 0.0f ? down_jobs_mb / double(down_ms) : 0.0;
        // MACs the down pass owed this call: one dot of `intermediate` per (routed row, output row).
        const double down_tmacs = down_ms > 0.0f
                                      ? double(routed) * double(hidden) *
                                            double(intermediate) / double(down_ms) / 1e9
                                      : 0.0;
        // The gate/up pass owes two dots of `hidden` per (routed row, intermediate row) - the gate and
        // the up matrix - so its useful MAC rate is directly comparable with the down pass's.
        const double up_tmacs = up_ms > 0.0f
                                    ? 2.0 * double(routed) * double(intermediate) * double(hidden) /
                                          double(up_ms) / 1e9
                                    : 0.0;
        const double up_jobs_mb =
            2.0 * double(actual) * double(intermediate) * double(banks.gate.row_bytes) / 1e6;
        const double up_jobs_gbs = up_ms > 0.0f ? up_jobs_mb / double(up_ms) : 0.0;
        std::printf("[moe-block] tokens=%d rows=%d row_block=%d grouped=%d jobs<=%d jobs=%d "
                    "tile=%d gate_up_us=%.1f down_us=%.1f down_mb=%.1f down_gbs=%.2f experts=%d "
                    "routed=%d down_tmacs=%.2f down_mma=%d down_jobs_mb=%.1f down_jobs_gbs=%.2f "
                    "gate_up_mma=%d up_tmacs=%.2f up_jobs_mb=%.1f up_jobs_gbs=%.2f\n",
                    tokens, tokens * top_k, block, int(grouped), jobs, actual, tile, up_ms * 1000.0f,
                    down_ms * 1000.0f, down_mb, down_gbs, used, routed, down_tmacs, int(down_mma),
                    down_jobs_mb, down_jobs_gbs, int(gate_up_mma), up_tmacs, up_jobs_mb,
                    up_jobs_gbs);
        std::fflush(stdout);
    }
}

// P1-C: the streaming form's entry - the same call as launch_routed_swiglu with the
// buffers owned by the caller (`ws`, one allocation per layer shared by every segment call).
// With `defer_reduce` the epilogue is left to launch_routed_swiglu_reduce, which runs ONCE
// after every segment: a per-segment reduce would sum the other segments' not-yet-written
// contributions (measured: PPL 500.5 vs 511.6 with per-segment reduce).
void launch_routed_swiglu_stream(const Tensor& x, const ExpertBanks& banks, int hidden,
                                 int intermediate, int experts, int top_k, const ExpertSubset& subset,
                                 MoeEpilogue mode, const Tensor& ids, const Tensor& coefficients,
                                 const SharedExpert* shared, Tensor& out, MemoryArena& workspace,
                                 cudaStream_t stream, MoeStreamWorkspace& ws,
                                 bool defer_reduce) {
    if (ws.products == nullptr || ws.tables == nullptr || ws.contrib == nullptr) {
        throw std::invalid_argument("routed swiglu stream: a workspace buffer is missing");
    }
    launch_routed_swiglu(x, banks, hidden, intermediate, experts, top_k, subset, mode, ids,
                         coefficients, shared, out, workspace, stream, &ws, defer_reduce);
}

// P1-C: the streaming form's epilogue - the slot-ordered reduce over the accumulated
// contributions, run once at layer end. Reuses the frozen tables (the same carve the segment
// calls used), so the reduce kernel and the contribution layout are exactly the one-shot form's.
void launch_routed_swiglu_reduce(int hidden, int experts, int tokens, int top_k,
                                 const ExpertSubset& subset, MoeEpilogue mode,
                                 const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                                 cudaStream_t stream, MoeStreamWorkspace& ws) {
    if (ws.products == nullptr || ws.tables == nullptr || ws.contrib == nullptr) {
        throw std::invalid_argument("routed swiglu reduce: a workspace buffer is missing");
    }
    if (!row_block_applies(top_k, experts, tokens)) {
        throw std::invalid_argument("routed swiglu reduce: not the grouped form");
    }
    auto groups = carve_grouped(ws.tables, top_k, experts, tokens);
    const int slice = hidden < kDownContribColumns ? hidden : kDownContribColumns;
    for (int d0 = 0; d0 < hidden; d0 += slice) {
        const int dcols = std::min(slice, hidden - d0);
        kernel_census_note("ggml::routed_swiglu_down_reduce", tokens, tokens);
        routed_swiglu_down_reduce_kernel<<<tokens, dcols / 4, 0, stream>>>(
            ws.contrib, hidden, d0, dcols, groups.inverse,
            static_cast<const float*>(coefficients.data), top_k, mode, out.data,
            out.dtype == DType::FP32 ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail::ggml
