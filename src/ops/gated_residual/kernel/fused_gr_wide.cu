// Wide BF16 Tensor-Core fused hyper-connection pair (default ON since task-62; explicit
// NINFER_HC_BF16TC*=0|false opts out; T = 9..24, NG=4 T = 25..32).
//
// Ported from Strata v0.2.47 engine/src/kernels/cuda/fused_gr.cu:
//   - f85220444: single-pass wide BF16TC HC (GrMultiWide, down / part-reduce / up, NG=2/3)
//   - 24f98b014: wide q8 return/arg guard fixes (no q8_mixed in this port) and parity tolerance
//   - 9f99c1991: NG=4 T=25..32 opt-in, dynamic shared memory opt-in, static_assert on the
//                by-value argument size, multi-token group masking
//   - e3c3e2a2b: opt-in fused reduction (last-CTA per-row-group epilogue)
//   - 84576583c / 0a36b83b1: strict wide argument checks; SM120 256-CTA / PDL / T>32 chunking
//     are deliberately not ported here
//
// Differences from Strata's layout/numerics, on purpose:
//   * ninfer's residual / normalized / block / block_input are BF16 (token-major
//     [token][stream][feature]), not Strata's FP32 activations. A prep kernel computes the
//     same BF16 seam as hc_combine_norm + hc_grouped_rmsnorm (identical thread-to-pair
//     mapping and reduction order as kernel/norm.cuh's 256-thread CombineNorm path, so the
//     residual and normalized outputs are bit-identical to the unfused reference).
//   * The down and up projections consume the already-normalized BF16 tensor and the
//     compact [rank + 4, 4 * width] BF16 pair (rank rows then four inject rows) instead of
//     Strata's separate w_down / w_inject and FP32 w_norm, so no per-stream rs rescaling is
//     needed in the reduction.
//   * The down/up accumulation order is the BF16 tensor-core order of the wide tiles; it is
//     a private numeric ordering of this wide variant, gated by PPL / greedy ids like the
//     existing one-column fused pair.

#include "ops/gated_residual/kernel/fused_gr_wide.cuh"
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <type_traits>

namespace ninfer::ops::detail::hc::fused::wide {
namespace {

using wide_policy::kBfGroups;
using wide_policy::kBfKc;
using wide_policy::kMaxRankInner;
using wide_policy::kMaxWidthInner;
using wide_policy::kThreads;
using wide_policy::kUpCols;
using wide_policy::kWarps;

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float sigmoid_wide(float x) { return 1.0F / (1.0F + __expf(-x)); }

// Streaming (non-coherent) 16-byte weight load, as the weight tiles are read once.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// ----------------------------------------------------------------------------------
// 1. Fold + grouped offset norm (the BF16 seam shared with hc_combine_norm)
// ----------------------------------------------------------------------------------
// One 256-thread block per (token, stream). Mirrors kernel/norm.cuh's
// norm_kernel<Form::CombineNorm, 256>: the same pair-per-thread mapping
// (pair index = threadIdx.x + v * 256), the same update<CombineNorm> (FP32 FMA with the
// BF16 midpoint repair), the same block_reduce_sum order and the same
// rsqrtf(total * (1/width) + eps) and normalized expression. hc_combine_norm routes
// columns 9..32 through norm_kernel<CombineNorm, 256> (below its streaming and
// materialize thresholds), so residual_out and normalized match it bit for bit.

struct PrepArgs {
    const __nv_bfloat16* residual;
    __nv_bfloat16* residual_out;
    __nv_bfloat16* normalized;
    const __nv_bfloat16* block;
    const float* injection;
    const __nv_bfloat16* norm;
    float eps;
    int tokens;
    int width;
};

template <int Block>
__global__ __launch_bounds__(Block) void prep_kernel(PrepArgs o) {
    constexpr int kMaxValues = (kMaxWidthInner / 2) / Block;  // 5 at width 2560
    __shared__ float warp_sums[Block / 32];
    __shared__ float inverse;
    const int row    = blockIdx.x;  // token * 4 + stream, as norm_kernel's row
    const int token  = row / 4;
    const int stream = row - token * 4;
    const int width  = o.width;
    const int D      = 4 * width;
    const int pairs  = width / 2;
    const int values = pairs / Block;
    const auto* residual = reinterpret_cast<const __nv_bfloat162*>(
        o.residual + static_cast<std::size_t>(token) * D + static_cast<std::size_t>(stream) * width);
    auto* residual_out = reinterpret_cast<__nv_bfloat162*>(
        o.residual_out + static_cast<std::size_t>(token) * D + static_cast<std::size_t>(stream) * width);
    auto* normalized = reinterpret_cast<__nv_bfloat162*>(
        o.normalized + static_cast<std::size_t>(token) * D + static_cast<std::size_t>(stream) * width);
    const auto* block = reinterpret_cast<const __nv_bfloat162*>(
        o.block + static_cast<std::size_t>(token) * width);
    const auto* norm = reinterpret_cast<const __nv_bfloat162*>(
        o.norm + static_cast<std::size_t>(stream) * width);
    const float fold = o.injection[token * 4 + stream];
    __nv_bfloat162 values_[kMaxValues];
    float sum = 0.0F;
#pragma unroll
    for (int v = 0; v < kMaxValues; ++v) {
        if (v >= values) { break; }
        const int p        = threadIdx.x + v * Block;
        const __nv_bfloat162 r = update<Form::CombineNorm>(residual[p], block[p], fold);
        values_[v]         = r;
        const float2 x     = __bfloat1622float2(r);
        sum += x.x * x.x + x.y * x.y;
    }
    const float total = common::block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) {
        inverse = rsqrtf(total * (1.0F / static_cast<float>(width)) + o.eps);
    }
    __syncthreads();
#pragma unroll
    for (int v = 0; v < kMaxValues; ++v) {
        if (v >= values) { break; }
        const int p = threadIdx.x + v * Block;
        residual_out[p] = values_[v];
        const float2 x  = __bfloat1622float2(values_[v]);
        const float2 w  = __bfloat1622float2(norm[p]);
        normalized[p]   = __floats2bfloat162_rn(x.x * inverse * (1.0F + w.x),
                                               x.y * inverse * (1.0F + w.y));
    }
}

// ----------------------------------------------------------------------------------
// 2. Down projection (BF16 tensor cores, split across 512-column chunks)
// ----------------------------------------------------------------------------------
template <int NG>
struct DownWideSmem {
    alignas(16) uint16_t xs_bf[NG * 8][kBfKc];
    alignas(16) uint32_t s_w[kWarps][16][36];
    alignas(16) float p_acc[kWarps][8][16];
};

struct DownDummySmem {
    uint4 pad;
};

__device__ __forceinline__ void reduce_row_group(const Args& m, const float* __restrict__ part,
                                                 uint16_t* __restrict__ lo, bool inj, int rg,
                                                 int thread, int bf_cps, int bf_nkc, int pr) {
    const int rank = m.rank;
    const int T    = m.tokens;
    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = thread; idx < T * 64; idx += kThreads) {
            const int k       = idx >> 6;
            const int lr      = idx & 63;
            const int r       = r_base + lr;
            float total       = 0.0F;
#pragma unroll 1
            for (int cs = 0; cs < 4; ++cs) {
                float pv = 0.0F;
                for (int j = 0; j < bf_cps; ++j) {
                    pv += __ldcg(&part[((static_cast<std::size_t>(k) * bf_nkc +
                                         cs * bf_cps + j) *
                                            pr) +
                                       r]);
                }
                total += pv;
            }
            const float x = total * 0.25F;
            lo[static_cast<std::size_t>(k) * rank + r] =
                float_to_bf16_bits(x / (1.0F + __expf(-x)));
        }
    } else {
        for (int idx = thread; idx < T * 4; idx += kThreads) {
            const int k  = idx >> 2;
            const int ir = idx & 3;
            const int r  = rank + ir;
            float total  = 0.0F;
#pragma unroll 1
            for (int cs = 0; cs < 4; ++cs) {
                float pv = 0.0F;
                for (int j = 0; j < bf_cps; ++j) {
                    pv += __ldcg(&part[((static_cast<std::size_t>(k) * bf_nkc +
                                         cs * bf_cps + j) *
                                            pr) +
                                       r]);
                }
                total += pv;
            }
            const float x = total * 0.25F;
            m.token[k].injection_out[ir] = 2.0F / (1.0F + __expf(-x));
        }
    }
}

template <int NG, bool FuseRed>
__global__ __launch_bounds__(kThreads) void down_wide_kernel(Args m, float* __restrict__ part,
                                                             uint16_t* __restrict__ lo,
                                                             unsigned* __restrict__ done_cnt) {
    constexpr int MT = NG * 8;
    constexpr bool kUseDyn = sizeof(DownWideSmem<NG>) > 48U * 1024U;
    __shared__ typename std::conditional<kUseDyn, DownDummySmem, DownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    DownWideSmem<NG>* const sm =
        kUseDyn ? reinterpret_cast<DownWideSmem<NG>*>(dyn_sm_raw)
                : reinterpret_cast<DownWideSmem<NG>*>(&static_sm);
    __shared__ int s_last;
    auto& xs_bf = sm->xs_bf;
    auto& s_w   = sm->s_w;
    auto& p_acc = sm->p_acc;

    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int rg     = blockIdx.x, kc = blockIdx.y;
    const int T      = m.tokens;
    const int width  = m.width;
    const int D      = 4 * width;
    const int rank   = m.rank;
    const int pr     = rank + 4;
    const int bf_cps = width / kBfKc;
    const int bf_nkc = 4 * bf_cps;
    const bool inj   = (rg == rank / 64);

    // Stage this chunk's normalized activations for every token into shared memory.
    for (int kb = warp; kb < T * kBfGroups; kb += kWarps) {
        const int k     = kb / kBfGroups;
        const int b     = kb - k * kBfGroups;
        const int col   = kc * kBfKc + b * 32 + lane;
        xs_bf[k][b * 32 + lane] =
            reinterpret_cast<const uint16_t*>(m.token[k].normalized)[col];
    }
    __syncthreads();

    if (inj) {
        if (warp < 4) {
            const int r = warp;
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(m.pair) +
                                 static_cast<std::size_t>(rank + r) * D +
                                 static_cast<std::size_t>(kc) * kBfKc;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) { acc[k] = 0.0F; }
            for (int b = 0; b < kBfGroups; ++b) {
                const float wv = bf16_bits_to_float(__ldg(wr + b * 32 + lane));
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        acc[k] = fmaf(wv, bf16_bits_to_float(xs_bf[k][b * 32 + lane]), acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = common::warp_sum(acc[k]);
                    if (lane == 0) {
                        part[((static_cast<std::size_t>(k) * bf_nkc + kc) * pr) + rank + r] = v;
                    }
                }
            }
        }
    } else {
        const int g     = lane >> 2;
        const int tig   = lane & 3;
        const int t0    = 2 * tig;
        const int t1    = t0 + 1;
        const int ld_r  = lane >> 3;
        const int ld_v  = lane & 7;
        constexpr int K_PER_WARP = kBfKc / kWarps;  // 64 features per warp
        const int k_start        = warp * K_PER_WARP;
        const uint16_t* w_base   = reinterpret_cast<const uint16_t*>(m.pair) +
                                   static_cast<std::size_t>(kc) * kBfKc + k_start;

        uint4 pref[4];
        {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    w_base + static_cast<std::size_t>(r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        w_base + static_cast<std::size_t>(next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[NG][4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                acc[ng][0] = 0.0F; acc[ng][1] = 0.0F; acc[ng][2] = 0.0F; acc[ng][3] = 0.0F;
            }
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0   = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 =
                        (tg < T)
                            ? *reinterpret_cast<const uint32_t*>(
                                  &xs_bf[tg][k_start + ko + 2 * tig])
                            : 0U;
                    const uint32_t b1 =
                        (tg < T)
                            ? *reinterpret_cast<const uint32_t*>(
                                  &xs_bf[tg][k_start + ko + 8 + 2 * tig])
                            : 0U;
                    common::mma_bf16(acc[ng][0], acc[ng][1], acc[ng][2], acc[ng][3], a0, a1,
                                     a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int base_t = ng * 8;
                if (base_t >= T) { break; }
                const int nt_g = min(8, T - base_t);
                if (t0 < nt_g) {
                    p_acc[warp][t0][g]     = acc[ng][0];
                    p_acc[warp][t0][8 + g] = acc[ng][2];
                }
                if (t1 < nt_g) {
                    p_acc[warp][t1][g]     = acc[ng][1];
                    p_acc[warp][t1][8 + g] = acc[ng][3];
                }
                __syncthreads();
                for (int idx = thread; idx < nt_g * 16; idx += kThreads) {
                    const int tk = idx >> 4;
                    const int lr = idx & 15;
                    float sum    = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) { sum += p_acc[w][tk][lr]; }
                    part[((static_cast<std::size_t>(base_t + tk) * bf_nkc + kc) * pr) + r_base +
                         lr] = sum;
                }
                if (ng + 1 < NG && base_t + 8 < T) { __syncthreads(); }
            }
            if (tile < 3) { __syncthreads(); }
        }
    }

    if constexpr (FuseRed) {
        // Spin-free last-CTA epilogue: every CTA has written its chunk's partials, then the
        // last CTA of this row group (BF_NKC chunks) reduces all of them in the same per-
        // stream order the separate reduce kernel uses, and resets the counter for the next
        // launch. Mirrors Strata's gr_down_bf16_tc_wide_fuse_red_kernel (e3c3e2a2b).
        __threadfence();
        __syncthreads();
        if (thread == 0) {
            const unsigned prev = atomicAdd(&done_cnt[rg], 1U);
            if (prev == static_cast<unsigned>(bf_nkc - 1)) {
                atomicExch(&done_cnt[rg], 0U);
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        __syncthreads();
        if (!s_last) { return; }
        __threadfence();
        reduce_row_group(m, part, lo, inj, rg, thread, bf_cps, bf_nkc, pr);
    }
}

// Separate reduction (the non-FUSE_RED route): one block per token.
__global__ __launch_bounds__(kThreads) void reduce_wide_kernel(Args m,
                                                               const float* __restrict__ part,
                                                               uint16_t* __restrict__ lo) {
    const int k  = blockIdx.x;
    const int th = threadIdx.x;
    const int T  = m.tokens;
    const int width = m.width;
    const int rank  = m.rank;
    const int pr    = rank + 4;
    const int bf_cps = width / kBfKc;
    const int bf_nkc = 4 * bf_cps;
    (void)T;
    for (int r = th; r < pr; r += kThreads) {
        float total = 0.0F;
#pragma unroll 1
        for (int cs = 0; cs < 4; ++cs) {
            float pv = 0.0F;
            for (int j = 0; j < bf_cps; ++j) {
                pv += part[((static_cast<std::size_t>(k) * bf_nkc + cs * bf_cps + j) * pr) + r];
            }
            total += pv;
        }
        const float x = total * 0.25F;
        if (r < rank) {
            lo[static_cast<std::size_t>(k) * rank + r] =
                float_to_bf16_bits(x / (1.0F + __expf(-x)));
        } else {
            m.token[k].injection_out[r - rank] = 2.0F / (1.0F + __expf(-x));
        }
    }
}

// ----------------------------------------------------------------------------------
// 3. Up projection + sigmoid mixing (BF16 tensor cores, 16 features per block)
// ----------------------------------------------------------------------------------
__device__ __forceinline__ void load_up_stage(uint4 (&pref)[4], const __nv_bfloat16* up,
                                              int row_base, int rank, int col_base, int ld_r,
                                              int ld_v, int stage_cols) {
    const bool valid = (ld_v * 8) < stage_cols;
    const int col    = col_base + ld_v * 8;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (valid) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(up) +
                                  static_cast<std::size_t>(row_base + ri * 4 + ld_r) * rank;
            pref[ri] = ldg_v4(reinterpret_cast<const uint4*>(row + col));
        } else {
            pref[ri] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
}

template <int NG>
__global__ __launch_bounds__(kThreads) void up_wide_kernel(Args m,
                                                           const uint16_t* __restrict__ lo) {
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][kMaxRankInner];
    __shared__ alignas(16) uint32_t s_w[kWarps][16][36];
    __shared__ float g_out[8][4][kUpCols];
    __shared__ float p1[4][8][kUpCols];

    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int d0     = blockIdx.x * kUpCols;
    const int c      = warp & 3;   // stream
    const int kh     = warp >> 2;  // K half
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int t0     = 2 * tig;
    const int t1     = t0 + 1;
    const int ld_r   = lane >> 3;
    const int ld_v   = lane & 7;
    const int width  = m.width;
    const int rank   = m.rank;
    const int T      = m.tokens;
    const int r_base = c * width + d0;
    const int K_HALF = rank / 2;
    const int k_warp = kh * K_HALF;

    for (int i = thread; i < T * rank; i += kThreads) {
        const int k = i / rank;
        const int r = i - k * rank;
        lo_bf[k][r] = lo[i];
    }
    __syncthreads();

    uint4 pref[4];
    load_up_stage(pref, m.up, r_base, rank, k_warp, ld_r, ld_v, min(64, K_HALF));

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0F; acc[ng][1] = 0.0F; acc[ng][2] = 0.0F; acc[ng][3] = 0.0F;
    }

    for (int stg = 0; stg < K_HALF; stg += 64) {
        const int stage_cols = min(64, K_HALF - stg);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            load_up_stage(pref, m.up, r_base, rank, k_warp + stg + 64, ld_r, ld_v,
                          min(64, K_HALF - (stg + 64)));
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            if (ko >= stage_cols) { break; }
            const int u0 = (ko >> 1) + tig;
            const int k  = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 =
                    (tg < T)
                        ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig])
                        : 0U;
                const uint32_t b1 =
                    (tg < T)
                        ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig])
                        : 0U;
                common::mma_bf16(acc[ng][0], acc[ng][1], acc[ng][2], acc[ng][3], a0, a1, a2,
                                 a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) { break; }
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) {
                p1[c][t0][g]     = acc[ng][0];
                p1[c][t0][8 + g] = acc[ng][2];
            }
            if (t1 < nt_g) {
                p1[c][t1][g]     = acc[ng][1];
                p1[c][t1][8 + g] = acc[ng][3];
            }
        }
        __syncthreads();
        if (kh == 0) {
            const int ts[2] = {t0, t1};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int lk = ts[s];
                if (lk >= nt_g) { continue; }
                const int tk = base_t + lk;
                const __nv_bfloat16* normalized = m.token[tk].normalized;
                const float v0 = __bfloat162float(
                    normalized[static_cast<std::size_t>(c) * width + d0 + g]);
                const float v1 = __bfloat162float(
                    normalized[static_cast<std::size_t>(c) * width + d0 + 8 + g]);
                g_out[lk][c][g] =
                    v0 * sigmoid_wide(acc[ng][s] + p1[c][lk][g]);
                g_out[lk][c][8 + g] =
                    v1 * sigmoid_wide(acc[ng][2 + s] + p1[c][lk][8 + g]);
            }
        }
        __syncthreads();
        for (int i = thread; i < nt_g * kUpCols; i += kThreads) {
            const int lk  = i / kUpCols;
            const int col = i - lk * kUpCols;
            float sum     = 0.0F;
#pragma unroll
            for (int sc = 0; sc < 4; ++sc) { sum += g_out[lk][sc][col]; }
            m.token[base_t + lk].block_input[d0 + col] = __float2bfloat16_rn(sum / 4.0F);
        }
        if (ng + 1 < NG && base_t + 8 < T) { __syncthreads(); }
    }
}

// ----------------------------------------------------------------------------------
// 4. Host-side launch (same translation unit as the kernels)
// ----------------------------------------------------------------------------------
template <int NG>
bool ensure_down_smem(bool fuse_red) {
    constexpr std::size_t sm_bytes = sizeof(DownWideSmem<NG>);
    if constexpr (sm_bytes <= 48U * 1024U) {
        (void)fuse_red;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};
        int dev                  = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            (void)cudaGetLastError();
            return false;
        }
        const int idx = fuse_red ? 1 : 0;
        std::lock_guard<std::mutex> lock(mu);
        if (ok_dev[dev][idx] != 0) { return ok_dev[dev][idx] > 0; }
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
                cudaSuccess ||
            optin < static_cast<int>(sm_bytes) + 1024) {
            (void)cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        cudaError_t err = cudaSuccess;
        if (fuse_red) {
            err = cudaFuncSetAttribute(down_wide_kernel<NG, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(sm_bytes));
            if (err == cudaSuccess) {
                (void)cudaFuncSetAttribute(down_wide_kernel<NG, true>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        } else {
            err = cudaFuncSetAttribute(down_wide_kernel<NG, false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(sm_bytes));
            if (err == cudaSuccess) {
                (void)cudaFuncSetAttribute(down_wide_kernel<NG, false>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        ok_dev[dev][idx] = 1;
        return true;
    }
}

template <int NG>
bool launch_ng(const Args& args, void* workspace, unsigned* fuse_done, cudaStream_t stream) {
    constexpr std::size_t dyn_smem =
        sizeof(DownWideSmem<NG>) > 48U * 1024U ? sizeof(DownWideSmem<NG>) : 0U;
    const int width      = args.width;
    const int rank       = args.rank;
    const int tokens     = args.tokens;
    const int bf_cps     = width / kBfKc;
    const int bf_nkc     = 4 * bf_cps;
    const int pr         = rank + 4;
    const int row_groups = rank / 64 + 1;
    char* const base     = static_cast<char*>(workspace);
    float* const part    = reinterpret_cast<float*>(base);
    uint16_t* const lo   = reinterpret_cast<uint16_t*>(
        base + wide_policy::part_bytes(tokens, width, rank));
    const bool fuse = (fuse_done != nullptr);
    if constexpr (dyn_smem > 0U) {
        if (!ensure_down_smem<NG>(fuse)) { return false; }
    }
    // Fold + grouped norm: the per-token pointers are a contiguous rectangle, so token 0's
    // pointers are the base of each plane and prep_kernel walks token * D + stream * width.
    const PrepArgs prep{args.token[0].residual, args.token[0].residual_out,
                        args.token[0].normalized, args.token[0].block,
                        args.token[0].injection, args.norm, args.eps, tokens, width};
    prep_kernel<kThreads><<<tokens * 4, kThreads, 0, stream>>>(prep);
    if (fuse) {
        down_wide_kernel<NG, true><<<dim3(row_groups, bf_nkc), kThreads, dyn_smem, stream>>>(
            args, part, lo, fuse_done);
    } else {
        down_wide_kernel<NG, false><<<dim3(row_groups, bf_nkc), kThreads, dyn_smem, stream>>>(
            args, part, lo, nullptr);
        reduce_wide_kernel<<<tokens, kThreads, 0, stream>>>(args, part, lo);
    }
    up_wide_kernel<NG><<<width / kUpCols, kThreads, 0, stream>>>(args, lo);
    return true;
}

}  // namespace

bool launch(const Args& args, void* workspace, unsigned* fuse_done, cudaStream_t stream) {
    if (workspace == nullptr) { return false; }
    if (!wide_policy::geometry_ok(args.width, args.rank)) { return false; }
    if (args.tokens <= 8 || args.tokens > wide_policy::kNg4MaxTokens) { return false; }
    if (args.tokens <= 16) { return launch_ng<2>(args, workspace, fuse_done, stream); }
    if (args.tokens <= 24) { return launch_ng<3>(args, workspace, fuse_done, stream); }
    return launch_ng<4>(args, workspace, fuse_done, stream);
}

}  // namespace ninfer::ops::detail::hc::fused::wide
