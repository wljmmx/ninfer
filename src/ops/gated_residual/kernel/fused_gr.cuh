#pragma once

// P1 (fused gated-residual, Strata fused_gr port). The reference spends three launches per GR
// block here: combine_norm (fold the previous half's write into R and normalise), the low-rank
// down projection plus the four injection rows (bf16 gemv), and the folded up projection.
// Launches one and two fold into one kernel: R' and xn stay in shared memory, so the pair matrix
// is read once against an in-shared activation instead of the 16 KB residual/normalised round
// trip between kernels.
//
// This keeps THIS engine's numerics on purpose: bf16 residual / normalised / lo, fp32 dot
// accumulators, and the 0.25 scaling the existing down projection applies before its activations.

#include "ops/gated_residual/mix/operands.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail::hc::fused {

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

struct Args {
    const __nv_bfloat16* residual_in;   // [hc * width] R before the fold
    __nv_bfloat16* residual_out;        // [hc * width] R' (aliases residual_in in the family)
    const __nv_bfloat16* block;      // [width] previous block output
    const float* injection;          // [hc] previous injection (fold coefficient)
    const __nv_bfloat16* norm;       // [hc * width] normalisation weight
    const __nv_bfloat16* pair;       // [rank + hc, hc * width] down rows then injection rows
    __nv_bfloat16* normalized;       // [hc * width] xn
    __nv_bfloat16* lo;               // [rank] activated low-rank rows
    float* injection_out;            // [hc]
    int width;
    int rank;
    float eps;
};

template <int Width>
__global__ __launch_bounds__(256) void gr_down_kernel(Args a) {
    constexpr int kThreads = 256;
    constexpr int kStreams = hc::kStreams;
    constexpr int D        = kStreams * Width;
    __shared__ __align__(16) __nv_bfloat16 xn[D];
    __shared__ float part[8][kStreams];
    __shared__ float rs[kStreams];
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rank = a.rank;

    float fold[kStreams];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        // The injection tensor already holds the activated coefficients (2*sigmoid), so the fold
        // applies them directly - no second sigmoid.
        fold[c] = a.injection != nullptr ? a.injection[c] : 0.0F;
    }
    float sums[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int i = t; i < D; i += kThreads) {
        const int c     = i / Width;
        const float r   = __bfloat162float(a.residual_in[i]);
        const float x   = __bfloat162float(a.block[i - c * Width]);
        const float rp  = __fmaf_rn(fold[c], x, r);
        // The norm consumes the produced BF16 residual words, and its statistic is R' alone -
        // the offset gain enters only after the inverse has been formed.
        const auto rp_bf16 = __float2bfloat16_rn(rp);
        a.residual_out[i]  = rp_bf16;
        const float rv     = __bfloat162float(rp_bf16);
        sums[c] += rv * rv;
        xn[i] = rp_bf16;
    }
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        const float v = warp_sum_f(sums[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < kStreams) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += part[w][t];
        rs[t] = rsqrtf(s / float(Width) + a.eps);
    }
    __syncthreads();
    for (int i = t; i < D; i += kThreads) {
        const float v = __bfloat162float(xn[i]) * rs[i / Width] *
                        (1.0F + __bfloat162float(a.norm[i]));
        xn[i]           = __float2bfloat16_rn(v);
        a.normalized[i] = xn[i];
    }
    __syncthreads();

    for (int row = warp; row < rank + kStreams; row += 8) {
        const __nv_bfloat16* w = a.pair + std::size_t(row) * std::size_t(D);
        float acc              = 0.0F;
        for (int i = lane; i < D; i += 32) {
            acc = fmaf(__bfloat162float(w[i]), __bfloat162float(xn[i]), acc);
        }
        acc = warp_sum_f(acc);
        if (lane != 0) continue;
        const float scaled = acc * 0.25F;
        if (row >= rank) {
            a.injection_out[row - rank] = 2.0F / (1.0F + __expf(-scaled));
        } else {
            const float v = scaled / (1.0F + __expf(-scaled));
            a.lo[row]     = __float2bfloat16_rn(v);
        }
    }
}

struct UpArgs {
    const __nv_bfloat16* normalized;
    const __nv_bfloat16* up;  // [hc * width, rank]
    const __nv_bfloat16* lo;  // [rank]
    __nv_bfloat16* mixed;     // [width]
    int width;
    int rank;
};

template <int Width>
__global__ __launch_bounds__(256) void gr_up_kernel(UpArgs a) {
    constexpr int kThreads = 256;
    constexpr int kStreams = hc::kStreams;
    // The low-rank activation holds the live geometry's rank (256 for the 2048-wide pair, 320 for
    // the 2560-wide pair); the compiled cap is the widest supported rank.
    __shared__ __align__(16) __nv_bfloat16 lo[hc::kMaxRank];
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rank = a.rank;
    for (int k = t; k < rank; k += kThreads) lo[k] = a.lo[k];
    __syncthreads();
    constexpr int kWarps = kThreads / 32;
    for (int d = warp; d < Width; d += kWarps) {
        float sum = 0.0F;
#pragma unroll
        for (int c = 0; c < kStreams; ++c) {
            const __nv_bfloat16* w =
                a.up + std::size_t(c * Width + d) * std::size_t(rank);
            float acc = 0.0F;
            for (int k = lane; k < rank; k += 32) {
                acc = fmaf(__bfloat162float(w[k]), __bfloat162float(lo[k]), acc);
            }
            acc = warp_sum_f(acc);
            sum += (1.0F / (1.0F + __expf(-acc))) * __bfloat162float(a.normalized[c * Width + d]);
        }
        if (lane == 0) a.mixed[d] = __float2bfloat16_rn(sum / float(kStreams));
    }
}

void launch_fused_gr_down(const Args& args, cudaStream_t stream);
void launch_fused_gr_up(const UpArgs& args, cudaStream_t stream);

} // namespace ninfer::ops::detail::hc::fused
