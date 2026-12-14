#pragma once
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/common/cuda/reduce.cuh"

namespace ninfer::ops::detail::hc {
__device__ __forceinline__ uint4 streaming_load(const uint4* input) {
    uint4 value;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(input));
    return value;
}

// A CTA owns every read and write of one (stream,column), including exact in-place updates.
//
// The static block size and register arrays are sized for the widest compiled geometry; the runtime
// width picks how many of those slots this CTA actually walks, so a narrower model does the same
// per-element work with the surplus slots idle.
template <Form Kind, int Block>
__launch_bounds__(Block) __global__ void norm_kernel(Operands o, std::int64_t first) {
    constexpr int kMaxPairs  = kMaxWidth / 2;
    constexpr int kMaxValues = kMaxPairs / Block;
    static_assert(kMaxPairs % Block == 0);
    const int pairs  = o.width / 2;
    const int values = pairs / Block;
    const std::int64_t row = first + blockIdx.x;
    const auto m           = row / kStreams;
    const int s            = int(row % kStreams);
    const auto base        = row * pairs;
    const auto* input      = static_cast<const __nv_bfloat162*>(o.input);
    const auto* block      = static_cast<const __nv_bfloat162*>(o.block);
    const auto* weight     = static_cast<const __nv_bfloat162*>(o.weight) + s * pairs;
    auto* residual         = static_cast<__nv_bfloat162*>(o.residual);
    auto* normalized       = static_cast<__nv_bfloat162*>(o.normalized);
    const float j          = Kind == Form::CombineNorm ? o.injection[row] : 1.0f;
    __nv_bfloat162 values_[kMaxValues];
    __nv_bfloat162 weights[kMaxValues];
    float sum = 0;
#pragma unroll
    for (int v = 0; v < kMaxValues; ++v) {
        if (v >= values) break;
        const int d  = threadIdx.x + v * Block;
        auto value   = input[(Kind == Form::ExpandNorm ? m * pairs : base) + d];
        if constexpr (Kind == Form::CombineNorm || Kind == Form::AddNorm)
            value = update<Kind>(value, block[m * pairs + d], j);
        values_[v]   = value;
        weights[v]   = weight[d];
        const auto x = __bfloat1622float2(value);
        sum += x.x * x.x + x.y * x.y;
    }
    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inverse;
    const float total = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) inverse = rsqrtf(total * (1.0f / float(o.width)) + o.epsilon);
    __syncthreads();
    // Ledger 209: trace the reduction that feeds rsqrtf. A nan/negative `total` (or a nan `inverse`)
    // here explains the all-nan normalized row without anything else being wrong upstream.
#if defined(NINFER_HC_TRACE)
    if (threadIdx.x == 0) {
        static int seen = 0;
        if (++seen <= 48) {
            printf("[hc-norm] m=%d s=%d total=%.7g inverse=%.7g\n", int(m), s, double(total),
                   double(inverse));
        }
    }
#endif
#pragma unroll
    for (int v = 0; v < kMaxValues; ++v) {
        if (v >= values) break;
        const int d  = threadIdx.x + v * Block;
        const auto x = __bfloat1622float2(values_[v]);
        const auto w = __bfloat1622float2(weights[v]);
        if constexpr (Kind != Form::GroupedNorm) residual[base + d] = values_[v];
        normalized[base + d] =
            __floats2bfloat162_rn(x.x * inverse * (o.norm_offset + w.x),
                                  x.y * inverse * (o.norm_offset + w.y));
    }
}

// 320 threads cover a row of the widest geometry with one 16-byte vector per thread; a narrower
// row leaves the trailing threads idle (they contribute neutral zeros to the reduction). Streaming
// input loads retain less consumed input in cache; they are selected only in the measured domains.
template <Form Kind, bool StreamingInput>
__launch_bounds__(kMaxWidth / 8) __global__ void norm_vector_kernel(Operands o, std::int64_t first) {
    constexpr int kMaxVectors = kMaxWidth / 8;
    constexpr int kMaxWarps   = kMaxVectors / kWarpSize;
    const int vectors         = o.width / 8;
    const int warps           = vectors / kWarpSize;
    const auto row = first + blockIdx.x, m = row / kStreams;
    const int s = int(row % kStreams), d = threadIdx.x;
    Vector value;
    float sum = 0;
    if (d < vectors) {
        const auto* input =
            static_cast<const uint4*>(o.input) + (Kind == Form::ExpandNorm ? m : row) * vectors + d;
        if constexpr (StreamingInput)
            value.packed = streaming_load(input);
        else
            value.packed = *input;
        if constexpr (Kind == Form::CombineNorm || Kind == Form::AddNorm) {
            Vector block;
            block.packed  = static_cast<const uint4*>(o.block)[m * vectors + d];
            const float j = Kind == Form::CombineNorm ? o.injection[row] : 1.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) value.pair[i] = update<Kind>(value.pair[i], block.pair[i], j);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto x = __bfloat1622float2(value.pair[i]);
            sum += x.x * x.x + x.y * x.y;
        }
    }
    __shared__ float sums[kMaxWarps], inverse;
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & (kWarpSize - 1)) == 0) sums[threadIdx.x / kWarpSize] = sum;
    __syncthreads();
    // The widest row fills one warp per 256-column group; narrower rows zero-fill the inactive ones.
    if (threadIdx.x < kWarpSize) {
        sum = threadIdx.x < warps ? sums[threadIdx.x] : 0.F;
        sum = warp_reduce_sum(sum);
        if (threadIdx.x == 0) inverse = rsqrtf(sum * (1.F / float(o.width)) + o.epsilon);
    }
    __syncthreads();
    if (d < vectors) {
        Vector weight, normalized;
        weight.packed = static_cast<const uint4*>(o.weight)[s * vectors + d];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto x = __bfloat1622float2(value.pair[i]);
            const auto w = __bfloat1622float2(weight.pair[i]);
            normalized.pair[i] =
                __floats2bfloat162_rn(x.x * inverse * (o.norm_offset + w.x),
                                      x.y * inverse * (o.norm_offset + w.y));
        }
        if constexpr (Kind != Form::GroupedNorm)
            static_cast<uint4*>(o.residual)[row * vectors + d] = value.packed;
        static_cast<uint4*>(o.normalized)[row * vectors + d] = normalized.packed;
    }
}

} // namespace ninfer::ops::detail::hc
