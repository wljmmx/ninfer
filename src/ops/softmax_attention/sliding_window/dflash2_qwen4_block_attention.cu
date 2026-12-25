// The DFlash2 draft block's attention for the Qwen4-generation geometry: 16 query heads over 2 K/V
// heads of width 128, a committed cyclic ring of `window` rows (2048), and the block's own rows as
// additional keys. The reference block is causal: its row i sees EVERY committed context row in its
// window plus its own keys 0..i (upstream engine/include/strata/kernels/dflash2_mask.hpp,
// `key_row <= query_row`), and every row also sees itself.
//
// The Flash-Next geometry (32 query / 8 K/V heads, non-causal siblings) stays on the tensor-core
// kernel in `launch.cu`; this file is a separate, register-only path so that kernel's bytes and
// schedule are untouched. One warp owns one (block row, query head): it holds that head's query row
// in registers and walks the ring sequentially with online softmax, accumulating the value row in
// registers. The draft block is at most 16 rows, so the launch is small (rows x heads warps) and the
// ring of one K/V head is 0.5 MiB, which stays in L2 for the whole pass.
#include "ops/softmax_attention/sliding_window/qwen4_block_attention.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kD       = 128;  // head width
constexpr int kQHeads  = 16;   // query heads
constexpr int kKvHeads = 2;    // K/V heads
constexpr int kGroup   = kQHeads / kKvHeads;
constexpr int kWarps   = 8;    // warps per CTA: eight query heads
constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

__global__ __launch_bounds__(kWarps * 32) void qwen4_block_attention_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ lanes,
    const __nv_bfloat16* __restrict__ context_k, const __half* __restrict__ context_v,
    int padded_capacity, int capacity, int window, float scale, bool block_causal,
    __nv_bfloat16* __restrict__ out, int tokens, std::int64_t k_slot_stride,
    std::int64_t v_slot_stride) {
    const int token  = static_cast<int>(blockIdx.x);
    const int batch  = static_cast<int>(blockIdx.z);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int q_head = static_cast<int>(blockIdx.y) * kWarps + warp;
    if (token >= tokens || q_head >= kQHeads) { return; }
    const int kv_head = q_head / kGroup;
    const int valid   = valid_columns[batch];
    const int d       = lane * 4;
    const int out_index = d + kD * (q_head + kQHeads * (token + tokens * batch));
    if (token >= valid) {
        *reinterpret_cast<__nv_bfloat162*>(&out[out_index])     = __floats2bfloat162_rn(0.0f, 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(&out[out_index + 2]) = __floats2bfloat162_rn(0.0f, 0.0f);
        return;
    }

    // One head's query row, four represented BF16 values per lane.
    const int q_index = d + kD * (q_head + kQHeads * (token + tokens * batch));
    const float2 qf01 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[q_index]));
    const float2 qf23 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[q_index + 2]));

    const std::int32_t* batch_positions = positions + tokens * batch;
    const int anchor                    = batch_positions[0];
    const int position                  = batch_positions[token];
    const int context_count             = anchor < window - 1 ? anchor : window - 1;
    const int context_start             = anchor - context_count;
    const int radial_floor              = position - window + 1;
    const std::int64_t lane_elements =
        static_cast<std::int64_t>(kD) * padded_capacity * kKvHeads;
    const std::int64_t state_slot = lanes[batch];
    const __nv_bfloat16* ring_k =
        context_k + (k_slot_stride > 0 ? k_slot_stride : lane_elements) * state_slot;
    const __half* ring_v =
        context_v + (v_slot_stride > 0 ? v_slot_stride : lane_elements) * state_slot;

    float m    = -CUDART_INF_F;
    float l    = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Committed ring keys: absolute position p is visible when p > query - window. The ring holds
    // only positions before the block, so the strict-before-query bound is already satisfied there.
    for (int i = 0; i < context_count; ++i) {
        const int key_position = context_start + i;
        if (key_position < radial_floor) { continue; }
        const int slot = key_position & (capacity - 1);
        const std::int64_t index =
            d + kD * (static_cast<std::int64_t>(slot) + padded_capacity * kv_head);
        const float2 kf01 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ring_k[index]));
        const float2 kf23 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ring_k[index + 2]));
        float dot = qf01.x * kf01.x + qf01.y * kf01.y + qf23.x * kf23.x + qf23.y * kf23.y;
        dot       = warp_sum(dot);
        const float score  = dot * scale;
        const float next_m = fmaxf(m, score);
        const float alpha  = m == -CUDART_INF_F ? 0.0f : exp2f((m - next_m) * kLog2E);
        const float p      = exp2f((score - next_m) * kLog2E);
        l                  = l * alpha + p;
        m                  = next_m;
        acc0 = fmaf(p, __half2float(ring_v[index]), acc0 * alpha);
        acc1 = fmaf(p, __half2float(ring_v[index + 1]), acc1 * alpha);
        acc2 = fmaf(p, __half2float(ring_v[index + 2]), acc2 * alpha);
        acc3 = fmaf(p, __half2float(ring_v[index + 3]), acc3 * alpha);
    }

    // The block's own rows. Under the causal mask row i is a key to rows i..end, so a query row sees
    // its predecessors and itself (upstream df2_block_key_visible: key_row <= query_row).
    for (int key_row = 0; key_row < valid; ++key_row) {
        if (block_causal && key_row > token) { continue; }
        const std::int64_t index =
            d + kD * (kv_head + kKvHeads * static_cast<std::int64_t>(key_row + tokens * batch));
        const float2 kf01 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&query_k[index]));
        const float2 kf23 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&query_k[index + 2]));
        float dot = qf01.x * kf01.x + qf01.y * kf01.y + qf23.x * kf23.x + qf23.y * kf23.y;
        dot       = warp_sum(dot);
        const float score  = dot * scale;
        const float next_m = fmaxf(m, score);
        const float alpha  = m == -CUDART_INF_F ? 0.0f : exp2f((m - next_m) * kLog2E);
        const float p      = exp2f((score - next_m) * kLog2E);
        l                  = l * alpha + p;
        m                  = next_m;
        const float2 v01 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&query_v[index]));
        const float2 v23 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&query_v[index + 2]));
        acc0 = fmaf(p, v01.x, acc0 * alpha);
        acc1 = fmaf(p, v01.y, acc1 * alpha);
        acc2 = fmaf(p, v23.x, acc2 * alpha);
        acc3 = fmaf(p, v23.y, acc3 * alpha);
    }

    const float inverse = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<__nv_bfloat162*>(&out[out_index]) =
        __floats2bfloat162_rn(acc0 * inverse, acc1 * inverse);
    *reinterpret_cast<__nv_bfloat162*>(&out[out_index + 2]) =
        __floats2bfloat162_rn(acc2 * inverse, acc3 * inverse);
}

} // namespace

void qwen4_block_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                  const Tensor& positions, const Tensor& valid_columns,
                                  const Tensor& lanes, const CyclicKVCacheLayerView& context,
                                  std::uint32_t window, bool block_causal, float scale, Tensor& out,
                                  cudaStream_t stream) {
    const int tokens = q.ne[2];
    const int batch  = q.ne[3];
    if (tokens < 1 || tokens > 16 || batch < 1 || batch > 8) {
        throw std::invalid_argument("qwen4 block attention: T must be 1..16 and B 1..8");
    }
    if (window != 2048 || context.capacity != window || context.padded_capacity < window ||
        context.num_kv_heads != kKvHeads || context.head_dim != kD || context.lane_capacity <= 0) {
        throw std::invalid_argument("qwen4 block attention: unsupported ring geometry");
    }
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kQHeads / kWarps),
                    static_cast<unsigned>(batch));
    const std::int64_t k_slot_stride =
        context.k_slot_stride_bytes != 0
            ? context.k_slot_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 0;
    const std::int64_t v_slot_stride =
        context.v_slot_stride_bytes != 0
            ? context.v_slot_stride_bytes / static_cast<std::int64_t>(sizeof(__half))
            : 0;
    qwen4_block_attention_kernel<<<grid, kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(query_k.data),
        static_cast<const __nv_bfloat16*>(query_v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(lanes.data),
        static_cast<const __nv_bfloat16*>(context.k.data),
        static_cast<const __half*>(context.v.data), static_cast<int>(context.padded_capacity),
        static_cast<int>(context.capacity), static_cast<int>(window), scale, block_causal,
        static_cast<__nv_bfloat16*>(out.data), tokens, k_slot_stride, v_slot_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
