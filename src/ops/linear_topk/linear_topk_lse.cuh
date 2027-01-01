#pragma once

// T16 task-79: device-side online (max, sumexp) reductions for the optional linear_topk
// `log_z_tail` output. Each producer CTA of a head kernel owns a disjoint set of vocabulary rows
// for a set of columns; it publishes one (max, sumexp) pair per (column, producer group) computed
// from the FP32 logits it already holds in shared memory. Only the arithmetic below is added to a
// head kernel and every call site is guarded by `partial_max != nullptr`, so a null log_z_tail
// runs no extra instructions and produces bit-identical candidate lists/scores.

#include "ops/linear_topk/linear_topk_lse.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace ninfer::ops::detail {

// Reduces two rows per lane (row = lane * 2 + {0, 1}; invalid rows are -CUDART_INF_F) across the
// whole warp into one (max, sumexp) pair, identical in every lane.
__device__ __forceinline__ void linear_topk_lse_warp_rows2(float v0, float v1, float& out_m,
                                                           float& out_s) {
    constexpr unsigned kMask = 0xffffffffu;
    float m                  = fmaxf(v0, v1);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        m = fmaxf(m, __shfl_xor_sync(kMask, m, offset));
    float s = 0.0f;
    if (m > -CUDART_INF_F) {
        if (v0 > -CUDART_INF_F) s += __expf(v0 - m);
        if (v1 > -CUDART_INF_F) s += __expf(v1 - m);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_xor_sync(kMask, s, offset);
    out_m = m;
    out_s = s;
}

// Same for one row per lane (rows in lanes 0..15 of the K-split top-k consumer; lanes 16..31 pass
// -CUDART_INF_F).
__device__ __forceinline__ void linear_topk_lse_warp_rows1(float v, float& out_m, float& out_s) {
    constexpr unsigned kMask = 0xffffffffu;
    float m                  = v;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        m = fmaxf(m, __shfl_xor_sync(kMask, m, offset));
    float s = (m > -CUDART_INF_F && v > -CUDART_INF_F) ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_xor_sync(kMask, s, offset);
    out_m = m;
    out_s = s;
}

// Merges a chunk (cm, cs) into a running float (m, s). Only lane 0's copy is meaningful when the
// running state lives in shared memory per column.
__device__ __forceinline__ void linear_topk_lse_online(float& m, float& s, float cm, float cs) {
    if (!(cm > -CUDART_INF_F)) return;
    if (!(m > -CUDART_INF_F)) {
        m = cm;
        s = cs;
        return;
    }
    if (cm > m) {
        s = s * __expf(m - cm) + cs;
        m = cm;
    } else {
        s += cs * __expf(cm - m);
    }
}

} // namespace ninfer::ops::detail
