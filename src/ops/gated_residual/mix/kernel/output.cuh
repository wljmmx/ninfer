#pragma once

#include "ops/gated_residual/mix/operands.h"
#include "ops/gated_residual/mix/kernel/math.cuh"

namespace ninfer::ops::detail::hc::mix {
template <Kind Form>
struct DownOutput {
    __nv_bfloat16* activation;
    float* injection;
    // Rank of the loaded model: the first `rank` down rows activate, a Block-form tail row injects.
    int rank;

    __device__ __forceinline__ void store(int row, int token, float dot) const {
        if constexpr (Form == Kind::Block) {
            if (row >= rank) {
                injection[std::int64_t(token) * kStreams + row - rank] =
                    2.F * sigmoid(dot * 0.25F);
                return;
            }
        }
        const float a                                 = dot * 0.25F;
        activation[std::int64_t(token) * rank + row] = __float2bfloat16_rn(a * sigmoid_gate(a));
    }
};

// The separate-weight form launches the low-rank rows and the injection rows as two matrices, so
// each has its own single-purpose store: the fused row branch above never fires there.
struct RankActivationOutput {
    __nv_bfloat16* activation;
    int rank;

    __device__ __forceinline__ void store(int row, int token, float dot) const {
        const float a                                 = dot * 0.25F;
        activation[std::int64_t(token) * rank + row] = __float2bfloat16_rn(a * sigmoid_gate(a));
    }
};

struct InjectionOutput {
    float* injection;

    __device__ __forceinline__ void store(int row, int token, float dot) const {
        injection[std::int64_t(token) * kStreams + row] = 2.F * sigmoid(dot * 0.25F);
    }
};

} // namespace ninfer::ops::detail::hc::mix
