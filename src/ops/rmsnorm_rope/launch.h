#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k, float rope_theta,
                              std::int32_t tokens, std::int32_t q_heads, std::int32_t kv_heads,
                              cudaStream_t stream);

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                float rope_theta, std::int32_t tokens, std::int32_t kv_heads,
                                cudaStream_t stream);

} // namespace ninfer::ops::detail
