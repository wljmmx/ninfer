#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void set_i32_scalar_launch(Tensor& destination, std::int32_t value, cudaStream_t stream);
void assign_i32_scalar_launch(const Tensor& source, Tensor& destination, cudaStream_t stream);
void add_i32_scalars_launch(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                            cudaStream_t stream);
void increment_i32_scalar_launch(Tensor& scalar, cudaStream_t stream);
void increment_i64_scalar_launch(Tensor& scalar, cudaStream_t stream);

// port (sm_89): launches an argument-free empty kernel whose only job is to force the driver's
// deferred (CUDA_MODULE_LOADING=LAZY) materialization of this artifact's sm_89 cubin. Callers use
// it once during engine load, outside every request, and synchronize afterwards.
void device_warmup_launch(cudaStream_t stream);

} // namespace ninfer::ops::detail
