#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The DFlash2 draft block's attention for the Qwen4-generation geometry (16 query / 2 K/V heads of
// width 128, ring capacity 2048). `block_causal` makes the block's own row i a key only to rows
// i..end; the ring keys are bounded by the sliding window alone. The Flash-Next geometry keeps the
// tensor-core kernel in `launch.cu`.
void qwen4_block_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                  const Tensor& positions, const Tensor& valid_columns,
                                  const Tensor& lanes, const CyclicKVCacheLayerView& context,
                                  std::uint32_t window, bool block_causal, float scale, Tensor& out,
                                  cudaStream_t stream);

} // namespace ninfer::ops::detail
