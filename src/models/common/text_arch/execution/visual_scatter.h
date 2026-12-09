#pragma once

// Identity-free Qwen3.6 family runtime helper.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/common/text_arch/program/speculative/mtp_alignment.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::models::text_arch::detail {

// Composes the generic scatter Op from the family-provided shifted-window interpretation.
void scatter_shifted_visual_embeddings(Tensor& input_embeddings, const Tensor& visual_embeddings,
                                       const text_arch::MtpVisualOverlap& overlap,
                                       Tensor& destination_indices, cudaStream_t stream);

} // namespace ninfer::models::text_arch::detail
