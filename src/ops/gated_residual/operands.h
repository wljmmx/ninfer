#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "ops/gated_residual/geometry.h"

namespace ninfer::ops::detail::hc {
enum class Form { ExpandNorm, GroupedNorm, Combine, CombineNorm, AddNorm };

struct Operands {
    const void* input;
    const void* block;
    const float* injection;
    const void* weight;
    void* residual;
    void* normalized;
    std::int32_t columns;
    // One stream's residual width of the loaded model (the geometry, not the compiled cap).
    std::int32_t width;
    float epsilon;
    // Added to every gamma before it multiplies: 1 for the text blocks' folded unit-offset form,
    // 0 for a checkpoint whose gammas are already plain (the Qwen4 draft head).
    float norm_offset;
};

Operands validate(Form form, const Tensor& input, const Tensor* block, const Tensor* injection,
                  const Tensor* weight, float epsilon, Tensor* residual, Tensor* normalized,
                  DeviceExecutionView execution, const char* op, float norm_offset = 1.0F);
} // namespace ninfer::ops::detail::hc
