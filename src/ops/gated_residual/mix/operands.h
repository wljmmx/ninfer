#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/geometry.h"

namespace ninfer::ops::detail::hc::mix {
enum class Kind { Block, Final };

// Rows of the compact down matrix: the rank rows of the low-rank projection plus, for the block
// form, the four injection rows the row-tail schedule reads as a tail.
inline int down_rows(Kind kind) noexcept {
    return hc_geometry().rank + (kind == Kind::Block ? kStreams : 0);
}

struct Weights {
    Kind kind;
    const Weight& down;
    const Weight& up;
};

struct Operands {
    const void* normalized;
    const void* down;
    const void* up;
    void* output;
    float* injection;
    std::int32_t columns;
    // One stream's residual width and the low-rank inner extent of the loaded model.
    std::int32_t width;
    std::int32_t rank;
};

void describe_weights(Weights weights);
void validate_execution(DeviceExecutionView execution);
void validate_interval(std::int32_t first, std::int32_t last);
Operands validate(Weights weights, const Tensor& normalized, Tensor& output, Tensor* injection,
                  DeviceExecutionView execution);
void validate_scratch(Weights weights, const Tensor& normalized, const Tensor& output,
                      const Tensor* injection, DeviceSpan scratch);
} // namespace ninfer::ops::detail::hc::mix
