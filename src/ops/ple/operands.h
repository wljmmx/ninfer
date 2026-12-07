#pragma once

#include "ninfer/ops/ple.h"

namespace ninfer::ops::detail::ple {

// Two PLE graph widths are in service: the 2560-wide Qwen4Exp checkpoints
// (H = 2560, D = H * C = 10240) and the 2048-wide Qwen4-35B-A3B (H = 2048,
// D = 8192). kMaxFeatures/kMaxChannels bound the kernels' compile-time staging
// arrays; the per-call width travels with the operand tensors - the validators
// derive H from the feature axis and the kernels read it from their argument
// blocks. Both widths are whole numbers of 64-wide channel groups (256-wide
// tiles) and of 16-byte BF16 vectors, so neither needs a predicated K tail.
inline constexpr int kMaxFeatures = 2560;
inline constexpr int kStreams     = 4;
inline constexpr int kMaxChannels = kMaxFeatures * kStreams;
inline constexpr int kHistory     = 9;

// Derives the per-stream feature count from a {features, kStreams, tokens, rows}
// activation. The graph width must be a whole number of 64-wide channel groups:
// D = H * C then tiles into 256-wide channel tiles (history/record/conv kernel
// columns) and every stream base (H BF16 words) stays 16-byte aligned. Returns
// the matching channel count D.
int channel_extent(const Tensor& activation);

inline bool pair_aligned(const Tensor& t) {
    if (reinterpret_cast<std::uintptr_t>(t.data) % 4) return false;
    for (int d = 1; d < 4; ++d)
        if (t.ne[d] > 1 && t.nb[d] % 4) return false;
    return true;
}

void validate_gate(const PleProjectionView& projected, const Tensor& residual,
                   const PleGateParameters& parameters, const PleBatchView& batch,
                   const PleConvRecordWindowView& records, const Tensor& gated,
                   CudaExecutionView execution);
void validate_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                   const PleBatchView& batch, const PleConvStateView& before,
                   const PleConvRecordWindowView& current, const Tensor& updated,
                   const Tensor* norm_weight, float epsilon, const Tensor* normalized,
                   CudaExecutionView execution);
void validate_extract(const PleConvStateView& before, const PleConvRecordReadView& records,
                      const Tensor& accepted, const PleConvStateView& after,
                      CudaExecutionView execution);

} // namespace ninfer::ops::detail::ple
