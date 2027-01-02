#pragma once

// 163 (20bf24153): layout-aware finiteness check for a StateImage payload.
//
// A StateImage is a mix of FP32 and BF16 slices separated by alignment gaps that are never
// written. Scanning the whole image as float32 would read those gaps (and BF16 halves) and
// report corruption for a perfectly valid checkpoint. Only the FP32-valued slices are inspected:
// the linear-attention recurrent slice is always FP32, and the convolution slice is FP32 only
// when the spec says so. Padding between regions is never touched.

#include "core/layout.h"
#include "models/common/text_arch/state/state_image.h"

#include <cmath>
#include <cstddef>
#include <cstring>

namespace ninfer::models::text_arch {

namespace detail {

inline bool state_image_fp32_region_finite(const std::byte* data, std::size_t data_bytes,
                                           const LayoutRegion& region) noexcept {
    if (region.bytes == 0) { return true; }
    if (data == nullptr) { return false; }
    if (region.offset > data_bytes || region.bytes > data_bytes - region.offset) { return false; }
    if (region.bytes % sizeof(float) != 0) { return false; }
    const std::byte* raw = data + region.offset;
    const std::size_t count = region.bytes / sizeof(float);
    for (std::size_t i = 0; i < count; ++i) {
        float value = 0.0F;
        std::memcpy(&value, raw + i * sizeof(float), sizeof(float));
        if (!std::isfinite(value)) { return false; }
    }
    return true;
}

} // namespace detail

// Returns nullptr when every scanned FP32 state value is finite; otherwise names the offending
// slice. `data_bytes` is the payload size (layout.image_bytes for a view, or the assembled shard
// size). The layout is assumed to be the one the payload was validated against.
[[nodiscard]] inline const char* state_image_nonfinite_slice(
    const std::byte* data, std::size_t data_bytes,
    const StateImageHostLayout& layout) noexcept {
    if (!detail::state_image_fp32_region_finite(data, data_bytes, layout.linear_recurrent)) {
        return "linear_recurrent";
    }
    if (layout.spec.linear.conv_dtype == DType::FP32 &&
        !detail::state_image_fp32_region_finite(data, data_bytes, layout.linear_conv)) {
        return "linear_conv";
    }
    return nullptr;
}

} // namespace ninfer::models::text_arch
