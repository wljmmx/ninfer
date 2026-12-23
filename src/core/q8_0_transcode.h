#pragma once

#include "core/weight_view.h"

#include <cstddef>
#include <span>

namespace ninfer {

// The two layouts hold the same 32-value groups: GGML Q8_0 interleaves an fp16 scale and
// 32 signed bytes, while Q8_G32_FP16 row-split stores the codes and fp16 scales in separate,
// aligned planes. These helpers only move bytes; they never requantise.
[[nodiscard]] bool is_q8_0_bank(const WeightGeometry& source) noexcept;
[[nodiscard]] WeightGeometry q8_g32_geometry_from_q8_0(const WeightGeometry& source);
void transcode_q8_0_to_q8_g32(std::span<const std::byte> source,
                              std::span<std::byte> destination,
                              const WeightGeometry& source_geometry);

} // namespace ninfer
