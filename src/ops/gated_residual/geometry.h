#pragma once

#include <stdexcept>

namespace ninfer::ops::detail::hc {
// The widest mixer geometry the build supports, as compile-time caps. Static storage bounds,
// static_asserts, shared-memory sizing and launch tile sizes are written against these: a kernel
// running a narrower model still reserves the room the widest one needs, never more than the caps.
inline constexpr int kMaxWidth         = 2560;
inline constexpr int kStreams          = 4;
inline constexpr int kMaxRank          = 320;
inline constexpr int kMaxResidualWidth = kMaxWidth * kStreams;

// The geometry one loaded model actually uses. The defaults are the released Qwen3.8 model
// (2560-wide streams, four streams, rank 320), so a run that never calls set_hc_geometry behaves
// exactly as the old compile-time constants did. `streams` is not configurable: every kernel indexes
// the stream axis with the kStreams constant.
struct HcGeometry {
    int width          = kMaxWidth;
    int streams        = kStreams;
    int rank           = kMaxRank;
    int residual_width = width * streams;
};

// The one live geometry, read by every semantic use of the mixer dimensions through this accessor
// rather than a cached copy: the setter runs once at load, before any operand or workspace check.
[[nodiscard]] HcGeometry& hc_geometry() noexcept;

// Rebinds the live geometry to one model's checkpoint: `width` is the residual width of one stream
// and `rank` the low-rank pair's inner extent. Both must be positive and within the compiled caps, at
// multiples that keep every kernel's tile arithmetic exact (width by 512, rank by 64). The stream
// count is fixed at kStreams, so nothing can ask for another one.
void set_hc_geometry(int width, int rank);
} // namespace ninfer::ops::detail::hc
