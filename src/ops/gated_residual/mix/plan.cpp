#include "ops/gated_residual/mix/plan.h"
#include "ops/gated_residual/mix/workspace.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <span>

namespace ninfer::ops::detail::hc::mix {
namespace {
struct Route {
    int first, last;
    Plan plan;
};

constexpr int kLast = std::numeric_limits<int>::max();

// TMA80 admits one resident CTA per SM. On 170 SMs, the compact 324/320-row Down
// crosses a full wave after 1200/1360 columns; partitioned K avoids that long tail.
constexpr std::array block_routes{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 96, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{97, 128, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{129, 160, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{161, 192, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{193, 224, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{225, 256, {Down::TmaSplit2, Up::TmaFolded16x64}},
    Route{257, 320, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{321, 448, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{449, 672, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{673, 1200, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1201, kLast, {Down::Tma96Split4, Up::TmaFolded16x64}},
};
constexpr std::array final_routes{
    Route{1, 1, {Down::Gemv, Up::Folded16x16}},
    Route{2, 4, {Down::Simt, Up::Folded16x16}},
    Route{5, 32, {Down::Split8x16, Up::Folded16x16}},
    Route{33, 64, {Down::Split8x32, Up::Folded32x32}},
    Route{65, 128, {Down::Split8x32, Up::TmaFolded32x64}},
    Route{129, 192, {Down::Tma96Split8, Up::TmaFolded16x64}},
    Route{193, 256, {Down::TmaSplit4, Up::TmaFolded32x64}},
    Route{257, 384, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{385, 512, {Down::TmaSplit4, Up::TmaFolded16x64}},
    Route{513, 768, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{769, 1360, {Down::Tma80, Up::TmaFolded16x64}},
    Route{1361, 1632, {Down::Tma96Split4, Up::TmaFolded16x64}},
    Route{1633, kLast, {Down::Tma96Split8, Up::TmaFolded16x64}},
};

constexpr bool closed(std::span<const Route> routes) {
    std::int64_t next = 1;
    for (const auto& route : routes) {
        if (route.first != next || route.last < route.first) return false;
        next = std::int64_t(route.last) + 1;
    }
    return next == std::int64_t(kLast) + 1;
}

static_assert(closed(block_routes) && closed(final_routes));

std::span<const Route> routes(Kind kind) {
    return kind == Kind::Block ? std::span<const Route>{block_routes}
                               : std::span<const Route>{final_routes};
}

#if !defined(NINFER_ENABLE_TMA)
// port (sm_89): TMA bulk copies are sm_90+, so the local Ada build compiles those kernels out.
// The measured route table keeps its token intervals; only the implementation moves:
//   Down TMA split/plain  -> 8-way split-K cp.async MMA (Split8x32)
//   Up   TMA folded mix   -> folded cp.async mix (16x16 / 32x32)
// The Down remap also raises the split factor to 8, and layout()/capacity() follow the
// remapped plan so workspace sizing stays exact.
constexpr Plan sm89_route(Plan p) {
    switch (p.down) {
    case Down::TmaSplit2:
    case Down::TmaSplit4:
    case Down::Tma80:
    case Down::Tma96Split4:
    case Down::Tma96Split8:
        p.down = Down::Split8x32;
        break;
    default:
        break;
    }
    switch (p.up) {
    case Up::Folded16x8:
        break;
    case Up::TmaFolded16x64:
        p.up = Up::Folded16x16;
        break;
    case Up::TmaFolded32x64:
        p.up = Up::Folded32x32;
        break;
    default:
        break;
        }
    return p;
}
#endif

constexpr Plan resolve(Plan p) {
#if defined(NINFER_ENABLE_TMA)
    return p;
#else
    return sm89_route(p);
#endif
}
} // namespace

Plan plan(Kind kind, std::int32_t columns) {
    validate_interval(columns, columns);
    // Opt-in (NINFER_DEC_HC_UP8): at decode widths of 5..8 columns the folded Up's 16-token tile
    // is half padded. The 8-token variant walks the same K groups with the same mma/fmaf order
    // and only drops the empty token half, so its output is bit-exact.
    static const bool up_t8 = [] {
        const char* value = std::getenv("NINFER_DEC_HC_UP8");
        return value != nullptr && *value != '\0' && value[0] != '0';
    }();
    for (const auto& route : routes(kind)) {
        if (columns < route.first || columns > route.last) continue;
        Plan p = resolve(route.plan);
        if (up_t8 && columns >= 5 && columns <= 8 && p.up == Up::Folded16x16)
            p.up = Up::Folded16x8;
        return p;
    }
    throw std::logic_error("hc_mix: missing production route");
}

std::size_t capacity(Weights weights, std::int32_t first, std::int32_t last,
                     DeviceExecutionView execution) {
    describe_weights(weights);
    validate_execution(execution);
    validate_interval(first, last);
    std::size_t peak = 0;
    // Each route's allocation grows monotonically; the complete interval need not.
    for (const auto& route : routes(weights.kind)) {
        if (route.last < first || route.first > last) continue;
        peak = std::max(
            peak, layout(weights.kind, resolve(route.plan), std::min(last, route.last)).bytes);
    }
    return peak;
}
} // namespace ninfer::ops::detail::hc::mix
