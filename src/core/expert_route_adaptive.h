#pragma once

// Lightweight, opt-in task-11 route counting. The q4native host-leg path already owns the route
// ids on the host in ExpertStream::ensure_split; counting them there adds one relaxed atomic
// increment per route on decode steps and no GPU readback/synchronisation. The controller reads
// and clears the snapshot at an idle boundary to rebuild the hot set.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ninfer {

struct ExpertRouteAdaptiveSnapshot {
    std::uint32_t layers = 0;
    std::uint32_t experts = 0;
    std::uint64_t total = 0;
    std::vector<std::uint64_t> counts; // layers * experts, row-major
};

namespace expert_route_adaptive_detail {
constexpr std::uint32_t kMaxLayers = 128;
constexpr std::uint32_t kMaxExperts = 256;
inline std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts>& cells() {
    static std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts> value{};
    return value;
}
} // namespace expert_route_adaptive_detail

[[nodiscard]] inline bool expert_route_adaptive_enabled() noexcept {
    static const bool enabled = [] {
        const char* adaptive = std::getenv("NINFER_EXPERT_PROFILE_ADAPTIVE");
        const char* policy = std::getenv("NINFER_EXPERT_PROFILE_POLICY");
        return adaptive != nullptr && adaptive[0] != '\0' &&
               !(adaptive[0] == '0' && adaptive[1] == '\0') &&
               !(policy != nullptr && std::strcmp(policy, "off") == 0);
    }();
    return enabled;
}

inline void expert_route_adaptive_note(std::uint32_t layer, std::uint32_t expert) noexcept {
    if (layer >= expert_route_adaptive_detail::kMaxLayers ||
        expert >= expert_route_adaptive_detail::kMaxExperts) {
        return;
    }
    auto& cell = expert_route_adaptive_detail::cells()
                     [static_cast<std::size_t>(layer) * expert_route_adaptive_detail::kMaxExperts +
                      expert];
    cell.fetch_add(1U, std::memory_order_relaxed);
}

inline ExpertRouteAdaptiveSnapshot expert_route_adaptive_snapshot() {
    ExpertRouteAdaptiveSnapshot out;
    out.layers = expert_route_adaptive_detail::kMaxLayers;
    out.experts = expert_route_adaptive_detail::kMaxExperts;
    out.counts.resize(static_cast<std::size_t>(out.layers) * out.experts, 0);
    auto& cells = expert_route_adaptive_detail::cells();
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        for (std::uint32_t expert = 0; expert < out.experts; ++expert) {
            const auto value =
                cells[static_cast<std::size_t>(layer) * out.experts + expert].load(
                    std::memory_order_relaxed);
            out.counts[static_cast<std::size_t>(layer) * out.experts + expert] = value;
            out.total += value;
        }
    }
    return out;
}

inline void expert_route_adaptive_reset() noexcept {
    for (auto& cell : expert_route_adaptive_detail::cells()) {
        cell.store(0U, std::memory_order_relaxed);
    }
}

} // namespace ninfer
