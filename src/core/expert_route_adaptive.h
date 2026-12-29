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

// Device table sampled by a kernel recorded in a captured graph (expert_route_adaptive.cu).
// Host paths keep sampling into the atomics below; snapshot() adds both tables.
void expert_route_adaptive_device_prepare() noexcept;
bool expert_route_adaptive_device_note(const std::int32_t* route_ids, std::uint32_t count,
                                       std::uint32_t layer, void* stream) noexcept;
void expert_route_adaptive_device_counts(std::uint32_t* counts) noexcept;
void expert_route_adaptive_device_reset() noexcept;

namespace expert_route_adaptive_detail {
constexpr std::uint32_t kMaxLayers = 128;
// Qwen4 (256 experts) and Qwen4Exp / Flash-Next (512 experts) share this table. The old 256
// cap silently dropped every Q4X route sample (expert >= 256), leaving the Q4X hot-set state
// machine stuck in bootstrap with route_samples=0. Keep the snapshot dimension >= the largest
// generation expert count.
constexpr std::uint32_t kMaxExperts = 512;
inline std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts>& cells() {
    static std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts> value{};
    return value;
}
inline std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts>& prefill_cells() {
    static std::array<std::atomic<std::uint32_t>, kMaxLayers * kMaxExperts> value{};
    return value;
}
} // namespace expert_route_adaptive_detail

inline std::atomic<bool>& expert_route_adaptive_flag() noexcept {
    static std::atomic<bool> enabled{false};
    return enabled;
}

[[nodiscard]] inline bool expert_route_adaptive_enabled() noexcept {
    return expert_route_adaptive_flag().load(std::memory_order_acquire);
}

// R1 prompt-warm control (experimental, 12:5x): default OFF until the cache-preserving
// prompt-warm install is validated. Temporary A/B explicit 1 enables it; 0/unset disables it.
// Once cache-preservation + repeated A/B pass, controller auto becomes the default (no env).
inline bool expert_prompt_warm_enabled() noexcept {
    const char* value = std::getenv("NINFER_PROMPT_WARM");
    return value != nullptr && *value != '\0' && value[0] != '0';
}

// Startup warmup (short + 4096-token prefill) runs through the same ensure_split route loop as a
// real prompt. Mark the whole warmup scope so no warmup routes can seed the prompt-warm prior:
// idle apply skips while the scope is active, and leaving the scope clears warmup counts before
// the server starts listening. This does not touch decode route counts or adaptive learning.
inline std::atomic<bool>& expert_prompt_warm_warmup_flag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}

inline bool expert_prompt_warm_warmup_active() noexcept {
    return expert_prompt_warm_warmup_flag().load(std::memory_order_acquire);
}

inline void expert_route_prefill_reset() noexcept;

inline void expert_prompt_warm_begin_warmup() noexcept {
    expert_prompt_warm_warmup_flag().store(true, std::memory_order_release);
    expert_route_prefill_reset();
}

inline void expert_prompt_warm_end_warmup() noexcept {
    expert_route_prefill_reset();
    expert_prompt_warm_warmup_flag().store(false, std::memory_order_release);
}

struct ExpertPromptWarmWarmupScope {
    ExpertPromptWarmWarmupScope() noexcept { expert_prompt_warm_begin_warmup(); }
    ~ExpertPromptWarmWarmupScope() { expert_prompt_warm_end_warmup(); }
    ExpertPromptWarmWarmupScope(const ExpertPromptWarmWarmupScope&) = delete;
    ExpertPromptWarmWarmupScope& operator=(const ExpertPromptWarmWarmupScope&) = delete;
};

// Runtime state-machine flag (set by the model loader from the profile policy state). It is not
// tied to NINFER_CONTROLLER_RECIPE: bootstrap dynamic placement always collects when policy auto.
inline void expert_route_adaptive_enable(bool enabled) noexcept {
    expert_route_adaptive_flag().store(enabled, std::memory_order_release);
    if (enabled) { expert_route_adaptive_device_prepare(); }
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

// R1 prompt-warm: prefill route counts are kept in a separate table from decode counts. They
// are sampled only where the prefill route ids are already host-resident (no extra per-token
// D2H); the idle controller turns them into a normalized per-layer usage prior.
inline void expert_route_prefill_note(std::uint32_t layer, std::uint32_t expert) noexcept {
    if (layer >= expert_route_adaptive_detail::kMaxLayers ||
        expert >= expert_route_adaptive_detail::kMaxExperts) {
        return;
    }
    auto& cell = expert_route_adaptive_detail::prefill_cells()
                     [static_cast<std::size_t>(layer) * expert_route_adaptive_detail::kMaxExperts +
                      expert];
    cell.fetch_add(1U, std::memory_order_relaxed);
}

inline ExpertRouteAdaptiveSnapshot expert_route_adaptive_snapshot() {
    ExpertRouteAdaptiveSnapshot out;
    out.layers = expert_route_adaptive_detail::kMaxLayers;
    out.experts = expert_route_adaptive_detail::kMaxExperts;
    out.counts.resize(static_cast<std::size_t>(out.layers) * out.experts, 0);
    std::vector<std::uint32_t> device(out.counts.size(), 0);
    expert_route_adaptive_device_counts(device.data());
    auto& cells = expert_route_adaptive_detail::cells();
    for (std::uint32_t layer = 0; layer < out.layers; ++layer) {
        for (std::uint32_t expert = 0; expert < out.experts; ++expert) {
            const std::size_t index = static_cast<std::size_t>(layer) * out.experts + expert;
            const auto host =
                cells[static_cast<std::size_t>(layer) * out.experts + expert].load(
                    std::memory_order_relaxed);
            const auto value = static_cast<std::uint64_t>(host) + device[index];
            out.counts[index] = value;
            out.total += value;
        }
    }
    return out;
}

inline void expert_route_adaptive_reset() noexcept {
    for (auto& cell : expert_route_adaptive_detail::cells()) {
        cell.store(0U, std::memory_order_relaxed);
    }
    expert_route_adaptive_device_reset();
}

inline ExpertRouteAdaptiveSnapshot expert_route_prefill_snapshot() {
    ExpertRouteAdaptiveSnapshot out;
    out.layers = expert_route_adaptive_detail::kMaxLayers;
    out.experts = expert_route_adaptive_detail::kMaxExperts;
    out.counts.resize(static_cast<std::size_t>(out.layers) * out.experts, 0);
    auto& cells = expert_route_adaptive_detail::prefill_cells();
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

inline void expert_route_prefill_reset() noexcept {
    for (auto& cell : expert_route_adaptive_detail::prefill_cells()) {
        cell.store(0U, std::memory_order_relaxed);
    }
}

} // namespace ninfer
