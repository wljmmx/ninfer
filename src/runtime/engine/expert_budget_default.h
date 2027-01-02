#pragma once

// Model-derived default expert-pool budget for the Qwen4 family defaults.
//
// The family default used to name the same 19000 MiB budget for every fused Qwen4Exp / Qwen4_35B
// artifact. 19000 MiB is a Qwen4-35B q4native number: its 40 layers x 256 experts of q4/q5 banks
// hold 17600 MiB of routed weights, so the ask let the planner take every expert slot the device
// could give. The same ask on Qwen3.8-Flash-Next (48 layers x 512 experts, 40925 MiB of routed
// IQ3_XXS / IQ2 weights) is larger than the device: the planner clamps it to the absolute
// device-fit pool, leaves only the standard 1300 MiB steady band, and request-time staging /
// capture allocations then dip below the WDDM LOW watermark.
//
// The rule here is arithmetic over model facts, never a model or file name:
//   * routed_bytes  = sum of the text component's routed expert bank objects;
//   * slot_bytes    = largest per-expert slot (bank object bytes / experts);
//   * window_bytes  = slot_bytes x experts_per_bank (one bank's full expert window).
// If the whole routed set fits beside the existing startup headroom and steady-state free band,
// the budget is the routed bytes rounded up to the next GiB, capped by what the device leaves
// after those same reservations. The planner still applies the existing slot rounding, tier gate
// and free-VRAM clamp; this only chooses the ask.
// If the routed set cannot fit, the ask is the device-fit pool (free after weights - KV
// reservation - startup headroom) minus kExpertBudgetRuntimeMarginWindows full expert windows.
// Those windows are the model-scaled headroom for the layer window being staged during prefill,
// graph capture and the request-time allocations that sit above the steady band; the existing
// 1300 MiB band, WDDM 850/1100 watermarks and startup headroom are not changed.
//
// This header is intentionally pure: no CUDA, no artifact I/O, no logging. The caller owns the
// device query and the artifact walk; tests can sweep the arithmetic with exact byte counts.

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ninfer::runtime {

inline constexpr std::uint64_t kExpertBudgetMib = 1ULL << 20;
inline constexpr std::uint64_t kExpertBudgetGib = 1ULL << 30;

// Runtime headroom for a routed set that cannot be fully resident, in full expert windows. One
// window is the widest bank's whole expert set (450 MiB on Flash-Next, 168 MiB on q4native). Two
// windows keep the default ASK below the device-fit clamp by a model-scaled amount instead of
// filling the device to its absolute cap and letting request-time work push free below WDDM LOW.
inline constexpr std::uint64_t kExpertBudgetRuntimeMarginWindows = 2;

struct RoutedExpertBudgetFacts {
    // Sum of the routed expert bank objects in the text component (actual artifact bytes, so the
    // format and per-format scale/overhead are included).
    std::uint64_t expert_bytes = 0;
    // Largest per-expert matrix slot: bank object bytes / experts for one routed matrix.
    std::uint64_t slot_bytes = 0;
    // Experts in one bank (the TextConfig MoE count the banks are laid out over).
    std::uint32_t experts_per_bank = 0;
    // Number of routed bank objects the sum above covers (layers x matrices).
    std::uint64_t banks = 0;
};

// One bank's full expert window. Overflow-safe: a malformed pair returns zero and the callers
// treat that as "no model-derived budget".
[[nodiscard]] inline std::uint64_t expert_budget_window_bytes(
    const RoutedExpertBudgetFacts& facts) noexcept {
    if (facts.slot_bytes == 0 || facts.experts_per_bank == 0 ||
        facts.slot_bytes > std::numeric_limits<std::uint64_t>::max() / facts.experts_per_bank) {
        return 0;
    }
    return facts.slot_bytes * static_cast<std::uint64_t>(facts.experts_per_bank);
}

// Whether the whole routed byte set fits beside the standard startup headroom and the steady
// free-VRAM band, with one expert window still available for the pool itself. This is a
// model/device shape test, not a measurement of the final plan: the planner still owns the final
// clamp and the tier gate.
[[nodiscard]] inline bool routed_experts_fit_device(const RoutedExpertBudgetFacts& facts,
                                                    std::uint64_t device_total_bytes,
                                                    std::uint64_t startup_headroom_bytes,
                                                    std::uint64_t steady_free_band_bytes) noexcept {
    const std::uint64_t window = expert_budget_window_bytes(facts);
    if (facts.expert_bytes == 0 || window == 0 || device_total_bytes == 0) { return false; }
    if (facts.expert_bytes > device_total_bytes) { return false; }
    const std::uint64_t after_experts = device_total_bytes - facts.expert_bytes;
    if (startup_headroom_bytes > after_experts) { return false; }
    const std::uint64_t after_headroom = after_experts - startup_headroom_bytes;
    if (steady_free_band_bytes > after_headroom) { return false; }
    return window <= after_headroom - steady_free_band_bytes;
}

// Ask for a routed set that can be resident: the routed bytes rounded up to the next GiB (the
// allocator's own coarse quantum), capped at the device bytes left after the existing startup
// headroom and steady band. Returns zero when the facts or the cap are unusable.
[[nodiscard]] inline std::uint64_t all_experts_budget_bytes(
    const RoutedExpertBudgetFacts& facts, std::uint64_t device_total_bytes,
    std::uint64_t startup_headroom_bytes, std::uint64_t steady_free_band_bytes) noexcept {
    const std::uint64_t window = expert_budget_window_bytes(facts);
    if (facts.expert_bytes == 0 || window == 0 || device_total_bytes == 0) { return 0; }
    if (startup_headroom_bytes > device_total_bytes) { return 0; }
    const std::uint64_t after_headroom = device_total_bytes - startup_headroom_bytes;
    if (steady_free_band_bytes > after_headroom) { return 0; }
    std::uint64_t cap = after_headroom - steady_free_band_bytes;
    cap = cap / kExpertBudgetMib * kExpertBudgetMib;
    if (cap == 0) { return 0; }
    if (facts.expert_bytes >
        std::numeric_limits<std::uint64_t>::max() - (kExpertBudgetGib - 1)) {
        return cap;
    }
    const std::uint64_t rounded =
        (facts.expert_bytes + kExpertBudgetGib - 1) / kExpertBudgetGib * kExpertBudgetGib;
    return std::min(rounded, cap);
}

// Ask for a routed set that cannot be fully resident. `free_after_weights_bytes` is the raw free
// Device count before the expert pool and KV arena exist; the planner's own device-fit cap is
// free - KV reservation - startup headroom. Subtract the model's runtime margin from that cap so
// the pinned split never asks the device to spend its last free bytes on experts. The result is
// floored to whole MiB (the unit NINFER_BUDGET_EXPERT_MB is written in). If the cap cannot even
// hold the margin, the cap itself is returned: a tiny device still gets a usable ask, and the
// existing window floor / tier gate remain the authority on whether the run can start.
[[nodiscard]] inline std::uint64_t runtime_capped_expert_budget_bytes(
    const RoutedExpertBudgetFacts& facts, std::uint64_t free_after_weights_bytes,
    std::uint64_t kv_reserve_bytes, std::uint64_t startup_headroom_bytes) noexcept {
    const std::uint64_t window = expert_budget_window_bytes(facts);
    if (window == 0) { return 0; }
    if (kv_reserve_bytes > std::numeric_limits<std::uint64_t>::max() - startup_headroom_bytes) {
        return 0;
    }
    const std::uint64_t pledged = kv_reserve_bytes + startup_headroom_bytes;
    const std::uint64_t max_fit =
        free_after_weights_bytes > pledged ? free_after_weights_bytes - pledged : 0;
    std::uint64_t margin = std::numeric_limits<std::uint64_t>::max();
    if (window <= std::numeric_limits<std::uint64_t>::max() /
                      kExpertBudgetRuntimeMarginWindows) {
        margin = window * kExpertBudgetRuntimeMarginWindows;
    }
    const std::uint64_t budget = max_fit > margin ? max_fit - margin : max_fit;
    return budget / kExpertBudgetMib * kExpertBudgetMib;
}

// The family-default decision. `runtime_capped` means the ask is resolved inside
// attach_expert_cache() from the measured free device count, the settled KV reservation and the
// startup headroom; `budget_bytes` is then the value the attach path writes and prices. A static
// (all-resident) decision carries its budget here directly.
struct ExpertBudgetDefault {
    bool derive = false;
    bool runtime_capped = false;
    std::uint64_t budget_bytes = 0;
    std::uint64_t expert_bytes = 0;
    std::uint64_t window_bytes = 0;
    std::uint64_t device_total_bytes = 0;
    std::uint64_t slot_bytes = 0;
    std::uint32_t experts_per_bank = 0;
    std::uint64_t banks = 0;
};

} // namespace ninfer::runtime
