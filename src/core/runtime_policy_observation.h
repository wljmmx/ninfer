#pragma once

// Process-wide observation channels for the Strata R1/R2 heat-policy layer and the prefill host
// staging path. They mirror expert_profile_policy.h's `expert_profile_selection()` pattern: the
// producers (ModelInstance's idle state machine, ExpertStream's staging copy) are deep inside the
// runtime and the consumer (/control/state in serve/control.cpp) has no reference to them. Keeping
// the observables in one small header avoids threading new getters through Engine/ModelInstance and
// avoids touching the hot paths: producers update at an idle boundary or once per staged layer.
//
// These are diagnostic state only. Nothing in a placement or copy decision reads them.

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

namespace ninfer {

// ---- Strata R1/R2 heat policy ---------------------------------------------------------------
struct StrataHeatObservation {
    // Runtime state (written by ModelInstance when the adaptive state machine runs).
    std::uint64_t round = 0;
    std::uint64_t heat_cells = 0;
    double heat_total = 0.0;
    std::uint64_t candidates = 0;
    std::uint64_t victims = 0;
    std::uint64_t swaps_total = 0;
    std::uint64_t swaps_last = 0;
    std::uint64_t swap_budget_last = 0;
    std::uint64_t deferred = 0;
    std::uint64_t cooldown_protected = 0;
    bool saturated = false;
    // Current dynamic StateImage lanes used for the swap budget (the controller's live state
    // count), the running-request peak seen in the window, and where the lane value came from.
    std::uint32_t state_lanes = 0;
    std::uint32_t running_peak = 0;
    std::uint32_t prefetch_lanes = 0;
    std::string lanes_source;
    std::uint64_t prompt_samples = 0;
    std::uint64_t prompt_layers = 0;
    std::uint64_t prompt_applied = 0;
    // Existing infrastructure reused by the promotion path (sampled at the same idle boundary).
    std::uint64_t prefetch_region_slots_per_bank = 0;
    std::uint64_t prefetch_routes = 0;
    std::uint64_t prefetch_hits = 0;
    double prefetch_hit_rate = -1.0;
    bool pred_ring_armed = false;
    std::uint32_t ring_slots = 0;
    std::uint32_t ring_depth = 0;
    double upload_pool_mib = 0.0;
    std::uint64_t uploads = 0;
    std::uint64_t fill_ahead_outstanding = 0;
    bool async_upload = false;
    bool fallback = false;
    std::string fallback_reason;
    std::string last_action = "idle";
    std::uint64_t last_action_ms = 0;
    double last_round_ms = 0.0;
    bool applied_this_window = false;
};

namespace runtime_observation_detail {
inline std::mutex& strata_mutex() {
    static std::mutex value;
    return value;
}
inline StrataHeatObservation& strata_state() {
    static StrataHeatObservation value;
    return value;
}
} // namespace runtime_observation_detail

inline StrataHeatObservation strata_heat_observation() {
    std::lock_guard<std::mutex> guard(runtime_observation_detail::strata_mutex());
    return runtime_observation_detail::strata_state();
}

inline void mutate_strata_heat_observation(
    const std::function<void(StrataHeatObservation&)>& mutate) {
    std::lock_guard<std::mutex> guard(runtime_observation_detail::strata_mutex());
    mutate(runtime_observation_detail::strata_state());
}

inline void reset_strata_heat_observation() {
    std::lock_guard<std::mutex> guard(runtime_observation_detail::strata_mutex());
    runtime_observation_detail::strata_state() = StrataHeatObservation{};
}

// ---- Prefill host staging -------------------------------------------------------------------
struct PrefillStageObservation {
    std::string env_mode = "off"; // resolved NINFER_PREFILL_HOST_STAGE: off | on | auto
    std::string status = "disabled"; // disabled | active | refused | budget-denied
    std::string reason;
    bool enabled = false;
    std::uint64_t arena_bytes = 0;
    std::uint64_t peak_arena_bytes = 0;
    std::uint64_t staged_bytes_total = 0;
    std::uint64_t staged_experts_total = 0;
    std::uint64_t layers = 0;
    std::uint64_t copies = 0;
    std::uint64_t refused = 0;
    std::uint64_t budget_denied = 0;
    std::uint64_t last_bytes = 0;
    std::uint64_t last_experts = 0;
    std::uint64_t budget_bytes = 0; // process-wide cap across threads (0 = unbounded)
    std::uint64_t reserve_mib = 0;  // free-VRAM floor checked before the arena is allocated
};

namespace runtime_observation_detail {
inline std::mutex& stage_mutex() {
    static std::mutex value;
    return value;
}
inline PrefillStageObservation& stage_state() {
    static PrefillStageObservation value;
    return value;
}
} // namespace runtime_observation_detail

inline PrefillStageObservation prefill_stage_observation() {
    std::lock_guard<std::mutex> guard(runtime_observation_detail::stage_mutex());
    return runtime_observation_detail::stage_state();
}

inline void mutate_prefill_stage_observation(
    const std::function<void(PrefillStageObservation&)>& mutate) {
    std::lock_guard<std::mutex> guard(runtime_observation_detail::stage_mutex());
    mutate(runtime_observation_detail::stage_state());
}

} // namespace ninfer
