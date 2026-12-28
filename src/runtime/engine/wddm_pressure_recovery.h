#pragma once

// Host-only state machine for the runtime WDDM governor's pre-pressure baseline and post-pressure
// restoration. EngineCore owns the device side (idle contracts, resize calls); this type owns only
// the policy so the save/restore/recovery transitions are testable without a GPU.
//
// Lifecycle:
//   Idle --pressure entry--> Pressured (baseline saved once)
//   Pressured --release--> Recovering (restore plan derived from a live snapshot)
//   Recovering --every restore action in place--> Idle (baseline forgotten)
// A pressure re-entry while Recovering keeps the original baseline and cancels only the in-flight
// recovery step, so a later release still restores the true pre-pressure configuration.

#include <cstdint>

namespace ninfer::runtime {

struct WddmPressureSnapshot {
    std::uint64_t pool_bytes = 0;
    bool qsa_enabled = false;
    std::int32_t qsa_slots = 0;
    std::uint64_t qsa_window_blocks = 0;
    bool static_seats = false;
    bool graphs_released = false;
    bool graph_recapture_disabled = false;
};

enum class WddmPressurePhase : std::uint8_t { Idle, Pressured, Recovering };

// The device-slot relief target for a WDDM pressure step. `construction_target` is derived from
// the construction QSA capacity (and the recipe's stable floor); it is never applied as "halve
// whatever the observed baseline happens to be", because an alias/state-slot trade may already
// have lowered that baseline (e.g. 28332 against construction 49152: 24576, not 14166). An
// observed baseline already at or below the construction target is left alone.
[[nodiscard]] constexpr std::int32_t
wddm_pressure_qsa_slots_target(std::int32_t construction_target,
                              std::int32_t observed_slots) noexcept {
    if (construction_target <= 0) { return observed_slots; }
    if (observed_slots <= 0) { return construction_target; }
    return construction_target < observed_slots ? construction_target : observed_slots;
}

// task-87: WDDM pressure target from both the construction and the observed-residency targets.
// A state-profile small-state baseline (observed 32768 against construction 16384) is already
// the C1/C2-equivalent geometry: its observed target is 16384, so the pressure step lands at
// 16384 instead of over-shrinking to the construction target alone (8192 = 1/4 of the baseline).
// The observed baseline is never exceeded (28332/49152 keeps 24576).
[[nodiscard]] constexpr std::int32_t
wddm_pressure_qsa_slots_target_for(std::int32_t construction_target,
                                   std::int32_t observed_target,
                                   std::int32_t observed_slots) noexcept {
    const std::int32_t target =
        construction_target > observed_target ? construction_target : observed_target;
    return wddm_pressure_qsa_slots_target(target, observed_slots);
}

// What EngineCore must still put back. A step with `empty() == false` is executed at the worker's
// next idle contract; the state machine itself performs no device work.
struct WddmRestorePlan {
    bool restore_pool = false;
    std::uint64_t pool_bytes = 0;
    bool restore_qsa = false;
    std::int32_t qsa_slots = 0;
    std::uint64_t qsa_window_blocks = 0;
    // Whole-step graphs were released during pressure (or the governor's one-way fallback left
    // them released): ask the program to recapture them under the restored geometry.
    bool recapture_graphs = false;
    // The program still carries the old one-way recapture refusal. Recovery must clear/avoid it
    // (graph-recovery owns that flag); this is reported so a stuck state is visible rather than
    // silently ending recovery with decode eager forever.
    bool reenable_graph_recapture = false;
    // Diagnostic only: the baseline used static host seats but the current pool geometry fell back
    // to the dynamic host tier. The grow path itself replans the static seats; this tells the
    // caller that the replan did not succeed and the reason must be logged.
    bool static_seats_missing = false;

    [[nodiscard]] bool empty() const noexcept {
        return !restore_pool && !restore_qsa && !recapture_graphs && !reenable_graph_recapture;
    }
};

class WddmPressureRecovery {
public:
    [[nodiscard]] bool pressured() const noexcept {
        return phase_ == WddmPressurePhase::Pressured;
    }
    [[nodiscard]] bool recovery_pending() const noexcept {
        return phase_ == WddmPressurePhase::Recovering;
    }
    [[nodiscard]] bool has_baseline() const noexcept { return baseline_valid_; }
    [[nodiscard]] const WddmPressureSnapshot& baseline() const noexcept { return baseline_; }

    // Pressure entry. The baseline is saved exactly once: a pressure re-entry before an
    // unresolved recovery completes must not replace it with the already-shrunk geometry.
    // Returns true only when this call captured a new baseline.
    bool on_pressure_enter(const WddmPressureSnapshot& now) noexcept {
        phase_ = WddmPressurePhase::Pressured;
        if (baseline_valid_) { return false; }
        baseline_ = now;
        baseline_valid_ = true;
        return true;
    }

    // Pressure release. Starts recovery only when a baseline exists.
    bool on_pressure_release() noexcept {
        if (!baseline_valid_) {
            phase_ = WddmPressurePhase::Idle;
            return false;
        }
        phase_ = WddmPressurePhase::Recovering;
        return true;
    }

    // A live mode change narrowed the host-tier window ceiling. The restored window may not
    // exceed the current policy cap; keep the saved target in sync so the state machine can
    // converge (this is still a derived observation, never a new literal).
    void clamp_qsa_window(std::uint64_t cap) noexcept {
        if (!baseline_valid_ || cap == 0 || !baseline_.qsa_enabled) { return; }
        if (baseline_.qsa_window_blocks > cap) { baseline_.qsa_window_blocks = cap; }
    }

    // The restore actions still required from a live snapshot. Empty while pressured (safety
    // actions own the geometry then) or when no recovery is pending.
    [[nodiscard]] WddmRestorePlan
    plan_restore(const WddmPressureSnapshot& now) const noexcept {
        WddmRestorePlan plan;
        if (phase_ != WddmPressurePhase::Recovering || !baseline_valid_) { return plan; }
        if (baseline_.pool_bytes != 0 && now.pool_bytes != baseline_.pool_bytes) {
            plan.restore_pool = true;
            plan.pool_bytes = baseline_.pool_bytes;
        }
        if (baseline_.qsa_enabled && now.qsa_enabled &&
            (now.qsa_slots != baseline_.qsa_slots ||
             now.qsa_window_blocks != baseline_.qsa_window_blocks)) {
            plan.restore_qsa = true;
            plan.qsa_slots = baseline_.qsa_slots;
            plan.qsa_window_blocks = baseline_.qsa_window_blocks;
        }
        plan.reenable_graph_recapture = now.graph_recapture_disabled;
        plan.recapture_graphs = now.graphs_released;
        plan.static_seats_missing = baseline_.static_seats && !now.static_seats;
        return plan;
    }

    // Forget the baseline when every requested action is in place. Returns false and keeps
    // recovery pending while anything (pool, QSA, graph recapture, recapture flag) is unsettled.
    bool finish_restore(const WddmPressureSnapshot& now) noexcept {
        if (phase_ != WddmPressurePhase::Recovering) { return false; }
        if (!plan_restore(now).empty()) { return false; }
        reset();
        return true;
    }

    void reset() noexcept {
        baseline_ = WddmPressureSnapshot{};
        baseline_valid_ = false;
        phase_ = WddmPressurePhase::Idle;
    }

private:
    WddmPressureSnapshot baseline_{};
    WddmPressurePhase phase_ = WddmPressurePhase::Idle;
    bool baseline_valid_ = false;
};

} // namespace ninfer::runtime
