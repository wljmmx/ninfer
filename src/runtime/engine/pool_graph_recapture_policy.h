#pragma once

// Generic deferred pool-graph recapture retry policy (host-testable; no Device/CUDA calls).
//
// A whole-step decode graph recapture can fail transiently (QSA host-tier flush refused, no
// reservable StateImage capture slot, a busy/idle race, host allocation pressure). Those cases
// keep the deferred pending bit and retry later at the idle point with a 5 s backoff.
//
// A permanent skip ("eager until restart", e.g. the static host-leg partition is unavailable
// after a pool resize or prepare_graphs() declined to capture any family) sets Program's
// one-way decode_graph_recapture_disabled flag. The deferred retry must then stop instead of
// re-running resize_expert_pool_checked() every 5 s forever: clear the pending bit and the
// retry time, log once, and let the state-profile QSA resize gate see that capturing is no
// longer in progress.

#include <cstdint>

namespace ninfer::runtime::pool_graph_recapture {

inline constexpr std::uint64_t kRetryBackoffMs = 5000;

// A deferred pending retry is only useful while whole-step decode graphs are released and the
// Program has not permanently disabled recapture ("eager until restart").
[[nodiscard]] constexpr bool should_schedule_pending(bool graphs_released,
                                                     bool recapture_disabled) noexcept {
    return graphs_released && !recapture_disabled;
}

// Outcome of one deferred idle recapture attempt (or of observing the Program state after one).
struct RetryDecision {
    bool pending = false;
    std::uint64_t retry_at_ms = 0;
    bool completed = false;                     // graphs are back (released == false)
    bool stopped_permanently_disabled = false;  // permanent skip: stop retrying
};

// Pure state transition after a deferred idle recapture attempt:
//  - graphs released == false: clear pending, log "completed";
//  - graphs still released && recapture permanently disabled: clear pending/retry time and log
//    "stopped: ... permanently disabled (eager until restart)" once; no 5 s retry;
//  - otherwise: keep pending and schedule the next retry at now + backoff.
[[nodiscard]] constexpr RetryDecision after_attempt(
    bool graphs_released, bool recapture_disabled, std::uint64_t now_ms,
    std::uint64_t backoff_ms = kRetryBackoffMs) noexcept {
    RetryDecision out;
    if (!graphs_released) {
        out.completed = true;
        return out;
    }
    if (recapture_disabled) {
        out.stopped_permanently_disabled = true;
        return out;
    }
    out.pending = true;
    out.retry_at_ms = now_ms + backoff_ms;
    return out;
}

// QSA state-profile resize gate: capturing is in progress while a deferred pool-graph recapture
// is pending, a deferred vision recapture is pending, or a capture decision is still recorded.
// Clearing the pending bit after a permanent skip lets small-band QSA growth proceed again.
[[nodiscard]] constexpr bool qsa_state_profile_capturing(bool pool_graph_recapture_pending,
                                                         bool vision_recapture_pending,
                                                         bool any_capture_decision) noexcept {
    return pool_graph_recapture_pending || vision_recapture_pending || any_capture_decision;
}

} // namespace ninfer::runtime::pool_graph_recapture
