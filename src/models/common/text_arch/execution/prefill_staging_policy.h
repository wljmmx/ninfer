#pragma once

// task-77: pure-host policy for the NINFER_PREFILL_HOST_STAGE arena (no CUDA, no I/O).
//
// The arena has a one-time free-VRAM admission check:
//   free_bytes >= capacity + reserve            (reserve default 978 MiB)
// Historically any failure set arena.refused = true for the lifetime of the engine worker
// thread. One transient dip (the first post-idle prefill after WDDM static-seat replan raised
// the per-layer worst case from 200 to 208 MiB) then downgraded every later prefill to the
// host alias (3.68k -> 2.3k tok/s). These helpers keep the decisions pure and testable:
//   * a free-VRAM budget denial is retried after a bounded cooldown;
//   * replacing an arena is admitted only when the process budget (with the caller's own
//     current reservation subtracted) and the free-VRAM floor both allow it;
//   * exact-capacity sizing adds slack so routine worst-case growth does not force a
//     reallocation at a low-free moment, while the default 384 MiB budget is unchanged.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::prefill_staging {

inline constexpr std::uint64_t kDefaultRetryMs = 3000;
inline constexpr std::uint64_t kDefaultSlackMiB = 32;
inline constexpr std::size_t kArenaAlignBytes = std::size_t{8} << 20;

// True when a retry is allowed at now_ms. next_retry_ms == 0 means no cooldown is armed.
[[nodiscard]] inline constexpr bool retry_ready(std::uint64_t now_ms,
                                                std::uint64_t next_retry_ms) noexcept {
    return next_retry_ms == 0 || now_ms >= next_retry_ms;
}

[[nodiscard]] inline constexpr std::uint64_t next_retry_at(std::uint64_t now_ms,
                                                           std::uint64_t retry_ms) noexcept {
    return now_ms + retry_ms;
}

// Denied/refused log throttle: log on the first denial, then at most once per interval_ms.
[[nodiscard]] inline constexpr bool denied_log_due(std::uint64_t now_ms,
                                                   std::uint64_t last_log_ms,
                                                   std::uint64_t interval_ms) noexcept {
    return last_log_ms == 0 || now_ms >= last_log_ms + interval_ms;
}

[[nodiscard]] inline constexpr std::uint64_t saturating_add(std::uint64_t a,
                                                            std::uint64_t b) noexcept {
    return b > std::numeric_limits<std::uint64_t>::max() - a
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

// Slack bytes added to an exact-capacity request: max(fixed MiB, need * percent / 100).
// NINFER_PREFILL_HOST_STAGE_SLACK_MIB defaults to 32 and NINFER_PREFILL_HOST_STAGE_SLACK_PCT
// to 0; either can be raised or set to 0 for an A/B against the old exact sizing.
[[nodiscard]] inline std::size_t slack_bytes(std::size_t need, std::uint64_t slack_mib,
                                             std::uint64_t slack_pct) noexcept {
    const std::uint64_t by_mib =
        slack_mib > (std::numeric_limits<std::uint64_t>::max() >> 20)
            ? std::numeric_limits<std::uint64_t>::max()
            : (slack_mib << 20);
    const std::uint64_t need64 = static_cast<std::uint64_t>(need);
    const std::uint64_t by_pct =
        slack_pct == 0
            ? 0
            : saturating_add((need64 / 100) * slack_pct, ((need64 % 100) * slack_pct) / 100);
    const std::uint64_t chosen = by_mib > by_pct ? by_mib : by_pct;
    if (chosen > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return std::numeric_limits<std::size_t>::max();
    }
    return static_cast<std::size_t>(chosen);
}

// Target device capacity for `need` plus `slack`, rounded up to the 8 MiB allocation step and
// clamped to the process staging budget (0 = unbounded). Returns 0 when need cannot fit the
// budget at all (caller treats that as the sticky process-budget refusal).
[[nodiscard]] inline std::size_t arena_capacity(std::size_t need, std::size_t slack,
                                               std::size_t budget_bytes) noexcept {
    if (need == 0) return 0;
    if (budget_bytes != 0 && need > budget_bytes) return 0;
    constexpr std::uint64_t kAlign = kArenaAlignBytes;
    const std::uint64_t need64 = static_cast<std::uint64_t>(need);
    const std::uint64_t want = saturating_add(need64, static_cast<std::uint64_t>(slack));
    std::uint64_t aligned = 0;
    if (want > std::numeric_limits<std::uint64_t>::max() - (kAlign - 1)) {
        aligned = std::numeric_limits<std::uint64_t>::max() & ~(kAlign - 1);
    } else {
        aligned = (want + kAlign - 1) & ~(kAlign - 1);
    }
    if (budget_bytes != 0 && aligned > static_cast<std::uint64_t>(budget_bytes)) {
        std::uint64_t clamped =
            static_cast<std::uint64_t>(budget_bytes) & ~(kAlign - 1);
        if (clamped < need64) clamped = need64;
        aligned = clamped;
    }
    if (aligned > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return std::numeric_limits<std::size_t>::max();
    }
    return static_cast<std::size_t>(aligned);
}

// Process-wide cap across per-thread arenas. The caller's current arena will be replaced, so
// only other threads' reservations plus the new capacity are charged against the budget. The
// old buffer can stay allocated until the new cudaMalloc succeeds because the admission check
// already counts the new capacity on top of everyone else's (including the old buffer's bytes
// still being live during allocation, which is outside this budget ledger by design).
[[nodiscard]] inline constexpr bool budget_allows_replacement(
    std::size_t used_bytes, std::size_t current_capacity, std::size_t new_capacity,
    std::size_t budget_bytes) noexcept {
    if (budget_bytes == 0) return true;
    const std::size_t own = current_capacity > used_bytes ? used_bytes : current_capacity;
    const std::size_t others = used_bytes - own;
    return others <= budget_bytes && new_capacity <= budget_bytes - others;
}

// Free-VRAM admission: after allocating capacity the reserve floor must still be free.
[[nodiscard]] inline constexpr bool free_allows(std::size_t free_bytes, std::size_t capacity,
                                                std::size_t reserve_bytes) noexcept {
    return capacity <= free_bytes && free_bytes - capacity >= reserve_bytes;
}

// task-83: prefill staging contract kept free after a small-state QSA grow.
//   reserve_mib          staging free-VRAM reserve (default 978)
//   arena_mib            the arena actually granted/observed (232 with the round-10 32 MiB
//                        slack), or the budget cap before the first staging observation
//   budget_cap_mib       process staging cap (default 384; 0 = unbounded) — only clamps the
//                        observed arena, never charged in addition to it
//   workspace_margin_mib first cold prefill chunk workspace margin (default 320)
[[nodiscard]] inline constexpr std::uint64_t prefill_keep_mib(
    std::uint64_t reserve_mib, std::uint64_t arena_mib, std::uint64_t budget_cap_mib,
    std::uint64_t workspace_margin_mib) noexcept {
    std::uint64_t arena = arena_mib;
    // No staging observation yet: fall back to the process budget cap (default 384 MiB).
    if (arena == 0) arena = budget_cap_mib != 0 ? budget_cap_mib : 384ULL;
    if (budget_cap_mib != 0 && arena > budget_cap_mib) arena = budget_cap_mib;
    return reserve_mib + arena + workspace_margin_mib;
}

// task-83: device bytes required before growing QSA stream slots current -> target, mirroring
// state_profile_qsa_headroom(): net slot delta + one old layer (the resize peak) + keep_mib.
// Returns 0 when slots do not grow (window-only growth needs no device headroom).
[[nodiscard]] inline constexpr std::uint64_t qsa_growth_need_device_bytes(
    std::uint64_t current_slots, std::uint64_t target_slots, std::uint64_t unit_bytes,
    std::uint64_t layers, std::uint64_t keep_mib) noexcept {
    if (target_slots <= current_slots || unit_bytes == 0) return 0;
    const std::uint64_t delta = (target_slots - current_slots) * unit_bytes;
    const std::uint64_t old_layer = layers == 0 ? 0 : (current_slots * unit_bytes) / layers;
    const std::uint64_t keep_bytes =
        keep_mib > (std::numeric_limits<std::uint64_t>::max() >> 20)
            ? std::numeric_limits<std::uint64_t>::max()
            : (keep_mib << 20);
    return saturating_add(saturating_add(delta, old_layer), keep_bytes);
}

} // namespace ninfer::prefill_staging
