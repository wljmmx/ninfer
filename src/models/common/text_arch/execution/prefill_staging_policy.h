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

// task-84: whether the staging contract still holds back the small-state QSA grow, once the
// round-10/11 arena (232 MiB / 216 MiB observed) is already granted and covers the worst-case
// per-layer staging need (208 MiB in the live scene). Env NINFER_STATE_PROFILE_QSA_STAGING_GUARD:
//   unset / auto       -> kDefaultStateProfileStagingGuard (round 12: ArenaCovered, selected by the
//                         lead GPU A/B; see docs/maintainer/one-state-config-round12.md)
//   1 / on / full      -> Full: always require the staging keep (reserve+arena+margin)
//   0 / off / false    -> Off (option a): no staging keep; device reserve falls back to
//                         wddm_low + device_margin (100) = 950 MiB -> 16384->32768 needs 1324 MiB
//   granted/arena/b/2  -> ArenaCovered (option b): keep only while the granted arena does NOT
//                         cover NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB (default 208);
//                         once covered, staging does not reallocate/check free (need 208<=232),
//                         so the 1-state grow is allowed at free>=1324 MiB.
enum class StateProfileStagingGuard : std::uint8_t { Full = 0, Off = 1, ArenaCovered = 2 };

// Round 12 GPU A/B (STATE_IMAGE_DEVICE_SLOTS=1 + QSA_STREAM_SLOTS=16384 + EXPERT_CACHE_MB=13700,
// live-like free 1549-1568 MiB): Full defers the 1-state grow (keep 1514, need 1888 > free) and the
// geometry stays 16384/32768; ArenaCovered sees arena 216 >= cover 208 -> keep 0, effective reserve
// 950, need 1324 -> grow applies (32768/131072, free_after 1229), cold 59,538-token prefill 3.99k
// and short greedy 129.7 tok/s / 45.7% (identical to Full 130.7 / 4.00k, denied=0). The boundary
// arm (slack 0 -> arena 184/200 < 208) still defers (covers=0, keep 1482, need 1856 > free 1661).
// ArenaCovered therefore keeps the staging protection when the arena cannot cover the worst layer
// and lets the C1/C2-equivalent 1-state profile apply once the round-10 arena already covers it.
inline constexpr StateProfileStagingGuard kDefaultStateProfileStagingGuard =
    StateProfileStagingGuard::ArenaCovered;

[[nodiscard]] inline constexpr const char* state_profile_staging_guard_name(
    StateProfileStagingGuard mode) noexcept {
    switch (mode) {
    case StateProfileStagingGuard::Off: return "off";
    case StateProfileStagingGuard::ArenaCovered: return "arena-covered";
    default: break;
    }
    return "full";
}

[[nodiscard]] inline constexpr bool staging_text_equals(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

[[nodiscard]] inline constexpr StateProfileStagingGuard parse_state_profile_staging_guard(
    const char* value) noexcept {
    if (value == nullptr || *value == '\0' || staging_text_equals(value, "auto")) {
        return kDefaultStateProfileStagingGuard;
    }
    if (staging_text_equals(value, "1") || staging_text_equals(value, "on") ||
        staging_text_equals(value, "full")) {
        return StateProfileStagingGuard::Full;
    }
    if (staging_text_equals(value, "0") || staging_text_equals(value, "off") ||
        staging_text_equals(value, "false")) {
        return StateProfileStagingGuard::Off;
    }
    if (staging_text_equals(value, "granted") || staging_text_equals(value, "arena") ||
        staging_text_equals(value, "b") || staging_text_equals(value, "2")) {
        return StateProfileStagingGuard::ArenaCovered;
    }
    return kDefaultStateProfileStagingGuard;
}

// The sticky-refused state (cudaMalloc/table failure) never counts as covered, so option b keeps
// protecting the grow until staging is healthy again. cover_mib == 0 means any granted arena.
[[nodiscard]] inline constexpr bool state_profile_staging_arena_covers(
    std::uint64_t observed_arena_mib, std::uint64_t cover_mib, bool sticky_refused) noexcept {
    if (sticky_refused) return false;
    if (cover_mib == 0) return observed_arena_mib > 0;
    return observed_arena_mib >= cover_mib;
}

[[nodiscard]] inline constexpr bool state_profile_staging_keep_applies(
    StateProfileStagingGuard mode, bool arena_covers) noexcept {
    switch (mode) {
    case StateProfileStagingGuard::Off: return false;
    case StateProfileStagingGuard::ArenaCovered: return !arena_covers;
    default: break;
    }
    return true;
}

} // namespace ninfer::prefill_staging
