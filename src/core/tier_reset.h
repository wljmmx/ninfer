#pragma once

// Tier reset -- "repeatable requests with the adaptive tier on".
//
// Port mapping of Strata v0.2.49:
//   * b08e6074c  qwen4 serve: repeatable requests with the adaptive tier on
//       (engine/include/strata/core/q4_tier_reset.hpp + generate.cpp resume == 0 block)
//   * f4fdadaa3  q4 tier reset hardening: slot guard before every refill, per-slot source fetch
//       (a bounded staging ring must not wrap over a source pointer held across the loop), and
//       rebase to a fresh first-request snapshot when a source slot has become invalid.
//
// The adaptive tier changes the VRAM residency between requests (hot-set re-seat, swaps, layer
// window moves), so every request after the first runs its tokens on a different set of experts
// and the greedy text drifts. Taking the residency table the first request saw as a snapshot and
// putting it back before a new request starts (the request boundary, Strata's resume == 0) makes
// every request repeat the first one's answer.
//
// This header is the pure policy core (no CUDA, no Device, no engine state): the plan, the
// per-slot refill stepper and the rebase decision. The runtime half lives in
// ExpertCache::snapshot_seat_state / reset_seat_state and is driven from
// ExpertStream::note_request_begin() at the request boundary. Default OFF: nothing here runs
// unless NINFER_TIER_RESET is truthy (see resolve_tier_reset_policy), so the default
// performance path is untouched.
//
// NInfer has no q4_lite tier / q4native xcache split: the table is the pool's per-bank seat map
// (bank, expert) -> slot, with -1 / kAbsentSlot meaning "no seat". The upstream q4_tier_reset
// plan is the same walk flattened over (layer, expert); `bank` is this repository's layer (a
// split layer is three banks) and `n_expert` the bank's expert count.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace ninfer {

inline constexpr const char* kTierResetEnvName = "NINFER_TIER_RESET";

// Mirrors ExpertCache::Impl::kStagingRing (src/core/expert_cache.cpp): the upload staging ring is
// 32 slots deep and a turn recycles the slot it used 32 picks ago. A refill loop that collected
// source pointers for every fill first and copied afterwards would hold pointers into ring slots
// that the later fetches have already overwritten once more than 32 fills are pending. The
// stepper below therefore fetches ONE source per fill and fills it before the next fetch, and
// stops at the first refused fill (never a half-restored table).
inline constexpr std::size_t kTierResetStagingRing = 32;

// One slot that has to be refilled with the snapshot's expert: the pool slot id and the
// (bank, expert) the first request's residency table placed in it.
struct TierResetFill {
    std::int32_t slot   = -1;
    std::int32_t bank   = 0;
    std::int32_t expert = 0;
};

// The fills that bring the current residency table back to the snapshot: every (bank, expert)
// that was resident in `snap` and is now away from its snapshot slot (evicted, swapped for
// another expert, or its slot taken). False when the current table already equals the snapshot
// (or the shapes cannot be compared), so there is nothing to do.
//
// `cur` / `snap` are flat tables of `banks * n_expert` entries, row-major (bank-major), any
// negative value meaning "no seat". Mirrors strata::core::tier_reset_plan.
[[nodiscard]] inline bool tier_reset_plan(const std::vector<std::int32_t>& cur,
                                          const std::vector<std::int32_t>& snap,
                                          std::int64_t n_expert,
                                          std::vector<TierResetFill>& fills) {
    fills.clear();
    if (cur.size() != snap.size() || snap.empty() || n_expert <= 0) { return false; }
    const std::size_t per_bank = static_cast<std::size_t>(n_expert);
    if (snap.size() % per_bank != 0) { return false; }
    for (std::size_t i = 0; i < snap.size(); ++i) {
        if (snap[i] < 0 || cur[i] == snap[i]) { continue; }
        fills.push_back(TierResetFill{
            snap[i],
            static_cast<std::int32_t>(i / per_bank),
            static_cast<std::int32_t>(i % per_bank),
        });
    }
    return !fills.empty();
}

// The refill target guard of f4fdadaa3 (upstream: slot_mapped() && slot in [kvg.lo, kvg.top)):
// a snapshot slot is only a legal refill destination while it is inside the live (mapped) slot
// range and is not reserved for something else (the prediction region / the fixed ring). A
// slot that fails this is stale - the pool shrank or the slot now belongs to another mechanism -
// and the caller must not write into it.
struct TierResetTarget {
    std::int64_t slot       = -1; // snapshot slot id
    std::int64_t slot_limit = 0;  // exclusive upper bound of live slots (0 = nothing mapped)
    std::int64_t slot_base  = 0;  // inclusive lower bound of this bank's live run (0 for a shared pool)
    bool reserved           = false; // prediction region / ring slot: not a hot seat
};

[[nodiscard]] inline bool tier_reset_target_usable(const TierResetTarget& target) noexcept {
    return target.slot >= 0 && target.slot >= target.slot_base && target.slot < target.slot_limit &&
           !target.reserved;
}

struct TierResetRefillResult {
    std::size_t filled    = 0;     // fills that landed, in order
    bool complete         = false; // every fill landed
    std::size_t failed_at = 0;     // index of the first refused fill (fills.size() when complete)
};

// Per-slot refill (f4fdadaa3 "逐槽取源"): for every fill, in order:
//   valid_slot(fill)            -> is `fill.slot` still a legal target right now?
//   fetch_source(bank, expert)  -> the bytes of the snapshot's expert, or nullptr when the source
//                                  is gone / not stable; called fresh for THIS fill only
//   fill_slot(slot, source)     -> copy into the pool slot; false on refusal
// The source is fetched immediately before the fill that consumes it and is not kept across
// iterations, so a bounded staging ring cannot recycle its slot underneath the loop no matter
// how many fills are pending (see kTierResetStagingRing). The loop stops at the first refusal,
// so the caller never adopts a half-restored table.
template <class ValidSlot, class FetchSource, class FillSlot>
[[nodiscard]] inline TierResetRefillResult tier_reset_refill(const std::vector<TierResetFill>& fills,
                                                              ValidSlot&& valid_slot,
                                                              FetchSource&& fetch_source,
                                                              FillSlot&& fill_slot) {
    TierResetRefillResult out;
    out.failed_at = fills.size();
    for (std::size_t i = 0; i < fills.size(); ++i) {
        const TierResetFill& fill = fills[i];
        if (fill.slot < 0 || !valid_slot(fill)) {
            out.failed_at = i;
            return out;
        }
        const void* source = fetch_source(fill.bank, fill.expert);
        if (source == nullptr) {
            out.failed_at = i;
            return out;
        }
        if (!fill_slot(fill.slot, source)) {
            out.failed_at = i;
            return out;
        }
        out.filled = i + 1;
    }
    out.complete  = true;
    out.failed_at = fills.size();
    return out;
}

// Whether the caller may adopt the first-request table after a refill: only a complete refill
// does. Any refused fill (target unmapped/reserved, source gone, copy refused) means the snapshot
// is stale for the current geometry; the caller keeps the table it has and rebases to a fresh
// snapshot of the state this request actually starts from (upstream: "rebase 首请求快照"), so
// the next request repeats this one.
[[nodiscard]] inline bool tier_reset_adopt_snapshot(const TierResetRefillResult& result) noexcept {
    return result.complete;
}

// NINFER_TIER_RESET parse: unset / empty / "0" / "off" / "false" / "no" (case-insensitive,
// surrounding whitespace ignored) disable; any other non-empty value enables. Same truthiness
// rule as repeatable_env_enabled() in runtime/engine/repeatable_mode.h.
[[nodiscard]] inline bool tier_reset_env_enabled(const char* raw) noexcept {
    if (raw == nullptr) { return false; }
    std::string_view text(raw);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    if (text.empty()) { return false; }
    const auto equals_ci = [&](std::string_view word) {
        if (text.size() != word.size()) { return false; }
        for (std::size_t i = 0; i < text.size(); ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (static_cast<char>(std::tolower(c)) != word[i]) { return false; }
        }
        return true;
    };
    if (equals_ci("off") || equals_ci("false") || equals_ci("no")) { return false; }
    if (text.front() == '0') { return false; }
    return true;
}

// (context, name) -> NUL-terminated value or nullptr. Injectable so the policy can be tested
// without touching the process environment (same shape as RepeatableEnvLookup).
using TierResetEnvLookup = const char* (*)(void* context, const char* name);

namespace tier_reset_detail {

inline const char* read_process_env(void* /*context*/, const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

} // namespace tier_reset_detail

struct TierResetPolicy {
    bool active = false;
    bool requested_by_env = false;
};

// Default OFF: unset / explicit off leaves active=false and nothing in the runtime changes.
[[nodiscard]] inline TierResetPolicy resolve_tier_reset_policy(
    TierResetEnvLookup lookup = nullptr, void* context = nullptr) noexcept {
    const TierResetEnvLookup read = lookup != nullptr ? lookup : &tier_reset_detail::read_process_env;
    TierResetPolicy policy;
    policy.requested_by_env = tier_reset_env_enabled(read(context, kTierResetEnvName));
    policy.active           = policy.requested_by_env;
    return policy;
}

} // namespace ninfer
