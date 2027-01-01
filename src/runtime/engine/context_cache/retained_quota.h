#pragma once

// task-95 (round 17): bounded retained-cache quota with LRU eviction.
//
// Live v1.4.8 long agent sessions kept one SharedPrefix/continuation checkpoint per finished
// request plus private owner points for the whole process: shared_ and finished owners_ had no
// size/count cap and were only released by reclaim pressure or release_all() (WDDM/QSA drops).
// Four 88K requests accumulated ~2.25 GiB of retained checkpoint device/host residency, pushing
// cudaMemGetInfo free to 0. This header is the pure selection policy used by ResourceManager: the
// newest entry is protected unless it alone exceeds the budget (then it is dropped too, so a
// single giant checkpoint cannot defeat the cap), and only entries whose caller-side reference
// count is 1 (no owner/waiting/lease protection) are passed as evictable.

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::context_cache {

struct RetainedQuotaEntry {
    std::uint64_t id             = 0; // caller-local identifier (index in its item table)
    std::uint64_t bytes          = 0; // per-entry retained footprint (state + KV + host + spilled)
    std::uint64_t last_touch_ms  = 0; // LRU primary key (engine monotonic ms, or 0 when unused)
    std::uint64_t ordinal        = 0; // stable tie-break / creation order
    bool          evictable      = true; // false: referenced by waiting/lease/other holder
};

struct RetainedQuotaPlan {
    std::vector<std::uint64_t> evict_ids;
    std::uint64_t total_bytes          = 0;
    std::uint64_t remaining_bytes      = 0;
    bool          newest_over_budget   = false;
};

// budget_bytes == 0 disables the quota (legacy unlimited retention). `newest_id` is the entry
// just published (or UINT64_MAX when the caller has none, e.g. finish()); it is evicted only when
// it alone exceeds the budget. Protected entries still count toward the total; if they alone keep
// the total over budget the plan returns the evictable victims it can and leaves the rest, which
// the caller logs.
[[nodiscard]] inline RetainedQuotaPlan plan_retained_quota(
    std::span<const RetainedQuotaEntry> entries, std::uint64_t budget_bytes,
    std::uint64_t newest_id = ~std::uint64_t{0}) {
    RetainedQuotaPlan plan;
    for (const auto& entry : entries) {
        plan.total_bytes += entry.bytes;
    }
    plan.remaining_bytes = plan.total_bytes;
    if (budget_bytes == 0 || entries.empty() || plan.total_bytes <= budget_bytes) {
        return plan;
    }
    std::vector<const RetainedQuotaEntry*> candidates;
    candidates.reserve(entries.size());
    const RetainedQuotaEntry* newest = nullptr;
    for (const auto& entry : entries) {
        if (entry.id == newest_id) { newest = &entry; }
        if (entry.id != newest_id && entry.evictable) { candidates.push_back(&entry); }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const RetainedQuotaEntry* a, const RetainedQuotaEntry* b) {
                  if (a->last_touch_ms != b->last_touch_ms) {
                      return a->last_touch_ms < b->last_touch_ms;
                  }
                  if (a->ordinal != b->ordinal) { return a->ordinal < b->ordinal; }
                  return a->id < b->id;
              });
    for (const auto* candidate : candidates) {
        if (plan.remaining_bytes <= budget_bytes) { break; }
        plan.evict_ids.push_back(candidate->id);
        plan.remaining_bytes -= candidate->bytes;
    }
    // A single new checkpoint larger than the whole budget is not retained: otherwise one giant
    // entry would silently defeat the cap. (Protected entries are never touched here.)
    if (plan.remaining_bytes > budget_bytes && newest != nullptr && newest->evictable &&
        newest->bytes > budget_bytes) {
        plan.evict_ids.push_back(newest->id);
        plan.remaining_bytes -= newest->bytes;
        plan.newest_over_budget = true;
    }
    return plan;
}

} // namespace ninfer::runtime::context_cache
