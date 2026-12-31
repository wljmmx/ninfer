// Regression (task-20): a repeated cached request answered HTTP 500 "KV address space is not
// reservable for activation"; and the first fix attempt, which wrote the implied backend
// coverage into the carried record during complete_binding(), made the FIRST restored request
// fail with "KV checkpoint requirement exceeds committed frontier".
//
// Repro chain, all numbers from the 658-token/64-output run (RTX 4090, q4native, 262K/C8, MTP k7,
// LMCache attached):
//   * request 1 restored a 652-token LMCache record. That record carries text KV + state only
//     (no backend) and is stored with backend_frontier == 0. Req#1 bound it, attached a fresh
//     draft (backend) address on the history and filled it up to 721 tokens. The carried record
//     kept backend_frontier == 0.
//   * req#1 finished at 721 and published a Continuation checkpoint (backend_frontier 720).
//   * req#2 (same prompt) selected the 652-token record and retired the Continuation. Releasing
//     it ran refresh_history_requirements(), which aggregated backend coverage from the stored
//     0, truncated the backend address from 720 to 0, and prepare_activation() then refused the
//     binding's activation frontier 651 > committed frontier 0.
//
// Two constraints the fix must satisfy together:
//   (a) during req#1's complete_binding() the freshly attached backend address is at committed
//       frontier 0; registering frontier - 1 (651) there throws "KV checkpoint requirement exceeds
//       committed frontier" in set_checkpoint_requirement(). The computed requirement is clamped
//       to the address's committed frontier, so 651 -> 0 while nothing is committed yet, and the
//       carried record itself is NOT rewritten early.
//   (b) at req#2's release of the Continuation the backend address is committed at 720, so the
//       surviving 652-token record must aggregate to 651 (not the stale 0) and the trim must cut
//       720 -> 651, which equals the binding's activation frontier 651.
//
// The rules are pure, so this pins the arithmetic without a Device.

#include "models/common/text_arch/program/storage/checkpoint_backend_requirement.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using ninfer::models::text_arch::detail::applied_checkpoint_backend_requirement;
using ninfer::models::text_arch::detail::checkpoint_backend_requirement;
using ninfer::models::text_arch::detail::clamp_checkpoint_backend_requirement;
using ninfer::models::text_arch::detail::reclaim_backend_frontier;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

struct Record {
    std::uint32_t frontier;
    std::uint32_t stored_backend_frontier;
};

std::uint32_t aggregate(bool mtp, const std::vector<Record>& records) {
    std::uint32_t backend = 0;
    for (const auto& record : records) {
        const auto required = checkpoint_backend_requirement(mtp, record.frontier,
                                                             record.stored_backend_frontier);
        backend = std::max(backend, required);
    }
    return backend;
}

// What refresh_history_requirements() does with the backend address when `trim` is allowed.
std::uint32_t refresh(bool mtp, const std::vector<Record>& records, std::uint32_t committed,
                      std::uint32_t* trimmed_to) {
    const std::uint32_t required = aggregate(mtp, records);
    const std::uint32_t applied  = clamp_checkpoint_backend_requirement(required, committed);
    *trimmed_to = 0;
    if (applied != 0 && applied < committed) { *trimmed_to = applied; }
    return applied;
}

} // namespace

int main() {
    // Normal MTP records: the stored value already is frontier - 1 (capture 658 -> 657,
    // finish continuation 721 -> 720), so the helper must not change them.
    expect(checkpoint_backend_requirement(true, 658, 657) == 657,
           "mtp capture keeps its stored 657");
    expect(checkpoint_backend_requirement(true, 721, 720) == 720,
           "mtp continuation keeps its stored 720");
    // Imported record whose history gained a backend: stored 0 means "unknown", the binding
    // will ask for frontier - 1.
    expect(checkpoint_backend_requirement(true, 652, 0) == 651,
           "mtp record with stale 0 requires frontier - 1");
    expect(checkpoint_backend_requirement(true, 1, 0) == 0,
           "mtp frontier 1 requires nothing");
    expect(checkpoint_backend_requirement(true, 0, 0) == 0,
           "mtp root record requires nothing");
    // Non-MTP backends (DFlash) bind exactly the stored value; the helper is a no-op there.
    expect(checkpoint_backend_requirement(false, 652, 0) == 0,
           "non-mtp stale 0 stays 0");
    expect(checkpoint_backend_requirement(false, 652, 40) == 40,
           "non-mtp keeps its stored value");

    // ---- (a) req#1: fresh restore -> backend attached by this binding, committed still 0 ----
    // Only the carried clone LongAnchor(652, stored 0) exists at complete_binding().
    const std::vector<Record> after_attach{{652, 0}};
    expect(applied_checkpoint_backend_requirement(true, 652, 0, 0) == 0,
           "freshly attached backend: requirement clamps to committed 0");
    std::uint32_t trimmed = 0xFFFFFFFFU;
    std::uint32_t applied = refresh(true, after_attach, /*committed=*/0, &trimmed);
    expect(applied == 0, "req#1 registers requirement 0, never 651 above committed 0");
    expect(applied <= 0, "req#1 set_checkpoint_requirement cannot exceed committed frontier");
    expect(trimmed == 0, "req#1 does not trim (nothing committed below the requirement)");
    // Mid-prefill partial coverage: still never above what the address committed.
    expect(applied_checkpoint_backend_requirement(true, 652, 0, 300) == 300,
           "partial commit clamps the requirement to 300");
    applied = refresh(true, after_attach, /*committed=*/300, &trimmed);
    expect(applied == 300, "partial commit registers 300");
    expect(trimmed == 0, "partial commit trims nothing below the requirement");

    // ---- (b) req#2: Continuation retired, backend committed at 720, only LongAnchor(652) left ----
    // The carried record's stored value is still 0 (we do not rewrite it early); the aggregate
    // derives 651 from its frontier.
    const std::uint32_t committed_at_release = 720;
    applied = refresh(true, after_attach, committed_at_release, &trimmed);
    expect(applied == 651, "req#2 keeps the surviving record's draft coverage (651)");
    expect(trimmed == 651, "req#2 trims the backend address from 720 to 651, not 0");
    // The borrowed binding's activation frontier is reuse_frontier - 1 = 651; prepare_activation
    // accepts activation_frontier <= committed_frontier.
    const std::uint32_t reuse_frontier       = 652;
    const std::uint32_t activation_frontier  = reuse_frontier - 1U;
    const std::uint32_t committed_after_trim = trimmed;
    expect(activation_frontier <= committed_after_trim,
           "backend activation frontier fits the trimmed committed frontier");
    // What the old code did: truncated to 0 and failed the same comparison.
    expect(!(activation_frontier <= 0U), "old truncation to 0 was not reservable");
    // What the first fix attempt did: wrote 651 into the record while committed was 0.
    expect(applied_checkpoint_backend_requirement(true, 652, 0, 0) == 0 &&
               !(651U <= 0U),
           "first fix attempt's premature 651 exceeded committed 0");

    // A capture at 658 (stored 657) must not lower the aggregate either.
    const std::vector<Record> with_capture{{652, 0}, {658, 657}};
    expect(aggregate(true, with_capture) == 657, "capture keeps its 657 coverage");
    applied = refresh(true, with_capture, committed_at_release, &trimmed);
    expect(applied == 657 && trimmed == 657, "capture keeps trim at 657");
    // A zero aggregate is not a truncation target: with no surviving record nothing is protected,
    // but the guard must not read that as "the backend address holds zero pages".
    expect(aggregate(true, {}) == 0, "empty history aggregate is zero");
    applied = refresh(true, {}, committed_at_release, &trimmed);
    expect(applied == 0 && trimmed == 0, "empty history does not trim the backend address to 0");
    // One surviving record whose committed value is already equal: no trim, requirement 651.
    applied = refresh(true, after_attach, /*committed=*/651, &trimmed);
    expect(applied == 651 && trimmed == 0, "committed 651 needs no trim");

    // ---- task-40: reclaim quote accounting for an imported record (stored backend_frontier 0) ----
    // reclaim.cpp feeds reclaim_backend_frontier() into kv_pages_for_frontier() (paged KV page =
    // 64 tokens) for the backend owner map, the retained-suffix calculation and the demotion
    // holder revalidation. An imported record (frontier 652, stored 0, history has a backend
    // address attached by the first binding) covers frontier - 1 = 651 under MTP: 11 pages
    // instead of the raw stored 0 (0 pages).
    const auto pages_for = [](std::uint32_t frontier) -> std::uint32_t {
        return frontier == 0 ? 0U : 1U + (frontier - 1U) / 64U;
    };
    const std::uint32_t imported_effective = reclaim_backend_frontier(true, 652, 0);
    expect(imported_effective == 651, "reclaim: imported record covers frontier - 1 (651)");
    expect(pages_for(imported_effective) == 11, "reclaim: imported backend coverage is 11 pages");
    expect(pages_for(0) == 0, "reclaim: raw stored 0 covers no pages (the old under-quote)");
    expect(imported_effective > 0 && pages_for(imported_effective) > pages_for(0),
           "reclaim: imported record is a backend holder of a non-empty interval");
    // Retained suffix: a surviving imported record retains 651 (11 pages). Releasing a later
    // normal record (frontier 721, stored 720 -> 12 pages) may credit only the 1 page beyond the
    // retained imported suffix; the raw 0 would over-credit all 12 pages.
    const std::uint32_t surviving_imported_retained = reclaim_backend_frontier(true, 652, 0);
    expect(surviving_imported_retained == 651,
           "reclaim: surviving imported record retains 651");
    expect(pages_for(720) == 12, "reclaim: 721-token record covers 12 backend pages");
    expect(pages_for(720) - pages_for(surviving_imported_retained) == 1,
           "reclaim: release credits only the page beyond the retained imported suffix");
    expect(pages_for(720) - pages_for(0) == 12,
           "reclaim: raw retained 0 would over-credit all 12 pages");
    // Normal MTP records (stored already frontier - 1), non-MTP records and frontier 0 are
    // unchanged by the reclaim view; a stored value above frontier - 1 is never lowered.
    expect(reclaim_backend_frontier(true, 658, 657) == 657, "reclaim: normal record unchanged");
    expect(reclaim_backend_frontier(true, 721, 720) == 720, "reclaim: continuation unchanged");
    expect(reclaim_backend_frontier(false, 652, 0) == 0, "reclaim: non-MTP stale 0 stays 0");
    expect(reclaim_backend_frontier(false, 652, 40) == 40, "reclaim: non-MTP stored unchanged");
    expect(reclaim_backend_frontier(true, 0, 0) == 0, "reclaim: root record stays 0");
    expect(reclaim_backend_frontier(true, 652, 700) == 700,
           "reclaim: stored coverage above frontier - 1 is kept");
    expect(reclaim_backend_frontier(true, 1, 0) == 0, "reclaim: frontier 1 covers no backend pages");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::fprintf(stdout, "checkpoint_backend_requirement: ALL PASS\n");
    return 0;
}
