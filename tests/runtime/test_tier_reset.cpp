// Tier reset policy core (Strata v0.2.49 b08e6074c + f4fdadaa3), without a Device or a process
// environment write. The plan, the guarded per-slot refill stepper and the rebase decision are
// pure; this pins them on host.

#include "core/tier_reset.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {

using ninfer::TierResetFill;
using ninfer::TierResetRefillResult;
using ninfer::TierResetTarget;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

struct FakeEnv {
    const char* name;
    const char* value;
};

const char* fake_lookup(void* context, const char* name) {
    if (name == nullptr) { return nullptr; }
    const auto* env = static_cast<const FakeEnv*>(context);
    if (env == nullptr) { return nullptr; }
    for (; env->name != nullptr; ++env) {
        if (std::string_view(env->name) == name) { return env->value; }
    }
    return nullptr;
}

bool policy_active(const FakeEnv* env) {
    return ninfer::resolve_tier_reset_policy(&fake_lookup, const_cast<FakeEnv*>(env)).active;
}

// Default OFF: unset, empty and explicit off words leave the reset disabled.
void test_env_default_off() {
    const FakeEnv unset[] = {{nullptr, nullptr}};
    check(!policy_active(unset), "unset NINFER_TIER_RESET is off");
    const FakeEnv empty[] = {{"NINFER_TIER_RESET", ""}, {nullptr, nullptr}};
    check(!policy_active(empty), "empty NINFER_TIER_RESET is off");
    const FakeEnv zero[] = {{"NINFER_TIER_RESET", "0"}, {nullptr, nullptr}};
    check(!policy_active(zero), "NINFER_TIER_RESET=0 is off");
    const FakeEnv off_word[] = {{"NINFER_TIER_RESET", "off"}, {nullptr, nullptr}};
    check(!policy_active(off_word), "NINFER_TIER_RESET=off is off");
    const FakeEnv false_word[] = {{"NINFER_TIER_RESET", " FALSE "}, {nullptr, nullptr}};
    check(!policy_active(false_word), "NINFER_TIER_RESET=false is off");
    const FakeEnv one[] = {{"NINFER_TIER_RESET", "1"}, {nullptr, nullptr}};
    check(policy_active(one), "NINFER_TIER_RESET=1 is on");
    const FakeEnv on_word[] = {{"NINFER_TIER_RESET", "on"}, {nullptr, nullptr}};
    check(policy_active(on_word), "NINFER_TIER_RESET=on is on");
}

// Strata tier_reset_plan: every snapshot seat that is away from its snapshot slot.
void test_plan() {
    std::vector<TierResetFill> fills;
    const std::vector<std::int32_t> snap{0, 1, -1, 3};
    {
        // Already equal: nothing to do.
        const std::vector<std::int32_t> cur{0, 1, -1, 3};
        check(!ninfer::tier_reset_plan(cur, snap, 4, fills), "equal tables need no fills");
        check(fills.empty(), "equal tables leave fills empty");
    }
    {
        // Expert 1 was swapped for 2; snapshot slot 3 now holds 5 instead of expert 3.
        const std::vector<std::int32_t> cur{0, 2, -1, 5};
        check(ninfer::tier_reset_plan(cur, snap, 4, fills), "drifted table needs fills");
        check(fills.size() == 2, "two drifted seats produce two fills");
        if (fills.size() == 2) {
            check(fills[0].slot == 1 && fills[0].bank == 0 && fills[0].expert == 1,
                  "first fill names (slot 1, bank 0, expert 1)");
            check(fills[1].slot == 3 && fills[1].bank == 0 && fills[1].expert == 3,
                  "second fill names (slot 3, bank 0, expert 3)");
        }
    }
    {
        // Snapshot absences are never fills: an expert that was not resident is not put back.
        const std::vector<std::int32_t> cur{0, 1, 2, 3};
        check(!ninfer::tier_reset_plan(cur, snap, 4, fills), "snapshot -1 is not a fill");
        check(fills.empty(), "only the snapshot's resident experts are refilled");
    }
    {
        // Two banks flattened: index i -> bank i / n_expert, expert i % n_expert.
        const std::vector<std::int32_t> snap2{7, -1, 9, 10};
        const std::vector<std::int32_t> cur2{7, 1, 2, 3};
        check(ninfer::tier_reset_plan(cur2, snap2, 2, fills), "two-bank drift needs fills");
        check(fills.size() == 2, "two-bank drift produces two fills");
        if (fills.size() == 2) {
            check(fills[0].slot == 9 && fills[0].bank == 1 && fills[0].expert == 0,
                  "bank 1 expert 0 from flat index 2");
            check(fills[1].slot == 10 && fills[1].bank == 1 && fills[1].expert == 1,
                  "bank 1 expert 1 from flat index 3");
        }
    }
    {
        const std::vector<std::int32_t> cur{0};
        check(!ninfer::tier_reset_plan(cur, snap, 4, fills), "size mismatch refuses");
        check(fills.empty(), "size mismatch leaves fills empty");
        check(!ninfer::tier_reset_plan(snap, snap, 0, fills), "zero experts refuses");
        const std::vector<std::int32_t> empty;
        check(!ninfer::tier_reset_plan(empty, empty, 4, fills), "empty snapshot refuses");
        const std::vector<std::int32_t> cur3{0, 1, -1};
        check(!ninfer::tier_reset_plan(cur3, snap, 4, fills), "partial row refuses");
    }
}

// f4fdadaa3 target guard: mapped range + reservation.
void test_target_guard() {
    TierResetTarget target;
    target.slot = 3;
    target.slot_base = 0;
    target.slot_limit = 8;
    target.reserved = false;
    check(ninfer::tier_reset_target_usable(target), "mapped, unreserved slot is usable");
    target.slot = 8;
    check(!ninfer::tier_reset_target_usable(target), "slot at the live limit is refused");
    target.slot = 7;
    check(ninfer::tier_reset_target_usable(target), "last live slot is usable");
    target.slot = -1;
    check(!ninfer::tier_reset_target_usable(target), "absent slot is refused");
    target.slot = 3;
    target.slot_base = 4;
    check(!ninfer::tier_reset_target_usable(target), "slot below the bank's live window is refused");
    target.slot_base = 0;
    target.reserved = true;
    check(!ninfer::tier_reset_target_usable(target), "reserved region/ring slot is refused");
    target.reserved = false;
    target.slot_limit = 0;
    check(!ninfer::tier_reset_target_usable(target), "no mapped slot refuses everything");
}

// f4fdadaa3 per-slot source fetch: the source of fill i is fetched immediately before fill i
// and used at once; with more fills than the 32-slot staging ring a batch-collect loop would
// hold a pointer whose ring slot has already been recycled.
void test_per_slot_source_fetch() {
    constexpr std::size_t kFills = ninfer::kTierResetStagingRing + 8; // 40 > 32
    std::vector<TierResetFill> fills;
    for (std::size_t i = 0; i < kFills; ++i) {
        fills.push_back(TierResetFill{static_cast<std::int32_t>(i), 0, static_cast<std::int32_t>(i)});
    }
    // Simulated staging ring: `ring[r]` holds the byte value last written by the fetch that used
    // ring slot r. A fill asserts the source it was handed still names its own expert.
    std::vector<char> ring(ninfer::kTierResetStagingRing, 0);
    std::vector<int> events;
    std::vector<char> expected_tag;
    std::vector<std::size_t> fills_seen;
    std::size_t fetches = 0;
    const auto result = ninfer::tier_reset_refill(
        fills,
        [&](const TierResetFill& fill) {
            events.push_back(1000 + fill.expert);
            return fill.slot >= 0 && fill.slot < static_cast<std::int32_t>(kFills);
        },
        [&](std::int32_t /*bank*/, std::int32_t expert) -> const void* {
            ++fetches;
            const std::size_t r = static_cast<std::size_t>(expert) % ring.size();
            // The next fetch recycles the ring slot 32 fetches from now; write our own tag now.
            ring[r] = static_cast<char>('A' + (expert % 26));
            events.push_back(2000 + expert);
            return &ring[r];
        },
        [&](std::int32_t slot, const void* source) {
            const char tag = *static_cast<const char*>(source);
            expected_tag.push_back(static_cast<char>('A' + (slot % 26)));
            fills_seen.push_back(static_cast<std::size_t>(slot));
            events.push_back(3000 + slot);
            return tag == expected_tag.back();
        });
    check(result.complete, "40 per-slot fills complete");
    check(result.filled == kFills, "every fill landed");
    check(result.failed_at == kFills, "no fill failed");
    check(fetches == kFills, "exactly one source fetch per fill");
    check(fills_seen.size() == kFills, "one fill call per fill");
    // Order: for each fill, valid(i) then fetch(i) then fill(i), and never a fetch for fill i+1
    // before fill i has been filled (that is what keeps the ring slot alive).
    bool ordered = events.size() == kFills * 3;
    for (std::size_t i = 0; ordered && i < kFills; ++i) {
        ordered = events[i * 3] == 1000 + static_cast<int>(i) &&
                  events[i * 3 + 1] == 2000 + static_cast<int>(i) &&
                  events[i * 3 + 2] == 3000 + static_cast<int>(i);
    }
    check(ordered, "each fill validates, fetches its own source, then fills before the next fetch");
    check(ninfer::tier_reset_adopt_snapshot(result), "a complete refill adopts the snapshot table");
}

// A refused target, a missing source or a refused copy stops the loop; the caller rebases.
void test_refusal_and_rebase() {
    const std::vector<TierResetFill> fills{
        TierResetFill{1, 0, 0}, TierResetFill{2, 0, 1}, TierResetFill{3, 0, 2}};
    {
        // Target 2 is no longer mapped (e.g. the pool shrank): fills 1 landed, fill 2 refused.
        int fills_called = 0;
        const auto r = ninfer::tier_reset_refill(
            fills, [](const TierResetFill& f) { return f.slot != 2; },
            [](std::int32_t, std::int32_t) -> const void* { return reinterpret_cast<const void*>(1); },
            [&](std::int32_t, const void*) { ++fills_called; return true; });
        check(!r.complete, "an unmapped target stops the refill");
        check(r.filled == 1, "only the fills before the refused target landed");
        check(r.failed_at == 1, "the first refused fill is reported");
        check(fills_called == 1, "no fill after the refused target was attempted");
        check(!ninfer::tier_reset_adopt_snapshot(r), "an incomplete refill must not adopt the table");
    }
    {
        // Source gone at fill 1: nullptr from the per-slot fetch.
        int fetches = 0;
        const auto r = ninfer::tier_reset_refill(
            fills, [](const TierResetFill&) { return true; },
            [&](std::int32_t, std::int32_t expert) -> const void* {
                ++fetches;
                return expert == 1 ? nullptr : reinterpret_cast<const void*>(1);
            },
            [](std::int32_t, const void*) { return true; });
        check(!r.complete && r.filled == 1 && r.failed_at == 1, "a missing source fails that fill");
        check(fetches == 2, "the fetch stops at the missing source");
        check(!ninfer::tier_reset_adopt_snapshot(r), "a missing source rebases the snapshot");
    }
    {
        // Copy refused at fill 0.
        const auto r = ninfer::tier_reset_refill(
            fills, [](const TierResetFill&) { return true; },
            [](std::int32_t, std::int32_t) -> const void* { return reinterpret_cast<const void*>(1); },
            [](std::int32_t, const void*) { return false; });
        check(!r.complete && r.filled == 0 && r.failed_at == 0, "a refused copy stops at fill 0");
        check(!ninfer::tier_reset_adopt_snapshot(r), "a refused copy rebases the snapshot");
    }
    {
        // Empty plan: vacuously complete, nothing fetched.
        const std::vector<TierResetFill> none;
        int calls = 0;
        const auto r = ninfer::tier_reset_refill(
            none, [&](const TierResetFill&) { ++calls; return true; },
            [&](std::int32_t, std::int32_t) -> const void* { ++calls; return nullptr; },
            [&](std::int32_t, const void*) { ++calls; return true; });
        check(r.complete && r.filled == 0 && calls == 0, "an empty plan touches nothing");
    }
}

// End to end on a two-bank table: plan -> per-slot refill -> adopt snapshot table.
void test_plan_refill_restores_snapshot() {
    constexpr std::int64_t kExperts = 4;
    const std::vector<std::int32_t> snap{0, 1, -1, 3, 4, 5, 6, -1};
    std::vector<std::int32_t> cur{0, 2, -1, 4, 4, 0, 1, 7}; // drifted: seats reused across experts
    std::vector<TierResetFill> fills;
    check(ninfer::tier_reset_plan(cur, snap, kExperts, fills), "drift detected");
    check(fills.size() == 4, "four snapshot seats are away from their slot");
    std::vector<char> blob(8, 1);
    const auto r = ninfer::tier_reset_refill(
        fills,
        [&](const TierResetFill& f) {
            return f.slot >= 0 && f.slot < 8 && f.bank >= 0 && f.bank < 2 && f.expert >= 0 &&
                   f.expert < kExperts;
        },
        [&](std::int32_t bank, std::int32_t expert) -> const void* {
            return &blob[static_cast<std::size_t>(bank * kExperts + expert)];
        },
        [&](std::int32_t /*slot*/, const void*) { return true; });
    check(r.complete, "all snapshot seats refilled");
    if (ninfer::tier_reset_adopt_snapshot(r)) { cur = snap; }
    check(cur == snap, "adopting the snapshot restores the first request's residency table");
}

} // namespace

int main() {
    test_env_default_off();
    test_plan();
    test_target_guard();
    test_per_slot_source_fetch();
    test_refusal_and_rebase();
    test_plan_refill_restores_snapshot();
    if (failures != 0) {
        std::fprintf(stderr, "test_tier_reset: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_tier_reset: all checks passed\n");
    return 0;
}
