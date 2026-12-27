// task-66: host checks for the generic runtime state<->EC dynamic policy. Pure host
// arithmetic/policy (expert_path_control.h); no device, model, worker or live process.
//
// The policy is NOT keyed on q4native/recipe/variant. Any model with an elastic StateImage
// store and any C>=2 is eligible: sustained low-concurrency safe-idle windows shrink one state
// slot per step down to1 (C=1 no-op), returning demand grows by real queued demand (state1+2
// requests ->2, a burst ->C), released bytes credit the expert-pool ceiling where that ceiling
// is binding, and Stable never actively shrinks. Credit is relative to the mapped high-water
// slot count, so a C4 scene that starts at state1 only earns credit after it really grows and
// releases slots.

#include "models/common/text_arch/execution/expert_path_control.h"

#include <cstdint>
#include <cstdio>

namespace execution = ninfer::models::text_arch::execution;

namespace {

int failures = 0;

void require(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

} // namespace

int main() {
    using ninfer::ControllerMode;

    // ---- generic runtime eligibility: any C>=2, any model/layout that has an elastic store ----
    for (std::uint32_t c = 1; c <= 16; ++c) {
        require(execution::state_ec_dynamic_runtime_eligible(true, c, c, c) == (c >= 2U),
                "runtime eligibility must be C>=2 only (any C, no recipe/variant)");
    }
    require(execution::state_ec_dynamic_runtime_eligible(true, 2, 1, 2),
            "C2 with state1/max2 must be eligible");
    require(!execution::state_ec_dynamic_runtime_eligible(false, 8, 8, 8),
            "a non-elastic state store must not be eligible");
    require(!execution::state_ec_dynamic_runtime_eligible(true, 8, 0, 8),
            "zero active slots must not be eligible");
    require(!execution::state_ec_dynamic_runtime_eligible(true, 8, 8, 1),
            "fewer than two state slots must not be eligible");
    require(!execution::state_ec_dynamic_runtime_eligible(true, 2, 1, 1),
            "C2 with only one state slot must be a no-op");
    require(!execution::state_ec_mode_can_shrink(ControllerMode::Stable),
            "Stable must never actively shrink state slots");
    require(execution::state_ec_mode_can_shrink(ControllerMode::Auto) &&
                execution::state_ec_mode_can_shrink(ControllerMode::Performance),
            "Auto/Performance must allow the generic state policy");

    // ---- generic idle shrink: fixed step 1 from any C down to1, cooldown/hysteresis/min1 ----
    constexpr std::uint32_t kCaps[] = {2, 3, 4, 5, 6, 7, 8, 11, 16};
    for (const std::uint32_t c : kCaps) {
        std::uint32_t active = c;
        std::uint32_t steps  = 0;
        while (active > 1U) {
            const auto target = execution::state_ec_idle_shrink_target(
                true, active, c, /*peak_demand=*/1U, /*idle=*/20000, /*since change=*/60000);
            require(target == active - 1U,
                    "each low-demand idle window must shrink by exactly one slot");
            active = target;
            if (++steps > 64U) { break; }
        }
        require(active == 1U && steps == c - 1U,
                "arbitrary-C idle shrink did not walk C->C-1->...->1");
        require(execution::state_ec_idle_shrink_target(true, 1U, c, 0U, 120000, 120000) == 1U,
                "state1 must be the min / no-op floor");
        if (c >= 2U) {
            require(execution::state_ec_idle_shrink_target(true, 2U, c, 2U, 120000, 120000) ==
                        2U,
                    "two active lanes with sustained demand2 must not shrink (no oscillation)");
            require(execution::state_ec_idle_shrink_target(true, 2U, c, 1U, 20000, 60000) ==
                        1U,
                    "active2 with sustained demand1 must take one step to1");
        }
        require(execution::state_ec_idle_shrink_target(true, c, c, c, 20000, 60000) == c,
                "a demand peak equal to active must block shrinking");
        if (c >= 3U) {
            require(execution::state_ec_idle_shrink_target(true, c, c, c - 1U, 20000, 60000) ==
                        c - 1U,
                    "a lower peak must allow one-slot shrink");
        }
        require(execution::state_ec_idle_shrink_target(true, c, c, c - 1U, 19999, 60000) == c,
                "shrink fired before the idle delay");
        require(execution::state_ec_idle_shrink_target(true, c, c, c - 1U, 20000, 59999) == c,
                "shrink fired before the cooldown since the last state change");
        require(execution::state_ec_idle_shrink_target(false, c, c, 0U, 120000, 120000) == c,
                "ineligible/demand-blocked scene was shrunk");
        require(execution::state_ec_idle_shrink_target(
                    execution::state_ec_mode_can_shrink(ControllerMode::Stable), c, c, 0U,
                    120000, 120000) == c,
                "Stable was shrunk");
    }
    require(execution::state_ec_idle_shrink_target(true, 1U, 1U, 0U, 120000, 120000) == 1U,
            "C1 shrink target must be a no-op");
    require(execution::state_ec_idle_shrink_target(true, 4U, 4U, 0U, 120000, 120000) == 3U,
            "C4 one-good idle window did not target 3 (not 8->4 half)");
    require(execution::state_ec_idle_shrink_target(true, 6U, 6U, 0U, 120000, 120000) == 5U,
            "C6 one-good idle window did not target 5");
    require(execution::state_ec_idle_shrink_target(true, 8U, 8U, 0U, 120000, 120000) == 7U,
            "C8 one-good idle window did not target 7");

    // ---- task-68: headroom dial is paused while released state credit is outstanding ----
    for (const std::uint32_t c : kCaps) {
        require(!execution::state_ec_headroom_growth_paused(c, c),
                "headroom must resume at the high-water state count");
        for (std::uint32_t active = 1U; active < c; ++active) {
            require(execution::state_ec_headroom_growth_paused(c, active),
                    "headroom must pause while StateImage credit is outstanding");
        }
    }
    require(execution::state_ec_headroom_growth_paused(8, 4) &&
                execution::state_ec_headroom_growth_paused(4, 2) &&
                execution::state_ec_headroom_growth_paused(2, 1),
            "C8/C4/C2 credit states must pause the headroom dial");
    require(!execution::state_ec_headroom_growth_paused(8, 8) &&
                !execution::state_ec_headroom_growth_paused(4, 4),
            "headroom must not stay paused at C8/C4 high-water");
    execution::policy_controller().set_pool_headroom_growth_paused(true);
    require(execution::policy_controller().pool_headroom_growth_is_paused(),
            "PolicyController headroom pause setter did not latch");
    execution::policy_controller().set_pool_headroom_growth_paused(false);
    require(!execution::policy_controller().pool_headroom_growth_is_paused(),
            "PolicyController headroom pause setter did not clear");

    // ---- task-68: recapture guard (no bad_alloc when retained checkpoints occupy all slots) ----
    require(!execution::state_image_recapture_can_reserve(4, 4, 0),
            "C4 all-Device checkpoint slots with no droppable host replica must defer recapture");
    require(execution::state_image_recapture_can_reserve(4, 4, 1),
            "one host-backed droppable checkpoint replica must permit recapture");
    require(execution::state_image_recapture_can_reserve(3, 4, 0),
            "a free Device StateImage slot must permit recapture");
    require(!execution::state_image_recapture_can_reserve(8, 8, 0),
            "C8 all-Device checkpoint slots with no droppable replica must defer recapture");
    require(execution::state_image_recapture_can_reserve(8, 8, 1) &&
                execution::state_image_recapture_can_reserve(4, 8, 0),
            "a droppable C8 replica or spare slot must permit recapture");
    require(!execution::state_image_recapture_can_reserve(0, 0, 1),
            "zero-capacity store has no usable capture slot");

    // ---- generic demand grow: actual queued demand, half-capacity burst anticipation ----
    for (const std::uint32_t c : kCaps) {
        const auto target_for = [c](std::uint32_t queued) {
            const auto demand = execution::state_ec_dynamic_admission_demand(c, 1U, queued);
            return execution::state_image_slot_target(demand, ControllerMode::Auto);
        };
        require(target_for(1U) == 1U, "one queued lane must keep state1");
        require(target_for(2U) == 2U,
                "state1 with two queued requests must grow to exactly 2 for every C>=2");
        require(target_for(c) == c, "a full C burst must grow to C");
        const std::uint32_t threshold = std::max(2U, (c + 1U) / 2U);
        for (std::uint32_t q = 1U; q <= c; ++q) {
            const std::uint32_t expected = q > threshold ? c : q;
            require(target_for(q) == expected,
                    "demand growth used a fixed 4/8 threshold instead of queued/max capacity");
        }
        require(target_for(std::min(c, threshold + 1U)) == (threshold + 1U > c ? c : c),
                "burst above half capacity did not grow to full C");
    }
    // Explicit examples: no fixed 4/8 rule; state1+2, C4 4-burst, C8 8-burst.
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(4, 1, 2), ControllerMode::Auto) == 2,
            "C4 state1+2 requests did not grow2");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(4, 1, 3), ControllerMode::Auto) == 4,
            "C4 burst did not grow to full4");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(6, 1, 4), ControllerMode::Auto) == 6,
            "C6 burst did not grow to full6");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(8, 1, 5), ControllerMode::Auto) == 8,
            "C8 burst did not grow to full8");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(8, 1, 4), ControllerMode::Auto) == 4,
            "C8 queued4 must grow only to4 (not fixed max)");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(16, 1, 8), ControllerMode::Auto) == 8,
            "C16 queued8 must grow to actual demand8");
    require(execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(16, 1, 9), ControllerMode::Auto) == 16,
            "C16 above-half burst must grow to full16");
    // Stable never grows from demand.
    require(!execution::plan_state_image_elastic(
                 execution::state_ec_dynamic_admission_demand(8, 1, 8), ControllerMode::Stable,
                 100U, 0, 0, 8U * 100U, 0)
                 .grow,
            "Stable must not grow state images from demand");
    // state1+2 plan grows one slot for arbitrary state layout size.
    {
        constexpr std::size_t kSlot = 37ULL * 1024ULL * 1024ULL;
        const auto d2 = execution::state_ec_dynamic_admission_demand(6, 1, 2);
        const auto plan = execution::plan_state_image_elastic(
            d2, ControllerMode::Performance, kSlot, kSlot, 0, 0, 0);
        require(plan.grow && plan.target_slots == 2 && plan.bytes_needed == kSlot &&
                    plan.feasible && plan.qsa_release_bytes == 0,
                "state1+2 grow plan is not one arbitrary-layout state slot");
    }

    // ---- credit is actual released bytes relative to the mapped high-water count ----
    constexpr std::uint64_t kSlotBytes = 100ULL * 1024ULL * 1024ULL; // arbitrary generic layout
    for (const std::uint32_t c : kCaps) {
        require(execution::state_ec_released_credit_bytes(c, c, kSlotBytes) == 0,
                "full high-water has nonzero credit");
        require(execution::state_ec_released_credit_bytes(
                    c, c - 1U, kSlotBytes) == kSlotBytes,
                "one released state slot must credit exactly its bytes");
        require(execution::state_ec_released_credit_bytes(c, 1U, kSlotBytes) ==
                    static_cast<std::uint64_t>(c - 1U) * kSlotBytes,
                "C->1 must credit (C-1) actual state slot bytes");
    }
    // C4 near: starts at state1, grows to4 (high-water4), then releases 4->3 -> one slot credit.
    require(execution::state_ec_released_credit_bytes(4, 3, kSlotBytes) == kSlotBytes,
            "C4 near grown-then-released 1 slot credit wrong");
    require(execution::state_ec_released_credit_bytes(4, 1, kSlotBytes) == 3ULL * kSlotBytes,
            "C4 near 4->1 credit wrong");
    require(execution::state_ec_released_credit_bytes(6, 5, kSlotBytes) == kSlotBytes &&
                execution::state_ec_released_credit_bytes(8, 7, kSlotBytes) == kSlotBytes,
            "C6/C8 one-step release credit wrong");
    require(execution::state_ec_released_credit_bytes(4, 4, 0) == 0 &&
                execution::state_ec_released_credit_bytes(4, 3, 0) == 0,
            "zero bytes-per-slot must credit zero");
    require(execution::state_ec_released_credit_bytes(4, 5, kSlotBytes) == 0,
            "credit cannot go negative above high-water");

    // ---- EC ceiling: clamped credit ceiling vs VMM/default (C8 true-C) and C4 headroom ----
    constexpr double kBaseline = 12782.25;
    constexpr double kVmm      = 15999.0;
    constexpr double kC4Base   = 14000.0;
    require(execution::state_ec_pool_ceiling_mb(kBaseline, kVmm, 0) == kBaseline,
            "zero credit must restore the startup/baseline EC ceiling");
    require(execution::state_ec_pool_ceiling_mb(kBaseline, kVmm, kSlotBytes) >
                kBaseline,
            "released state bytes did not raise the credit ceiling");
    require(execution::state_ec_pool_ceiling_mb(kBaseline, kVmm,
                                                8ULL * 1024ULL * 1024ULL * 1024ULL) == kVmm,
            "huge credit exceeded the VMM ceiling");
    require(execution::state_ec_dynamic_pool_ceiling_mb(kBaseline, kBaseline, kVmm, 0) ==
                kBaseline,
            "clamped default ceiling with zero credit must be the baseline");
    require(execution::state_ec_dynamic_pool_ceiling_mb(
                kBaseline, kBaseline, kVmm, 2ULL * kSlotBytes) >
                kBaseline,
            "clamped default ceiling did not rise with actual released bytes");
    require(execution::state_ec_dynamic_pool_ceiling_mb(kVmm, kC4Base, kVmm, 2ULL * kSlotBytes) ==
                kVmm,
            "C4/non-clamped default headroom ceiling was clamped down by state credit");
    require(execution::state_ec_dynamic_pool_ceiling_mb(
                15000.0, kC4Base, kVmm, 1ULL * kSlotBytes) == 15000.0,
            "an existing default ceiling above the credit ceiling was lowered");

    // ---- task-68/70: grow-back budget with the task-67/69 measured values. The one-shard term
    // was audited as conservative (no shard staging allocation is made by the grow path); task-70
    // removes only that non-allocated term so repeated C8 cycles fit with WDDM high +64 unchanged.
    {
        constexpr std::size_t kTask67Reserve =
            1100ULL * 1048576ULL + 64ULL * 1048576ULL; // task-70: high + 64 only
        constexpr std::size_t kTask67Shard = 75497472ULL;
        require(execution::state_image_grow_reserve_bytes(
                    true, 1100.0, kTask67Shard, 8, 8) == kTask67Reserve,
                "task-70 dynamic reserve must be WDDM high + 64 MiB (no unallocated shard)");
        require(execution::state_image_grow_reserve_bytes(
                    true, 1100.0, 0, 8, 8) == kTask67Reserve &&
                    execution::state_image_grow_reserve_bytes(
                        true, 1100.0, kTask67Shard, 5, 8) == kTask67Reserve,
                "dynamic reserve must be independent of shard/pending/max_concurrency");
        const auto plan_for = [](const execution::StateImageDemand& demand,
                                 std::size_t slot_bytes, std::size_t free_bytes,
                                 std::size_t reserve_bytes) {
            return execution::plan_state_image_elastic(
                demand, ControllerMode::Auto, slot_bytes, free_bytes, 0, 0, reserve_bytes);
        };
        constexpr std::size_t kC8Slot = 150994944ULL;
        constexpr std::size_t kC8Need8 = 4ULL * kC8Slot;
        constexpr std::size_t kTask67C8FreeAfterReclaim = 1801125888ULL;
        constexpr std::size_t kTask67C8HeadroomGrown = 442ULL * 1048576ULL;
        constexpr std::size_t kC8PausedFree4 =
            kTask67C8FreeAfterReclaim + kTask67C8HeadroomGrown;
        const auto d8 = execution::state_ec_dynamic_admission_demand(8, 4, 8);
        const auto unpaused =
            plan_for(d8, kC8Slot, kTask67C8FreeAfterReclaim, kTask67Reserve);
        require(unpaused.grow && unpaused.bytes_needed == kC8Need8 &&
                    !unpaused.feasible,
                "task-67 unpaused C8 4->8 deficit did not reproduce");
        const auto paused = plan_for(d8, kC8Slot, kC8PausedFree4, kTask67Reserve);
        require(paused.grow && paused.bytes_needed == kC8Need8 && paused.feasible &&
                    paused.qsa_release_bytes == 0 && paused.expert_release_bytes == 0,
                "C8 4->8 must be feasible once the 442 MiB headroom growth stays free");
        // From state1 the three additional released slots join the same paused free budget.
        const auto d8from1 = execution::state_ec_dynamic_admission_demand(8, 1, 8);
        const auto paused1 =
            plan_for(d8from1, kC8Slot, kC8PausedFree4 + 3ULL * kC8Slot, kTask67Reserve);
        require(paused1.grow && paused1.target_slots == 8 &&
                    paused1.bytes_needed == 7ULL * kC8Slot && paused1.feasible,
                "C8 1->8 must fit the paused headroom budget with the task-70 reserve");
        // C4 task-67 state2->4: its grown EC 14563-13959 MiB was 604 MiB that pausing keeps free.
        constexpr std::size_t kC4Need2 = 2ULL * kC8Slot;
        constexpr std::size_t kTask67C4Free = 1094586368ULL;
        constexpr std::size_t kTask67C4HeadroomGrown = 604ULL * 1048576ULL;
        const auto dc4 = execution::state_ec_dynamic_admission_demand(4, 2, 4);
        const auto paused4 = plan_for(dc4, kC8Slot,
                                      kTask67C4Free + kTask67C4HeadroomGrown,
                                      kTask67Reserve);
        require(paused4.grow && paused4.target_slots == 4 &&
                    paused4.bytes_needed == kC4Need2 && paused4.feasible,
                "C4 2->4 must be feasible once the 604 MiB headroom growth stays free");

        // task-70: task-69 two C8 cycles. Round 1 grow saw free=1931845632, round 2 grow
        // saw free=1840947200 after the first cycle (before graph-pool trim was available).
        // The task-70 dynamic reserve (high+64) must make BOTH rounds feasible, and repeated
        // cycles at the lower round-2 free must remain feasible instead of accumulating a fail.
        constexpr std::size_t kTask69Round1Free = 1931845632ULL;
        constexpr std::size_t kTask69Round2Free = 1840947200ULL;
        const auto round1 = plan_for(d8, kC8Slot, kTask69Round1Free, kTask67Reserve);
        const auto round2 = plan_for(d8, kC8Slot, kTask69Round2Free, kTask67Reserve);
        require(round1.grow && round1.feasible && round2.grow && round2.feasible,
                "task-69 round1/round2 C8 4->8 must both fit the task-70 reserve");
        for (int cycle = 0; cycle < 4; ++cycle) {
            require(plan_for(d8, kC8Slot, kTask69Round2Free, kTask67Reserve).feasible,
                    "repeated C8 cycles at the round-2 free baseline must stay feasible");
            require(plan_for(d8from1, kC8Slot,
                             kTask69Round2Free + 3ULL * kC8Slot,
                             kTask67Reserve).feasible,
                    "repeated C8 1->8 cycles must stay feasible");
        }
        // Pause/credit state still cycles idempotently: shrink -> credit, grow -> credit0.
        for (int cycle = 0; cycle < 4; ++cycle) {
            std::uint32_t active = 8U;
            while (active > 4U) {
                active = execution::state_ec_idle_shrink_target(
                    true, active, 8U, 0U, 20000, 60000);
                require(execution::state_ec_headroom_growth_paused(8U, active),
                        "cycle shrink must pause headroom while credit is outstanding");
            }
            require(active == 4U &&
                        execution::state_ec_released_credit_bytes(
                            8U, active, kC8Slot) == 4ULL * kC8Slot,
                    "cycle shrink credit is not idempotent across four steps");
            active = execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(8U, active, 8U),
                ControllerMode::Auto);
            require(active == 8U &&
                        !execution::state_ec_headroom_growth_paused(8U, active),
                    "cycle grow must restore state8/high-water and resume headroom");
        }
    }

    // ---- task-60 regression: exact task-59 post-reclaim numbers remain feasible with generic
    // dynamic reserve (WDDM high + 64 MiB + one shard; no pending+C double count) ----
    {
        constexpr std::size_t kLiveBaseSlotBytes = 150994944ULL;
        constexpr std::size_t kLiveShardBytes = 75497472ULL;
        constexpr std::size_t kHighBytes = 1100ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMarginBytes = 64ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kFree7 = 2004111360ULL;
        constexpr std::size_t kFree8 = 2034135040ULL;
        constexpr std::size_t kNeed7 = 452984832ULL;
        constexpr std::size_t kNeed8 = 603979776ULL;
        // queued7 as seen in task-59's old target7 simulation; current helper targets8 for queued7.
        execution::StateImageDemand legacy7;
        legacy7.max_slots = 8;
        legacy7.active_slots = 4;
        legacy7.waiting_lanes = 7;
        const auto old_reserve7 = execution::state_image_grow_reserve_bytes(
            false, 1100.0, kLiveShardBytes, 7, 8);
        const auto old_reserve8 = execution::state_image_grow_reserve_bytes(
            false, 1100.0, kLiveShardBytes, 8, 8);
        require(old_reserve7 == kHighBytes + 15ULL * kLiveShardBytes + kMarginBytes &&
                    old_reserve8 == kHighBytes + 16ULL * kLiveShardBytes + kMarginBytes,
                "legacy reserve arithmetic changed");
        const auto old7 = execution::plan_state_image_elastic(
            legacy7, ControllerMode::Auto, kLiveBaseSlotBytes, kFree7, 0, 0, old_reserve7);
        require(old7.grow && old7.bytes_needed == kNeed7 && old7.bytes_free == 0 &&
                    !old7.feasible,
                "legacy reserve did not reproduce queued7 deferral");
        const auto d7 = execution::state_ec_dynamic_admission_demand(8, 4, 7);
        const auto d8 = execution::state_ec_dynamic_admission_demand(8, 4, 8);
        require(execution::state_image_slot_target(d7, ControllerMode::Auto) == 8 &&
                    execution::state_image_slot_target(d8, ControllerMode::Auto) == 8,
                "queued7/8 did not target state8");
        const auto dynamic_reserve7 = execution::state_image_grow_reserve_bytes(
            true, 1100.0, kLiveShardBytes, 7, 8);
        const auto dynamic_reserve8 = execution::state_image_grow_reserve_bytes(
            true, 1100.0, kLiveShardBytes, 8, 8);
        require(dynamic_reserve7 == kHighBytes + kMarginBytes &&
                    dynamic_reserve8 == dynamic_reserve7,
                "dynamic reserve is not task-70 high + 64 MiB / pending-independent");
        const auto grow7 = execution::plan_state_image_elastic(
            d7, ControllerMode::Auto, kLiveBaseSlotBytes, kFree7, 0, 0, dynamic_reserve7);
        const auto grow8 = execution::plan_state_image_elastic(
            d8, ControllerMode::Auto, kLiveBaseSlotBytes, kFree8, 0, 0, dynamic_reserve8);
        require(grow7.grow && grow7.target_slots == 8 && grow7.feasible &&
                    grow7.bytes_needed == kNeed8 && grow7.qsa_release_bytes == 0 &&
                    grow7.expert_release_bytes == 0,
                "queued7/free2004 grow to state8 is infeasible after EC reclaim");
        require(grow8.grow && grow8.target_slots == 8 && grow8.feasible &&
                    grow8.bytes_needed == kNeed8 && grow8.qsa_release_bytes == 0 &&
                    grow8.expert_release_bytes == 0,
                "queued8/free2034 grow to state8 is infeasible after EC reclaim");
        const auto starved = execution::plan_state_image_elastic(
            d8, ControllerMode::Auto, kLiveBaseSlotBytes, kFree8 / 2, 0, 0, dynamic_reserve8);
        require(starved.grow && !starved.feasible,
                "dynamic reserve stopped guarding genuinely insufficient free");
    }

    // ---- task-62 tail cleanup ladder + repeated generic shrink cycle ----
    {
        using Step = execution::StateEcTailCleanupStep;
        require(execution::state_ec_tail_cleanup_step(true, 2, true) == Step::None,
                "shrinkable tail must not run cleanup");
        require(execution::state_ec_tail_cleanup_step(false, 2, true) ==
                    Step::DropHostBackedDeviceReplicas,
                "pinned tail must first drop host-backed checkpoint Device replicas");
        require(execution::state_ec_tail_cleanup_step(false, 0, true) ==
                    Step::ReleaseRetainedContextHandles,
                "no droppable replicas must then release retained context handles");
        require(execution::state_ec_tail_cleanup_step(false, 0, false) == Step::Blocked,
                "no cleanup left must defer safely");
        struct FakeTail {
            std::uint32_t active = 6;
            bool tail_occupied = false;
            std::uint32_t host_backed_device_replicas = 0;
            bool retained_context_handles = false;
            std::uint32_t host_replicas_kept = 0;
        } tail;
        const auto cleanup_step = [&] {
            return execution::state_ec_tail_cleanup_step(
                !tail.tail_occupied, tail.host_backed_device_replicas,
                tail.retained_context_handles);
        };
        // Cycle 1: C6 state6, host-backed retained replica blocks the tail.
        tail.tail_occupied = true;
        tail.host_backed_device_replicas = 2;
        tail.retained_context_handles = true;
        tail.host_replicas_kept = 2;
        require(cleanup_step() == Step::DropHostBackedDeviceReplicas,
                "generic cycle1 did not choose Device-replica drop");
        tail.host_backed_device_replicas = 0;
        tail.tail_occupied = false;
        require(cleanup_step() == Step::None && tail.host_replicas_kept == 2,
                "generic cycle1 drop did not free tail while retaining Host replicas");
        require(execution::state_ec_idle_shrink_target(true, tail.active, 6, 0, 20000, 60000) ==
                    5,
                "C6 cycle1 target is not one-step 5");
        tail.active = 5;
        // Grow back to6 then a device-only retained checkpoint blocks the tail.
        tail.active = 6;
        tail.tail_occupied = true;
        tail.retained_context_handles = true;
        require(cleanup_step() == Step::ReleaseRetainedContextHandles,
                "generic cycle2 did not choose retained-context release");
        tail.retained_context_handles = false;
        tail.tail_occupied = false;
        require(cleanup_step() == Step::None,
                "generic cycle2 retained-context release did not free tail");
        require(execution::state_ec_idle_shrink_target(true, tail.active, 6, 0, 20000, 60000) ==
                    5,
                "repeat C6 cycle did not target one-step 5 again");
    }

    // ---- task-58: retuning the expert_pool_mb ceiling keeps live value/applier ----
    {
        const double credited = execution::state_ec_dynamic_pool_ceiling_mb(
            kBaseline, kBaseline, kVmm, 4ULL * kSlotBytes);
        execution::ParamBus bus;
        bus.attach_applier("expert_pool_mb", kBaseline, 1024.0, kBaseline,
                           [](double) { return true; });
        require(bus.hi_of("expert_pool_mb") == kBaseline,
                "param bus baseline ceiling wrong");
        require(bus.retune_hi("expert_pool_mb", credited),
                "param bus retune_hi rejected the state-credit ceiling");
        require(bus.hi_of("expert_pool_mb") == credited &&
                    bus.get("expert_pool_mb") == kBaseline,
                "param bus retune_hi changed the live value or missed hi");
        require(!bus.retune_hi("expert_pool_mb", 1.0) &&
                    !bus.retune_hi("unknown_task66_param", credited),
                "param bus retune_hi accepted an invalid bound");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("state<->EC dynamic: generic any-model/any-C policy OK\n");
    return 0;
}
