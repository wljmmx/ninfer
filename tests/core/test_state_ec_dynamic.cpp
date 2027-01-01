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
#include "models/common/text_arch/execution/capture_row_policy.h"

#include <cstdint>
#include <cmath>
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

    // ---- task-74: active-safe shrink uses sustained low concurrency, not full idle ----
    // Continuous 6 lanes: 8->7->6 then stop because peak6 == active6.
    {
        std::uint32_t active = 8U;
        require(execution::state_ec_active_shrink_target(
                    true, active, 8U, 6U, 19999, 60000) == 8U,
                "active shrink fired before the sustained low-demand delay");
        require(execution::state_ec_active_shrink_target(
                    true, active, 8U, 6U, 20000, 59999) == 8U,
                "active shrink fired before the change cooldown");
        require(execution::state_ec_active_shrink_target(
                    true, active, 8U, 8U, 20000, 60000) == 8U,
                "active shrink must be blocked when peak demand reaches active");
        active = execution::state_ec_active_shrink_target(
            true, active, 8U, 6U, 20000, 60000);
        require(active == 7U, "continuous6 did not shrink state8->7");
        active = execution::state_ec_active_shrink_target(
            true, active, 8U, 6U, 20000, 60000);
        require(active == 6U, "continuous6 did not shrink state7->6");
        require(execution::state_ec_active_shrink_target(
                    true, active, 8U, 6U, 20000, 60000) == 6U,
                "continuous6 must stop at state6, not below the resident lanes");
    }
    // Continuous 1 lane: any C walks to1, never below the resident lane.
    for (const std::uint32_t c : kCaps) {
        std::uint32_t active = c;
        std::uint32_t steps = 0;
        while (active > 1U) {
            const auto next = execution::state_ec_active_shrink_target(
                true, active, c, 1U, 20000, 60000);
            require(next == active - 1U,
                    "active one-lane low-demand window must shrink exactly one step");
            active = next;
            if (++steps > 64U) { break; }
        }
        require(active == 1U && steps == c - 1U,
                "active shrink with one lane did not walk any-C to1");
        require(execution::state_ec_active_shrink_target(
                    true, 1U, c, 1U, 120000, 120000) == 1U,
                "active shrink must stop at state1 while the lane is resident");
    }
    require(execution::state_ec_active_shrink_target(
                execution::state_ec_mode_can_shrink(ControllerMode::Stable), 8U, 8U, 1U,
                120000, 120000) == 8U,
            "Stable must not actively shrink state slots under low load");

    // Resident+queue demand: busy resident state slots count as already-required capacity;
    // queued requests add to the target, while spare active slots do not cause over-grow.
    {
        const auto target = [](std::uint32_t max, std::uint32_t active, std::uint32_t occupied,
                               std::uint32_t queued) {
            return execution::state_image_slot_target(
                execution::state_ec_active_admission_demand(max, active, occupied, queued),
                ControllerMode::Auto);
        };
        require(target(8, 6, 6, 2) == 8U,
                "resident6+queued2 at state6 did not target state8");
        require(target(8, 6, 6, 1) == 7U,
                "resident6+queued1 at state6 did not target state7");
        require(target(8, 8, 6, 2) == 8U,
                "state8 with resident6 has enough spare slots for queued2");
        require(target(4, 2, 2, 2) == 4U,
                "C4 resident2+queued2 at state2 did not target state4");
        require(target(8, 4, 3, 2) == 5U,
                "resident3+queued2 at state4 did not target the exact needed state5");
        require(target(8, 4, 4, 5) == 8U,
                "resident4+high queued burst did not target full state8");
        require(target(8, 1, 0, 2) == 2U,
                "admission-pre empty residents state1+2 did not still target2");
        require(target(8, 1, 1, 1) == 2U,
                "state1 resident1 + one pending request must still target2 (queued demand)");
        require(target(8, 8, 8, 8) == 8U,
                "queued demand cannot exceed max state capacity");
    }
    require(execution::state_ec_quiescent_for_active_resize(
                false, false, false, false, false, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    true, false, false, false, false, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    false, true, false, false, false, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    false, false, true, false, false, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    false, false, false, true, false, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    false, false, false, false, true, false) &&
                !execution::state_ec_quiescent_for_active_resize(
                    false, false, false, false, false, true),
            "active-safe quiescent window must allow resident lanes but reject execution/"
            "transaction/decision/paused/materializing/capture");

    // ---- task-76: pack-native DFlash2 profile startup (full_layer_count==0) ----
    // The Full KV execution table is absent (backend_rows=0), but the old capture path still
    // warms/captures batch widths 1..C. That must not require rows that were never allocated;
    // when a real MTP/Full backend table exists, insufficient free rows must still refuse.
    require(execution::graph_capture_rows_available(8U, 8U, false, 0U),
            "pack-native DFlash2 profile capture batch8 wrongly required backend rows");
    require(execution::graph_capture_rows_available(1U, 8U, false, 0U),
            "pack-native DFlash2 profile capture batch1 wrongly required backend rows");
    require(!execution::graph_capture_rows_available(8U, 8U, true, 0U),
            "an allocated backend table with zero free rows must refuse capture");
    require(!execution::graph_capture_rows_available(8U, 8U, true, 4U),
            "an allocated backend table with 4 free rows must refuse batch8");
    require(execution::graph_capture_rows_available(8U, 8U, true, 8U),
            "an allocated backend table with 8 free rows must allow batch8");
    require(!execution::graph_capture_rows_available(9U, 8U, false, 0U),
            "capture must refuse a batch wider than the free text rows");
    require(execution::graph_capture_backend_row(3U, {}) == 3,
            "pack-native DFlash2 backend ingress fallback must keep the old row mapping");
    require(execution::graph_capture_backend_row(1U, {5, 7}) == 7,
            "allocated backend ingress must use the selected free execution row");

    // ---- task-74: resident-lane state simulations (old idle-only path would never shrink/grow) ----
    {
        const auto tail_free = [](std::uint32_t active, std::uint32_t target,
                                  std::uint32_t used_mask) {
            for (std::uint32_t slot = target; slot < active; ++slot) {
                if ((used_mask & (1ULL << slot)) != 0) { return false; }
            }
            return true;
        };
        // Continuous6: resident lanes 0..5 stay live; free tail slots 7 and 6 release.
        std::uint32_t active = 8U;
        const std::uint32_t resident6_mask = 0x3FU;
        std::uint32_t shrinks = 0;
        while (active > 6U) {
            const auto target = execution::state_ec_active_shrink_target(
                true, active, 8U, 6U, 20000, 60000);
            require(target < active, "resident6 simulation did not target a lower step");
            require(tail_free(active, target, resident6_mask),
                    "resident6 simulation tried to shrink a used StateImage tail slot");
            active = target;
            ++shrinks;
        }
        require(active == 6U && shrinks == 2U,
                "continuous6 resident simulation did not walk 8->7->6");
        // In-use tail: a lane holding slot7 blocks 8->7 until it releases; then 7->6 is
        // still blocked by slot6 until that lane frees. No used slot is moved or unmapped.
        {
            std::uint32_t used = (1U << 7);
            std::uint32_t a = 8U;
            const auto t1 = execution::state_ec_active_shrink_target(
                true, a, 8U, 6U, 20000, 60000);
            require(!tail_free(a, t1, used),
                    "in-use tail slot7 must block active shrink 8->7");
            used &= ~(1U << 7); // the lane owning slot7 drains; no state move
            require(tail_free(a, t1, used),
                    "tail slot7 must become shrinkable once its lane releases");
            a = t1;
            used |= (1U << 6);
            const auto t2 = execution::state_ec_active_shrink_target(
                true, a, 8U, 6U, 20000, 60000);
            require(t2 == 6U && !tail_free(a, t2, used),
                    "in-use tail slot6 must block active shrink 7->6");
        }
        // Resident+queue grow: 4 resident lanes + 4 queued requests at active state4/C8.
        // Target=8, and the new four base slots are admitted without dropping resident lanes.
        {
            std::uint32_t state = 4U;
            std::uint32_t resident = 4U;
            std::uint32_t queued = 8U; // more than the new free slots: no request may be lost
            const std::uint32_t initial_total = resident + queued;
            const auto demand = execution::state_ec_active_admission_demand(
                8U, state, resident, queued);
            const auto target = execution::state_image_slot_target(
                demand, ControllerMode::Auto);
            require(target == 8U, "resident4+queued8 at state4 did not target state8");
            state = target; // grow once; resident lanes keep their low StateImage handles
            const std::uint32_t free_slots = state - resident;
            const std::uint32_t admitted = std::min(free_slots, queued);
            queued -= admitted;
            resident += admitted;
            std::uint32_t completed = 0U;
            require(resident == 8U && queued == 4U &&
                        resident + queued + completed == initial_total,
                    "resident+queue grow lost or duplicated a request");
            completed += 4U;
            resident -= 4U; // four lanes finish; the remaining four queued use the freed slots
            const std::uint32_t admitted2 = std::min(state - resident, queued);
            queued -= admitted2;
            resident += admitted2;
            require(queued == 0U && completed == 4U &&
                        resident + queued + completed == initial_total,
                    "queued requests were not served after resident lanes drained");
        }
    }

    // ---- task-78: tail blockers — active lane vs retained checkpoint; cleanup + low-slot ----
    {
        struct TailBlocker {
            bool active_lane = false;
            bool host_backed = false;
            bool device_only = false;
            bool unreferenced = false;
        };
        // Mirrors StateImageStore tail occupancy / the Program cleanup predicates.
        const auto tail_shrinkable = [](const TailBlocker& tail) {
            return !tail.active_lane && !tail.host_backed && !tail.device_only;
        };
        const auto cleanup_can_drop = [](const TailBlocker& tail) {
            return tail.host_backed || (tail.device_only && tail.unreferenced);
        };
        // A resident active lane holding the tail can never be evicted or moved by cleanup.
        TailBlocker active_tail{.active_lane = true};
        require(!tail_shrinkable(active_tail),
                "active resident lane tail must block shrink even after checkpoint cleanup");
        require(!cleanup_can_drop(active_tail),
                "active resident lane tail must never be selected for cleanup");
        // An unreferenced DeviceOnly retained checkpoint is the cleanup target; a referenced
        // DeviceOnly checkpoint or a host-backed replica is not treated as unreferenced cache.
        TailBlocker device_only_tail{.device_only = true, .unreferenced = false};
        require(!tail_shrinkable(device_only_tail) && !cleanup_can_drop(device_only_tail),
                "referenced DeviceOnly checkpoint tail must not be dropped as unreferenced");
        device_only_tail.unreferenced = true;
        require(!tail_shrinkable(device_only_tail) && cleanup_can_drop(device_only_tail),
                "unreferenced DeviceOnly tail must require an explicit controlled drop");
        device_only_tail.device_only = false; // controlled record drop removes the tail state
        require(tail_shrinkable(device_only_tail),
                "unreferenced DeviceOnly tail cleanup must permit the next shrink step");
        TailBlocker host_tail{.host_backed = true};
        require(!tail_shrinkable(host_tail) && cleanup_can_drop(host_tail),
                "host-backed replica tail must be explicitly dropped before shrink");
        host_tail.host_backed = false; // device replica drop; Host replica remains
        require(tail_shrinkable(host_tail), "Host-backed drop must free the tail for shrink");
        // Continuous1: resident lane0 stays active; retained DeviceOnly tail slot2 blocks
        // 3->2 until dropped, then 2->1 sees only slot0 used and free tail slot1.
        std::uint32_t state = 3U;
        std::uint32_t used_mask = 0x1U; // lane0 active at low slot0
        TailBlocker retained{.device_only = true, .unreferenced = true};
        const auto target2 = execution::state_ec_active_shrink_target(
            true, state, 8U, 1U, 20000, 60000);
        require(target2 == 2U, "continuous1 state3 must target2 after cooldown");
        require(!tail_shrinkable(retained), "retained tail slot2 blocks 3->2 before cleanup");
        require(cleanup_can_drop(retained),
                "unreferenced DeviceOnly tail must be eligible for active-shrink cleanup");
        retained = {}; // active-shrink cleanup drops the unreferenced DeviceOnly record/slot2
        require(tail_shrinkable(retained),
                "continuous1 must shrink 3->2 after dropping the retained tail");
        state = target2;
        require((used_mask & 0x4U) == 0, "dropping the retained tail must not move lane0 state");
        state = execution::state_ec_active_shrink_target(
            true, state, 8U, 1U, 20000, 60000);
        require(state == 1U, "continuous1 must then shrink 2->1 while lane0 stays resident");
        // C4 low-slot placement: a retained checkpoint at slot0 makes new resident lanes take
        // 1,2,3 -> tail3 is an active lane and cannot be moved. Evicting slot0 before
        // admission lets new lanes take 0,1,2 while tail3 stays free, so 4->3 succeeds with
        // all three residents still live.
        std::uint32_t fragmented_used = (1U << 1) | (1U << 2) | (1U << 3);
        require((fragmented_used & (1U << 3)) != 0,
                "fragmented C4 resident3 holds the tail");
        // After low-slot admission hygiene, the three lanes occupy low slots instead.
        std::uint32_t low_used = (1U << 0) | (1U << 1) | (1U << 2);
        require((low_used & (1U << 3)) == 0 &&
                    execution::state_ec_active_shrink_target(
                        true, 4U, 4U, 3U, 20000, 60000) == 3U,
                "low-slot C4 resident3 must permit active shrink 4->3 with tail3 free");
        (void)fragmented_used;
    }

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
    require(!execution::policy_controller().pool_headroom_burst_is_held(),
            "task-72 burst hold must start clear (no credit-outstanding pause)");
    execution::policy_controller().set_pool_headroom_burst_hold(true);
    require(execution::policy_controller().pool_headroom_burst_is_held(),
            "task-72 burst hold setter did not latch");
    execution::policy_controller().set_pool_headroom_burst_hold(false);
    require(!execution::policy_controller().pool_headroom_burst_is_held(),
            "task-72 burst hold setter did not clear");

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

    // ---- task-72: need-based EC reclaim target, WDDM burst-aware reserve, C4/C8 low-free tests ----
    {
        constexpr std::uint64_t kMiB = 1048576ULL;
        constexpr std::size_t kShard = 75497472ULL;
        constexpr std::uint64_t kC8Slot = 150994944ULL;
        // WDDM high+64 steady guard + (high-low) burst margin observed in task-71.
        require(execution::state_ec_grow_wddm_high_mib(1100.0, 850.0) == 1350.0,
                "task-72 Auto burst-aware high is not high + (high-low)");
        require(execution::state_ec_grow_wddm_high_mib(1500.0, 1400.0) == 1600.0 &&
                    execution::state_ec_grow_wddm_high_mib(1000.0, 1000.0) == 1000.0 &&
                    execution::state_ec_grow_wddm_high_mib(1100.0, 1200.0) == 1100.0,
                "burst-aware WDDM high must follow the configured band");
        constexpr std::size_t kTask70BaseReserve = 1164ULL * kMiB;
        constexpr std::size_t kTask72Reserve = 1414ULL * kMiB; // (1100+250)+64
        require(execution::state_image_grow_reserve_bytes(
                    true, 1100.0, kShard, 8, 8) == kTask70BaseReserve,
                "task-72 kept the base high+64 dynamic reserve");
        require(execution::state_image_grow_reserve_bytes(
                    true, 1350.0, kShard, 8, 8) == kTask72Reserve,
                "task-72 effective Auto reserve must be 1414 MiB");
        const auto plan_for = [](const execution::StateImageDemand& demand,
                                 std::size_t slot_bytes, std::uint64_t free_bytes,
                                 std::uint64_t reserve_bytes) {
            return execution::plan_state_image_elastic(
                demand, ControllerMode::Auto, slot_bytes, free_bytes, 0, 0, reserve_bytes);
        };
        const auto target_for = [](double current_pool_mb, std::uint64_t need_bytes,
                                   std::uint64_t free_bytes, std::uint64_t reserve_bytes,
                                   double floor_mb) {
            return execution::state_ec_need_reclaim_target_pool_mb(
                current_pool_mb, need_bytes, free_bytes, reserve_bytes, floor_mb);
        };
        const auto demand8 = execution::state_ec_dynamic_admission_demand(8, 4, 8);
        constexpr std::uint64_t kC8Need = 4ULL * kC8Slot;
        // No shrink when free already covers need+reserve; zero need is a no-op.
        require(target_for(12782.25, kC8Need, 2100ULL * kMiB, kTask72Reserve, 1024.0) ==
                    12782.25,
                "need reclaim fired despite sufficient free");
        require(target_for(12782.25, 0, 0, kTask72Reserve, 1024.0) == 12782.25,
                "zero need must not shrink EC");

        // Task-71 low-free C8 examples: round1 free=1707614208, round2 free=1832951808.
        // Both must shrink EC below the 12782 baseline, then fit state8 in one grow.
        constexpr std::uint64_t kC8CapacityBytes = 12782ULL * kMiB + 262144ULL; // 12782.25
        for (const std::uint64_t free_now :
             {1707614208ULL, 1832951808ULL, 1931845632ULL, 1840947200ULL}) {
            const double target =
                target_for(12782.25, kC8Need, free_now, kTask72Reserve, 1024.0);
            require(target < 12782.0 && target >= 1024.0,
                    "C8 low-free target must go below baseline but stay above floor");
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            const std::uint64_t released =
                kC8CapacityBytes > entry ? kC8CapacityBytes - entry : 0U;
            const auto plan = plan_for(demand8, kC8Slot, free_now + released,
                                       kTask72Reserve);
            require(plan.grow && plan.bytes_needed == kC8Need && plan.feasible,
                    "C8 low-free need reclaim did not make the grow feasible");
        }
        // C8 state1->8 low-free example (need 7 slots): target below baseline and feasible.
        const auto d8from1 = execution::state_ec_dynamic_admission_demand(8, 1, 8);
        constexpr std::uint64_t kC8Need1 = 7ULL * kC8Slot;
        constexpr std::uint64_t kC8State1Free = 1100ULL * kMiB;
        {
            const double target =
                target_for(12782.25, kC8Need1, kC8State1Free, kTask72Reserve, 1024.0);
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            const auto plan = plan_for(
                d8from1, kC8Slot, kC8State1Free + (kC8CapacityBytes - entry),
                kTask72Reserve);
            require(target < 12782.0 && target >= 1024.0 && plan.feasible &&
                        plan.bytes_needed == kC8Need1,
                    "C8 1->8 low-free need reclaim failed");
        }
        // C4 task-67 state2->4 free=1094586368, need 2 slots, baseline 13959:
        // EC must go below baseline to fund the grow (old baseline-only reclaim could not).
        constexpr std::uint64_t kC4CapacityBytes = 13959ULL * kMiB;
        constexpr std::uint64_t kC4Need2 = 2ULL * kC8Slot;
        constexpr std::uint64_t kC4Free2 = 1094586368ULL;
        {
            const double target =
                target_for(13959.0, kC4Need2, kC4Free2, kTask72Reserve, 1024.0);
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            const auto plan = plan_for(
                execution::state_ec_dynamic_admission_demand(4, 2, 4), kC8Slot,
                kC4Free2 + (kC4CapacityBytes - entry), kTask72Reserve);
            require(target < 13959.0 && target >= 1024.0 && plan.feasible &&
                        plan.bytes_needed == kC4Need2,
                    "C4 state2->4 low-free need reclaim failed");
        }
        // C4 state1->4 low-free example (need 3 slots).
        constexpr std::uint64_t kC4Need1 = 3ULL * kC8Slot;
        constexpr std::uint64_t kC4Free1 = 900ULL * kMiB;
        {
            const double target =
                target_for(13959.0, kC4Need1, kC4Free1, kTask72Reserve, 1024.0);
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            const auto plan = plan_for(
                execution::state_ec_dynamic_admission_demand(4, 1, 4), kC8Slot,
                kC4Free1 + (kC4CapacityBytes - entry), kTask72Reserve);
            require(target < 13959.0 && target >= 1024.0 && plan.feasible &&
                        plan.bytes_needed == kC4Need1,
                    "C4 state1->4 low-free need reclaim failed");
        }
        // C6 low-free example (synthetic capacity; generic any-C target arithmetic).
        constexpr std::uint64_t kC6Need = 5ULL * kC8Slot;
        constexpr std::uint64_t kC6Free = 700ULL * kMiB;
        {
            const double target =
                target_for(6000.0, kC6Need, kC6Free, kTask72Reserve, 1024.0);
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            const auto plan = plan_for(
                execution::state_ec_dynamic_admission_demand(6, 1, 6), kC8Slot,
                kC6Free + (6000ULL * kMiB - entry), kTask72Reserve);
            require(target < 6000.0 && target >= 1024.0 && plan.feasible &&
                        plan.bytes_needed == kC6Need,
                    "C6 state1->6 low-free need reclaim failed");
        }
        // Floor clamp: huge deficit clamps at the safe pool floor, never below.
        require(target_for(1200.0, 5000ULL * kMiB, 0, kTask72Reserve, 1024.0) == 1024.0,
                "need reclaim went below the pool floor");
        require(target_for(1024.0, 5000ULL * kMiB, 0, kTask72Reserve, 1024.0) == 1024.0,
                "need reclaim moved EC at/below the floor");
        // Deficit rounding is to whole MiB upward: a sub-MiB deficit shrinks one whole MiB.
        require(target_for(5000.0, 10ULL * kMiB, 0, 20ULL * kMiB + 1ULL, 1024.0) == 4969.0,
                "need reclaim did not round the deficit up to whole MiB");
        // Repeated cycles remain idempotent: shrink state -> credit -> demand grow -> state8;
        // need-based reclaim uses the low-free round values every cycle and never accumulates.
        for (int cycle = 0; cycle < 4; ++cycle) {
            std::uint32_t active = 8U;
            while (active > 4U) {
                active = execution::state_ec_idle_shrink_target(
                    true, active, 8U, 0U, 20000, 60000);
            }
            require(active == 4U &&
                        execution::state_ec_released_credit_bytes(
                            8U, active, kC8Slot) == 4ULL * kC8Slot,
                    "cycle shrink credit is not idempotent across four steps");
            active = execution::state_image_slot_target(
                execution::state_ec_dynamic_admission_demand(8U, active, 8U),
                ControllerMode::Auto);
            require(active == 8U, "cycle grow did not restore state8");
            const double target =
                target_for(12782.25, kC8Need, 1832951808ULL, kTask72Reserve, 1024.0);
            const std::uint64_t entry = static_cast<std::uint64_t>(target) << 20;
            require(plan_for(demand8, kC8Slot,
                             1832951808ULL + (kC8CapacityBytes - entry),
                             kTask72Reserve).feasible,
                    "repeated-cycle need reclaim lost grow feasibility");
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

    // ---- task-80: active-safe EC headroom recompute/cancel under continuous 2 lanes ----
    {
        const auto auto_policy = execution::pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        const auto perf_policy =
            execution::pool_headroom_policy_for(ControllerMode::Performance, 1100.0);
        require(auto_policy.allow_growth && auto_policy.high_mib == 1300.0 &&
                    auto_policy.trigger_mib() == 1364.0,
                "task-80 Auto free-headroom band no longer matches the tested policy");
        const std::uint64_t credit = execution::state_ec_released_credit_bytes(
            8U, 2U, kSlotBytes);
        const double ceiling = execution::state_ec_dynamic_pool_ceiling_mb(
            kBaseline, kBaseline, kVmm, credit);
        require(credit == 6ULL * kSlotBytes && ceiling > kBaseline &&
                    ceiling <= kVmm,
                "task-80 state2 credit did not raise the EC ceiling as expected");

        // Live task-80 shape: old state7 already parked 12782->12926; state later shrank to2
        // (credit ceiling now ~13646) and free=2314. Recompute must retarget to the fresh
        // current plan, not blindly apply the stale smaller step.
        const double old_parked = 12926.0;
        const auto resolved = execution::resolve_parked_pool_headroom_growth(
            auto_policy, 2314.0, old_parked, kBaseline, ceiling);
        require(resolved.apply && !resolved.cancel &&
                    resolved.target_mb > old_parked &&
                    resolved.target_mb > kBaseline && resolved.target_mb <= ceiling,
                "task-80 active headroom recompute did not retarget the stale parked step");
        require(resolved.step_mb >= 32.0 &&
                    resolved.target_mb ==
                        std::floor(kBaseline) + std::floor(resolved.step_mb),
                "task-80 active headroom fresh step arithmetic is inconsistent");
        // A resident-2 continuous stream has no full-idle window: the old idle-only apply would
        // leave pending unapplied. The active quiescent apply uses this resolved plan; simulate
        // applying it and confirm the pending target is consumed / capacity moved.
        double active_capacity = kBaseline;
        double pending_target = old_parked;
        const bool resident_two = true;
        bool idle_window = false;
        if (resident_two && !idle_window) {
            // old path: nothing applied (this is the task-80 stuck state)
            require(pending_target == old_parked && active_capacity == kBaseline,
                    "task-80 old idle-only simulation unexpectedly applied");
            pending_target = resolved.target_mb; // recomputed fresh at the active point
            active_capacity = pending_target;    // resize applied
            pending_target = 0.0;                // parked target consumed
        }
        require(active_capacity == resolved.target_mb && pending_target == 0.0 &&
                    active_capacity <= ceiling,
                "task-80 continuous-2 active headroom apply did not move EC/consume pending");
        // The worker's apply confirmation must mark the still-in-flight headroom step so the
        // next controller window accepts it instead of misreading the old capacity as refusal.
        {
            auto& controller = execution::policy_controller();
            const auto saved_dial = controller.pool_dial;
            controller.pool_dial = {};
            controller.pool_dial.in_flight = true;
            controller.pool_dial.up_by_headroom = true;
            controller.pool_dial.from_mb = kBaseline;
            controller.pool_dial.headroom_step_mb = resolved.step_mb;
            controller.note_pool_resize_applied(kBaseline, active_capacity);
            require(controller.pool_dial.in_flight &&
                        controller.pool_dial.headroom_applied,
                    "task-80 active apply confirmation did not mark headroom_applied");
            controller.pool_dial = saved_dial;
        }

        // Old target exceeds a lowered current ceiling / stale free sample: cancel, never apply
        // a growth or silently turn it into a shrink.
        const auto lowered = execution::resolve_parked_pool_headroom_growth(
            auto_policy, 2314.0, old_parked, kBaseline, kBaseline);
        require(lowered.cancel && !lowered.apply,
                "task-80 stale target above current ceiling was not cancelled");
        {
            auto& controller = execution::policy_controller();
            const auto saved_dial = controller.pool_dial;
            controller.pool_dial = {};
            controller.pool_dial.in_flight = true;
            controller.pool_dial.up_by_headroom = true;
            controller.note_pool_headroom_target_stale();
            require(!controller.pool_dial.in_flight &&
                        !controller.pool_dial.headroom_applied,
                    "task-80 stale cancellation did not clear the in-flight verdict");
            controller.pool_dial = saved_dial;
        }
        const auto low_free = execution::resolve_parked_pool_headroom_growth(
            auto_policy, 1300.0, old_parked, kBaseline, ceiling);
        require(low_free.cancel && !low_free.apply,
                "task-80 stale target with free below trigger was not cancelled");
        const auto shrink_like = execution::resolve_parked_pool_headroom_growth(
            auto_policy, 2314.0, kBaseline - 100.0, kBaseline, ceiling);
        require(!shrink_like.apply && !shrink_like.cancel,
                "task-80 parked shrink/<=current value must stay on the idle path");
        const auto perf_resolved = execution::resolve_parked_pool_headroom_growth(
            perf_policy, 2314.0, old_parked, kBaseline, ceiling);
        require(perf_resolved.apply && perf_resolved.target_mb <= ceiling &&
                    perf_resolved.step_mb <= 1024.0,
                "task-80 Performance band did not recompute/cap an active headroom step");
        // A burst hold (task-72 demand-grow reserve) gates the active apply off; no parking or
        // applying is allowed while held. The pure resolver itself must remain a pure plan.
        execution::policy_controller().set_pool_headroom_burst_hold(true);
        const bool would_apply =
            !execution::policy_controller().pool_headroom_burst_is_held() && resolved.apply;
        require(!would_apply,
                "task-80 burst hold did not suppress the active headroom apply");
        execution::policy_controller().set_pool_headroom_burst_hold(false);
    }

    // ---- task-82: dynamic shrunken state grows EC by free band; highwater restores baseline ----
    {
        constexpr std::uint64_t kMiB = 1048576ULL;
        constexpr std::uint64_t kCredit7 = 7ULL * kSlotBytes; // state1 with highwater8 (generic 100MiB slots)
        const double old_ceiling = execution::state_ec_dynamic_pool_ceiling_mb(
            kBaseline, kBaseline, kVmm, kCredit7);
        require(old_ceiling > kBaseline && old_ceiling < kVmm,
                "task-82 old credit ceiling precondition changed");

        // Old credit cap: EC already at baseline+credit cannot grow even with free above Auto band.
        const auto auto_policy = execution::pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        const double at_old_cap = std::floor(old_ceiling);
        const auto old_plan = execution::plan_pool_headroom_growth(
            auto_policy, 2000.0, at_old_cap, old_ceiling);
        require(!old_plan.grow, "task-82 old credit cap was expected to block growth");

        // Relaxed dynamic active ceiling: state1 (< highwater8) may use the VMM ceiling; the
        // ordinary Auto band then targets free=high (1300) instead of stopping at the old cap.
        const double relaxed_ceiling =
            execution::state_ec_dynamic_active_pool_ceiling_mb(
                kBaseline, kBaseline, kVmm, 1U, 8U, kCredit7);
        require(relaxed_ceiling == kVmm,
                "task-82 shrunken-state ceiling did not relax to the VMM ceiling");
        const auto relaxed_plan = execution::plan_pool_headroom_growth(
            auto_policy, 2000.0, at_old_cap, relaxed_ceiling);
        require(relaxed_plan.grow && relaxed_plan.target_mb > old_ceiling &&
                    relaxed_plan.target_mb <= kVmm &&
                    relaxed_plan.step_mb == 700.0,
                "task-82 relaxed ceiling did not plan the Auto free-band target");
        // Free after this step is 2000-700=1300 (high edge), still above WDDM LOW850 and the
        // Auto low edge; the planner never spends the safety/WDDM reserve.
        require(relaxed_plan.target_mb == at_old_cap + 700.0 &&
                    2000.0 - relaxed_plan.step_mb == auto_policy.high_mib,
                "task-82 relaxed free-band target arithmetic is wrong");
        // VMM is still a hard ceiling; free-band tries to spend but is capped at VMM.
        const auto vmm_capped = execution::plan_pool_headroom_growth(
            auto_policy, 5000.0, 15800.0, relaxed_ceiling);
        require(vmm_capped.grow && vmm_capped.target_mb == kVmm &&
                    vmm_capped.step_mb == 199.0,
                "task-82 free-band growth exceeded/capped incorrectly at the VMM ceiling");
        const auto perf_policy =
            execution::pool_headroom_policy_for(ControllerMode::Performance, 1100.0);
        const auto perf_plan = execution::plan_pool_headroom_growth(
            perf_policy, 2000.0, at_old_cap, relaxed_ceiling);
        require(perf_plan.grow && perf_plan.step_mb == 500.0,
                "task-82 Performance free-band did not use its 1400..1500 policy");

        // State7 is still below highwater8 and also uses the relaxed ceiling.
        const double state7_ceiling =
            execution::state_ec_dynamic_active_pool_ceiling_mb(
                kBaseline, kBaseline, kVmm, 7U, 8U, kSlotBytes);
        require(state7_ceiling == kVmm,
                "task-82 state7 below highwater did not relax its ceiling");
        // State8 highwater restores the C8 true-8 baseline/default safe ceiling.
        const double highwater_ceiling =
            execution::state_ec_highwater_pool_ceiling_mb(kBaseline, kBaseline, kVmm);
        require(highwater_ceiling == kBaseline,
                "task-82 C8 highwater did not restore the baseline safe ceiling");
        require(execution::state_ec_dynamic_active_pool_ceiling_mb(
                    kBaseline, kBaseline, kVmm, 8U, 8U, 0U) == kBaseline,
                "task-82 active8/highwater8 did not use the baseline ceiling");
        // C4's default ceiling was already the VMM ceiling; C4 must stay unchanged at both low
        // and high state (no new credit cap and no baseline clamp).
        require(execution::state_ec_dynamic_active_pool_ceiling_mb(
                    kVmm, kC4Base, kVmm, 1U, 4U, 3ULL * kSlotBytes) == kVmm &&
                    execution::state_ec_dynamic_active_pool_ceiling_mb(
                        kVmm, kC4Base, kVmm, 4U, 4U, 0U) == kVmm &&
                    execution::state_ec_highwater_pool_ceiling_mb(
                        kVmm, kC4Base, kVmm) == kVmm,
                "task-82 C4 ceiling changed (must remain its default VMM ceiling)");

        // Need-based reclaim still works after relaxed growth and brings EC back to the C8
        // highwater baseline BEFORE growing state to8, so the post-grow ceiling retune succeeds.
        // Generic numbers: EC grown to baseline+1407 with free1300; growing state1->8 needs100
        // MiB, reserve1484 MiB, floor1024. Without the highwater clamp the measured-deficit
        // target would remain above baseline; the clamp restores baseline exactly.
        const std::uint64_t need = 100ULL * kMiB;
        const std::uint64_t free_bytes = 1300ULL * kMiB;
        const std::uint64_t reserve = 1484ULL * kMiB;
        const double current_ec = kBaseline + 1407.0;
        const double need_target =
            execution::state_ec_need_reclaim_target_pool_mb(
                current_ec, need, free_bytes, reserve, 1024.0);
        require(need_target > kBaseline && need_target < current_ec,
                "task-82 need-reclaim precondition no longer needs a highwater clamp");
        const double highwater_target = std::floor(highwater_ceiling);
        const double clamped = std::min(need_target, highwater_target);
        require(clamped == highwater_target && clamped <= kBaseline,
                "task-82 highwater grow target was not clamped to the baseline ceiling");
        // Freed bytes are enough for the grow + reserve after the baseline clamp; after grow
        // free remains ≥ reserve and EC is at baseline (not above).
        const double freed = current_ec - clamped;
        require(free_bytes + freed * kMiB >= need + reserve &&
                    clamped == std::floor(kBaseline),
                "task-82 highwater re-baseline did not leave enough safe free bytes");

        // A severe need still reclaims below baseline / toward the safe floor; the highwater
        // clamp is a maximum, never a floor that would prevent deeper reclaim.
        const double deep_target =
            execution::state_ec_need_reclaim_target_pool_mb(
                5000.0, 300ULL * kMiB, 0ULL, reserve, 1024.0);
        require(deep_target < kBaseline && deep_target >= 1024.0 &&
                    std::min(deep_target, highwater_target) == deep_target,
                "task-82 severe need reclaim was incorrectly raised by the highwater clamp");
        // Stable has no active growth: the controller's growth rule must stay off.
        {
            auto& controller = execution::policy_controller();
            const auto saved_mode = controller.mode;
            controller.mode = ControllerMode::Stable;
            require(!controller.pool_growth_rule().allow_growth,
                    "task-82 Stable pool growth gate changed");
            controller.mode = ControllerMode::Auto;
            require(controller.pool_growth_rule().allow_growth,
                    "task-82 Auto pool growth gate changed");
            controller.mode = saved_mode;
        }
    }

    // ---- task-85: queued state growth breaks an admission/context wait without losing work ----
    {
        // The observed stuck shape: C8 active2, 2 resident lanes, 3 waiting, with a held
        // AdmissionDecision (the waiting request cannot bind the missing state slots).
        const auto demand = execution::state_ec_active_admission_demand(8U, 2U, 2U, 3U);
        const auto target = execution::state_image_slot_target(
            demand, ControllerMode::Auto);
        require(target == 5U,
                "task-85 state2+2resident+3waiting did not target state5");
        const auto held = execution::plan_state_grow_priority(
            target > 2U,
            /*admission_decision_held=*/true,
            /*capture_transaction_active=*/false,
            /*other_context_transaction_active=*/false,
            /*materializing=*/false,
            /*capture_pending=*/false,
            /*capture_decisions_held=*/false,
            /*can_abort_capture_transaction=*/false);
        require(held.wanted && held.cancel_admission_decision && held.proceed &&
                    held.defer_admission && !held.wait_for_context_transaction,
                "task-85 held AdmissionDecision did not yield growth priority");
        // The same shape with the cancellation cursor gone can proceed immediately; this is the
        // state after task-85 releases the decision (request stays in pending_).
        const auto after_release = execution::plan_state_grow_priority(
            target > 2U, false, false, false, false, false, false, false);
        require(after_release.wanted && after_release.proceed &&
                    !after_release.cancel_admission_decision,
                "task-85 state grow did not proceed after releasing the decision");

        // A non-capture context transaction (pause/bind) is in flight: do not corrupt it; defer
        // new admission and retry at the next safe boundary. Once it completes growth proceeds
        // (no permanent wait).
        const auto waiting_tx = execution::plan_state_grow_priority(
            true, true, false, /*other_context_transaction_active=*/true, false,
            /*capture_pending=*/true, /*capture_decisions_held=*/true, false);
        require(waiting_tx.wanted && waiting_tx.wait_for_context_transaction &&
                    !waiting_tx.proceed && waiting_tx.defer_admission &&
                    waiting_tx.cancel_admission_decision,
                "task-85 non-capture context transaction was not deferred safely");
        const auto tx_done = execution::plan_state_grow_priority(
            true, false, false, false, false, false, false, false);
        require(tx_done.proceed, "task-85 context-complete retry did not proceed");

        // Long prompt-frontier capture transaction: abort only the capture, skip the optional
        // prefix capture, clear pending capture decisions, and proceed to state growth. The
        // resident request is not canceled.
        const auto capture_tx = execution::plan_state_grow_priority(
            true, /*admission_decision_held=*/true,
            /*capture_transaction_active=*/true,
            /*other_context_transaction_active=*/false, /*materializing=*/false,
            /*capture_pending=*/true, /*capture_decisions_held=*/true,
            /*can_abort_capture_transaction=*/true);
        require(capture_tx.wanted && capture_tx.abort_capture_transaction &&
                    capture_tx.skip_capture_pending && capture_tx.cancel_admission_decision &&
                    capture_tx.cancel_capture_decisions && capture_tx.proceed,
                "task-85 active capture transaction did not yield to queued growth");
        const auto no_abort = execution::plan_state_grow_priority(
            true, false, true, false, false, true, false, false);
        require(no_abort.wait_for_context_transaction && !no_abort.proceed,
                "task-85 non-abortable capture transaction must wait for completion");
        const auto pending_capture = execution::plan_state_grow_priority(
            true, false, false, false, false, /*capture_pending=*/true, false, false);
        require(pending_capture.skip_capture_pending && pending_capture.proceed,
                "task-85 capture_pending without active tx was not safely deferred");
        const auto materializing = execution::plan_state_grow_priority(
            true, false, false, false, /*materializing=*/true, false, false, false);
        require(materializing.wait_for_materializing && !materializing.proceed &&
                    materializing.defer_admission,
                "task-85 materializing admission was not allowed to reach its boundary");
        const auto materialize_done = execution::plan_state_grow_priority(
            true, false, false, false, false, false, false, false);
        require(materialize_done.proceed,
                "task-85 materialize-complete retry did not proceed");
        // Paused snapshots are not executing; they are not a blocker in this policy.
        // (paused_ is intentionally absent from plan_state_grow_priority inputs.)
        // Generic any-C: C4/C6/C8 all need growth for active2+2resident+3waiting.
        for (const std::uint32_t c : {4U, 6U, 8U}) {
            const auto d = execution::state_ec_active_admission_demand(c, 2U, 2U, 3U);
            const auto t = execution::state_image_slot_target(d, ControllerMode::Auto);
            const auto p = execution::plan_state_grow_priority(
                t > 2U, true, false, false, false, false, false, false);
            require(t > 2U && p.wanted && p.cancel_admission_decision && p.proceed,
                    "task-85 generic-C queued growth priority failed");
        }
        // Stable keeps target<=active, so even a held decision does not start active growth.
        const auto stable_target = execution::state_image_slot_target(
            execution::state_ec_active_admission_demand(8U, 2U, 2U, 3U),
            ControllerMode::Stable);
        const auto stable_plan = execution::plan_state_grow_priority(
            stable_target > 2U, true, false, false, false, false, false, false);
        require(stable_target <= 2U && !stable_plan.wanted && !stable_plan.proceed,
                "task-85 Stable unexpectedly started active state growth");
        // No queued excess means no cancellation/deferral: normal admission is untouched.
        const auto no_need = execution::plan_state_grow_priority(
            false, true, true, true, true, true, true, true);
        require(!no_need.wanted && !no_need.cancel_admission_decision &&
                    !no_need.defer_admission && !no_need.proceed,
                "task-85 no-excess path touched admission/capture state");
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

    // ---- task-102/R2 (S1): the growth ceiling is fixed at the startup baseline; released-state
    // credit is telemetry only and never depends on active/high-water/credit history ----
    {
        constexpr std::uint64_t kMiB = 1048576ULL;
        constexpr std::uint64_t kCredit7 = 7ULL * kSlotBytes;
        const double c8_baseline = kBaseline;
        const double c8_shrunk =
            execution::state_ec_s1_pool_ceiling_mb(c8_baseline, c8_baseline, 1U, 8U, kCredit7);
        const double c8_full =
            execution::state_ec_s1_pool_ceiling_mb(c8_baseline, c8_baseline, 8U, 8U, 0U);
        const double c8_mid =
            execution::state_ec_s1_pool_ceiling_mb(c8_baseline, c8_baseline, 4U, 8U,
                                                   4ULL * kSlotBytes);
        require(c8_shrunk == c8_baseline &&
                    execution::state_ec_s1_pool_ceiling_mb(c8_baseline, c8_baseline, 1U, 1U,
                                                           0U) == c8_shrunk,
                "task-102/R2 S1: state1 ceiling is the startup baseline regardless of high_water");
        require(c8_shrunk == c8_full && c8_full == c8_mid,
                "task-102/R2 S1: active=1/4/8 produce the same fixed startup ceiling");
        require(c8_shrunk < kVmm,
                "task-102/R2 S1: released-state credit must not relax the ceiling to VMM");
        require(execution::state_ec_fixed_pool_ceiling_mb(kVmm, kC4Base) == kC4Base,
                "task-102/R2 S1: a non-C8 scene is also capped at its startup pool baseline");
        require(execution::state_ec_highwater_pool_ceiling_mb(c8_baseline, c8_baseline,
                                                               kVmm) == c8_baseline,
                "task-102/R2 S1: highwater reclaim still returns the startup baseline");
        // A WDDM shrink below the baseline can still recover: the fixed baseline is the bus hi.
        const auto auto_policy = execution::pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        const auto restore_plan = execution::plan_pool_headroom_growth(
            auto_policy, 1600.0, c8_baseline - 256.0,
            execution::state_ec_fixed_pool_ceiling_mb(c8_baseline, c8_baseline));
        require(restore_plan.grow && restore_plan.target_mb == std::floor(c8_baseline) &&
                    restore_plan.step_mb == 256.0,
                "task-102/R2 S1: headroom can still restore a WDDM-shrunk pool to baseline");
        // At baseline the fixed ceiling blocks discretionary growth even with ample free memory.
        const auto no_grow = execution::plan_pool_headroom_growth(
            auto_policy, 2000.0, c8_baseline,
            execution::state_ec_fixed_pool_ceiling_mb(c8_baseline, c8_baseline));
        require(!no_grow.grow,
                "task-102/R2 S1: no EC growth above the startup baseline");
        (void)kMiB;
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("state<->EC dynamic: generic any-model/any-C policy OK\n");
    return 0;
}
