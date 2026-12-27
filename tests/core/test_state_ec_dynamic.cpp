// task-58: host checks for C8 true-8 state<->EC dynamic policy. Pure host arithmetic/policy
// (controller_recipe.h + expert_path_control.h); no device, model, worker or live process.
//
// C8 true-8 seeds 8 StateImages / EC12800. Auto/Performance may idle shrink 8 -> 4 (at least
// half kept), credit only the released StateImage bytes to the expert-pool growth ceiling, and
// on a new burst let the existing admission-pre grow path reclaim an already-grown EC back to
// its startup baseline before growing state back. Stable, C4/C1/C2, QSA/window and merged
// prefill are not part of this policy.

#include "core/controller_recipe.h"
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
    using ninfer::ControllerRecipeStartup;
    using ninfer::ControllerRecipeVariant;

    ControllerRecipeStartup c8{};
    c8.applied = true;
    c8.variant = ControllerRecipeVariant::Q4Native;
    c8.concurrency = 8;
    c8.state_image_slots = 8;

    // ---- eligibility: C8 true-8 Auto/Performance only ----
    require(ninfer::controller_recipe_c8_state_ec_dynamic_eligible(c8, ControllerMode::Auto, 8, 8),
            "C8 true-8 Auto is not eligible");
    require(ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8, ControllerMode::Performance, 8, 8),
            "C8 true-8 Performance is not eligible");
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8, ControllerMode::Stable, 8, 8),
            "Stable must not actively shrink/credit C8 state");
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8, ControllerMode::Auto, 4, 8),
            "operator state-slot override below 8 must opt out");
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8, ControllerMode::Auto, 8, 6),
            "max state slots below true-8 must opt out");
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8, ControllerMode::Auto, 9, 16),
            "a non-true-8 active slot count (operator override) must opt out");
    auto c4 = c8;
    c4.concurrency = 4;
    c4.state_image_slots = 4;
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c4, ControllerMode::Auto, 4, 4),
            "C4 must not enter the C8 state<->EC path");
    auto c8_low = c8;
    c8_low.state_image_slots = 1;
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                c8_low, ControllerMode::Auto, 1, 8),
            "C8 low (state1) must not enter the C8 state<->EC path");
    auto not_applied = c8;
    not_applied.applied = false;
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                not_applied, ControllerMode::Auto, 8, 8),
            "non-applied recipe must not enter the C8 state<->EC path");
    auto precision = c8;
    precision.variant = ControllerRecipeVariant::Precision;
    require(!ninfer::controller_recipe_c8_state_ec_dynamic_eligible(
                precision, ControllerMode::Auto, 8, 8),
            "non-q4native variant must not enter the C8 state<->EC path");

    // ---- idle tail shrink: 8 -> 4 after low-demand idle + cooldown, never below half ----
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 4, 20000, 60000) == 4,
            "idle 8-slot true-8 with low demand did not target the kept half (4)");
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 0, 25000, 60001) == 4,
            "long idle low-demand true-8 did not target 4");
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 4, 19999, 60000) == 8,
            "idle shrink fired before the idle delay");
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 4, 20000, 59999) == 8,
            "idle shrink fired before the cooldown since the last state change");
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 5, 25000, 120000) == 8,
            "a demand window that needed >4 lanes must not shrink");
    require(execution::state_ec_idle_shrink_target(true, 8, 8, 8, 25000, 120000) == 8,
            "a full C8 demand window must not shrink");
    require(execution::state_ec_idle_shrink_target(true, 4, 8, 0, 120000, 120000) == 4,
            "state already at the kept half moved");
    require(execution::state_ec_idle_shrink_target(false, 8, 8, 0, 120000, 120000) == 8,
            "ineligible mode/scene was shrunk");
    require(execution::state_ec_idle_shrink_target(true, 8, 6, 0, 120000, 120000) == 8,
            "a non-true-8 max slot count was shrunk");
    require(execution::state_ec_idle_shrink_target(true, 5, 8, 4, 25000, 120000) == 4,
            "an eligible above-half state did not shrink to the kept half");

    // ---- released bytes credit + EC ceiling ----
    constexpr std::uint64_t kBytesPerBaseSlot = 149782528ULL; // 2 * ~74.9 MB slot block
    require(execution::state_ec_released_credit_bytes(8, 4, kBytesPerBaseSlot) ==
                4ULL * kBytesPerBaseSlot,
            "8->4 did not credit exactly four base-slot byte blocks");
    require(execution::state_ec_released_credit_bytes(8, 8, kBytesPerBaseSlot) == 0,
            "state8 must have zero credit");
    require(execution::state_ec_released_credit_bytes(8, 5, kBytesPerBaseSlot) ==
                3ULL * kBytesPerBaseSlot,
            "partial state grow must shrink the credit from live active slots");
    require(execution::state_ec_released_credit_bytes(8, 4, 0) == 0,
            "zero bytes-per-slot must credit zero");
    require(execution::state_ec_released_credit_bytes(4, 5, kBytesPerBaseSlot) == 0,
            "credit cannot go negative above startup slots");

    constexpr double kBaselinePool = 12750.25; // EC12800 named pool (capacity MiB)
    constexpr double kVmmCeiling = 15999.0;
    const double credit_mb = static_cast<double>(4ULL * kBytesPerBaseSlot) / 1048576.0;
    const double credited = execution::state_ec_pool_ceiling_mb(
        kBaselinePool, kVmmCeiling, 4ULL * kBytesPerBaseSlot);
    require(credited > kBaselinePool && credited <= kBaselinePool + credit_mb + 1e-9,
            "8->4 credit did not raise the EC ceiling by only the released bytes");
    require(execution::state_ec_pool_ceiling_mb(kBaselinePool, kVmmCeiling, 0) == kBaselinePool,
            "zero state credit must restore the startup/baseline EC ceiling");
    require(execution::state_ec_pool_ceiling_mb(kBaselinePool, kVmmCeiling,
                                                8ULL * 1024ULL * 1024ULL * 1024ULL) == kVmmCeiling,
            "state credit exceeded the VMM ceiling");
    require(execution::state_ec_pool_ceiling_mb(0.0, kVmmCeiling, 4ULL * kBytesPerBaseSlot) ==
                kVmmCeiling,
            "unknown baseline should not fabricate a ceiling");
    // The ordinary Auto headroom band still decides whether/how far to grow: after an idle
    // shrink the freed bytes raise free to ~2126 MiB, and the same [1200,1300] band may step
    // only up to the credited ceiling (no rule change, no growth beyond released state bytes).
    {
        const auto band = execution::pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        const auto grow = execution::plan_pool_headroom_growth(
            band, /*free_mib=*/2126.0, kBaselinePool, credited);
        require(grow.grow && grow.target_mb <= credited + 1e-9 &&
                    grow.target_mb > kBaselinePool,
                "Auto headroom band did not grow within the state-credit ceiling");
        require(!execution::plan_pool_headroom_growth(
                     band, /*free_mib=*/1554.0, kBaselinePool, kBaselinePool)
                     .grow,
                "zero-credit C8 baseline must still block Auto idle pool growth");
    }

    // task-58 demand-aware grow: after an idle shrink to 4 kept slots, queued 1..4 must NOT
    // grow (otherwise every single low-concurrency request would undo the shrink 4->5 and
    // churn EC/graphs). Only queued >4 grows state; 8 queued targets the full state8.
    const auto one_queued = execution::state_ec_dynamic_admission_demand(8, 4, 1);
    require(execution::state_image_slot_target(one_queued, ControllerMode::Auto) == 1,
            "C8 dynamic queued=1 did not ask for only one slot");
    require(!execution::plan_state_image_elastic(
                 one_queued, ControllerMode::Auto, kBytesPerBaseSlot, 0, 0,
                 4ULL * kBytesPerBaseSlot, 0)
                 .grow,
            "C8 dynamic queued=1 would undo the idle shrink to 4");
    const auto four_queued = execution::state_ec_dynamic_admission_demand(8, 4, 4);
    require(execution::state_image_slot_target(four_queued, ControllerMode::Auto) == 4 &&
                !execution::plan_state_image_elastic(
                     four_queued, ControllerMode::Auto, kBytesPerBaseSlot, 0, 0,
                     4ULL * kBytesPerBaseSlot, 0)
                     .grow,
            "C8 dynamic queued=4 must stay at the kept state4");
    const auto five_queued = execution::state_ec_dynamic_admission_demand(8, 4, 5);
    require(execution::state_image_slot_target(five_queued, ControllerMode::Auto) == 8,
            "C8 dynamic queued=5 did not jump straight to state8");
    const auto eight_queued = execution::state_ec_dynamic_admission_demand(8, 4, 8);
    require(execution::state_image_slot_target(eight_queued, ControllerMode::Auto) == 8,
            "C8 dynamic queued=8 did not target state8");
    // Existing task-39 admission-pre demand is deliberately unchanged for C4/other scenes.
    const auto old_demand = execution::admission_pre_state_image_demand(8, 1, 1, false);
    require(execution::state_image_slot_target(old_demand, ControllerMode::Auto) == 2,
            "task-39 active+queued admission-pre demand changed for non-C8-dynamic scenes");

    // The existing admission-pre grow plan can use only the released state credit (expert
    // reclaimable bytes), with QSA releasable still zero: 4 active -> 8 target with no free
    // headroom is feasible only when the 4-slot byte credit is offered back.
    const auto demand = eight_queued;
    require(demand.admission_shortfall == 0 && demand.waiting_lanes == 8,
            "C8 dynamic admission-pre burst demand is not 8 queued lanes");
    const auto funded = execution::plan_state_image_elastic(
        demand, ControllerMode::Auto, kBytesPerBaseSlot, /*free=*/0,
        /*qsa_releasable=*/0, /*expert_releasable=*/4ULL * kBytesPerBaseSlot, /*reserve=*/0);
    require(funded.grow && funded.target_slots == 8 && funded.feasible &&
                funded.qsa_release_bytes == 0 &&
                funded.expert_release_bytes == 4ULL * kBytesPerBaseSlot,
            "state credit did not fund the 4->8 admission-pre grow without touching QSA");
    const auto unfunded = execution::plan_state_image_elastic(
        demand, ControllerMode::Auto, kBytesPerBaseSlot, /*free=*/0,
        /*qsa_releasable=*/0, /*expert_releasable=*/0, /*reserve=*/0);
    require(unfunded.grow && !unfunded.feasible,
            "a zero-credit zero-free 4->8 grow must defer, not silently shrink/skip");
    const auto stable = execution::plan_state_image_elastic(
        demand, ControllerMode::Stable, kBytesPerBaseSlot, /*free=*/0,
        /*qsa_releasable=*/0, /*expert_releasable=*/4ULL * kBytesPerBaseSlot, /*reserve=*/0);
    require(!stable.grow, "Stable must not grow state images from a burst");

    // task-60: reproduce task-59's exact post-reclaim failures (queued7/free2004.0 MB,
    // queued8/free2034.1 MB) and verify the state-credit grow budget succeeds. Live geometry:
    // 2 passes per base slot -> 150,994,944 B/base, 75,497,472 B/pass-shard; WDDM high=1100 MiB.
    {
        constexpr std::size_t kLiveBaseSlotBytes = 150994944ULL;
        constexpr std::size_t kLiveShardBytes = 75497472ULL;
        constexpr std::size_t kHighBytes = 1100ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMarginBytes = 64ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kFree7 = 2004111360ULL; // task-59 queued=7 after EC reclaim
        constexpr std::size_t kFree8 = 2034135040ULL; // task-59 queued=8 after EC reclaim
        constexpr std::size_t kNeed7 = 452984832ULL;  // 3 base slots
        constexpr std::size_t kNeed8 = 603979776ULL;  // 4 base slots

        // The task-59 queued=7 log was from the old queued-count target7 (3 slots, 432 MiB).
        execution::StateImageDemand legacy7;
        legacy7.max_slots = 8;
        legacy7.active_slots = 4;
        legacy7.waiting_lanes = 7;
        const auto d7 = execution::state_ec_dynamic_admission_demand(8, 4, 7);
        require(execution::state_image_slot_target(legacy7, ControllerMode::Auto) == 7,
                "task-60 legacy queued7 target7 simulation wrong");
        require(execution::state_image_slot_target(d7, ControllerMode::Auto) == 8,
                "task-60 queued7 did not jump straight to state8");
        const auto d8 = execution::state_ec_dynamic_admission_demand(8, 4, 8);
        require(execution::state_image_slot_target(d8, ControllerMode::Auto) == 8,
                "task-60 queued8 did not target state8");

        // Old reserve (pending + C = 15/16 shards) reproduces the reported deferral exactly.
        const auto old_reserve7 = execution::state_image_grow_reserve_bytes(
            /*state_ec_dynamic=*/false, 1100.0, kLiveShardBytes, 7, 8);
        const auto old_reserve8 = execution::state_image_grow_reserve_bytes(
            /*state_ec_dynamic=*/false, 1100.0, kLiveShardBytes, 8, 8);
        require(old_reserve7 == kHighBytes + 15ULL * kLiveShardBytes + kMarginBytes,
                "task-60 legacy reserve7 arithmetic changed");
        require(old_reserve8 == kHighBytes + 16ULL * kLiveShardBytes + kMarginBytes,
                "task-60 legacy reserve8 arithmetic changed");
        const auto old7 = execution::plan_state_image_elastic(
            legacy7, ControllerMode::Auto, kLiveBaseSlotBytes, kFree7, 0, 0, old_reserve7);
        const auto old8 = execution::plan_state_image_elastic(
            d8, ControllerMode::Auto, kLiveBaseSlotBytes, kFree8, 0, 0, old_reserve8);
        require(old7.grow && old7.bytes_needed == kNeed7 && old7.bytes_free == 0 &&
                    !old7.feasible,
                "task-60 old reserve did not reproduce queued7 grow deferral");
        require(old8.grow && old8.bytes_needed == kNeed8 && old8.bytes_free == 0 &&
                    !old8.feasible,
                "task-60 old reserve did not reproduce queued8 grow deferral");

        // New dynamic state-credit reserve: high + 64 + ONE shard (not pending+C). Both task-59
        // bursts become feasible without touching QSA, after the EC reclaim to baseline.
        const auto dynamic_reserve7 = execution::state_image_grow_reserve_bytes(
            /*state_ec_dynamic=*/true, 1100.0, kLiveShardBytes, 7, 8);
        const auto dynamic_reserve8 = execution::state_image_grow_reserve_bytes(
            /*state_ec_dynamic=*/true, 1100.0, kLiveShardBytes, 8, 8);
        require(dynamic_reserve7 == kHighBytes + kLiveShardBytes + kMarginBytes,
                "task-60 dynamic reserve7 is not high + one shard + 64 MiB");
        require(dynamic_reserve8 == dynamic_reserve7,
                "task-60 dynamic reserve still scales with pending (double count)");
        require(dynamic_reserve7 < old_reserve7 && dynamic_reserve8 < old_reserve8,
                "task-60 dynamic reserve did not remove the over-count");

        const auto grow7 = execution::plan_state_image_elastic(
            d7, ControllerMode::Auto, kLiveBaseSlotBytes, kFree7, 0, 0, dynamic_reserve7);
        require(grow7.grow && grow7.target_slots == 8 && grow7.feasible &&
                    grow7.bytes_needed == kNeed8 && grow7.qsa_release_bytes == 0 &&
                    grow7.expert_release_bytes == 0,
                "task-60 queued7/free2004 grow to state8 is still infeasible after EC reclaim");
        require(kFree7 - grow7.bytes_needed > kHighBytes + kMarginBytes,
                "task-60 queued7 grow would not leave free above WDDM high + 64 MiB");
        const auto grow8 = execution::plan_state_image_elastic(
            d8, ControllerMode::Auto, kLiveBaseSlotBytes, kFree8, 0, 0, dynamic_reserve8);
        require(grow8.grow && grow8.target_slots == 8 && grow8.feasible &&
                    grow8.bytes_needed == kNeed8 && grow8.qsa_release_bytes == 0 &&
                    grow8.expert_release_bytes == 0,
                "task-60 queued8/free2034 grow is still infeasible after EC reclaim");
        require(kFree8 - grow8.bytes_needed > kHighBytes + kMarginBytes,
                "task-60 queued8 grow would not leave free above WDDM high + 64 MiB");
        require(kFree7 - grow7.bytes_needed > dynamic_reserve7 &&
                    kFree8 - grow8.bytes_needed > dynamic_reserve8,
                "task-60 post-grow free does not cover the dynamic reserve (high+shard+64)");

        // A dynamic grow that still lacks real free remains refused (guard stays real): half the
        // queued8 free cannot cover the 4-slot need above high + one shard + 64.
        const auto starved = execution::plan_state_image_elastic(
            d8, ControllerMode::Auto, kLiveBaseSlotBytes, kFree8 / 2, 0, 0, dynamic_reserve8);
        require(starved.grow && !starved.feasible,
                "task-60 dynamic reserve stopped guarding against genuinely insufficient free");
    }

    // task-62: idle tail cleanup ladder and a simulated repeat 8->4->8->4 cycle. After a burst,
    // retained checkpoints can hold tail StateImage device slots; the first cleanup drops
    // host-backed checkpoint Device replicas (Host replicas stay), and only if that is not
    // enough releases retained context checkpoint handles (device-only checkpoints).
    {
        using Step = execution::StateEcTailCleanupStep;
        require(execution::state_ec_tail_cleanup_step(true, 2, true) == Step::None,
                "task-62 shrinkable tail must not run cleanup");
        require(execution::state_ec_tail_cleanup_step(false, 2, true) ==
                    Step::DropHostBackedDeviceReplicas,
                "task-62 pinned tail must first drop host-backed checkpoint Device replicas");
        require(execution::state_ec_tail_cleanup_step(false, 0, true) ==
                    Step::ReleaseRetainedContextHandles,
                "task-62 no droppable replicas must then release retained context handles");
        require(execution::state_ec_tail_cleanup_step(false, 0, false) == Step::Blocked,
                "task-62 no cleanup left must defer, not touch live/resident state");

        struct FakeTail {
            std::uint32_t active = 8;
            bool tail_occupied = false; // retained checkpoint Device slot(s) in tail
            std::uint32_t host_backed_device_replicas = 0;
            bool retained_context_handles = false;
            std::uint32_t host_replicas_kept = 0;
        } tail;
        const auto cleanup_step = [&] {
            return execution::state_ec_tail_cleanup_step(
                !tail.tail_occupied, tail.host_backed_device_replicas,
                tail.retained_context_handles);
        };
        // Cycle 1: a host-backed retained checkpoint occupies the tail. Drop only its Device
        // replica; the Host replica remains authoritative and the 8->4 shrink succeeds.
        tail.tail_occupied = true;
        tail.host_backed_device_replicas = 2;
        tail.retained_context_handles = true;
        tail.host_replicas_kept = 2;
        require(cleanup_step() == Step::DropHostBackedDeviceReplicas,
                "task-62 cycle1 did not choose Device-replica drop");
        tail.host_backed_device_replicas = 0;
        tail.tail_occupied = false;
        require(cleanup_step() == Step::None && tail.host_replicas_kept == 2,
                "task-62 cycle1 drop did not free the tail while retaining Host replicas");
        require(execution::state_ec_idle_shrink_target(true, tail.active, 8, 0, 20000, 60000) == 4,
                "task-62 cycle1 idle target is not state4");
        tail.active = 4;
        // Grow back to 8 (the burst), then leave a device-only retained checkpoint in the tail.
        tail.active = 8;
        tail.tail_occupied = true;
        tail.retained_context_handles = true;
        require(cleanup_step() == Step::ReleaseRetainedContextHandles,
                "task-62 cycle2 did not choose retained-context release");
        tail.retained_context_handles = false;
        tail.tail_occupied = false;
        require(cleanup_step() == Step::None,
                "task-62 cycle2 retained-context release did not free the tail");
        require(execution::state_ec_idle_shrink_target(true, tail.active, 8, 0, 20000, 60000) == 4,
                "task-62 repeated cycle did not target state4 again");
        tail.active = 4;
        // Grow back once more: the repeat shrink state machine is reusable, not one-shot.
        tail.active = 8;
        require(execution::state_ec_idle_shrink_target(true, tail.active, 8, 0, 20000, 60000) == 4,
                "task-62 third-cycle shrink target is not reusable");
    }

    // task-58: retuning the expert_pool_mb ceiling must keep the live value and applier; the
    // controller's headroom dial reads hi_of() on its next window.
    {
        execution::ParamBus bus;
        bus.attach_applier("expert_pool_mb", kBaselinePool, 1024.0, kBaselinePool,
                           [](double) { return true; });
        require(bus.hi_of("expert_pool_mb") == kBaselinePool,
                "param bus baseline expert_pool_mb ceiling wrong");
        require(bus.retune_hi("expert_pool_mb", credited),
                "param bus retune_hi rejected the state credit ceiling");
        require(bus.hi_of("expert_pool_mb") == credited,
                "param bus hi_of did not return the retuned ceiling");
        require(bus.get("expert_pool_mb") == kBaselinePool,
                "param bus retune_hi changed the live pool value");
        require(!bus.retune_hi("expert_pool_mb", 1.0),
                "param bus retune_hi accepted a hi below the registered lo");
        require(!bus.retune_hi("unknown_task58_param", credited),
                "param bus retune_hi accepted an unknown parameter");
        require(bus.retune_hi("expert_pool_mb", kBaselinePool),
                "param bus retune_hi could not restore the baseline ceiling");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("state<->EC dynamic: C8 true-8 policy OK\n");
    return 0;
}
