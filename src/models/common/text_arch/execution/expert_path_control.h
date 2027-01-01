#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <span>
#include <vector>

#include "core/transfer.h"

// port (sm_89): the runtime policy controller - the one place that decides how a running instance
// serves experts, whether it prefetches, whether it may capture graphs, whether it keeps a frozen
// set, and (v8 9.3) how many lanes the scheduler may fill. Every decision is taken from
// measurement; none is keyed on a pool size or a GiB figure.
//
// Why: the same 12 GiB pool serves a converged set at 0.05 misses a layer and a cold one at 2.2.
// A size number describes two different machines, so a threshold on it is a guess wearing a
// constant's clothes.
//
// The plan already names what this drives (v6 section 7, runtime console):
//
//   actuator     plan id   changes                                  guardrail (v6 section 6)
//   -----------  --------  ---------------------------------------  ---------------------------
//   expert path  E5/O1     host upload vs device-side serving      cost model, see below
//   prefetch     D1-D5     queue on/off, window budget              usefulness < 10% -> off
//   layer graph  GH3/GH4   capture whole layers or not              capturable < 90% -> off
//   frozen set   B1-B5     freeze the placement set or not          no_miss < 99%    -> off
//   concurrency  v8 9.3    serial vs multi-lane admission          static < 80% -> serial
//
// Each actuator follows the same shape: observe, compare against a rule, require a run of agreeing
// layers, then act - recording the throughput at the moment of acting, so a change that costs more
// than it buys is reverted and that actuator is parked for a while.
//
// Until an actuator is wired into the kernels it reports "(shadow)": it prints what it would do and
// why, and changes nothing.
//
// v8 section 12, first phase: the three deployment modes. "mode" is WHO the controller optimizes
// for, not which rules it may read (v8 12.4: the lambda follows the SLO mode):
//
//   auto         three measured criteria live, 3% revert protection, balanced lambda.
//   stable       the freeze criterion is kept; the concurrency actuator only lowers - static<80
//                goes serial immediately (no 32-layer ramp) and never rises back, so a bad serial
//                is not un-done either: the operator chose latency over throughput.
//   performance  the concurrency rise may cost up to 5% before it is reverted, and the prefetch
//                actuator re-explores once its park expires instead of idling at a usefulness of
//                zero forever.
//
// The mode is a deployment choice read once at startup (core/controller_mode.h); NINFER_CONTROLLER_
// MODE and the serve/CLI --controller-mode flag are its initial-value channels only.

#include "core/controller_mode.h"
#include "models/common/text_arch/execution/param_bus.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>

namespace ninfer::models::text_arch::execution {

struct PolicySignals {
    double fetch_us             = 0.0; // host waiting for this layer's routes
    double upload_us_per_expert = 0.0; // host-to-device travel per expert
    double read_us_per_expert   = 0.0; // device reading host RAM, from the measured link
    double miss_per_layer       = 0.0; // experts the pool had to move in
    double ens_ms               = 0.0;
    double gpu_ms               = 0.0;
    double wall_ms              = 0.0;
    // Coverage, from GH1. Negative means "not measured on this path"; never zero, which would read
    // as a measurement of failure rather than an absence of one.
    double static_pct     = -1.0;
    double no_miss_pct    = -1.0;
    double capturable_pct = -1.0;
    // Q20: the execution half of the capture question, next to the capacity half above.
    // capt_free = the layer asked the host for nothing; capt_ready = that AND it was fully covered,
    // which is the state a whole-layer graph can actually be captured in. `graph` is driven by
    // capt_ready, not by capturable - see want_graph().
    double capt_free_pct  = -1.0;
    double capt_ready_pct = -1.0;
    // Warm-tier decision (1y.7 step 3f): what a cold read costs, what a hit saves, and what making
    // the copy costs. Break-even is a ratio between the last two, measured - not a RAM size.
    double cold_read_us_per_expert = 0.0;
    double mirror_fill_us_per_expert = 0.0;
    double mirror_hit_ratio          = -1.0;
    double prefetch_usefulness = -1.0; // D4 gate input
    double decode_tps          = -1.0; // the outcome every actuator is judged by
    // 13.4: occupied share of the paged KV edge, 0..1, -1 = not measured this window.
    double kv_occupancy        = -1.0;
    // v8 9.3: the serial rule is judged on the lanes actually in service, not the configured
    // ceiling - serializing one lane is a no-op. Fed by the engine worker (the thread that owns
    // the slots) once per scheduling pass.
    std::uint32_t lanes_busy = 0;
    // v8 9.2 row 3: when the freeze mechanism is armed, the ExpertStream owns the real freeze
    // decision (32 clean layers, keep only if static rose or tps held); the controller mirrors
    // that state here so the panel can print it instead of a shadow decision.
    double freeze_active = -1.0; // < 0: no observation yet; 0/1: the stream's frozen state
    // v8 9.3, learned from the first live A/B: the serial rule is a DECODE rule. During a prefill
    // window one layer pass carries a whole chunk (not one token), so the layer-interval tps
    // reads 0.4-9 tok/s there and lanes count a phase whose admission serializing is a no-op
    // (prefill is one lane at a time by construction). The engine worker feeds this once per
    // dispatch; the controller neither flips nor verifies serial on a prefill layer.
    bool in_prefill = false;
    // WDDM memory pressure, fed by the engine worker's governor once per sample. The governor owns
    // the sampler, its hysteresis and the safety shrink; this signal is what lets the pool dial
    // below refuse to grow against it. The loop runtime keeps its requested mode while pressure is
    // active, so without the signal an auto/performance dial can park a grow while the governor
    // is asking for the opposite direction.
    bool device_pressure = false;
    double device_free_mib = -1.0; // last cudaMemGetInfo sample, -1 = not measured
    // The governor's high/release mark (its existing configurable threshold). The free-headroom
    // growth band is clamped above this measured mark.
    double device_high_mib = -1.0;
    // task-19 prefill host-alias evidence, fed by the split path once per layer: how many of the
    // last layer's gate-run routes the pinned host tier served, out of that layer's route values.
    // The controller keeps its own slow baseline (the EWMA), so no measured 26.6%/10% literal is
    // baked in. Since 2026-12-26 this is diagnostic only: the controller no longer trades QSA
    // slots for pool growth on alias evidence.
    double host_alias_pct = -1.0;      // 100 * routes / values, -1 = not measured
    double host_alias_ewma_pct = -1.0; // slow baseline over the split layers
    double host_alias_peak_pct = -1.0; // max observed; keeps a cold-chunk spike visible
    std::uint64_t host_alias_routes = 0;
    std::uint64_t host_alias_values = 0;
};

// task-39: input to the state-image physical-slot target. These are the controller signals a
// future idle executor will feed from the scheduler; no fixed slot count lives here. `max_slots`
// is the configured address-space/lane ceiling (e.g. max_concurrency, plus any loop pass blocks
// accounted by the caller); `admission_shortfall` is the number of requests currently unable to
// get a Device state image. Stable only shrinks (never grows); Auto/Performance may grow while
// ordinary memory pressure alone must first be relieved by the pool/QSA trade before growth.
struct StateImageDemand {
    std::uint32_t max_slots           = 1;
    std::uint32_t active_slots        = 1;
    std::uint32_t busy_lanes          = 0;
    std::uint32_t waiting_lanes       = 0;
    std::uint32_t admission_shortfall = 0;
    bool          memory_pressure     = false;
};

[[nodiscard]] inline std::uint32_t
state_image_slot_target(const StateImageDemand& in, ninfer::ControllerMode mode) noexcept {
    const std::uint32_t max_slots = std::max(1U, in.max_slots);
    const std::uint32_t active = std::min(max_slots, std::max(1U, in.active_slots));
    std::uint64_t wanted = static_cast<std::uint64_t>(in.busy_lanes) +
                           static_cast<std::uint64_t>(in.waiting_lanes);
    if (in.admission_shortfall != 0) {
        wanted = std::max(wanted, static_cast<std::uint64_t>(active) +
                                      static_cast<std::uint64_t>(in.admission_shortfall));
    }
    const std::uint32_t demand = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(max_slots, std::max<std::uint64_t>(1U, wanted)));
    if (mode == ninfer::ControllerMode::Stable) { return std::min(active, demand); }
    // Memory pressure alone never grows state. An explicit admission shortfall (a request waiting
    // for a Device state image) is actionable: the executor must first free expert/QSA bytes via
    // the existing trade, then commit this target.
    // Explicit policy: under memory pressure state images never grow, even for an admission
    // shortfall; the admission-pre controller waits for pressure to clear (or shrinks).
    if (in.memory_pressure) { return std::min(active, demand); }
    return demand;
}

// task-39 controller decision + memory trade ordering. Pure host policy: first decide the target
// from StateImageDemand, then release QSA bytes, then expert-pool bytes, then commit the state
// image grow. `bytes_per_base_slot` includes all loop-pass slot blocks for one base image.
struct StateImageElasticPlan {
    std::uint32_t active_slots = 1;
    std::uint32_t target_slots = 1;
    bool          grow         = false;
    bool          shrink       = false;
    bool          feasible     = true;
    std::size_t   bytes_needed = 0;
    std::size_t   bytes_free   = 0;
    std::size_t   reserve_bytes = 0;
    std::size_t   qsa_release_bytes    = 0;
    std::size_t   expert_release_bytes = 0;
};

// task-39 quiescent admission-pre demand: no unit is executing at this point, so busy lanes are 0
// while queued lanes are the real pending queue (never reported as 0). Active slots are the
// currently mapped base slots; admission shortfall is how many queued lanes exceed them.
[[nodiscard]] inline StateImageDemand admission_pre_state_image_demand(
    std::uint32_t max_slots, std::uint32_t active_slots, std::uint32_t queued_lanes,
    bool memory_pressure) noexcept {
    StateImageDemand demand;
    demand.max_slots = std::max(1U, max_slots);
    demand.active_slots = std::min(demand.max_slots, std::max(1U, active_slots));
    // At quiescent admission-pre all currently mapped base slots are occupied/protected, so the
    // target must be active + queued (not queued alone). waiting_lanes still carries the real queue.
    demand.busy_lanes = demand.active_slots;
    demand.waiting_lanes = queued_lanes;
    demand.admission_shortfall = queued_lanes;
    demand.memory_pressure = memory_pressure;
    return demand;
}

// task-66: general runtime state<->EC dynamic thresholds for every elastic StateImage store and
// every concurrency C >= 2 (C=1 is a no-op). Shrink is fixed step 1 down to one slot.
inline constexpr std::uint32_t kStateEcDynamicMinSlots  = 1U;
inline constexpr std::uint64_t kStateEcIdleShrinkDelayMs = 20000ULL;
inline constexpr std::uint64_t kStateEcDemandWindowMs    = 60000ULL;
inline constexpr std::uint64_t kStateEcChangeCooldownMs  = 60000ULL;

// task-66: generic runtime eligibility. Whether a model uses state-image elasticity is a runtime
// property of its Program (the slot-major elastic StateImage store), not a recipe/variant name.
// Any concurrency C>=2 with at least two state slots is eligible; C=1 and non-elastic stores
// no-op. Mode is checked at the action (Stable never actively shrinks), not here, so an
// Auto/Performance engine that starts at any active slot count can grow/shrink uniformly.
[[nodiscard]] inline bool state_ec_dynamic_runtime_eligible(
    bool state_image_elastic_enabled, std::uint32_t max_concurrency,
    std::uint32_t active_base_slots, std::uint32_t max_base_slots) noexcept {
    return state_image_elastic_enabled && max_concurrency >= 2U && max_base_slots >= 2U &&
           active_base_slots >= kStateEcDynamicMinSlots &&
           active_base_slots <= max_base_slots;
}

// Stable is the conservative mode: it never actively shrinks or raises EC credit. Auto and
// Performance use the demand-aware policy.
[[nodiscard]] inline bool state_ec_mode_can_shrink(ninfer::ControllerMode mode) noexcept {
    return mode != ninfer::ControllerMode::Stable;
}

// task-68: graph recapture reserves real StateImage slots for its capture dry run. A pool growth
// that releases the captured graphs must be refused BEFORE the resize when no Device slot can be
// reserved: dropping host-backed replicas is safe (host stays authoritative), but with none there
// is no legal recapture and letting the capture throw std::bad_alloc leaves graphs eager until
// restart (task-67 C4). The caller defers the EC growth until an idle state-tail cleanup frees a
// slot; no retained prefix is sacrificed just to grow the pool.
[[nodiscard]] inline bool state_image_recapture_can_reserve(
    std::uint32_t device_occupied, std::uint32_t device_capacity,
    std::uint32_t droppable_checkpoint_device_replicas) noexcept {
    if (device_capacity == 0U) { return false; }
    return device_occupied < device_capacity ||
           droppable_checkpoint_device_replicas != 0U;
}

// task-72: need-based EC reclaim target for a demanded StateImage grow. release only the
// measured deficit (need + reserve - free_now), rounded up to whole MiB; never below the safe
// pool floor. `need_bytes=(target_slots-active_slots)*bytes_per_base_slot`; the target is the
// requested expert-pool capacity in MiB, clamped to the current capacity when nothing needs to
// be released (or when the safe floor is already at/above current). The rule is independent of
// model, recipe and C; QSA is never part of the release.
[[nodiscard]] inline double state_ec_need_reclaim_target_pool_mb(
    double current_pool_mb, std::uint64_t need_bytes, std::uint64_t free_bytes,
    std::uint64_t reserve_bytes, double pool_floor_mb) noexcept {
    if (!(current_pool_mb > 0.0) || need_bytes == 0) { return current_pool_mb; }
    if (need_bytes <= free_bytes && reserve_bytes <= free_bytes - need_bytes) {
        return current_pool_mb;
    }
    std::uint64_t deficit = 0;
    if (need_bytes > free_bytes) {
        deficit = (need_bytes - free_bytes) + reserve_bytes;
    } else {
        const std::uint64_t available = free_bytes - need_bytes;
        deficit = reserve_bytes > available ? reserve_bytes - available : 0;
    }
    if (deficit == 0) { return current_pool_mb; }
    const double deficit_mb = std::ceil(static_cast<double>(deficit) / 1048576.0);
    double target = std::floor(current_pool_mb - deficit_mb);
    if (target < pool_floor_mb) { target = pool_floor_mb; }
    if (!(target > 0.0) || target >= current_pool_mb) { return current_pool_mb; }
    return target;
}

// task-72: audit the need-based reserve from the task-71 C8 WDDM observation. WDDM high+64 was
// enough to avoid the growth *fit* deficit but left post-grow free=1257 MiB, and the state8
// burst thereafter dipped to 742 MiB (LOW850, enter=1): the burst transient was ~515 MiB.
// Keep high+64 as the steady guard and add the WDDM high-low band as the burst margin:
// auto high=1100/low=850 -> high 1350 +64 = 1414 MiB, leaving a predicted trough ~899 MiB.
// (Task-68 audit established the old one-shard term is not an actual allocation.)
[[nodiscard]] inline double state_ec_grow_wddm_high_mib(
    double wddm_high_mib, double wddm_low_mib) noexcept {
    if (!(wddm_high_mib > 0.0)) { return 0.0; }
    const double band = wddm_high_mib - wddm_low_mib;
    return wddm_high_mib + (band > 0.0 ? band : 0.0);
}

// task-66: generic admission-pre demand for the state<->EC path at the quiescent pre-admit
// point (resident_empty is a precondition, so those active slots are capacity, not live
// occupancy). Queued demand grows to exactly the queued count, except that once it exceeds half
// of the available state capacity it grows straight to max: a burst's last requests can still
// be on the submit path when we see e.g. queued=5 of 8 (C8) or queued=3 of 4 (C4), so a partial
// target would leave lanes waiting for a lane. This is relative to max_slots, not a fixed 4/8
// threshold, and state1+2-queued grows to 2 for every C>=2.
[[nodiscard]] inline StateImageDemand state_ec_dynamic_admission_demand(
    std::uint32_t max_slots, std::uint32_t active_slots,
    std::uint32_t queued_lanes) noexcept {
    StateImageDemand demand;
    demand.max_slots = std::max(1U, max_slots);
    demand.active_slots = std::min(demand.max_slots, std::max(1U, active_slots));
    demand.busy_lanes = 0;
    const std::uint32_t burst_threshold =
        std::max(2U, (demand.max_slots + 1U) / 2U);
    demand.waiting_lanes = queued_lanes > burst_threshold ? demand.max_slots : queued_lanes;
    demand.admission_shortfall = 0;
    demand.memory_pressure = false;
    return demand;
}

// task-74: active-safe grow demand. busy_lanes is the observed Device StateImage occupancy
// (resident lanes, plus retained checkpoints that really occupy slots); waiting is the queued
// pending demand. A state grow is only useful when busy+waiting exceeds the current capacity.
// The relative half-capacity burst anticipation stays for queued demand still on the submit path.
[[nodiscard]] inline StateImageDemand state_ec_active_admission_demand(
    std::uint32_t max_slots, std::uint32_t active_slots,
    std::uint32_t occupied_slots, std::uint32_t queued_lanes) noexcept {
    StateImageDemand demand;
    demand.max_slots = std::max(1U, max_slots);
    demand.active_slots = std::min(demand.max_slots, std::max(1U, active_slots));
    demand.busy_lanes = std::min(demand.active_slots, occupied_slots);
    const std::uint32_t burst_threshold =
        std::max(2U, (demand.max_slots + 1U) / 2U);
    demand.waiting_lanes = queued_lanes > burst_threshold ? demand.max_slots : queued_lanes;
    demand.admission_shortfall = 0;
    demand.memory_pressure = false;
    return demand;
}

[[nodiscard]] inline StateImageElasticPlan plan_state_image_elastic(
    const StateImageDemand& demand, ninfer::ControllerMode mode, std::size_t bytes_per_base_slot,
    std::size_t free_bytes, std::size_t qsa_releasable_bytes,
    std::size_t expert_releasable_bytes, std::size_t reserve_bytes = 0) noexcept {
    StateImageElasticPlan plan;
    const std::uint32_t max_slots = std::max(1U, demand.max_slots);
    plan.active_slots = std::min(max_slots, std::max(1U, demand.active_slots));
    plan.target_slots = state_image_slot_target(demand, mode);
    plan.grow         = plan.target_slots > plan.active_slots;
    plan.shrink       = plan.target_slots < plan.active_slots;
    plan.reserve_bytes = reserve_bytes;
    plan.bytes_free   = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0;
    if (!plan.grow) { return plan; }
    plan.bytes_needed =
        static_cast<std::size_t>(plan.target_slots - plan.active_slots) * bytes_per_base_slot;
    if (plan.bytes_needed <= plan.bytes_free) { return plan; }
    std::size_t deficit = plan.bytes_needed - plan.bytes_free;
    plan.qsa_release_bytes = std::min(deficit, qsa_releasable_bytes);
    deficit -= plan.qsa_release_bytes;
    plan.expert_release_bytes = std::min(deficit, expert_releasable_bytes);
    deficit -= plan.expert_release_bytes;
    plan.feasible = deficit == 0;
    return plan;
}

// task-66: generic state<->EC dynamic for any model and any C>=2. While the engine is genuinely
// idle after a sustained low-demand window, Auto/Performance releases one tail slot per step
// (C -> C-1 -> ... -> 1, never below one) and credits exactly the state bytes actually released
// at the high-water mark to the expert-pool ceiling. The ordinary headroom band still decides
// whether/how far EC grows. A returning demand grows the state images at the admission-pre idle
// window; when EC had been grown by that credit, the same window first reclaims it to the
// startup baseline. QSA/window, merge shape and every layout-specific geometry stay untouched;
// Stable never actively shrinks/credits, and C=1 is a no-op.
// Target base slots for one idle shrink step. `peak_demand` is the maximum accepted/unfinished
// (active+running+waiting) count over the current demand window; when it reaches the active
// slot count every active slot has been needed, so no shrink. Idle duration and cooldown since
// the last state change must both expire. Returns active_slots when no step is due; otherwise
// active_slots-1 (fixed step 1, min 1).
[[nodiscard]] inline std::uint32_t state_ec_idle_shrink_target(
    bool eligible, std::uint32_t active_slots, std::uint32_t max_slots,
    std::uint32_t peak_demand, std::uint64_t idle_ms,
    std::uint64_t since_last_change_ms) noexcept {
    if (!eligible || max_slots < 2U || active_slots <= kStateEcDynamicMinSlots ||
        active_slots > max_slots) {
        return active_slots;
    }
    if (peak_demand >= active_slots) { return active_slots; }
    if (idle_ms < kStateEcIdleShrinkDelayMs ||
        since_last_change_ms < kStateEcChangeCooldownMs) {
        return active_slots;
    }
    return active_slots - 1U;
}

// task-74: active-safe shrink uses observed sustained low concurrency, not wall-clock idle.
// `sustained_low_ms` is how long the accepted/unfinished request count has stayed below active;
// there may still be resident lanes and decode work. The demand-peak window and the cooldown
// across state changes are the same hysteresis as the idle path. Fixed step 1, floor 1.
inline constexpr std::uint64_t kStateEcActiveShrinkDelayMs = 20000ULL;

[[nodiscard]] inline std::uint32_t state_ec_active_shrink_target(
    bool eligible, std::uint32_t active_slots, std::uint32_t max_slots,
    std::uint32_t peak_demand, std::uint64_t sustained_low_ms,
    std::uint64_t since_last_change_ms) noexcept {
    if (!eligible || max_slots < 2U || active_slots <= kStateEcDynamicMinSlots ||
        active_slots > max_slots) {
        return active_slots;
    }
    if (peak_demand >= active_slots) { return active_slots; }
    if (sustained_low_ms < kStateEcActiveShrinkDelayMs ||
        since_last_change_ms < kStateEcChangeCooldownMs) {
        return active_slots;
    }
    return active_slots - 1U;
}

// task-74: the active-safe worker point requires an execution lock (no executing unit), no
// context transaction/transfer, no held admission/capture decision, no paused/materializing
// lane and no pending capture. Resident decode-ready lanes and queued requests are allowed.
[[nodiscard]] inline bool state_ec_quiescent_for_active_resize(
    bool executing_unit, bool context_transaction, bool holding_decision, bool paused_lane,
    bool materializing_lane, bool capture_pending) noexcept {
    return !executing_unit && !context_transaction && !holding_decision && !paused_lane &&
           !materializing_lane && !capture_pending;
}

// task-85: queued state growth must win over an admission/context wait at the quiescent worker
// point. A queued request can hold an AdmissionDecision while it cannot bind its missing state
// slot; an active capture transaction (long prompt-frontier capture) can also hold ContextOwner.
// If target > active:
//   * cancel a held AdmissionDecision / semantic CaptureDecisions (pure bookkeeping, request stays
//     queued and is re-offered after the grow);
//   * abort a Capture context transaction when the Program supports it, then skip that optional
//     capture so the resident request continues (prefix-cache entry may be dropped);
//   * a non-capture context transaction or materializing admission is already in flight and is
//     allowed to finish at the next worker boundary; new admission/capture is deferred meanwhile;
//   * paused snapshots are not executing and do not block the grow.
// `proceed` means all known blockers can be cleared by the actions above before the grow.
struct StateGrowPriorityPlan {
    bool wanted = false;
    bool cancel_admission_decision = false;
    bool cancel_capture_decisions = false;
    bool abort_capture_transaction = false;
    bool skip_capture_pending = false;
    bool wait_for_context_transaction = false;
    bool wait_for_materializing = false;
    bool proceed = false;
    bool defer_admission = false;
};

[[nodiscard]] inline StateGrowPriorityPlan plan_state_grow_priority(
    bool target_exceeds_active, bool admission_decision_held,
    bool capture_transaction_active, bool other_context_transaction_active,
    bool materializing, bool capture_pending, bool capture_decisions_held,
    bool can_abort_capture_transaction) noexcept {
    StateGrowPriorityPlan plan;
    if (!target_exceeds_active) { return plan; }
    plan.wanted = true;
    plan.defer_admission = true;
    plan.cancel_admission_decision = admission_decision_held;
    plan.cancel_capture_decisions = capture_decisions_held;
    if (capture_transaction_active) {
        if (!can_abort_capture_transaction) {
            plan.wait_for_context_transaction = true;
            return plan;
        }
        plan.abort_capture_transaction = true;
        plan.skip_capture_pending = true;
    } else if (other_context_transaction_active) {
        plan.wait_for_context_transaction = true;
        return plan;
    }
    if (materializing) {
        plan.wait_for_materializing = true;
        return plan;
    }
    if (capture_pending) { plan.skip_capture_pending = true; }
    plan.proceed = true;
    return plan;
}

// Credit is the state-image bytes actually released relative to the mapped high-water mark.
// That works for every startup slot count/layout: true-C startup has high_water=C, while a C4
// low near startup state1 only earns credit after it has really grown (high_water updated to
// the mapped capacity) and then released slots. Growing back consumes the credit again.
[[nodiscard]] inline std::uint64_t state_ec_released_credit_bytes(
    std::uint32_t high_water_slots, std::uint32_t active_slots,
    std::uint64_t bytes_per_base_slot) noexcept {
    if (active_slots >= high_water_slots || bytes_per_base_slot == 0) { return 0; }
    return static_cast<std::uint64_t>(high_water_slots - active_slots) * bytes_per_base_slot;
}

// The expert-pool dial ceiling from credit: baseline capacity plus only the released StateImage
// bytes, hard-capped by the VMM reservation ceiling.
[[nodiscard]] inline double state_ec_pool_ceiling_mb(
    double baseline_pool_mb, double vmm_ceiling_mb, std::uint64_t credit_bytes) noexcept {
    if (!(baseline_pool_mb > 0.0) || !(vmm_ceiling_mb > baseline_pool_mb)) {
        return vmm_ceiling_mb;
    }
    const double credit_mb = static_cast<double>(credit_bytes) / 1048576.0;
    return std::min(vmm_ceiling_mb, baseline_pool_mb + credit_mb);
}

// task-66: combine the credit ceiling with the mode's existing/default ceiling. A startup that
// was not clamped (C4/C6 or any C whose normal headroom already allows the VMM ceiling) keeps
// its default ceiling (no regression to C4 headroom); a clamped true-C startup (C8) raises only
// by actual released state bytes and returns to its baseline when the credit is consumed.
[[nodiscard]] inline double state_ec_dynamic_pool_ceiling_mb(
    double default_ceiling_mb, double baseline_pool_mb, double vmm_ceiling_mb,
    std::uint64_t credit_bytes) noexcept {
    const double credit_ceiling =
        state_ec_pool_ceiling_mb(baseline_pool_mb, vmm_ceiling_mb, credit_bytes);
    return std::max(default_ceiling_mb, credit_ceiling);
}

// task-82: at a dynamically SHRUNKEN state (active < observed high-water), released StateImage
// slots are free device memory, not a hard upper bound on the expert pool. Let the ordinary
// free-headroom Auto/Performance band spend device free memory up to the VMM reservation limit;
// the band itself keeps the WDDM/safety floor. Once state grows back to high-water, return to
// the default/baseline ceiling (C8 true-8 restores its >=baseline safe geometry; C4's default
// ceiling is already the VMM ceiling). The task-66 credit helper remains available for the
// high-water/legacy calculation and its existing tests.
[[nodiscard]] inline double state_ec_dynamic_active_pool_ceiling_mb(
    double default_ceiling_mb, double baseline_pool_mb, double vmm_ceiling_mb,
    std::uint32_t active_slots, std::uint32_t high_water_slots,
    std::uint64_t credit_bytes) noexcept {
    if (high_water_slots > active_slots && vmm_ceiling_mb > 0.0) {
        return vmm_ceiling_mb;
    }
    return state_ec_dynamic_pool_ceiling_mb(default_ceiling_mb, baseline_pool_mb,
                                            vmm_ceiling_mb, credit_bytes);
}

// task-102/R2 (S1): the expert-pool growth ceiling is fixed at the startup baseline for the whole
// process. StateImage shrink/grow credits are telemetry only: the ceiling never relaxes to VMM and
// never depends on the observed high-water slot count. This makes an 8->1 shrink and a 1->8 grow
// converge to the same EC/free geometry at the same StateImage residency. A WDDM pressure shrink
// below the baseline can still be restored up to the baseline (the bus hi stays the baseline).
// `active_slots`, `high_water_slots` and `credit_bytes` are accepted to make the contract explicit
// (they must not change the answer) and for call-site logging.
[[nodiscard]] inline constexpr double state_ec_fixed_pool_ceiling_mb(
    double default_ceiling_mb, double baseline_pool_mb) noexcept {
    if (!(baseline_pool_mb > 0.0)) return default_ceiling_mb;
    if (!(default_ceiling_mb > 0.0)) return baseline_pool_mb;
    return std::min(default_ceiling_mb, baseline_pool_mb);
}

[[nodiscard]] inline constexpr double state_ec_s1_pool_ceiling_mb(
    double default_ceiling_mb, double baseline_pool_mb, std::uint32_t active_slots,
    std::uint32_t high_water_slots, std::uint64_t credit_bytes) noexcept {
    (void)active_slots;
    (void)high_water_slots;
    (void)credit_bytes;
    return state_ec_fixed_pool_ceiling_mb(default_ceiling_mb, baseline_pool_mb);
}

// The EC ceiling that must hold when a grow reaches the StateImage high-water mark: credit is
// zero there (the previous state releases are consumed by the grow) and the default/baseline
// geometry is authoritative. Used by the need-reclaim path to release surplus EC BEFORE the
// state grow so the post-grow retune cannot fail while the live pool is above its safe ceiling.
[[nodiscard]] inline double state_ec_highwater_pool_ceiling_mb(
    double default_ceiling_mb, double baseline_pool_mb, double vmm_ceiling_mb) noexcept {
    return state_ec_dynamic_pool_ceiling_mb(default_ceiling_mb, baseline_pool_mb,
                                            vmm_ceiling_mb, 0U);
}

// task-60: budget the admission-pre state-slot grow keeps free before mapping new slots.
// The historical formula charged WDDM high + 64 MiB PLUS one pass-shard per (pending + C). That
// is not a device allocation made by an LMCache restore:
//   - prefetch payloads are host-side CheckpointPrefetchCache entries, bounded by its capacity C;
//     a pending request already holding a claim is one of those C entries, so pending + C
//     double-counts it;
//   - import_state writes a host StateImage slot (HostContextArena) and restored KV pages come
//     from the preallocated device KV pool; a restored checkpoint uses one of the state slots
//     that this grow is adding. No extra device staging buffer scales with pending + C.
// The state-credit path therefore keeps the WDDM high + 64 MiB floor and one worst-case shard
// as a conservative transient-restore guard: high + shard + 64. Every other scene keeps the
// legacy conservative reserve byte-for-byte so pre-existing behavior is unchanged.
// task-68/70 audit: no shard staging buffer is allocated by the grow path (the new tail is directly
// VMM-mapped and zeroed; a restore writes the preallocated state slot). Task-68 kept the one-shard
// term as a conservative guard, but task-69's second C8 cycle showed its ~87 MiB residual graph/
// cache drift leaves the round-2 grow ~56 MiB short of need even after the headroom pause and the
// all-C reclaim. Task-70 removes only this non-allocated shard term from the dynamic path:
// WDDM high + 64 MiB stays unchanged. Combined with the idle graph-memory trim (graph pool
// blocks released by recaptures) this makes repeated grow-back fit without lowering WDDM safety.
[[nodiscard]] inline std::size_t state_image_grow_reserve_bytes(
    bool state_ec_dynamic, double wddm_reserve_mib, std::size_t shard_staging_bytes,
    std::size_t pending_lanes, std::size_t max_concurrency) noexcept {
    const std::size_t high =
        static_cast<std::size_t>(std::max(0.0, wddm_reserve_mib) * 1048576.0);
    constexpr std::size_t kSafetyMargin = 64ULL << 20;
    if (state_ec_dynamic) {
        (void)shard_staging_bytes;
        return high + kSafetyMargin;
    }
    return high + shard_staging_bytes * (pending_lanes + max_concurrency) + kSafetyMargin;
}

// task-62: idle state-image tail cleanup ladder for repeat shrink cycles. After a burst,
// retained prefix checkpoints can hold the tail Device StateImage slots. The safe idle window
// may first drop host-backed checkpoint Device replicas (the Host replica stays authoritative;
// a later restore re-uploads it), then — only if the tail is still occupied — release retained
// context checkpoint handles (the same idle-only scope as the WDDM retained-context drop).
// With no cleanup left, the shrink defers to a later idle window; active lanes are never
// involved because the caller already holds the full idle contract.
enum class StateEcTailCleanupStep : std::uint8_t {
    None,
    DropHostBackedDeviceReplicas,
    ReleaseRetainedContextHandles,
    Blocked,
};

[[nodiscard]] inline StateEcTailCleanupStep state_ec_tail_cleanup_step(
    bool shrinkable, std::uint32_t droppable_host_backed_replicas,
    bool retained_context_handles_present) noexcept {
    if (shrinkable) { return StateEcTailCleanupStep::None; }
    if (droppable_host_backed_replicas != 0) {
        return StateEcTailCleanupStep::DropHostBackedDeviceReplicas;
    }
    if (retained_context_handles_present) {
        return StateEcTailCleanupStep::ReleaseRetainedContextHandles;
    }
    return StateEcTailCleanupStep::Blocked;
}

// v8 12.5 pool direction, part 2: free-headroom growth. The WDDM governor publishes the current
// device-free sample and its HIGH release mark; these are the per-mode steady free-memory bands:
//   auto         balanced: stay within [1200, 1300] MiB. The Auto band was raised from the
//                original [1126,1229] after measured multi-request troughs on QSA16K/EC14679
//                fell to 825-830 MiB (below LOW850) while the old idle target was 1.1-1.2 GiB.
//                Growth is considered only after free exceeds the band by 64 MiB of hysteresis.
//   performance  throughput first is delivered by its QSA/window policy; the measured 132k-prompt
//                free dip is larger under that window, so its steady free band is the more
//                conservative [1400, 1500] MiB (still above the Auto band). Only the small safe
//                EC growth (112 MiB from the 1612 MiB QSA16K idle sample) is taken, with 32 MiB
//                of hysteresis and the faster 30 s pool cadence.
//   stable       no growth at all (the startup pool is the ceiling; WDDM shrink remains shared).
// The band floor is always clamped to HIGH + 16 MiB: when an operator raises HIGH so that the
// Auto floor or the Performance floor would otherwise sit too close to pressure, safety wins.
struct PoolHeadroomPolicy {
    bool allow_growth = false;
    double low_mib = -1.0;   // never plan a step that lands below this steady free floor
    double high_mib = -1.0;  // the step's free target (the "high" edge of the band)
    double hysteresis_mib = 0.0;
    // task-92 opt-in: extra free VRAM that must remain above high_mib after a headroom step.
    // DEFAULT 0 (kept off): the default free-band standard stays [1200,1300] with trigger 1364
    // and the growth landing at the ~1300 MiB high edge. The long-session retained-cache
    // problem (~2 GiB device residency driving free to 0) is fixed by the retained-cache drop
    // ordering in engine_core, not by changing the reserved free target. Operators may opt into
    // a cushion with NINFER_POOL_HEADROOM_RESERVE_MIB.
    double reserve_mib = 0.0;
    [[nodiscard]] double trigger_mib() const noexcept {
        return high_mib + hysteresis_mib + reserve_mib;
    }
};

// Default reserve for the growth trigger (MiB). Must stay 0: any positive default changes the
// established ~1300 MiB free-band standard. Opt-in only via NINFER_POOL_HEADROOM_RESERVE_MIB.
inline constexpr double kDefaultPoolHeadroomReserveMib = 0.0;

[[nodiscard]] inline double pool_headroom_reserve_mib_from_env() noexcept {
    static const double value = [] {
        const char* text = std::getenv("NINFER_POOL_HEADROOM_RESERVE_MIB");
        if (text == nullptr || *text == '\0') { return kDefaultPoolHeadroomReserveMib; }
        char* end = nullptr;
        const double parsed = std::strtod(text, &end);
        if (end == text || !(parsed >= 0.0)) { return kDefaultPoolHeadroomReserveMib; }
        return parsed;
    }();
    return value;
}

[[nodiscard]] inline PoolHeadroomPolicy pool_headroom_policy_for(
    ninfer::ControllerMode mode, double wddm_high_mib,
    double reserve_mib = 0.0) noexcept {
    if (mode == ninfer::ControllerMode::Stable || !(wddm_high_mib > 0.0)) { return {}; }
    constexpr double kAutoLowMiB = 1200.0; // measured multi-request trough near LOW850 at 1229
    constexpr double kAutoHighMiB = 1300.0; // keeps the concurrent-run trough around 900 MiB
    constexpr double kPerformanceLowMiB = 1400.0;  // measured Perf16 QSA dip needs this margin
    constexpr double kPerformanceHighMiB = 1500.0;
    constexpr double kPressureSafetyMib = 16.0;
    constexpr double kAutoHysteresisMib = 64.0;
    constexpr double kPerformanceHysteresisMib = 32.0;
    const double reserve = reserve_mib > 0.0 ? reserve_mib : 0.0;
    const double auto_low = std::max(kAutoLowMiB, wddm_high_mib + kPressureSafetyMib);
    const double auto_high = auto_low + (kAutoHighMiB - kAutoLowMiB);
    if (mode == ninfer::ControllerMode::Auto) {
        return PoolHeadroomPolicy{true, auto_low, auto_high, kAutoHysteresisMib, reserve};
    }
    const double perf_low = std::max(kPerformanceLowMiB, wddm_high_mib + kPressureSafetyMib);
    const double perf_high = perf_low + (kPerformanceHighMiB - kPerformanceLowMiB);
    return PoolHeadroomPolicy{true, perf_low, perf_high, kPerformanceHysteresisMib, reserve};
}

// One bounded free-headroom step. `free_mib` is the governor's latest sample (never a peak),
// `pool_mb` is the capacity the bus reports and `pool_ceiling_mb` its attached hard upper bound.
// The step aims at the band's high edge so a linear grow lands inside the band; it can never plan
// below the band's low edge, is capped at kMaxHeadroomStepMib, and never crosses the pool
// ceiling. Residuals smaller than kMinHeadroomStepMib are left alone.
struct PoolHeadroomPlan {
    bool grow = false;
    double target_mb = -1.0;
    double step_mb = 0.0;
    double trigger_mib = -1.0;
};

[[nodiscard]] inline PoolHeadroomPlan plan_pool_headroom_growth(
    const PoolHeadroomPolicy& policy, double free_mib, double pool_mb,
    double pool_ceiling_mb) noexcept {
    PoolHeadroomPlan plan;
    plan.trigger_mib = policy.trigger_mib();
    if (!policy.allow_growth || !(free_mib >= plan.trigger_mib)) { return plan; }
    if (!(pool_mb > 0.0) || !(pool_ceiling_mb > pool_mb)) { return plan; }
    constexpr double kMaxStepMib = 1024.0;
    constexpr double kMinStepMib = 32.0;
    // With the default reserve 0 the step lands at the bare high edge (~1300 MiB free target).
    // A positive opt-in reserve keeps that much extra above high_mib after the step.
    double step = std::min(kMaxStepMib, free_mib - policy.high_mib - policy.reserve_mib);
    step = std::min(step, pool_ceiling_mb - pool_mb);
    // Whole MiB: the engine's resize path truncates the bus value to MiB, and a fractional target
    // would only round-trip through note_value as a different number on the next window.
    step = std::floor(step);
    if (!(step >= kMinStepMib)) { return plan; }
    plan.grow = true;
    plan.step_mb = step;
    plan.target_mb = std::floor(pool_mb) + step;
    return plan;
}

// task-92: WDDM pressure ordering. A pressure entry used to set the retained-cache drop and
// immediately park a pool shrink + QSA pressure resize. With free=0.0 MiB the shrink step was
// computed as 3x512=1536 MiB; each applied step ran a vision-reclaim static-seat replan,
// 30720-expert host-arena refill and a multi-second repivot, and the next low sample queued
// another one before the retained caches had been dropped. Drop retained context/prefix/
// checkpoint/StateImage caches at the next idle contract first, refresh the free sample, and
// only request the shrink / QSA pressure resize when the fresh sample is still below LOW.
[[nodiscard]] inline constexpr bool wddm_shrink_allowed(bool cache_drop_pending) noexcept {
    return !cache_drop_pending;
}

// task-92 opt-in: proactive retained-cache drop before free crosses LOW. DEFAULT margin is 0
// (disabled): with long-agent traffic free normally fluctuates 850-1000 MiB, and a 150 MiB margin
// invalidated every retained prefix on every tick (all requests became cold prefills). Retained
// caches are bounded by the retained-cache quota; the WDDM pressure entry (<LOW) still performs
// the drop-before-shrink safety action. margin_mib == 0 disables the early trigger.
[[nodiscard]] inline constexpr bool wddm_early_cache_drop_due(double free_mib, double low_mib,
                                                             double margin_mib) noexcept {
    return margin_mib > 0.0 && free_mib >= 0.0 && free_mib < low_mib + margin_mib;
}

// task-80: a parked headroom target may be based on an older state/credit ceiling or an older
// free sample. Recompute it from the current policy/free/ceiling at the active-safe quiescent
// apply point instead of blindly applying the parked number. A stale target that no longer
// plans any growth is cancelled (never applied as a shrink); a still-valid growth is retargeted
// to the current plan (larger or capped by the current StateImage credit ceiling).
struct PoolHeadroomActivePlan {
    bool apply = false;
    bool cancel = false;
    double target_mb = -1.0;
    double step_mb = 0.0;
};

[[nodiscard]] inline PoolHeadroomActivePlan resolve_parked_pool_headroom_growth(
    const PoolHeadroomPolicy& policy, double free_mib, double parked_target_mb,
    double current_pool_mb, double pool_ceiling_mb) noexcept {
    PoolHeadroomActivePlan resolved;
    if (!(parked_target_mb > current_pool_mb + 0.5)) {
        // Not a parked growth (a shrink or a stale <=current value is left to the idle contract).
        return resolved;
    }
    const PoolHeadroomPlan fresh =
        plan_pool_headroom_growth(policy, free_mib, current_pool_mb, pool_ceiling_mb);
    if (!fresh.grow) {
        resolved.cancel = true;
        return resolved;
    }
    resolved.apply = true;
    resolved.target_mb = fresh.target_mb;
    resolved.step_mb = fresh.step_mb;
    return resolved;
}

struct PolicyActuator {
    bool enabled  = false; // value in force
    bool wired    = false; // false: shadow, the switch does not exist yet
    std::uint32_t agree = 0;
    double baseline_tps = -1.0;
    std::uint32_t parked_layers = 0;
    std::uint32_t settle_layers = 0; // concurrency: layers until the post-change check may run
    const char* reason = "n/a";
};

// task-42: QSA host-tier long-prefill serial fallback.
//
// The streamed QSA host tier owns one pinned block window per layer shared by every resident row
// (QsaStreamRuntime::window_blocks). A prefill whose remaining prompt is larger than that window
// cannot finish from the pinned tier: it keeps paging/uploading blocks from the pageable backing
// store. When two or more such prefills are in service together, the engine's one-pass round robin
// interleaves their chunks, their read sets compete for the same window, and host CPU/upload
// saturates (measured 95-167% host alongside two long no-cache prefills).
//
// A merged prefill pass is the throughput answer to multiple queued prefills. When a merged pass
// cannot form (merge off, no priced rectangle, DFlash2/vision/capture paths excluded by the merge
// candidates), the fallback is one long prefill lane at a time:
//   * only lanes whose remaining prompt exceeds the host window ("long") can be held; short and
//     medium prefills and every decode/control lane are never in the mask;
//   * the owner keeps its prefill turn until its prompt is finished (or it stops being
//     dispatchable); the other long lanes wait in their existing lanes. The next owner is the
//     oldest long waiter (request id order), so the serialisation cannot starve a lane;
//   * nothing is pinned permanently: merge able to form, fewer than two long lanes, or a window
//     that now covers the remaining prompt all make the plan inactive again. The window itself is
//     controller-owned (mode policy + WDDM runtime resize), so pressure shrinks it and the rule
//     follows without another switch.
//
// The four-token block is the QSA stream layout's unit (blocks_per_row = ceil(visible_cap / 4) in
// qsa_stream_runtime.cpp); the caller turns the Program's window_blocks into tokens with the
// helper below.
inline constexpr std::uint32_t kHostTierPrefillNoLane = 0xFFFFFFFFU;

struct HostTierPrefillLane {
    std::uint32_t lane      = 0;
    std::uint32_t remaining = 0; // prefill tokens still owed by this lane
    std::uint64_t order     = 0; // service age key; smaller = older
    bool prefilling         = false; // bound and currently in the Prefilling state
    bool dispatchable       = false; // may be handed a prefill turn (not cancelled/capture-pending)
};

struct HostTierPrefillSerialPlan {
    bool active                 = false;
    std::uint32_t owner_lane    = kHostTierPrefillNoLane; // the one long prefill lane allowed this pass
    std::uint32_t long_lanes    = 0; // prefilling lanes whose remaining exceeds the window
    std::uint32_t held_lanes    = 0; // dispatchable long lanes the mask holds this pass
    std::uint32_t hold_mask     = 0; // bit per lane index; caller clears these prefill candidates
    std::uint64_t window_tokens = 0;
};

[[nodiscard]] inline constexpr std::uint64_t
qsa_host_tier_window_tokens(std::uint64_t window_blocks) noexcept {
    return window_blocks * 4U;
}

// Pure host decision; the engine calls this at its scheduling point before reserving the pass's
// single-lane prefill unit, feeds the previous owner back, and applies hold_mask to the prefill
// candidate slots only. `current_owner_lane == 0xFFFFFFFFU` means "no owner yet". The owner is
// sticky while it still has prefill work and at least one other long lane is waiting, even after
// its remaining count has fallen under the window; this is what makes the long prompts serial
// instead of letting the next one start at the first window-sized tail. With no long waiter the
// plan releases, so a lone long prompt is never treated specially.
[[nodiscard]] inline HostTierPrefillSerialPlan plan_host_tier_prefill_serial(
    std::span<const HostTierPrefillLane> lanes, std::uint64_t window_tokens,
    std::uint32_t current_owner_lane, bool merge_can_form, bool enabled) noexcept {
    HostTierPrefillSerialPlan plan;
    plan.window_tokens = window_tokens;
    if (!enabled || window_tokens == 0 || merge_can_form) { return plan; }

    std::uint32_t long_dispatchable = 0;
    const HostTierPrefillLane* current = nullptr;
    const HostTierPrefillLane* oldest  = nullptr;
    for (const auto& lane : lanes) {
        if (!lane.prefilling || lane.remaining == 0) { continue; }
        if (lane.remaining > window_tokens) { ++plan.long_lanes; }
        if (lane.lane == current_owner_lane && lane.dispatchable) { current = &lane; }
        if (!lane.dispatchable || lane.remaining <= window_tokens) { continue; }
        ++long_dispatchable;
        if (oldest == nullptr || lane.order < oldest->order ||
            (lane.order == oldest->order && lane.lane < oldest->lane)) {
            oldest = &lane;
        }
    }
    if (current != nullptr) {
        const bool current_is_long    = current->remaining > window_tokens;
        const std::uint32_t waiting_long =
            long_dispatchable - (current_is_long ? 1U : 0U);
        if (waiting_long == 0) { return plan; } // no long waiter: release the owner
        plan.active     = true;
        plan.owner_lane = current->lane;
    } else {
        if (long_dispatchable < 2) { return plan; }
        plan.active     = true;
        plan.owner_lane = oldest->lane;
    }
    for (const auto& lane : lanes) {
        if (!lane.prefilling || !lane.dispatchable || lane.remaining <= window_tokens ||
            lane.lane == plan.owner_lane) {
            continue;
        }
        plan.hold_mask |= 1U << lane.lane;
        ++plan.held_lanes;
    }
    return plan;
}

// task-47: operator switch and diagnostics for the measured prefill-merge throughput gate. The
// gate is on by default; NINFER_PREFILL_MERGE_THROUGHPUT=0/off/false leaves the model fit in
// charge (the old behaviour, useful for an A/B arm). NINFER_PREFILL_MERGE_THROUGHPUT_LOG=1 prints
// every merged/separable pass sample.
[[nodiscard]] inline bool prefill_merge_throughput_gate_enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("NINFER_PREFILL_MERGE_THROUGHPUT");
        if (text == nullptr || *text == '\0') { return true; }
        const std::string value(text);
        return value != "0" && value != "off" && value != "false";
    }();
    return enabled;
}

[[nodiscard]] inline bool prefill_merge_throughput_verbose() {
    static const bool verbose = [] {
        const char* text = std::getenv("NINFER_PREFILL_MERGE_THROUGHPUT_LOG");
        return text != nullptr && *text != '\0' && std::string(text) != "0";
    }();
    return verbose;
}

// task-47: measured prefill-merge throughput gate.
//
// prefill_batch_fit prices a merged rectangle against separate rows with a fixed cost model
// (460 ms + 0.58 ms/token). It cannot see QSA host uploads, the pinned-tier pressure or the
// DFlash2 per-row cap, so a rectangle the model calls cheaper can be slower in wall time per
// token (measured C4 2x1024 merged ~1.23k tok/s against two independent 4096-token single-lane
// passes ~1.63k tok/s). This gate compares the realized wall-clock throughput of merged passes
// with the realized wall-clock throughput of single-lane prefill passes in the same process:
//   * block merge when merged_tps < 90% of separate_tps after >= 2 merged samples and >= 2
//     full-size separate baseline samples;
//   * while blocked, keep merge off and open a probe after the backoff delay (task-50 allows a
//     stable GROWN shape to open one earlier): the probe resets the merged EWMA and lets the
//     model fit turn merge on again for fresh samples;
//   * a probe resumes merge only when merged_tps >= 95% of separate_tps (the 90..95% band is
//     hysteresis: active stays active, blocked stays blocked);
//   * failed probes back off 10 s -> 20 s -> 40 s -> 80 s -> 120 s (cap).
// task-50 warmup / steady-state guards (task-48 observed cold startup merged samples blocking a
// healthy 3x1024 C3 merge for 10 s, then shape-shrink probes churning the C8 tail):
//   * the merged arm needs a new measurement epoch: startup, every fit-shape change and every
//     probe open reset its EWMA and discard the next 3 merged samples. The separate baseline is
//     warmed separately (>= 2 full-size samples) and keeps its EWMA across probes;
//   * samples under 512 tokens are ignored: a window/tail pass measures startup overhead, not
//     steady pass throughput (the 487-token startup pass in task-48 was one such sample);
//   * a changed shape opens a probe only when it GROWS (more lanes, or wider at the same lane
//     count), has been observed unchanged for >= 4 scheduling passes and the block is >= 5 s old.
//     Tails / shrinking lane counts / starting-frame ramp changes therefore wait for the timed
//     probe. After any probe opens, further shape-change probes are disabled until the block is
//     cleared (or a new block starts), so a failed shape probe cannot churn shapes; timed probes
//     still retry with the 10/20/40/80/120 s backoff.
// With an arm unmeasured the gate is neutral and the model fit decides exactly as before, so a
// merge that is really faster at C8 keeps its default. Samples are token-weighted EWMAs over an
// 8192-token window (roughly the last two full 4096-token single-lane passes).
inline constexpr std::uint32_t kPrefillMergeWarmupSamples       = 3;
inline constexpr std::uint32_t kPrefillMergeShapeStablePasses    = 4;
inline constexpr double kPrefillMergeShapeProbeMinAgeSeconds     = 5.0;

struct PrefillMergeThroughput {
    double merged_tps   = -1.0; // token-weighted EWMA, tokens/second, -1 = unmeasured
    double separate_tps = -1.0;
    std::uint64_t merged_samples   = 0; // samples in the current measurement epoch
    std::uint64_t separate_samples = 0;
    std::uint32_t merged_warmup_remaining = kPrefillMergeWarmupSamples;
    std::uint64_t merged_warmup_skipped = 0; // diagnostics: startup/transition samples discarded
    std::uint32_t shape_passes          = 0; // consecutive observes of the current fit shape
    bool shape_probe_used               = false; // one early shape probe per block epoch
    std::chrono::steady_clock::time_point blocked_at{};
    bool blocked = false; // measured gate suppresses merge
    bool probing = false; // a blocked probe is allowed to turn merge on for fresh samples
    std::uint32_t probe_failures = 0;
    std::chrono::steady_clock::time_point probe_after{};
    std::uint32_t blocked_lanes = 0; // shape of the measurement that caused the block
    std::uint32_t blocked_width = 0;
    std::uint64_t blocks         = 0; // diagnostics
    std::uint64_t probes         = 0;
    std::uint64_t probe_successes = 0;
    std::uint64_t shape_changes  = 0;
    std::uint64_t epoch_resets   = 0; // task-62: state/EC geometry transitions
};

// task-52: dynamic P0-7 turn quota for a long single-lane prefill beside a ready decode lane.
//
// decode_turns_per_prefill counts passes, not wall time. P0-7 calibrated Auto=3 on short
// (1024-token) prefill turns; a long-context QSA host-tier 4096-token turn can take 2.5-5 s, so
// three decode rounds per turn still starves a decode lane to 1-5 tok/s (live 106k prefill:
// ~819 tok/s prefill, decode 1-5 tok/s, no WDDM yet). When the most recent prefill turn was
// single-lane and longer than kPrefillDecodeLongTurnSeconds, raise the quota so decode may spend
// up to `time_share` of that turn's wall time in measured decode rounds:
//   turns = max(base, ceil(prefill_turn_seconds * share / decode_turn_seconds)), capped.
// Merged prefill turns keep the mode's base quota (C8 merge/fairness and the P0-7 short-turn
// calibration are untouched), and base <= 1 (Stable strict alternation) is never raised.
// Unknown/zero timings or a non-positive share keep the base. The engine feeds EWMA wall times
// measured around run_decode_round() and around the committed single-lane/replay turn.
inline constexpr double kPrefillDecodeLongTurnSeconds = 1.0;
inline constexpr double kPrefillDecodeTimeShare       = 0.5;
inline constexpr std::uint32_t kPrefillDecodeMaxTurns = 32;

[[nodiscard]] inline std::uint32_t effective_decode_turns_per_prefill(
    std::uint32_t base_turns, double prefill_turn_seconds, double decode_turn_seconds,
    bool last_prefill_single_lane, double time_share = kPrefillDecodeTimeShare,
    double long_turn_seconds = kPrefillDecodeLongTurnSeconds,
    std::uint32_t max_turns = kPrefillDecodeMaxTurns) noexcept {
    if (base_turns <= 1 || !last_prefill_single_lane) { return base_turns; }
    if (!(prefill_turn_seconds > long_turn_seconds) || !(decode_turn_seconds > 0.0) ||
        !(time_share > 0.0) || !std::isfinite(prefill_turn_seconds) ||
        !std::isfinite(decode_turn_seconds)) {
        return base_turns;
    }
    const double wanted =
        std::ceil(prefill_turn_seconds * time_share / decode_turn_seconds);
    if (!(wanted > static_cast<double>(base_turns))) { return base_turns; }
    if (!(wanted < static_cast<double>(max_turns))) { return max_turns; }
    return static_cast<std::uint32_t>(wanted);
}

class PolicyController {
public:
    PolicySignals signals;
    PolicyActuator expert_path;
    PolicyActuator prefetch;
    PolicyActuator graph;
    PolicyActuator warm_mirror; // 1y.7: keep managed copies in the pinned tier
    PolicyActuator freeze_set;
    // v8 9.3: enabled == true means SERIAL admission is in force (the engine fills one lane).
    PolicyActuator concurrency;
    // 13.5: enabled == true means a prefill pass may carry several lanes' chunks at once. The first
    // criterion is arithmetic on the queued lanes' token counts (prefill_batch_fit), identical for
    // every pass of the same shape. task-47 adds the measured throughput gate below because that
    // model cannot see QSA/host upload or the per-row cap; the agreement run still keeps a wash
    // from flapping the switch.
    PolicyActuator prefill_merge;
    std::uint32_t prefill_queued  = 0;
    std::uint32_t prefill_waiting = 0;
    double prefill_merged_ms     = -1.0;
    double prefill_separate_ms   = -1.0;
    // task-47: measured throughput gate state and thresholds. The model fit above stays the first
    // gate; this only vetoes/restores its answer from measured merged vs single-lane throughput.
    static constexpr double kPrefillMergeBlockRatio        = 0.90;
    static constexpr double kPrefillMergeResumeRatio       = 0.95;
    static constexpr std::uint32_t kPrefillMergeMinMergedSamples    = 2;
    static constexpr std::uint32_t kPrefillMergeMinSeparateSamples  = 2;
    static constexpr std::uint32_t kPrefillMergeMinTokens           = 512;
    static constexpr double kPrefillMergeEwmaWindowTokens  = 8192.0;
    static constexpr double kPrefillMergeProbeBaseSeconds  = 10.0;
    static constexpr double kPrefillMergeProbeMaxSeconds   = 120.0;
    PrefillMergeThroughput prefill_merge_throughput;
    std::uint32_t prefill_fit_lanes = 0; // current fit rectangle shape (lanes x class width)
    std::uint32_t prefill_fit_width = 0;
    bool prefill_merge_measure_gate = true; // test/operator hook (env handled by the helper above)
    ninfer::ControllerMode mode = ninfer::controller_mode();
    double link_gbps    = 0.0;
    std::uint64_t layers = 0;

    void observe_fetch(double micros) { signals.fetch_us += (micros - signals.fetch_us) / 16.0; }

    void observe_upload(double micros, std::uint32_t experts) {
        if (experts == 0) { return; }
        const double per = micros / static_cast<double>(experts);
        signals.upload_us_per_expert += (per - signals.upload_us_per_expert) / 16.0;
    }

    void observe_misses(std::uint32_t experts) {
        signals.miss_per_layer += (static_cast<double>(experts) - signals.miss_per_layer) / 16.0;
    }

    void observe_layer(double ens_ms, double gpu_ms, double wall_ms) {
        signals.ens_ms += (ens_ms - signals.ens_ms) / 16.0;
        signals.gpu_ms += (gpu_ms - signals.gpu_ms) / 16.0;
        signals.wall_ms += (wall_ms - signals.wall_ms) / 16.0;
    }

    void observe_coverage(double static_pct, double no_miss_pct, double capturable_pct,
                          double capt_free_pct = -1.0, double capt_ready_pct = -1.0) {
        signals.static_pct     = static_pct;
        signals.no_miss_pct    = no_miss_pct;
        signals.capturable_pct = capturable_pct;
        signals.capt_free_pct  = capt_free_pct;
        signals.capt_ready_pct = capt_ready_pct;
    }

    void observe_decode(double tps) { signals.decode_tps = tps; }

    // One FFN layer is fully observed, on whichever path ran it. Every path increments this
    // exactly once per layer: the fused form through step(), the split form (e2's gate/up/down
    // entry) through here. It is the panel's window arithmetic that depends on it - `layers % 40`
    // in report() and `layers % 32` in step() - so a path that never advances it either prints
    // every layer (counter stuck at 0) or never prints at all.
    void note_layer() noexcept { ++layers; }

    // v8 9.3: the engine's live lane count, one observation per scheduling pass.
    void observe_lanes(std::uint32_t busy) { signals.lanes_busy = busy; }

    // 13.4: how much of the paged KV edge the last window actually used, 0..1 (-1 = unmeasured).
    // The KV slow dial's only structural input: an edge that is never approached is device memory
    // the expert pool could use, and an edge that saturates is the opposite statement. Fed by the
    // engine worker once per window from the program's own physical usage, never estimated here.
    void observe_kv_pool(double occupancy) { signals.kv_occupancy = occupancy; }

    // v8 9.2 row 3: the real frozen state of the stream currently being served.
    void observe_freeze_state(bool frozen) { signals.freeze_active = frozen ? 1.0 : 0.0; }

    // v8 9.3: the engine marks whether the layer about to run is prefill or decode.
    void observe_prefill(bool active) { signals.in_prefill = active; }

    // task-19 entry point: the split path already computes host_routes_gate (the host-routed
    // gate-run candidates) and its route-value denominator. Keep both as split-path diagnostics;
    // since 2026-12-26 the controller no longer spends QSA slots on a non-pressure alias trade.
    void observe_host_alias(std::uint32_t host_routes, std::uint32_t values) {
        if (values == 0) { return; }
        signals.host_alias_routes = host_routes;
        signals.host_alias_values = values;
        signals.host_alias_pct =
            100.0 * static_cast<double>(host_routes) / static_cast<double>(values);
        signals.host_alias_ewma_pct =
            signals.host_alias_ewma_pct < 0.0
                ? signals.host_alias_pct
                : signals.host_alias_ewma_pct +
                      (signals.host_alias_pct - signals.host_alias_ewma_pct) / 64.0;
        if (signals.host_alias_peak_pct < 0.0 ||
            signals.host_alias_pct > signals.host_alias_peak_pct) {
            signals.host_alias_peak_pct = signals.host_alias_pct;
        }
    }
    [[nodiscard]] double host_alias_excess_pct() const {
        const double peak = std::max(signals.host_alias_pct, signals.host_alias_peak_pct);
        return peak < 0.0 || signals.host_alias_ewma_pct < 0.0
                   ? -1.0
                   : peak - signals.host_alias_ewma_pct;
    }
    // Current-window excess for diagnostics/tests; never a stale peak.
    [[nodiscard]] double host_alias_current_excess_pct() const {
        return signals.host_alias_pct < 0.0 || signals.host_alias_ewma_pct < 0.0
                   ? -1.0
                   : signals.host_alias_pct - signals.host_alias_ewma_pct;
    }

    // The engine worker's WDDM governor publishes its hysteretic pressure state and the sample
    // that produced it. The pool dial may only grow when this is false (auto/performance); the
    // shrink itself stays with the governor, whose idle-contract and graph-release path is the
    // existing safety mechanism. One producer (the worker thread) and one consumer (the dial).
    void observe_device_pressure(bool active, double free_mib, double high_mib = -1.0) {
        signals.device_pressure = active;
        if (active) {
            // Pressure (and the post-pressure recovery that owns the geometry until the baseline
            // is restored) suspends the no-pressure growth state immediately: a stale growth
            // verdict must not land against the restored baseline even if no layer window ran
            // while the pressure/recovery was active.
            if (pool_dial.in_flight) {
                pool_dial.in_flight = false;
                pool_dial.up_paid = false;
            }
            pool_dial.up_by_headroom = false;
            pool_dial.headroom_step_mb = 0.0;
            pool_dial.headroom_applied = false;
        }
        signals.device_free_mib = free_mib;
        signals.device_high_mib = high_mib;
    }

    // 13.5: what a merged prefill pass would cost against running the same rows one lane at a time.
    // The engine feeds this from prefill_batch_fit every scheduling pass, so the controller never
    // prices a merge itself - it holds the state the arithmetic asks for.
    void observe_prefill_fit(std::uint32_t queued, double merged_ms, double separate_ms) {
        prefill_queued      = queued;
        prefill_merged_ms   = merged_ms;
        prefill_separate_ms = separate_ms;
    }

    // Requests with prefill work that are not in a pass yet (waiting for a lane, or mid-bind).
    // Without this the merge can never bootstrap: with the hold off, a lane starts prefilling the
    // pass after it binds, so a second row is never waiting when the fit is priced.
    void observe_prefill_waiting(std::uint32_t waiting) { prefill_waiting = waiting; }

    // task-47: the current fit rectangle (lanes x class width). The measured throughput gate keys
    // its block to this shape. task-50: a shape change starts a fresh merged measurement epoch
    // (warmup) and the number of consecutive passes with the same shape gates shape-change
    // probes, so starting-frame ramps and shrinking tails do not churn the gate.
    void observe_prefill_shape(std::uint32_t lanes, std::uint32_t width) noexcept {
        auto& state = prefill_merge_throughput;
        if (lanes != prefill_fit_lanes || width != prefill_fit_width) {
            prefill_fit_lanes = lanes;
            prefill_fit_width = width;
            ++state.shape_changes;
            state.shape_passes = (lanes >= 2 && width > 0) ? 1U : 0U;
            // Earlier merged samples were taken on another rectangle and the first passes of the
            // new one can still be cold/transitional: discard them instead of mixing shapes.
            state.merged_tps              = -1.0;
            state.merged_samples          = 0;
            state.merged_warmup_remaining = kPrefillMergeWarmupSamples;
        } else if (lanes >= 2 && width > 0) {
            ++state.shape_passes;
        }
    }

    // task-62: a state-image or expert-pool geometry transition (idle tail shrink, admission-pre
    // grow, the EC reclaim/credit pool resize, WDDM pool resize) invalidates the measured merge
    // evidence: the separate baseline and merged EWMA were taken under another state/EC
    // geometry, and reusing them blocked a fresh 4x1024 burst on its first two post-grow
    // samples (task-61 ratio 0.81, then 0.52/0.66/0.61 probe failures). Start a fresh epoch:
    // discard BOTH arms' samples and EWMAs, clear any old block/probe verdict, and re-arm the
    // 3-merged-pass warmup. The static prefill_batch_fit decision is untouched; fresh evidence
    // (2 merged + 2 separate after warmup) is required before the gate can block again.
    void reset_prefill_merge_epoch(const char* why = "geometry") noexcept {
        auto& state = prefill_merge_throughput;
        const bool had_measurement =
            state.merged_samples != 0 || state.separate_samples != 0 || state.blocked ||
            state.probing || state.merged_tps >= 0.0 || state.separate_tps >= 0.0;
        if (had_measurement) {
            std::fprintf(stderr,
                         "[ctl] prefill merge throughput: epoch reset (%s) merged_samples=%llu "
                         "separate_samples=%llu blocked=%d probing=%d -> re-warmup (%u merged)\n",
                         why != nullptr ? why : "geometry",
                         static_cast<unsigned long long>(state.merged_samples),
                         static_cast<unsigned long long>(state.separate_samples),
                         state.blocked ? 1 : 0, state.probing ? 1 : 0,
                         kPrefillMergeWarmupSamples);
            std::fflush(stderr);
        }
        state.merged_tps              = -1.0;
        state.separate_tps            = -1.0;
        state.merged_samples          = 0;
        state.separate_samples        = 0;
        state.merged_warmup_remaining = kPrefillMergeWarmupSamples;
        state.blocked                 = false;
        state.probing                 = false;
        state.probe_failures          = 0;
        state.shape_probe_used        = false;
        state.blocked_lanes           = 0;
        state.blocked_width           = 0;
        state.blocked_at              = {};
        state.probe_after             = {};
        state.shape_passes            = 0;
        ++state.epoch_resets;
    }

    // task-47: one committed merged pass: tokens it processed and its wall-clock seconds (the
    // engine times the advance+commit branch). A token-weighted EWMA keeps large passes from
    // being drowned by tiny tails. Samples that arrive while the gate is blocking are the old
    // switch draining and are ignored; a probe resets the merged arm before collecting fresh ones.
    void observe_prefill_merge_pass(std::uint32_t tokens, double seconds) {
        if (!prefill_merge_measure_gate || !prefill_merge_throughput_gate_enabled()) { return; }
        if (tokens < kPrefillMergeMinTokens || !(seconds > 0.0) || !std::isfinite(seconds)) {
            return;
        }
        const double tps = static_cast<double>(tokens) / seconds;
        auto& state      = prefill_merge_throughput;
        if (prefill_merge_throughput_verbose()) {
            std::fprintf(stderr,
                         "[prefill-merge-throughput] merged tokens=%u wall_ms=%.1f tps=%.1f "
                         "ewma=%.1f samples=%llu blocked=%d probing=%d\n",
                         tokens, seconds * 1000.0, tps, state.merged_tps,
                         static_cast<unsigned long long>(state.merged_samples),
                         state.blocked ? 1 : 0, state.probing ? 1 : 0);
            std::fflush(stderr);
        }
        if (state.blocked && !state.probing) { return; }
        if (state.merged_warmup_remaining > 0) {
            // task-50: the first merged passes after startup / a shape change / a probe open are
            // cold or transitional; they must not trip the 90% block or fail a probe.
            --state.merged_warmup_remaining;
            ++state.merged_warmup_skipped;
            if (prefill_merge_throughput_verbose()) {
                std::fprintf(stderr,
                             "[prefill-merge-throughput] merged warmup skip tokens=%u tps=%.1f "
                             "remaining=%u\n",
                             tokens, tps, state.merged_warmup_remaining);
                std::fflush(stderr);
            }
            return;
        }
        const double alpha =
            static_cast<double>(tokens) /
            (static_cast<double>(tokens) + kPrefillMergeEwmaWindowTokens);
        state.merged_tps =
            state.merged_tps < 0.0 ? tps : state.merged_tps + (tps - state.merged_tps) * alpha;
        ++state.merged_samples;
        evaluate_prefill_merge_throughput();
    }

    // task-47: one committed single-lane prefill pass (the separate baseline). Recorded even
    // while the gate blocks, so the baseline keeps following the current workload and the next
    // probe is compared against fresh evidence. task-50: a warmed baseline needs >= 2 full-size
    // samples (kPrefillMergeMinSeparateSamples / kPrefillMergeMinTokens); the early tail/startup
    // samples do not satisfy it, and the token-weighted EWMA lets later steady passes take over.
    void observe_prefill_separate_pass(std::uint32_t tokens, double seconds) {
        if (!prefill_merge_measure_gate || !prefill_merge_throughput_gate_enabled()) { return; }
        if (tokens < kPrefillMergeMinTokens || !(seconds > 0.0) || !std::isfinite(seconds)) {
            return;
        }
        const double tps = static_cast<double>(tokens) / seconds;
        auto& state      = prefill_merge_throughput;
        if (prefill_merge_throughput_verbose()) {
            std::fprintf(stderr,
                         "[prefill-merge-throughput] separate tokens=%u wall_ms=%.1f tps=%.1f "
                         "ewma=%.1f samples=%llu blocked=%d probing=%d\n",
                         tokens, seconds * 1000.0, tps, state.separate_tps,
                         static_cast<unsigned long long>(state.separate_samples),
                         state.blocked ? 1 : 0, state.probing ? 1 : 0);
            std::fflush(stderr);
        }
        const double alpha =
            static_cast<double>(tokens) /
            (static_cast<double>(tokens) + kPrefillMergeEwmaWindowTokens);
        state.separate_tps = state.separate_tps < 0.0
                                 ? tps
                                 : state.separate_tps + (tps - state.separate_tps) * alpha;
        ++state.separate_samples;
        // Decisions are taken when merged evidence arrives: a baseline update alone must not
        // judge merged samples from a previous shape against the current fit rectangle.
    }

    [[nodiscard]] bool prefill_merge_measured_blocked() const noexcept {
        return prefill_merge_throughput.blocked && !prefill_merge_throughput.probing;
    }

    static std::chrono::steady_clock::duration
    prefill_merge_probe_delay(std::uint32_t failures) noexcept {
        double seconds = kPrefillMergeProbeBaseSeconds;
        for (std::uint32_t i = 0; i < failures && seconds < kPrefillMergeProbeMaxSeconds; ++i) {
            seconds *= 2.0;
        }
        if (seconds > kPrefillMergeProbeMaxSeconds) { seconds = kPrefillMergeProbeMaxSeconds; }
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds));
    }

    void open_prefill_merge_probe(const char* why) {
        auto& state   = prefill_merge_throughput;
        state.probing = true;
        // task-50: one early shape probe per block epoch. Once any probe opens, further
        // shape-change probes wait for the block/probe cycle to clear; timed probes still retry.
        state.shape_probe_used = true;
        // Fresh merged evidence only: the samples that caused the block belong to the old state
        // (and possibly the old shape), and the first probe passes can still be cold. The
        // separate baseline is kept.
        state.merged_tps              = -1.0;
        state.merged_samples          = 0;
        state.merged_warmup_remaining = kPrefillMergeWarmupSamples;
        ++state.probes;
        std::fprintf(stderr,
                     "[ctl] prefill merge throughput: PROBE (%s) fit_shape=%ux%u "
                     "blocked_shape=%ux%u separate=%.1f tok/s need=%u merged_samples, "
                     "%u separate + %u warmup\n",
                     why, prefill_fit_lanes, prefill_fit_width, state.blocked_lanes,
                     state.blocked_width, state.separate_tps, kPrefillMergeMinMergedSamples,
                     kPrefillMergeMinSeparateSamples, kPrefillMergeWarmupSamples);
        std::fflush(stderr);
    }

    // Called by want_prefill_merge() before the model fit answer is read. Returns true when the
    // measured gate vetoes merge this pass. A due probe (time or changed shape) is opened here so
    // the model fit can turn the merge back on for fresh samples.
    [[nodiscard]] bool prefill_merge_throughput_suppresses() {
        auto& state = prefill_merge_throughput;
        if (!state.blocked) { return false; }
        if (state.probing) { return false; }
        const auto now   = clock_now();
        const bool due   = now >= state.probe_after;
        const bool shape_grew =
            prefill_fit_lanes >= 2 && prefill_fit_width > 0 &&
            (prefill_fit_lanes > state.blocked_lanes ||
             (prefill_fit_lanes == state.blocked_lanes &&
              prefill_fit_width > state.blocked_width));
        // task-50: tails/shrinking lane counts and starting-frame ramps must not open a shape
        // probe. Only a stable GROWN rectangle, after the block has aged past its settle delay,
        // may do so - and only once per block epoch (open_prefill_merge_probe marks it used).
        const auto min_age = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(kPrefillMergeShapeProbeMinAgeSeconds));
        const bool shape_probe_allowed =
            !state.shape_probe_used && shape_grew &&
            state.shape_passes >= kPrefillMergeShapeStablePasses &&
            now >= state.blocked_at + min_age;
        if (!due && !shape_probe_allowed) { return true; }
        open_prefill_merge_probe(shape_probe_allowed && !due ? "shape" : "interval");
        return false;
    }

    void evaluate_prefill_merge_throughput() {
        auto& state = prefill_merge_throughput;
        if (!prefill_merge_measure_gate || !prefill_merge_throughput_gate_enabled()) { return; }
        if (state.merged_samples < kPrefillMergeMinMergedSamples ||
            state.separate_samples < kPrefillMergeMinSeparateSamples) {
            return;
        }
        if (!(state.merged_tps > 0.0) || !(state.separate_tps > 0.0)) { return; }
        const double ratio = state.merged_tps / state.separate_tps;
        const auto now     = clock_now();
        if (state.blocked) {
            if (!state.probing) { return; }
            if (ratio >= kPrefillMergeResumeRatio) {
                state.blocked         = false;
                state.probing         = false;
                state.probe_failures  = 0;
                state.shape_probe_used = false;
                ++state.probe_successes;
                std::fprintf(stderr,
                             "[ctl] prefill merge throughput: PROBE OK merged=%.1f separate=%.1f "
                             "tok/s ratio=%.2f shape=%ux%u -> merge allowed\n",
                             state.merged_tps, state.separate_tps, ratio, prefill_fit_lanes,
                             prefill_fit_width);
            } else {
                state.blocked        = true;
                state.probing        = false;
                ++state.probe_failures;
                // This probe judged the current shape; a subsequent block must compare against it
                // (otherwise a shape probe that failed would re-open on every pass and ignore the
                // backoff).
                state.blocked_lanes  = prefill_fit_lanes;
                state.blocked_width  = prefill_fit_width;
                state.blocked_at     = now;
                const auto delay     = prefill_merge_probe_delay(state.probe_failures);
                state.probe_after    = now + delay;
                std::fprintf(stderr,
                             "[ctl] prefill merge throughput: PROBE FAIL merged=%.1f separate=%.1f "
                             "tok/s ratio=%.2f (< %.2f) failures=%u next_probe=%.0fs\n",
                             state.merged_tps, state.separate_tps, ratio,
                             kPrefillMergeResumeRatio, state.probe_failures,
                             std::chrono::duration<double>(delay).count());
            }
            std::fflush(stderr);
            return;
        }
        if (ratio < kPrefillMergeBlockRatio) {
            state.blocked        = true;
            state.probing        = false;
            state.probe_failures = 0;
            state.shape_probe_used = false;
            ++state.blocks;
            state.blocked_lanes  = prefill_fit_lanes;
            state.blocked_width  = prefill_fit_width;
            state.blocked_at     = now;
            const auto delay     = prefill_merge_probe_delay(0);
            state.probe_after    = now + delay;
            std::fprintf(stderr,
                         "[ctl] prefill merge throughput: BLOCK merged=%.1f separate=%.1f tok/s "
                         "ratio=%.2f (< %.2f) samples=%llu/%llu shape=%ux%u -> merge off; "
                         "probe in %.0fs\n",
                         state.merged_tps, state.separate_tps, ratio, kPrefillMergeBlockRatio,
                         static_cast<unsigned long long>(state.merged_samples),
                         static_cast<unsigned long long>(state.separate_samples),
                         state.blocked_lanes, state.blocked_width,
                         std::chrono::duration<double>(delay).count());
            std::fflush(stderr);
        }
    }

    // One 32 MiB host-to-device copy, timed once: the link the Device would read host experts over.
    // Replaced by a per-layer measurement once that path exists.
    void probe_link(std::uint64_t slot_bytes) {
        constexpr std::size_t kBytes = 32U << 20;
        void* host                   = nullptr;
        void* device                 = nullptr;
        if (cudaHostAlloc(&host, kBytes, cudaHostAllocMapped) != cudaSuccess) { return; }
        if (cudaMalloc(&device, kBytes) != cudaSuccess) {
            (void)cudaFreeHost(host);
            return;
        }
        cudaEvent_t begin = nullptr;
        cudaEvent_t end   = nullptr;
        if (cudaEventCreate(&begin) != cudaSuccess || cudaEventCreate(&end) != cudaSuccess) {
            (void)cudaFree(device);
            (void)cudaFreeHost(host);
            return;
        }
        float best = 1e9F;
        for (int round = 0; round < 3; ++round) {
            (void)cudaEventRecord(begin);
            (void)core::try_copy_bytes(device, host, kBytes, core::TransferDirection::HostToDevice,
                                       nullptr /* legacy default stream, as before */);
            (void)cudaEventRecord(end);
            (void)cudaEventSynchronize(end);
            float ms = 0.0F;
            (void)cudaEventElapsedTime(&ms, begin, end);
            if (ms < best) { best = ms; }
        }
        if (best > 0.0F) {
            link_gbps = static_cast<double>(kBytes) / (static_cast<double>(best) * 1e-3) / 1e9;
            signals.read_us_per_expert =
                static_cast<double>(slot_bytes) / (link_gbps * 1e9) * 1e6;
        }
        (void)cudaEventDestroy(begin);
        (void)cudaEventDestroy(end);
        (void)cudaFree(device);
        (void)cudaFreeHost(host);
    }

    [[nodiscard]] double host_cost_us() const {
        return signals.fetch_us + signals.miss_per_layer * signals.upload_us_per_expert;
    }
    [[nodiscard]] double device_cost_us() const {
        return signals.miss_per_layer * signals.read_us_per_expert;
    }
    [[nodiscard]] bool want_device_path() const {
        if (signals.read_us_per_expert <= 0.0) { return false; }
        return device_cost_us() < host_cost_us() * 0.8;
    }
    // Prefetch: the queue no longer decides this for itself (it used to close its own gate at a
    // written 10%). Two things take its place, and neither is a constant:
    //   1. exploration while nothing has been measured - a rule cannot judge a mechanism that has
    //      never run, and the revert loop below bounds what exploring costs;
    //   2. once bytes have been measured, "did anything the read-ahead fetched ever get used".
    //      Whether that is *worth* the I/O is not decided by a ratio here: drive() records the
    //      throughput the switch was flipped at and parks the actuator if the next window is 3%
    //      slower, which is the only measurement specific to this machine.
    //
    // Mode semantics (v8 12.2, prefetch row): stable defaults the read-ahead ON and closes it as
    // soon as the measured usefulness sits under D4's threshold - 0.10 is not a new constant, it
    // is the gate the plan itself measured with (Strata's read-ahead at 18 GiB, the same number
    // the queue's min_usefulness still reports); auto/performance hold the exploration form and
    // only a usefulness of exactly zero (nothing fetched was ever used) argues for off.
    // NINFER_CONTROLLER_PREFETCH_OFF is the pinned-arm opt-out (the same diagnostic pattern as
    // NINFER_CONTROLLER_SERIAL_OFF): the rule holds its current state forever, so an A/B can
    // compare a controller-driven read-ahead against a fixed one.
    [[nodiscard]] bool want_prefetch() const {
        static const bool pinned_off = std::getenv("NINFER_CONTROLLER_PREFETCH_OFF") != nullptr;
        if (pinned_off) { return prefetch.enabled; } // the operator pinned the switch
        if (signals.prefetch_usefulness < 0.0) { return true; } // nothing measured yet: explore
        if (mode == ninfer::ControllerMode::Stable) {
            return signals.prefetch_usefulness >= 0.10; // stable: 低有用率即关 (D4's threshold)
        }
        return signals.prefetch_usefulness > 0.0;
    }
    // Q20 / F3: this used to gate on `capturable` alone, which is a capacity statement. On an 8 GiB
    // pool capturable is 0% by construction, so the gate could never open there even on a layer that
    // needed no host at all - and on a larger pool it could open on a layer that still fetched and
    // published, which is worse. The gate is now the AND of the capacity statement and the measured
    // execution statement (capt_ready), which is the condition a captured whole layer really needs.
    //
    // Q30: the 90/95 percentages were a guess and have been replaced by the measurement they were
    // standing in for. At 19.4 GiB (the only tier that can capture today), two interleaved rounds:
    // graph on 43.6 / 43.7 tok/s, graph off 41.5 / 41.6 tok/s - the graph is worth +5.0%. The
    // condition is now structural rather than a rate: a captured whole layer replays a table, so
    // EVERY layer has to be host-free and static, not 90% of them. 100% is the capture's validity
    // requirement; anything less means a replayed layer would read a table it was not captured with.
    //
    // port (sm_89), phase two - why this actuator stays SHADOW: the +5% above is the WHOLE-STEP
    // decode graph, and that is a construction-time decision with no runtime flip path:
    //   * ProgramImpl::use_cuda_graph is a const member, frozen by the planner in
    //     model_instance.cpp's graph_ok (options.use_cuda_graph = graph_ok), so the object that
    //     would receive a set() has no writable field to receive it;
    //   * the capture body is chosen once at construction (graphs.cpp builds its plan under the
    //     use_cuda_graph branch); "runtime on" would mean capturing a step body that was not
    //     built to be captured;
    //   * the split path's host fetch waits on cudaStreamSynchronize inside the step
    //     (ffn.cpp, the line the NINFER_GRAPH_BUDGET=1 construction crash lands on), and a
    //     synchronize inside a capture is cudaErrorStreamCaptureUnsupported - so "runtime on"
    //     on any tier that still splits is structurally impossible, and on the only tier that
    //     does not (19.4 GiB) the graph is already on by construction.
    // The graph rule, decided by this controller and consumed by the construction decision:
    //   * measured capture state: capture when every layer is capturable AND fully covered -
    //     a structural fact, not a profit threshold;
    //   * nothing measured yet (construction asks before the first layer runs): ON. The old rule
    //     defaulted an unproven graph to OFF; the measured benefit of the whole-step graph is
    //     small, but it is not negative, and a capture that the guard below skips costs nothing -
    //     so the default is now on and only a measured structural failure (a layer that needs a
    //     host fetch inside the step) turns it off.
    [[nodiscard]] bool want_graph() const {
        if (signals.capt_ready_pct >= 0.0) {
            return signals.capt_ready_pct >= 100.0 && signals.static_pct >= 100.0;
        }
        if (signals.capturable_pct >= 0.0) {
            return signals.capturable_pct >= 100.0 && signals.static_pct >= 100.0;
        }
        return true;
    }
    // Q11/Q12: the 99% threshold is gone here too. Freezing is a state - the pool answered every
    // route in the window - and the keep/thaw decision is made by ExpertStream from the measured
    // static/tps after 32 layers. This actuator is the shadow view of that decision, so a cumulative
    // no_miss below 100% means "not a freeze candidate"; it never invents a percentage.
    [[nodiscard]] bool want_freeze() const { return signals.no_miss_pct >= 100.0; }

    // A managed warm copy pays a fill per admission and saves a read per hit, so it wins when
    // hit_ratio * cold_read > fill. Both sides are measured; the margin keeps it from flapping.
    [[nodiscard]] bool want_warm_mirror() const {
        if (signals.mirror_hit_ratio <= 0.0 || signals.mirror_fill_us_per_expert <= 0.0) {
            return false;
        }
        return signals.mirror_hit_ratio * signals.cold_read_us_per_expert >
               signals.mirror_fill_us_per_expert * 1.2;
    }

    // v8 9.3 - the serial rule. Measured on this box (same harness, only --max-concurrency
    // changes): 8 GiB pool (42.8% static) concurrent -39%; 12 GiB (58.2%) a wash; 17 GiB (84.3%)
    // concurrent +13%. The flip point sits between the wash and the win at 80% static - not a
    // percentage pulled from a table, the boundary of the region where the measurement says
    // multi-lane serving pays.
    //
    //   static < 80  && lanes > 1   -> serial (multi-lane admission is buying misses)
    //   static >= 80 && serial      -> rise is allowed (drive_concurrency re-verifies tps)
    //   anything else               -> hold the current state; a no-op flip is churn
    //
    // NINFER_CONTROLLER_SERIAL_OFF is the opt-out for a pinned-concurrency A/B arm (the same
    // diagnostic pattern as NINFER_STATIC_FAST_OFF): the rule holds its current state forever,
    // which is exactly "the operator chose the lane count". It is not a mode - a mode changes
    // what the controller optimizes for, this removes one actuator from the experiment.
    [[nodiscard]] bool want_serial() const {
        static const bool off = std::getenv("NINFER_CONTROLLER_SERIAL_OFF") != nullptr;
        if (off) { return concurrency.enabled; }
        if (signals.static_pct < 0.0) { return concurrency.enabled; } // unmeasured: hold
        if (signals.static_pct < 80.0) {
            if (signals.lanes_busy > 1) { return true; }
            return concurrency.enabled; // already serial-shaped: hold
        }
        // static >= 80: multi-lane serving can pay.
        if (mode == ninfer::ControllerMode::Stable) {
            return concurrency.enabled; // stable only lowers; a rise is refused outright
        }
        if (concurrency.enabled) {
            // Serial in force. Lanes > 1 means in-flight lanes are still draining - hold until
            // the state we are judging is the state we are in.
            return signals.lanes_busy > 1 ? true : false;
        }
        return false; // concurrent in force, healthy: keep it
    }

    // 13.5: the engine applies the decision on the thread that owns both the criterion and the
    // dispatch, so the actuator records rather than publishes. The parameter bus stays the record
    // for the knobs that outlive a pass (pool size, KV edge, the serial gate); this one is
    // recomputed every pass from arithmetic the engine already holds, and routing it through the
    // bus would make it depend on a tick that only the expert-stream path advances.
    void note_prefill_merge(bool enabled, const char* reason) {
        prefill_merge.enabled = enabled;
        prefill_merge.reason  = reason;
        prefill_merge.wired   = true;
        prefill_merge.agree   = 0;
    }

    // 13.5: merge when a rectangle exists and one pass prices cheaper than the rows apart. A 5%
    // margin keeps a wash from flapping; with no measurement yet the current state is held, so a
    // freshly started engine does not merge before it has a fit to merge on. task-47: when real
    // merged-pass throughput is clearly below the measured single-lane throughput, the measured
    // gate vetoes this answer until a probe finds merge competitive again.
    //
    // Scope, decided 2026-11-24: the merge is a QUEUED-BATCH optimisation, not a scheduling goal.
    // It applies to rows that are already staged when a pass runs - requests that arrived together
    // and were admitted together. It is deliberately NOT forced for requests that are already
    // executing: manufacturing that state needs admission to run ahead of the first dispatch, and
    // measured, the second request's binding only settles once a prefill dispatch happens, so
    // holding the dispatch to wait for it deadlocks (35 of 40 admission attempts came back
    // `tx_busy`). The engine keeps the switch and the fit and merges when the batch is there; a lone
    // request, or one whose neighbour is already running, is served exactly as before.
    [[nodiscard]] bool want_prefill_merge() {
        // task-47: a measured throughput loss vetoes the model fit until a probe finds merge
        // competitive again. Unmeasured arms leave the fit in charge (gate neutral).
        if (prefill_merge_measure_gate && prefill_merge_throughput_gate_enabled() &&
            prefill_merge_throughput_suppresses()) {
            return false;
        }
        // Bootstrap first: two or more requests with prefill work in the engine (one already
        // contributing a row, one waiting for a lane) is the state a merged pass exists for, and it
        // is the ONLY state in which holding admission can pay - a single request gains nothing from
        // waiting for a batch that will never form.
        if (prefill_queued + prefill_waiting >= 2 && prefill_queued < 2) { return true; }
        // With >=2 lanes and no rectangle that prices cheaper, the honest answer is "do not merge".
        // Holding the previous state here was how a bootstrapped-on controller stayed on forever
        // and kept the executor merging shapes the cost model had just refused.
        if (prefill_queued >= 2 && (prefill_merged_ms <= 0.0 || prefill_separate_ms <= 0.0)) {
            return false;
        }
        if (prefill_queued < 2) { return prefill_merge.enabled; }
        return prefill_merged_ms < prefill_separate_ms * 0.95;
    }

    void drive_prefill_merge(bool wired) {
        PolicyActuator& actuator = prefill_merge;
        if (actuator.settle_layers > 0) {
            --actuator.settle_layers;
            return;
        }
        const bool want = want_prefill_merge();
        if (want == actuator.enabled) {
            actuator.agree = 0;
            return;
        }
        // Two agreeing dispatches, not 32 layers: this decision is recomputed on every scheduling
        // pass, and the bootstrap state (two requests, one row) lasts only a few passes per burst -
        // a longer run would let the burst end before the switch ever moved.
        if (++actuator.agree < 2U) { return; }
        const bool was   = actuator.enabled;
        actuator.enabled = want;
        actuator.agree   = 0;
        actuator.settle_layers = 32;
        actuator.reason =
            want ? "fit: one pass cheaper"
                 : (prefill_merge_measured_blocked()
                        ? "measured: merged throughput below separate"
                        : "fit: rows apart cheaper");
        if (!wired) {
            actuator.enabled = was;
            actuator.reason  = "shadow";
            actuator.wired   = false;
            return;
        }
        const ParamReject reject = param_bus().set("prefill_merge", want ? 1.0 : 0.0, true);
        if (reject != ParamReject::Ok) {
            actuator.enabled = was;
            actuator.reason  = param_reject_text(reject);
            actuator.wired   = false;
            return;
        }
        actuator.wired = true;
        std::fprintf(stderr,
                     "[ctl] prefill merge %s->%s (%s, merged %.0fms vs separate %.0fms, queued %u)\n",
                     was ? "on" : "off", want ? "on" : "off", actuator.reason, prefill_merged_ms,
                     prefill_separate_ms, prefill_queued);
        std::fflush(stderr);
    }

    // v8 12.4: score = tps - lambda1*p99_latency - lambda2*miss*miss_cost. No per-request p99    // collection point exists yet, so the latency term uses the layer-wall EWMA x 40 as the
    // measured proxy (and 1000/tps when even that is absent, i.e. the timing switch is off); the
    // panel prints which proxy is in force. The lambdas are first-phase anchors, printable and
    // mode-scaled rather than tuned: stable quadruples the latency weight, performance nearly
    // zeroes it and doubles the miss weight. The decisions this phase come from the three measured
    // criteria; the score is the common denominator the later cost model (v8 12.5 step 3) needs.
    [[nodiscard]] double lambda_p99() const {
        switch (mode) {
        case ninfer::ControllerMode::Stable: return 2.0;
        case ninfer::ControllerMode::Performance: return 0.1;
        case ninfer::ControllerMode::Auto: break;
        }
        return 0.5;
    }
    [[nodiscard]] double lambda_miss() const {
        return mode == ninfer::ControllerMode::Performance ? 2.0 : 1.0;
    }
    [[nodiscard]] double latency_ms_per_token(const char** proxy = nullptr) const {
        if (signals.wall_ms > 0.0) {
            if (proxy != nullptr) { *proxy = "layer-wall x40"; }
            return signals.wall_ms * 40.0;
        }
        if (proxy != nullptr) { *proxy = "1000/tps (no layer timing)"; }
        return signals.decode_tps > 0.0 ? 1000.0 / signals.decode_tps : 0.0;
    }
    [[nodiscard]] double miss_cost_ms_per_token() const {
        return signals.miss_per_layer * signals.upload_us_per_expert * 40.0 / 1000.0;
    }
    [[nodiscard]] double score() const {
        if (signals.decode_tps <= 0.0) { return 0.0; }
        return signals.decode_tps - lambda_p99() * latency_ms_per_token() -
               lambda_miss() * miss_cost_ms_per_token();
    }

    // v8 12.5 step 4 - the L1 slow dial for the expert pool. One 512 MiB step at most per period
    // (60 s in auto, 30 s in performance, never in stable), judged by the window score (v8 12.4
    // step 2) with the same 3% tps guardrail drive() uses; only a direction that measured a
    // payoff is re-tried, and a direction that measured worse is reverted and backed off
    // exponentially. The application is deliberately indirect: bus.set parks the target with
    // the engine worker's executor, and the worker applies it through Engine::resize_expert_
    // pool's idle contract at its own scheduling point - a refusal there is logged and backs
    // the dial off, never bypassed. The dial re-reads the bus each window, so a refused or
    // clamped resize (the worker notes the real capacity back into the bus) is what the next
    // verdict actually sees.
    //
    // MEASURED CEILING (2026-11-06, e2, initial 8192 MiB, 4-lane traffic): ExpertCache::resize
    // is elastic only within the address reservation made at CONSTRUCTION (slots_max = the
    // construction capacity, expert_cache.cpp), so a step above the construction capacity is
    // clamped to it - and the slot alignment can even come out marginally BELOW the starting
    // capacity (8023 -> 8021 MiB), which the verdict then correctly reads as worse and reverts.
    // Upward crawling beyond the construction value is therefore structurally unreachable;
    // the dial's real headroom is [lo, slots_max], and a deployment that wants the pool to
    // reach a higher tier must reserve that tier at construction (the environment stays the
    // initial value channel, v8 12.1). The full chain WAS exercised live: park 8535 -> idle
    // window apply (clamped to 8021) -> ledger tps 117.9 -> 103.5 (-12%, past the 3% rail) ->
    // revert + exponential park. Under SATURATED traffic the idle window never arrives, so a
    // parked target simply waits - the dial does not treat "not yet" as a refusal (measured:
    // 88.8 s of back-to-back 2-lane traffic, zero applies, no bypass).
    struct SlowPoolDial {
        static constexpr double kStepMb = 512.0; // v8 12.3: 1024-19456, step 512
        double from_mb       = -1.0;   // capacity before the in-flight step
        double score_before  = 0.0;   // window score when the step was taken
        double tps_before    = -1.0;   // and the tps, for the shared 3% guardrail
        bool in_flight       = false;  // a step the bus accepted, verdict pending
        bool last_up         = false;
        bool up_paid         = false;  // a step up measured a better window (v8 12.5: only a
                                        // direction that measured a payoff moves again)
        // Free-headroom growth is evaluated against memory, not the decode score: once the
        // worker confirms the resize changed capacity, the step is accepted and never reverted
        // by the 3% score guardrail (that would bounce EC between two capacities forever).
        bool up_by_headroom       = false;
        double headroom_step_mb       = 0.0;  // requested step for that in-flight headroom grow
        bool headroom_applied = false; // worker confirmed the resize changed the live capacity
        bool stepped_once    = false;
        std::uint32_t park_windows    = 0;
        std::uint32_t refused_streak  = 0; // consecutive steps the idle contract refused
        std::uint32_t falsified       = 0; // consecutive steps that measured worse
        std::chrono::steady_clock::time_point last_step{};
        // The dial's own epoch: the FIRST step waits out the observation period too, so a
        // cold-start window (a warming miss EWMA, an artifact still paging in) cannot be the
        // baseline a step is judged on.
        std::chrono::steady_clock::time_point started_at{};
        bool started = false;
        // Silent-return diagnostics (printed on the [ctl] pool line): the dial's guards return
        // without a trace, so a window that never steps needs its blocker named.
        std::uint64_t blocked_prefill = 0;
        std::uint64_t blocked_tps = 0;
        std::uint64_t blocked_miss = 0;
        std::uint64_t blocked_period = 0;
        std::uint64_t blocked_pressure = 0; // windows the WDDM signal forbade growth in
        std::uint64_t pressure_shrinks  = 0; // governor shrinks the dial observed and reset for
        std::uint64_t headroom_steps    = 0; // accepted free-headroom growth steps
        std::uint64_t blocked_headroom  = 0; // windows free was below the band trigger
        std::uint64_t blocked_ceiling   = 0; // windows the pool ceiling left no useful step
        std::uint64_t blocked_unconfirmed = 0; // headroom step waiting for the worker apply
    } pool_dial;
    // task-72: a dynamic demand grow reserves its post-grow free budget until the triggering
    // requests drain. Headroom growth resumes at the next genuine idle sample, so
    // low-concurrency credits can still grow EC (task-68's credit-outstanding pause was
    // removed), while the full-state burst cannot consume the reserve before its state8 trough.
    bool pool_headroom_burst_hold = false;
    // task-90: state-profile QSA headroom coordination, enforced at pool_headroom_policy() so
    // BOTH slow dial paths (host-split slow_pool_step and worker-loop slow_pool_headroom_step)
    // and try_active_expert_pool_headroom_growth honour it:
    //   pool_headroom_hold      hard pause of EC headroom growth while a state-profile grow is
    //                           pending (bounded by the engine; never shrinks the existing EC).
    //   pool_headroom_floor_mib optional raised band floor while the QSA small-state profile is
    //                           active (0 = off; NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB).
    //   dials_suspended         true inside Program's recapture warm/capture dry runs: slow
    //                           dials return before any verdict, ledger entry or park.
    bool pool_headroom_hold = false;
    double pool_headroom_floor_mib = 0.0;
    bool dials_suspended = false;

    // 13.4 - the KV half of the L1 slow dial. Same lifecycle as the pool dial (one step per
    // period, one decision window between verdicts, the 3% tps rail, exponential park after a
    // falsified step, disabled in stable), with the direction inverted: the pool dial can only
    // grow its own reservation, the KV edge can only be spent down and won back. The rule is
    // structural rather than a tuned constant: an edge the last window never approached (occupancy
    // under a half) is device memory the expert pool could be serving from, so one step is spent
    // to find out; the 3% rail buys it back the moment the measurement says the step cost more
    // than it saved. Because the physical backing is never returned, growing back is exact
    // (DeviceKVPagePool::grow_capacity), which is what makes the revert a real experiment rather
    // than a one-way door.
    struct SlowKvDial {
        static constexpr double kOccupancyPct = 50.0; // "the edge is not being used"
        double from_pages    = -1.0; // edge before the in-flight step
        double score_before  = 0.0;
        double tps_before    = -1.0;
        bool in_flight       = false;
        bool last_down       = false;
        bool down_paid       = false; // a shrink measured a better window
        std::uint32_t park_windows   = 0;
        std::uint32_t refused_streak = 0;
        std::uint32_t falsified      = 0;
        std::chrono::steady_clock::time_point last_step{};
        bool started   = false;
        std::uint64_t blocked_prefill = 0;
        std::uint64_t blocked_tps     = 0;
        std::uint64_t blocked_period  = 0;
        std::uint64_t blocked_occupancy = 0;
        std::uint64_t steps = 0;      // applied steps this process
        std::uint64_t reverts = 0;    // steps undone by the rail
    } kv_dial;

    // Test seam: the dial's period is wall-clock, so the no-GPU tests drive it themselves.
    std::chrono::steady_clock::time_point (*clock_now)() = &std::chrono::steady_clock::now;
    // Non-pressure QSA trading was removed (2026-12-26): QSA starts at its mode/context default
    // (16K for q4native C4/262k) and stays there. Only the WDDM governor's emergency shrink and
    // recovery may move QSA at runtime; the pool dial grows from free headroom alone.

    // The pool's per-mode GROWTH policy. The down direction is the WDDM safety shrink and is
    // shared by all three modes (safety is not a throughput setting):
    //   stable       never grows; the startup pool is the ceiling and a pressure shrink is final.
    //   auto         grows on a measured miss cost at most one 512 MiB step per 60 s window.
    //   performance  the same evidence, one step per 30 s window (the faster exploration cadence).
    struct PoolGrowthRule {
        bool allow_growth = false;
        std::chrono::seconds period{60};
    };
    [[nodiscard]] PoolGrowthRule pool_growth_rule() const noexcept {
        switch (mode) {
        case ninfer::ControllerMode::Stable: return {false, std::chrono::seconds{60}};
        case ninfer::ControllerMode::Performance: return {true, std::chrono::seconds{30}};
        case ninfer::ControllerMode::Auto: break;
        }
        return {true, std::chrono::seconds{60}};
    }
    // The mode's steady free-memory band, derived from the WDDM governor's current HIGH mark and
    // the shared 1.1-1.2 GiB measured band. Disarmed until the governor has published a HIGH mark;
    // Stable and a missing/high-invalid mark return allow_growth=false.
    [[nodiscard]] PoolHeadroomPolicy pool_headroom_policy() const noexcept {
        // task-90: recapture dry runs and a pending state-profile grow must not consume free
        // bytes; the existing EC pool is never shrunk (no EC/QSA trade).
        if (dials_suspended) { return {}; }
        PoolHeadroomPolicy policy = pool_headroom_policy_for(
            mode, signals.device_high_mib, pool_headroom_reserve_mib_from_env());
        if (!policy.allow_growth) { return policy; }
        if (pool_headroom_hold || pool_headroom_burst_hold) {
            policy.allow_growth = false;
            return policy;
        }
        if (pool_headroom_floor_mib > 0.0 && pool_headroom_floor_mib > policy.low_mib) {
            const double width = policy.high_mib - policy.low_mib;
            policy.low_mib = pool_headroom_floor_mib;
            policy.high_mib = policy.low_mib + width;
        }
        return policy;
    }

    // Called on the engine worker after the governor's WDDM-pressure shrink has been applied
    // through the idle contract. The shrink is safety, not a falsified growth experiment: the
    // in-flight verdict names a capacity that no longer exists, so drop it and start a fresh
    // observation epoch. The next growth is judged on the post-pressure window and cannot
    // immediately hand back the memory the governor just returned.
    void note_pool_pressure_shrink(double from_mb, double to_mb) {
        auto& dial = pool_dial;
        dial.in_flight   = false;
        dial.up_paid     = false;
        dial.up_by_headroom = false;
        dial.headroom_step_mb = 0.0;
        dial.headroom_applied = false;
        dial.falsified   = 0;
        dial.refused_streak = 0;
        dial.park_windows = 0;
        dial.started     = false; // the next slow_pool_step starts a fresh observation epoch
        dial.last_step   = clock_now();
        ++dial.pressure_shrinks;
        std::fprintf(stderr,
                     "[ctl] pool dial epoch reset after WDDM pressure shrink %.0f -> %.0f MiB "
                     "(mode=%s)\n",
                     from_mb, to_mb, ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    // task-58/66: the state<->EC grow path shrank an already-credited expert pool back to its
    // startup baseline to fund a demand-driven StateImage grow. The geometry changed outside the
    // headroom dial, so restart its observation epoch (this is not a WDDM pressure shrink).
    void note_pool_state_ec_reclaim(double from_mb, double to_mb) {
        auto& dial = pool_dial;
        dial.in_flight   = false;
        dial.up_paid     = false;
        dial.up_by_headroom = false;
        dial.headroom_step_mb = 0.0;
        dial.headroom_applied = false;
        dial.falsified   = 0;
        dial.refused_streak = 0;
        dial.park_windows = 0;
        dial.started     = false;
        dial.last_step   = clock_now();
        std::fprintf(stderr,
                     "[ctl] pool dial epoch reset after state-EC reclaim %.0f -> %.0f MiB "
                     "(mode=%s)\n",
                     from_mb, to_mb, ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    // Called when a grow the dial already parked is withdrawn because pressure arrived before
    // the idle contract opened. That is neither an engine refusal nor a measured falsification.
    void note_pool_growth_cancelled() {
        auto& dial = pool_dial;
        dial.in_flight = false;
        dial.up_paid   = false;
        dial.up_by_headroom = false;
        dial.headroom_step_mb = 0.0;
        dial.headroom_applied = false;
        dial.started   = false;
        dial.last_step = clock_now();
        ++dial.blocked_pressure;
        std::fprintf(stderr, "[ctl] pool dial growth cancelled by WDDM pressure\n");
        std::fflush(stderr);
    }

    // task-68: the state grow path or an idle state-tail shrink withdrew a parked headroom
    // growth because the free bytes are reserved for StateImage grow-back. This is neither a
    // refusal by the idle contract nor a measured falsification: restart the dial epoch.
    void note_pool_growth_withdrawn_for_state() {
        auto& dial = pool_dial;
        dial.in_flight = false;
        dial.up_paid   = false;
        dial.up_by_headroom = false;
        dial.headroom_step_mb = 0.0;
        dial.headroom_applied = false;
        dial.started = false;
        dial.last_step = clock_now();
        std::fprintf(stderr,
                     "[ctl] pool headroom growth withdrawn for state-image grow (free reserved)\n");
        std::fflush(stderr);
    }

    // task-80: a parked free-headroom target became stale (StateImage credit ceiling lowered or
    // the free sample fell inside the band) before an active-safe apply. It was never applied,
    // so clear the in-flight verdict and restart the observation epoch; the next slow window
    // will plan from the current geometry.
    void note_pool_headroom_target_stale() {
        auto& dial = pool_dial;
        dial.in_flight = false;
        dial.up_paid = false;
        dial.up_by_headroom = false;
        dial.headroom_step_mb = 0.0;
        dial.headroom_applied = false;
        dial.started = false;
        dial.last_step = clock_now();
        std::fprintf(stderr,
                     "[ctl] pool headroom target cancelled (stale after state/ceiling/free "
                     "change)\n");
        std::fflush(stderr);
    }

    // task-72: hold headroom growth only for a post-grow burst reservation. Unlike the removed
    // task-68 credit-outstanding pause, this is set by a demand grow and cleared by the engine
    // at the next outstanding==0 sample. Low-concurrency idle credit still grows EC normally.
    void set_pool_headroom_burst_hold(bool held) noexcept {
        if (pool_headroom_burst_hold == held) { return; }
        pool_headroom_burst_hold = held;
        std::fprintf(stderr,
                     "[ctl] pool headroom burst hold %s\n",
                     held ? "on (EC reclaimed for demand grow; reserve protected until requests drain)"
                          : "off (idle; headroom growth resumes)");
        std::fflush(stderr);
    }

    [[nodiscard]] bool pool_headroom_burst_is_held() const noexcept {
        return pool_headroom_burst_hold;
    }

    // task-90: state-profile reservation hold. Set by the engine worker while a small-state QSA
    // profile growth is pending; cleared at target, on state>=3 restore, Stable/disabled or when
    // the bounded hold expires. It only suppresses EC growth; it never shrinks the pool.
    void set_pool_headroom_hold(bool held) noexcept {
        if (pool_headroom_hold == held) { return; }
        pool_headroom_hold = held;
        std::fprintf(stderr,
                     "[ctl] pool headroom hold %s (state-profile QSA; existing EC not shrunk)\n",
                     held ? "on (reserved for pending profile growth)"
                          : "off (profile target reached/disabled/expired; growth resumes)");
        std::fflush(stderr);
    }

    [[nodiscard]] bool pool_headroom_is_held() const noexcept {
        return pool_headroom_hold || pool_headroom_burst_hold;
    }

    // task-90: optional steady-free floor while the QSA small-state profile is active. Raises
    // the mode band's floor (keeping its width) so the slow dial cannot plan EC growth below it;
    // 0 restores the mode's original band. Never shrinks EC and never lowers the WDDM HI safety
    // floor already baked into the mode band.
    void set_pool_headroom_floor_mib(double floor_mib) noexcept {
        if (!(floor_mib > 0.0)) { floor_mib = 0.0; }
        if (std::abs(pool_headroom_floor_mib - floor_mib) < 0.5) { return; }
        const double previous = pool_headroom_floor_mib;
        pool_headroom_floor_mib = floor_mib;
        std::fprintf(stderr,
                     "[ctl] pool headroom floor %.0f -> %.0f MiB (state-profile QSA small-state; "
                     "band restores to the mode default when construction/off)\n",
                     previous, floor_mib);
        std::fflush(stderr);
    }

    [[nodiscard]] bool dials_are_suspended() const noexcept { return dials_suspended; }

    // task-90: publish a fresh post-resize control sample to the slow dials. The 200 ms WDDM tick
    // may still carry the pre-resize free (e.g. 1663.8 MiB before a +340 MiB QSA growth); planning
    // from it over-grows EC and eats the profile's WDDM margin. Negative = no sample, keep old.
    void note_resize_device_free_mib(double free_mib) noexcept {
        if (free_mib >= 0.0) { signals.device_free_mib = free_mib; }
    }


    // task-27: a pool step is parked but its idle window kept being deferred by host upload
    // leases. Do not let the dial's verdict clock expire on a capacity the engine has not
    // applied yet: extend the observation epoch and keep the in-flight verdict pending.
    void note_pool_resize_deferred() {
        if (pool_dial.in_flight) { pool_dial.last_step = clock_now(); }
    }

    // The engine worker applied a parked pool target to a different capacity. This is the
    // authoritative confirmation for a free-headroom step: it must not be inferred from a score
    // or from a free sample that unrelated allocations can move. A refused apply notes the old
    // capacity back through the bus, so the dial's existing refusal path is unchanged.
    void note_pool_resize_applied(double from_mb, double to_mb) {
        auto& dial = pool_dial;
        if (!dial.in_flight || !dial.up_by_headroom) { return; }
        if (std::abs(from_mb - dial.from_mb) > 1.0) { return; }
        if (to_mb > from_mb + 0.5) { dial.headroom_applied = true; }
    }

    // q4native/precision split path: drive the slow pool window on the same beat the fused path's
    // step() does. The split form calls this once per layer after note_layer() and after observing
    // its decode tps/misses. It does not pretend the fused path's other actuators ran: the bus
    // tick keeps the 32-layer cooldown moving, and slow_pool_step runs only at the window
    // boundary. signals.in_prefill is already set by the engine dispatch (observe_prefill) for
    // both path families, so no cost heuristic overwrites it here.
    void split_path_window() {
        auto& bus = param_bus();
        bus.tick();
        if (layers % 32 == 0) {
            bus.settle_pending(signals.decode_tps);
            slow_pool_step();
        }
    }

    void slow_pool_step() {
        // task-90: Program's recapture warm/capture is a synthetic dry run, not traffic. Do not
        // print verdicts, advance the ledger or park any pool target from it.
        if (dials_suspended) { return; }
        // task-90: hard reservation hold for a pending state-profile QSA grow. Return before the
        // headroom block and BEFORE the legacy miss-cost fallback (allow_growth=false alone would
        // fall through to the legacy direction, which must not fire from a hold).
        if (pool_headroom_hold) { return; }
        auto& bus  = param_bus();
        auto& dial = pool_dial;
        if (!bus.has_applier("expert_pool_mb")) { return; } // no engine worker on this thread
        const PoolGrowthRule rule = pool_growth_rule();
        if (!rule.allow_growth) {
            return; // stable: the dial never grows; the WDDM safety shrink is the only movement
        }
        if (signals.device_pressure) {
            // The governor owns the down direction while pressure is active. A grow must never
            // compete with it: in loop runtime the effective mode stays auto/performance here,
            // so this gate is the only thing that stops the dial from parking a grow.
            if (dial.in_flight) { dial.in_flight = false; dial.up_paid = false; }
            ++dial.blocked_pressure;
            return;
        }
        if (pool_headroom_burst_hold) { return; }
        if (signals.decode_tps <= 0.0) {
            ++dial.blocked_tps;
            return; // nothing measurable to judge by
        }
        // The same lesson the first live concurrency A/B taught (2026-11-05): a prefill layer's
        // interval carries a whole chunk, so its tps reads 0.4-9 tok/s and its miss count is a
        // cold-read artifact number. A step taken - or judged - inside a prefill window would
        // freeze a garbage baseline that any later, healthy window "improves on", so the dial
        // neither steps nor verifies there.
        if (signals.in_prefill) {
            ++dial.blocked_prefill;
            return;
        }
        if (dial.park_windows > 0) {
            --dial.park_windows;
            return;
        }
        const double now_mb = bus.get("expert_pool_mb");
        if (!(now_mb > 0.0)) { return; }
        const auto now    = clock_now();
        const auto period = rule.period;
        // The observation clock starts at the dial's first window; the first step waits out one
        // full period on it (the cold-start rule above).
        if (!dial.started) {
            dial.started     = true;
            dial.started_at  = now;
            dial.last_step   = now;
            dial.stepped_once = true; // gates the first step behind the same period check
            return;
        }
        if (now - dial.last_step < period) {
            ++dial.blocked_period;
            return;
        }

        const PoolHeadroomPolicy headroom = pool_headroom_policy();
        if (dial.in_flight) {
            // Verdict on the in-flight step. The engine's idle contract may have refused it
            // after the bus accepted it: the worker notes the pre-step capacity back into the
            // bus, which is how the dial sees a refusal without sharing a lock with the engine.
            if (now_mb == dial.from_mb) {
                const double attempted =
                    dial.up_by_headroom ? dial.headroom_step_mb : SlowPoolDial::kStepMb;
                dial.in_flight       = false;
                dial.up_by_headroom  = false;
                dial.headroom_step_mb = 0.0;
                dial.headroom_applied = false;
                ++dial.refused_streak;
                dial.park_windows = 4U << std::min(dial.refused_streak - 1U, 3U);
                dial.last_step    = now; // time-based worker path also respects the backoff
                std::fprintf(stderr,
                             "[ctl] pool dial %.0f MiB refused by the idle contract (streak %u, "
                             "parking %u windows) mode=%s\n",
                             dial.from_mb + attempted, dial.refused_streak,
                             dial.park_windows, ninfer::controller_mode_name(mode));
                std::fflush(stderr);
                return;
            }
            if (dial.up_by_headroom) {
                // Free-headroom growth is judged by whether the worker actually changed the
                // pool capacity, not by the decode score (a score revert would bounce EC
                // between two capacities) and not by a free sample that unrelated allocations
                // can move. Until the apply is confirmed the one request stays in flight;
                // parking another target on the old sample would stack steps and overshoot.
                if (!dial.headroom_applied) {
                    ++dial.blocked_unconfirmed;
                    return;
                }
                dial.in_flight       = false;
                dial.up_by_headroom  = false;
                dial.headroom_step_mb = 0.0;
                dial.headroom_applied = false;
                dial.up_paid         = true;
                dial.falsified       = 0;
                dial.refused_streak  = 0;
                ++dial.headroom_steps;
                std::fprintf(stderr,
                             "[ctl] pool headroom step accepted %.0f -> %.0f MiB (free %.1f, "
                             "band [%.0f..%.0f], mode=%s)\n",
                             dial.from_mb, now_mb, signals.device_free_mib, headroom.low_mib,
                             headroom.high_mib, ninfer::controller_mode_name(mode));
                std::fflush(stderr);
            } else {
                dial.in_flight     = false;
                const double score_now = score();
                const bool worse = score_now < dial.score_before ||
                                   (dial.tps_before > 0.0 &&
                                    signals.decode_tps < dial.tps_before * 0.97);
                if (worse) {
                    // Undo the step: the same 3% rule drive() uses, judged on the score the plan
                    // names (v8 12.4). The direction measured worse, so it loses its "paid" mark
                    // and the next probe backs off exponentially.
                    const ParamReject reject =
                        bus.set("expert_pool_mb", dial.from_mb, /*from_controller=*/true);
                    if (reject == ParamReject::Ok) {
                        bus.record("expert_pool_mb", now_mb, dial.from_mb, signals.decode_tps,
                                   -1.0);
                    }
                    if (dial.last_up) { dial.up_paid = false; }
                    ++dial.falsified;
                    dial.park_windows = 4U << std::min(dial.falsified - 1U, 3U);
                    dial.last_step    = now;
                    std::fprintf(stderr,
                                 "[ctl] pool dial step back %.0f -> %.0f MiB (score %.1f -> %.1f, "
                                 "tps %.1f -> %.1f; park %u windows) mode=%s\n",
                                 now_mb, dial.from_mb, dial.score_before, score_now,
                                 dial.tps_before, signals.decode_tps, dial.park_windows,
                                 ninfer::controller_mode_name(mode));
                    std::fflush(stderr);
                    return;
                }
                // The step paid: this direction has now measured a payoff (v8 12.5).
                dial.up_paid       = dial.up_paid || dial.last_up;
                dial.falsified     = 0;
                dial.refused_streak = 0;
            }
        }

        // Free memory is the primary pool direction whenever the WDDM governor has published its
        // HIGH mark and a current sample. The old miss/score rule remains as the fallback when
        // no governor sample exists (e.g. a CLI/test process with no worker-side governor).
        if (headroom.allow_growth) {
            if (signals.device_free_mib < 0.0) {
                ++dial.blocked_headroom;
                return;
            }
            const double hi = bus.hi_of("expert_pool_mb");
            const PoolHeadroomPlan plan = plan_pool_headroom_growth(
                headroom, signals.device_free_mib, now_mb, hi);
            if (plan.grow) {
                const ParamReject reject =
                    bus.set("expert_pool_mb", plan.target_mb, /*from_controller=*/true,
                            /*ignore_cooldown=*/true);
                if (reject != ParamReject::Ok) {
                    std::fprintf(stderr, "[ctl] pool headroom step refused by the bus: %s\n",
                                 param_reject_text(reject));
                    std::fflush(stderr);
                    dial.last_step = now; // retry after the next wall-clock window, not next loop
                    return;
                }
                bus.record("expert_pool_mb", now_mb, plan.target_mb, signals.decode_tps, -1.0);
                dial.from_mb        = now_mb;
                dial.score_before   = score();
                dial.tps_before     = signals.decode_tps;
                dial.in_flight      = true;
                dial.last_up        = true;
                dial.up_paid        = true;
                dial.up_by_headroom = true;
                dial.headroom_applied = false;
                dial.headroom_step_mb = plan.step_mb;
                dial.stepped_once   = true;
                dial.last_step      = now;
                std::fprintf(stderr,
                             "[ctl] pool headroom up %.0f -> %.0f MiB (free %.1f, band "
                             "[%.0f..%.0f], trigger %.0f, step %.0f, ceiling %.0f) mode=%s\n",
                             now_mb, plan.target_mb, signals.device_free_mib, headroom.low_mib,
                             headroom.high_mib, plan.trigger_mib, plan.step_mb, hi,
                             ninfer::controller_mode_name(mode));
                std::fflush(stderr);
                return;
            }
            if (now_mb + 32.0 > hi) {
                ++dial.blocked_ceiling;
            } else {
                ++dial.blocked_headroom;
            }
            return;
        }

        // Direction (legacy, no WDDM sample): the only pool-related cost the score can see is
        // misses (v8 12.4 step 3's "would moving back be better"), and the dial only moves UP on
        // its own - a step down exists as the revert above, which is where "both directions" get
        // their measurement. No miss cost means the pool already answers everything: turning the
        // dial can only introduce misses, so it holds.
        if (miss_cost_ms_per_token() <= 0.0) {
            ++dial.blocked_miss;
            return;
        }
        const double hi     = bus.hi_of("expert_pool_mb");
        const double target = now_mb + SlowPoolDial::kStepMb;
        if (target > hi) { return; } // the hard range edge (v8 12.1)
        const ParamReject reject = bus.set("expert_pool_mb", target, /*from_controller=*/true);
        if (reject != ParamReject::Ok) {
            // The bus owns the ladder (range/cooldown/executor); a refusal parks nothing - the
            // next window re-evaluates. Cooldown cannot fire at a 60 s cadence; this catch is
            // for the executor being detached mid-run (engine teardown).
            std::fprintf(stderr, "[ctl] pool dial refused by the bus: %s\n",
                         param_reject_text(reject));
            std::fflush(stderr);
            return;
        }
        bus.record("expert_pool_mb", now_mb, target, signals.decode_tps, -1.0);
        dial.from_mb      = now_mb;
        dial.score_before = score();
        dial.tps_before   = signals.decode_tps;
        dial.in_flight    = true;
        dial.last_up      = true;
        dial.up_by_headroom = false;
        dial.stepped_once = true;
        dial.last_step    = now;
        std::fprintf(stderr,
                     "[ctl] pool dial up %.0f -> %.0f MiB (score %.1f, miss %.2f/layer, "
                     "miss_cost %.3f ms/tok) mode=%s\n",
                     now_mb, target, dial.score_before, signals.miss_per_layer,
                     miss_cost_ms_per_token(), ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    // Graph-safe free-headroom dial. Whole-step CUDA graph decode never enters the host FFN split
    // path, so split_path_window() / slow_pool_step() (which need a decode layer tick and
    // decode_tps) cannot drive the pool there. EngineCore's worker loop calls this once per
    // scheduling pass, after the WDDM governor sample. It shares the dial's period, in-flight
    // verdict and apply confirmation with slow_pool_step(), needs no decode_tps and no prefill
    // state, and never touches QSA or state images: Stable is a no-op, growth uses only the
    // mode's free-headroom band, and pressure/refusal/hysteresis gates are shared.
    void slow_pool_headroom_step() {
        auto& bus = param_bus();
        auto& dial = pool_dial;
        if (!bus.has_applier("expert_pool_mb")) { return; }
        const PoolGrowthRule rule = pool_growth_rule();
        if (!rule.allow_growth) { return; } // stable
        const PoolHeadroomPolicy headroom = pool_headroom_policy();
        if (!headroom.allow_growth) { return; } // governor has not published HIGH/free yet
        if (signals.device_pressure || signals.device_free_mib < 0.0) { return; }
        if (pool_headroom_burst_hold) { return; }

        const double now_mb = bus.get("expert_pool_mb");
        if (!(now_mb > 0.0)) { return; }
        const auto now = clock_now();
        if (!dial.started) {
            dial.started = true;
            dial.started_at = now;
            dial.last_step = now;
            dial.stepped_once = true;
            return;
        }
        if (now - dial.last_step < rule.period) { return; }
        // The host path's park_windows is a count of 32-layer FFN windows. Under graph decode no
        // such window runs, so the worker's wall-clock period is the backoff; clearing the stale
        // count keeps a later host window from stalling on an already-expired backoff.
        if (dial.park_windows > 0) { dial.park_windows = 0; }

        if (dial.in_flight) {
            if (!dial.up_by_headroom) { return; } // legacy score verdict belongs to the host path
            if (now_mb == dial.from_mb) {
                const double attempted = dial.headroom_step_mb;
                dial.in_flight = false;
                dial.up_by_headroom = false;
                dial.headroom_step_mb = 0.0;
                dial.headroom_applied = false;
                ++dial.refused_streak;
                dial.park_windows = 4U << std::min(dial.refused_streak - 1U, 3U);
                dial.last_step = now;
                std::fprintf(stderr,
                             "[ctl] pool dial %.0f MiB refused by the idle contract (streak %u, "
                             "parking %u windows) mode=%s\n",
                             dial.from_mb + attempted, dial.refused_streak, dial.park_windows,
                             ninfer::controller_mode_name(mode));
                std::fflush(stderr);
                return;
            }
            if (!dial.headroom_applied) { return; }
            dial.in_flight = false;
            dial.up_by_headroom = false;
            dial.headroom_step_mb = 0.0;
            dial.headroom_applied = false;
            dial.up_paid = true;
            dial.falsified = 0;
            dial.refused_streak = 0;
            ++dial.headroom_steps;
            std::fprintf(stderr,
                         "[ctl] pool headroom step accepted %.0f -> %.0f MiB (free %.1f, band "
                         "[%.0f..%.0f], worker, mode=%s)\n",
                         dial.from_mb, now_mb, signals.device_free_mib, headroom.low_mib,
                         headroom.high_mib, ninfer::controller_mode_name(mode));
            std::fflush(stderr);
            dial.last_step = now; // one new step per wall-clock window even when no layer ticks
            return;
        }

        const double hi = bus.hi_of("expert_pool_mb");
        const PoolHeadroomPlan plan =
            plan_pool_headroom_growth(headroom, signals.device_free_mib, now_mb, hi);
        if (!plan.grow) { return; }
        const ParamReject reject = bus.set("expert_pool_mb", plan.target_mb,
                                           /*from_controller=*/true,
                                           /*ignore_cooldown=*/true);
        if (reject != ParamReject::Ok) {
            dial.last_step = now; // one log/retry per wall-clock window, not per loop pass
            std::fprintf(stderr, "[ctl] pool headroom step refused by the bus: %s\n",
                         param_reject_text(reject));
            std::fflush(stderr);
            return;
        }
        bus.record("expert_pool_mb", now_mb, plan.target_mb, signals.decode_tps, -1.0);
        dial.from_mb = now_mb;
        dial.score_before = score();
        dial.tps_before = signals.decode_tps;
        dial.in_flight = true;
        dial.last_up = true;
        dial.up_paid = true;
        dial.up_by_headroom = true;
        dial.headroom_applied = false;
        dial.headroom_step_mb = plan.step_mb;
        dial.stepped_once = true;
        dial.last_step = now;
        std::fprintf(stderr,
                     "[ctl] pool headroom up %.0f -> %.0f MiB (free %.1f, band [%.0f..%.0f], "
                     "trigger %.0f, step %.0f, ceiling %.0f) mode=%s worker\n",
                     now_mb, plan.target_mb, signals.device_free_mib, headroom.low_mib,
                     headroom.high_mib, plan.trigger_mib, plan.step_mb, hi,
                     ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    // The KV dial's period: v8 12.3's L1 cadence (60 s auto, 30 s performance), overridable so a
    // bounded acceptance can watch a real step land without waiting two minutes of wall clock.
    // Read once per process - the same rule the bus applies to its initial values.
    static std::chrono::seconds kv_dial_period() {
        static const std::chrono::seconds period = [] {
            if (const char* text = std::getenv("NINFER_KV_DIAL_PERIOD_MS"); text != nullptr) {
                const long long ms = std::strtoll(text, nullptr, 10);
                if (ms > 0) { return std::chrono::seconds{ms / 1000 + (ms % 1000 ? 1 : 0)}; }
            }
            return std::chrono::seconds{60};
        }();
        return period;
    }

    void slow_kv_step() {
        // task-90: same dry-run suspension as slow_pool_step (no verdict/ledger/park).
        if (dials_suspended) { return; }
        auto& bus  = param_bus();
        auto& dial = kv_dial;
        if (!bus.has_applier("kv_pages")) { return; }
        if (mode == ninfer::ControllerMode::Stable) { return; } // stable: KV keeps its edge
        if (signals.decode_tps <= 0.0) {
            ++dial.blocked_tps;
            return;
        }
        if (signals.in_prefill) {
            ++dial.blocked_prefill;
            return;
        }
        if (dial.park_windows > 0) {
            --dial.park_windows;
            return;
        }
        const double now_pages = bus.get("kv_pages");
        if (!(now_pages > 0.0)) { return; }
        const auto now = clock_now();
        auto period    = kv_dial_period();
        if (mode == ninfer::ControllerMode::Performance) { period = period / 2; }
        if (!dial.started) {
            dial.started   = true;
            dial.last_step = now;
            return; // the first step waits out one full observation period
        }
        if (now - dial.last_step < period) {
            ++dial.blocked_period;
            return;
        }
        if (dial.in_flight) {
            dial.in_flight = false;
            // The engine's idle contract may have refused the parked step: the worker notes the
            // pre-step edge back into the bus, which is how the dial sees a refusal without
            // sharing a lock with the engine.
            if (now_pages == dial.from_pages) {
                ++dial.refused_streak;
                dial.park_windows = 4U << std::min(dial.refused_streak - 1U, 3U);
                std::fprintf(stderr,
                             "[ctl] kv dial %.0f pages refused by the idle contract (streak %u, "
                             "parking %u windows) mode=%s\n",
                             dial.from_pages, dial.refused_streak, dial.park_windows,
                             ninfer::controller_mode_name(mode));
                std::fflush(stderr);
                return;
            }
            const double score_now = score();
            const bool worse = score_now < dial.score_before ||
                               (dial.tps_before > 0.0 &&
                                signals.decode_tps < dial.tps_before * 0.97);
            if (worse) {
                // Undo it: the edge goes back to where the step found it. Unlike the pool's
                // revert this one is exact, because the backing was never unmapped.
                const ParamReject reject =
                    bus.set("kv_pages", dial.from_pages, /*from_controller=*/true);
                if (reject == ParamReject::Ok) {
                    bus.record("kv_pages", now_pages, dial.from_pages, signals.decode_tps, -1.0);
                    ++dial.reverts;
                } else {
                    std::fprintf(stderr, "[ctl] kv dial revert refused by the bus: %s\n",
                                 param_reject_text(reject));
                    std::fflush(stderr);
                }
                dial.down_paid = false;
                ++dial.falsified;
                dial.park_windows = 4U << std::min(dial.falsified - 1U, 3U);
                dial.last_step    = now;
                std::fprintf(stderr,
                             "[ctl] kv dial step back %.0f -> %.0f pages (score %.1f -> %.1f, "
                             "tps %.1f -> %.1f; park %u windows) mode=%s\n",
                             now_pages, dial.from_pages, dial.score_before, score_now,
                             dial.tps_before, signals.decode_tps, dial.park_windows,
                             ninfer::controller_mode_name(mode));
                std::fflush(stderr);
                return;
            }
            dial.down_paid      = true;
            dial.falsified      = 0;
            dial.refused_streak = 0;
        }
        // Direction: spend the edge down while the measured occupancy says nobody is using it.
        // An unmeasured occupancy (-1) or one above the half means the edge is working: hold.
        if (signals.kv_occupancy < 0.0 ||
            signals.kv_occupancy * 100.0 >= SlowKvDial::kOccupancyPct) {
            ++dial.blocked_occupancy;
            return;
        }
        const double floor_pages = bus.lo_of("kv_pages");
        const double step        = std::max(1.0, std::floor(bus.hi_of("kv_pages") / 8.0));
        const double target      = std::max(floor_pages, now_pages - step);
        if (!(target < now_pages)) { return; } // already at the floor
        const ParamReject reject = bus.set("kv_pages", target, /*from_controller=*/true);
        if (reject != ParamReject::Ok) {
            std::fprintf(stderr, "[ctl] kv dial refused by the bus: %s\n",
                         param_reject_text(reject));
            std::fflush(stderr);
            return;
        }
        bus.record("kv_pages", now_pages, target, signals.decode_tps, -1.0);
        dial.from_pages   = now_pages;
        dial.score_before = score();
        dial.tps_before   = signals.decode_tps;
        dial.in_flight    = true;
        dial.last_down    = true;
        dial.last_step    = now;
        ++dial.steps;
        std::fprintf(stderr,
                     "[ctl] kv dial down %.0f -> %.0f page(s) (occupancy %.0f%%, score %.1f) "
                     "mode=%s\n",
                     now_pages, target, signals.kv_occupancy * 100.0, dial.score_before,
                     ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }

    void step(bool device_path_ready, bool prefetch_wired, bool graph_wired, bool freeze_wired,
              bool concurrency_wired = false) {
        // The fused path's one increment per layer; a path that does not step() (the split form)
        // calls note_layer() instead, so a layer is counted once and only once either way.
        ++layers;
        auto& bus = param_bus();
        // performance mode keeps exploring the read-ahead (v8 9.2, prefetch row): once the park
        // from the last revert has expired and the measured usefulness is still dead, mark it
        // unmeasured again so want_prefetch() explores instead of idling at a ratio of zero -
        // a gate that can never re-open after one bad window is not a policy.
        if (mode == ninfer::ControllerMode::Performance && !prefetch.enabled &&
            prefetch.parked_layers == 0 && signals.prefetch_usefulness >= 0.0) {
            if (++pf_idle_layers_ >= 8U * 32U) {
                signals.prefetch_usefulness = -1.0;
                pf_idle_layers_             = 0;
            }
        } else {
            pf_idle_layers_ = 0;
        }
        drive(expert_path, want_device_path(), device_path_ready, "path", "cost model");
        // v8 12.2/12.4 step 4: the prefetch flip is bus-mediated - ParamBus::set owns the ladder
        // (range/cooldown/executor) and the ledger entry, so the flip is printable and refusable
        // like every other controller write instead of a direct call into the queue.
        drive(prefetch, want_prefetch(), prefetch_wired, "pf", "usefulness measured",
              /*bus_name=*/"prefetch_on");
        drive(graph, want_graph(), graph_wired, "graph", "capt_ready==100 && static==100");
        drive(warm_mirror, want_warm_mirror(), true, "warm", "hit_ratio*cold>fill");
        // Freeze (v8 9.2 row 3): when the mechanism is armed the stream owns the decision, so the
        // actuator mirrors the real state and the panel marks it live; the controller's own
        // criterion stays in the "would:" line so the two remain comparable. When nothing is armed
        // the actuator stays the shadow view of the same state criterion.
        if (freeze_wired) {
            freeze_set.enabled = signals.freeze_active > 0.0;
            freeze_set.wired   = true;
            freeze_set.reason  = "live: stream freeze rule";
            freeze_set.agree   = 0;
        } else {
            drive(freeze_set, want_freeze(), false, "freeze",
                  "32 clean layers; keep if static or tps holds");
        }
        drive_concurrency(concurrency_wired);
        drive_prefill_merge(param_bus().has_applier("prefill_merge"));
        // Bus accounting: publish what the live mechanisms actually hold, and settle the last
        // ledger entry's tps at the next window boundary (v8 12.4 step 6). freeze_on mirrors
        // the armed SWITCH (the parameter); the frozen state is a signal and prints as
        // freeze_real. prefetch_on needs NO mirror: the queue's gate is applied synchronously by
        // its bus executor, so the bus value is the mechanism's state by construction - a mirror
        // here would only give a not-yet-aligned actuator a second write path.
        bus.note_value("freeze_on", freeze_wired ? 1.0 : 0.0);
        if (layers % 32 == 0) {
            bus.settle_pending(signals.decode_tps);
            // v8 12.5 step 4: the L1 slow dial runs on the same window beat, once per window,
            // rate-limited by its own wall-clock period (60 s auto / 30 s performance).
            slow_pool_step();
            // 13.4: the KV half, same beat and same rail, inverted direction.
            slow_kv_step();
        }
    }

    void report(bool force = false) {
        if (!force && layers % 40 != 0) { return; }
        char s[8];
        char n[8];
        char c[8];
        char f[8];
        char r[8];
        fmt_pct(s, sizeof(s), signals.static_pct);
        fmt_pct(n, sizeof(n), signals.no_miss_pct);
        fmt_pct(c, sizeof(c), signals.capturable_pct);
        fmt_pct(f, sizeof(f), signals.capt_free_pct);
        fmt_pct(r, sizeof(r), signals.capt_ready_pct);
        std::fprintf(stderr,
                     "[ctl] fetch=%.0fus upload=%.0fus/exp read=%.0fus/exp miss=%.2f | "
                     "wall=%.3fms gpu=%.3fms ens=%.3fms | cov static=%s no_miss=%s capt=%s "
                     "capt_free=%s capt_ready=%s | "
                     "path=%s(%s) pf=%s(%s) graph=%s(%s) serial=%s(%s) merge=%s(%s) freeze=%s(%s) "
                     "| tps=%.1f\n",
                     signals.fetch_us, signals.upload_us_per_expert, signals.read_us_per_expert,
                     signals.miss_per_layer, signals.wall_ms, signals.gpu_ms, signals.ens_ms, s, n,
                     c, f, r,
                     on_off(expert_path.enabled), expert_path.wired ? "live" : "shadow",
                     on_off(prefetch.enabled), prefetch.wired ? "live" : "shadow",
                     on_off(graph.enabled), graph.wired ? "live" : "shadow",
                     on_off(concurrency.enabled), concurrency.wired ? "live" : "shadow",
                     on_off(prefill_merge.enabled), prefill_merge.wired ? "live" : "shadow",
                     on_off(freeze_set.enabled), freeze_set.wired ? "live" : "shadow",
                     signals.decode_tps < 0.0 ? 0.0 : signals.decode_tps);
        std::fprintf(stderr,
                     "[ctl] would: path=%s (host=%.0fus vs device=%.0fus) pf=%s graph=%s freeze=%s "
                     "serial=%s\n",
                     want_device_path() ? "device" : "host", host_cost_us(), device_cost_us(),
                     want_prefetch() ? "on" : "off", want_graph() ? "on" : "off",
                     want_freeze() ? "on" : "off", want_serial() ? "serial" : "concurrent");
        std::fprintf(stderr,
                     "[ctl] warm: cold=%.0fus fill=%.0fus hit=%.2f -> mirror=%s (%.2f vs %.2f)\n",
                     signals.cold_read_us_per_expert, signals.mirror_fill_us_per_expert,
                     signals.mirror_hit_ratio, want_warm_mirror() ? "on" : "off",
                     signals.mirror_hit_ratio * signals.cold_read_us_per_expert,
                     signals.mirror_fill_us_per_expert * 1.2);
        // v8 12.4 + the mode semantics: one line per window with the deployment mode, the score
        // and its weights, the serial state with the lanes it was judged on, and the real freeze
        // state next to the actuator's own view.
        const char* proxy = "";
        const double lat  = latency_ms_per_token(&proxy);
        std::fprintf(stderr,
                     "[ctl] mode=%s score=%.1f = tps %.1f - %.2f*%.2fms(lat, %s) - %.2f*%.3fms | "
                     "serial=%s(%s, %s) lanes=%u freeze_real=%s\n",
                     ninfer::controller_mode_name(mode), score(),
                     signals.decode_tps < 0.0 ? 0.0 : signals.decode_tps, lambda_p99(), lat, proxy,
                     lambda_miss(), miss_cost_ms_per_token(),
                     on_off(concurrency.enabled), concurrency.wired ? "live" : "shadow",
                     concurrency.reason != nullptr ? concurrency.reason : "n/a",
                     signals.lanes_busy,
                     signals.freeze_active < 0.0
                         ? "n/a"
                         : (signals.freeze_active > 0.0 ? "frozen" : "streaming"));
        // v8 12.5 step 4: the slow dial's own line - what it holds, what it is waiting for, and
        // how many windows the idle contract has cost it. Printed every panel pass regardless of
        // mode so a stable run says "disabled" instead of saying nothing.
        {
            auto& bus  = param_bus();
            auto& dial = pool_dial;
            const bool attached = bus.has_applier("expert_pool_mb");
            std::fprintf(stderr,
                         "[ctl] pool: capacity=%g MiB dial=%s in_flight=%d up_paid=%d "
                         "park=%u refused=%u falsified=%u | miss_cost=%.3f ms/tok score=%.1f "
                         "| windows: prefill=%llu tps=%llu period=%llu miss=%llu\n",
                         bus.get("expert_pool_mb"),
                         !attached                      ? "no-executor"
                         : mode == ninfer::ControllerMode::Stable ? "stable:disabled"
                         : dial.in_flight ? "verdict-pending"
                                          : "idle",
                         int(dial.in_flight), int(dial.up_paid), dial.park_windows,
                         dial.refused_streak, dial.falsified, miss_cost_ms_per_token(), score(),
                         static_cast<unsigned long long>(dial.blocked_prefill),
                         static_cast<unsigned long long>(dial.blocked_tps),
                         static_cast<unsigned long long>(dial.blocked_period),
                         static_cast<unsigned long long>(dial.blocked_miss));
            const PoolHeadroomPolicy hp = pool_headroom_policy();
            const char* headroom_state =
                !hp.allow_growth
                    ? (mode == ninfer::ControllerMode::Stable ? "stable:disabled" : "no-high")
                : signals.device_free_mib < 0.0 ? "waiting:sample"
                                                : "enabled";
            std::fprintf(stderr,
                         "[ctl] pool headroom: state=%s band=[%.0f..%.0f] trigger=%.0f free=%.1f "
                         "high=%.1f steps=%llu blocked=%llu ceiling=%llu unconfirmed=%llu "
                         "phase=%s\n",
                         headroom_state, hp.low_mib, hp.high_mib, hp.trigger_mib(),
                         signals.device_free_mib, signals.device_high_mib,
                         static_cast<unsigned long long>(dial.headroom_steps),
                         static_cast<unsigned long long>(dial.blocked_headroom),
                         static_cast<unsigned long long>(dial.blocked_ceiling),
                         static_cast<unsigned long long>(dial.blocked_unconfirmed),
                         dial.in_flight
                             ? (dial.up_by_headroom ? "headroom-verdict" : "score-verdict")
                             : "idle");
        }
        // 13.4: the KV dial's own line, same discipline: what the edge is, what the dial is
        // waiting for, and every window that did not step names its blocker.
        {
            auto& bus  = param_bus();
            auto& dial = kv_dial;
            const bool attached = bus.has_applier("kv_pages");
            std::fprintf(stderr,
                         "[ctl] kv: pages=%g occupancy=%.0f%% dial=%s in_flight=%d down_paid=%d "
                         "park=%u refused=%u falsified=%u steps=%llu reverts=%llu | score=%.1f "
                         "| windows: prefill=%llu tps=%llu period=%llu occupancy=%llu\n",
                         bus.get("kv_pages"),
                         signals.kv_occupancy < 0.0 ? -1.0 : signals.kv_occupancy * 100.0,
                         !attached                      ? "no-executor"
                         : mode == ninfer::ControllerMode::Stable ? "stable:disabled"
                         : dial.in_flight ? "verdict-pending"
                                          : "idle",
                         int(dial.in_flight), int(dial.down_paid), dial.park_windows,
                         dial.refused_streak, dial.falsified,
                         static_cast<unsigned long long>(dial.steps),
                         static_cast<unsigned long long>(dial.reverts), score(),
                         static_cast<unsigned long long>(dial.blocked_prefill),
                         static_cast<unsigned long long>(dial.blocked_tps),
                         static_cast<unsigned long long>(dial.blocked_period),
                         static_cast<unsigned long long>(dial.blocked_occupancy));
        }
        // P2 (cpu in-place path): the CPU-leg decision observation - verdict counts, what the
        // actuator did about them (`acted=N layer(s)/M route(s)`), and the cost model's last two
        // sides. Both legs exist now (expert half behind NINFER_CPU_LEG_ACT, KV host split behind
        // NINFER_KV_CPU_PARTITION) and both are off by default, so this line's job is to say which
        // of the two statements is true: "no verdict was ever asked for" or "verdicts were answered
        // and nothing followed".
        cpu_path_ledger().report();
        std::fflush(stderr);
    }
private:
    std::uint32_t pf_idle_layers_    = 0;
    std::uint32_t drop_revert_streak_ = 0; // consecutive refused serial probes (backoff input)
    std::uint32_t serial_idle_layers_ = 0; // serial layers since the last multi-lane observation

    static const char* on_off(bool value) { return value ? "on" : "off"; }

    static void fmt_pct(char* out, std::size_t size, double value) {
        if (value < 0.0) {
            std::snprintf(out, size, "n/a");
        } else {
            std::snprintf(out, size, "%.0f%%", value);
        }
    }

    static void print_flip(const char* name, bool was, bool now, const char* reason, double tps,
                           ninfer::ControllerMode mode_name) {
        std::fprintf(stderr, "[ctl] flip %s %s->%s (%s) tps=%.1f mode=%s\n", name,
                     was ? "on" : "off", now ? "on" : "off", reason,
                     tps < 0.0 ? 0.0 : tps, ninfer::controller_mode_name(mode_name));
        std::fflush(stderr);
    }

    // One actuator's lifecycle: agree for a layer stack, then act; remember the throughput the
    // change was made at; if the next window comes back more than 3% slower, revert and park it.
    // When bus_name is non-null the flips go through ParamBus::set (v8 12.2/12.4 step 4) - the
    // bus owns the ladder and the ledger, a refusal leaves the in-force state untouched and the
    // next window re-accumulates the agreement run.
    void drive(PolicyActuator& actuator, bool want, bool wired_now, const char* name,
               const char* reason, const char* bus_name = nullptr) {
        if (actuator.parked_layers > 0) {
            --actuator.parked_layers;
            actuator.reason = "parked";
            return;
        }
        if (want == actuator.enabled) {
            actuator.agree = 0;
            return;
        }
        if (++actuator.agree < 32) { return; }
        const bool was = actuator.enabled;
        if (actuator.baseline_tps > 0.0 && signals.decode_tps > 0.0 &&
            signals.decode_tps < actuator.baseline_tps * 0.97) {
            if (bus_name != nullptr && actuator.wired) {
                // Revert through the bus. The bus cooldown usually still holds from the flip
                // being reverted (32 layers, and the tps EWMA needs ~64 to turn over anyway);
                // the refusal keeps the old baseline so the next agreement run re-judges the
                // same degradation against the same number instead of a moved goalpost.
                if (flip_through_bus(actuator, name, bus_name, !actuator.enabled,
                                     "reverted: degraded since the last flip")) {
                    actuator.baseline_tps  = signals.decode_tps;
                    actuator.parked_layers = 40U * 32U;
                    actuator.reason        = "reverted";
                }
                return;
            }
            actuator.enabled       = !actuator.enabled;
            actuator.agree         = 0;
            actuator.baseline_tps  = signals.decode_tps;
            actuator.parked_layers = 40U * 32U;
            actuator.reason        = "reverted";
            if (actuator.wired && actuator.enabled != was) {
                print_flip(name, was, actuator.enabled, "reverted: degraded since the last flip",
                           signals.decode_tps, mode);
            }
            return;
        }
        if (bus_name != nullptr && wired_now) {
            if (flip_through_bus(actuator, name, bus_name, want, reason)) {
                actuator.baseline_tps = signals.decode_tps;
                actuator.reason        = reason;
            }
            actuator.wired = wired_now;
            return;
        }
        actuator.enabled      = want;
        actuator.agree        = 0;
        actuator.baseline_tps = signals.decode_tps;
        actuator.reason       = reason;
        if (!wired_now) {
            // Shadow: record the decision, but leave the switch where it is.
            actuator.enabled = !want;
            actuator.reason  = "shadow";
        } else if (actuator.enabled != was) {
            print_flip(name, was, actuator.enabled, reason, signals.decode_tps, mode);
        }
        actuator.wired = wired_now;
    }

    // One flip, bus-mediated: ParamBus::set owns the range check, the cooldown and the executor;
    // the applied change lands in the ledger with the flip-time throughput and the panel gets
    // the flip with its reason. A refusal returns false with the in-force state untouched (the
    // caller decides what to do with its agreement run).
    bool flip_through_bus(PolicyActuator& actuator, const char* name, const char* bus_name,
                          bool target, const char* reason) {
        auto& bus         = param_bus();
        const bool was    = actuator.enabled;
        const double from = bus.get(bus_name);
        const double to   = target ? 1.0 : 0.0;
        if (from == to) {
            // The mechanism already holds the target (e.g. the bus mirror caught up first):
            // sync the actuator to reality, print nothing, ledger nothing.
            actuator.enabled = target;
            actuator.agree   = 0;
            return true;
        }
        const ParamReject reject = bus.set(bus_name, to, /*from_controller=*/true);
        if (reject != ParamReject::Ok) {
            actuator.reason = param_reject_text(reject);
            actuator.agree  = 0;
            std::fprintf(stderr, "[ctl] %s flip refused by the bus: %s\n", name,
                         param_reject_text(reject));
            std::fflush(stderr);
            return false;
        }
        actuator.enabled = target;
        actuator.agree   = 0;
        bus.record(bus_name, from, to, signals.decode_tps, -1.0);
        print_flip(name, was, target, reason, signals.decode_tps, mode);
        return true;
    }

    // The concurrency actuator's own lifecycle. It keeps the shared shape (32-agreeing-layer
    // flips, flip-time tps baseline, revert-and-park on degradation, shadow/live marking) but
    // two things differ from the generic drive(), both learned from the first live A/B
    // (2026-11-05, 8 GiB pool, 24-request burst, this box, wall 114.5s vs the pinned 94.4s):
    //
    //   1. flips and verification run on DECODE layers only. The first cut fired during prefill
    //      windows, where the layer-interval tps reads 0.4-9 tok/s (a prefill layer pass carries
    //      a whole chunk, not one token), so every flip was made and then judged on numbers
    //      describing a different phase of work.
    //   2. a refused drop backs off exponentially. The 80% static rule was measured under one
    //      miss path (host-direct, v8 9.3); on the upload path concurrent decode amortizes
    //      uploads across lanes and serial genuinely loses. The guardrail reverts each probe;
    //      the backoff turns "the machine says no" from a 17% tax into a vanishing one while
    //      still re-probing when enough tokens have passed for the conditions to have changed.
    void drive_concurrency(bool wired) {
        PolicyActuator& actuator = concurrency;
        if (actuator.parked_layers > 0) {
            if (--actuator.parked_layers == 0) {
                actuator.baseline_tps = -1.0; // park over: nothing to verify against anymore
            }
            actuator.reason = "parked";
            return;
        }
        if (actuator.settle_layers > 0) { --actuator.settle_layers; }
        const double keep = mode == ninfer::ControllerMode::Performance ? 0.95 : 0.97;
        // Post-change verification (v8 12.4 step 5): once per window, after the tps EWMA has
        // turned over (64 layers at its 1/16 smoothing), compare the state we are in against
        // the throughput it was entered at. Stable skips it: its revert would be a rise.
        if (mode != ninfer::ControllerMode::Stable && actuator.baseline_tps > 0.0 &&
            signals.decode_tps > 0.0 && actuator.settle_layers == 0 && layers % 32 == 0 &&
            signals.lanes_busy > 0 && !signals.in_prefill) {
            if (signals.decode_tps < actuator.baseline_tps * keep) {
                const bool undone_drop = actuator.enabled; // a serial the machine refused
                flip_serial(!actuator.enabled, wired,
                            "reverted: tps below the flip-time baseline");
                if (undone_drop) {
                    // Each refused probe says the rule's premise does not hold for this traffic;
                    // a re-probe should cost less than the last one (capped at 32x the base).
                    ++drop_revert_streak_;
                    actuator.parked_layers = (40U * 32U) << std::min(drop_revert_streak_, 5U);
                } else {
                    // A refused rise: the serial state was right after all; base park, fresh tab.
                    actuator.parked_layers = 40U * 32U;
                    drop_revert_streak_    = 0;
                }
                return;
            }
            drop_revert_streak_ = 0; // the state is holding its own: future refusals start fresh
        }
        // Decisions (and their agreement runs) are made only where the measurement is a decode
        // measurement; a prefill window neither argues for serial nor against it.
        if (signals.in_prefill) {
            actuator.agree = 0;
            return;
        }
        // The stale-verdict rail: serial's purpose is to serve MULTI-lane traffic better. A
        // serial that has seen no multi-lane layer for a long stretch is holding an admission
        // gate closed on a verdict whose baseline cannot have been healthy - the first live A/B
        // produced exactly this (a cold-read-depressed concurrent baseline made single-stream
        // serial look better, and it then gated a 24-request queue for the whole run). Rise,
        // un-parked: the rule re-drops within 32 layers if the traffic still argues for it,
        // and the next probe is measured against a fresh baseline.
        if (actuator.enabled && signals.lanes_busy <= 1) {
            if (++serial_idle_layers_ >= 1024U) {
                flip_serial(false, wired, "re-verify: multi-lane traffic absent for 1024 layers");
                return;
            }
        } else {
            serial_idle_layers_ = 0;
        }
        const bool want = want_serial();
        if (want == actuator.enabled) {
            actuator.agree = 0;
            return;
        }
        if (mode == ninfer::ControllerMode::Stable && !want && actuator.enabled) {
            // stable: a rise is refused outright (only-lower semantics)
            actuator.agree = 0;
            return;
        }
        // stable lowers on the first agreeing layer - "静态<80 立即串行" - because a stable
        // deployment asked for the conservative state, not for evidence about it.
        const std::uint32_t ramp = mode == ninfer::ControllerMode::Stable ? 1U : 32U;
        if (++actuator.agree < ramp) { return; }
        flip_serial(want, wired, want ? "static<80 with lanes>1" : "static>=80, rise re-verified");
    }

    // Applies one serial/concurrent transition through the bus. Shadow runs record the decision
    // and move nothing; live runs go through ParamBus::set (which owns the range check, the
    // cooldown and the executor) and land in the ledger with the flip-time throughput.
    void flip_serial(bool serial_now, bool wired, const char* reason) {
        PolicyActuator& actuator = concurrency;
        const bool was           = actuator.enabled;
        actuator.enabled        = serial_now;
        actuator.agree          = 0;
        // 64 layers: the tps EWMA smooths at 1/16, so ~48 layers are 95% of the turnover - the
        // verification must not judge the change on a number still describing the old state.
        actuator.settle_layers  = 64;
        actuator.baseline_tps   = signals.decode_tps > 0.0 ? signals.decode_tps : -1.0;
        serial_idle_layers_     = 0;
        actuator.reason         = reason;
        if (!wired) {
            actuator.enabled = was;
            actuator.reason  = "shadow";
            actuator.wired   = false;
            return;
        }
        auto& bus = param_bus();
        const double from = bus.get("concurrency");
        const double to   = serial_now ? 1.0 : bus.rollback_of("concurrency");
        const ParamReject reject = bus.set("concurrency", to, /*from_controller=*/true);
        if (reject != ParamReject::Ok) {
            // The bus is the authority on ranges, cooldowns and accepted executors; a refusal
            // means the flip does not happen, and the panel gets the reason.
            actuator.enabled = was;
            actuator.reason  = param_reject_text(reject);
            actuator.wired   = false;
            std::fprintf(stderr, "[ctl] serial flip refused by the bus: %s\n",
                         param_reject_text(reject));
            std::fflush(stderr);
            return;
        }
        actuator.wired = true;
        bus.record("concurrency", from, to, signals.decode_tps, -1.0);
        std::fprintf(stderr,
                     "[ctl] flip serial %s->%s: concurrency %g -> %g (%s) tps=%.1f mode=%s\n",
                     was ? "on" : "off", serial_now ? "on" : "off", from, to, reason,
                     signals.decode_tps < 0.0 ? 0.0 : signals.decode_tps,
                     ninfer::controller_mode_name(mode));
        std::fflush(stderr);
    }
};

inline PolicyController& policy_controller() {
    static thread_local PolicyController state;
    return state;
}

// task-90: RAII seam for Program's runtime graph recapture. The eager warm/capture dry run calls
// the host split path, which reaches slow_pool_step()/slow_kv_step() through split_path_window();
// those are synthetic shapes, so the slow dials must not judge, ledger or park targets from them
// (and must not touch queue_mutex_ from inside the idle-resize contract). Restores the previous
// flag so a nested or already-suspended caller is preserved.
struct ScopedPolicyDialsSuspend {
    PolicyController* controller = nullptr;
    bool previous = false;
    explicit ScopedPolicyDialsSuspend(PolicyController& c) noexcept
        : controller(&c), previous(c.dials_are_suspended()) {
        c.dials_suspended = true;
    }
    ~ScopedPolicyDialsSuspend() noexcept { controller->dials_suspended = previous; }
    ScopedPolicyDialsSuspend(const ScopedPolicyDialsSuspend&) = delete;
    ScopedPolicyDialsSuspend& operator=(const ScopedPolicyDialsSuspend&) = delete;
};

} // namespace ninfer::models::text_arch::execution
