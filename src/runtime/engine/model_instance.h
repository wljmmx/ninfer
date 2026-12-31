#pragma once

#include "models/common/text_arch/model.h"
#include "models/common/text_arch/execution/parameters.h"
#include "models/common/text_arch/program/runtime_types.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "core/expert_file.h"
#include "core/expert_heat_policy.h"
#include "core/expert_profile_policy.h"
#include "core/memory_ledger.h"
#include "core/tier_plan.h"
#include "runtime/engine/kv_capacity.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::artifact {
class ArtifactExpertReader;
}
namespace ninfer {
class ExpertCache;
}

namespace ninfer::models::text_arch::execution {
class ExpertStream;
class HostExpertResidency;
}

namespace ninfer::runtime {

// The idle window is real, but the host tier still has live upload leases. A static-seat replan
// must not drop mappings under those leases, so the engine keeps the parked pool target and
// retries at the next idle cycle. This is a transient deferral, not a measured dial refusal.
struct ExpertPoolLeaseBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);
// Unified controller recipe (default on for q4native; explicit NINFER_CONTROLLER_RECIPE=0 opts
// out): set the profile's startup env defaults/options exactly once. Idempotent after the first
// supported scene. See core/controller_recipe.h and docs section 186.
void apply_controller_recipe_defaults(EngineOptions& options);

struct ModelInstance {
    using ModelContract = models::text_arch::RuntimeTypes;

    std::unique_ptr<models::text_arch::Model> model;
    const models::text_arch::execution::Parameters parameters;
    models::text_arch::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    // port (sm_89) / upstream 19367582: measured growth of the final Program backing beyond its
    // explicit reservation. Driver/module storage and delayed loading are signed facts, not part
    // of the plan; reported so the plan's constants can be checked against reality.
    std::int64_t startup_retained_bytes = 0;
    const std::uint32_t capacity;
    std::unique_ptr<models::text_arch::Program> program;
    // port (sm_89): routed experts stream from the artifact into this shared pool.
    std::unique_ptr<artifact::ArtifactExpertReader> expert_source;
    std::unique_ptr<ExpertBlobReader> expert_host_source;
    // Host half of a split expert tier; only created when the Device pool cannot hold a layer.
    //
    // Shared, because a read-ahead job outlives the call that issued it: the queue holds it weakly
    // and takes a strong reference only for the length of one fill. Declared before the cache and
    // the pool so that it is destroyed after both - the cache holds a non-owning ExpertArenaSource*
    // to it, and the reader it reads through is declared above and therefore outlives it.
    std::shared_ptr<models::text_arch::execution::HostExpertResidency> expert_host_residency;
    std::unique_ptr<ExpertCache> expert_cache;
    // Set by attach_expert_cache from the same geometry the pool was sized from (see the accessor).
    std::uint64_t expert_step_bytes_ = 0;
    // The aligned VMM address-space ceiling this instance reserved at construction (>= the live
    // capacity); see expert_pool_limit().
    std::uint64_t expert_pool_limit_bytes_ = 0;
    // port (sm_89): true when the whole resident set fits at once, so a captured decode graph may
    // already point into it and the pool must not change size underneath that graph.
    bool expert_pool_pinned = false;
    // port (sm_89): true when this instance attached to the process-wide read-ahead queue, so the
    // destructor knows whether it has to detach. The detach is what joins the worker: doing it in
    // the destructor body rather than in a static destructor keeps the join while the pinned arena
    // and the CUDA context are still alive.
    bool expert_prefetch_retained = false;
    // Last adaptive route-count profile rows (bank x expert) for hysteresis on the next rebuild.
    std::vector<float> adaptive_profile_rows_;
    // Strata R1/R2 heat-policy state. Updated only at the worker's idle boundary (same thread that
    // owns the adaptive state machine); the heat table decays once per consumed sample window and
    // the cooldown tracker remembers which bank expert was most recently promoted on which round.
    heat_policy::HeatTable heat_table_;
    heat_policy::CooldownTracker heat_cooldown_;
    bool heat_state_announced_ = false;
    // Dynamic prediction-region controller state. The region used to be sized once at ExpertCache
    // construction from the startup profile's cold share; these fields let the idle-boundary hot-set
    // controller grow/shrink it as the live hot set drifts, using the measured coverage of the
    // current seats (cold share = 1 - coverage) and the region's measured hit rate.
    std::uint32_t expert_top_k_ = 0;
    double prefetch_cold_ema_ = 0.0;
    bool prefetch_cold_ema_valid_ = false;
    std::uint32_t prefetch_cold_windows_ = 0;
    std::uint32_t prefetch_quiet_windows_ = 0;
    std::uint32_t prefetch_lowhit_windows_ = 0;
    std::uint32_t prefetch_enable_backoff_ = 0;
    // HostExpertResidency bank order -> ExpertCache bank index (descs are built in stream/role
    // order; runtime seat planning must use the same bank's resident capacity).
    std::vector<std::uint32_t> host_bank_cache_indices_;
    // T131: every routed bank this instance streams, in layer order (the same list
    // attach_expert_cache built to size the pool). The control plane's freeze policy has to reach
    // ALL of them - a policy applied to bank 0 only would leave the other 39 banks on their
    // startup values - and the engine worker is the thread that writes them (the control-plane
    // contract in include/ninfer/engine.h).
    std::vector<models::text_arch::execution::ExpertStream*> expert_streams;
    // port (sm_89): the one place that knows what each tier holds (1y.7). Step two only registers
    // and prints; the allocations still use their own estimates.
    core::MemoryLedger ledger;
    // The decision the ledger above is a projection of: one named line per consumer, per tier. Kept on
    // the instance because the tiered-KV path re-reads it when the host KV owner activates.
    core::TierPlan tier_plan;
    // task-43: final VRAM tier-budget reserve (TierBudgetPlan.vram.reserve_bytes) from the unified
    // solve in construct_model_once(); persisted so /control/state.tiers can report the plan's
    // reserve instead of a stack-local value. Telemetry only; no policy reads it.
    std::uint64_t tier_vram_reserve_bytes_ = 0;
    [[nodiscard]] std::uint64_t tier_vram_reserve_bytes() const noexcept {
        return tier_vram_reserve_bytes_;
    }
    // task-48: Tree-16 VRAM scratch headroom granted by the startup TierBudgetPlan (bytes; 0 means
    // the optional scratch was not granted and tree verify stays on the chain verifier). Draft.cpp's
    // tree16_round_readiness() must compare its exact dense-only plan against this value instead of
    // self-granting.
    std::uint64_t tree16_scratch_headroom_bytes_ = 0;
    [[nodiscard]] std::uint64_t tree16_scratch_headroom_bytes() const noexcept {
        return tree16_scratch_headroom_bytes_;
    }
    // task-48: actual policy fallback events recorded during construction (deduplicated, order of
    // occurrence). Empty when no fallback happened; never populated speculatively.
    std::vector<std::string> tier_policy_fallbacks_;
    [[nodiscard]] const std::vector<std::string>& tier_policy_fallbacks() const noexcept {
        return tier_policy_fallbacks_;
    }
    void set_tier_policy_fallbacks(std::vector<std::string> values) {
        tier_policy_fallbacks_ = std::move(values);
    }

    ModelInstance(std::unique_ptr<models::text_arch::Model> model, const EngineOptions& options,
                  models::text_arch::execution::PleTableBinding ple = {});
    ~ModelInstance();
    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;

    // port (sm_89): grows or shrinks the elastic expert pool while the model is loaded. The caller
    // must be at a step boundary; returns the capacity in effect afterwards, or zero when the model
    // has no expert pool. Experts of a dropped window stream in again on their next use.
    // `allow_graph_release` is the WDDM governor's escape hatch: if a captured whole-step graph
    // pins the pool offsets, release the decode graphs first and then resize. After an idle resize
    // the whole-step families are recaptured under the new pool/seat plan, so the release is not
    // permanently one-way. Ordinary callers keep the strict refusal. Caller must hold the engine
    // idle contract.
    std::uint64_t resize_expert_pool(std::uint64_t target_bytes, bool allow_graph_release = false,
                                     bool defer_graph_recapture = false);
    // Task-60: reclaim device VRAM for the first vision-weight upload. Shrinks the expert pool,
    // replans static host seats when needed, repivots. Decode graphs stay released here (the
    // binding path can hold live lanes whose StateImages a capture dry run zeroes); EngineCore
    // requests the deferred idle recapture. Must run on the engine worker at a safe binding point
    // (the engine execution lock is already held).
    std::uint64_t reclaim_expert_pool_for_vision(std::uint64_t target_bytes);
    // The shared static-host-seat resize path. When the host tier owns a static seat complement,
    // any change to the device pool changes resident_capacity and invalidates that complement:
    // this resizes the cache, rebuilds the seat list from the profile rows for the new per-bank
    // capacities, preloads the complement, refreshes the streams and repivots. It supports both
    // directions (a dial grow after a pressure shrink needs the new seats too). A pool without
    // static seats falls through to resize_expert_pool. Caller holds the engine idle contract.
    // `recapture_decode_graphs` is true only for a caller that proved the engine idle: the
    // replanned static partition is repivoted and the whole-step families are recaptured under the
    // new pool/seat plan (and the pool stays pinned when that succeeds).
    std::uint64_t resize_expert_pool_with_static_replan(std::uint64_t target_bytes,
                                                        bool recapture_decode_graphs = false);
    [[nodiscard]] std::uint64_t expert_pool_capacity() const noexcept;
    // The VMM address-space ceiling reserved for the pool at construction (>= the live capacity).
    // The param_bus row's hi bound is this, not the v8 12.3 19456 MiB constant: the dial may only
    // ask for what the construction reservation can back. 0 = dense (no expert pool).
    [[nodiscard]] std::uint64_t expert_pool_limit() const noexcept;
    // Minimum pool size that still leaves the precision host-leg dynamic window enough class
    // capacity for the complement after a WDDM governor shrink (0 when no adaptive cap applies).
    [[nodiscard]] double adaptive_pool_floor_mib() const noexcept;
    // Task-11 adaptive hot set: the controller collected only host-visible decode route counts.
    // At the caller's idle boundary rebuild the static seat lists from those counts (same fixed
    // seat geometry), with minimum-sample gate, profile-top-set hysteresis and cooldown. Returns
    // true when a new seating was installed; the caller must then invalidate retained contexts and
    // graphs and repivot/recapture. No GPU->host readback happens here.
    bool apply_adaptive_hot_set_from_counts(const std::string& bucket,
                                            std::uint64_t now_ms);
    // Task-11 controller state machine (docs 247): independent of NINFER_CONTROLLER_RECIPE.
    // bootstrap dynamic -> learning -> enable static seats -> profiled -> rebuild/fallback.
    bool apply_adaptive_hot_set_state_machine(const std::string& bucket,
                                              std::uint64_t now_ms,
                                              int active_lanes_hint = 1,
                                              int running_peak_hint = 0,
                                              bool lanes_from_dynamic_state = false);
    bool apply_expert_profile_runtime_request(
        const ninfer::ExpertProfileRuntimeRequest& request, const std::string& bucket,
        std::uint64_t now_ms);
    // Bytes of Device pool one decode step needs so that every expert a lane routes is resident when
    // its layer runs: per bank, the routed top-k times the lane count (capped by the bank's own
    // count), summed over banks and multiplied by the pool's slot. Zero for a dense artifact. A
    // caller sizes a tier by this number instead of a constant, and can then decide to skip a run
    // whose activation does not fit the card.
    [[nodiscard]] std::uint64_t expert_step_bytes() const noexcept {
        return expert_step_bytes_;
    }
    // 13.4: the KV half of the same contract. Pages are the unit (64 tokens each); the call
    // validates ownership first and returns the capacity actually in effect.
    std::uint32_t resize_kv_capacity(std::uint32_t target_pages);

    // T131: apply one freeze policy to every routed bank. Engine worker thread only (the streams
    // are not synchronized); a dense model - no expert_streams - is a no-op, not an error.
    void set_expert_freeze_policy(std::uint32_t freeze_after, std::uint32_t reselect_after,
                                  bool thaw_on_request);
    // Any bank has a freeze mechanism armed; any bank is currently frozen. Same thread rule.
    [[nodiscard]] bool expert_freeze_armed() const noexcept;
    [[nodiscard]] bool expert_frozen() const noexcept;
    // How many routed banks this model streams (0 = dense). The control plane reports it so a
    // dense deployment says "no expert banks" instead of implying a frozen placement exists.
    [[nodiscard]] std::size_t expert_bank_count() const noexcept {
        return expert_streams.size();
    }
};

struct ConstructedModel {
    std::unique_ptr<ModelInstance> instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

[[nodiscard]] ConstructedModel construct_model(EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime
