#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    // Waits for initial admission or successful completion without execution. Errors and
    // cancellation are reported before returning. Does not consume output or the handle; wait()
    // still delivers the stream start and result. Calls on one handle must be serial.
    void wait_for_admission(const CancellationView& cancellation = {});

    // A terminal result or request error is visible after logical scheduling membership is
    // released and the corresponding Engine snapshot is published.
    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

// The sizes an external cache has to be told before it can store anything. They come from the live
// KV page layout and the state pool, not from model constants, because every model differs in layer
// count, head width, plane count and state dtype.
struct CacheGeometry {
    std::size_t page_bytes        = 0;
    std::int64_t page_tokens      = 0;
    std::size_t state_image_bytes = 0;
    // The KV format, as the wire tag of KvCacheStorage, and how many vectors a page carries. Sizes
    // alone do not identify a format: a 4-bit layout at one head width and an 8-bit one at half of
    // it can both give 136 B per vector, and then a key made of sizes would collide.
    std::uint32_t kv_dtype_tag    = 0;
    std::uint32_t kv_planes       = 0;
    // Configured serving concurrency C. External-cache per-lane addressing (destination-slot
    // hint validation) and its connection/fan-out budget are parameterized by this, never by a
    // fixed number of lanes.
    std::uint32_t max_concurrency = 1;
};

// task-37: third-tier (SSD) observation for GET /control/state.tiers. `observed` is false when the
// running Program has no QSA streamed backing and no legacy spill store configured; byte fields
// are MiB. Sizes are logical capacities (the worst-case grant), allocated is the physical
// allocation on the volume and written is the logical payload actually flushed/spilled.
struct SsdTierObservation {
    bool observed = false;
    std::string dir;
    double free_mib = 0.0;
    double headroom_mib = 0.0;
    double qsa_capacity_mib = 0.0;
    double qsa_allocated_mib = 0.0;
    double qsa_written_mib = 0.0;
    double spill_capacity_mib = 0.0;
    double spill_allocated_mib = 0.0;
    double spill_written_mib = 0.0;
    std::int64_t stale_files = 0;
    // task-39: live counters from the same SsdTierStats snapshot (counts; kv_spill_freed is bytes).
    // counters_observed is true whenever a Program exists, independent of `observed` (which is
    // about SSD stores being configured): a zero counter is then a measured zero.
    bool counters_observed = false;
    std::uint64_t qsa_backing_reads = 0;
    std::uint64_t qsa_backing_writes = 0;
    std::uint64_t qsa_backing_bytes_read = 0;
    std::uint64_t qsa_backing_bytes_written = 0;
    std::uint64_t spill_writes = 0;
    std::uint64_t spill_grow_refusals = 0;
    std::uint64_t kv_restored_bytes = 0;
    // No producer exists for the spill need-event counter yet (HostKVExtentStore only logs it
    // under NINFER_KV_SPILL_DEBUG), so kv_spill_need stays observed=false / JSON null.
    bool kv_spill_need_observed = false;
    std::uint64_t kv_spill_need = 0;
    // KVSpillFile::spilled_bytes(): logical bytes spilled to the SSD file, i.e. host-arena bytes
    // given back by spill. Always observed when a Program exists (0 when nothing ever spilled).
    bool kv_spill_freed_observed = false;
    std::uint64_t kv_spill_freed = 0;
};

// task-39: VRAM-plan/RAM/counter observations for GET /control/state.tiers beyond the SSD bytes.
// Every `*_observed` false field is not published by the running Program and must stay JSON null.
struct TierMemoryObservation {
    // Live VRAM used = total - free from one cudaMemGetInfo reading on the Engine's device.
    bool vram_used_observed = false;
    double vram_used_mib = 0.0;
    // VRAM target free band high (tier_budget.h kTierVramBandHighBytes, the value the VRAM gate
    // solves against) and the plan reserve (TierBudgetPlan.vram.reserve_bytes persisted on
    // ModelInstance by construct_model_once).
    bool target_free_observed = false;
    double vram_target_free_mib = 0.0;
    bool reserve_observed = false;
    double vram_reserve_mib = 0.0;
    // Host expert arena actually installed: routed + read-ahead + second-chance grants from
    // ModelInstance's core::TierPlan (the three host rows the tier was built with).
    bool expert_arena_observed = false;
    double expert_arena_mib = 0.0;
    // Pinned prefix vs pageable tail of HostExpertResidency (arena_bytes()/pinned_bytes());
    // pageable = arena - pinned. Observed whenever the Engine has an instance (0/0 without a host
    // expert tier).
    bool expert_pinned_observed = false;
    double expert_pinned_mib = 0.0;
    double expert_pageable_mib = 0.0;
    // Pinned QSA host-tier slot table and host-resident index planes (Program getter).
    bool qsa_host_observed = false;
    double qsa_slot_table_mib = 0.0;
    double qsa_index_host_mib = 0.0;
    // Process-wide QSA tier counters (ops/qsa/qsa_tier_stats.h): slot<0 host-fallback reads and
    // demand-path whole-window accepts.
    bool qsa_counters_observed = false;
    std::uint64_t qsa_slot_misses = 0;
    std::uint64_t qsa_window_hits = 0;
    // StateImage replica drop counters (Program::state_replica_counts()).
    bool checkpoint_replica_observed = false;
    std::uint64_t checkpoint_replica_dropped = 0;
    std::uint64_t checkpoint_device_only_records_dropped = 0;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input is retained for repeatable correctness and performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    // Artifact-tokenizer raw-text encoding. No chat template or implicit special token is added.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;

    // Returns log p(tokens[i] | tokens[0..i)) for i in [first_target,tokens.size()).
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target);

    // The same scoring pass, reporting each position's k best candidates and the full
    // log-normalizer instead of only the observed token's logprob. `k` must be in
    // [1,kScoreTopkCapacity]; the returned payloads are [position,rank] row-major with
    // position_count = tokens.size()-first_target. A mean(log p - log q) taken from two
    // score_tokens runs is not a KL: it has no support and no normalizer, which is exactly what
    // this entry adds.
    [[nodiscard]] ScoreTopK score_tokens_topk(std::vector<TokenId> tokens,
                                              std::uint32_t first_target, std::uint32_t k);

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Establishes queue membership synchronously with a fixed output consumer mode. Destroying an
    // unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution. Streaming mode requires a non-null sink in wait() and
    // publishes one exact GenerationStart before output deltas; Aggregate mode requires a null
    // sink. Observation options request protocol-neutral publication facts without changing the
    // execution request.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] CacheGeometry cache_geometry() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    // Tokens the Device KV pool actually holds (resident pages x tokens per page), the number a
    // single request can use. Equals max_context when the plan is fully resident.
    [[nodiscard]] std::uint32_t resident_token_capacity() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    // One row per live request: state, identity, restoration route and frontiers, and when it last
    // committed a token. Copied under the engine lock, so a monitor can read it at any time; the
    // list is empty for an Engine whose core is a scoring core (it publishes no request rows).
    [[nodiscard]] std::vector<RequestSnapshot> request_snapshots() const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // The request-lifecycle counter the resize idle contract is built on: requests exist from
    // submission (before they are queued) until their consumer releases them. Exposed so an
    // acceptance test can assert "a reallocation was never accepted while this was nonzero"
    // against the engine's own view instead of a client-side guess.
    [[nodiscard]] std::size_t outstanding_requests() const;
    // Every accepted reallocation must have cleared a verdict that saw no request in its
    // lifecycle. This counter is the engine's own evidence for that invariant; it must stay zero.
    [[nodiscard]] std::size_t resize_accepted_inflight() const;
    [[nodiscard]] bool is_available() const;

    // Idempotent, thread-safe stop request. Rejects new work immediately; the worker terminates
    // generation requests after draining their device consumers, and accepted scoring work finishes
    // before the worker exits. Handles stay valid for collecting results. Split out of the
    // destructor so the serve layer can raise it BEFORE joining its HTTP workers.
    void request_stop() noexcept;

    // 13.4: runtime pool resize. Only legal while the engine is idle: an expert window a running
    // layer is addressing cannot be unmapped, and a captured graph froze the window offsets. The
    // call synchronizes the device after checking both, and returns the capacity actually reached
    // (whole windows only). Throws when the engine is not idle, when a graph pinned the pool, or
    // when the target cannot be met; it never silently shrinks below the current windows.
    // v8 13.5 (step 5): ACCEPTED under load on the RTX 4090 / qwen3.6-35b e2 artifact (four-way
    // batches, this commit's resize-under-load test): the idle double read refuses mid-batch, the
    // grow->shrink round trip at a request boundary leaves the pool reproducing the
    // never-resized run's tokens verbatim, and the frozen-graph pin refuses at construction.
    // Controller L1 wiring can proceed on these three; the KV entry's boundary hand-off race and
    // the post-KV-shrink page-placement divergence are the two open items it must not assume away.
    std::uint64_t resize_expert_pool(std::uint64_t target_bytes);

    // Bytes of Device expert pool one decode step needs so that every expert a lane routes is
    // resident when its layer runs (routed top-k x lanes per bank x the pool's slot). Zero for a
    // dense artifact or before a pool exists. Serving code and acceptance tests size a tier by this
    // instead of a constant, and can skip a run whose activation does not fit the card.
    [[nodiscard]] std::uint64_t expert_step_bytes() const;

    // Bytes of Device expert pool currently in effect (capacity, not occupancy); zero when the model
    // has no pool. This is what resize_expert_pool reports back, available without a resize.
    [[nodiscard]] std::uint64_t expert_pool_capacity_bytes() const;

    // 13.4: the KV half of runtime resize. Same idle-window contract as the expert pool, and the
    // same refusal style: a retained checkpoint that owns pages above the new edge is an owner, not
    // slack, so the call throws instead of invalidating it. The physical driver reservation is not
    // returned (the VMM block stays mapped); the capacity, the free list and the address bound move.
    // Returns the capacity in pages (64 tokens each) actually in effect.
    std::uint32_t resize_kv_pages(std::uint32_t target_pages);

    // task-39 manual-target state image slot resize: only the opt-in slot-major path is elastic;
    // requires an idle engine and returns true when the requested base slot count is in effect.
    [[nodiscard]] bool resize_state_image_slots(std::uint32_t target_base_slots);
    // Live elastic state-image base-slot view for the control plane: the count the Program is
    // serving with now and the startup ceiling of its slot-major arena. Both are zero when the
    // running Program has no elastic slot-major state-image arena (or no Program at all).
    [[nodiscard]] std::uint32_t state_image_active_base_slots() const;
    [[nodiscard]] std::uint32_t state_image_max_base_slots() const;
    // task-102/R3: VMM-mapped bytes per active base StateImage slot (slot_bytes * loop_passes).
    // active_base_slots * this = the real mapped StateImage footprint (e.g. C8 T=2 state8=1152
    // MiB, state1=144 MiB), unlike the logical checkpoint image bytes that omit extra loop passes.
    [[nodiscard]] std::uint64_t state_image_bytes_per_base_slot() const;

    // task-18: runtime QSA streamed host-tier capacity. The pinned window can now be rebuilt
    // (background blocks flushed to the pageable backing authority, retained slots copied into
    // the new pinned allocation) and the device slot pool reallocated, both at the SAME idle
    // contract as the expert pool. Captured whole-step graphs bake the old window/slot pointers,
    // so the executor releases them before the rebuild and recaptures after it; an eager scene
    // simply stays eager. `target_slots == 0` keeps the current device slot count,
    // `target_window_blocks == 0` keeps the current pinned window. The returned state reports
    // both directions (slots_before/after, window bounds, and the device bytes the slot pool
    // owns) so a controller can trade QSA slots against an expert-pool step from measurement.
    struct QsaStreamResizeState {
        bool enabled = false;
        std::int32_t slots_before = 0;
        std::int32_t slots_after = 0;
        std::uint64_t window_blocks_before_min = 0;
        std::uint64_t window_blocks_before_max = 0;
        std::uint64_t window_blocks_after_min = 0;
        std::uint64_t window_blocks_after_max = 0;
        std::uint64_t table_rows = 0;
        std::uint64_t n_blocks = 0;
        std::uint64_t block_bytes = 0;
        std::uint32_t layers = 0;
        std::uint64_t slot_bytes_before = 0;
        std::uint64_t slot_bytes_after = 0;
        // task-102/R3/R4b: active QSA rows for live StateImage residency, actual index-plane bytes
        // (leaf/coarse, compact when enabled) and their device/mapped-host split.
        // index_device_bytes is the QSA VRAM outside the startup `fixed` account (206.25 MiB at
        // C8 T=2 state1 compact, 1650 MiB at full rows).
        std::uint64_t active_table_rows = 0;
        std::uint64_t index_leaf_bytes = 0;
        std::uint64_t index_coarse_bytes = 0;
        std::uint64_t index_device_bytes = 0;
        std::uint64_t index_host_bytes = 0;
        // R4b: actual compact index geometry (before/after the resize operation that produced this
        // state; both equal the current geometry for a read-only snapshot).
        std::uint64_t index_rows_before = 0;
        std::uint64_t index_rows_after = 0;
        std::uint32_t index_active_lanes_before = 0;
        std::uint32_t index_active_lanes_after = 0;
        std::uint32_t index_max_concurrency = 0;
        std::uint32_t index_loop_passes = 0;
    };
    [[nodiscard]] QsaStreamResizeState qsa_stream_capacity() const;
    // task-37: SSD third-tier stats (QSA backing + legacy spill + startup GC summary).
    [[nodiscard]] SsdTierObservation ssd_tier_observation() const;
    // task-39: the remaining RAM/VRAM/counter observations for /control/state.tiers.
    [[nodiscard]] TierMemoryObservation tier_memory_observation() const;
    // task-48: Tree-16 VRAM scratch headroom granted by the startup TierBudgetPlan (bytes; 0 =
    // not granted, tree verify stays on the chain verifier). The exact dense-only per-round plan
    // must fit this grant before draft.cpp enables the Tree-16 verify path.
    [[nodiscard]] std::uint64_t tree16_scratch_headroom_bytes() const;
    // task-48: actual policy fallback events observed for this engine, deduplicated in order of
    // occurrence. Empty when no fallback happened. Published as
    // /control/state.tiers.policy.fallbacks; includes startup fallbacks recorded on the
    // ModelInstance plus live Program/QSA signals that actually occurred.
    [[nodiscard]] std::vector<std::string> tier_policy_fallbacks() const;
    // Synchronous idle-contract resize (throws when the engine is not idle). Returns observed
    // before/after; a no-op with enabled=false when the model has no enabled streamed QSA runtime.
    QsaStreamResizeState resize_qsa_stream_capacity(std::int32_t target_slots,
                                                    std::uint64_t target_window_blocks);
    // Non-blocking: park the target for the worker's idle scheduling point. False when there is
    // no streamed QSA runtime (or the target is out of the live geometry).
    [[nodiscard]] bool park_qsa_stream_resize(std::int32_t target_slots,
                                              std::uint64_t target_window_blocks);

    // T131: the control plane. The three deployment modes are a RUNTIME decision of this engine
    // (v8 12.1: the environment/CLI flag is the initial value; after startup the owner is the
    // controller), and so is the expert freeze policy the modes steer. Both are park-and-apply:
    // the call hands the value to the engine worker - the only thread that may touch the
    // controller or an expert stream - and waits briefly for it to land, so the returned state
    // is what the worker actually holds (or `detail` says it is still queued because the worker
    // is mid-round).
    //
    // apply_controller_mode throws std::invalid_argument for a name other than
    // auto|stable|performance ("stable keeps the freeze criterion, performance spends it", see
    // models/common/text_arch/execution/control_plane.h). apply_expert_freeze_policy throws
    // std::invalid_argument for an out-of-range value (freeze_after 0..32, reselect_after
    // 0..256).
    struct ControllerControlState {
        std::string mode  = "auto"; // in force
        std::string requested_mode = "auto"; // last /control/mode (or startup); restored on release
        bool live         = false;  // a control-plane write has been applied by the worker
        bool mode_live    = false;  // ... and that write included the mode
        std::uint32_t freeze_after     = 0;
        std::uint32_t freeze_reselect  = 0;
        bool freeze_thaw_on_request    = false;
        // Whether a freeze mechanism is armed at all (the measured rule or the host-freeze
        // mode). When false the policy above is stored and applied to the NEXT freeze, not in
        // force now - the control plane never claims a placement is frozen when none is armed.
        bool freeze_armed = false;
        bool frozen       = false;
        std::uint32_t freeze_banks = 0; // routed banks the policy reaches (0 = dense model)
        std::uint64_t sequence = 0; // 0 = no control-plane write has ever landed
        std::string detail;         // one line: "applied" / "queued (engine busy: ...)" / ...
        // Runtime WDDM governor view (docs section 205). `mode` above is the effective mode
        // (stable while the governor is active); requested_mode is restored after pressure clears.
        bool wddm_governor_enabled = false;
        bool wddm_governor_active = false;
        double wddm_free_mib = -1.0;
        std::uint32_t wddm_pool_shrinks = 0;
        // Post-pressure recovery: the saved baseline is being restored through the idle retry
        // state machine, and how many pool/QSA/graph restores have completed in this process.
        bool wddm_recovery_pending = false;
        std::uint32_t wddm_pool_restores = 0;
        std::uint32_t wddm_qsa_restores = 0;
        std::uint32_t wddm_graph_restores = 0;
    };
    struct ExpertFreezePolicy {
        std::uint32_t freeze_after     = 4;
        std::uint32_t reselect_after   = 0;
        bool          thaw_on_request  = false;
    };

    [[nodiscard]] ControllerControlState apply_controller_mode(std::string_view mode);
    [[nodiscard]] ControllerControlState apply_expert_freeze_policy(const ExpertFreezePolicy&);
    [[nodiscard]] ControllerControlState controller_control_state() const;
    // Task-12 runtime hot-set control. All fields optional (set flags); the worker parks the
    // request and applies it only at an idle scheduling point through the profile state machine.
    struct HotSetControlRequest {
        bool adaptive_set = false;
        bool adaptive = true;
        bool policy_set = false;
        std::string policy;   // auto | off
        bool action_set = false;
        std::string action;   // relearn | reprofile | fallback
        bool profile_set = false;
        std::string profile;  // discovered name; "" clears explicit
    };
    struct HotSetControlResult {
        bool accepted = true;
        bool applied = false;
        bool queued = false;
        std::string detail;
    };
    [[nodiscard]] HotSetControlResult apply_hot_set_control(const HotSetControlRequest&);

    // Loop adapter runtime depth control. `passes` is the adapter's loaded capacity (the largest
    // selectable T); active_passes is what requests execute now (1 = stock single pass). `mode`
    // is the persistent selection: auto, off, or tN. Auto follows the requested controller mode
    // (auto -> default_passes, performance -> capacity, stable -> stock T=1). The adapter is
    // loaded with all metadata-available pass plans; changing T re-folds the adapter weights and
    // releases captured decode graphs once, so subsequent decode is eager until restart.
    struct LoopControlState {
        bool loaded = false;
        bool bypass = true;
        int  passes = 1;         // loaded capacity (largest selectable depth)
        int  active_passes = 1;  // the depth requests currently run (1 = stock bypass)
        int  default_passes = 1; // NINFER_LOOP_PASSES at startup (auto -> this)
        int  max_passes = 1;     // alias of passes for the console
        std::string mode = "off"; // auto | off | tN
        std::vector<int> available_passes; // selectable T in 2..passes
    };
    // Legacy 1/N entry points keep working: 1 is stock, N selects the loaded capacity. Any T in
    // 2..capacity is now also accepted by set_loop_passes. set_loop_mode additionally accepts
    // auto/off/tN and makes the selection persistent in loop_control_state().
    LoopControlState set_loop_passes(int passes);
    LoopControlState set_loop_bypass(bool bypass);
    LoopControlState set_loop_mode(std::string_view mode);
    [[nodiscard]] LoopControlState loop_control_state() const;

    void reset_memory_peaks() noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer
