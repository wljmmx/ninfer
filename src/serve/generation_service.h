#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

#include "ninfer/engine.h"
#include "serve/request.h"
#include "product/config/options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

using product::ServeOptions;

struct RequestLifetime;
struct RequestCapacity;
struct LoopRequestGate;
struct LoopControlLease;

struct GenerationMetrics {
    std::uint64_t engine_request_id       = 0;
    std::uint32_t computed_prefill_tokens = 0;
    double prepare_seconds                = 0.0;
    double ttft_seconds                   = 0.0;
    double vision_seconds                 = 0.0;
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    double prompt_wall_seconds            = 0.0;
    double generation_wall_seconds        = 0.0;
    double total_seconds                  = 0.0;
    ninfer::GenerationEngineTiming engine_timing;
    std::optional<ninfer::GenerationFirstOutputTiming> first_output_timing;
    ninfer::GenerationSchedulingStats scheduling;
    ninfer::GenerationAdmissionStats admission;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    std::uint32_t prefix_cache_hit_tokens     = 0;
    ninfer::PrefixReusePath prefix_reuse_path = ninfer::PrefixReusePath::Root;

    // Three-tier request telemetry (typed JSONL only; the pretty log contract is unchanged).
    // nullopt = the engine does not publish this measurement yet (see
    // docs/maintainer/three-tier-telemetry-2026-12-31.md for the engine-side patch):
    //   speculative_draft_ms  -> speculative.draft_ms
    //   copies_declined       -> memory.copies_declined
    //   cpu_experts           -> cpu_experts
    // kv_in_vram_bytes is the engine's device-side KV payload gauge (MemorySummary.kv_payload_bytes)
    // observed at request completion: the legacy/paged device plane; under streamed QSA the main KV
    // authority is the host tier and this stays the small auxiliary plane.
    std::optional<double> speculative_draft_ms;
    std::uint64_t kv_in_vram_bytes = 0;
    std::optional<std::uint64_t> copies_declined;
    std::optional<std::int64_t> cpu_experts;
    std::string tier_fallback = "none";
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<ninfer::TokenId> generated_token_ids;
    std::vector<ninfer::GeneratedToolCall> tool_calls;
    ninfer::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    ninfer::ThinkingBudgetStats thinking;
    std::optional<ninfer::ConstraintObservation> constraint;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::OutputLimit;
    std::optional<std::string> matched_stop_string;
    GenerationMetrics metrics;
};

// A transport may report an interrupted stream through a callback or is_cancelled().
// Generation still settles through Engine cancellation and returns its actual work statistics.
class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

struct StreamSink {
    std::function<void(const ninfer::GenerationStart& start)> on_start;
    std::function<void(const ninfer::PromptProgress& progress)> on_progress;
    std::function<void(const ninfer::GenerationTimingObservation& timing)> on_timing;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<void(const ninfer::ToolCallStart&)> on_tool_start;
    std::function<void(const ninfer::ToolArgumentsDelta&)> on_tool_arguments;
    std::function<void(const ninfer::ToolCallEnd&)> on_tool_end;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError
request_error_to_api_error(const ninfer::RequestError& exception,
                           std::string_view constraint_param = "structured_outputs.grammar",
                           std::span<const std::string> tool_schema_params = {});

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    std::string constraint_param;
    std::vector<std::string> tool_schema_params;
    ninfer::GenerationHandle generation;
    ninfer::ResolvedSamplingParameters sampling;
    // Service input acquisition/bookkeeping; Engine timings own prompt and constraint preparation.
    double service_prepare_seconds = 0.0;
    double acquisition_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::shared_ptr<RequestLifetime> lifetime;
    // Keeps the request's effective loop mode (and, for an explicit loop_passes request, exclusive
    // ownership of the adapter's global bypass) until the prepared request is destroyed.
    std::shared_ptr<LoopControlLease> loop_lease;
};

class GenerationService {
public:
    explicit GenerationService(ServeOptions options, StartupObserver startup_observer = {});
    // Out of line: the checkpoint-cache holder is defined in the .cpp so that its type -- and the
    // libzmq dependency behind it -- stays out of this header.
    ~GenerationService();

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    // Engine owns the once-normalized startup configuration. Serving diagnostics must use this
    // value instead of reinterpreting optional defaults from ServeOptions.
    [[nodiscard]] const ninfer::EngineOptions& engine_options() const { return engine_->options(); }

    [[nodiscard]] ninfer::LoadSummary load_summary() const { return engine_->load_summary(); }

    // Sizes an external cache needs, from the live layout. Zero fields mean the pools are not up.
    [[nodiscard]] ninfer::CacheGeometry cache_geometry() const { return engine_->cache_geometry(); }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const { return engine_->memory_summary(); }
    [[nodiscard]] std::uint32_t resident_token_capacity() const {
        return engine_->resident_token_capacity();
    }

    [[nodiscard]] ninfer::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }
    // Read-only live resource gauges for /control/state.runtime: the control plane reports the
    // engine's own slot/pool arithmetic instead of inferring it from startup flags.
    [[nodiscard]] std::uint64_t expert_pool_capacity_bytes() const {
        return engine_->expert_pool_capacity_bytes();
    }
    [[nodiscard]] std::uint32_t state_image_active_base_slots() const {
        return engine_->state_image_active_base_slots();
    }
    [[nodiscard]] std::uint32_t state_image_max_base_slots() const {
        return engine_->state_image_max_base_slots();
    }
    [[nodiscard]] std::uint64_t state_image_bytes_per_base_slot() const {
        return engine_->state_image_bytes_per_base_slot();
    }
    [[nodiscard]] ninfer::Engine::QsaStreamResizeState qsa_stream_capacity() const {
        return engine_->qsa_stream_capacity();
    }
    [[nodiscard]] ninfer::SsdTierObservation ssd_tier_observation() const {
        return engine_->ssd_tier_observation();
    }
    // task-39: RAM/VRAM/counter observations for /control/state.tiers.
    [[nodiscard]] ninfer::TierMemoryObservation tier_memory_observation() const {
        return engine_->tier_memory_observation();
    }
    // task-48: actual fallback events and Tree-16 scratch headroom for /control/state.tiers.
    [[nodiscard]] std::vector<std::string> tier_policy_fallbacks() const {
        return engine_->tier_policy_fallbacks();
    }
    [[nodiscard]] std::uint64_t tree16_scratch_headroom_bytes() const {
        return engine_->tree16_scratch_headroom_bytes();
    }

    // The engine's per-request projection, for the monitor. See RequestSnapshot: state, identity,
    // restoration route/frontiers and last progress, copied under the engine lock.
    [[nodiscard]] std::vector<ninfer::RequestSnapshot> request_snapshots() const {
        return engine_->request_snapshots();
    }

    [[nodiscard]] bool is_available() const { return engine_->is_available(); }

    [[nodiscard]] ninfer::MediaCacheSummary media_cache_summary() const {
        return engine_->media_cache_summary();
    }

    // T131: the control plane. The engine owns the park-and-apply contract; this layer only
    // translates it to HTTP.
    [[nodiscard]] ninfer::Engine::ControllerControlState controller_control_state() const {
        return engine_->controller_control_state();
    }
    [[nodiscard]] ninfer::Engine::ControllerControlState
    apply_controller_mode(std::string_view mode);
    [[nodiscard]] ninfer::Engine::ControllerControlState
    apply_expert_freeze_policy(const ninfer::Engine::ExpertFreezePolicy& policy) {
        return engine_->apply_expert_freeze_policy(policy);
    }
    [[nodiscard]] ninfer::Engine::HotSetControlResult apply_hot_set_control(
        const ninfer::Engine::HotSetControlRequest& request) {
        return engine_->apply_hot_set_control(request);
    }
    [[nodiscard]] bool resize_state_image_slots(std::uint32_t target_base_slots) {
        return engine_->resize_state_image_slots(target_base_slots);
    }

    // Loop adapter runtime switch (Engine::set_loop_bypass): the control plane forwards it,
    // so the forward path's bypass can be changed while the server is running.
    [[nodiscard]] ninfer::Engine::LoopControlState loop_control_state() const;
    [[nodiscard]] ninfer::Engine::LoopControlState set_loop_bypass(bool bypass);
    [[nodiscard]] ninfer::Engine::LoopControlState set_loop_passes(int passes);
    [[nodiscard]] ninfer::Engine::LoopControlState set_loop_mode(std::string_view mode);

    [[nodiscard]] ninfer::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          ninfer::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled               = {},
                                          std::uint64_t client_request_id = 0,
                                          ContextCacheHints context_cache = {}) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;

    // Establishes admission before an HTTP adapter commits its streaming response.
    void wait_for_admission(PreparedRequest& prepared,
                            std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    void warmup();

    // Wakes every handler blocked on the engine and refuses new work. Called by HttpServer::stop()
    // BEFORE it joins its HTTP workers, so a connected streaming client can finish on its own terms
    // instead of waiting for the join to complete first.
    void request_stop() noexcept { engine_->request_stop(); }

    // Attaches the LMCache checkpoint cache when NINFER_LMCACHE_RESTORE is set and the library was
    // built in. Returns false when it is off, not configured, or failed to connect -- the server runs
    // either way, because the cache is an accelerator and not a dependency.
    bool attach_checkpoint_cache();
    [[nodiscard]] bool has_checkpoint_cache() const noexcept { return checkpoint_cache_ != nullptr; }
    // Q64: stop the cache's writer (if it has one) without destroying the service. Idempotent; the
    // destructor calls it too, so an explicit call is a verification entry point, not a second
    // lifecycle.
    void stop_checkpoint_cache();

private:
    // Wraps a caller's cancellation predicate with the engine's own availability, so work that was
    // admitted before stop() and is still being prepared stops at its next poll instead of running
    // to completion. A stopped engine is reported as Unavailable, which the adapters already map to
    // 503 rather than a client error.
    [[nodiscard]] std::function<bool()>
    preparation_cancellation(std::function<bool()> external) const;

    enum class CacheParticipation : std::uint8_t {
        Disabled,
        ReadWrite,
    };

    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] PreparedRequest
    prepare_impl(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                 ninfer::GenerationObservationOptions observation,
                 std::function<bool()> is_cancelled, std::uint64_t client_request_id,
                 ContextCacheHints context_cache,
                 CacheParticipation cache_participation, DeadlinePolicy deadline_policy) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy) const;

    ServeOptions options_;
    std::unique_ptr<ninfer::Engine> engine_;
    std::shared_ptr<RequestCapacity> request_capacity_;
    // Defined in the .cpp and only when libzmq was found. Kept as an unconditional pointer so the
    // class layout does not depend on a compile definition that other translation units may not see.
    struct CheckpointCache;
    std::unique_ptr<CheckpointCache> checkpoint_cache_;
    // Serializes explicit per-request loop_passes overrides with every other generation request
    // when a loop adapter is loaded. Unused (and zero overhead) without an adapter.
    std::shared_ptr<LoopRequestGate> loop_gate_;
};

} // namespace ninfer::serve
