#pragma once

// Small fixed-capacity request execution for every backend.

#include "core/device.h"
#include "core/expert_cache.h"
#include "core/expert_file.h"
#include "core/nvtx.h"
#include "core/controller_recipe.h"
#include "core/runtime_policy_observation.h"
#include "core/expert_profile_policy.h"
#include "core/expert_route_adaptive.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/wddm_pressure_recovery.h"
#include "runtime/engine/pool_graph_recapture_policy.h"
#include "runtime/engine/worker_thread_policy.h"
#include "models/common/text_arch/execution/shape_class.h"
#include "models/common/text_arch/execution/host_expert_residency.h"
#include "models/common/text_arch/program/program.h"
#include "models/common/text_arch/program/planning/startup.h"
#include "ops/loop/loop_adapter.hpp"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "text/grammar.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/prefill_staging_policy.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/param_bus.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ninfer::runtime {

// task-61: pure decisions for the idle QSA host-tier resize SSD-refusal path. Inline in this
// header (no Device, no CUDA calls) so tests/runtime/test_qsa_resize_refusal.cpp pins them on
// host: a refused resize keeps the geometry it started with, reports refused_ssd, leaves the
// settled baseline untouched, recaptures the released decode graphs under the old geometry and
// never takes the worker's fail-all path. The qsa_resize_ssd_refused fallback token is published
// only after an actual refusal.
namespace qsa_resize_ssd {

// Token added to Engine::tier_policy_fallbacks() (/control/state.tiers.policy.fallbacks).
inline constexpr const char* kFallbackToken = "qsa_resize_ssd_refused";

// Backoff after a refused resize, shared by the controller-pressure caller and its generic
// resize-exception path: at least 5 s, or 25 WDDM sample intervals when those are longer.
[[nodiscard]] inline std::uint64_t refusal_backoff_until_ms(std::uint64_t now_ms,
                                                            std::uint64_t sample_ms) noexcept {
    return now_ms + std::max<std::uint64_t>(5000, sample_ms * 25);
}

// Build the report returned when the resize attempt was refused by the sparse SSD backing.
// `current` is the runtime's unchanged geometry (Program::qsa_stream_capacity()). Every
// before/after pair is forced equal so callers can never observe a half-applied geometry, and
// refused_ssd is set only when the streamed-QSA runtime is actually enabled.
[[nodiscard]] inline models::text_arch::QsaStreamResizeReport
refused_report(const models::text_arch::QsaStreamResizeReport& current) noexcept {
    models::text_arch::QsaStreamResizeReport out = current;
    out.slots_before             = out.slots_after;
    out.window_blocks_before_min = out.window_blocks_after_min;
    out.window_blocks_before_max = out.window_blocks_after_max;
    out.slot_bytes_before        = out.slot_bytes_after;
    out.refused_ssd              = out.enabled;
    return out;
}

// Everything the Engine does after the refusal: keep the current geometry, leave the settled
// baseline untouched (the caller returns before its report.enabled baseline update), recapture
// the decode graphs released before the rebuild under the old geometry, and hand a failed
// recapture to the existing pending-recapture retry (eager until SSD headroom returns). The idle
// path never escalates to the worker's fail-all catch.
struct RefusalRecoveryPlan {
    bool keep_current_geometry              = true;
    bool update_settled_baseline            = false;
    bool recapture_decode_graphs            = true;
    bool note_recapture_pending_if_released = true;
    bool refresh_device_free_sample         = true;
    bool report_as_refused                  = true;
    bool escalate_to_fail_all               = false;
};

[[nodiscard]] constexpr RefusalRecoveryPlan refusal_recovery_plan() noexcept {
    return RefusalRecoveryPlan{};
}

// A refused state-profile resize counts as one failed attempt so the existing exponential
// backoff policy (qsa_state_profile_retry_delay_ms) applies to it.
[[nodiscard]] inline std::uint32_t next_state_profile_failures(std::uint32_t current) noexcept {
    return current + 1;
}

// Publish qsa_resize_ssd_refused only when a refusal actually happened; deduplicated against the
// tokens already in `out` (the caller's list starts from the static ModelInstance tokens).
inline void append_policy_fallback(std::vector<std::string>& out, std::uint64_t refusal_count) {
    if (refusal_count == 0) { return; }
    if (std::find(out.begin(), out.end(), kFallbackToken) != out.end()) { return; }
    out.emplace_back(kFallbackToken);
}

} // namespace qsa_resize_ssd

template <class Instance>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using Checkpoint         = typename ModelContract::CheckpointHandle;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ResourceManagement = ResourceManager<ModelContract>;
    using Clock              = std::chrono::steady_clock;

    // What an external cache must be registered with, from the live layout rather than a constant:
    // layer count, head width, plane count and state dtype all differ per model.
    [[nodiscard]] std::size_t cache_page_bytes() const {
        return instance_.program == nullptr
                   ? 0U
                   : instance_.program->checkpoint_geometry().page_bytes;
    }
    [[nodiscard]] std::int64_t cache_page_tokens() const {
        return instance_.program == nullptr
                   ? 0
                   : instance_.program->checkpoint_geometry().page_tokens;
    }
    [[nodiscard]] std::size_t cache_state_image_bytes() const {
        return instance_.program == nullptr
                   ? 0U
                   : instance_.program->checkpoint_geometry().state_image_bytes;
    }
    [[nodiscard]] std::uint32_t cache_kv_dtype_tag() const {
        return instance_.program == nullptr
                   ? 0U
                   : instance_.program->checkpoint_geometry().kv_dtype_tag;
    }
    [[nodiscard]] std::uint32_t cache_kv_planes() const {
        return instance_.program == nullptr
                   ? 0U
                   : instance_.program->checkpoint_geometry().kv_planes;
    }

    class RoundMasks final : public TokenMaskProvider {
    public:
        std::array<decltype(&std::declval<Request&>().output), kMaximumConcurrency> outputs{};

        bool constrained(std::size_t row) const noexcept override {
            return outputs[row] && outputs[row]->constrained();
        }

        std::uint32_t fill(std::size_t row, std::span<const TokenId> drafts,
                           std::span<std::uint32_t> words) override {
            return outputs[row]->grammar_masks(drafts, words);
        }

        void uploaded(std::size_t row, std::size_t bytes) noexcept override {
            outputs[row]->constraint_uploaded(bytes);
        }
    };

    // Read-only view of the loaded model: how many bytes one step's routed activation needs is a
    // property of the model, not of the core, so both cores hand the instance back here.
    [[nodiscard]] const Instance& instance() const noexcept { return instance_; }

    // Task-60: the first-image vision upload calls this from the engine worker (inside the
    // execution round's binding path, before any device work for the new request). Time is not
    // free to wait for another idle window: if free VRAM cannot pay for vision plus a safety
    // headroom, shrink the MoE pool now, replan static host seats, repivot and recapture graphs,
    // then verify the final free. Never allocate vision memory past the safety floor.
    void ensure_vision_upload_room(DeviceContext& device, std::size_t need_bytes) {
        if (std::this_thread::get_id() != worker_.get_id()) {
            throw std::logic_error(
                "vision upload reclaim must run on the engine worker (binding path)");
        }
        const auto env_positive = [](const char* name, double fallback) {
            const char* value = std::getenv(name);
            if (value == nullptr || *value == '\0') return fallback;
            char* end = nullptr;
            const double parsed = std::strtod(value, &end);
            return end != value && parsed > 0.0 ? parsed : fallback;
        };
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            throw std::runtime_error("[vision-reclaim] cudaMemGetInfo failed; refusing upload");
        }
        const double need_mib = static_cast<double>(need_bytes) / 1048576.0;
        const double free_mib = static_cast<double>(free_bytes) / 1048576.0;
        const double min_free_mib = env_positive("NINFER_MIN_FREE_AFTER_MIB", 600.0);
        const double wddm_low_mib =
            wddm_governor_enabled_ ? wddm_low_mib_ : env_positive("NINFER_WDDM_GOVERNOR_LOW_MIB", 0.0);
        const double safety_mib = env_positive("NINFER_VISION_UPLOAD_SAFETY_MIB", 256.0);
        const double desired_after_mib = std::max(min_free_mib, wddm_low_mib) + safety_mib;
        const double required_mib = need_mib + desired_after_mib;
        if (free_mib >= required_mib) {
            std::fprintf(stderr,
                         "[vision-reclaim] free=%.1f MiB need=%.1f required=%.1f (headroom %.1f) "
                         "-> no shrink\n",
                         free_mib, need_mib, required_mib, desired_after_mib);
            std::fflush(stderr);
            return;
        }
        const double pool_floor_mib =
            std::max(1024.0, env_positive("NINFER_WDDM_GOVERNOR_POOL_FLOOR_MIB", 1024.0));
        const double step_mib = std::max(64.0, env_positive("NINFER_VISION_RECLAIM_STEP_MIB", 512.0));
        double pool_mib = static_cast<double>(instance_.expert_pool_capacity()) / 1048576.0;
        double free_now = free_mib;
        if (instance_.expert_cache) {
            // Drain async expert uploads before unmapping a pool the uploader may be writing into.
            instance_.expert_cache->wait_for_progress(device.stream);
        }
        device.synchronize();
        for (int attempt = 0; attempt < 3 && free_now + 0.5 < required_mib; ++attempt) {
            const double deficit = required_mib - free_now;
            const double units = std::max(1.0, std::ceil(deficit / step_mib));
            const double target = std::floor(std::max(pool_floor_mib, pool_mib - units * step_mib));
            if (target >= pool_mib - 0.5) { break; }
            std::fprintf(stderr,
                         "[vision-reclaim] free=%.1f need=%.1f required=%.1f -> shrink expert pool "
                         "%.1f -> %.1f MiB (step %.1f, floor %.1f)\n",
                         free_now, need_mib, required_mib, pool_mib, target, step_mib,
                         pool_floor_mib);
            std::fflush(stderr);
            const auto after = instance_.reclaim_expert_pool_for_vision(
                static_cast<std::uint64_t>(target * 1048576.0));
            if (after == 0) {
                throw std::runtime_error(
                    "[vision-reclaim] expert-pool reclaim refused/failed; refusing vision upload");
            }
            if (instance_.program && instance_.program->decode_graphs_released()) {
                vision_recapture_pending_.store(true, std::memory_order_release);
            }
            pool_mib = static_cast<double>(after) / 1048576.0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                throw std::runtime_error("[vision-reclaim] cudaMemGetInfo after shrink failed");
            }
            free_now = static_cast<double>(free_bytes) / 1048576.0;
        }
        // Hard safety: vision allocation must not take the card below the configured free floor.
        const double minimum_after_upload = std::max(min_free_mib, wddm_low_mib);
        if (free_now < need_mib + minimum_after_upload - 0.5) {
            throw std::runtime_error(
                "[vision-reclaim] insufficient free VRAM after reclaim: free=" +
                std::to_string(free_now) + " MiB need=" + std::to_string(need_mib) +
                " MiB min_free_after=" + std::to_string(minimum_after_upload) + " MiB");
        }
        std::fprintf(stderr,
                     "[vision-reclaim] free=%.1f MiB need=%.1f required=%.1f -> upload allowed "
                     "(pool %.1f MiB)\n",
                     free_now, need_mib, required_mib, pool_mib);
        std::fflush(stderr);
        (void)device;
    }

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options,
               ContextMachineCostModel context_cost)        : instance_(instance), device_(device), max_context_(options.max_context),
          max_concurrency_(options.max_concurrency),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          active_concurrency_(options.max_concurrency),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          resources_(options.context_cache.enabled, std::move(context_cost),
                     options.checkpoint_cache, options.max_concurrency) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        // task-102/R1/R2: record the startup scene facts that are NOT part of the runtime state:
        // vision capability (canonical QSA restore target selection) and the effective physical
        // StateImage base-slot count the operator/recipe actually asked the planner for (the C8
        // true-8 growth-cap contract; the VMM address-space max is not the physical count).
        enable_vision_ = options.enable_vision;
        {
            const std::uint64_t logical_state_slots = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(options.max_concurrency) +
                    options.context_cache.device_state_slots.value_or(options.max_concurrency),
                std::numeric_limits<std::uint32_t>::max());
            startup_state_base_slots_ = models::text_arch::detail::device_state_image_slots(
                static_cast<std::uint32_t>(logical_state_slots));
        }
        // A finished external prefetch is an admission event: the pending head that was deferred
        // instead of prefilling cold can now be offered its ready checkpoint. The callback runs on
        // a prefetch worker, so it only raises the same atomic the resource paths use and wakes the
        // scheduling loop; it never touches Program or a lane.
        resources_.set_prefetch_ready_callback([this] {
            request_admission_check();
            queue_cv_.notify_one();
        });
        // Controller-owned initial lane cap for a memory-tight scene: c is the configured maximum
        // and buffers stay sized for it, but admission is bounded to the active limit. Requests
        // beyond it remain in the normal pending queue until a lane below the limit frees up. The
        // existing concurrency actuator can still lower/raise this through the parameter bus.
        if (const char* cap = std::getenv("NINFER_CONTROLLER_ACTIVE_CONCURRENCY")) {
            char* end = nullptr;
            const long lanes = std::strtol(cap, &end, 10);
            if (end != cap && lanes >= 1 && lanes <= static_cast<long>(max_concurrency_)) {
                active_concurrency_.store(static_cast<std::uint32_t>(lanes),
                                          std::memory_order_relaxed);
                std::fprintf(stderr,
                             "[ctl] engine active concurrency: %u of %u (memory-tight scene)\n",
                             static_cast<std::uint32_t>(lanes), max_concurrency_);
                std::fflush(stderr);
            }
        }
        // 13.5: the merged prefill starts from the environment's answer when one was given, and off
        // otherwise - the controller turns it on from the measured fit, never from a default. "Off
        // unless asked" is what keeps the single-request paths (CLI, perplexity, the tests' per-lane
        // arm) exactly as they were.
        prefill_merge_enabled_.store(prefill_merge_from_env_, std::memory_order_relaxed);
        prefill_admit_first_.store(prefill_admit_from_env_, std::memory_order_relaxed);
        // task-42: QSA host-tier long-prefill serial fallback. Default on; the operator env is
        // only an explicit opt-out for an A/B arm (the rule itself is dynamic: it reads the live
        // host-tier window, the lanes' remaining prompts and whether a merged pass can form).
        if (const char* text = std::getenv("NINFER_PREFILL_HOST_TIER_SERIAL");
            text != nullptr && *text != '\0' &&
            (std::strcmp(text, "0") == 0 || std::strcmp(text, "off") == 0 ||
             std::strcmp(text, "false") == 0)) {
            host_tier_prefill_serial_enabled_ = false;
        }
        std::fprintf(stderr,
                     "[prefill-admission] QSA host-tier long-prefill serial fallback: %s "
                     "(owner keeps its prefill turn while another long prompt waits and merge "
                     "cannot form; short/medium prefills and decode are untouched)\n",
                     host_tier_prefill_serial_enabled_ ? "auto" : "off (operator)");
        std::fflush(stderr);
        // task-47: the measured merged-vs-single-lane throughput gate is on by default; the
        // operator env is only the A/B opt-out.
        std::fprintf(stderr,
                     "[ctl] prefill merge throughput gate: %s (measured merged vs single-lane "
                     "tokens/s; NINFER_PREFILL_MERGE_THROUGHPUT=0 disables)\n",
                     models::text_arch::execution::prefill_merge_throughput_gate_enabled()
                         ? "on"
                         : "off (operator)");
        std::fflush(stderr);
        // task-52: dynamic P0-7 decode-turn quota for long single-lane prefill turns. Default on
        // with a bounded decode time share; the env is an A/B/tuning override (0 disables).
        if (const char* text = std::getenv("NINFER_PREFILL_DECODE_TIME_SHARE");
            text != nullptr && *text != '\0') {
            char* end             = nullptr;
            const double parsed   = std::strtod(text, &end);
            if (end != text && end != nullptr && *end == '\0' && parsed >= 0.0 && parsed <= 2.0) {
                prefill_decode_time_share_ = parsed;
            }
        }
        std::fprintf(stderr,
                     "[ctl] prefill decode quota: dynamic single-lane turns > %.1fs share=%.2f "
                     "max=%u (base Auto=%u Perf=%u Stable=%u; "
                     "NINFER_PREFILL_DECODE_TIME_SHARE overrides, 0=off)\n",
                     models::text_arch::execution::kPrefillDecodeLongTurnSeconds,
                     prefill_decode_time_share_,
                     models::text_arch::execution::kPrefillDecodeMaxTurns,
                     ninfer::controller_residency_policy(ninfer::ControllerMode::Auto)
                         .decode_turns_per_prefill,
                     ninfer::controller_residency_policy(ninfer::ControllerMode::Performance)
                         .decode_turns_per_prefill,
                     ninfer::controller_residency_policy(ninfer::ControllerMode::Stable)
                         .decode_turns_per_prefill);
        std::fflush(stderr);
        // One line, once: the queue budget the engine will judge waiting requests by. It is derived
        // from the context when the caller left it unset, and that has to be visible at startup - the
        // only other way to see it was to wait for a 503.
        std::fprintf(stderr, "[queue] pending timeout %lld ms (max_context %u, max_concurrency %u)\n",
                     static_cast<long long>(pending_timeout_.count()), max_context_,
                     max_concurrency_);
        std::fflush(stderr);
        paused_.reserve(max_outstanding_);
        // Task-60: first-image vision promotion calls back into the engine before allocating its
        // device arena. Only Parameters holding vision weights will ever invoke this guard.
        instance_.parameters.set_vision_upload_guard(
            [this](DeviceContext& d, std::size_t n) { ensure_vision_upload_room(d, n); });
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
        // A separate thread, because a hang is exactly the case where the worker cannot report on
        // itself: on 2026-11-25 the engine stopped logging for 85 minutes in the middle of a
        // prefill (no throughput lines at all, then "host 4798.7% (4m 0.2s)" when the blocked call
        // returned) and 38 client requests were lost with nothing in the log to say where it was.
        watchdog_ = std::thread([this] { hang_watchdog_loop(); });
    }

    ~EngineCore() noexcept {
        request_stop();
        if (watchdog_.joinable()) { watchdog_.join(); }
        if (worker_.joinable()) { worker_.join(); }
    }

    // May be called while consumers are waiting; only the worker releases model resources. Split out
    // of the destructor so the serve layer can stop the engine BEFORE joining its HTTP workers: a
    // generation handler blocked in a wait has to see "stopping" and return, and it cannot do that
    // while the join in the destructor is the only place the flag is raised.
    void request_stop() noexcept {
        watchdog_stop_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        // Stop the fetchers after the engine has already rejected new admission: a blocked backend
        // call must not keep the engine accepting work during shutdown. No completion callback can
        // start a new fetch; the worker itself never waits for one. Joining happens here, before the
        // destructor later joins the engine worker.
        resources_.stop_prefetch();
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        void wait_for_admission(const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            owner_->wait_for_admission(request_, cancellation);
        }

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        // External checkpoint prefetch is started lazily by the first admission scan (candidates())
        // after the local candidate set is known to be empty. Starting it here unconditionally made
        // every local-hit repeat pay a background LMCache header fetch that it never consumed (and
        // buried the local-hit log line under a 299 MB v1 fallback). The fetch still runs on the
        // prefetch worker and admission still only polls it, so the worker never blocks on it.

        std::uint64_t request_id        = 0;
        std::uint64_t publication_order = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            // Capacity planning, not a stall: the queue is served in submission order, so this
            // request's wait is every queued request plus its own prefill. When that work cannot
            // drain inside the 15-minute ceiling the deadline logic enforces, admitting it only
            // becomes a 503 after minutes of waiting (measured 2026-11-25: 16x88k tokens, 340 s
            // of waiting, then 503 while the engine was healthy). Refuse it now as Overloaded.
            {
                double queued_seconds =
                    static_cast<double>(prompt_summary.prompt_tokens) / prefill_tokens_per_second();
                for (const auto& queued : pending_) {
                    queued_seconds += static_cast<double>(queued->prompt_summary.prompt_tokens) /
                                      prefill_tokens_per_second();
                }
                if (queued_seconds > kQueueDrainCeilingSeconds) {
                    throw RequestError(RequestErrorKind::Overloaded,
                                       "inference request queue is full");
                }
            }
            if (next_request_id_ == 0 || next_publication_order_ == 0) {
                throw std::overflow_error("request identity space exhausted");
            }
            ++outstanding_;
            request_id        = next_request_id_++;
            publication_order = next_publication_order_++;
        }

        std::shared_ptr<Request> request;
        try {
            const auto constraint_started = observation.phase_timings ? Clock::now() : submitted;
            auto output                   = instance_.frontend.make_output_session(
                prompt, options.stop, options.output, options.execution.thinking,
                options.constraint, options.tool_choice);
            if (Clock::now() >= pending_deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired during grammar preparation");
            }
            const std::uint32_t capacity_output =
                max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
            try {
                output.validate_generation_capacity(
                    std::min(options.execution.requested_output_tokens, capacity_output));
            } catch (const std::invalid_argument& error) {
                throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                   error.what());
            }
            const auto ready = Clock::now();
            output.observe_constraint(
                observation.phase_timings,
                std::chrono::duration<double>(ready - constraint_started).count());
            prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
            request = std::make_shared<Request>(request_id, publication_order, std::move(prompt),
                                                std::move(output), prompt_summary, prepare_seconds,
                                                std::move(options), consumer_mode,
                                                std::move(observation), pending_deadline, ready);
        } catch (...) {
            release_reserved_capacity();
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                --outstanding_;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            pending_.push_back(request);
        }
        request_admission_check();
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    // The gauges a monitor reads, from the copy the worker published with the stats.
    //
    // This used to take execution_mutex_, which the worker holds for a whole execution round. A
    // long prefill runs many chunks inside ONE round, so /monitor/snapshot answered only after it
    // finished: measured 4.4 s in a 6.0 s prefill round, and a 163k-token prompt (~108 s) made the
    // console's 1 Hz poll time out, which it drew as a gap in the curve. The numbers were already
    // stale-by-design (a 1 Hz poll of a 5 s stats interval), so reading the published copy costs
    // nothing a reader had before and never waits for the GPU work.
    [[nodiscard]] MemorySummary memory_summary() const {
        MemorySummary out;
        bool published = false;
        {
            std::lock_guard lock(stats_mutex_);
            published = memory_published_;
            if (published) { out = published_memory_; }
        }
        // Before the first publication (a monitor poll between construction and the first round)
        // there is no copy yet; the engine cannot be busy then, so the live read cannot block.
        if (!published) { out = instance_.program->memory_summary(); }
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        // 13.4: the program reports the pool's LIVE edge (a runtime shrink/grow moves it); the
        // resolution is only the fallback for a model without a paged text cache.
        out.kv_capacity_page_groups            = out.kv_capacity_page_groups != 0
                                                     ? out.kv_capacity_page_groups
                                                     : resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        // port (sm_89): the residency split. The Program reports what it was built with; the
        // resolution is the fallback for a model without a paged text cache.
        out.kv_logical_page_groups =
            out.kv_logical_page_groups != 0 ? out.kv_logical_page_groups
                                            : resolution.logical_page_groups;
        out.kv_resident_page_groups =
            out.kv_resident_page_groups != 0 ? out.kv_resident_page_groups
                                             : resolution.resident_page_groups;
        out.kv_host_payload_bytes = out.kv_host_payload_bytes != 0
                                        ? out.kv_host_payload_bytes
                                        : resolution.host_kv_payload_bytes;
        out.evict_contract_effective =
            resolution.evict_contract_effective != 0 ? EvictionContract::On : EvictionContract::Off;
        out.evict_contract_reasons = resolution.evict_contract_reasons;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.free_after_startup_bytes           = resolution.free_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        out.startup_retained_bytes             = instance_.startup_retained_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

    // The per-request projection published with the last stats snapshot. Copied under the same lock
    // as the stats: a reader gets a consistent row set, never a half-built one.
    [[nodiscard]] std::vector<RequestSnapshot> request_snapshots() const {
        std::lock_guard lock(stats_mutex_);
        return published_requests_;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    // appendix HX (plan item 9b): the engine's monotonic clock in milliseconds, for the policy
    // layer, which has no clock of its own (appendix HN.1).
    [[nodiscard]] static std::uint64_t monotonic_ms() {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch())
                .count());
    }

    // appendix HX (9b): 0 or absent means the sweep is off, and then nothing about the engine's
    // behaviour changes at all (criterion 4).
    [[nodiscard]] static std::uint64_t read_idle_reclaim_ms() {
        const char* text = std::getenv("NINFER_KV_IDLE_RECLAIM_MS");
        if (text == nullptr || *text == '\0') { return 0; }
        const long value = std::strtol(text, nullptr, 10);
        return value > 0 ? static_cast<std::uint64_t>(value) : 0;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept;

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept;

    [[nodiscard]] ActiveExposureSet active_exposure_set() const;

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const;

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept;

    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept;

    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept;

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept;

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept;

    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept;

    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept;

    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept;

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void checkpoint() noexcept {
            if (!active_) { return; }
            owner_.finish_engine_phase(measurement_, phase_);
            measurement_ = owner_.begin_host_phase();
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats();

    void wait_for_admission(const std::shared_ptr<Request>& request,
                            const CancellationView& cancellation) {
        try {
            for (;;) {
                const bool cancelled = cancellation.requested();
                std::unique_lock lock(request->mutex);
                if (request->error) { std::rethrow_exception(request->error); }
                if (cancelled || request->cancelled.load(std::memory_order_acquire) ||
                    (request->response_done &&
                     request->result.finish_reason == FinishReason::Cancelled)) {
                    throw RequestError(RequestErrorKind::Cancelled,
                                       "inference request cancelled while waiting for admission");
                }
                if (request->generation_start || request->response_done) { return; }
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->generation_start.has_value() || request->response_done;
                });
            }
        } catch (...) {
            request->cancelled.store(true, std::memory_order_release);
            request_admission_check();
            queue_cv_.notify_one();
            throw;
        }
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            EngineCore* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        bool scheduling_failed   = false;
        const auto fail_consumer = [&] {
            if (caller_error == nullptr) { caller_error = std::current_exception(); }
            request->cancelled.store(true, std::memory_order_release);
            request_admission_check();
            queue_cv_.notify_one();
        };
        std::optional<GenerationStart> start;
        bool start_delivered = false;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done || (!start_delivered && request->generation_start) ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                if (!start_delivered && request->generation_start) {
                    start           = request->generation_start;
                    start_delivered = true;
                }
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                } catch (...) { fail_consumer(); }
            }
            for (auto& event : events) {
                if (const auto* scheduling =
                        std::get_if<std::unique_ptr<GenerationSchedulingObservation>>(&event)) {
                    if (scheduling_failed) { continue; }
                    try {
                        request->observation.scheduling(**scheduling);
                    } catch (...) {
                        scheduling_failed = true;
                        fail_consumer();
                    }
                } else if (const auto* first_token =
                               std::get_if<GenerationFirstTokenObservation>(&event)) {
                    if (caller_error == nullptr) {
                        try {
                            request->observation.first_token(*first_token);
                        } catch (...) { fail_consumer(); }
                    }
                } else if (caller_error == nullptr && sink != nullptr) {
                    try {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else {
                            sink->publish(std::move(std::get<OutputEvent>(event)));
                        }
                    } catch (...) { fail_consumer(); }
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        request_admission_check();
                        queue_cv_.notify_one();
                    }
                } catch (...) { fail_consumer(); }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    // v8 13.4 item 4 (joiner pacing): does the queued head still belong to the current merge
    // window? The active prefill lanes' remaining tokens plus the head's prompt form the
    // candidate rectangle; when prefill_batch_fit prices the whole set into one pass, or when
    // nothing merges anyway (each row runs alone), binding the head now is free. When the
    // column budget cuts the window short of the head, the head waits for the next window: it
    // would bind mid-flight into a pass it cannot join and push the batch into narrow rows.
    // The hold is bounded: as the current window's lanes finish, their remaining counts drop
    // out and the head becomes the only row, which always binds.
    [[nodiscard]] bool queued_head_joins_prefill_window() {
        std::array<std::uint32_t, kMaximumConcurrency> remaining{};
        std::size_t queued = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (pending_.empty()) { return true; }
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (!slots_[lane]) { continue; }
                const std::uint32_t left = instance_.program->prefill_remaining(lane);
                if (left != 0) { remaining[queued++] = left; }
            }
            remaining[queued++] = pending_.front()->prompt_summary.prompt_tokens;
        }
        if (queued <= 1) { return true; }
        const auto fit = models::text_arch::execution::prefill_batch_fit(
            std::span<const std::uint32_t>(remaining.data(), queued));
        return fit.width == 0 || fit.lanes == queued;
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        BeginSummary summary;
        bool resumed = false;
        typename ResourceManagement::SourceChoice source;
    };

    struct AdmissionDecision {
        std::shared_ptr<Request> request;
        bool restoring = false;
        std::vector<typename ResourceManagement::SourceChoice> sources;
        std::size_t current = 0;
        typename ResourceManagement::ReclaimCursor reclaim;
    };

    struct CaptureDecision {
        SequenceHandle sequence;
        std::uint32_t frontier = 0;
        typename ResourceManagement::ReclaimCursor reclaim;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        cumulative_stats_.generated_tokens += accepted_tokens;
        const bool observe_wall =
            request->observation.phase_timings || request->observation.live_timings;
        const bool need_now         = !request->first_token || observe_wall;
        const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
        if (!request->first_token) {
            request->first_token = now;
            if (request->observation.first_token) {
                GenerationFirstTokenObservation observation{
                    .prepare_seconds = request->prepare_seconds,
                    .elapsed_since_submit_seconds =
                        std::chrono::duration<double>(now - request->submitted).count(),
                    .queue_wait_seconds = request->admitted_at
                                              ? std::chrono::duration<double>(
                                                    *request->admitted_at - request->submitted)
                                                    .count()
                                              : 0.0,
                };
                {
                    std::lock_guard lock(request->mutex);
                    request->events.emplace_back(observation);
                }
                request->cv.notify_one();
            }
        }
        if (!observe_wall) { return std::nullopt; }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        request->last_token = now;
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
            .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    void record_first_output(const std::shared_ptr<Request>& request);
    static void record_execution_work(GenerationWorkTiming& work, ExecutionTiming timing) noexcept;

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt,
                       EnginePhaseScope* phase                           = nullptr) {
        if (output.empty() && !timing) { return; }
        if (!request->first_output_timing &&
            std::any_of(output.begin(), output.end(), [](const OutputEvent& event) {
                if (const auto* text = std::get_if<OutputDelta>(&event))
                    return !text->text.empty();
                if (const auto* arguments = std::get_if<ToolArgumentsDelta>(&event))
                    return !arguments->text.empty();
                return false;
            })) {
            if (phase) { phase->checkpoint(); }
            record_first_output(request);
        }
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            for (OutputEvent& event : output) {
                if (const auto* delta = std::get_if<OutputDelta>(&event)) {
                    auto& full = delta->channel == OutputChannel::Reasoning ? request->reasoning
                                                                            : request->content;
                    full += delta->text;
                }
                if (streaming) { request->events.emplace_back(std::move(event)); }
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    // Model-format failures settle only this already-committed row. Native abort still owns the
    // sequence cleanup; decoder errors must not escape to the Engine-wide invariant handler.
    bool fail_output(const std::shared_ptr<Request>& request) {
        const auto error = request->output.output_error();
        if (!error) { return false; }
        auto aborted = instance_.program->abort(*request->sequence);
        request->generation_timings = aborted.timings;
        request->speculative_stats  = std::move(aborted.speculative);
        complete_error(request, error->exception());
        return true;
    }

    void publish_prompt_progress(const std::shared_ptr<Request>& request) {
        if (!request->observation.prompt_progress) { return; }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
            .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        if (request->observation.phase_timings || request->observation.live_timings ||
            request->observation.prompt_progress) {
            if (!request->admitted_at) {
                throw std::logic_error("generation start has no binding timestamp");
            }
        }
        {
            std::lock_guard lock(request->mutex);
            if (request->generation_start || request->response_done) {
                throw std::logic_error("request has an invalid generation-start state");
            }
            request->generation_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
        }
        request->cv.notify_one();
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        resources_.drop_prefetch(request->id);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool prepare_completion(const std::shared_ptr<Request>& request) {
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return false; }
        }
        // 13.5: the queue is alive. A waiting request's deadline is extended while this stamp keeps
        // moving (see extend_pending_deadlines_locked) - a queue timeout means the engine is stuck,
        // not that it was busy. Measured shape of the wrong reading: eight 800-token requests need
        // about 32 s of service, the third batch would have been admitted two seconds later, and the
        // 30 s pending timeout killed it at 30.48 s with a 503.
        last_completion_ms_.store(monotonic_ms(), std::memory_order_relaxed);
        if (request->preemption_count) {
            observe_scheduling(request, GenerationSchedulingTransition::Terminal);
        }
        if (admission_decision_ && admission_decision_->request == request) {
            admission_decision_.reset();
        }
        if (!request->admitted_at) {
            request->admission.revoked_checkpoints = resources_.source_revocations(request->id);
            finish_source_wait(request, Clock::now());
        }
        // A request leaves the queue at admission, cancellation, expiry or completion. If it never
        // consumed its staged external checkpoint (local prefix hit, failed restore, cancellation),
        // release the claim here; other requests sharing the entry keep their independent leases.
        resources_.drop_prefetch(request->id);
        resources_.release_source(*instance_.program, request->id);
        if (request->continuation_owner) {
            resources_.abandon(*instance_.program, request->continuation_owner);
            request->continuation_owner = 0;
        }
        request->suspended.reset();
        request->base_plan.reset();
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        return true;
    }

    void release_request(const std::shared_ptr<Request>& request) noexcept {
        scheduler_.finished(request->id);
        request_admission_check();
        if (request->lane) {
            const auto lane = request->lane->value;
            capture_decisions_[lane].reset();
            runnable_units_[lane] = false;
            slots_[lane].reset();
        }
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
    }

    // upstream a754fcf3: local execution is synchronous, so a unit's own measured latency is the
    // service slice it consumed. Waiting for a grant, reclamation and replay never consume it.
    static std::uint64_t execution_elapsed_ns(const runtime::ExecutionTiming& timing) noexcept {
        return timing.submit_host_ns + timing.device_wait_ns + timing.post_host_ns +
               timing.gpu_elapsed_ns;
    }

    void record_service(std::uint64_t request, bool progressed,
                        std::uint64_t elapsed_ns) noexcept {
        if (progressed) { scheduler_.served(request, elapsed_ns); }
    }

    void record_recovery(std::uint64_t request, std::uint64_t elapsed_ns) noexcept {
        scheduler_.recovery_work(request, elapsed_ns);
    }

    void publish_completion(const std::shared_ptr<Request>& request, GenerationResult result,
                            std::exception_ptr error = {}) {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->error         = std::move(error);
            request->response_done = true;
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void complete_error(const std::shared_ptr<Request>& request_ref, std::exception_ptr error) {
        // Keep the request alive across release_request: that call clears its lane slot, which
        // may be the very shared_ptr this reference aliases.
        const auto request = request_ref;
        if (!prepare_completion(request)) { return; }
        release_request(request);
        publish_runtime_stats();
        publish_completion(request, {}, std::move(error));
    }

    void complete_success(const std::shared_ptr<Request>& request_ref, FinishReason reason) {
        const auto request = request_ref;
        HostPhaseMeasurement completion = begin_host_phase();
        if (!prepare_completion(request)) { return; }
        double prompt_wall_seconds     = 0.0;
        double generation_wall_seconds = 0.0;
        if (request->observation.phase_timings && request->first_token) {
            if (!request->admitted_at || !request->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                    .count();
            generation_wall_seconds =
                std::chrono::duration<double>(*request->last_token - *request->first_token).count();
        }
        if (!request->queue_wait_recorded) {
            request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
            request->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.engine_request_id            = request->id;
        result.admission                    = request->admission;
        result.computed_prefill_tokens      = request->computed_prompt_tokens;
        result.scheduling.preemptions       = request->preemption_count;
        result.scheduling.replay_restores   = request->replay_restores;
        result.scheduling.snapshot_restores = request->snapshot_restores;
        result.scheduling.replayed_tokens   = request->replayed_tokens;
        if (request->paused_at) {
            request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
            request->paused_at.reset();
        }
        result.scheduling.paused_ns            = request->paused_ns;
        result.scheduling.device_to_host_bytes = request->device_to_host_bytes;
        result.scheduling.host_to_device_bytes = request->host_to_device_bytes;
        result.prompt                          = request->prompt_summary;
        result.generated_token_ids             = std::move(request->generated);
        result.content                         = std::move(request->content);
        result.reasoning                       = std::move(request->reasoning);
        result.constraint                      = request->output.constraint_observation();
        result.tool_calls                      = request->output.take_tool_calls();
        result.tool_call_parse                 = request->output.tool_call_parse_diagnostics();
        result.reasoning_tokens                = request->output.reasoning_tokens();
        result.finish_reason                   = reason;
        result.matched_stop_string             = request->output.matched_stop_string();
        if (request->begin) {
            result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
            result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        }
        result.timings                 = request->generation_timings;
        result.timings.prepare_seconds = request->prepare_seconds;
        result.speculative             = std::move(request->speculative_stats);
        result.thinking                = request->output.thinking_stats();
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.timings.generation_wall_seconds = generation_wall_seconds;
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        release_request(request);
        finish_engine_phase(completion, EngineHostPhase::CommitOutput);
        result.engine_timing       = request->host_timing.public_snapshot();
        result.first_output_timing = request->first_output_timing;
        publish_runtime_stats();
        publish_completion(request, std::move(result));
    }

    void complete_cancelled(const std::shared_ptr<Request>& request_ref) {
        const auto request = request_ref;
        try {
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            append_output(request, request->output.commit_preview());
            complete_success(request, FinishReason::Cancelled);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error(request, error);
            throw;
        }
    }

    // port (sm_89): refuse ONE request that the Device KV residency cannot hold.
    //
    // The pool is deliberately smaller than max_context - the Host tier prices the difference - and a
    // full-attention layer reads its whole history every step, so "longer than the resident set" is a
    // property of the request, not a transient shortage. Before this existed the capacity path treated
    // it as a shortage: reserve_resident_units() paused the very lane that could never fit, and the
    // request then stayed in the paused set with nothing driving it back (measured with the pre-flight
    // disabled: `paused=1 resident=0 pending=0 tx=0` for as long as the run was observed, no
    // completion, and the Program's own refusal at storage/sequence.cpp's ensure_sequence_kv_mapped()
    // was never reached because the unit reservation refuses first). The numbers are part of the
    // message because the caller's only remedy is to shorten the prompt or to plan more residency.
    void refuse_kv_residency(const std::shared_ptr<Request>& request, std::uint32_t live_tokens,
                             std::uint32_t resident_tokens, std::uint32_t priced_tokens = 0) {
        const std::uint32_t prompt_tokens =
            request->base_plan ? request->base_plan->summary().prompt_tokens : live_tokens;
        // port (sm_89, V10-84): under read-set pricing the number that was compared is the read
        // set, so it is named separately instead of being confused with the history.
        const std::string priced_note =
            priced_tokens == 0 ? std::string()
                               : " read_set_tokens=" + std::to_string(priced_tokens);
        complete_error(request, std::make_exception_ptr(RequestError(
                                    RequestErrorKind::ContextLengthExceeded,
                                    "KV residency cannot serve this request: prompt_tokens=" +
                                        std::to_string(prompt_tokens) +
                                        " live_tokens=" + std::to_string(live_tokens) +
                                        " resident_tokens=" + std::to_string(resident_tokens) +
                                        priced_note +
                                        kv_residency_limit_note(priced_tokens != 0))));
    }

    // The sentence that names the REMAINING limit, which differs between the two arms: with the
    // page-in leg off a page on the Host tier has no reader at all, with it on the pool itself is
    // the limit - a page group holds every layer's planes and the full-attention layers address the
    // whole history on every step, so a step cannot address fewer pages than it does (V10-79).
    // P8: the leg is the default, so the leg-off arm is the run that named NINFER_KV_NO_PAGE_IN (or
    // NINFER_KV_PAGE_IN=0); the leg-on sentence now names the one thing that lifts the whole-history
    // bound - a bounded read set (NINFER_KV_EVICT_WINDOW).
    // V10-84 adds a third state: with the leg on AND a window installed, a step addresses only sink
    // + newest window + the selector's keep set, so that set (plus the unit's growth) is what the
    // pool is priced by, and the pool edge is the limit on the SUM of those sets over live lanes.
    [[nodiscard]] static std::string kv_residency_limit_note(bool read_priced = false) {
        if (read_priced) {
            return std::string(
                " (the Device KV pool is tiered and the page-in leg is on: a step addresses only "
                "the sink pages, the newest window and the selector's keep set - the set the "
                "eviction window masks - so each lane is priced by that set plus the pages its own "
                "unit writes, and the pool edge has to cover their sum. Shorten the window "
                "(NINFER_KV_EVICT_WINDOW / NINFER_KV_EVICT_KEEP_FROM_SCORES), lower "
                "max_concurrency, or give the KV leg more pages (--kv-residency-slack-mib).");
        }
        const bool leg = [] {
            // P8: same tri-state the Program uses - the leg is on by default, and either variable
            // names the opt-out.
            if (const char* opt_out = std::getenv("NINFER_KV_NO_PAGE_IN");
                opt_out != nullptr && *opt_out != '\0' && std::strtol(opt_out, nullptr, 10) != 0) {
                return false;
            }
            const char* value = std::getenv("NINFER_KV_PAGE_IN");
            if (value == nullptr || *value == '\0') { return true; }
            return std::strtol(value, nullptr, 10) != 0;
        }();
        return leg ? std::string(
                         " (the Device KV pool is tiered and the page-in leg is on: it copies a "
                         "page "
                         "back from the Host tier when a step addresses one the Device no longer "
                         "holds, but a full-attention step addresses its whole history, so the pool "
                         "still has to cover the live history itself. Bound the read set with "
                         "NINFER_KV_EVICT_WINDOW - sink + newest window + the selector's keep set "
                         "is what a step addresses then - or give the KV leg more pages "
                         "(--kv-residency-slack-mib, or a smaller max_context).")
                   : std::string(
                         " (the Device KV pool is tiered: it holds the resident part of "
                         "max_context, and the full-attention layers read the whole history every "
                         "step, so the history cannot be streamed from the Host tier). Shorten the "
                         "prompt, or leave more Device memory to the pool "
                         "(--kv-residency-slack-mib, or a smaller max_context).");
    }

    // port (sm_89): the aggregate half of the residency contract, now an admission answer rather than
    // a refusal. The Device pool is one physical page pool shared by every lane (LogicalKVPageStore's
    // physical pool, sized `kv_resident_page_groups`), and under residency a lane's whole history has
    // to stay in it for every step. The per-request bound alone therefore lets two legal requests
    // over-subscribe the pool: each then fails to reserve a page, each pauses itself
    // (reserve_resident_units), and neither is ever driven back - measured non-terminating. That is
    // why the aggregate has to be asked; what changed is the answer when it does not fit.
    // port (sm_89): an aggregate shortfall is a WAIT, not a length property.
    //
    // `kv_residency_share_fits()` answers an ADMISSION question: the Device pool is one physical page
    // pool shared by every lane, and the lanes already resident give their pages back when they
    // finish. So when the request fits the pool on its own (`request_tokens <= capacity_tokens`) the
    // only thing in its way is who else is resident right now, and the answer is to stay in pending_
    // and be offered again at the next admission generation - release_request() arms one - rather
    // than fail a request that would be legal a minute later. Measured on this box (max_context
    // 262144, max_concurrency 4, 2769 resident pages = 177,216 tokens): a 153,600-token request was
    // refused in this shape 20 times in one run (prompts 27.6k-31.8k against a live 155,264-token
    // lane, and 153,600 against a live 33,856-token lane), and every client retry met the same
    // refusal because nothing about the pool had changed.
    //
    // The refusal that remains - `request_tokens > capacity_tokens` - is the one no lane in front of
    // it can fix, and refuse_kv_residency() is the message for it.
    // Physical-memory headroom for admission. Everything else in the admission path prices
    // TOKENS, but a request's KV lands in host memory first, and spending the last of it makes a
    // CUDA call inside the prefill fail - which cuda_check turns into a process-wide fast-fail
    // (0xC0000409 measured 2026-11-25: twelve 88k-token requests, host-kv at 13.9 GiB beside a
    // 16 GiB host context, no free physical memory). A resident lane gives its bytes back when it
    // finishes, so this waits rather than refuses; the queue deadline, which now includes the
    // queued work, bounds the wait.
    static constexpr std::uint64_t kHostAdmissionReserveBytes = 4ULL * 1024 * 1024 * 1024;

    [[nodiscard]] static std::uint64_t available_physical_bytes() noexcept {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status) != 0) { return status.ullAvailPhys; }
#endif
        // Unknown must not refuse: a platform without the query keeps its previous behaviour.
        return UINT64_MAX;
    }

    // task-90: after an idle resize successfully changed the live geometry, refresh the
    // controller/worker free sample immediately. The 200 ms WDDM tick could otherwise leave a
    // pre-resize sample in signals.device_free_mib; the host-split slow dial (slow_pool_step),
    // which runs inside model execution, would plan EC growth from that stale (higher) free and
    // eat the QSA profile's margin (task-89: 1324.8 post-QSA free, EC parked from a stale
    // 1663.8 sample to 14055.8, free trough 889).
    void refresh_device_free_sample_after_resize() noexcept {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) { return; }
        const double free_mib = static_cast<double>(free_bytes) / 1048576.0;
        wddm_free_mib_ = free_mib;
        models::text_arch::execution::policy_controller().note_resize_device_free_mib(free_mib);
    }

    void note_kv_residency_wait(const std::shared_ptr<Request>& request,
                                std::uint32_t prompt_tokens, std::uint32_t request_tokens,
                                const models::text_arch::Program::KvResidencyBudget& budget) {
        ++request->residency_waits;
        // One line per request, not one per pass: a wait that lasts is reported by the queue timeout,
        // which already names the request, its prompt and the work still ahead of it.
        if (request->residency_waits != 1) { return; }
        const auto remaining =
            std::chrono::duration<double>(request->deadline - Clock::now()).count();
        // The per-lane composition, because which lane holds what is what the operator's remedy
        // depends on (the same numbers the refusal used to carry).
        std::string lanes;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const std::uint32_t held = budget.lane_tokens[lane];
            if (held == 0) { continue; }
            if (!lanes.empty()) { lanes += '+'; }
            lanes += std::to_string(held);
        }
        std::fprintf(stderr,
                     "[admit] req#%llu waits for KV residency: prompt_tokens=%u request_tokens=%u "
                     "live_lanes=%u live_tokens=%u live_lane_tokens=%s aggregate_tokens=%u "
                     "resident_tokens=%u (queue deadline in %.0f s)\n",
                     static_cast<unsigned long long>(request->log_id()), prompt_tokens,
                                 request_tokens, budget.lane_count, budget.live_tokens,
                     lanes.empty() ? "-" : lanes.c_str(), budget.live_tokens + request_tokens,
                     budget.capacity_tokens, remaining);
        std::fflush(stderr);
    }

    // port (sm_89): refuse ONE lane whose GROWTH has nothing left to preempt.
    //
    // The aggregate admission rule prices `live + one step`, which is what makes a pair of lanes
    // admissible. A later step of the SAME round can still cross the edge (two lanes at 49.8% of the
    // pool have ~190 tokens each before their sum reaches it), and then reserve_units() fails for a
    // lane that the pool cannot grow: the only resident candidates are the requester itself and its
    // own round batch, so the preemption that would follow pauses someone who is executing this very
    // pass. The paused lane is never driven back (the other one keeps decode_ready), and the load
    // never terminates - measured as `paused=1 running=1 decode_ready=1 preemptions=48` for 120 s.
    //
    // Pausing is therefore the wrong answer exactly when no OTHER lane can give its pages back. The
    // request is refused as the length property it is (its history no longer fits beside its peers),
    // the other lanes keep running, and the engine keeps serving new requests.
    void refuse_kv_residency_growth(std::uint32_t lane, const std::shared_ptr<Request>& request) {
        // The numbers describe the state the step failed in, so they are read BEFORE the abort below
        // gives this lane's pages back.
        const auto budget = instance_.program->kv_residency_budget();
        const std::uint32_t needed_pages =
            lane < budget.lane_pages.size() ? budget.lane_pages[lane] : 0U;
        std::string lanes;
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            const std::uint32_t held = budget.lane_pages[other];
            if (held == 0) { continue; }
            if (!lanes.empty()) { lanes += '+'; }
            lanes += std::to_string(held);
        }
        // The native sequence owns the lane's Device KV, and completing the request does not release
        // it by itself: without the abort the pages stay mapped, the next pass still finds the pool
        // over its edge, and every other lane of the batch is refused in turn.
        if (request->sequence) {
            auto aborted                = instance_.program->abort(*request->sequence);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
        }
        // port (sm_89, V10-84): under read-set pricing growth_pages_needed is the set the step
        // addresses (plus its own growth), not the whole history, so the two arms describe
        // different quantities and say so.
        const char* const demand_note =
            instance_.program->kv_read_priced()
                ? " (growth_pages_needed is this lane's read set - the sink, the newest window, "
                  "the "
                  "selector's keep set and its own growth - in the pool's page groups; the Device "
                  "KV "
                  "pool is tiered and shared, so the sum over the live lanes has to fit it. "
                  "Shorten "
                  "the window, lower max_concurrency, or leave more Device memory to the pool "
                  "(--kv-residency-slack-mib).)"
                : " (growth_pages_needed is this lane's whole demand after the step, in the pool's "
                  "page groups; the Device KV pool is tiered and shared, and every live lane's "
                  "history has to stay in it at every step, so the growth cannot be served by "
                  "pausing a lane of the same batch. Shorten the prompt, lower max_concurrency, or "
                  "leave more Device memory to the pool (--kv-residency-slack-mib, or a "
                  "smaller "
                  "max_context).)";
        complete_error(
            request,
            std::make_exception_ptr(RequestError(
                RequestErrorKind::ContextLengthExceeded,
                "KV residency cannot grow this lane beside the lanes already resident: "
                "growth_pages_needed=" +
                    std::to_string(needed_pages) + " capacity_pages=" +
                    std::to_string(budget.capacity_pages) + " live_lanes=" +
                    std::to_string(budget.lane_count) + " live_pages=" +
                    std::to_string(budget.live_pages) + " live_lane_pages=" +
                    (lanes.empty() ? std::string("-") : lanes) + " live_tokens=" +
                    std::to_string(budget.live_tokens) + " resident_tokens=" +
                    std::to_string(budget.capacity_tokens) + demand_note)));
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return false; }

        bool changed = false;
        for (;;) {
            std::optional<std::uint32_t> selected;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->terminal_reason) { continue; }
                if (!selected ||
                    request->publication_order < slots_[*selected]->publication_order) {
                    selected = lane;
                }
            }
            if (!selected) { break; }

            const std::uint32_t lane = *selected;
            const auto request       = slots_[lane];
            if (!request->is_model_finished() || request->capture_pending || !request->sequence ||
                !request->lane || request->lane->value != lane) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            const FinishReason reason = *request->terminal_reason;
            const auto finish_started = Clock::now();
            worker_phase_            = "finish";
            auto finished             = instance_.program->finish(*request->sequence);
            if (finished.status != ConsumeStatus::Consumed) {
                // task-47: finish() is noexcept and now reports a swallowed failure through
                // `error`. A typed SSD refusal from the finish-time checkpoint detach/flush fails
                // only this request; ProgramImpl::finish() already cleared its lane.
                bool handled_refusal = false;
                if (finished.error) {
                    try {
                        std::rethrow_exception(finished.error);
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        if (!handle_ssd_backing_refusal(request, refusal)) {
                            throw SsdRefusalCleanupFailed{};
                        }
                        handled_refusal = true;
                    } catch (...) {}
                }
                if (handled_refusal) {
                    changed = true;
                    continue;
                }
                throw std::logic_error("terminal native sequence could not finish");
            }
                report_boundary_work(
                    "program finish", request->log_id(),
                std::chrono::duration<double>(Clock::now() - finish_started).count(),
                request->base_plan ? request->base_plan->summary().prompt_tokens : 0U);
            if (finished.checkpoint) {
                const auto publish_started = Clock::now();
                worker_phase_             = "publish";
                // A cache export that cannot be held is a LOST CACHE ENTRY, not a lost request.
                // Letting it escape here failed the worker and turned every later request into a
                // 500 (measured 2026-11-25: a 1.35 GB record under memory pressure reported
                // "worker failed: bad allocation | phase=publish to cache", and the service
                // answered 500 from then on).
                try {
                    resources_.publish(*instance_.program, request->continuation_owner,
                                       *finished.checkpoint, monotonic_ms());
                    // The finish-time checkpoint is the one a later request can actually match: it
                    // covers the whole prompt plus everything generated. Without this hand-off the
                    // record is retained for pause/replay only and the external cache never sees a
                    // byte, because publish_to_cache() used to be reachable from the active-capture
                    // path alone.
                    if (request->base_plan) {
                        worker_phase_ = "publish to cache";
                        resources_.publish_to_cache(*instance_.program, *request->base_plan,
                                                    *finished.checkpoint,
                                                    request->continuation_owner);
                    }
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr,
                                 "[publish] cache export skipped: host allocation failed "
                                 "(the request keeps its result)\n");
                    std::fflush(stderr);
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "[publish] cache export skipped: %s\n", error.what());
                    std::fflush(stderr);
                }
                report_boundary_work(
                    "publish", request->log_id(),
                    std::chrono::duration<double>(Clock::now() - publish_started).count(),
                    request->base_plan ? request->base_plan->summary().prompt_tokens : 0U);
            } else if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
                // A finish without a checkpoint explains a cache that never receives the prefix: the
                // whole publish path below is skipped, and the only symptom is a miss on the next
                // request. Print it rather than leaving it silent.
                std::fprintf(stderr,
                             "[publish] finish produced NO checkpoint | req %llu | prompt %u\n",
                             static_cast<unsigned long long>(request->log_id()),
                             request->base_plan ? request->base_plan->summary().prompt_tokens : 0U);
                std::fflush(stderr);
            }
            const auto release_started = Clock::now();
            worker_phase_             = "resources finish";
            resources_.finish(*instance_.program, request->continuation_owner, *request->base_plan,
                              request->publication_order);
            request->continuation_owner = 0;
            request->generation_timings = finished.timings;
            request->speculative_stats  = std::move(finished.speculative);
            request->terminal_reason.reset();
            report_boundary_work(
                "resources finish", request->log_id(),
                std::chrono::duration<double>(Clock::now() - release_started).count(),
                request->base_plan ? request->base_plan->summary().prompt_tokens : 0U);

            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            const auto complete_started = Clock::now();
            complete_success(request, reason);
            report_boundary_work(
                "complete", request->log_id(),
                std::chrono::duration<double>(Clock::now() - complete_started).count(),
                request->base_plan ? request->base_plan->summary().prompt_tokens : 0U);
            boundary = begin_host_phase();
            changed  = true;
        }
        return changed;
    }

    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return; }
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            if (request->capture_pending) { continue; }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            auto aborted                = instance_.program->abort(*request->sequence);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            append_output(request, request->output.commit_preview());
            complete_success(request, FinishReason::Cancelled);
            boundary = begin_host_phase();
            changed  = true;
        }
    }

    // A queued request's deadline comes from its own length, which cannot know what stands in front
    // of it: at submit the engine already stretches the pending timeout by the prompt (measured
    // `[queue] deadline extended 29975 ms -> 163846 ms (prompt 163687, budget 8)` for the long
    // request itself), but a 67-token probe has no length to stretch, so it keeps the launch's
    // pending timeout - 30 s here - and expires while the lane ahead still has a minute and a half
    // of work. What it cannot see, the engine can: the Program already reports how many prompt tokens
    // a lane still has to prefill (Q67/S1), which is a measurement rather than an estimate of queue
    // depth. The extension is bounded twice: at most kMaxQueueExtensions per request, and never past
    // the 15-minute ceiling the service itself uses.
    static constexpr std::uint32_t kMaxQueueExtensions = 4;
    // Queued work is priced at the measured long-prefill rate (1.4-1.6k tok/s on this box; 1200
    // is the conservative side, so a deadline never expires a request the engine is still working
    // towards). The ceiling matches the 15-minute bound the deadline logic already enforces.
    static constexpr double kPrefillTokensPerSecond   = 1200.0;
    static constexpr double kQueueDrainCeilingSeconds = 900.0;
    // NINFER_QUEUE_PREFILL_RATE: the queue-drain ceiling and the pending-deadline extension price
    // long prefills at 1200 tok/s (the measured 95k rate, conservative). After the QSA host-tier
    // slot fix the measured 262k C=8 aggregate prefill is ~4.4k-5k tok/s, so 8 simultaneous
    // 261k-token submissions price at 8*261k/1200 = 1744 s > the 900 s ceiling and requests 6..8
    // are rejected at submit with HTTP 429 although the queue drains in ~5 min. The opt-in env
    // raises only this estimate (default/empty keeps 1200 exactly); it does not change admission,
    // deadlines, or any scheduling decision other than the overload refusal.
    static double prefill_tokens_per_second() {
        static const double rate = [] {
            const char* value = std::getenv("NINFER_QUEUE_PREFILL_RATE");
            if (value == nullptr || *value == '\0') return 1200.0;
            const double parsed = std::strtod(value, nullptr);
            return parsed > 0.0 ? parsed : 1200.0;
        }();
        return rate;
    }

    // Old-v1 fallback throughput used only by the admission wait policy. Measured on the release
    // box: 299,570,184 B in about 5 s (~60 MB/s). NINFER_LMCACHE_V1_MBPS can override it for a
    // different cache link; zero/empty keeps the default.
    static double lmcache_v1_fallback_bytes_per_second() {
        static const double rate = [] {
            const char* value = std::getenv("NINFER_LMCACHE_V1_MBPS");
            if (value == nullptr || *value == '\0') return 60.0 * 1024.0 * 1024.0;
            const double parsed = std::strtod(value, nullptr);
            return parsed > 0.0 ? parsed * 1024.0 * 1024.0 : 60.0 * 1024.0 * 1024.0;
        }();
        return rate;
    }

    [[nodiscard]] static bool lmcache_v1_wait_worthwhile(std::uint64_t prompt_tokens,
                                                         std::uint64_t fallback_bytes) {
        return v1_fallback_wait_worthwhile(prompt_tokens, fallback_bytes,
                                           prefill_tokens_per_second(),
                                           lmcache_v1_fallback_bytes_per_second());
    }

    // How recently a request must have finished for the queue to count as "moving". Five seconds is
    // several service windows on this box (a 400-token request at 4 lanes finishes in ~2 s), so a
    // stalled engine ages past it quickly and the ordinary expiry fires again.
    static constexpr std::uint64_t kProgressStallMs = 5000;
    // monotonic_ms() of the last completed request; 0 means none yet (a fresh engine is not
    // "moving" until something finishes, so the first requests are judged by the lane estimate).
    std::atomic<std::uint64_t> last_completion_ms_{0};

    void extend_pending_deadlines_locked(Clock::time_point now) {
        if (pending_.empty()) { return; }
        // Off switch for the A/B: the comparison is "the same probe behind the same prefill, one
        // expires and one is admitted", and it has to be the same binary for that to mean anything.
        if (const char* flag = std::getenv("NINFER_QUEUE_EXTEND"); flag != nullptr &&
            (std::strcmp(flag, "0") == 0 || std::strcmp(flag, "off") == 0)) {
            return;
        }
        // A lane that is decoding instead of prefilling still owns its lane for a whole response,
        // so it is charged a flat few seconds rather than a fraction of a budget this function
        // cannot price.
        constexpr double kDecodingLaneSeconds = 5.0;
        double lane_ahead                     = 0.0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& other = slots_[lane];
            if (!other || !other->sequence) { continue; }
            const std::uint32_t left = instance_.program->prefill_remaining(lane);
            lane_ahead += left != 0 ? static_cast<double>(left) / prefill_tokens_per_second()
                                    : kDecodingLaneSeconds;
        }
        if (lane_ahead < 1.0 && pending_.empty()) { return; }
        const bool probe = std::getenv("NINFER_QUEUE_PROBE") != nullptr;
        // A queue timeout has to mean "the engine is stuck", not "it was busy while you waited".
        // Measured on this box: eight 800-token requests need about 32 s of service, so the third
        // batch was two seconds from admission when the 30 s pending timeout answered 503 at 30.48 s
        // - the queue was healthy the whole time (waiting rose to 66 and drained to zero). While the
        // engine keeps completing requests a deadline is therefore pushed out; once it stops, the
        // stamp ages and the ordinary expiry fires again.
        const auto now_ms       = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      now.time_since_epoch())
                                      .count();
        const auto last_done_ms = static_cast<long long>(
            last_completion_ms_.load(std::memory_order_relaxed));
        const bool progressing =
            last_done_ms != 0 && now_ms >= last_done_ms && now_ms - last_done_ms < kProgressStallMs;
        if (lane_ahead < 1.0 && !progressing) { return; }
        // A request's wait is the lanes' remaining work PLUS every request ahead of it in the
        // queue. Charging only the lanes made the 10th of sixteen 88k-token requests believe it
        // had 240 s ahead when it had nine whole prefills (~9 min), so it expired at 340 s with a
        // 503 while the engine was making steady progress (2026-11-25).
        double queued_ahead = 0.0;
        for (auto& request : pending_) {
            const double ahead = lane_ahead + queued_ahead;
            queued_ahead += static_cast<double>(request->prompt_summary.prompt_tokens) /
                            prefill_tokens_per_second();
            if (request->queue_extensions >= kMaxQueueExtensions) { continue; }
            if (ahead < 1.0) { continue; }
            // 1.5x the remaining work, with a 30 s floor: a request that is about to be admitted
            // must not be expired in the step before its lane frees up.
            const auto extension = std::chrono::milliseconds(
                std::max<long long>(30000, static_cast<long long>(ahead * 1500.0)));
            auto next = std::min(now + extension, request->submitted + std::chrono::minutes(15));
            if (progressing) {
                // The queue is moving: never expire a request the engine is still working towards.
                // One service window per extension, so a trickle of progress cannot keep a request
                // alive forever - kMaxQueueExtensions bounds it (4 x 30 s past the base timeout).
                next = std::min(std::max(next, now + std::chrono::seconds(30)),
                                request->submitted + std::chrono::minutes(15));
            }
            if (next <= request->deadline) { continue; }
            ++request->queue_extensions;
            request->deadline = next;
            if (probe) {
                std::fprintf(stderr,
                             "[queue] req#%llu deadline extended: %.0f s of work ahead, "
                             "progressing=%d, +%lld ms (extension %u)\n",
                             static_cast<unsigned long long>(request->log_id()), ahead,
                             progressing ? 1 : 0, static_cast<long long>(extension.count()),
                             static_cast<unsigned>(request->queue_extensions));
                std::fflush(stderr);
            }
        }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            extend_pending_deadlines_locked(now);
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        try {
            for (const auto& request : cancelled) { complete_cancelled(request); }
            for (const auto& request : expired) {
                complete_error(request,
                               std::make_exception_ptr(RequestError(
                                   RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting for admission")));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (const auto& request : cancelled) { complete_error(request, error); }
            for (const auto& request : expired) { complete_error(request, error); }
            throw;
        }
        if (!cancelled.empty() || !expired.empty()) { request_admission_check(); }
        return have_pending;
    }

    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        const std::size_t row_count = lane_indices.size();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            (void)instance_.program->abort_pending(std::move(pending));
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }
        const auto service_ns = execution_elapsed_ns(pending.execution_timing());

        std::array<CommitDecision, kMaximumConcurrency> decisions{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<ContinuationAction, kMaximumConcurrency> continuations{};
        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<bool, kMaximumConcurrency> cancelled{};
        std::array<bool, kMaximumConcurrency> failed{};
        bool generated_staged = false;
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> terminal_requests{};
        std::array<FinishReason, kMaximumConcurrency> terminal_reasons{};
        std::size_t terminal_count    = 0;
        const auto rollback_generated = [&]() {
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = slots_[lane_indices[row]];
                if (request != nullptr) { request->output.discard_preview(); }
                if (generated_staged && request != nullptr &&
                    request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                cancelled[row] = cancelled_at_unit_start[lane];
                failed[row]    = !cancelled[row] && pending.constraint_failed(row);
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                     static_cast<std::size_t>(count));
                generated_sizes[row]      = request->generated.size();
                if (failed[row]) {
                    decisions[row] = CommitDecision{.terminal = true, .failed = true};
                    continue;
                }
                if (cancelled[row]) {
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                OutputDecision decision;
                if (std::getenv("NINFER_GRAMMAR_DEBUG") != nullptr) {
                    std::fprintf(stderr, "[grammar] matcher got | row %zu | %u token(s):", row, count);
                    for (std::size_t index = 0; index < row_tokens.size() && index < 8; ++index) {
                        std::fprintf(stderr, " %lld", static_cast<long long>(row_tokens[index]));
                    }
                    std::fprintf(stderr, "\n");
                    std::fflush(stderr);
                }
                try {
                    decision = request->output.preview_model(
                        row_tokens, request->budget->remaining(), request->budget->limit_reason());
                } catch (const text::GrammarViolation& violation) {
                    // This request's token set and the matcher disagree - a speculative draft the
                    // mask never saw, measured 2026-11-21 as 7 of 8 drafts. It is the request's
                    // outcome, not the engine's: fail this row and keep every other lane serving.
                    // Escaping to the worker's catch used to set failed_ and answer 503 to every
                    // later request, which is what made a single constrained turn look like an
                    // engine outage.
                    //
                    // The row is marked on the batch first: commit() only accepts a failed decision
                    // for a row the program already considers constraint-dead, and the program's own
                    // mark comes from the mask, which is exactly the side that accepted these tokens.
                    std::fprintf(stderr, "[grammar] request %llu failed: %s\n",
                                 static_cast<unsigned long long>(request->log_id()), violation.what());
                    std::fflush(stderr);
                    pending.mark_constraint_failed(row, true);
                    failed[row]    = true;   // expected disposition: FailedReleased (see below)
                    decisions[row] = CommitDecision{.terminal = true, .failed = true};
                    continue;
                }
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                decisions[row] = CommitDecision{
                    .accepted_tokens              = decision.accepted_tokens,
                    .terminal                     = decision.finished(),
                    .cancelled                    = false,
                    .prefix_execution_split_after = decision.prefix_execution_split_after,
                };
                finish_reasons[row] = decision.finish_reason;
                continuations[row]  = decision.continuation;
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (accepted == 0) { continue; }
                const auto& request = slots_[lane_indices[row]];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
                // Token-level trace for the replay question (E9). Text cannot carry it: the chat
                // template re-renders and detokenisation both move the bytes, which is why an
                // HTTP-level comparison contradicted a bit-identical PPL run. The sampled ids do
                // not have that problem - two runs agree or they do not, token by token.
                if (const char* dump_path = std::getenv("NINFER_TOKEN_DUMP")) {
                    static std::FILE* dump = std::fopen(dump_path, "ab");
                    if (dump != nullptr) {
                        for (std::size_t k = 0; k < accepted; ++k) {
                            std::fprintf(dump, "%llu %d\n",
                                         static_cast<unsigned long long>(request->id),
                                         static_cast<int>(*(first + static_cast<std::ptrdiff_t>(k))));
                        }
                        std::fflush(dump);
                    }
                }
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            if (discarded.status != ConsumeStatus::Consumed) {
                throw std::logic_error("failed pending batch could not be discarded");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ProgramCallScope program_call(*this);
            auto committed = instance_.program->commit(
                std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
                CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
            program_call.finish(committed.timing);
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.row_count != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected =
                failed[row]               ? CommitDisposition::FailedReleased
                : cancelled[row]          ? CommitDisposition::CancelledReleased
                : decisions[row].terminal ? CommitDisposition::Finishable
                                          : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
            if (committed.capture_ready[row] &&
                (decode_round || expected != CommitDisposition::Active)) {
                throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
            }
        }
        const bool terminal_in_batch = std::any_of(
            decisions.begin(), decisions.begin() + static_cast<std::ptrdiff_t>(row_count),
            [](const CommitDecision& decision) { return decision.terminal; });

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request  = slots_[lane_indices[row]];
            auto& observed       = request->speculative_stats;
            const auto& counters = committed.rows[row].speculative_counters;
            cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
            cumulative_stats_.speculative_draft_tokens +=
                counters.drafted_tokens - observed.drafted_tokens;
            cumulative_stats_.speculative_accepted_tokens +=
                counters.accepted_tokens - observed.accepted_tokens;
            cumulative_stats_.speculative_fallback_steps +=
                counters.fallback_steps - observed.fallback_steps;
            observed.rounds          = counters.rounds;
            observed.drafted_tokens  = counters.drafted_tokens;
            observed.accepted_tokens = counters.accepted_tokens;
            observed.fallback_steps  = counters.fallback_steps;
            if (cancelled[row] || failed[row]) {
                request->generation_timings = committed.rows[row].timings;
                request->speculative_stats  = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            ++cumulative_stats_.decode_rounds;
            cumulative_stats_.decode_row_rounds += row_count;
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!cancelled[row]) {
                    cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                    slots_[lane_indices[row]]->committed_decode_tokens +=
                        decisions[row].accepted_tokens;
                }
            }
        }

        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane     = lane_indices[row];
                const auto& request          = slots_[lane];
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (failed[row]) {
                    complete_error(request, std::make_exception_ptr(
                                                RequestError(RequestErrorKind::ConstraintDeadEnd,
                                                             "grammar has no valid next token")));
                    continue;
                }
                if (!cancelled[row]) { request->budget->commit(accepted); }
                record_service(request->id, accepted != 0, service_ns);
                update_recovery(request, cancelled[row]);
                auto published = request->output.commit_preview();
                auto timing    = record_committed_output(request, accepted);
                append_output(request, std::move(published), std::move(timing), &phase);
                if (request->output.output_error()) {
                    if (committed.capture_ready[row]) {
                        instance_.program->skip_capture(*request->sequence);
                        committed.capture_ready[row] = false;
                    }
                    if (fail_output(request)) { continue; }
                }
                if (decisions[row].terminal) {
                    if (cancelled[row]) {
                        terminal_requests[terminal_count] = request;
                        terminal_reasons[terminal_count]  = finish_reasons[row];
                        ++terminal_count;
                    } else {
                        request->model_state     = EngineRequestState::ModelFinished;
                        request->terminal_reason = finish_reasons[row];
                    }
                } else if (committed.capture_ready[row]) {
                    if (!request->is_prefilling()) {
                        throw std::logic_error("prompt-frontier capture lost its prefill owner");
                    }
                    const EngineRequestState post_capture_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                    // A prompt-frontier capture exports the WHOLE prefix to the Host tier before the
                    // first token can be produced: 163k tokens = 2,558 pages = 2.4 GiB, measured as
                    // TTFT 1.9 s (one run 3.4 s) against 0.57-0.68 s with the checkpoint cache off,
                    // reported by the operator as "TTFT is always ~5 s".
                    //
                    // The same prefix is published again when the request FINISHES (the checkpoint
                    // handed back by finish()), and that is the record a later turn or a restarted
                    // engine actually reuses - so for a turn-by-turn conversation the prompt
                    // frontier capture buys nothing on the critical path and only delays the first
                    // token. NINFER_CAPTURE_PROMPT_FRONTIER=0 skips it; the finish-time publish is
                    // untouched, so cross-process reuse still gets its record.
                    if (terminal_in_batch || !capture_prompt_frontier_ ||
                        state_grow_priority_) {
                        instance_.program->skip_capture(*request->sequence);
                        request->model_state = post_capture_state;
                        if (!terminal_in_batch && state_grow_priority_) {
                            std::fprintf(stderr,
                                         "[state-slot-major] capture skipped for state-grow "
                                         "priority | frontier %u | optional prefix cache\n",
                                         request->base_plan->summary().prompt_tokens);
                            std::fflush(stderr);
                        } else if (!terminal_in_batch) {
                            std::fprintf(stderr,
                                         "[ckpt] prompt-frontier capture skipped | frontier %u | "
                                         "finish-time publish keeps the record\n",
                                         request->base_plan->summary().prompt_tokens);
                    std::fflush(stderr);

                }
                    } else {
                        reserve_active_capture(request, post_capture_state);
                    }
                    committed.capture_ready[row] = false;
                    if (!request->capture_pending) {
                        request->model_state =
                            continuations[row] == ContinuationAction::ApplyTargetControl
                                ? EngineRequestState::ControlReady
                                : EngineRequestState::DecodeReady;
                    }
                } else {
                    request->model_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                }
            }
        } catch (...) {
            phase.finish();
            for (std::size_t index = 0; index < terminal_count; ++index) {
                complete_success(terminal_requests[index], terminal_reasons[index]);
            }
            throw;
        }
        phase.finish();
        for (std::size_t index = 0; index < terminal_count; ++index) {
            complete_success(terminal_requests[index], terminal_reasons[index]);
        }
    }

    // Boundary attribution. The done line shows a "boundary" phase of 1.5 s on an agent-shaped turn
    // (163k prompt, +30 tokens) against 189 ms when the same prompt is asked twice, and the phase
    // total alone cannot say which of the three boundary jobs it is. These lines answer that -
    // capture staging, finish-time publish, fork - and stay silent unless they are worth printing.
    static void report_boundary_work(const char* what, std::uint64_t id, double seconds,
                                     std::uint32_t pages) {
        if (seconds < 0.02) { return; }
        std::fprintf(stderr, "[ckpt] %s | req %llu | %u page(s) | %.0f ms\n", what,
                     static_cast<unsigned long long>(id), pages, seconds * 1000.0);
        std::fflush(stderr);
    }

    void reserve_active_capture(const std::shared_ptr<Request>& request, EngineRequestState next) {
        request->model_state        = next;
        request->capture_pending    = true;
        request->post_capture_state = next;
        if (instance_.program->has_context_transaction()) { return; }
        if (scheduler_.progress_owner()) {
            if (std::getenv("NINFER_CAPTURE_SKIP_PROBE") != nullptr) {
                std::fprintf(stderr,
                             "[capture-skip] engine: scheduler progress owner | req=%llu\n",
                             static_cast<unsigned long long>(request->log_id()));
                std::fflush(stderr);
            }
            instance_.program->skip_capture(*request->sequence);
            request->capture_pending = false;
            return;
        }
        bool started = false;
        try {
            started = instance_.program->start_capture(*request->sequence);
        } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
            // task-47: start_capture() opens the Capture context transaction; a typed refusal
            // (host-tier growth during capture staging) unwinds that transaction and fails only
            // this request. Any cleanup failure escalates to the worker's fail-all catch.
            request->capture_pending = false;
            if (!handle_ssd_backing_refusal(request, refusal)) {
                throw SsdRefusalCleanupFailed{};
            }
            return;
        }
        if (!started) {
            if (std::getenv("NINFER_CAPTURE_SKIP_PROBE") != nullptr) {
                std::fprintf(stderr,
                             "[capture-skip] engine: start_capture returned false | req=%llu\n",
                             static_cast<unsigned long long>(request->log_id()));
                std::fflush(stderr);
            }
            instance_.program->skip_capture(*request->sequence);
            request->capture_pending = false;
            return;
        }
        context_owner_ = request;
    }

    bool prepare_semantic_capture(const std::shared_ptr<Request>& request) {
        auto& decision = capture_decisions_[request->lane->value];
        if (decision && decision->sequence != *request->sequence) { decision.reset(); }
        if (instance_.program->capture_is_input(*request->sequence) && !decision) {
            (void)resources_.recycle_input(*instance_.program, request->continuation_owner);
        }
        while (const auto capture = instance_.program->prepare_capture(*request->sequence)) {
            if (scheduler_.progress_owner()) {
                instance_.program->skip_capture(*request->sequence);
                decision.reset();
                continue;
            }
            if (capture->reserved) {
                decision.reset();
                return true;
            }
            if (instance_.program->has_context_transaction()) { return false; }
            const auto admission = resources_.capture_admission(
                *instance_.program, request->continuation_owner, *request->base_plan,
                capture->frontier,
                instance_.program->capture_is_input(*request->sequence) &&
                    !capture->shortage.main_kv_pages && !capture->shortage.backend_kv_pages);
            if (!decision || decision->frontier != capture->frontier) {
                decision.emplace(
                    CaptureDecision{*request->sequence, capture->frontier,
                                    resources_.begin_reclaim(*instance_.program, admission)});
            }
            const auto usage = instance_.program->physical_usage();
            if (capture->host_bytes && capture->host_bytes <= usage.capacity.host_bytes) {
                if (capture->host_bytes > usage.capacity.host_bytes - usage.occupied.host_bytes) {
                    (void)instance_.program->release_redundant_host({}, request->sequence);
                }
                if (const auto victims = resources_.host_victims(
                        *instance_.program, capture->host_bytes, std::nullopt, {}, {}, admission,
                        &decision->reclaim)) {
                    resources_.commit_host_victims(*instance_.program, *victims, decision->reclaim);
                    if (!victims->empty()) { request_admission_check(); }
                    if (const auto retry = instance_.program->prepare_capture(*request->sequence);
                        retry && retry->reserved) {
                        decision.reset();
                        return true;
                    }
                }
            }
            const auto progress =
                resources_.reclaim(*instance_.program, capture->shortage, {}, decision->reclaim);
            if (progress == ReclaimProgress::Transferring) { return false; }
            if (progress == ReclaimProgress::Changed) { continue; }
            instance_.program->skip_capture(*request->sequence);
            decision.reset();
        }
        decision.reset();
        return true;
    }

    void
    resolve_prefill_progress(const std::shared_ptr<Request>& request,
                             typename ModelContract::PrefillProgress&& progress,
                             const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        ++cumulative_stats_.host_work.prefill_units;
        const auto service_ns = execution_elapsed_ns(progress.timing);
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        const auto computed_begin = begin.reused_prompt_tokens + request->computed_prompt_tokens;
        request->computed_prompt_tokens += progress.processed_prompt_tokens;
        record_service(request->id, progress.processed_prompt_tokens != 0, service_ns);
        if (!request->cancelled.load(std::memory_order_acquire)) {
            resources_.observe_committed(*request->base_plan, request->id, computed_begin,
                                         computed_begin + progress.processed_prompt_tokens);
        }
        if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
            throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
        }
        if (progress.processed_prompt_tokens != 0) { publish_prompt_progress(request); }
        if (progress.capture_ready) {
            if (progress.complete || progress.pending) {
                throw std::logic_error("prefill capture offer overlaps prompt completion");
            }
            if (state_grow_priority_) {
                instance_.program->skip_capture(*request->sequence);
                request->model_state        = EngineRequestState::Prefill;
                request->capture_pending    = false;
                return;
            }
            reserve_active_capture(request, EngineRequestState::Prefill);
            return;
        }
        if (!progress.complete) { return; }
        if (!request->lane || !progress.pending) {
            throw std::logic_error("completed prefill has no lane or pending token");
        }
        if (!request->admitted_begin || progress.summary != *request->admitted_begin) {
            throw std::logic_error("runtime Begin summary differs from committed admission");
        }
        const std::uint32_t lane = request->lane->value;
        request->begin           = progress.summary;
        const std::array<std::uint32_t, 1> lanes{lane};
        phase.finish();
        commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
        progress.pending.reset();
    }

    void run_prefill_step(std::uint32_t lane,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        const auto request = slots_[lane];
        if (request == nullptr || !request->is_prefilling() || request->capture_pending) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        if (!request->sequence) {
            throw std::logic_error("prefill request has no sequence handle");
        }
        setup.finish();
        RoundMasks masks;
        masks.outputs[0] = &request->output;
        auto* provider   = request->output.constrained() ? &masks : nullptr;
        ProgramCallScope program_call(*this);
        // task-47: time the committed single-lane prefill turn for the measured merge throughput
        // baseline. This is the separate arm: advance + commit + token bookkeeping, the same work
        // the merged branch covers on the other side of the comparison.
        const auto prefill_started = Clock::now();
        auto progress = instance_.program->advance_prefill(*request->sequence,
                                                           &program_call.failed_timing(), provider);
        program_call.finish(progress.timing);
        const std::uint32_t processed_tokens = progress.processed_prompt_tokens;
        if (!request->first_output_timing) {
            record_execution_work(request->prefill_work, progress.timing);
        }
        resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
        const double prefill_seconds =
            std::chrono::duration<double>(Clock::now() - prefill_started).count();
        if (processed_tokens != 0 && prefill_seconds > 0.0) {
            models::text_arch::execution::policy_controller().observe_prefill_separate_pass(
                processed_tokens, prefill_seconds);
        }
        publish_runtime_stats();
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            request->base_plan.emplace(instance_.program->plan_request(std::move(request->prompt),
                                                                       request->options.execution));
            const auto& summary = request->base_plan->summary();
            request->budget.emplace(summary.effective_output_tokens,
                                    summary.effective_limit_reason);
            request->generated.reserve(summary.effective_output_tokens);
        }
    }

    // 13.5: the state the dispatch reads. Merging and "hold admission first" are one decision now -
    // a merged pass needs the lanes bound before it can carry them - with the env switches kept as
    // explicit overrides for an A/B arm.
    [[nodiscard]] bool prefill_merge_active() const noexcept {
        return prefill_merge_enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool prefill_hold_active() const noexcept {
        return prefill_admit_first_.load(std::memory_order_acquire) || prefill_merge_active();
    }

    // The bus's accepted executor for "prefill_merge". Refused when the state is pinned by the
    // environment: a run that says "merge off" is an A/B arm, and the controller must not merge into
    // it halfway through.
    bool apply_prefill_merge(double value) {
        if (prefill_merge_pinned_) { return false; }
        const bool enabled = value > 0.5;
        const bool previous = prefill_merge_enabled_.exchange(enabled, std::memory_order_acq_rel);
        if (previous != enabled) {
            std::fprintf(stderr, "[ctl] engine prefill merge: %s (controller)\n",
                         enabled ? "on" : "off");
            std::fflush(stderr);
        }
        return true;
    }

    // task-52: measured wall times for the dynamic P0-7 turn quota. A decode round's wall is the
    // cost of one extra decode turn; a single-lane prefill turn's wall is the time that quota is
    // sharing. Merged turns only clear the single-lane flag (they keep the mode's base quota).
    void observe_decode_round_wall(double seconds) {
        if (!(seconds > 0.0) || !std::isfinite(seconds)) { return; }
        decode_round_seconds_ =
            decode_round_seconds_ <= 0.0
                ? seconds
                : decode_round_seconds_ + (seconds - decode_round_seconds_) * 0.25;
    }

    void observe_prefill_turn_wall(double seconds, bool merged) {
        if (!(seconds > 0.0) || !std::isfinite(seconds)) { return; }
        last_prefill_turn_single_lane_ = !merged;
        if (!merged) {
            single_lane_prefill_turn_seconds_ =
                single_lane_prefill_turn_seconds_ <= 0.0
                    ? seconds
                    : single_lane_prefill_turn_seconds_ +
                          (seconds - single_lane_prefill_turn_seconds_) * 0.25;
        }
        // Latch the time-share target once per executed turn, not on every pass: the decode
        // round EWMA changes every pass and a per-pass ceil() would jitter the quota. Base 2 is
        // just the helper's "dynamic enabled" mode; the gate applies max(mode base, latch).
        prefill_decode_turns_latched_ =
            models::text_arch::execution::effective_decode_turns_per_prefill(
                2U, single_lane_prefill_turn_seconds_, decode_round_seconds_,
                last_prefill_turn_single_lane_, prefill_decode_time_share_);
    }

    // v8 9.3: the lane limit in force - the controller may hold it below the configured maximum.
    [[nodiscard]] std::uint32_t effective_concurrency() const noexcept {
        const std::uint32_t active = active_concurrency_.load(std::memory_order_acquire);
        return active < max_concurrency_ ? active : max_concurrency_;
    }

    // The bus's accepted executor for "concurrency" (v8 12.2). The bounds are the configured
    // maximum: the engine never admits beyond what its buffers were sized for, and never below
    // one lane. The step from one value to the next costs nothing - it takes effect at the next
    // admission decision, so cost_ms=0 in the spec.
    bool apply_active_concurrency(double value) {
        const auto lanes = static_cast<std::uint32_t>(value);
        if (lanes < 1U || lanes > max_concurrency_) {
            std::fprintf(stderr, "[ctl] engine concurrency refused: %u outside [1,%u]\n", lanes,
                         max_concurrency_);
            std::fflush(stderr);
            return false;
        }
        const std::uint32_t previous =
            active_concurrency_.exchange(lanes, std::memory_order_acq_rel);
        if (previous != lanes) {
            std::fprintf(stderr, "[ctl] engine concurrency: %u -> %u (controller)\n", previous,
                         lanes);
            std::fflush(stderr);
        }
        return true;
    }

    [[nodiscard]] std::optional<std::uint32_t> free_lane() const noexcept {
        // v8 9.3: admission is bounded by the ACTIVE limit - the controller may have serialized
        // serving. Lanes above the limit stay allocated (in-flight requests there keep draining
        // to completion; the round/prefill membership still scans every configured lane), but no
        // new request is admitted into one.
        const std::uint32_t limit = effective_concurrency();
        for (std::uint32_t lane = 0; lane < limit; ++lane) {
            if (!slots_[lane] && (!materializing_ || materializing_->destination.value != lane)) {
                return lane;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] bool resident_empty() const noexcept {
        return !materializing_ &&
               std::all_of(slots_.begin(), slots_.end(), [](const auto& p) { return !p; });
    }

    // 13.5 (step 5): the live counterpart of the idle the worker itself waits for. The
    // published RuntimeStats gauges are a boundary-consistent snapshot, and a long merged
    // prefill does not publish while it runs, so a caller can read all nine gauges as zero
    // with a four-way batch in flight - the double read in Engine::resize_* then sailed
    // straight through and the KV shrink ran concurrently with the decode it should have
    // refused (measured on the e2 artifact: the in-flight batch diverged after the resize).
    // The worker holds execution_mutex_ for the whole of an execution round and drops it to
    // idle on the condition variable, so the lock itself answers the question: when the
    // try-lock fails the worker is inside a round and the caller is refused NOW instead of
    // parking behind a multi-second prefill. When it succeeds, the queue state is read under
    // both locks in the worker's own order.
public:
    // v8 12.5 step 4 + 13.5-5: THE idle contract for a reallocation, in ONE place, for both the
    // expert pool and the KV pages. Engine::resize_expert_pool / resize_kv_pages forward external
    // callers here, and the worker's own scheduling point (apply_pending_pool_resize) walks the
    // SAME code, so there is no second, weaker copy to drift. resize_mutex_ serializes the entry
    // points.
    //
    // The window itself (open #1, measured on the e2 artifact 2026-11-05 as one refusal and one
    // penetration in the same run): the two-read form only *observed* idleness, it never held it.
    // Executing between the check and the mutation needs execution_mutex_ - the worker's round
    // takes it - so a submission arriving in that gap could be admitted and start binding while
    // the pool was being rebuilt. The contract is now: try the round lock (refuse immediately if a
    // round is running, never park behind a multi-second prefill), and on success HOLD it across
    // the verdict, the device synchronize and the mutation. With it held the worker cannot start a
    // round, so nothing can be admitted or bound; the only thing that can still change is the
    // request-lifecycle counter (a submission), which the second read refuses. Idle observation and
    // idle preservation are the same lock.
    struct IdleVerdict {
        bool idle = false;
        std::string why;
    };

    // Requires BOTH execution_mutex_ and queue_mutex_ to be held by the caller (see above); reads
    // the queue side and the request-lifecycle counter, which is what makes "a request that exists
    // at all" answer busy. The resize entries hold the queue lock from the verdict through the
    // mutation, so no submission can increment outstanding_ inside the window the verdict clears.
    [[nodiscard]] IdleVerdict idle_state_held() const {
        IdleVerdict verdict;
        const bool holding_decision =
            admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        verdict.idle = outstanding_ == 0 && pending_.empty() && resident_empty() &&
                       paused_.empty() && !holding_decision;
        if (!verdict.idle) {
            verdict.why = std::string("request lifecycle: outstanding=") +
                          std::to_string(outstanding_) + " queued=" +
                          std::to_string(pending_.size()) +
                          " resident=" + (resident_empty() ? "0" : "1") +
                          " paused=" + std::to_string(paused_.size()) +
                          " decision=" + (holding_decision ? "1" : "0");
        }
        return verdict;
    }

    // task-39 manual-target state image seam: resize the opt-in slot-major state image tail through
    // the same idle contract (no request live, device synchronized, graphs released/recaptured).
    // task-62/66: the dynamic idle-shrink caller asks for tail-reference cleanup first. Only fully idle
    // checkpoint objects are touched: host-backed checkpoint Device replicas are dropped while
    // their Host replica stays authoritative; if tail slots are still occupied, retained context
    // checkpoint handles are released (same idle-only action as the WDDM retained-context drop).
    // Active/resident lanes and pinned transfers are forbidden by the idle verdict and are never
    // touched.
    [[nodiscard]] bool resize_state_image_slots_checked(
        std::uint32_t target_base_slots, bool release_tail_references = false) {
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            throw std::logic_error("state image slot resize requires an idle engine");
        }
        IdleVerdict verdict;
        {
            std::unique_lock queue(queue_mutex_);
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("state image slots", "refused", verdict.why);
                throw std::logic_error("state image slot resize requires an idle engine");
            }
            device_.synchronize();
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("state image slots", "refused",
                                   "lost its idle window to a submission: " + verdict.why);
                throw std::logic_error("state image slot resize lost its idle window");
            }
            if (!instance_.program) {
                throw std::logic_error("state image slot resize requires a program");
            }
            if (release_tail_references &&
                instance_.program->state_image_active_base_slots() > target_base_slots) {
                for (int attempt = 0; attempt < 3; ++attempt) {
                    const bool shrinkable =
                        instance_.program->state_image_slots_shrinkable(target_base_slots);
                    const auto step =
                        models::text_arch::execution::state_ec_tail_cleanup_step(
                            shrinkable,
                            instance_.program
                                ->state_image_droppable_checkpoint_device_replicas(),
                            resources_.has_retained_checkpoints());
                    if (step ==
                        models::text_arch::execution::StateEcTailCleanupStep::
                            DropHostBackedDeviceReplicas) {
                        const std::uint32_t dropped =
                            instance_.program->drop_checkpoint_state_image_device_replicas(
                                std::numeric_limits<std::uint32_t>::max());
                        if (dropped != 0) {
                            std::fprintf(stderr,
                                         "[state-slot-major] idle shrink cleanup: released %u "
                                         "checkpoint device StateImage replica(s); Host replicas "
                                         "retained\n",
                                         dropped);
                            std::fflush(stderr);
                        }
                        continue;
                    }
                    if (step == models::text_arch::execution::StateEcTailCleanupStep::
                                    ReleaseRetainedContextHandles) {
                        // Idle-only equivalent of the WDDM retained-context drop: no live
                        // request or active lane exists under this idle verdict.
                        resources_.release_all(*instance_.program);
                        std::fprintf(stderr,
                                     "[state-slot-major] idle shrink cleanup: no droppable "
                                     "host-backed checkpoint device replica; released retained "
                                     "context checkpoint handles to free the tail (idle; active "
                                     "lanes untouched; prefix cache may be dropped)\n");
                        std::fflush(stderr);
                        continue;
                    }
                    break; // None (shrinkable) or Blocked (no cleanup left)
                }
                if (!instance_.program->state_image_slots_shrinkable(target_base_slots)) {
                    throw std::logic_error(
                        "state image store tail slots are not all free/pin-free after idle "
                        "tail-reference cleanup");
                }
            }
            log_resize_verdict("state image slots", "accepted", verdict.why);
            const bool index_rows_change =
                instance_.program->qsa_index_rows_would_change_for_lanes(target_base_slots);
            if (index_rows_change) {
                // R4b: a compact-index bucket crossing is a QSA geometry epoch change. Retained
                // checkpoints/prefix entries from the old bucket must not be reused.
                resources_.release_retained_cache_for_geometry(*instance_.program);
                std::fprintf(stderr,
                             "[state-slot-major] idle state resize: QSA compact index geometry "
                             "epoch change target_lanes=%u; retained checkpoint/prefix cache "
                             "entries invalidated\n",
                             target_base_slots);
                std::fflush(stderr);
            }
            if (!instance_.program->release_decode_graphs_for_memory()) {
                throw std::runtime_error(
                    "decode graph release failed; refusing state image slot resize");
            }
            models::text_arch::execution::discard_layer_graph_captures();
            bool resized = false;
            try {
                resized = instance_.program->resize_state_image_slots(target_base_slots);
            } catch (...) {
                // R4b: the StateImage resize now also owns the streamed-QSA compact index rows.
                // If either step fails (after Program's own StateImage rollback), rebuild the
                // released graphs under the unchanged geometry or hand the retry to the idle
                // deferred-recapture path; never leave the engine silently eager forever.
                const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
                note_recapture_pending_if_released(graphed);
                throw;
            }
            if (resized) {
                const bool graphed =
                    instance_.program->recapture_decode_graphs_for_memory();
                note_recapture_pending_if_released(graphed);
                // task-90: the StateImage shrink/grow changed device occupancy (144 MiB per base
                // slot); publish the post-recapture control free to the slow dial immediately.
                refresh_device_free_sample_after_resize();
            } else {
                const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
                note_recapture_pending_if_released(graphed);
            }
            return resized;
        }
    }

    // task-18: runtime QSA host-tier resize through the same idle contract as the expert pool.
    // Releasing the whole-step graphs is not optional: they baked window_device_base(),
    // device_slot_table() and the device state's slots()/n_slots, all of which move when the
    // pinned window is rebuilt or the device slot pool is reallocated. The release happens
    // before the rebuild and the recapture after it, still inside the idle window. Eager scenes
    // (no whole-step graphs) simply keep decoding eagerly.
    [[nodiscard]] models::text_arch::QsaStreamResizeReport resize_qsa_stream_capacity_checked(
        std::int32_t target_slots, std::uint64_t target_window_blocks,
        bool drop_retained_context, std::uint32_t target_active_lanes = 0) {
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            log_resize_verdict("qsa host tier", "refused", "an execution round holds the engine");
            throw std::logic_error("qsa host tier resize requires an idle engine");
        }
        IdleVerdict verdict;
        {
            std::unique_lock queue(queue_mutex_);
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("qsa host tier", "refused", verdict.why);
                throw std::logic_error("qsa host tier resize requires an idle engine");
            }
            device_.synchronize();
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("qsa host tier", "refused",
                                   "lost its idle window to a submission: " + verdict.why);
                throw std::logic_error("qsa host tier resize lost its idle window");
            }
            if (!instance_.program) {
                throw std::logic_error("qsa host tier resize requires a program");
            }
            log_resize_verdict("qsa host tier", "accepted", verdict.why);
            if (outstanding_.load(std::memory_order_acquire) != 0) {
                resize_accepted_inflight_.fetch_add(1, std::memory_order_relaxed);
            }
            const auto current_qsa = instance_.program->qsa_stream_capacity();
            // R4b: compact index rows follow the current active StateImage base lanes (the same
            // source the state-profile target uses). A caller that computed the target from a
            // specific lane count passes it explicitly; otherwise the live lane count is used.
            const std::uint32_t effective_active_lanes =
                target_active_lanes != 0
                    ? target_active_lanes
                    : instance_.program->state_image_active_base_slots();
            std::uint64_t target_index_rows = current_qsa.index_rows_after;
            if (current_qsa.index_loop_passes != 0 && current_qsa.index_max_concurrency != 0 &&
                effective_active_lanes != 0) {
                const std::uint64_t lanes = ops::detail::qsa::qsa_index_bucket_lanes(
                    std::min(effective_active_lanes, current_qsa.index_max_concurrency),
                    current_qsa.index_max_concurrency);
                target_index_rows =
                    static_cast<std::uint64_t>(current_qsa.index_loop_passes) * lanes;
            }
            const std::uint64_t clamped_window =
                current_qsa.n_blocks != 0
                    ? std::min<std::uint64_t>(target_window_blocks, current_qsa.n_blocks)
                    : target_window_blocks;
            const bool qsa_geometry_change =
                current_qsa.enabled &&
                ninfer::qsa_geometry_changed(
                    current_qsa.slots_after, current_qsa.window_blocks_after_min,
                    current_qsa.window_blocks_after_max, target_slots, clamped_window,
                    current_qsa.index_rows_after, target_index_rows);
            if (drop_retained_context || qsa_geometry_change) {
                // A prefix captured under the old graph execution must not be resumed by the
                // eager path after this transition; dropping it mirrors the expert-pool shrink.
                // task-92/R3: ANY actual QSA slots/window change (state-profile grow/restore,
                // WDDM pressure/recovery, mode-change window cap) invalidates the retained
                // checkpoint geometry epoch, so release retained context/prefix/checkpoints even
                // when the caller passed drop_retained_context=false. LMCache external records
                // remain compatible because their host-authoritative row blocks are restored into
                // the newly bound row with a cold device map (binding.cpp single-row reset).
                resources_.release_all(*instance_.program);
                if (qsa_geometry_change) {
                    std::fprintf(stderr,
                                 "[wddm-governor] retained context/prefix cache released at idle "
                                 "before QSA geometry change (slots %d -> %d, window %llu -> %llu, "
                                 "index_rows %llu -> %llu; "
                                 "retained checkpoint epoch invalidated, LMCache row records remain "
                                 "restorable)\n",
                                 current_qsa.slots_after, target_slots,
                                 static_cast<unsigned long long>(
                                     current_qsa.window_blocks_after_min),
                                 static_cast<unsigned long long>(clamped_window),
                                 static_cast<unsigned long long>(current_qsa.index_rows_after),
                                 static_cast<unsigned long long>(target_index_rows));
                } else {
                    std::fprintf(stderr,
                                 "[wddm-governor] retained context/prefix cache released at idle "
                                 "before QSA host-tier resize\n");
                }
                std::fflush(stderr);
            }
            // Same capture-slot precondition as the hot-set idle transition: the recapture
            // below records through a dry run that reserves a Device StateImage slot. Retained
            // checkpoints survive the non-geometry branch, so open a slot before releasing the
            // graphs or the dry run can fail with std::bad_alloc and leave the engine eager.
            if (instance_.program->decode_graphs_enabled() &&
                instance_.program->state_image_elastic_enabled() &&
                !instance_.program->state_image_recapture_slot_available()) {
                (void)release_state_image_capture_slot_locked("QSA host-tier resize");
            }
            if (!instance_.program->release_decode_graphs_for_memory()) {
                throw std::runtime_error(
                    "decode graph release failed; refusing QSA host-tier resize (graphs may "
                    "still reference the old window/slots)");
            }
            models::text_arch::execution::discard_layer_graph_captures();
            models::text_arch::QsaStreamResizeReport report;
            try {
                report =
                    instance_.program->resize_qsa_stream_capacity(target_slots, target_window_blocks,
                                                                  effective_active_lanes);
            } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                // task-57: the sparse SSD backing refused the growth the window rebuild needed.
                // KvStreamHostTier::resize_window reserves every evicted block before mutating its
                // live window, and QsaStreamRuntime::resize_capacity rolls the already-resized
                // layers back, so the old window/mappings and slot count are still in place.
                // Rebuild the graphs released above under that old geometry and report the refusal
                // to the caller (unchanged geometry + refused_ssd); never let it reach the
                // worker's fail-all catch.
                const auto plan = qsa_resize_ssd::refusal_recovery_plan();
                ++qsa_resize_ssd_refusals_;
                std::fprintf(stderr,
                             "[qsa-tier] resize refused: sparse SSD backing growth refused (%s); "
                             "keeping previous QSA geometry slots=%d window=%llu-%llu "
                             "(target slots=%d window=%llu)\n",
                             refusal.what(), current_qsa.slots_after,
                             static_cast<unsigned long long>(current_qsa.window_blocks_after_min),
                             static_cast<unsigned long long>(current_qsa.window_blocks_after_max),
                             target_slots, static_cast<unsigned long long>(target_window_blocks));
                std::fflush(stderr);
                if (plan.recapture_decode_graphs) {
                    const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
                    if (plan.note_recapture_pending_if_released) {
                        note_recapture_pending_if_released(graphed);
                    }
                }
                if (plan.refresh_device_free_sample) { refresh_device_free_sample_after_resize(); }
                report = qsa_resize_ssd::refused_report(instance_.program->qsa_stream_capacity());
                if (plan.escalate_to_fail_all) {
                    throw std::logic_error("idle QSA resize refusal escalated to fail-all");
                }
                return report;
            }
            if (report.enabled) {
                // The runtime's last applied geometry is the settled baseline: a later mode
                // change or pressure target starts from what is actually allocated, not from a
                // construction value that an alias/state-slot trade has already spent.
                qsa_baseline_slots_ = report.slots_after;
                qsa_baseline_window_blocks_ = report.window_blocks_after_min;
                // Rebuild the whole-step families under the new QSA window/slot pointers. The
                // recapture also rebuilds the permanent host-leg partition before recording; the
                // captured bodies still name the released QSA state, so never reuse them.
                const bool graphed =
                    instance_.program->recapture_decode_graphs_for_memory();
                note_recapture_pending_if_released(graphed);
                // task-90: QSA slots/window resize changed the device footprint; refresh the
                // worker/governor and policy-controller free samples after the recapture so the
                // next slow-dial plan (worker loop or host split path) never uses pre-resize free.
                refresh_device_free_sample_after_resize();
            }
            return report;
        }
    }

    // task-18: the pressure/mode owner parks one absolute QSA target; the worker's idle
    // scheduling point applies it through resize_qsa_stream_capacity_checked(). The baseline is
    // the capacity the construction policy actually allocated. Under WDDM pressure both the
    // pinned window and the device slot pool step to half of that baseline (floored at the table
    // row count); pressure release restores the baseline. The window target is additionally
    // clamped to qsa_host_tier_window_cap(current mode, n_blocks) so a live mode change to a
    // narrower policy takes effect without hardcoding a window literal here.
    // task-18: the WDDM pressure slot target. The generic rule is half the construction
    // baseline; a controller profile that explicitly owns a stable qsa_stream_slots value uses
    // it as the floor. The unified q4native recipe leaves QSA stream slots auto (field 0), so
    // the generic half-of-baseline target applies without a fixed recipe floor. No window/slot
    // literal lives here: both inputs are the observed baseline/rows and the mode policy table.
    [[nodiscard]] std::int32_t qsa_pressure_slots_target_for(std::int32_t baseline,
                                                             std::uint64_t rows) const noexcept {
        std::int32_t target = ninfer::qsa_stream_pressure_slots_target(baseline, rows);
        if (ninfer::controller_recipe_startup().applied) {
            const auto startup = ninfer::controller_recipe_startup();
            const auto stable_profile = ninfer::controller_recipe_profile_for(
                startup.variant, ninfer::ControllerMode::Stable, startup.concurrency);
            if (stable_profile.supported && stable_profile.qsa_stream_slots > 0) {
                target = std::max<std::int32_t>(
                    target, static_cast<std::int32_t>(stable_profile.qsa_stream_slots));
            }
        }
        return target > baseline ? baseline : target;
    }

    // Operator-facing parked QSA target (Engine::park_qsa_stream_resize). The controller no longer
    // calls this: non-pressure QSA trading was removed 2026-12-26. Returns true when the worker
    // will apply the clamped absolute target at its next idle window.
    [[nodiscard]] bool park_qsa_resize(std::int32_t target_slots,
                                       std::uint64_t target_window_blocks) noexcept {
        if (instance_.program == nullptr) return false;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled) return false;
        if (target_slots == 0) target_slots = capacity.slots_after;
        if (target_window_blocks == 0) target_window_blocks = capacity.window_blocks_after_min;
        if (target_slots <= 0 || target_window_blocks == 0) return false;
        if (static_cast<std::uint64_t>(target_slots) > capacity.n_blocks) return false;
        if (target_window_blocks > capacity.n_blocks) target_window_blocks = capacity.n_blocks;
        const std::uint64_t packed =
            (target_window_blocks << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(target_slots));
        if (capacity.slots_after == target_slots &&
            capacity.window_blocks_after_min == target_window_blocks &&
            capacity.window_blocks_after_max == target_window_blocks) {
            return true;
        }
        pending_qsa_resize_.store(packed, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        return true;
    }

    void request_qsa_pressure_resize(bool pressure) {
        if (!qsa_resize_available_ || instance_.program == nullptr) return;
        const std::uint64_t now = monotonic_ms();
        if (now < qsa_resize_backoff_until_ms_) return;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled) return;
        // task-87/88: the window ceiling is the operator's requested policy mode, not the
        // effective WDDM overlay (which forces Stable on non-loop runtimes and would clamp a
        // state-profile 131072 window to 32768 on every pressure step). The shared helper also
        // accounts for the effective rows of a 1..2-lane state-profile baseline, so a device-free
        // WDDM cycle never rebuilds the pinned window.
        const auto mode = requested_mode_;
        const std::uint64_t mode_cap = state_profile_qsa_window_cap(mode);
        // The pre-pressure baseline (saved at governor entry) is the restore target; without one
        // this is the settled runtime geometry. A live mode change may only narrow the saved
        // window baseline, never widen it.
        bool saved_baseline = false;
        if (wddm_recovery_.has_baseline()) {
            const auto& saved = wddm_recovery_.baseline();
            saved_baseline = saved.qsa_enabled && saved.qsa_slots > 0 &&
                             saved.qsa_window_blocks > 0;
        }
        if (saved_baseline && !pressure) {
            wddm_recovery_.clamp_qsa_window(mode_cap);
        }
        const std::uint64_t baseline_window = saved_baseline
                                                  ? wddm_recovery_.baseline().qsa_window_blocks
                                                  : qsa_baseline_window_blocks_;
        const std::int32_t baseline_slots =
            saved_baseline ? wddm_recovery_.baseline().qsa_slots : qsa_baseline_slots_;
        // The QSA window is pinned host memory and does not enter cudaMemGetInfo: a device-free
        // WDDM band must not shrink it (the old half-window step freed no device bytes and lost
        // the direct branch for 8k-16k prefixes). Only the mode cap / a saved mode change can
        // narrow the window target.
        std::uint64_t target_window = std::min<std::uint64_t>(baseline_window, mode_cap);
        std::int32_t target_slots = baseline_slots;
        if (pressure) {
            // Device slot relief is derived from the construction capacity target (recipe stable
            // floor included), never by halving an already-traded observed baseline again:
            // observed 28332 against construction 49152 gives 24576 (not 14166, which would halve
            // the prefill resolver group 32->16). An observed geometry already below the target
            // is never shrunk further by this pressure step.
            // task-87/88: also honor the observed-residency target. A state-profile baseline
            // (32768 against construction 16384) has an observed target of 16384, so pressure
            // lands at the C8-construction target instead of over-shrinking to 8192.
            const std::int32_t construction_target =
                qsa_pressure_slots_target_for(qsa_construction_slots_, capacity.table_rows);
            const std::int32_t observed_target =
                qsa_pressure_slots_target_for(baseline_slots, capacity.table_rows);
            target_slots = wddm_pressure_qsa_slots_target_for(
                construction_target, observed_target, baseline_slots);
        }
        if (target_window == 0 || target_slots <= 0) return;
        if (capacity.slots_after == target_slots &&
            capacity.window_blocks_after_min == target_window &&
            capacity.window_blocks_after_max == target_window) {
            return; // already there; leave any stale parked value alone
        }
        const std::uint64_t packed =
            (target_window << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(target_slots));
        if (pending_qsa_resize_.load(std::memory_order_acquire) == packed) return;
        pending_qsa_resize_.store(packed, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
    }

    void apply_pending_qsa_resize() {
        const std::uint64_t parked = pending_qsa_resize_.exchange(0, std::memory_order_acq_rel);
        if (parked == 0 || instance_.program == nullptr) return;
        const auto target_window = static_cast<std::uint64_t>(parked >> 32);
        const auto target_slots = static_cast<std::int32_t>(parked & 0xffffffffULL);
        if (target_window == 0 || target_slots <= 0) return;
        try {
            const auto report = resize_qsa_stream_capacity_checked(
                target_slots, target_window, /*drop_retained_context=*/wddm_governor_active_);
            if (!report.enabled) return;
            if (report.refused_ssd) {
                // task-57: sparse SSD backing refused the resize growth; old geometry kept.
                qsa_resize_backoff_until_ms_ =
                    qsa_resize_ssd::refusal_backoff_until_ms(monotonic_ms(), wddm_sample_ms_);
                std::fprintf(stderr,
                             "[ctl] qsa host tier resize deferred/refused: sparse SSD backing "
                             "refused growth (target slots=%d window=%llu; keeping slots=%d "
                             "window=%llu; retry after backoff while pressure persists)\n",
                             target_slots, static_cast<unsigned long long>(target_window),
                             report.slots_after,
                             static_cast<unsigned long long>(report.window_blocks_after_min));
                std::fflush(stderr);
                return;
            }
            qsa_resize_backoff_until_ms_ = 0;
            std::size_t qsa_free_bytes = 0, qsa_total_bytes = 0;
            if (cudaMemGetInfo(&qsa_free_bytes, &qsa_total_bytes) == cudaSuccess) {
                wddm_free_mib_ = static_cast<double>(qsa_free_bytes) / 1048576.0;
                // task-90: keep the policy controller's free signal in step with the post-resize
                // sample (state-profile apply and WDDM pressure/recovery all go through here or
                // resize_qsa_stream_capacity_checked's own refresh).
                models::text_arch::execution::policy_controller().note_resize_device_free_mib(
                    wddm_free_mib_);
            }
            std::fprintf(stderr,
                         "[ctl] qsa host tier slots %d -> %d, window %llu -> %llu, "
                         "index_rows %llu -> %llu, "
                         "slot_bytes %llu -> %llu (controller pressure/mode dial, idle window; "
                         "free=%.1f MiB)\n",
                         report.slots_before, report.slots_after,
                         static_cast<unsigned long long>(report.window_blocks_before_min),
                         static_cast<unsigned long long>(report.window_blocks_after_min),
                         static_cast<unsigned long long>(report.index_rows_before),
                         static_cast<unsigned long long>(report.index_rows_after),
                         static_cast<unsigned long long>(report.slot_bytes_before),
                         static_cast<unsigned long long>(report.slot_bytes_after), wddm_free_mib_);
            std::fflush(stderr);
        } catch (const std::exception& error) {
            qsa_resize_backoff_until_ms_ =
                qsa_resize_ssd::refusal_backoff_until_ms(monotonic_ms(), wddm_sample_ms_);
            std::fprintf(stderr,
                         "[ctl] qsa host tier resize deferred/refused: %s (target slots=%d "
                         "window=%llu; retry after backoff while pressure persists)\n",
                         error.what(), target_slots,
                         static_cast<unsigned long long>(target_window));
            std::fflush(stderr);
        }
    }

    // task-87: state-residency-driven QSA profile. Auto/Performance default on: state1/2 use the
    // C1/C2-equivalent QSA profile (32768 slots, 131072-block window for the effective 2..4-row
    // table); state>=3 restores the construction profile (C4/C8 16384/32768, QSA16K C4 knee).
    // Stable is conservative by default (no live resize); NINFER_STATE_PROFILE_QSA=0 opts out for
    // every mode and =1 forces the profile on for A/B (including Stable). The resize runs through
    // the existing idle QSA executor (graph release/recapture); WDDM pressure/recovery suspends it,
    // and the worker thread only ever mutates cache geometry (no state lane moves, no EC trade).
    [[nodiscard]] int state_profile_qsa_env_override() const noexcept {
        return ninfer::qsa_state_profile_env_override();
    }

    [[nodiscard]] bool state_profile_qsa_enabled_for(ninfer::ControllerMode mode) const noexcept {
        return ninfer::qsa_state_profile_mode_enabled(mode, state_profile_qsa_env_override());
    }

    [[nodiscard]] std::uint64_t state_profile_qsa_env_u64(const char* name,
                                                         std::uint64_t fallback) const noexcept {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') return fallback;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        if (end == value || *end != '\0') return fallback;
        return static_cast<std::uint64_t>(parsed);
    }

    // task-76: VRAM that must remain free after a small-state QSA grow so the prefill host
    // staging fast path keeps working. `prefill_host_stage_ensure()` in expert_stream.cpp only
    // allocates the staging arena when free >= capacity + reserve (defaults: reserve 978 MiB via
    // NINFER_PREFILL_HOST_STAGE_RESERVE_MIB, staging budget cap 384 MiB via
    // NINFER_PREFILL_HOST_STAGE_BUDGET_MIB), and the first cold prefill chunk's workspace takes
    // ~270-320 MiB out of idle free before that check. The grow preflight below used to reserve
    // only wddm_low + 100 MiB (~950 MiB): a 16384->32768 slot grow then settled at ~1219 MiB
    // idle, the first post-idle prefill checked at ~771 MiB against 208 + 978 = 1186 MiB, and the
    // budget denial is sticky (arena.refused) -> host-alias prefill 2.3k vs 3.68k tok/s for the
    // rest of the process. Keep the larger of the WDDM floor and this staging contract.
    [[nodiscard]] std::uint64_t state_profile_qsa_prefill_keep_mib() const noexcept {
        const char* stage = std::getenv("NINFER_PREFILL_HOST_STAGE");
        if (stage == nullptr || *stage == '\0' || std::strcmp(stage, "0") == 0) return 0;
        const auto obs = ninfer::prefill_stage_observation();
        // task-84: env-gated staging-guard policy (see prefill_staging_policy.h):
        //   unset/auto -> default (Full until lead selects from GPU A/B)
        //   0/off      -> option a: no staging keep; device reserve = wddm_low+100 = 950 MiB
        //   granted/b  -> option b: keep only until the granted arena covers the worst-case
        //                 layer need (cover default 208 MiB via
        //                 NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB)
        const auto guard_mode = ninfer::prefill_staging::parse_state_profile_staging_guard(
            std::getenv("NINFER_STATE_PROFILE_QSA_STAGING_GUARD"));
        const std::uint64_t observed =
            std::max<std::uint64_t>(obs.arena_bytes, obs.peak_arena_bytes) >> 20;
        const std::uint64_t cover_mib = state_profile_qsa_env_u64(
            "NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB", 208U);
        const bool arena_covers = ninfer::prefill_staging::state_profile_staging_arena_covers(
            observed, cover_mib, obs.status == "refused");
        if (!ninfer::prefill_staging::state_profile_staging_keep_applies(guard_mode, arena_covers)) {
            return 0;
        }
        std::uint64_t reserve = obs.reserve_mib;
        std::uint64_t budget = obs.budget_bytes >> 20;
        if (reserve == 0) {
            reserve = state_profile_qsa_env_u64("NINFER_PREFILL_HOST_STAGE_RESERVE_MIB", 978U);
        }
        if (budget == 0) {
            budget = state_profile_qsa_env_u64("NINFER_PREFILL_HOST_STAGE_BUDGET_MIB", 384U);
        }
        // task-83: charge the arena actually granted (observed bytes; 232 MiB with the round-10
        // slack) instead of the full 384 MiB process budget cap. The 1682-era formula
        // over-reserved 152 MiB and blocked the 4096->32768 small-state grow at free~2170
        // (need 595+8.5+1682 = 2285.5 MiB). With the granted arena keep = 978+232+320 = 1530:
        //   16384->32768 live: need 340+34+1530 = 1904 MiB > free 1373..1509 -> still defers;
        //   4096->32768 armA: need 595+8.5+1530 = 2133.5 MiB <= free~2170 -> growth allowed.
        // Before the first staging observation (or with an unbounded budget and no observation)
        // fall back to the budget cap / 384 MiB default, reproducing the conservative 1682.
        const std::uint64_t margin =
            state_profile_qsa_env_u64("NINFER_STATE_PROFILE_QSA_PREFILL_MARGIN_MIB", 320U);
        return ninfer::prefill_staging::prefill_keep_mib(reserve, observed, budget, margin);
    }

    // task-96: steady-free floor while the QSA small-state profile is active. Default 1400 MiB
    // (see controller_mode.h); NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0 opts out. Restored
    // to 0 on state>=3 restore, Stable/disabled or WDDM suspend by the sync guard below.
    // task-76: when prefill host staging is enabled and the operator did not pin the floor, the
    // default is raised to the staging contract above so EC headroom growth cannot consume the
    // free VRAM that keeps the staging arena working after a small-state grow.
    [[nodiscard]] double state_profile_qsa_headroom_floor_mib() const noexcept {
        const double configured = ninfer::qsa_state_profile_headroom_floor_mib();
        const char* explicit_floor = std::getenv("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB");
        if (explicit_floor != nullptr && *explicit_floor != '\0') return configured;
        const double keep = static_cast<double>(state_profile_qsa_prefill_keep_mib());
        return std::max(configured, keep);
    }

    [[nodiscard]] std::uint32_t state_profile_qsa_loop_capacity() const noexcept {
        const auto& adapter = ninfer::loop::loop_adapter();
        return adapter.loaded() && adapter.num_passes > 0
                   ? static_cast<std::uint32_t>(adapter.num_passes)
                   : 1U;
    }

    // task-87: shared window ceiling for WDDM pressure/release. A state-profile small-state
    // baseline is policy-valid at the effective-row geometry (131072), not at the raw C8 n_blocks
    // (which would cap to 32768 and bounce the window every WDDM cycle). When the state profile is
    // enabled for the policy mode and the current residency is 1..2, use the effective blocks.
    [[nodiscard]] std::uint64_t state_profile_qsa_window_cap(
        ninfer::ControllerMode policy_mode) const noexcept {
        if (instance_.program == nullptr) return 0;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled || capacity.table_rows == 0 || capacity.n_blocks == 0) return 0;
        std::uint64_t n_blocks = capacity.n_blocks;
        if (state_profile_qsa_enabled_for(policy_mode) && state_ec_dynamic_eligible_) {
            const std::uint32_t active = instance_.program->state_image_active_base_slots();
            if (active >= 1 && active <= 2) {
                const std::uint64_t blocks_per_row = capacity.n_blocks / capacity.table_rows;
                const std::uint32_t band_slots = active < 2 ? 2U : active;
                const std::uint64_t effective =
                    static_cast<std::uint64_t>(band_slots) *
                    state_profile_qsa_loop_capacity() * blocks_per_row;
                n_blocks = std::min<std::uint64_t>(capacity.n_blocks, effective);
            }
        }
        return ninfer::qsa_host_tier_window_cap(policy_mode, n_blocks);
    }

    [[nodiscard]] bool state_profile_qsa_targets(std::int32_t& target_slots,
                                                 std::uint64_t& target_window,
                                                 std::uint64_t* target_index_rows =
                                                     nullptr) const noexcept {
        if (instance_.program == nullptr) return false;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled || capacity.table_rows == 0 || capacity.n_blocks == 0) return false;
        const std::uint32_t active = instance_.program->state_image_active_base_slots();
        if (active == 0) return false; // no elastic state info -> keep the construction profile
        const std::uint64_t blocks_per_row = capacity.n_blocks / capacity.table_rows;
        const auto mode = models::text_arch::execution::policy_controller().mode;
        // task-102/R1: the construction band restores the canonical recipe/scene slots
        // (e.g. C8 near-vision 16384 even after a state=1 startup) and derives the window from
        // the CURRENT policy mode's cap, clamped to the table. Small band (1..2) keeps the
        // existing 32768/131072 ladder. If no canonical target is owned (non-q4native/gate off)
        // fall back to the actual construction slots so existing scenes are unchanged.
        const std::int32_t canonical_slots =
            qsa_restore_slots_ > 0 ? qsa_restore_slots_ : qsa_construction_slots_;
        const auto target = ninfer::qsa_state_profile_target_for_scene(
            mode, active, state_profile_qsa_loop_capacity(), blocks_per_row, capacity.n_blocks,
            canonical_slots);
        target_slots = target.slots;
        target_window = target.window_blocks;
        if (target_index_rows != nullptr) {
            // R4b: compact index rows for the target state lanes; full table when the compact path
            // is off (index_loop_passes == 0). Matches the runtime's passes * active formula.
            std::uint64_t rows = capacity.index_rows_after;
            if (capacity.index_loop_passes != 0 && capacity.index_max_concurrency != 0) {
                const std::uint64_t lanes = ops::detail::qsa::qsa_index_bucket_lanes(
                    std::min(active, capacity.index_max_concurrency),
                    capacity.index_max_concurrency);
                rows = static_cast<std::uint64_t>(capacity.index_loop_passes) * lanes;
            }
            *target_index_rows = rows;
        }
        return target_slots > 0 && target_window > 0;
    }

    [[nodiscard]] bool state_profile_qsa_capturing() const noexcept {
        const bool any_capture_decision =
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        return pool_graph_recapture::qsa_state_profile_capturing(
            pool_graph_recapture_pending_,
            vision_recapture_pending_.load(std::memory_order_acquire), any_capture_decision);
    }

    // task-87: the idle quiescent check. The caller may be outside the queue lock, so inspect the
    // queue-owned fields under it (the worker itself is the only writer of the other fields).
    [[nodiscard]] bool state_profile_qsa_engine_idle() {
        if (instance_.program == nullptr) return false;
        if (outstanding_.load(std::memory_order_acquire) != 0 ||
            instance_.program->has_context_transaction()) {
            return false;
        }
        std::lock_guard lock(queue_mutex_);
        return pending_.empty() && resident_empty() && paused_.empty() && !materializing_ &&
               !admission_decision_.has_value() && context_owner_ == nullptr &&
               !state_profile_qsa_capturing();
    }

    [[nodiscard]] bool state_profile_qsa_growth_required(
        const std::int32_t target_slots, const std::uint64_t target_window,
        const std::int32_t current_slots, const std::uint64_t current_window,
        const std::uint64_t target_index_rows = 0,
        const std::uint64_t current_index_rows = 0) const noexcept {
        return target_slots > current_slots || target_window > current_window ||
               target_index_rows > current_index_rows;
    }

    // task-87/88: free/host preflight, measured immediately before the idle-contract resize.
    // QsaStreamRuntime::resize_capacity swaps the device state one layer at a time, so the peak is
    // the net device delta plus one old layer (not the whole new slot pool). The device reserve is
    // wddm_low + margin (default 100 MiB; NINFER_STATE_PROFILE_QSA_DEVICE_MARGIN_MIB overrides);
    // window growth is pinned host and requires
    // available_physical >= window_delta + 1 GiB. Slot/window shrink/restore needs no headroom
    // preflight; an index shrink only needs the new layer's device bytes (the runtime allocates the
    // replacement layer before freeing the old one).
    // task-76: while prefill host staging is enabled the device reserve also covers the staging
    // contract (reserve + bounded arena + first-chunk workspace) so the grow cannot strand the
    // staging arena below its allocation threshold.
    void state_profile_qsa_headroom(const models::text_arch::QsaStreamResizeReport& capacity,
                                    std::int32_t target_slots, std::uint64_t target_window,
                                    std::uint64_t target_index_rows,
                                    bool& device_ok, bool& host_ok, double& free_mib_out,
                                    std::uint64_t& need_device_bytes,
                                    std::uint64_t& need_host_bytes) noexcept {
        device_ok = true;
        host_ok = true;
        free_mib_out = -1.0;
        need_device_bytes = 0;
        need_host_bytes = 0;
        const std::uint64_t unit = capacity.block_bytes * capacity.layers;
        if (unit == 0) return;
        const std::uint64_t current_slots = static_cast<std::uint64_t>(capacity.slots_after);
        const std::uint64_t current_window = capacity.window_blocks_after_min;
        const bool slots_growth = static_cast<std::uint64_t>(target_slots) > current_slots;
        const bool window_growth = target_window > current_window;
        const std::uint64_t current_index_rows = capacity.index_rows_after;
        const bool index_growth = target_index_rows > current_index_rows;
        const bool index_shrink =
            current_index_rows != 0 && target_index_rows != 0 &&
            target_index_rows < current_index_rows;
        const std::uint64_t target_index_host =
            ops::detail::qsa::qsa_index_scaled_bytes(capacity.index_host_bytes,
                                                     current_index_rows, target_index_rows);
        const bool index_host_growth = target_index_host > capacity.index_host_bytes;
        std::size_t free_bytes = 0, total_bytes = 0;
        const bool have_free = cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
        if (have_free) free_mib_out = static_cast<double>(free_bytes) / 1048576.0;
        if (slots_growth || index_growth) {
            const std::uint64_t margin_mib = state_profile_qsa_env_u64(
                "NINFER_STATE_PROFILE_QSA_DEVICE_MARGIN_MIB", 100U);
            const std::uint64_t wddm_floor_mib = static_cast<std::uint64_t>(
                std::max(0.0, wddm_low_mib_ + static_cast<double>(margin_mib)));
            const std::uint64_t keep_mib = std::max<std::uint64_t>(
                wddm_floor_mib, state_profile_qsa_prefill_keep_mib());
            // R4b: the two rebuilds run sequentially in one idle transaction. Slot growth already
            // carries the keep reserve; index growth adds its net delta plus the old layer (the
            // index resize peak). An index-only growth carries the same keep reserve.
            const std::uint64_t slot_need =
                slots_growth ? ninfer::prefill_staging::qsa_growth_need_device_bytes(
                                   current_slots, static_cast<std::uint64_t>(target_slots), unit,
                                   static_cast<std::uint64_t>(capacity.layers), keep_mib)
                             : 0;
            const std::uint64_t index_need =
                index_growth ? ops::detail::qsa::qsa_index_growth_need_device_bytes(
                                   capacity.index_device_bytes, current_index_rows,
                                   target_index_rows, capacity.layers)
                             : 0;
            need_device_bytes =
                slots_growth ? slot_need + index_need : index_need + keep_mib * 1024ULL * 1024ULL;
            device_ok = have_free && free_bytes >= need_device_bytes;
            if (!state_profile_qsa_guard_logged_) {
                state_profile_qsa_guard_logged_ = true;
                const auto obs = ninfer::prefill_stage_observation();
                const std::uint64_t observed =
                    std::max<std::uint64_t>(obs.arena_bytes, obs.peak_arena_bytes) >> 20;
                const std::uint64_t cover_mib = state_profile_qsa_env_u64(
                    "NINFER_STATE_PROFILE_QSA_STAGING_ARENA_COVER_MIB", 208U);
                const auto guard_mode = ninfer::prefill_staging::parse_state_profile_staging_guard(
                    std::getenv("NINFER_STATE_PROFILE_QSA_STAGING_GUARD"));
                const bool covers = ninfer::prefill_staging::state_profile_staging_arena_covers(
                    observed, cover_mib, obs.status == "refused");
                std::fprintf(stderr,
                             "[state-profile] QSA staging guard=%s arena=%llu MiB cover=%llu MiB "
                             "covers=%d staging_keep_mib=%llu effective_keep_mib=%llu "
                             "need_device=%llu\n",
                             ninfer::prefill_staging::state_profile_staging_guard_name(guard_mode),
                             static_cast<unsigned long long>(observed),
                             static_cast<unsigned long long>(cover_mib), covers ? 1 : 0,
                             static_cast<unsigned long long>(state_profile_qsa_prefill_keep_mib()),
                             static_cast<unsigned long long>(keep_mib),
                             static_cast<unsigned long long>(need_device_bytes));
                std::fflush(stderr);
            }
        } else if (index_shrink) {
            // The runtime allocates each new (smaller) layer before freeing the old one; require
            // room for one new layer (state8->4: 82.5 MiB, small band: ~20.6 MiB at C8 T=2).
            const std::uint64_t target_device = ops::detail::qsa::qsa_index_scaled_bytes(
                capacity.index_device_bytes, current_index_rows, target_index_rows);
            need_device_bytes =
                capacity.layers == 0 ? 0 : target_device / std::uint64_t(capacity.layers);
            device_ok = have_free && free_bytes >= need_device_bytes;
        }
        if (window_growth || index_host_growth) {
            const std::uint64_t window_delta =
                window_growth ? (target_window - current_window) * unit : 0ULL;
            const std::uint64_t index_host_delta =
                index_host_growth ? target_index_host - capacity.index_host_bytes : 0ULL;
            need_host_bytes = window_delta + index_host_delta + 1024ULL * 1024ULL * 1024ULL;
            const std::uint64_t available = available_physical_bytes();
            host_ok = available == UINT64_MAX || available >= need_host_bytes;
        }
    }

    void state_profile_qsa_log_defer(ninfer::QsaStateProfileDefer reason, std::uint32_t lanes,
                                     std::int32_t target_slots, std::uint64_t target_window,
                                     std::uint64_t target_index_rows) {
        const std::uint64_t now = monotonic_ms();
        if (reason == state_profile_qsa_last_defer_) {
            // task-83: RetryBackoff is logged once per backoff episode; the next actual retry
            // attempt switches the reason to DeviceHeadroom/HostHeadroom/... and logs again. With
            // the 5->10->20->40->60 s backoff this bounds idle logging to ~3 lines per backoff
            // interval instead of 3 lines every 5 s. Other reasons keep the 5 s throttle.
            if (reason == ninfer::QsaStateProfileDefer::RetryBackoff) { return; }
            if (now >= state_profile_qsa_last_defer_log_ms_ &&
                now - state_profile_qsa_last_defer_log_ms_ < 5000) {
                return;
            }
        }
        state_profile_qsa_last_defer_ = reason;
        state_profile_qsa_last_defer_log_ms_ = now;
        std::fprintf(stderr,
                     "[state-profile] QSA resize deferred: reason=%s state_lanes=%u band=%s "
                     "target(slots=%d window=%llu index_rows=%llu)\n",
                     ninfer::qsa_state_profile_defer_name(reason), lanes,
                     ninfer::qsa_state_profile_band_name(ninfer::qsa_state_profile_band(lanes)),
                     target_slots, static_cast<unsigned long long>(target_window),
                     static_cast<unsigned long long>(target_index_rows));
        std::fflush(stderr);
    }

    void state_profile_qsa_log_at_target(std::uint32_t lanes, std::int32_t target_slots,
                                         std::uint64_t target_window,
                                         std::uint64_t target_index_rows) {
        if (lanes == state_profile_qsa_last_logged_lanes_) return;
        state_profile_qsa_last_logged_lanes_ = lanes;
        const auto band = ninfer::qsa_state_profile_band(lanes);
        const char* note =
            band == ninfer::QsaStateProfileBand::Small
                ? "; small-state profile (C1/C2-equivalent target)"
                : "; construction profile (C4/C8 QSA16K knee)";
        std::fprintf(stderr,
                     "[state-profile] QSA state_lanes=%u band=%s: geometry already at target "
                     "slots=%d window=%llu index_rows=%llu (no resize needed%s)\n",
                     lanes, ninfer::qsa_state_profile_band_name(band), target_slots,
                     static_cast<unsigned long long>(target_window),
                     static_cast<unsigned long long>(target_index_rows), note);
        std::fflush(stderr);
    }

    [[nodiscard]] bool state_profile_qsa_settling(std::uint64_t now, bool growth) const noexcept {
        const std::uint64_t since_band =
            now > state_profile_qsa_band_since_ms_ ? now - state_profile_qsa_band_since_ms_ : 0;
        if (growth) {
            const std::uint64_t since_change =
                state_ec_last_state_change_ms_ == 0
                    ? (now > state_profile_qsa_start_ms_ ? now - state_profile_qsa_start_ms_ : 0)
                    : (now > state_ec_last_state_change_ms_
                           ? now - state_ec_last_state_change_ms_
                           : 0);
            if (since_band < state_profile_qsa_env_u64(
                                  "NINFER_STATE_PROFILE_QSA_SMALL_DWELL_MS", 30000U)) {
                return true;
            }
            if (since_change < state_profile_qsa_env_u64(
                                   "NINFER_STATE_PROFILE_QSA_STATE_QUIET_MS", 60000U)) {
                return true;
            }
            return false;
        }
        return since_band < state_profile_qsa_env_u64(
                                "NINFER_STATE_PROFILE_QSA_RESTORE_DWELL_MS", 5000U);
    }

    void request_state_profile_qsa_resize() {
        state_profile_qsa_hold_headroom_ = false;
        auto& controller = models::text_arch::execution::policy_controller();
        // task-90: sync the EC-headroom reservation (hold while a profile grow is pending, optional
        // floor while the large small-state profile is active) into the PolicyController's
        // pool_headroom_policy() choke point on every exit. That covers the host-split slow dial
        // (slow_pool_step, runs inside model execution) as well as the worker-loop headroom step
        // and the active parked-growth apply; the existing EC pool is never shrunk.
        struct HeadroomPolicySync {
            models::text_arch::execution::PolicyController& controller;
            bool hold = false;
            double floor_mib = 0.0;
            explicit HeadroomPolicySync(
                models::text_arch::execution::PolicyController& c) noexcept
                : controller(c) {}
            ~HeadroomPolicySync() noexcept {
                controller.set_pool_headroom_hold(hold);
                controller.set_pool_headroom_floor_mib(floor_mib);
            }
        } headroom_sync{controller};
        const auto mode = controller.mode;
        const bool enabled = state_profile_qsa_enabled_for(mode);
        const std::uint64_t now = monotonic_ms();
        const bool wddm_suspended = wddm_governor_active_ || wddm_recovery_.recovery_pending();
        if (wddm_suspended) {
            state_profile_qsa_pending_.store(false, std::memory_order_release);
            // Do not carry an EC-headroom hold reservation across a pressure/recovery episode;
            // the next eligible worker pass re-evaluates it from the recovered baseline.
            state_profile_qsa_hold_since_ms_ = 0;
        }
        if (state_profile_qsa_wddm_suspend_ && !wddm_suspended) {
            // task-88: after WDDM release/recovery completes wait a full cooldown before allowing
            // the profile to grow again; never apply a pre-pressure intent on the release tick.
            state_profile_qsa_headroom_refusals_ = 0;
            state_profile_qsa_dwell_until_ms_ =
                now + state_profile_qsa_env_u64(
                          "NINFER_STATE_PROFILE_QSA_WDDM_COOLDOWN_MS", 30000U);
            std::fprintf(stderr,
                         "[state-profile] QSA resumed after WDDM; dwell/cooldown %llu ms\n",
                         static_cast<unsigned long long>(
                             state_profile_qsa_dwell_until_ms_ - now));
            std::fflush(stderr);
        }
        state_profile_qsa_wddm_suspend_ = wddm_suspended;
        if (!enabled || !qsa_resize_available_ || instance_.program == nullptr ||
            !state_ec_dynamic_eligible_) {
            state_profile_qsa_pending_.store(false, std::memory_order_release);
            state_profile_qsa_hold_since_ms_ = 0;
            state_profile_qsa_headroom_refusals_ = 0;
            state_profile_qsa_retry_at_ms_ = 0;
            return;
        }
        const std::uint32_t lanes = instance_.program->state_image_active_base_slots();
        const auto band = ninfer::qsa_state_profile_band(lanes);
        if (lanes != state_profile_qsa_last_observed_lanes_) {
            if (band != state_profile_qsa_last_band_) {
                state_profile_qsa_band_since_ms_ = now;
                state_profile_qsa_last_band_ = band;
            }
            state_profile_qsa_last_observed_lanes_ = lanes;
        }
        std::int32_t target_slots = 0;
        std::uint64_t target_window = 0;
        std::uint64_t target_index_rows = 0;
        if (!state_profile_qsa_targets(target_slots, target_window, &target_index_rows)) return;
        const auto capacity = instance_.program->qsa_stream_capacity();
        const bool at_target = capacity.slots_after == target_slots &&
                               capacity.window_blocks_after_min == target_window &&
                               capacity.window_blocks_after_max == target_window &&
                               capacity.index_rows_after == target_index_rows;
        if (at_target) {
            state_profile_qsa_pending_.store(false, std::memory_order_release);
            state_profile_qsa_log_at_target(lanes, target_slots, target_window, target_index_rows);
            state_profile_qsa_hold_since_ms_ = 0;
            state_profile_qsa_headroom_refusals_ = 0;
            state_profile_qsa_retry_at_ms_ = 0;
            // task-90: optional floor only for the active small-state profile (not for the
            // construction profile at state>=3, and cleared while WDDM pressure/recovery owns
            // memory). Pending growth keeps the hard hold instead.
            if (lanes <= 2 && !wddm_suspended) {
                headroom_sync.floor_mib = state_profile_qsa_headroom_floor_mib();
            }
            return;
        }
        const bool growth = state_profile_qsa_growth_required(
            target_slots, target_window, capacity.slots_after,
            capacity.window_blocks_after_min, target_index_rows, capacity.index_rows_after);
        if (growth) {
            // task-87/88: reserve the free bytes for this one-time profile grow instead of
            // letting discretionary EC headroom consume them first. Never shrink EC to fund it;
            // release the hold after a bounded wait so the dial is not starved forever.
            if (state_profile_qsa_hold_since_ms_ == 0) state_profile_qsa_hold_since_ms_ = now;
            const std::uint64_t hold_ms = state_profile_qsa_env_u64(
                "NINFER_STATE_PROFILE_QSA_HEADROOM_HOLD_MS", 120000U);
            if (now - state_profile_qsa_hold_since_ms_ <= hold_ms) {
                state_profile_qsa_hold_headroom_ = true;
                withdraw_pending_pool_growth_for_state();
            }
        } else {
            state_profile_qsa_hold_since_ms_ = 0;
            state_profile_qsa_headroom_refusals_ = 0;
        }
        headroom_sync.hold = state_profile_qsa_hold_headroom_;
        ninfer::QsaStateProfileGate gate;
        gate.enabled = true;
        gate.eligible = true;
        gate.already_at_target = false;
        gate.wddm_active = wddm_governor_active_;
        gate.wddm_recovery = wddm_recovery_.recovery_pending();
        gate.pending_resize = pending_qsa_resize_.load(std::memory_order_acquire) != 0;
        gate.settling = state_profile_qsa_settling(now, growth);
        gate.retry_ok = now >= state_profile_qsa_retry_at_ms_;
        gate.growth = growth;
        gate.cooldown_ok = !growth || now >= state_profile_qsa_dwell_until_ms_;
        gate.capturing = state_profile_qsa_capturing();
        gate.idle = state_profile_qsa_engine_idle();
        const auto defer = ninfer::qsa_state_profile_gate(gate);
        if (defer != ninfer::QsaStateProfileDefer::None) {
            state_profile_qsa_log_defer(defer, lanes, target_slots, target_window,
                                        target_index_rows);
            return;
        }
        if (state_profile_qsa_pending_.exchange(true, std::memory_order_acq_rel)) return;
        state_profile_qsa_parked_lanes_ = lanes;
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
    }

    void apply_state_profile_qsa_resize() {
        if (!state_profile_qsa_pending_.exchange(false, std::memory_order_acq_rel)) return;
        const auto mode = models::text_arch::execution::policy_controller().mode;
        if (!state_profile_qsa_enabled_for(mode) || !qsa_resize_available_ ||
            instance_.program == nullptr || !state_ec_dynamic_eligible_) {
            return;
        }
        const std::uint32_t lanes = instance_.program->state_image_active_base_slots();
        const std::uint64_t now = monotonic_ms();
        std::int32_t target_slots = 0;
        std::uint64_t target_window = 0;
        std::uint64_t target_index_rows = 0;
        if (!state_profile_qsa_targets(target_slots, target_window, &target_index_rows)) return;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (capacity.slots_after == target_slots &&
            capacity.window_blocks_after_min == target_window &&
            capacity.window_blocks_after_max == target_window &&
            capacity.index_rows_after == target_index_rows) {
            state_profile_qsa_log_at_target(lanes, target_slots, target_window, target_index_rows);
            return;
        }
        const bool growth = state_profile_qsa_growth_required(
            target_slots, target_window, capacity.slots_after,
            capacity.window_blocks_after_min, target_index_rows, capacity.index_rows_after);
        const bool wddm_suspended = wddm_governor_active_ || wddm_recovery_.recovery_pending();
        const bool other_qsa_pending =
            pending_qsa_resize_.load(std::memory_order_acquire) != 0;
        bool device_ok = true, host_ok = true;
        double free_mib = -1.0;
        std::uint64_t need_device = 0, need_host = 0;
        if (!wddm_suspended && !other_qsa_pending) {
            state_profile_qsa_headroom(capacity, target_slots, target_window, target_index_rows,
                                       device_ok, host_ok, free_mib, need_device, need_host);
        }
        ninfer::QsaStateProfileGate gate;
        gate.enabled = true;
        gate.eligible = true;
        gate.already_at_target = false;
        gate.wddm_active = wddm_governor_active_;
        gate.wddm_recovery = wddm_recovery_.recovery_pending();
        gate.pending_resize = other_qsa_pending;
        gate.settling = state_profile_qsa_settling(now, growth);
        gate.retry_ok = now >= state_profile_qsa_retry_at_ms_;
        gate.growth = growth;
        gate.cooldown_ok = !growth || now >= state_profile_qsa_dwell_until_ms_;
        gate.capturing = state_profile_qsa_capturing();
        gate.idle = state_profile_qsa_engine_idle();
        gate.device_headroom_ok = device_ok;
        gate.host_headroom_ok = host_ok;
        const auto defer = ninfer::qsa_state_profile_gate(gate);
        if (defer != ninfer::QsaStateProfileDefer::None) {
            state_profile_qsa_log_defer(defer, lanes, target_slots, target_window,
                                        target_index_rows);
            if (defer == ninfer::QsaStateProfileDefer::DeviceHeadroom ||
                defer == ninfer::QsaStateProfileDefer::HostHeadroom) {
                // task-83: exponential backoff for repeated headroom refusals, reusing the
                // state-profile retry ladder (5, 10, 20, 40, 60, 60 ... s). Reset on a
                // successful resize, at_target, profile disable, restore-to-construction and
                // WDDM resume so a later episode starts at 5 s again.
                ++state_profile_qsa_headroom_refusals_;
                const std::uint64_t backoff_ms = ninfer::qsa_state_profile_retry_delay_ms(
                    state_profile_qsa_headroom_refusals_);
                state_profile_qsa_retry_at_ms_ = now + backoff_ms;
                std::fprintf(stderr,
                             "[state-profile] QSA preflight refused: free=%.1f MiB "
                             "need_device=%llu need_host=%llu staging_keep_mib=%llu state_lanes=%u "
                             "target(slots=%d window=%llu index_rows=%llu) backoff=%llu ms "
                             "refusals=%u\n",
                             free_mib, static_cast<unsigned long long>(need_device),
                             static_cast<unsigned long long>(need_host),
                             static_cast<unsigned long long>(state_profile_qsa_prefill_keep_mib()),
                             lanes, target_slots,
                             static_cast<unsigned long long>(target_window),
                             static_cast<unsigned long long>(target_index_rows),
                             static_cast<unsigned long long>(backoff_ms),
                             state_profile_qsa_headroom_refusals_);
                std::fflush(stderr);
            }
            return;
        }
        try {
            const auto report = resize_qsa_stream_capacity_checked(
                target_slots, target_window, /*drop_retained_context=*/false, lanes);
            if (!report.enabled) return;
            if (report.refused_ssd) {
                // task-57: sparse SSD backing refused growth; old geometry kept, count a failure
                // so the state-profile retry backoff grows like any other failed resize.
                state_profile_qsa_failures_ =
                    qsa_resize_ssd::next_state_profile_failures(state_profile_qsa_failures_);
                state_profile_qsa_headroom_refusals_ = 0;
                const std::uint64_t delay =
                    ninfer::qsa_state_profile_retry_delay_ms(state_profile_qsa_failures_);
                state_profile_qsa_retry_at_ms_ = now + delay;
                std::fprintf(stderr,
                             "[state-profile] QSA resize refused: sparse SSD backing growth "
                             "refused (keeping slots=%d window=%llu; target slots=%d window=%llu; "
                             "backoff %llu ms, failure=%u)\n",
                             report.slots_after,
                             static_cast<unsigned long long>(report.window_blocks_after_min),
                             target_slots, static_cast<unsigned long long>(target_window),
                             static_cast<unsigned long long>(delay), state_profile_qsa_failures_);
                std::fflush(stderr);
                return;
            }
            state_profile_qsa_retry_at_ms_ = 0;
            state_profile_qsa_failures_ = 0;
            state_profile_qsa_headroom_refusals_ = 0;
            // The applied geometry is the settled runtime baseline for later live mode changes
            // and for the no-saved-baseline WDDM release path; construction_* stays untouched for
            // the state>=3 restore target.
            qsa_baseline_slots_ = target_slots;
            qsa_baseline_window_blocks_ = target_window;
            state_profile_qsa_dwell_until_ms_ =
                now + state_profile_qsa_env_u64("NINFER_STATE_PROFILE_QSA_DWELL_MS", 30000U);
            state_profile_qsa_last_logged_lanes_ = lanes;
            state_profile_qsa_last_defer_ = ninfer::QsaStateProfileDefer::None;
            state_profile_qsa_hold_since_ms_ = 0;
            const char* kind = growth ? "small-state growth (C1/C2-equivalent)"
                                      : "restore construction (C4/C8 QSA16K)";
            // Post-resize control sample: the preflight covered the peak; record the settled free
            // so the WDDM governor's next tick and the audit log can see the actual result.
            std::size_t post_free_bytes = 0, post_total_bytes = 0;
            double post_free_mib = -1.0;
            if (cudaMemGetInfo(&post_free_bytes, &post_total_bytes) == cudaSuccess) {
                post_free_mib = static_cast<double>(post_free_bytes) / 1048576.0;
                // task-90: publish the settled post-resize free immediately; the host-split slow
                // dial shares this signal and must not plan from the pre-QSA-growth sample.
                wddm_free_mib_ = post_free_mib;
                models::text_arch::execution::policy_controller().note_resize_device_free_mib(
                    post_free_mib);
            }
            std::string parked_note;
            if (state_profile_qsa_parked_lanes_ != 0 &&
                state_profile_qsa_parked_lanes_ != lanes) {
                parked_note = " (parked at state_lanes=" +
                              std::to_string(state_profile_qsa_parked_lanes_) +
                              ", same state-profile band)";
            }
            std::fprintf(stderr,
                         "[state-profile] QSA %s state_lanes=%u band=%s%s: slots %d -> %d, "
                         "window %llu -> %llu, index_rows %llu -> %llu (idle window; "
                         "free_before=%.1f MiB "
                         "free_after=%.1f MiB; mode=%s; forced=%d)\n",
                         kind, lanes,
                         ninfer::qsa_state_profile_band_name(ninfer::qsa_state_profile_band(lanes)),
                         parked_note.c_str(), report.slots_before, report.slots_after,
                         static_cast<unsigned long long>(report.window_blocks_before_min),
                         static_cast<unsigned long long>(report.window_blocks_after_min),
                         static_cast<unsigned long long>(report.index_rows_before),
                         static_cast<unsigned long long>(report.index_rows_after),
                         free_mib, post_free_mib,
                         ninfer::controller_mode_name(mode),
                         state_profile_qsa_env_override() > 0 ? 1 : 0);
            std::fflush(stderr);
            if (growth && post_free_mib >= 0.0 && post_free_mib < wddm_low_mib_) {
                std::fprintf(stderr,
                             "[state-profile] QSA post-resize free=%.1f MiB below WDDM low=%.0f "
                             "MiB (state_lanes=%u; governor owns the next safety step)\n",
                             post_free_mib, wddm_low_mib_, lanes);
                std::fflush(stderr);
            }
        } catch (const std::exception& error) {
            ++state_profile_qsa_failures_;
            state_profile_qsa_headroom_refusals_ = 0;
            const std::uint64_t delay =
                ninfer::qsa_state_profile_retry_delay_ms(state_profile_qsa_failures_);
            state_profile_qsa_retry_at_ms_ = now + delay;
            std::fprintf(stderr,
                         "[state-profile] QSA resize failed: %s (state_lanes=%u target slots=%d "
                         "window=%llu; backoff %llu ms, failure=%u)\n",
                         error.what(), lanes, target_slots,
                         static_cast<unsigned long long>(target_window),
                         static_cast<unsigned long long>(delay),
                         state_profile_qsa_failures_);
            std::fflush(stderr);
        }
    }

    [[nodiscard]] std::uint64_t resize_expert_pool_checked(
        std::uint64_t target_bytes, bool allow_graph_release = false,
        bool drop_retained_context = false) {
        std::lock_guard serialize(resize_mutex_);
        // A bounded grace, not an admit-anywhere window: a request that just finished leaves the
        // worker in its settle round for a few milliseconds, and refusing that tail would make an
        // "idle" engine look busy to the caller that waited for it. A multi-second prefill still
        // refuses, at the same 80 ms bound.
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            log_resize_verdict("expert pool", "refused", "an execution round holds the engine");
            throw std::logic_error("expert pool resize requires an idle engine");
        }
        IdleVerdict verdict;
        {
            // Held from the verdict through the mutation: a submission blocks on this lock and
            // therefore cannot increment outstanding_ between the cleared verdict and the
            // reallocation. Before, the second read only *observed* idleness; the mutation ran
            // after it was released (the 2026-11-05 penetration).
            std::unique_lock queue(queue_mutex_);
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("expert pool", "refused", verdict.why);
                throw std::logic_error("expert pool resize requires an idle engine");
            }
            // The synchronize runs with both locks held: no round can start and no request can be
            // submitted meanwhile, so this is the whole in-flight set, not a snapshot racing one.
            device_.synchronize();
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("expert pool", "refused",
                                   "lost its idle window to a submission: " + verdict.why);
                throw std::logic_error("expert pool resize lost its idle window");
            }
            log_resize_verdict("expert pool", "accepted", verdict.why);
            // The verdict above required outstanding_ == 0 under this lock; if that ever stops
            // being true the counter makes it visible to the acceptance test instead of hiding in
            // a log line.
            if (outstanding_.load(std::memory_order_acquire) != 0) {
                resize_accepted_inflight_.fetch_add(1, std::memory_order_relaxed);
            }
            // WDDM governor emergency step: retained-prefix checkpoints/KV/StateImages are not
            // live requests (the idle verdict above proved it) and dropping them frees cache
            // residency before a risky graph release/pool shrink. A prefix captured under the old
            // graph execution must not be resumed by the eager path after that transition; dropping
            // it here also avoids a mixed graph/eager checkpoint outcome on the next request.
            if (drop_retained_context && instance_.program) {
                resources_.release_all(*instance_.program);
                std::fprintf(stderr,
                             "[wddm-governor] retained context/prefix cache released at idle "
                             "before graph/pool transition\n");
                std::fflush(stderr);
            }
            return instance_.resize_expert_pool(target_bytes, allow_graph_release);
        }
    }

    // Loop-runtime WDDM pressure transition (docs 227): invalidate every retained local context
    // prefix checkpoint (which carries the loop KV pass rows, extra-pass StateImage and QSA tail
    // sidecars) while the engine is completely idle. No live request is interrupted; the next
    // request must recompute from cold instead of restoring a pre-pressure mirror. This does NOT
    // shrink the expert pool or release whole-step graphs: on C4 those persistent changes altered
    // the stock T1 eager/graph numeric trajectory (71d0 -> 236d). The safety action is cache/state
    // invalidation + admission clamp, not a persistent weight-workspace change.
    [[nodiscard]] bool release_retained_context_checked() {
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            std::fprintf(stderr,
                         "[wddm-governor] retained loop cache drop refused (busy execution); "
                         "will retry at the next idle window\n");
            std::fflush(stderr);
            return false;
        }
        IdleVerdict verdict;
        {
            std::unique_lock queue(queue_mutex_);
            verdict = idle_state_held();
            if (!verdict.idle) {
                std::fprintf(stderr,
                             "[wddm-governor] retained loop cache drop deferred (busy: %s); "
                             "in-flight requests are not interrupted\n",
                             verdict.why.c_str());
                std::fflush(stderr);
                return false;
            }
            try {
                device_.synchronize();
            } catch (const std::exception& error) {
                std::fprintf(stderr,
                             "[wddm-governor] retained loop cache drop sync failed: %s; "
                             "will retry at the next idle window\n",
                             error.what());
                std::fflush(stderr);
                return false;
            }
            verdict = idle_state_held();
            if (!verdict.idle) {
                std::fprintf(stderr,
                             "[wddm-governor] retained loop cache drop deferred after sync "
                             "(busy: %s); in-flight requests are not interrupted\n",
                             verdict.why.c_str());
                std::fflush(stderr);
                return false;
            }
            if (instance_.program && resources_.has_retained_checkpoints()) {
                resources_.release_all(*instance_.program);
                std::fprintf(stderr,
                             "[wddm-governor] pressure transition: retained loop/context "
                             "prefix+checkpoint+StateImage/sidecar caches invalidated at idle; "
                             "subsequent loop requests must recompute cold (in-flight requests "
                             "were already drained)\n");
                std::fflush(stderr);
            }
        }
        return true;
    }

    [[nodiscard]] bool loop_decode_graphs_released() const noexcept {
        return instance_.program && instance_.program->decode_graphs_released();
    }

    // Control-plane fast path: publish an explicit loop mode only while no loop switch is pending
    // for the worker. loop_switch_mutex_ serializes this against start_loop_switch (the deferred
    // auto refresh): either the explicit value is stored first (the auto refresh's apply then
    // re-reads it and skips itself), or a switch is already pending and the caller must park its
    // own transaction behind it. `store` runs under the mutex and must not block.
    template <class StoreFn>
    [[nodiscard]] bool try_install_explicit_loop_mode(StoreFn&& store) {
        std::lock_guard lock(loop_switch_mutex_);
        if (loop_switch_.pending) { return false; }
        store();
        return true;
    }

    // Called from the control thread before a runtime loop switch parks the worker. A completed
    // request can leave every StateImage base slot occupied by retained checkpoint replicas; a
    // loop switch releases the whole-step families and then recaptures them on the worker, already
    // holding execution_mutex_, so it cannot take the resize-first lock order of the normal idle
    // slot helper. Open the capture slot here while the standard idle contract is available.
    // Best-effort: if the engine is busy or loses its idle window, the switch still runs, and a
    // failed capture is handed to the deferred idle recapture path (pool_graph_recapture_pending_).
    void prepare_loop_switch_graph_recapture() noexcept {
        if (instance_.program == nullptr || !instance_.program->decode_graphs_enabled()) {
            return;
        }
        if (instance_.program->state_image_recapture_slot_available()) { return; }
        (void)open_state_image_capture_slot_idle("loop schedule graph recapture");
    }

    // Runtime loop depth changes re-fold the adapter and change the pass schedule baked into any
    // captured whole-step decode graph. A failed release (device synchronisation failed before the
    // families were cleared) must abort the switch before the adapter changes: otherwise the old
    // graph would remain installed while new requests are keyed for the new depth.
    [[nodiscard]] bool release_decode_graphs_for_loop_depth_switch() noexcept {
        if (!instance_.program) { return true; }
        return instance_.program->release_decode_graphs_for_memory();
    }

    // Worker-thread variant: execution_mutex_ is already held by the migration branch.
    [[nodiscard]] bool release_decode_graphs_for_loop_schedule() noexcept {
        if (!instance_.program) { return true; }
        return instance_.program->release_decode_graphs_for_memory();
    }

    // Rebuild the whole-step families for the schedule currently installed in the global loop
    // adapter. The control plane calls this after it has frozen the active requests at a token
    // boundary and changed the adapter depth; the worker is held off by execution_mutex_ while the
    // synchronous capture runs. A failed capture leaves the families released, so requests
    // continue eagerly instead of replaying graphs that baked another depth.
    [[nodiscard]] bool recapture_decode_graphs_for_loop_depth_switch() noexcept {
        if (!instance_.program) { return false; }
        std::unique_lock execution(execution_mutex_, std::try_to_lock);
        if (!execution.owns_lock()) {
            std::fprintf(stderr,
                         "[loop] graph recapture deferred: an execution round still holds the "
                         "engine; requests run eagerly\n");
            std::fflush(stderr);
            return false;
        }
        models::text_arch::execution::discard_layer_graph_captures();
        return instance_.program->recapture_decode_graphs_for_memory();
    }

    // Worker-thread variant: the caller already owns execution_mutex_ and has frozen every live
    // request, so capture can run inline as part of the switch transaction.
    [[nodiscard]] bool recapture_decode_graphs_for_loop_schedule() noexcept {
        if (!instance_.program) { return false; }
        models::text_arch::execution::discard_layer_graph_captures();
        return instance_.program->recapture_decode_graphs_for_memory();
    }

    // 13.5-5 / open #1: the KV half, same acceptance, same lock discipline, same verdict log.
    [[nodiscard]] std::uint32_t resize_kv_pages_checked(std::uint32_t target_pages) {
        std::lock_guard serialize(resize_mutex_);
        if (target_pages == 0) { throw std::invalid_argument("KV page target must be positive"); }
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            log_resize_verdict("kv", "refused", "an execution round holds the engine");
            throw std::logic_error("KV pool resize requires an idle engine");
        }
        IdleVerdict verdict;
        {
            // Same lock discipline as the expert half: verdict and mutation under one queue lock.
            std::unique_lock queue(queue_mutex_);
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("kv", "refused", verdict.why);
                throw std::logic_error("KV pool resize requires an idle engine");
            }
            device_.synchronize();
            verdict = idle_state_held();
            if (!verdict.idle) {
                log_resize_verdict("kv", "refused",
                                   "lost its idle window to a submission: " + verdict.why);
                throw std::logic_error("KV pool resize lost its idle window");
            }
            const std::uint32_t before = instance_.program->physical_usage().capacity.main_kv_pages;
            const std::uint32_t after  = instance_.resize_kv_capacity(target_pages);
            log_resize_verdict("kv", "accepted", std::string("pages ") + std::to_string(before) +
                                                     " -> " + std::to_string(after) + " (target " +
                                                     std::to_string(target_pages) + ")");
            if (outstanding_.load(std::memory_order_acquire) != 0) {
                resize_accepted_inflight_.fetch_add(1, std::memory_order_relaxed);
            }
            return after;
        }
    }


    // The bus's accepted executor for "expert_pool_mb" (v8 12.5 step 4). It runs on the worker
    // thread itself - the model code calling bus.set IS this thread, mid-round - so an actual
    // resize needs an idle engine that this thread, right now, can never offer. The executor
    // therefore only parks the target and wakes the worker's own scheduling point, which
    // applies it through the same idle contract an external caller walks. The dial reads the
    // capacity back from the bus, so whatever happens - applied, clamped, refused - is what
    // the next verdict sees.
    bool park_expert_pool_resize(double value) {
        // WDDM pressure owns the down direction: a grow parked by the dial (the loop runtime
        // keeps its requested mode, so the dial still runs there) may not land after the governor
        // has asked for memory back. The governor's own shrink (value < capacity) passes this.
        if (wddm_governor_active_ &&
            value > static_cast<double>(instance_.expert_pool_capacity() >> 20) + 0.5) {
            return false;
        }
        pending_pool_resize_lease_retries_ = 0;
        pending_pool_resize_mb_.store(value, std::memory_order_release);
        if (park_resize_needs_queue_mutex()) {
            // Take the lock so a worker sitting in the wait predicate cannot miss the store
            // between its check and its sleep (the notify alone would be a race).
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        return true;
    }

    // The KV half of the slow dial's executor (13.4 + v8 12.3's L1 rows). Same handshake, same
    // parking discipline: the worker applies it at its own idle scheduling point through
    // resize_kv_pages_checked, i.e. the very contract an external caller walks. A value of 0 means
    // "nothing parked".
    bool park_kv_resize_pages(double value) {
        pending_kv_pages_.store(value > 0.0 ? static_cast<double>(static_cast<std::uint32_t>(value))
                                           : 0.0,
                                std::memory_order_release);
        if (park_resize_needs_queue_mutex()) {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        return true;
    }

    // ---- T131: the control plane's parked write -------------------------------------------
    //
    // The console's three deployment modes and the expert freeze policy reach the engine from an
    // HTTP worker thread, but the things they change - PolicyController::mode, the thread-local
    // ParamBus rows, every ExpertStream's FreezePolicy - live on the worker thread (the
    // controller and the bus are thread_local BY DESIGN: v8 12.1, "one thread is the shared
    // state"). This mirrors the slow dial's handshake exactly: an external caller parks a
    // request, wakes the worker's own scheduling point, and the worker applies it between
    // rounds. The queue mutex is taken on the way out so a worker sitting in its wait predicate
    // cannot miss the store between its check and its sleep.
    //
    // `freeze_keep_initial` means "the policy this process started with" (NINFER_EXPERT_FREEZE
    // and friends, read once by the bus); the mode bundles use it for auto/stable, where the
    // configured warm-up is the policy, and pass an explicit 0 for performance (no freeze).
    struct ControlRequest {
        int mode                 = -1; // -1: leave the mode alone
        bool freeze_valid        = false;
        bool freeze_keep_initial = false;
        std::uint32_t freeze_after    = 0;
        std::uint32_t freeze_reselect = 0;
        bool freeze_thaw_on_request   = false;
        bool hot_set_wake             = false;
        std::uint64_t sequence        = 0;
    };
    struct ControlState {
        int mode = 0;
        int requested_mode = 0;
        std::uint32_t freeze_after = 0;
        std::uint32_t freeze_reselect = 0;
        bool freeze_thaw_on_request = false;
        bool freeze_armed = false;
        bool frozen       = false;
        std::uint32_t freeze_banks = 0; // routed banks the policy reaches (0 = dense model)
        bool live         = false; // a control-plane write has landed
        bool mode_live    = false; // ... and it included the mode
        std::uint64_t sequence = 0;
        std::string detail;
        // Runtime WDDM governor view (docs section 205). Fields are worker-owned and copied here
        // for GET /control/state; `mode` above is the effective mode (stable while active) while
        // requested_mode is what /control/mode (or the startup flag) asked for.
        bool wddm_governor_enabled = false;
        bool wddm_governor_active = false;
        double wddm_free_mib = -1.0;
        std::uint32_t wddm_pool_shrinks = 0;
        bool wddm_recovery_pending = false;
        std::uint32_t wddm_pool_restores = 0;
        std::uint32_t wddm_qsa_restores = 0;
        std::uint32_t wddm_graph_restores = 0;
    };

    struct LoopSwitchRequest {
        bool pending = false;
        std::uint64_t sequence = 0;
        std::function<bool(std::string&)> apply;
        bool done = false;
        bool ok   = false;
        std::string error;
    };

    [[nodiscard]] std::uint64_t park_control(ControlRequest request) {
        std::uint64_t sequence = 0;
        {
            std::lock_guard lock(control_mutex_);
            sequence = ++control_sequence_;
            request.sequence = sequence;
            pending_control_ = request;
        }
        control_pending_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        return sequence;
    }

    [[nodiscard]] ControlState control_state() const {
        std::lock_guard lock(control_mutex_);
        return control_state_;
    }

    // Returns true when the worker applied (or observed an equal) sequence within the timeout;
    // false means the engine is mid-round and the write is still parked - the caller reports
    // "queued", never a value it cannot see.
    [[nodiscard]] bool wait_control(std::uint64_t sequence, std::chrono::milliseconds timeout) {
        std::unique_lock lock(control_mutex_);
        return control_cv_.wait_for(lock, timeout, [&] {
            return control_state_.sequence >= sequence;
        });
    }

    // Worker-thread only: park a loop schedule switch without waiting for it. The worker's own
    // scheduling point picks it up, freezes the active requests and runs `apply` under
    // execution_mutex_, exactly like a control-plane request. Returns false when another switch
    // is already pending; the caller retries at a later scheduling point. Used by the deferred
    // auto loop refresh after a controller-mode write, so the HTTP control thread never blocks on
    // a graph recapture.
    [[nodiscard]] bool start_loop_switch(std::function<bool(std::string&)> apply) {
        {
            std::lock_guard lock(loop_switch_mutex_);
            if (loop_switch_.pending) { return false; }
            const std::uint64_t sequence = ++loop_switch_sequence_;
            loop_switch_ = LoopSwitchRequest{};
            loop_switch_.pending = true;
            loop_switch_.sequence = sequence;
            loop_switch_.apply = std::move(apply);
        }
        loop_switch_pending_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        return true;
    }

    // Installed by the owning Engine: called on the worker after a parked controller-mode write
    // has been applied and published, so an auto loop depth (loop_mode == 0) follows the new
    // requested mode. Returns true when nothing more is needed, false when the caller must retry
    // at its next scheduling point (another loop switch is in flight). Worker-thread owned.
    void set_loop_auto_refresh_after_control(std::function<bool()> callback) {
        loop_auto_refresh_after_control_ = std::move(callback);
    }

    // A runtime Loop depth change freezes the admitted requests at their next token boundary,
    // parks their complete token ledgers in the normal Paused store, lets `apply` install the
    // new adapter/graph generation on the worker thread, and then rebuilds every frozen request
    // against the new loop key so the regular recovery path replays it under the new depth.
    // Unlike the old control-plane gate this never waits for requests to finish, and it does not
    // require the engine to be globally idle.
    [[nodiscard]] bool request_loop_switch(std::function<bool(std::string&)> apply,
                                           std::chrono::milliseconds timeout,
                                           std::string& error) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::uint64_t sequence = 0;
        {
            std::unique_lock lock(loop_switch_mutex_);
            // A worker-owned deferred auto refresh (controller-mode writes do not wait for the
            // switch) may be in flight. Serialize behind it instead of rejecting the request;
            // the caller's apply re-evaluates the installed adapter state when it runs, so no
            // stale-target decision is carried across the wait.
            if (!loop_switch_cv_.wait_until(lock, deadline,
                                            [&] { return !loop_switch_.pending; })) {
                error = "timed out waiting for the previous loop schedule switch";
                return false;
            }
            sequence = ++loop_switch_sequence_;
            loop_switch_ = LoopSwitchRequest{};
            loop_switch_.pending = true;
            loop_switch_.sequence = sequence;
            loop_switch_.apply = std::move(apply);
        }
        loop_switch_pending_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(queue_mutex_);
        }
        queue_cv_.notify_all();
        std::unique_lock lock(loop_switch_mutex_);
        const bool finished = loop_switch_cv_.wait_until(lock, deadline, [&] {
            return loop_switch_.sequence == sequence && loop_switch_.done;
        });
        if (!finished) {
            error = "timed out waiting for the worker to switch the loop schedule";
            return false;
        }
        if (!loop_switch_.ok) {
            error = loop_switch_.error;
            return false;
        }
        return true;
    }

    // The worker's own scheduling point for the control plane. Runs OUTSIDE execution_mutex_ and
    // touches only worker-thread state, so it is safe between rounds and while idle.
    void apply_pending_control() {
        if (!control_pending_.load(std::memory_order_acquire)) { return; }
        ControlRequest request;
        {
            std::lock_guard lock(control_mutex_);
            if (!control_pending_.load(std::memory_order_relaxed)) { return; }
            request = pending_control_;
            control_pending_.store(false, std::memory_order_release);
        }
        using models::text_arch::execution::param_bus;
        std::string detail = "applied";
        if (request.hot_set_wake) {
            detail = "hot_set queued (idle state machine)";
        }
        if (request.mode >= 0) {
            const auto mode = static_cast<ninfer::ControllerMode>(request.mode);
            requested_mode_ = mode;
            // While the WDDM governor is active the effective mode stays stable; a user mode
            // request is remembered and restored when the pressure clears. A loaded loop runtime
            // keeps the requested effective mode: forcing stable changes the stock T=1 greedy
            // trajectory under pressure (C4 236d vs 71d) and would make safety depend on changed
            // outputs. Memory safety there comes from clamping, cache invalidation and pool shrink.
            const bool wddm_forces_stable =
                wddm_governor_active_ && !ninfer::loop::loop_adapter().loaded();
            const auto effective =
                wddm_forces_stable ? ninfer::ControllerMode::Stable : mode;
            models::text_arch::execution::policy_controller().mode = effective;
            // The same value in the process-wide cell: the [bus] panel and every other reader
            // print the mode in force, so a control-plane change must move the cell too or the
            // two panels would name different deployments in the same process.
            ninfer::set_controller_mode_runtime(effective);
            mode_from_control_ = true;
            std::fprintf(stderr, "[ctl] mode: %s (control plane)\n",
                         ninfer::controller_mode_name(mode));
            if (wddm_forces_stable && effective != mode) {
                std::fprintf(stderr,
                             "[wddm-governor] mode request %s remembered; effective mode stays "
                             "stable until pressure releases\n",
                             ninfer::controller_mode_name(mode));
            }
            if (ninfer::controller_recipe_startup().applied) {
                const auto startup_recipe = ninfer::controller_recipe_startup();
                const auto recipe = ninfer::controller_recipe_profile_for(
                    startup_recipe.variant, effective, startup_recipe.concurrency);
                const auto residency = ninfer::controller_residency_policy(effective);
                std::fprintf(stderr,
                             "[recipe] live mode -> %s: prefill_lane_quantum=%u "
                             "decode_turns_per_prefill=%u order=%s; startup env/pools unchanged "
                             "(GET /control/state.recipe.restart_required)\n",
                             ninfer::controller_mode_name(effective), recipe.lane_quantum,
                             residency.decode_turns_per_prefill,
                             ninfer::prefill_decode_order_name(residency.prefill_decode_order));
            }
            std::fflush(stderr);
            // task-18: a live mode change moves the QSA host-tier window cap too; park the
            // derived target for the worker's idle executor (pressure state included).
            request_qsa_pressure_resize(wddm_governor_active_);
        }
        if (request.freeze_valid) {
            freeze_after_    = request.freeze_keep_initial ? initial_freeze_after_
                                                           : request.freeze_after;
            freeze_reselect_ = request.freeze_keep_initial ? initial_freeze_reselect_
                                                           : request.freeze_reselect;
            freeze_thaw_     = request.freeze_keep_initial ? initial_freeze_thaw_
                                                           : request.freeze_thaw_on_request;
            instance_.set_expert_freeze_policy(freeze_after_, freeze_reselect_, freeze_thaw_);
            // The bus rows are the panel's copy of the same policy; note_value is a mirror of a
            // value the mechanism already holds, not a second write path.
            auto& bus = param_bus();
            bus.note_value("freeze_after", static_cast<double>(freeze_after_));
            bus.note_value("freeze_reselect", static_cast<double>(freeze_reselect_));
            bus.note_value("freeze_thaw_on_request", freeze_thaw_ ? 1.0 : 0.0);
            if (freeze_after_ == 0) {
                detail = "applied (freeze disabled: placement follows the router)";
            } else if (instance_.expert_bank_count() == 0) {
                detail = "applied (dense model: no routed expert banks to freeze)";
            } else if (!instance_.expert_freeze_armed()) {
                detail = "applied (no freeze mechanism armed: policy stored for the next freeze)";
            }
        }
        publish_control_state(detail.c_str(), request.sequence);
        if (request.mode >= 0 && loop_auto_refresh_after_control_) {
            // The controller mode write is now published. Resolve an auto loop depth on the
            // worker itself; if another switch is still in flight the refresh stays wanted and
            // worker_loop retries at its next scheduling point (never on the HTTP control thread).
            if (!loop_auto_refresh_after_control_()) { loop_auto_refresh_wanted_ = true; }
        }
    }

    // Publishes the worker's current view. `sequence == 0` refreshes the live-state half
    // (armed/frozen) without claiming a new write; the last write's sequence and detail stay.
    // `detail == nullptr` likewise keeps the last detail line.
    void publish_control_state(const char* detail, std::uint64_t sequence) {
        ControlState next;
        next.mode                   = static_cast<int>(models::text_arch::execution::policy_controller().mode);
        next.requested_mode         = static_cast<int>(requested_mode_);
        next.freeze_after           = freeze_after_;
        next.freeze_reselect        = freeze_reselect_;
        next.freeze_thaw_on_request = freeze_thaw_;
        next.freeze_armed           = instance_.expert_freeze_armed();
        next.frozen                 = instance_.expert_frozen();
        next.freeze_banks           = static_cast<std::uint32_t>(instance_.expert_bank_count());
        next.wddm_governor_enabled  = wddm_governor_enabled_;
        next.wddm_governor_active   = wddm_governor_active_;
        next.wddm_free_mib          = wddm_free_mib_;
        next.wddm_pool_shrinks      = wddm_pool_shrinks_;
        next.wddm_recovery_pending  = wddm_recovery_.recovery_pending();
        next.wddm_pool_restores     = wddm_pool_restores_;
        next.wddm_qsa_restores      = wddm_qsa_restores_;
        next.wddm_graph_restores    = wddm_graph_restores_;
        {
            std::lock_guard lock(control_mutex_);
            next.detail    = detail != nullptr ? detail : control_state_.detail;
            next.sequence  = sequence != 0 ? sequence : control_state_.sequence;
            next.live      = sequence != 0 || control_state_.live;
            next.mode_live = mode_from_control_ || control_state_.mode_live;
            control_state_ = std::move(next);
        }
        control_cv_.notify_all();
    }

    // task-58/66: generic state<->EC dynamic. Sample the real accepted/unfinished request count
    // (active + running + waiting) on every worker pass; this is the demand behind both the
    // idle-shrink low-demand window and the admission-pre grow. Never use the configured ceiling.
    void sample_state_ec_demand() {
        if (!state_ec_dynamic_eligible_) { return; }
        if (outstanding_.load(std::memory_order_acquire) == 0) {
            models::text_arch::execution::policy_controller()
                .set_pool_headroom_burst_hold(false);
        }
        if (instance_.program != nullptr) {
            state_ec_high_water_slots_ = std::max(
                state_ec_high_water_slots_,
                instance_.program->state_image_active_base_slots());
        }
        const std::uint64_t now = monotonic_ms();
        if (state_ec_peak_window_start_ms_ == 0) { state_ec_peak_window_start_ms_ = now; }
        if (now >= state_ec_peak_window_start_ms_ &&
            now - state_ec_peak_window_start_ms_ >=
                models::text_arch::execution::kStateEcDemandWindowMs) {
            state_ec_peak_window_start_ms_ = now;
            state_ec_peak_demand_ = 0;
        }
        const auto raw = outstanding_.load(std::memory_order_relaxed);
        const auto demand = static_cast<std::uint32_t>(
            std::min<std::size_t>(raw, static_cast<std::size_t>(0xFFFFFFFFu)));
        if (demand > state_ec_peak_demand_) { state_ec_peak_demand_ = demand; }
        const std::uint32_t active_slots =
            instance_.program != nullptr
                ? instance_.program->state_image_active_base_slots()
                : 0U;
        if (demand < active_slots) {
            if (state_ec_low_demand_since_ms_ == 0) {
                state_ec_low_demand_since_ms_ = now;
            }
        } else {
            state_ec_low_demand_since_ms_ = now;
        }
        if (demand != 0) { state_ec_last_busy_ms_ = now; }
    }

    [[nodiscard]] bool state_ec_active_shrink_due(std::uint64_t now_ms) const {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr ||
            state_ec_low_demand_since_ms_ == 0) {
            return false;
        }
        const auto mode = models::text_arch::execution::policy_controller().mode;
        if (!models::text_arch::execution::state_ec_mode_can_shrink(mode)) { return false; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return false; }
        if (admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); })) {
            return false;
        }
        const std::uint32_t active = instance_.program->state_image_active_base_slots();
        const std::uint32_t max_slots = instance_.program->state_image_max_base_slots();
        const std::uint64_t sustained_low_ms =
            now_ms > state_ec_low_demand_since_ms_ ? now_ms - state_ec_low_demand_since_ms_ : 0;
        const std::uint64_t since_last_change =
            state_ec_last_state_change_ms_ == 0
                ? std::numeric_limits<std::uint64_t>::max()
                : (now_ms > state_ec_last_state_change_ms_
                       ? now_ms - state_ec_last_state_change_ms_
                       : 0);
        const auto target = models::text_arch::execution::state_ec_active_shrink_target(
            true, active, max_slots, state_ec_peak_demand_, sustained_low_ms,
            since_last_change);
        return target < active;
    }

    [[nodiscard]] bool state_ec_idle_shrink_due(std::uint64_t now_ms) const {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return false; }
        const auto mode = models::text_arch::execution::policy_controller().mode;
        if (!models::text_arch::execution::state_ec_mode_can_shrink(mode)) { return false; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return false; }
        if (admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); })) {
            return false;
        }
        const std::uint32_t active = instance_.program->state_image_active_base_slots();
        const std::uint32_t max_slots = instance_.program->state_image_max_base_slots();
        const std::uint64_t idle_ms =
            now_ms > state_ec_last_busy_ms_ ? now_ms - state_ec_last_busy_ms_ : 0;
        const std::uint64_t since_last_change =
            state_ec_last_state_change_ms_ == 0
                ? std::numeric_limits<std::uint64_t>::max()
                : (now_ms > state_ec_last_state_change_ms_
                       ? now_ms - state_ec_last_state_change_ms_
                       : 0);
        const auto target = models::text_arch::execution::state_ec_idle_shrink_target(
            true, active, max_slots, state_ec_peak_demand_, idle_ms, since_last_change);
        return target < active;
    }

    // Recompute credit from the live active state slots and move ONLY the expert_pool_mb hard
    // ceiling. The ordinary Auto/Performance headroom band still decides whether/how far EC grows.
    // task-72: a parked headroom target is withdrawn when a real state grow is about to run, so
    // the need-based EC reclaim owns the pool movement. Low-concurrency credit is allowed to
    // grow EC again (the task-68 outstanding-credit pause is removed).
    void withdraw_pending_pool_growth_for_state() {
        const double current_mb =
            static_cast<double>(instance_.expert_pool_capacity() >> 20);
        const double pending_mb =
            pending_pool_resize_mb_.load(std::memory_order_acquire);
        if (pending_mb > current_mb + 0.5) {
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            pending_pool_resize_lease_retries_ = 0;
            models::text_arch::execution::policy_controller()
                .note_pool_growth_withdrawn_for_state();
        }
    }

    void refresh_state_ec_pool_credit() {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return; }
        const auto active = instance_.program->state_image_active_base_slots();
        state_ec_high_water_slots_ =
            std::max(state_ec_high_water_slots_, active);
        state_ec_credit_bytes_ = models::text_arch::execution::state_ec_released_credit_bytes(
            state_ec_high_water_slots_, active,
            instance_.program->state_image_bytes_per_base_slot());
        const double baseline_mb =
            static_cast<double>(state_ec_base_pool_bytes_) / 1048576.0;
        const double vmm_mb = static_cast<double>(state_ec_vmm_pool_limit_bytes_) / 1048576.0;
        // task-102/R2 (S1): the ceiling is fixed at the startup baseline. Released-state credit is
        // telemetry only and never relaxes the ceiling to VMM, so an 8->1 shrink and a 1->8 grow
        // converge to the same EC/free geometry at the same residency (no high-water history).
        const double ceiling_mb =
            models::text_arch::execution::state_ec_s1_pool_ceiling_mb(
                state_ec_default_pool_ceiling_mb_, baseline_mb, active,
                state_ec_high_water_slots_, state_ec_credit_bytes_);
        const bool has_pool = state_ec_default_pool_ceiling_mb_ > 0.0;
        const bool retuned =
            has_pool && models::text_arch::execution::param_bus().retune_hi(
                            "expert_pool_mb", ceiling_mb);
        std::fprintf(stderr,
                     "[state-slot-major] state<->EC credit: state=%u/%u credit=%.1f MiB "
                     "pool_ceiling=%.1f MiB baseline=%.1f MiB default_ceiling=%.1f MiB "
                     "vmm_limit=%.1f MiB high_water=%u (S1 fixed baseline; credit telemetry only)%s\n",
                     active, state_ec_high_water_slots_,
                     static_cast<double>(state_ec_credit_bytes_) / 1048576.0, ceiling_mb,
                     baseline_mb, state_ec_default_pool_ceiling_mb_,
                     vmm_mb, state_ec_high_water_slots_,
                     !has_pool
                         ? " (no expert pool)"
                         : (retuned ? "" : " (pool ceiling retune refused)"));
        std::fflush(stderr);
    }

    // Executed only at the worker's idle scheduling point, outside the execution lock. The resize
    // entry re-checks the full idle contract under execution+queue locks, synchronizes, releases
    // and recaptures the decode graphs and refuses if any lane is live — so a busy engine can
    // never shrink a slot it is using.
    [[nodiscard]] bool try_idle_state_ec_shrink() {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return false; }
        const auto now = monotonic_ms();
        if (!state_ec_idle_shrink_due(now)) { return false; }
        if (now < state_ec_idle_retry_at_ms_) { return false; }
        const std::uint32_t active = instance_.program->state_image_active_base_slots();
        const std::uint32_t max_slots = instance_.program->state_image_max_base_slots();
        const std::uint64_t idle_ms =
            now > state_ec_last_busy_ms_ ? now - state_ec_last_busy_ms_ : 0;
        const std::uint64_t since_last_change =
            state_ec_last_state_change_ms_ == 0
                ? std::numeric_limits<std::uint64_t>::max()
                : (now > state_ec_last_state_change_ms_
                       ? now - state_ec_last_state_change_ms_
                       : 0);
        const auto target = models::text_arch::execution::state_ec_idle_shrink_target(
            true, active, max_slots, state_ec_peak_demand_, idle_ms, since_last_change);
        if (target >= active) { return false; }
        state_ec_high_water_slots_ = std::max(state_ec_high_water_slots_, active);
        const auto peak = state_ec_peak_demand_;
        try {
            if (!resize_state_image_slots_checked(target,
                                                  /*release_tail_references=*/true)) {
                state_ec_idle_retry_at_ms_ = now + 1000;
                return false;
            }
            state_ec_last_state_change_ms_ = now;
            state_ec_peak_window_start_ms_ = now;
            state_ec_peak_demand_ = 0;
            state_ec_low_demand_since_ms_ = now;
            refresh_state_ec_pool_credit();
            models::text_arch::execution::policy_controller().reset_prefill_merge_epoch(
                "state idle shrink");
            const auto after = instance_.program->state_image_active_base_slots();
            std::fprintf(stderr,
                         "[state-slot-major] idle shrink base=%u->%u (state<->EC dynamic, "
                         "mode=%s, idle=%llu ms, peak=%u, released=%.1f MiB)\n",
                         active, after,
                         ninfer::controller_mode_name(
                             models::text_arch::execution::policy_controller().mode),
                         static_cast<unsigned long long>(idle_ms), peak,
                         static_cast<double>(active > after ? active - after : 0) *
                             static_cast<double>(
                                 instance_.program->state_image_bytes_per_base_slot()) /
                             1048576.0);
            std::fflush(stderr);
            return true;
        } catch (const std::exception& error) {
            state_ec_idle_retry_at_ms_ = now + 1000;
            std::fprintf(stderr,
                         "[state-slot-major] idle shrink deferred: %s (active=%u target=%u)\n",
                         error.what(), active, target);
            std::fflush(stderr);
            return false;
        }
    }

    // task-74: active-safe shrink at the worker's quiescent scheduling point. Resident
    // decode-ready lanes and queued requests are allowed; only an executing unit, context
    // transaction/capture/transfer or paused/materializing lane blocks it. The tail StateImage
    // slots must genuinely be free (resident lanes keep their low base slots; a used tail slot
    // makes the shrink defer), and no live state image is moved or unmapped. When the decode
    // graph is independent of the active base count (single-pass, or loop T=1 bypass), graphs
    // stay captured and no capture-row/state-slot resource is needed; loop-active runs keep the
    // idle-only path because changing pass stride would move resident pass>=1 states.
    // task-78: before admitting a new request at the quiescent worker point, evict only
    // unreferenced retained checkpoint replicas that sit BELOW the first genuinely free base
    // slot. This keeps new resident lanes on the lowest slots (so later tail shrink is not
    // fragmented by stale checkpoints) without touching active lane state. Host-backed replicas
    // keep their Host copy; an unreferenced DeviceOnly checkpoint loses its prefix-cache entry.
    [[nodiscard]] bool try_active_state_low_slot_hygiene() {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return false; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return false; }
        if (!models::text_arch::execution::state_ec_mode_can_shrink(
                models::text_arch::execution::policy_controller().mode)) {
            return false;
        }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock()) { return false; }
        std::unique_lock queue(queue_mutex_);
        if (pending_.empty()) { return false; }
        const bool holding_decision =
            admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        const bool capture_pending =
            std::any_of(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && request->capture_pending;
            });
        if (!models::text_arch::execution::state_ec_quiescent_for_active_resize(
                /*executing_unit=*/false, instance_.program->has_context_transaction(),
                holding_decision, !paused_.empty(), static_cast<bool>(materializing_),
                capture_pending)) {
            return false;
        }
        const bool changed =
            instance_.program->evict_unreferenced_state_checkpoints_for_lowest_slot() != 0U;
        if (changed) {
            // The drop releases checkpoint records directly; forget the resource manager's
            // references so a later capture publish does not see a stale handle.
            resources_.prune_invalid(*instance_.program);
        }
        return changed;
    }

    [[nodiscard]] bool try_active_state_ec_shrink() {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return false; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return false; }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock()) { return false; }
        std::unique_lock queue(queue_mutex_);
        const auto now = monotonic_ms();
        if (now < state_ec_idle_retry_at_ms_) { return false; }
        if (!state_ec_active_shrink_due(now)) { return false; }
        const bool holding_decision =
            admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        const bool capture_pending =
            std::any_of(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && request->capture_pending;
            });
        if (!models::text_arch::execution::state_ec_quiescent_for_active_resize(
                /*executing_unit=*/false, instance_.program->has_context_transaction(),
                holding_decision, !paused_.empty(), static_cast<bool>(materializing_),
                capture_pending)) {
            return false;
        }
        if (!instance_.program->state_image_active_resize_preserves_decode_graphs()) {
            state_ec_idle_retry_at_ms_ = now + 1000;
            std::fprintf(stderr,
                         "[state-slot-major] active shrink deferred: loop-active state mapping "
                         "requires the idle path\n");
            std::fflush(stderr);
            return false;
        }
        const std::uint32_t active = instance_.program->state_image_active_base_slots();
        const std::uint32_t max_slots = instance_.program->state_image_max_base_slots();
        const std::uint64_t sustained_low_ms =
            now > state_ec_low_demand_since_ms_ ? now - state_ec_low_demand_since_ms_ : 0;
        const std::uint64_t since_last_change =
            state_ec_last_state_change_ms_ == 0
                ? std::numeric_limits<std::uint64_t>::max()
                : (now > state_ec_last_state_change_ms_
                       ? now - state_ec_last_state_change_ms_
                       : 0);
        const auto target = models::text_arch::execution::state_ec_active_shrink_target(
            true, active, max_slots, state_ec_peak_demand_, sustained_low_ms,
            since_last_change);
        if (target >= active) { return false; }
        // R4b: a StateImage lane change that crosses a compact-index bucket changes the index
        // plane pointers and the mapping baked into prepare/indexer/tree16 graphs even for the
        // active-safe (loop-bypass) shrink path. Release those graphs first; recapture is deferred
        // to the next full-idle window because resident lanes must keep their StateImages.
        const bool index_rows_change =
            instance_.program->qsa_index_rows_would_change_for_lanes(target);
        // A tail slot is only releasable when every pass slot it represents is free and
        // unpinned. Host-backed checkpoint Device replicas are evicted first (Host remains);
        // retained context handles are only released at a genuine idle point.
        bool shrinkable = false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            shrinkable = instance_.program->state_image_slots_shrinkable(target);
            if (shrinkable) { break; }
            const std::uint32_t droppable =
                instance_.program->state_image_droppable_checkpoint_device_replicas();
            if (droppable != 0) {
                const std::uint32_t dropped =
                    instance_.program->drop_checkpoint_state_image_device_replicas(
                        std::numeric_limits<std::uint32_t>::max());
                if (dropped != 0) {
                    std::fprintf(stderr,
                                 "[state-slot-major] active shrink cleanup: dropped %u "
                                 "host-backed checkpoint device StateImage replica(s); Host "
                                 "replicas retained\n",
                                 dropped);
                    std::fflush(stderr);
                    continue;
                }
            }
            const std::uint32_t device_only_dropped =
                instance_.program->drop_unreferenced_device_only_state_checkpoints(
                    std::numeric_limits<std::uint32_t>::max());
            if (device_only_dropped != 0) {
                resources_.prune_invalid(*instance_.program);
                std::fprintf(stderr,
                             "[state-slot-major] active shrink cleanup: dropped %u unreferenced "
                             "DeviceOnly retained checkpoint(s); prefix cache entries may be "
                             "dropped\n",
                             device_only_dropped);
                std::fflush(stderr);
                continue;
            }
            if (outstanding_ == 0 && pending_.empty() && resident_empty() &&
                resources_.has_retained_checkpoints()) {
                resources_.release_all(*instance_.program);
                std::fprintf(stderr,
                             "[state-slot-major] active shrink cleanup: idle retained "
                             "context checkpoint handles released (no resident lanes)\n");
                std::fflush(stderr);
                continue;
            }
            break;
        }
        if (!shrinkable) {
            state_ec_idle_retry_at_ms_ = now + 1000;
            const std::string occupancy =
                instance_.program->state_image_tail_occupancy_text(target);
            std::fprintf(stderr,
                         "[state-slot-major] active shrink deferred: tail StateImage slot "
                         "is in use/pinned (active=%u target=%u resident_lanes=%s; %s)\n",
                         active, target, resident_empty() ? "none" : "present",
                         occupancy.c_str());
            std::fflush(stderr);
            return false;
        }
        bool released_graphs = false;
        try {
            device_.synchronize();
            if (!models::text_arch::execution::state_ec_quiescent_for_active_resize(
                    /*executing_unit=*/false, instance_.program->has_context_transaction(),
                    holding_decision, !paused_.empty(), static_cast<bool>(materializing_),
                    capture_pending)) {
                return false;
            }
            state_ec_high_water_slots_ = std::max(state_ec_high_water_slots_, active);
            if (index_rows_change) {
                // R4b: crossing to a smaller compact-index bucket is a QSA geometry epoch change.
                // Invalidate retained checkpoint/prefix entries (active/waiting tokens preserved)
                // before the index migration changes the physical row geometry.
                resources_.release_retained_cache_for_geometry(*instance_.program);
                std::fprintf(stderr,
                             "[state-slot-major] active shrink: QSA compact index geometry epoch "
                             "change active=%u target=%u; retained checkpoint/prefix cache entries "
                             "invalidated\n",
                             active, target);
                std::fflush(stderr);
                if (!instance_.program->release_decode_graphs_for_memory()) {
                    state_ec_idle_retry_at_ms_ = now + 1000;
                    std::fprintf(stderr,
                                 "[state-slot-major] active shrink deferred: decode graph release "
                                 "failed (index geometry change active=%u target=%u)\n",
                                 active, target);
                    std::fflush(stderr);
                    return false;
                }
                instance_.expert_pool_pinned = false;
                models::text_arch::execution::discard_layer_graph_captures();
                released_graphs = true;
            }
            if (!instance_.program->resize_state_image_slots(target)) { return false; }
            if (released_graphs) { note_recapture_pending_if_released(false); }
            const auto observed_peak = state_ec_peak_demand_;
            state_ec_last_state_change_ms_ = now;
            state_ec_peak_window_start_ms_ = now;
            state_ec_peak_demand_ = 0;
            state_ec_low_demand_since_ms_ = now;
            refresh_state_ec_pool_credit();
            models::text_arch::execution::policy_controller().reset_prefill_merge_epoch(
                "state active shrink");
            const auto after = instance_.program->state_image_active_base_slots();
            std::fprintf(stderr,
                         "[state-slot-major] active shrink base=%u->%u (state<->EC dynamic, "
                         "mode=%s, sustained_low=%llu ms, peak=%u, resident=%s, released=%.1f "
                         "MiB, index_rows_change=%d, graphs=%s)\n",
                         active, after,
                         ninfer::controller_mode_name(
                             models::text_arch::execution::policy_controller().mode),
                         static_cast<unsigned long long>(sustained_low_ms),
                         observed_peak,
                         resident_empty() ? "none" : "present",
                         static_cast<double>(active > after ? active - after : 0) *
                             static_cast<double>(
                                 instance_.program->state_image_bytes_per_base_slot()) /
                             1048576.0,
                         index_rows_change ? 1 : 0,
                         released_graphs ? "released(recapture deferred)" : "preserved");
            std::fflush(stderr);
            return true;
        } catch (const std::exception& error) {
            state_ec_idle_retry_at_ms_ = now + 1000;
            if (released_graphs) {
                instance_.expert_pool_pinned = false;
                note_recapture_pending_if_released(false);
            }
            std::fprintf(stderr,
                         "[state-slot-major] active shrink deferred: %s (active=%u target=%u "
                         "graphs=%s)\n",
                         error.what(), active, target,
                         released_graphs ? "released(recapture deferred)" : "preserved");
            std::fflush(stderr);
            return false;
        }
    }

    // task-80: active-safe EC free-headroom growth. The controller parks a headroom target via
    // the bus after its observation window; continuous resident decode lanes never open the
    // full-idle apply window, so the target stayed parked and the dial's in-flight verdict
    // expired. At the same quiescent worker point as active state shrink/grow (no executing
    // unit, no context transaction/capture/transfer, no paused/materializing lane) apply the
    // parked growth with resident lanes retained:
    //   * recompute the target from the CURRENT free sample, Auto/Perf band and StateImage credit
    //     ceiling instead of blindly using an old state/ceiling target;
    //   * cancel a stale target that no longer plans growth (never apply it as a shrink);
    //   * release decode graphs (their expert offsets bake the old pool) and recapture them at
    //     the next idle window; no StateImage capture slot is required here;
    //   * WDDM pressure/recovery, need-based state-grow reserve, burst hold and Stable all win:
    //     this runs after state grow/shrink, skips when any of those are active, and never
    //     shrinks the pool.
    [[nodiscard]] bool try_active_expert_pool_headroom_growth() {
        if (!state_ec_dynamic_eligible_ || instance_.program == nullptr) { return false; }
        // task-87: reserve free bytes for a pending/eligible state-profile QSA grow; the hold is
        // bounded and never shrinks the existing EC pool (no EC/QSA trade).
        if (state_profile_qsa_hold_headroom_) { return false; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return false; }
        auto& controller = models::text_arch::execution::policy_controller();
        if (controller.mode == ninfer::ControllerMode::Stable) { return false; }
        if (controller.pool_headroom_burst_is_held()) { return false; }
        if (controller.signals.device_pressure || controller.signals.device_free_mib < 0.0) {
            return false;
        }
        const auto headroom = controller.pool_headroom_policy();
        if (!headroom.allow_growth) { return false; }
        const double capacity_quick =
            static_cast<double>(instance_.expert_pool_capacity() >> 20);
        const double parked_quick = pending_pool_resize_mb_.load(std::memory_order_acquire);
        if (!(parked_quick > capacity_quick + 0.5)) { return false; }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock()) { return false; }
        std::unique_lock queue(queue_mutex_);
        const bool holding_decision =
            admission_decision_.has_value() || context_owner_ != nullptr ||
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        const bool capture_pending =
            std::any_of(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && request->capture_pending;
            });
        if (!models::text_arch::execution::state_ec_quiescent_for_active_resize(
                /*executing_unit=*/false, instance_.program->has_context_transaction(),
                holding_decision, !paused_.empty(), static_cast<bool>(materializing_),
                capture_pending)) {
            return false;
        }
        const double current_mb =
            static_cast<double>(instance_.expert_pool_capacity() >> 20);
        const double parked = pending_pool_resize_mb_.load(std::memory_order_acquire);
        if (!(parked > current_mb + 0.5)) { return false; }
        auto& bus = models::text_arch::execution::param_bus();
        const double hi = bus.hi_of("expert_pool_mb");
        const auto resolved =
            models::text_arch::execution::resolve_parked_pool_headroom_growth(
                headroom, controller.signals.device_free_mib, parked, current_mb, hi);
        if (resolved.cancel) {
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            pending_pool_resize_lease_retries_ = 0;
            controller.note_pool_headroom_target_stale();
            bus.note_value("expert_pool_mb", current_mb);
            std::fprintf(stderr,
                         "[ctl] active headroom target cancelled: parked=%.0f current=%.0f "
                         "hi=%.0f free=%.1f (stale under current state/credit/free)\n",
                         parked, current_mb, hi, controller.signals.device_free_mib);
            std::fflush(stderr);
            return false;
        }
        if (!resolved.apply || resolved.target_mb <= current_mb + 0.5) { return false; }
        const double target_mb = resolved.target_mb;
        if (std::abs(target_mb - parked) > 0.5) {
            // The bus currently holds the old parked value. Publish the recomputed target so
            // the apply/read-back handshake describes the capacity that is actually attempted.
            bus.note_value("expert_pool_mb", target_mb);
            std::fprintf(stderr,
                         "[ctl] pool headroom target recomputed %.0f -> %.0f MiB at active "
                         "apply (current=%.0f hi=%.0f free=%.1f state=%u)\n",
                         parked, target_mb, current_mb, hi,
                         controller.signals.device_free_mib,
                         instance_.program->state_image_active_base_slots());
            std::fflush(stderr);
        }
        const auto target_bytes = static_cast<std::uint64_t>(target_mb) << 20;
        // A recapture dry run clears the active StateImages.  This path runs between rounds
        // while resident lanes retain their recurrent state, so cap tuple capture must wait
        // for the full-idle window even when a capture slot appears to be free.
        const bool defer_recapture = true;
        try {
            device_.synchronize();
            // allow_graph_release=true releases graph families whose expert offsets bake the
            // old pool. Active headroom growth keeps resident lanes live, so keep decode
            // eager until the next full-idle window can safely rebuild the captured families.
            const auto after = instance_.resize_expert_pool(
                target_bytes, /*allow_graph_release=*/true,
                /*defer_graph_recapture=*/defer_recapture);
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            pending_pool_resize_lease_retries_ = 0;
            const double after_mb = static_cast<double>(after >> 20);
            bus.note_value("expert_pool_mb", after_mb);
            if (!(after_mb > current_mb + 0.5)) {
                std::fprintf(stderr,
                             "[ctl] expert pool active headroom resize did not grow "
                             "(capacity stays %.0f MiB)\n",
                             current_mb);
                std::fflush(stderr);
                return false;
            }
            controller.note_pool_resize_applied(current_mb, after_mb);
            models::text_arch::execution::discard_layer_graph_captures();
            const bool graphs_released = instance_.program->decode_graphs_released();
            if (graphs_released) { instance_.expert_pool_pinned = false; }
            pool_graph_recapture_pending_ = pool_graph_recapture::should_schedule_pending(
                graphs_released, instance_.program->decode_graph_recapture_disabled());
            pool_graph_recapture_retry_at_ms_ = 0;
            controller.reset_prefill_merge_epoch("expert pool headroom active resize");
            std::fprintf(stderr,
                         "[ctl] expert pool %.0f -> %.0f MiB (controller headroom active "
                         "quiescent; resident lanes retained; recapture=%s; "
                         "requested=%.0f hi=%.0f free=%.1f state=%u)\n",
                         current_mb, after_mb,
                         graphs_released ? "deferred to idle" : "immediate", target_mb, hi,
                         controller.signals.device_free_mib,
                         instance_.program->state_image_active_base_slots());
            std::fflush(stderr);
            return true;
        } catch (const ExpertPoolLeaseBusy& error) {
            constexpr std::uint32_t kActiveLeaseRetries = 20;
            if (pending_pool_resize_lease_retries_ < kActiveLeaseRetries) {
                ++pending_pool_resize_lease_retries_;
                pending_pool_resize_mb_.store(target_mb, std::memory_order_release);
                controller.note_pool_resize_deferred();
                std::fprintf(stderr,
                             "[ctl] expert pool active headroom resize deferred: %s; retry "
                             "%u/%u at the next quiescent point (capacity stays %.0f MiB)\n",
                             error.what(), pending_pool_resize_lease_retries_,
                             kActiveLeaseRetries, current_mb);
                std::fflush(stderr);
                return false;
            }
            pending_pool_resize_lease_retries_ = 0;
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            bus.note_value("expert_pool_mb", current_mb);
            std::fprintf(stderr,
                         "[ctl] expert pool active headroom resize deferred too long: %s "
                         "(capacity stays %.0f MiB)\n",
                         error.what(), current_mb);
            std::fflush(stderr);
            return false;
        } catch (const std::exception& error) {
            pending_pool_resize_lease_retries_ = 0;
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            bus.note_value("expert_pool_mb", current_mb);
            if (instance_.program != nullptr &&
                instance_.program->decode_graphs_released() &&
                !instance_.program->decode_graph_recapture_disabled()) {
                instance_.expert_pool_pinned = false;
                pool_graph_recapture_pending_ = true;
                pool_graph_recapture_retry_at_ms_ = 0;
            }
            std::fprintf(stderr,
                         "[ctl] expert pool active headroom resize refused: %s "
                         "(capacity stays %.0f MiB)\n",
                         error.what(), current_mb);
            std::fflush(stderr);
            return false;
        }
    }

    // task-80: the active pool growth intentionally deferred whole-step graph recapture while
    // resident lanes occupied StateImage slots. At a full-idle window, rebuild the families
    // under the already-resized pool geometry without changing capacity (the static helper's
    // target==before recapture-only path). Retry with a small backoff if capture resources are
    // still unavailable; never block or interrupt a request.
    [[nodiscard]] bool pool_graph_recapture_due() const noexcept {
        // task-90: pending-but-backing-off must not make the idle wait predicate permanently
        // true (that spin-waits the worker until the retry time); only a due retry counts as
        // idle work here. The timed wait (state_ec_dynamic_eligible_ is always true when this
        // pending bit is set) re-evaluates it.
        return pool_graph_recapture_pending_ &&
               monotonic_ms() >= pool_graph_recapture_retry_at_ms_;
    }

    // P1: a live mode change or a tier-0 rows promotion invalidates the proposal head baked into
    // the captured tier-0 merged Round family. Rebuild the prefix cache and recapture at the next
    // full-idle window so the process keeps its graphs and never needs a restart.
    [[nodiscard]] bool tier0_graph_refresh_due() const noexcept {
        if (instance_.program == nullptr) { return false; }
        return monotonic_ms() >= tier0_graph_refresh_retry_at_ms_ &&
               instance_.program->mtp_tier0_decode_graph_refresh_due();
    }

    // task-90: if an immediate recapture after a QSA/StateImage resize (or a host-preflight
    // refusal) left the whole-step graphs released, hand the retry to the same idle deferred
    // recapture path: it owns the host reserve + StateImage slot checks, checkpoint-slot
    // cleanup and 5 s backoff, so the engine cannot remain eager forever after a transient
    // host-low/program-gate refusal.
    void note_recapture_pending_if_released(bool graphed) noexcept {
        if (!graphed && instance_.program != nullptr &&
            pool_graph_recapture::should_schedule_pending(
                instance_.program->decode_graphs_released(),
                instance_.program->decode_graph_recapture_disabled())) {
            pool_graph_recapture_pending_ = true;
            pool_graph_recapture_retry_at_ms_ = 0;
        }
    }

    // task-96: free one reservable StateImage device base slot using only checkpoint replicas
    // that are safe at a proven-idle point: host-backed checkpoint device replicas first (the
    // Host replica stays authoritative), then unreferenced/unpinned DeviceOnly checkpoints.
    // Active lane state, pinned prefixes/readers and pending transfers are never touched.
    // The caller must hold resize_mutex_, execution_mutex_ and queue_mutex_ and have verified
    // idle_state_held(). Used by deferred recapture, WDDM recovery pool/graph restore and
    // pending expert-pool growth.
    [[nodiscard]] bool release_state_image_capture_slot_locked(const char* context) {
        if (instance_.program == nullptr) { return false; }
        if (instance_.program->state_image_recapture_slot_available()) { return true; }
        const std::uint32_t host_dropped =
            instance_.program->drop_checkpoint_state_image_device_replicas(1U);
        const std::uint32_t device_only_dropped =
            host_dropped == 0U
                ? instance_.program->drop_unreferenced_device_only_state_checkpoints(
                      std::numeric_limits<std::uint32_t>::max())
                : 0U;
        if (host_dropped + device_only_dropped != 0U) {
            if (device_only_dropped != 0U) {
                resources_.prune_invalid(*instance_.program);
            }
            std::fprintf(stderr,
                         "[ctl] %s: released %u host-backed + %u unreferenced DeviceOnly StateImage "
                         "checkpoint replica(s) to open a capture slot\n",
                         context, host_dropped, device_only_dropped);
            std::fflush(stderr);
        }
        return instance_.program->state_image_recapture_slot_available();
    }

    // task-96: reusable idle-contract wrapper. Acquires the same resize/execution/queue locks as
    // the resize entries and verifies idle_state_held before releasing any checkpoint replica.
    // Returns false when no capture slot can be freed; *idle_lost is set when the locks or the
    // idle verdict could not be obtained (busy engine / concurrent submission), distinguishing a
    // retryable busy window from a genuinely full StateImage slot set.
    [[nodiscard]] bool open_state_image_capture_slot_idle(const char* context,
                                                          bool* idle_lost = nullptr) {
        if (idle_lost != nullptr) { *idle_lost = false; }
        if (instance_.program == nullptr) { return false; }
        if (instance_.program->state_image_recapture_slot_available()) { return true; }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock()) {
            if (idle_lost != nullptr) { *idle_lost = true; }
            return false;
        }
        std::unique_lock queue(queue_mutex_);
        if (!idle_state_held().idle) {
            if (idle_lost != nullptr) { *idle_lost = true; }
            return false;
        }
        return release_state_image_capture_slot_locked(context);
    }

    void try_recapture_deferred_pool_graphs_idle() {
        if (!pool_graph_recapture_pending_ || instance_.program == nullptr) { return; }
        if (instance_.program->decode_graph_recapture_disabled()) {
            // A permanent recapture skip (or an explicit legacy disable) can land while a deferred
            // retry is already pending. It can never succeed: retire the pending bit and its
            // backoff now so the state-profile QSA resize gate stops reporting reason=capturing.
            pool_graph_recapture_pending_ = false;
            pool_graph_recapture_retry_at_ms_ = 0;
            if (instance_.program->decode_graphs_released()) {
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture stopped: decode graph recapture "
                             "permanently disabled (eager until restart)\n");
                std::fflush(stderr);
            }
            return;
        }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) { return; }
        if (!instance_.program->decode_graphs_released()) {
            pool_graph_recapture_pending_ = false;
            return;
        }
        const auto now = monotonic_ms();
        if (now < pool_graph_recapture_retry_at_ms_) { return; }
        // task-91: host availability is diagnostic only, never a refusal. Normal host
        // arena/pinned-context usage leaves ~1.8-2.1 GiB available, so the task-90 4 GiB
        // reserve gate deferred every recapture and left the engine permanently eager. The
        // task-89 "bad allocation" was StateImage capture-slot exhaustion (handled below), not
        // host physical OOM. Keep the real value in the defer/attempt logs.
        const std::uint64_t host_available = available_physical_bytes();
        // task-90/96: deferred recapture needs a reservable StateImage capture slot. After a
        // burst, completed requests' unreferenced DeviceOnly checkpoints (or host-backed device
        // replicas) can fill every base device image; the idle branch never runs the busy-path
        // low-slot hygiene, so the old retry reached prepare_graphs -> reserve_reset -> explicit
        // std::bad_alloc (task-89 C4/off). open_state_image_capture_slot_idle drops only safe
        // checkpoint replicas under the idle contract; if no slot can be freed, keep the pending
        // bit and retry with backoff instead of calling recapture.
        bool recapture_idle_lost = false;
        if (!open_state_image_capture_slot_idle("deferred pool-graph recapture",
                                                &recapture_idle_lost)) {
            pool_graph_recapture_retry_at_ms_ = now + 5000;
            if (recapture_idle_lost) {
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture deferred: engine lost its idle "
                             "window (pending kept, retry in 5 s)\n");
                std::fflush(stderr);
                return;
            }
            std::fprintf(stderr,
                         "[ctl] deferred pool-graph recapture deferred: no reservable StateImage "
                         "capture slot (active=%u/%u device_occupied=%u host_droppable=%u "
                         "host_available=%.0f MiB; pending kept, retry in 5 s)\n",
                         instance_.program->state_image_active_base_slots(),
                         instance_.program->state_image_max_base_slots(),
                         instance_.program->state_image_device_occupied_base_slots(),
                         instance_.program->state_image_droppable_checkpoint_device_replicas(),
                         static_cast<double>(host_available) / 1048576.0);
            std::fflush(stderr);
            return;
        }
        try {
            const auto current = instance_.expert_pool_capacity();
            std::fprintf(stderr,
                         "[ctl] deferred pool-graph recapture starting: capacity %.0f MiB, host "
                         "available %.0f MiB, StateImage active=%u/%u device_occupied=%u\n",
                         static_cast<double>(current >> 20),
                         static_cast<double>(host_available) / 1048576.0,
                         instance_.program->state_image_active_base_slots(),
                         instance_.program->state_image_max_base_slots(),
                         instance_.program->state_image_device_occupied_base_slots());
            std::fflush(stderr);
            (void)resize_expert_pool_checked(current, /*allow_graph_release=*/true,
                                             /*drop_retained_context=*/false);
            const auto decision = pool_graph_recapture::after_attempt(
                instance_.program->decode_graphs_released(),
                instance_.program->decode_graph_recapture_disabled(), now);
            pool_graph_recapture_pending_ = decision.pending;
            pool_graph_recapture_retry_at_ms_ = decision.retry_at_ms;
            if (decision.completed) {
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture completed at idle "
                             "(capacity %.0f MiB)\n",
                             static_cast<double>(current >> 20));
                std::fflush(stderr);
            } else if (decision.stopped_permanently_disabled) {
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture stopped: decode graph recapture "
                             "permanently disabled (eager until restart)\n");
                std::fflush(stderr);
            }
        } catch (const std::exception& error) {
            if (instance_.program != nullptr &&
                instance_.program->decode_graphs_released() &&
                instance_.program->decode_graph_recapture_disabled()) {
                pool_graph_recapture_pending_ = false;
                pool_graph_recapture_retry_at_ms_ = 0;
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture stopped: decode graph recapture "
                             "permanently disabled (eager until restart)\n");
                std::fflush(stderr);
            } else {
                pool_graph_recapture_retry_at_ms_ = now + 5000;
                std::fprintf(stderr,
                             "[ctl] deferred pool-graph recapture deferred: %s\n", error.what());
                std::fflush(stderr);
            }
        }
    }

    void try_refresh_tier0_decode_graphs_idle() {
        if (instance_.program == nullptr || !tier0_graph_refresh_due()) { return; }
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending() ||
            pool_graph_recapture_pending_) {
            return;
        }
        const auto now = monotonic_ms();
        // Tier-0 refresh rebuilds the process-lifetime prefix cache and recaptures the whole
        // decode graph family. It must enter the same idle contract as the QSA/pool recapture
        // paths: resize/execution/queue serialization plus an explicit idle recheck while those
        // locks are held. open_state_image_capture_slot_idle() has a lock-free fast path for
        // callers that already hold the contract (or immediately go through a checked resize);
        // calling Program::refresh directly from the worker idle branch without the locks lets
        // concurrent policy/submission state race the capture dry run.
        std::lock_guard resize_serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            tier0_graph_refresh_retry_at_ms_ = now + 5000;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh deferred: engine lost its idle "
                         "window (retry in 5 s)\n");
            std::fflush(stderr);
            return;
        }
        std::unique_lock queue(queue_mutex_);
        IdleVerdict verdict = idle_state_held();
        if (!verdict.idle) {
            tier0_graph_refresh_retry_at_ms_ = now + 5000;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh deferred: engine lost its idle "
                         "window (retry in 5 s)\n");
            std::fflush(stderr);
            return;
        }
        if (!instance_.program->state_image_recapture_slot_available() &&
            !release_state_image_capture_slot_locked("tier0 decode-graph refresh")) {
            tier0_graph_refresh_retry_at_ms_ = now + 5000;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh deferred: no reservable StateImage "
                         "capture slot (retry in 5 s)\n");
            std::fflush(stderr);
            return;
        }
        device_.synchronize();
        verdict = idle_state_held();
        if (!verdict.idle) {
            tier0_graph_refresh_retry_at_ms_ = now + 5000;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh deferred: engine lost its idle "
                         "window (retry in 5 s)\n");
            std::fflush(stderr);
            return;
        }
        const char* const mode_name = ninfer::controller_mode_name(ninfer::controller_mode());
        const std::uint32_t rows = models::text_arch::execution::mtp_tier0_vocab_rows();
        std::fprintf(stderr, "[ctl] tier0 decode-graph refresh starting: mode=%s rows=%u\n",
                     mode_name, rows);
        std::fflush(stderr);
        models::text_arch::execution::discard_layer_graph_captures();
        if (instance_.program->refresh_tier0_decode_graphs_idle()) {
            tier0_graph_refresh_retry_at_ms_ = 0;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh complete (mode=%s rows=%u)\n",
                         mode_name, rows);
        } else {
            tier0_graph_refresh_retry_at_ms_ = now + 5000;
            std::fprintf(stderr,
                         "[ctl] tier0 decode-graph refresh deferred: prefix cache or graph "
                         "recapture unavailable (retry on next idle)\n");
            note_recapture_pending_if_released(false);
        }
        std::fflush(stderr);
    }

    // The worker's own scheduling point: apply a parked pool target while idle. Runs OUTSIDE
    // task-85: break the admission/context wait that blocked state growth. The caller already
    // holds resize_mutex_, execution_mutex_ (try-lock) and queue_mutex_, and has proved queued
    // state demand needs target > active. Apply only safe actions:
    //   * AdmissionDecision / semantic CaptureDecisions are bookkeeping cursors: reset, keep the
    //     request queued, re-arm admission for after the grow.
    //   * A Capture context transaction is optional prefix-cache work: abort it through the
    //     Program's capture-only abort seam, then skip that capture and let the resident request
    //     continue (prefix-cache entry may be dropped).
    //   * A non-capture Context transaction or materializing admission is in flight: it is not
    //     canceled; new admission/capture is deferred while it reaches its next safe boundary.
    //   * Paused snapshots are not executing and no longer block the grow.
    // Log the exact blockers on every state/reason change (and at most once per second).
    [[nodiscard]] bool resolve_state_grow_priority_blockers(
        std::uint32_t active, std::uint32_t target_slots) {
        const bool admission_decision_held = admission_decision_.has_value();
        const bool capture_decisions_held =
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        bool capture_pending = false;
        for (const auto& request : slots_) {
            if (request && request->capture_pending) { capture_pending = true; break; }
        }
        const bool has_context_transaction = instance_.program->has_context_transaction();
        const bool capture_owner = context_owner_ && context_owner_->capture_pending;
        const bool capture_transaction =
            has_context_transaction && capture_owner && !materializing_;
        const bool other_context_transaction =
            has_context_transaction && !capture_transaction;
        const bool materializing = materializing_.has_value();
        auto plan = models::text_arch::execution::plan_state_grow_priority(
            /*target_exceeds_active=*/true, admission_decision_held, capture_transaction,
            other_context_transaction, materializing, capture_pending,
            capture_decisions_held, /*can_abort_capture_transaction=*/capture_transaction);
        if (!plan.wanted) { return false; }

        bool abort_failed = false;
        if (plan.cancel_admission_decision && admission_decision_) {
            const std::uint64_t request_id =
                admission_decision_->request ? admission_decision_->request->id : 0U;
            admission_decision_.reset();
            request_admission_check();
            std::fprintf(stderr,
                         "[state-slot-major] admission-pre grow priority: released held "
                         "admission decision for req=%llu (request remains queued)\n",
                         static_cast<unsigned long long>(request_id));
            std::fflush(stderr);
        }
        if (plan.cancel_capture_decisions) {
            std::uint32_t cleared = 0;
            for (auto& decision : capture_decisions_) {
                if (decision) {
                    decision.reset();
                    ++cleared;
                }
            }
            if (cleared != 0) {
                request_admission_check();
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow priority: cleared %u "
                             "pending semantic capture decision(s); captures can be retried "
                             "after state growth\n",
                             cleared);
                std::fflush(stderr);
            }
        }
        if (plan.abort_capture_transaction) {
            const bool aborted = instance_.program->abort_active_capture_transaction();
            if (aborted) {
                context_owner_.reset();
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow priority: aborted active "
                             "capture transaction; optional prefix capture deferred/skipped "
                             "(request continues)\n");
                std::fflush(stderr);
            } else {
                abort_failed = true;
            }
        }
        if (plan.skip_capture_pending && !abort_failed) {
            std::uint32_t skipped = 0;
            for (auto& request : slots_) {
                if (!request || !request->capture_pending) { continue; }
                if (request->sequence) {
                    instance_.program->skip_capture(*request->sequence);
                }
                request->capture_pending = false;
                request->model_state = request->post_capture_state;
                ++skipped;
            }
            if (skipped != 0) {
                request_admission_check();
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow priority: deferred/skipped "
                             "optional capture_pending on %u resident lane(s) (prefix-cache "
                             "entries may be dropped; requests continue)\n",
                             skipped);
                std::fflush(stderr);
            }
        }

        bool residual_capture_pending = false;
        for (const auto& request : slots_) {
            if (request && request->capture_pending) { residual_capture_pending = true; break; }
        }
        const bool residual_decision = admission_decision_.has_value();
        const bool residual_capture_decisions =
            std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                        [](const auto& decision) { return decision.has_value(); });
        const bool residual_context_transaction =
            instance_.program->has_context_transaction();
        const bool residual_context_owner = context_owner_ != nullptr;
        const bool residual_materializing = materializing_.has_value();
        const bool ready = plan.proceed && !abort_failed && !residual_decision &&
                           !residual_capture_decisions && !residual_capture_pending &&
                           !residual_context_transaction && !residual_context_owner &&
                           !residual_materializing;
        if (!ready) {
            std::string reason;
            const auto add_reason = [&](const char* text) {
                if (!reason.empty()) { reason += "+"; }
                reason += text;
            };
            if (abort_failed) { add_reason("capture_abort_failed"); }
            if (residual_context_transaction) { add_reason("context_transaction"); }
            if (residual_context_owner && !residual_context_transaction) {
                add_reason("context_owner");
            }
            if (residual_materializing) { add_reason("materializing"); }
            if (residual_capture_pending) { add_reason("capture_pending"); }
            if (residual_decision) { add_reason("admission_decision"); }
            if (residual_capture_decisions) { add_reason("capture_decisions"); }
            if (reason.empty()) { add_reason(plan.proceed ? "not_ready" : "waiting_transaction"); }
            state_grow_priority_ = true;
            const auto now = monotonic_ms();
            if (reason != state_grow_blocked_reason_ ||
                now >= state_grow_blocked_log_ms_ + 1000) {
                std::fprintf(
                    stderr,
                    "[state-slot-major] admission-pre grow blocked: active=%u target=%u "
                    "queued=%zu resident=%u paused=%zu admission_decision=%u "
                    "capture_decisions=%u context_owner=%u context_tx=%u capture_pending=%u "
                    "materializing=%u reason=%s (admission/capture deferred; retry at next "
                    "quiescent pass)\n",
                    active, target_slots, pending_.size(),
                    static_cast<unsigned>(resident_empty() ? 0 : 1), paused_.size(),
                    admission_decision_.has_value() ? 1U : 0U,
                    std::any_of(capture_decisions_.begin(), capture_decisions_.end(),
                                [](const auto& decision) { return decision.has_value(); })
                        ? 1U
                        : 0U,
                    context_owner_ ? 1U : 0U,
                    instance_.program->has_context_transaction() ? 1U : 0U,
                    residual_capture_pending ? 1U : 0U,
                    materializing_.has_value() ? 1U : 0U, reason.c_str());
                std::fflush(stderr);
                state_grow_blocked_reason_ = reason;
                state_grow_blocked_log_ms_ = now;
            }
            return false;
        }
        state_grow_blocked_reason_.clear();
        state_grow_blocked_log_ms_ = 0;
        return true;
    }

    // R4b: device bytes the streamed-QSA compact index needs for a StateImage grow to
    // `target_lanes`. Uses the same bucket policy as the runtime; 0 when compact rows are off or
    // the lane change stays in the current bucket.
    [[nodiscard]] std::uint64_t
    state_ec_index_growth_need_device_bytes(std::uint32_t target_lanes) const noexcept {
        if (instance_.program == nullptr) return 0;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled || capacity.index_loop_passes == 0 ||
            capacity.index_max_concurrency == 0 || capacity.index_rows_after == 0) {
            return 0;
        }
        const std::uint32_t bucket = ops::detail::qsa::qsa_index_bucket_lanes(
            std::min(target_lanes, capacity.index_max_concurrency),
            capacity.index_max_concurrency);
        const std::uint64_t target_rows =
            static_cast<std::uint64_t>(capacity.index_loop_passes) * bucket;
        if (target_rows <= capacity.index_rows_after) return 0;
        return ops::detail::qsa::qsa_index_growth_need_device_bytes(
            capacity.index_device_bytes, capacity.index_rows_after, target_rows,
            capacity.layers);
    }

    // R4b: the mapped-host leaf/coarse index (R4a flags) follows the same bucket growth and
    // allocate-before-free peak. Used only to defer an admission-pre grow when host physical
    // memory (plus the standard 1 GiB safety reserve) cannot cover it.
    [[nodiscard]] std::uint64_t
    state_ec_index_growth_need_host_bytes(std::uint32_t target_lanes) const noexcept {
        if (instance_.program == nullptr) return 0;
        const auto capacity = instance_.program->qsa_stream_capacity();
        if (!capacity.enabled || capacity.index_loop_passes == 0 ||
            capacity.index_max_concurrency == 0 || capacity.index_rows_after == 0 ||
            capacity.index_host_bytes == 0) {
            return 0;
        }
        const std::uint32_t bucket = ops::detail::qsa::qsa_index_bucket_lanes(
            std::min(target_lanes, capacity.index_max_concurrency),
            capacity.index_max_concurrency);
        const std::uint64_t target_rows =
            static_cast<std::uint64_t>(capacity.index_loop_passes) * bucket;
        if (target_rows <= capacity.index_rows_after) return 0;
        return ops::detail::qsa::qsa_index_growth_need_device_bytes(
            capacity.index_host_bytes, capacity.index_rows_after, target_rows, capacity.layers);
    }

    // task-39: quiescent admission-pre window (no executing unit, no resident/context
    // transaction, pending queue allowed). Compute demand from the actual queue, grow the opt-in
    // state image slots before admitting, then let the normal scheduler probe admission.
    [[nodiscard]] bool try_resize_state_images_before_admission() {
        if (!instance_.program || !instance_.program->state_image_elastic_enabled()) {
            state_grow_priority_ = false;
            return false;
        }
        // Memory ownership belongs to the WDDM governor while pressure is active and to the
        // recovery state machine until the pre-pressure geometry is restored. State-slot growth
        // grows device state; letting it run during that window would fight the saved recovery
        // baseline and can keep the restore plan from ever settling.
        if (wddm_governor_active_ || wddm_recovery_.recovery_pending()) {
            state_grow_priority_ = false;
            return false;
        }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock()) { return false; }
        std::unique_lock queue(queue_mutex_);
        if (pending_.empty()) {
            state_grow_priority_ = false;
            return false;
        }
        const auto active = instance_.program->state_image_active_base_slots();
        const auto max_slots = instance_.program->state_image_max_base_slots();
        const bool state_ec_dynamic = state_ec_dynamic_eligible_;
        if (!state_ec_dynamic && !resident_empty()) {
            state_grow_priority_ = false;
            return false;
        }
        if (state_ec_dynamic && !resident_empty() &&
            !instance_.program->state_image_active_resize_preserves_decode_graphs()) {
            state_grow_priority_ = false;
            return false;
        }
        const auto demand_max_slots =
            state_ec_dynamic ? std::min(max_slots, max_concurrency_) : max_slots;
        if (active == 0 || demand_max_slots == 0 || active >= demand_max_slots) {
            state_grow_priority_ = false;
            return false;
        }
        const auto mode = static_cast<ninfer::ControllerMode>(
            models::text_arch::execution::policy_controller().mode);
        // task-85: compute the queued target BEFORE the old "no held decision/capture" gate.
        // Host-backed checkpoint replicas will be dropped by the normal grow path; subtract
        // them from the preliminary occupancy so they do not fake a state demand. Device-only
        // retained checkpoints and resident lanes stay counted.
        const std::uint32_t occupied_now =
            instance_.program->state_image_device_occupied_base_slots();
        const std::uint32_t droppable_host =
            state_ec_dynamic
                ? instance_.program->state_image_droppable_checkpoint_device_replicas()
                : 0U;
        const std::uint32_t occupied_after_host_drop =
            occupied_now > droppable_host ? occupied_now - droppable_host : 0U;
        const auto priority_demand =
            state_ec_dynamic
                ? models::text_arch::execution::state_ec_active_admission_demand(
                      demand_max_slots, active, occupied_after_host_drop,
                      static_cast<std::uint32_t>(pending_.size()))
                : models::text_arch::execution::admission_pre_state_image_demand(
                      max_slots, active, static_cast<std::uint32_t>(pending_.size()),
                      wddm_governor_active_);
        const auto priority_target =
            models::text_arch::execution::state_image_slot_target(priority_demand, mode);
        if (priority_target <= active) {
            state_grow_priority_ = false;
            return false;
        }
        // A grow is genuinely wanted for queued demand. Defer admission starts and resolve any
        // pending decision/capture/context wait before doing the need-based EC trade.
        state_grow_priority_ = true;
        if (!resolve_state_grow_priority_blockers(active, priority_target)) {
            return false;
        }
        if (pending_.empty()) {
            state_grow_priority_ = false;
            return false;
        }
        if (state_ec_dynamic) {
            // task-74: host-backed checkpoint Device replicas are unreferenced cache; dropping
            // them first (Host authoritative) frees real StateImage slots for the queued
            // requests, including while resident lanes stay live. Device-only retained
            // checkpoints and live resident state handles are never dropped.
            const std::uint32_t dropped =
                instance_.program->drop_checkpoint_state_image_device_replicas(
                    std::numeric_limits<std::uint32_t>::max());
            if (dropped != 0) {
                std::fprintf(stderr,
                             "[state-slot-major] state grow cleanup: dropped %u host-backed "
                             "checkpoint device StateImage replica(s); Host replicas retained\n",
                             dropped);
                std::fflush(stderr);
            }
        }
        const auto demand =
            state_ec_dynamic
                ? models::text_arch::execution::state_ec_active_admission_demand(
                      demand_max_slots, active,
                      instance_.program->state_image_device_occupied_base_slots(),
                      static_cast<std::uint32_t>(pending_.size()))
                : models::text_arch::execution::admission_pre_state_image_demand(
                      max_slots, active, static_cast<std::uint32_t>(pending_.size()),
                      wddm_governor_active_);
        const auto target_slots =
            models::text_arch::execution::state_image_slot_target(demand, mode);
        if (target_slots <= active) {
            state_grow_priority_ = false;
            return false;
        }
        // R4b: a compact index bucket crossing needs its own peak allocation (net delta + one old
        // layer) in addition to the StateImage tail. Reserve it in the same need/EC reclaim so
        // the grow never runs the device out of memory mid-migration.
        const std::uint64_t index_grow_need =
            state_ec_index_growth_need_device_bytes(target_slots);
        const bool index_rows_change =
            instance_.program->qsa_index_rows_would_change_for_lanes(target_slots);
        const std::uint64_t index_host_grow_need =
            state_ec_index_growth_need_host_bytes(target_slots);
        if (index_host_grow_need != 0) {
            const std::uint64_t host_available = available_physical_bytes();
            const std::uint64_t host_need = index_host_grow_need + (1024ULL << 20);
            if (host_available != UINT64_MAX && host_available < host_need) {
                state_grow_priority_ = false;
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow deferred: mapped-host QSA "
                             "index needs %llu MiB (incl. 1 GiB reserve), host_available=%llu "
                             "MiB (active=%u target=%u queued=%zu)\n",
                             static_cast<unsigned long long>(host_need >> 20),
                             static_cast<unsigned long long>(
                                 host_available == UINT64_MAX ? ~0ULL : host_available >> 20),
                             active, target_slots, pending_.size());
                std::fflush(stderr);
                return false;
            }
        }
        if (state_ec_dynamic) {
            // Protect the post-grow free budget for the demand that triggered this grow until
            // it drains. Low-concurrency idle samples clear this and can still grow EC.
            models::text_arch::execution::policy_controller()
                .set_pool_headroom_burst_hold(true);
        }
        // task-70/72: return unused cached graph-pool blocks before measuring what the grow
        // actually needs (live graph allocations stay). This does not substitute for the
        // need-based EC reclaim below.
        if (state_ec_dynamic) {
            instance_.program->trim_cuda_graph_memory_for_idle();
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            state_grow_priority_ = false;
            return false;
        }

        std::size_t plan_reserve = 0;
        models::text_arch::execution::StateImageElasticPlan plan;
        double state_ec_pool_floor_mb = 0.0;
        if (!state_ec_dynamic) {
            // Legacy admission path (non-elastic/dynamic-disabled scenes): EC is never traded.
            plan_reserve =
                models::text_arch::execution::state_image_grow_reserve_bytes(
                    false, wddm_governor_enabled_ ? wddm_high_mib_ : 1000.0,
                    static_cast<std::size_t>(
                        instance_.program->state_image_shard_staging_bytes()),
                    static_cast<std::size_t>(pending_.size()),
                    static_cast<std::size_t>(max_concurrency_));
            plan = models::text_arch::execution::plan_state_image_elastic(
                demand, mode, instance_.program->state_image_bytes_per_base_slot(),
                free_bytes, /*qsa_releasable_bytes=*/0U, /*expert_releasable_bytes=*/0U,
                plan_reserve + index_grow_need);
            if (!plan.grow) {
                state_grow_priority_ = false;
                return false;
            }
        } else {
            // task-72 need-based EC reclaim. Target state T comes from the real queued demand;
            // release only the measured deficit and allow EC to go below its startup baseline.
            // QSA is never part of this trade.
            withdraw_pending_pool_growth_for_state();
            const double wddm_high =
                wddm_governor_enabled_ ? wddm_high_mib_ : 1000.0;
            const double wddm_low =
                wddm_governor_enabled_ ? wddm_low_mib_ : wddm_high;
            const double reserve_high =
                models::text_arch::execution::state_ec_grow_wddm_high_mib(
                    wddm_high, wddm_low);
            plan_reserve =
                models::text_arch::execution::state_image_grow_reserve_bytes(
                    true, reserve_high,
                    static_cast<std::size_t>(
                        instance_.program->state_image_shard_staging_bytes()),
                    static_cast<std::size_t>(pending_.size()),
                    static_cast<std::size_t>(max_concurrency_));
            const std::uint64_t slot_bytes =
                instance_.program->state_image_bytes_per_base_slot();
            const std::uint64_t need_bytes =
                static_cast<std::uint64_t>(target_slots - active) * slot_bytes +
                index_grow_need;
            state_ec_pool_floor_mb = std::max(
                wddm_pool_floor_mib_, instance_.adaptive_pool_floor_mib());
            const std::uint64_t floor_bytes = static_cast<std::uint64_t>(
                std::ceil(state_ec_pool_floor_mb * 1048576.0));
            // If even shrinking EC all the way to the safe floor cannot create the required
            // free bytes, do not release graphs or mutate anything: defer cleanly.
            const std::uint64_t shrinkable_bytes =
                instance_.expert_pool_capacity() > floor_bytes
                    ? instance_.expert_pool_capacity() - floor_bytes
                    : 0U;
            if (need_bytes > free_bytes + shrinkable_bytes ||
                plan_reserve > free_bytes + shrinkable_bytes - need_bytes) {
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow deferred: active=%u queued=%u "
                             "target=%u need=%llu free=%zu reserve=%zu floor=%.0f "
                             "(even EC at the safe floor cannot cover the need; QSA untouched)\n",
                             active, static_cast<unsigned>(pending_.size()), target_slots,
                             static_cast<unsigned long long>(need_bytes), free_bytes,
                             plan_reserve, state_ec_pool_floor_mb);
                std::fflush(stderr);
                state_grow_priority_ = false;
                return false;
            }
            // Graph release is deferred-recapture: resize EC without recapturing, grow state,
            // then recapture once under the final pool/state geometry (new tail slots are then
            // available for the capture dry run even when all old slots were retained).
            bool graphs_released_for_reclaim = false;
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                    state_grow_priority_ = false;
                    return false;
                }
                const double current_pool_mb =
                    static_cast<double>(instance_.expert_pool_capacity() >> 20);
                double target_pool_mb =
                    models::text_arch::execution::state_ec_need_reclaim_target_pool_mb(
                        current_pool_mb, need_bytes, free_bytes, plan_reserve,
                        state_ec_pool_floor_mb);
                if (target_slots >= state_ec_high_water_slots_) {
                    // task-82: a grow reaching the observed StateImage high-water mark consumes
                    // the low-state free slack. Restore the default/baseline EC ceiling before
                    // the state grow, even if free bytes alone would have allowed the grow
                    // without a reclaim. This keeps state8 true-8 safe (and is a no-op for C4,
                    // whose default ceiling is already the VMM ceiling).
                    const double baseline_mb =
                        static_cast<double>(state_ec_base_pool_bytes_) / 1048576.0;
                    const double vmm_mb =
                        static_cast<double>(state_ec_vmm_pool_limit_bytes_) / 1048576.0;
                    const double highwater_ceiling_mb =
                        models::text_arch::execution::state_ec_highwater_pool_ceiling_mb(
                            state_ec_default_pool_ceiling_mb_, baseline_mb, vmm_mb);
                    const double highwater_target_mb = std::floor(highwater_ceiling_mb);
                    if (target_pool_mb > highwater_target_mb + 0.5) {
                        std::fprintf(stderr,
                                     "[state-slot-major] state<->EC highwater re-baseline: "
                                     "expert pool target %.0f -> %.0f MiB (state target=%u "
                                     "reaches highwater=%u; baseline safety)\n",
                                     target_pool_mb, highwater_target_mb, target_slots,
                                     state_ec_high_water_slots_);
                        std::fflush(stderr);
                        target_pool_mb = highwater_target_mb;
                    }
                }
                if (target_pool_mb >= current_pool_mb - 0.5) { break; }
                if (!graphs_released_for_reclaim) {
                    if (!instance_.program->release_decode_graphs_for_memory()) {
                        state_grow_priority_ = false;
                        return false;
                    }
                    instance_.expert_pool_pinned = false;
                    models::text_arch::execution::discard_layer_graph_captures();
                    graphs_released_for_reclaim = true;
                }
                const auto pool_before = instance_.expert_pool_capacity();
                const std::uint64_t target_pool_ceil_mb = static_cast<std::uint64_t>(
                    std::ceil(target_pool_mb));
                const std::uint64_t target_bytes = target_pool_ceil_mb << 20;
                try {
                    device_.synchronize();
                    const auto pool_after = instance_.resize_expert_pool(
                        target_bytes, /*allow_graph_release=*/false);
                    pending_pool_resize_mb_.store(0.0, std::memory_order_release);
                    pending_pool_resize_lease_retries_ = 0;
                    const double before_mb = static_cast<double>(pool_before >> 20);
                    const double after_mb = static_cast<double>(pool_after >> 20);
                    models::text_arch::execution::param_bus().note_value(
                        "expert_pool_mb", after_mb);
                    models::text_arch::execution::policy_controller()
                        .note_pool_state_ec_reclaim(before_mb, after_mb);
                    models::text_arch::execution::policy_controller()
                        .reset_prefill_merge_epoch(
                            "state-EC need reclaim + admission-pre state grow");
                    const std::uint64_t required = need_bytes + plan_reserve;
                    const std::uint64_t deficit =
                        required > free_bytes ? required - free_bytes : 0U;
                    std::fprintf(stderr,
                                 "[state-slot-major] state<->EC reclaim expert pool %.0f -> %.0f MiB "
                                 "(need-based before state grow; active=%u target=%u queued=%zu "
                                 "need=%llu reserve=%zu free_before=%zu deficit=%llu "
                                 "target_pool=%.0f floor=%.0f)\n",
                                 before_mb, after_mb, active, target_slots,
                                 pending_.size(),
                                 static_cast<unsigned long long>(need_bytes), plan_reserve,
                                 free_bytes, static_cast<unsigned long long>(deficit),
                                 static_cast<double>(target_pool_ceil_mb),
                                 state_ec_pool_floor_mb);
                    std::fflush(stderr);
                    if (pool_after >= pool_before) { break; }
                } catch (const std::exception& error) {
                    // No live request exists; the released graphs must not leave decode dead if
                    // the reclaim itself refused. Rebuild them under the current geometry.
                    if (graphs_released_for_reclaim &&
                        instance_.program->decode_graphs_released()) {
                        instance_.expert_pool_pinned =
                            instance_.program->recapture_decode_graphs_for_memory();
                    }
                    std::fprintf(stderr,
                                 "[state-slot-major] state<->EC need reclaim deferred: %s (pool "
                                 "stays %.0f MiB, active=%u target=%u queued=%zu)\n",
                                 error.what(),
                                 static_cast<double>(instance_.expert_pool_capacity() >> 20),
                                 active, target_slots,
                                 pending_.size());
                    std::fflush(stderr);
                    state_grow_priority_ = false;
                    return false;
                }
            }
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                state_grow_priority_ = false;
                return false;
            }
            plan = models::text_arch::execution::plan_state_image_elastic(
                demand, mode, slot_bytes, free_bytes, /*qsa_releasable_bytes=*/0U,
                /*expert_releasable_bytes=*/0U, plan_reserve + index_grow_need);
            if (!plan.grow) {
                if (graphs_released_for_reclaim &&
                    instance_.program->decode_graphs_released()) {
                    instance_.expert_pool_pinned =
                        instance_.program->recapture_decode_graphs_for_memory();
                }
                state_grow_priority_ = false;
                return false;
            }
        }
        if (!plan.feasible) {
            if (state_ec_dynamic) {
                if (instance_.program->decode_graphs_released()) {
                    instance_.expert_pool_pinned =
                        instance_.program->recapture_decode_graphs_for_memory();
                }
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow deferred: active=%u queued=%u "
                             "target=%u need=%zu free=%zu reserve=%zu avail=%zu (free headroom "
                             "insufficient at current EC state; QSA untouched)\n",
                             active, static_cast<unsigned>(pending_.size()), plan.target_slots,
                             plan.bytes_needed, free_bytes, plan_reserve, plan.bytes_free);
            } else {
                std::fprintf(stderr,
                             "[state-slot-major] admission-pre grow deferred: active=%u queued=%u "
                             "target=%u need=%zu free=%zu reserve=%zu avail=%zu (free headroom "
                             "insufficient; QSA/EC release is disabled)\n",
                             active, static_cast<unsigned>(pending_.size()), plan.target_slots,
                             plan.bytes_needed, free_bytes, plan_reserve, plan.bytes_free);
            }
            std::fflush(stderr);
            state_grow_priority_ = false;
            return false;
        }
        if (index_rows_change) {
            // R4b: entering a larger compact-index bucket is a QSA geometry epoch change.
            // Invalidate retained checkpoints/prefix entries before the graph release/migration.
            resources_.release_retained_cache_for_geometry(*instance_.program);
            std::fprintf(stderr,
                         "[state-slot-major] admission-pre grow: QSA compact index geometry epoch "
                         "change active=%u target=%u; retained checkpoint/prefix cache entries "
                         "invalidated\n",
                         active, target_slots);
            std::fflush(stderr);
        }
        device_.synchronize();
        if (!instance_.program->release_decode_graphs_for_memory()) {
            state_grow_priority_ = false;
            return false;
        }
        models::text_arch::execution::discard_layer_graph_captures();
        bool resized = false;
        try {
            resized = instance_.program->resize_state_image_slots(plan.target_slots);
        } catch (const std::exception& error) {
            // R4b: Program rolled the StateImage back when its compact-index migration failed.
            // Rebuild the graphs under the unchanged geometry (or defer the recapture), release
            // the grow priority and let the queued requests retry with backoff.
            const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
            note_recapture_pending_if_released(graphed);
            if (state_ec_dynamic) { instance_.expert_pool_pinned = graphed; }
            state_grow_priority_ = false;
            std::fprintf(stderr,
                         "[state-slot-major] admission-pre grow failed: %s (state/index kept at "
                         "active=%u target=%u; queued=%zu; graphs=%s)\n",
                         error.what(), active, plan.target_slots, pending_.size(),
                         graphed ? "recaptured" : "pending/eager");
            std::fflush(stderr);
            return false;
        }
        if (resized) {
            // The StateImage resize released the families. Rebuild them under the final layout;
            // the recapture rebuilds the permanent host-leg partition first so the capture warm-up
            // does not enter the dynamic split path's in-capture stream synchronise.
            const bool recaptured =
                instance_.program->recapture_decode_graphs_for_memory();
            note_recapture_pending_if_released(recaptured);
            if (state_ec_dynamic) { instance_.expert_pool_pinned = recaptured; }
            if (state_ec_dynamic) {
                state_ec_last_state_change_ms_ = monotonic_ms();
                state_ec_peak_window_start_ms_ = state_ec_last_state_change_ms_;
                state_ec_peak_demand_ = 0;
                state_ec_low_demand_since_ms_ = state_ec_last_state_change_ms_;
                refresh_state_ec_pool_credit();
            }
            models::text_arch::execution::policy_controller().reset_prefill_merge_epoch(
                "state-image admission-pre grow");
            state_grow_priority_ = false;
            state_grow_blocked_reason_.clear();
            state_grow_blocked_log_ms_ = 0;
            request_admission_check();
        }
        if (!resized) { state_grow_priority_ = false; }
        std::fprintf(stderr,
                     "[state-slot-major] admission-pre grow active=%u->%u queued=%u free=%zu "
                     "reserve=%zu qsa_release=%zu expert_release=%zu\n",
                     active, resized ? plan.target_slots : active,
                     static_cast<unsigned>(pending_.size()), free_bytes, plan_reserve,
                     plan.qsa_release_bytes, plan.expert_release_bytes);
        std::fflush(stderr);
        return resized;
    }

    // The worker's own scheduling point: apply a parked pool target while idle. Runs OUTSIDE
    // execution_mutex_ on purpose - any_inflight()'s try-lock must be able to see the queue, and
    // the worker must not hold the very lock the contract probes. A refusal is logged and the
    // bus is noted back to the pre-step capacity; it is never bypassed.
    void apply_pending_pool_resize() {
        // Loop-runtime WDDM pressure may have no pool shrink pending (pool shrink is intentionally
        // skipped there); still consume the idle cache-invalidation request. If an expert shrink
        // is pending, resize_expert_pool_checked() below performs the drop under the same locks.
        if (wddm_force_cache_drop_.load(std::memory_order_acquire) &&
            pending_pool_resize_mb_.load(std::memory_order_acquire) <= 0.0) {
            if (release_retained_context_checked()) {
                wddm_force_cache_drop_.store(false, std::memory_order_release);
                // task-92: the pressure entry no longer parks a shrink before this drop. Refresh
                // the free sample here so the next governor tick decides pool shrink / QSA
                // pressure from the post-drop number instead of the pre-drop free=0.0 sample.
                refresh_device_free_sample_after_resize();
                wddm_low_count_ = 0;
                std::fprintf(stderr,
                             "[wddm-governor] retained cache drop complete: free=%.1fMiB "
                             "(low=%.0f high=%.0f); pressure shrink/QSA are gated on this fresh "
                             "sample\n",
                             wddm_free_mib_, wddm_low_mib_, wddm_high_mib_);
                std::fflush(stderr);
            }
        }
        apply_pending_expert_pool_resize();
        apply_pending_kv_resize();
        apply_pending_qsa_resize();
        apply_state_profile_qsa_resize();
        apply_adaptive_hot_set_at_idle();
        apply_pending_vision_recapture();
        apply_pending_wddm_recovery();
    }

    // --- WDDM pressure recovery state machine (worker thread) --------------------------------
    //
    // Pressure entry saves the pre-pressure geometry once; pressure release re-enters this at the
    // worker's idle scheduling points until the pool, QSA host tier, static seat replan and decode
    // graph state are all back at the saved baseline. Every mutation walks the same idle contract
    // as the pressure shrink (execution+queue locks, device synchronize, no live request), so a
    // busy engine simply leaves the step pending. Failed steps back off but the baseline is kept,
    // which is what makes the recovery retryable instead of a second one-way downgrade.
    void wddm_note_recovery_failure(const char* step, const std::string& why) {
        ++wddm_recovery_failures_;
        const std::uint32_t exponent =
            std::min<std::uint32_t>(wddm_recovery_failures_, 7U) - 1U;
        const std::uint64_t delay_ms =
            std::min<std::uint64_t>(60000, 1000ULL << std::min<std::uint32_t>(exponent, 6U));
        wddm_recovery_retry_at_ms_ = monotonic_ms() + delay_ms;
        std::fprintf(stderr,
                     "[wddm-governor] recovery step '%s' deferred: %s; retry in %.0f s at the "
                     "next idle window (baseline kept)\n",
                     step, why.c_str(), static_cast<double>(delay_ms) / 1000.0);
        std::fflush(stderr);
        publish_control_state(nullptr, 0);
    }

    // Recapture whole-step decode graphs under geometry that has already been restored. The idle
    // contract is entered here because this path is not reached through a resize entry point;
    // repivot rebuilds the permanent host-leg partition from the current seat plan first, and the
    // Program owns the capture families. No Program internals are edited from EngineCore.
    [[nodiscard]] bool wddm_recapture_decode_graphs_checked() {
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            throw std::logic_error(
                "WDDM decode graph recovery requires an idle engine (execution round holds it)");
        }
        std::unique_lock queue(queue_mutex_);
        IdleVerdict verdict = idle_state_held();
        if (!verdict.idle) {
            throw std::logic_error("WDDM decode graph recovery requires an idle engine: " +
                                   verdict.why);
        }
        device_.synchronize();
        verdict = idle_state_held();
        if (!verdict.idle) {
            throw std::logic_error(
                "WDDM decode graph recovery lost its idle window: " + verdict.why);
        }
        if (instance_.program == nullptr) { return true; }
        if (instance_.program->decode_graph_recapture_disabled()) {
            // graph-recovery's static-replan fix removes the only caller that set this flag.
            // If it is nevertheless still set, keep the baseline and make the stuck reason
            // explicit rather than silently reporting a recovered eager engine.
            std::fprintf(stderr,
                         "[wddm-governor] recovery recapture skipped: decode graph recapture is "
                         "still disabled by the program (baseline kept; one-way flag)\n");
            std::fflush(stderr);
            return false;
        }
        // task-96: a WDDM graph-only recovery has the same StateImage capture-slot requirement as
        // every other runtime recapture. Open a slot under the already-held idle contract first;
        // if none can be freed, throw so the caller records wddm_note_recovery_failure with the
        // explicit reason and defers with backoff instead of letting prepare_graphs ->
        // reserve_reset throw std::bad_alloc.
        if (instance_.program->decode_graphs_released() &&
            !instance_.program->state_image_recapture_slot_available() &&
            !release_state_image_capture_slot_locked("WDDM recovery graph recapture")) {
            char detail[256];
            std::snprintf(detail, sizeof detail,
                          "WDDM decode graph recovery: no reservable StateImage capture slot "
                          "(active=%u/%u device_occupied=%u host_droppable=%u)",
                          instance_.program->state_image_active_base_slots(),
                          instance_.program->state_image_max_base_slots(),
                          instance_.program->state_image_device_occupied_base_slots(),
                          instance_.program->state_image_droppable_checkpoint_device_replicas());
            throw std::logic_error(detail);
        }
        models::text_arch::execution::discard_layer_graph_captures();
        instance_.program->repivot_experts_for_pool_resize();
        const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
        if (graphed) {
            instance_.expert_pool_pinned = true;
        } else if (instance_.program->decode_graphs_released()) {
            // The families are gone: the captured decode path no longer pins the pool offsets.
            instance_.expert_pool_pinned = false;
        }
        log_resize_verdict("wddm graph recovery", graphed ? "accepted" : "deferred",
                           graphed ? "whole-step decode graphs recaptured under the restored "
                                     "pool/QSA geometry"
                                   : "recapture returned false; decode stays eager, baseline kept");
        return graphed;
    }

    // One restore step per idle scheduling point, in the order the geometry depends on:
    //   pool -> QSA host tier -> decode graphs.
    // The pool grow goes through resize_expert_pool_checked(..., allow_graph_release=true) so the
    // static host seats are replanned from the saved profile rows and repivoted (and, with the
    // recapture fix, the graph families are rebuilt inside the same idle contract). Retention of
    // the LMCache/prefix context is deliberate: drop_retained_context stays false during recovery.
    void apply_pending_wddm_recovery() {
        if (!wddm_recovery_.recovery_pending() || wddm_governor_active_) { return; }
        if (wddm_recovery_retry_at_ms_ != 0 && monotonic_ms() < wddm_recovery_retry_at_ms_) {
            return;
        }
        const auto now = wddm_pressure_snapshot();
        const auto plan = wddm_recovery_.plan_restore(now);
        if (now.graphs_released && instance_.expert_pool_pinned) {
            instance_.expert_pool_pinned = false;
        }
        if (plan.empty()) {
            const bool had_static = wddm_recovery_.baseline().static_seats;
            if (!wddm_recovery_.finish_restore(now)) { return; }
            wddm_recovery_retry_at_ms_ = 0;
            wddm_recovery_failures_ = 0;
            std::fprintf(stderr,
                         "[wddm-governor] pressure recovery complete: pool=%.0f MiB, QSA slots=%d "
                         "window=%llu, decode graphs=%s%s\n",
                         static_cast<double>(now.pool_bytes) / 1048576.0, now.qsa_slots,
                         static_cast<unsigned long long>(now.qsa_window_blocks),
                         now.graphs_released ? "eager" : "captured",
                         (had_static && !now.static_seats)
                             ? " (static host seats stayed on the dynamic fallback: replan did "
                               "not restore the baseline seat plan)"
                             : "");
            std::fflush(stderr);
            publish_control_state(nullptr, 0);
            return;
        }
        if (plan.restore_pool) {
            // task-96: WDDM pool recovery recaptures whole-step graphs inside
            // resize_expert_pool_checked. Completed-request checkpoints can fill every StateImage
            // base device slot while the engine is idle; open a reservable capture slot first
            // and, if impossible, defer with the recovery failure backoff (never call recapture
            // and risk a StateImage reserve_reset bad_alloc).
            bool idle_lost = false;
            if (instance_.program == nullptr ||
                !open_state_image_capture_slot_idle("WDDM recovery restore expert pool",
                                                    &idle_lost)) {
                if (idle_lost) {
                    wddm_note_recovery_failure(
                        "restore expert pool",
                        "deferred: engine lost its idle window while opening a StateImage capture "
                        "slot");
                } else {
                    char detail[320];
                    std::snprintf(
                        detail, sizeof detail,
                        "no reservable StateImage capture slot (active=%u/%u device_occupied=%u "
                        "host_droppable=%u; recovery deferred with backoff)",
                        instance_.program != nullptr
                            ? instance_.program->state_image_active_base_slots()
                            : 0U,
                        instance_.program != nullptr
                            ? instance_.program->state_image_max_base_slots()
                            : 0U,
                        instance_.program != nullptr
                            ? instance_.program->state_image_device_occupied_base_slots()
                            : 0U,
                        instance_.program != nullptr
                            ? instance_.program->state_image_droppable_checkpoint_device_replicas()
                            : 0U);
                    wddm_note_recovery_failure("restore expert pool", detail);
                }
                return;
            }
            try {
                const auto before = instance_.expert_pool_capacity();
                const auto after = resize_expert_pool_checked(
                    plan.pool_bytes, /*allow_graph_release=*/true,
                    /*drop_retained_context=*/false);
                models::text_arch::execution::discard_layer_graph_captures();
                models::text_arch::execution::param_bus().note_value(
                    "expert_pool_mb", static_cast<double>(after >> 20));
                if (after != plan.pool_bytes) {
                    wddm_note_recovery_failure(
                        "restore expert pool",
                        "resize returned " + std::to_string(after >> 20) + " MiB instead of the "
                        "baseline " + std::to_string(plan.pool_bytes >> 20) + " MiB");
                    return;
                }
                wddm_recovery_retry_at_ms_ = 0;
                wddm_recovery_failures_ = 0;
                ++wddm_pool_restores_;
                const bool static_seats_now = wddm_pressure_snapshot().static_seats;
                std::fprintf(stderr,
                             "[wddm-governor] recovery: expert pool %.0f -> %.0f MiB restored to "
                             "the pre-pressure baseline %.0f MiB (idle contract; %s; retained "
                             "prefix/context kept)\n",
                             static_cast<double>(before) / 1048576.0,
                             static_cast<double>(after) / 1048576.0,
                             static_cast<double>(plan.pool_bytes) / 1048576.0,
                             static_seats_now ? "static host seats replanned and repivoted"
                                              : "static host seats stayed on dynamic fallback");
                std::fflush(stderr);
                publish_control_state(nullptr, 0);
            } catch (const std::exception& error) {
                wddm_note_recovery_failure("restore expert pool", error.what());
            }
            return;
        }
        if (plan.restore_qsa) {
            try {
                const auto report = resize_qsa_stream_capacity_checked(
                    plan.qsa_slots, plan.qsa_window_blocks,
                    /*drop_retained_context=*/false);
                if (!report.enabled) {
                    wddm_note_recovery_failure(
                        "restore QSA host tier",
                        "the model no longer reports an enabled streamed QSA tensor tier");
                    return;
                }
                if (report.refused_ssd) {
                    wddm_note_recovery_failure(
                        "restore QSA host tier",
                        "sparse SSD backing refused growth; previous QSA geometry kept slots=" +
                            std::to_string(report.slots_after) + " window=" +
                            std::to_string(report.window_blocks_after_min));
                    return;
                }
                if (report.slots_after != plan.qsa_slots ||
                    report.window_blocks_after_min != plan.qsa_window_blocks) {
                    wddm_note_recovery_failure(
                        "restore QSA host tier",
                        "resize settled at slots=" + std::to_string(report.slots_after) +
                            " window=" + std::to_string(report.window_blocks_after_min) +
                            " instead of the baseline slots=" +
                            std::to_string(plan.qsa_slots) + " window=" +
                            std::to_string(plan.qsa_window_blocks));
                    return;
                }
                qsa_resize_backoff_until_ms_ = 0;
                wddm_recovery_retry_at_ms_ = 0;
                wddm_recovery_failures_ = 0;
                ++wddm_qsa_restores_;
                std::fprintf(stderr,
                             "[wddm-governor] recovery: QSA host tier slots %d -> %d, window "
                             "%llu -> %llu restored to the pre-pressure baseline (idle contract; "
                             "retained prefix/context kept)\n",
                             report.slots_before, report.slots_after,
                             static_cast<unsigned long long>(report.window_blocks_before_min),
                             static_cast<unsigned long long>(report.window_blocks_after_min));
                std::fflush(stderr);
                publish_control_state(nullptr, 0);
            } catch (const std::exception& error) {
                wddm_note_recovery_failure("restore QSA host tier", error.what());
            }
            return;
        }
        // Geometry is back at the baseline; only the decode graph state remains. Re-enable is
        // owned by the Program after graph-recovery (the flag is never set any more); the guard in
        // wddm_recapture_decode_graphs_checked keeps the failure visible if that regresses.
        try {
            if (wddm_recapture_decode_graphs_checked()) {
                wddm_recovery_retry_at_ms_ = 0;
                wddm_recovery_failures_ = 0;
                ++wddm_graph_restores_;
                models::text_arch::execution::param_bus().note_value("graph_on", 1.0);
                std::fprintf(stderr,
                             "[wddm-governor] recovery: whole-step decode graphs recaptured under "
                             "the restored pool/QSA geometry\n");
                std::fflush(stderr);
                publish_control_state(nullptr, 0);
            } else {
                wddm_note_recovery_failure(
                    "recapture decode graphs",
                    "recapture did not complete; decode stays eager and recovery remains pending");
            }
        } catch (const std::exception& error) {
            wddm_note_recovery_failure("recapture decode graphs", error.what());
        }
    }

    void apply_pending_vision_recapture() {
        if (!vision_recapture_pending_.load(std::memory_order_acquire)) { return; }
        if (instance_.program && instance_.program->decode_graph_recapture_disabled()) {
            vision_recapture_pending_.store(false, std::memory_order_release);
            std::fprintf(stderr,
                         "[vision-reclaim] deferred graph recapture skipped: static host seats "
                         "were replanned for the smaller pool; decode stays eager until restart\n");
            std::fflush(stderr);
            return;
        }
        try {
            // Re-enter the normal idle pool-resize contract with the current target: this
            // repivots and recaptures under execution+queue locks after proving outstanding==0.
            // A target equal to the current capacity performs no size change.
            (void)resize_expert_pool_checked(
                instance_.expert_pool_capacity(), /*allow_graph_release=*/true,
                /*drop_retained_context=*/true);
            vision_recapture_pending_.store(false, std::memory_order_release);
            if (instance_.program && instance_.program->decode_graphs_released()) {
                std::fprintf(stderr,
                             "[vision-reclaim] deferred graph recapture failed at idle window; "
                             "decode stays eager until restart\n");
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[vision-reclaim] deferred graph recapture completed at idle window\n");
                std::fflush(stderr);
            }
        } catch (const std::exception& error) {
            // Busy window: keep the flag so the next idle scheduling point retries. Graphs stay
            // released/eager until then.
            std::fprintf(stderr,
                         "[vision-reclaim] deferred graph recapture not idle (%s); retry later\n",
                         error.what());
            std::fflush(stderr);
        }
    }

    // Task-11 adaptive hot set (docs section 238). Runs only from the worker's idle scheduling
    // point, with the same execution+queue lock discipline as the WDDM resize. The host seat list
    // changes first (same seat count), then retained contexts/prefixes and whole-step graphs are
    // invalidated, the tier is repivoted and (q4native) recaptured. No live request is touched.
    void apply_adaptive_hot_set_at_idle() {
        const char* q4x_diag_env = std::getenv("NINFER_Q4X_LEARN_DIAG");
        const bool q4x_diag =
            q4x_diag_env != nullptr && *q4x_diag_env != '\0' &&
            std::strcmp(q4x_diag_env, "0") != 0;
        const bool hot_pending = ninfer::expert_profile_runtime_pending();
        if (!ninfer::expert_route_adaptive_enabled() && !hot_pending) return;
        const auto adaptive_selection = ninfer::expert_profile_selection();
        const bool seeded_startup = adaptive_selection.phase == "profiled" &&
                                    adaptive_selection.policy == "auto-seed";
        if (adaptive_prompt_tokens_.load(std::memory_order_acquire) == 0 && !seeded_startup &&
            !hot_pending) {
            return;
        }
        std::lock_guard serialize(resize_mutex_);
        std::unique_lock execution(execution_mutex_, std::defer_lock);
        if (!execution.try_lock_for(std::chrono::milliseconds(80))) {
            if (q4x_diag) {
                std::fprintf(stderr, "[q4x-learn] idle skip: execution_mutex_trylock_timeout\n");
                std::fflush(stderr);
            }
            return;
        }
        std::unique_lock queue(queue_mutex_);
        const IdleVerdict verdict = idle_state_held();
        if (!verdict.idle || !instance_.program) {
            if (q4x_diag) {
                std::fprintf(stderr, "[q4x-learn] idle skip: %s\n",
                             !instance_.program ? "no_program" : "not_idle");
                std::fflush(stderr);
            }
            return;
        }
        device_.synchronize();
        const auto tokens = adaptive_prompt_tokens_.load(std::memory_order_acquire);
        const std::string bucket =
            tokens != 0 ? std::string(expert_profile_bucket_name(tokens))
                        : adaptive_selection.bucket.empty() ? std::string("4k")
                                                            : adaptive_selection.bucket;
        const auto now_ms = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        const auto idle_t0 = std::chrono::steady_clock::now();
        const std::uint32_t running_peak =
            adaptive_active_lane_peak_.exchange(0, std::memory_order_acq_rel);
        // R2 follows the controller's CURRENT dynamic StateImage lane count, not the configured
        // C4/C8 ceiling and not a fixed constant. The running-request peak is only the fallback
        // for paths without an elastic state-image store.
        const std::uint32_t state_lanes = instance_.program->state_image_active_base_slots();
        const bool lanes_from_state = state_lanes != 0;
        const std::uint32_t active_lanes =
            lanes_from_state ? state_lanes : std::max<std::uint32_t>(1U, running_peak);
        const bool changed = instance_.apply_adaptive_hot_set_state_machine(
            bucket, now_ms, static_cast<int>(active_lanes), static_cast<int>(running_peak),
            lanes_from_state);
        const auto idle_t1 = std::chrono::steady_clock::now();
        if (!changed) {
            if (q4x_diag) {
                std::fprintf(stderr,
                             "[q4x-learn] idle nochange state_machine_ms=%.3f prompt_tokens=%u "
                             "profile=%s\n",
                             std::chrono::duration<double, std::milli>(idle_t1 - idle_t0).count(),
                             tokens, ninfer::expert_profile_selection().profile.c_str());
                std::fflush(stderr);
            }
            return;
        }
        // Adaptive hot-set transitions (prompt-warm, route-counts, dynamic-resident) change
        // only expert seat placement; KV/state prefix checkpoints do not depend on expert
        // seats. Preserve retained contexts for these seat-only transitions so the next
        // same-prefix request can still hit its cache (R1-1b/prompt-warm precedent; task43
        // route-counts must not turn the following turn into a full re-prefill). Explicit
        // fallback/dynamic://fallback and WDDM pressure still release all resources.
        const std::string transition_profile = ninfer::expert_profile_selection().profile;
        const bool seat_only_transition =
            transition_profile.rfind("adaptive://", 0) == 0;
        if (!seat_only_transition) {
            resources_.release_all(*instance_.program);
        }
        const auto idle_t2 = std::chrono::steady_clock::now();
        // A graph recapture dry run reserves a real Device StateImage base slot. A seat-only
        // transition preserves retained contexts, so an unreferenced DeviceOnly (or host-backed)
        // checkpoint replica can fill the set at this idle point; calling the recapture without
        // opening a slot first makes the dry run throw std::bad_alloc, leaves the engine eager
        // and only the deferred idle retry recovers. We already hold resize/execution/queue
        // locks and proved idle above, so use the locked cleaner directly
        // (open_state_image_capture_slot_idle would try to re-lock them).
        if (instance_.program->decode_graphs_enabled() &&
            instance_.program->state_image_elastic_enabled() &&
            !instance_.program->state_image_recapture_slot_available()) {
            (void)release_state_image_capture_slot_locked("hot-set idle transition");
        }
        instance_.program->release_decode_graphs_for_memory();
        models::text_arch::execution::discard_layer_graph_captures();
        const auto idle_t3 = std::chrono::steady_clock::now();
        instance_.program->repivot_experts_for_pool_resize();
        const auto idle_t4 = std::chrono::steady_clock::now();
        const bool graphed = instance_.program->recapture_decode_graphs_for_memory();
        note_recapture_pending_if_released(graphed);
        const auto idle_t5 = std::chrono::steady_clock::now();
        instance_.expert_pool_pinned = graphed;
        if (q4x_diag) {
            const auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[q4x-learn] idle apply state_machine_ms=%.3f resources_ms=%.3f "
                         "graph_ms=%.3f repivot_ms=%.3f recapture_ms=%.3f total_ms=%.3f "
                         "prompt_tokens=%u profile=%s prefix_cache=%s\n",
                         ms(idle_t0, idle_t1), ms(idle_t1, idle_t2), ms(idle_t2, idle_t3),
                         ms(idle_t3, idle_t4), ms(idle_t4, idle_t5), ms(idle_t0, idle_t5),
                         tokens, ninfer::expert_profile_selection().profile.c_str(),
                         seat_only_transition ? "preserved" : "released");
            std::fflush(stderr);
        }
        std::fprintf(stderr,
                     "[hot-set] idle state transition applied: prompt_tokens=%u bucket=%s "
                     "phase=%s profile=%s graphs=%s prefix_cache=%s\n",
                     tokens, bucket.c_str(),
                     ninfer::expert_profile_selection().phase.c_str(),
                     ninfer::expert_profile_selection().profile.c_str(),
                     graphed ? "recaptured" : "eager",
                     seat_only_transition ? "preserved" : "released");
        std::fflush(stderr);
    }

    void apply_pending_expert_pool_resize() {
        const double mb = pending_pool_resize_mb_.exchange(0.0, std::memory_order_acq_rel);
        if (mb <= 0.0) { return; }
        const double from_mb = static_cast<double>(instance_.expert_pool_capacity() >> 20);
        const auto target    = static_cast<std::uint64_t>(mb) << 20;
        try {
            // task-68: a pool growth releases the whole-step graphs and recaptures them under the
            // new geometry. Recapture needs at least one real Device StateImage slot for its dry
            // run (graphs.cpp). Retained local checkpoints can be Device-only, so there may be no
            // host-backed replica that can be dropped without losing the prefix. Refuse the pool
            // growth BEFORE resize_expert_pool releases the graphs; otherwise the capture throws
            // std::bad_alloc and the server is left eager until restart (task-67 C4). A later
            // idle state-tail cleanup frees the slot and the normal headroom retry applies.
            if (target > instance_.expert_pool_capacity() && instance_.program != nullptr &&
                instance_.program->state_image_elastic_enabled() &&
                !instance_.program->state_image_recapture_slot_available()) {
                // task-96: try the safe idle cleanup first (host-backed replica, then
                // unreferenced/unpinned DeviceOnly checkpoint) so a completed-request checkpoint
                // does not permanently refuse the growth; if no slot can be opened, keep the
                // existing explicit refusal (never call recapture -> reserve_reset bad_alloc).
                bool idle_lost = false;
                if (!open_state_image_capture_slot_idle("expert pool grow", &idle_lost)) {
                    throw std::logic_error(
                        idle_lost
                            ? "expert pool grow deferred: engine lost its idle window while opening "
                              "a StateImage capture slot"
                            : "expert pool grow requires a reservable StateImage capture slot; no "
                              "host-backed droppable or unreferenced DeviceOnly checkpoint replica "
                              "(idle tail cleanup pending)");
                }
            }
            // A controller pool step (headroom growth or a miss-score revert) can arrive while
            // whole-step decode graphs / static host seats still pin the old pool windows. The
            // idle contract above is already held: release those graphs, resize, replan the
            // static seats and recapture under the new geometry, exactly like the WDDM recovery
            // restore path. Without this, captured graphs turned every post-startup grow into a
            // permanent refusal and free device headroom could never be used. Retained context
            // is still dropped only by the WDDM pressure path.
            const auto after =
                resize_expert_pool_checked(target, /*allow_graph_release=*/true,
                                           /*drop_retained_context=*/wddm_governor_active_);
            const double after_mb = static_cast<double>(after >> 20);
            pending_pool_resize_lease_retries_ = 0;
            // task-90: if the resize left the whole-step graphs released (for example a
            // host-reserve refusal in Program::recapture...), hand recovery to the deferred
            // idle retry instead of leaving the engine eager forever. WDDM pressure/recovery is
            // excluded by try_recapture_deferred while that state machine owns the geometry.
            if (instance_.program != nullptr &&
                pool_graph_recapture::should_schedule_pending(
                    instance_.program->decode_graphs_released(),
                    instance_.program->decode_graph_recapture_disabled())) {
                pool_graph_recapture_pending_ = true;
                pool_graph_recapture_retry_at_ms_ = 0;
            }
            // A moved layout invalidates every captured layer graph - the baked offset-table
            // addresses are the exact illegal-address trap expert_cache.cpp's resize note
            // describes - so they are dropped here and the next layer captures fresh.
            models::text_arch::execution::discard_layer_graph_captures();
            models::text_arch::execution::param_bus().note_value("expert_pool_mb", after_mb);
            if (std::abs(after_mb - from_mb) > 0.5) {
                // task-62: an EC/pool capacity change is a geometry transition for the measured
                // merge gate just like a state-image resize. Discard the old-geometry EWMA.
                models::text_arch::execution::policy_controller().reset_prefill_merge_epoch(
                    "expert pool resize");
            }
            // Headroom growth waits for this confirmation (not for a score or a free sample that
            // unrelated allocations can move) before it accepts the step at the next window.
            models::text_arch::execution::policy_controller().note_pool_resize_applied(from_mb,
                                                                                      after_mb);
            std::fprintf(stderr,
                         "[ctl] expert pool %.0f -> %.0f MiB (controller slow dial, idle window)\n",
                         from_mb, after_mb);
            if (wddm_governor_active_) {
                if (after_mb < from_mb - 0.5) {
                    // Pressure is safety, not a falsified growth experiment: the dial drops its
                    // in-flight verdict and restarts its observation epoch at the new capacity.
                    // Record the shrink in the same ledger the dial's own steps use.
                    models::text_arch::execution::policy_controller().note_pool_pressure_shrink(
                        from_mb, after_mb);
                    models::text_arch::execution::param_bus().record(
                        "expert_pool_mb", from_mb, after_mb, 0.0, -1.0);
                }
                wddm_force_cache_drop_.store(false, std::memory_order_release);
                ++wddm_pool_shrinks_;
                // The static-replan shrink recaptures the whole-step families under the reduced
                // geometry when the program supports it; report the actual pinned state instead
                // of assuming the old one-way eager fallback.
                models::text_arch::execution::param_bus().note_value(
                    "graph_on", instance_.expert_pool_pinned ? 1.0 : 0.0);
                std::size_t free_bytes = 0, total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                    wddm_free_mib_ = static_cast<double>(free_bytes) / 1048576.0;
                }
                std::fprintf(stderr,
                             "[wddm-governor] expert_pool shrink applied %.0f -> %.0f MiB "
                             "(idle contract; free=%.1f MiB)\n",
                             from_mb, after_mb, wddm_free_mib_);
                publish_control_state(nullptr, 0);
            }
            std::fflush(stderr);
        } catch (const ExpertPoolLeaseBusy& error) {
            constexpr std::uint32_t kLeaseRetries = 20;
            if (pending_pool_resize_lease_retries_ < kLeaseRetries) {
                ++pending_pool_resize_lease_retries_;
                // Let the worker process queued work (whose uploads settle the host leases) before
                // the next idle scheduling point; the target is re-parked unchanged.
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                pending_pool_resize_mb_.store(mb, std::memory_order_release);
                models::text_arch::execution::policy_controller().note_pool_resize_deferred();
                std::fprintf(stderr,
                             "[ctl] expert pool resize deferred: %s; retry %u/%u at the next idle "
                             "window (capacity stays %.0f MiB)\n",
                             error.what(), pending_pool_resize_lease_retries_, kLeaseRetries,
                             from_mb);
                std::fflush(stderr);
                return;
            }
            pending_pool_resize_lease_retries_ = 0;
            models::text_arch::execution::param_bus().note_value("expert_pool_mb", from_mb);
            std::fprintf(stderr,
                         "[ctl] expert pool resize deferred too long: %s (capacity stays %.0f MiB)\n",
                         error.what(), from_mb);
            if (wddm_governor_active_) {
                std::fprintf(stderr,
                             "[wddm-governor] expert_pool shrink deferred too long: host leases did "
                             "not settle (capacity stays %.0f MiB)\n",
                             from_mb);
                publish_control_state(nullptr, 0);
            }
            std::fflush(stderr);
        } catch (const std::exception& error) {
            pending_pool_resize_lease_retries_ = 0;
            models::text_arch::execution::param_bus().note_value("expert_pool_mb", from_mb);
            std::fprintf(stderr,
                         "[ctl] expert pool resize refused: %s (capacity stays %.0f MiB)\n",
                         error.what(), from_mb);
            if (wddm_governor_active_) {
                std::fprintf(stderr,
                             "[wddm-governor] expert_pool shrink refused: %s (capacity stays "
                             "%.0f MiB; busy requests are never interrupted)\n",
                             error.what(), from_mb);
                publish_control_state(nullptr, 0);
            }
            std::fflush(stderr);
        }
    }

    // 13.4: the KV half. The bus row is the single read-back channel, exactly like the pool: the
    // worker notes the capacity the resize actually produced (a shrink that a retained checkpoint
    // refused leaves the old edge in place), so the dial's next verdict judges what is in force.
    void apply_pending_kv_resize() {
        const double parked = pending_kv_pages_.exchange(0.0, std::memory_order_acq_rel);
        if (parked <= 0.0) { return; }
        const auto target    = static_cast<std::uint32_t>(parked);
        const std::uint32_t before = instance_.program->physical_usage().capacity.main_kv_pages;
        try {
            const std::uint32_t after = resize_kv_pages_checked(target);
            models::text_arch::execution::param_bus().note_value("kv_pages", after);
            std::fprintf(stderr,
                         "[ctl] kv pages %u -> %u (controller slow dial, idle window)\n", before,
                         after);
            if (wddm_governor_active_) {
                models::text_arch::execution::discard_layer_graph_captures();
                std::size_t free_bytes = 0, total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                    wddm_free_mib_ = static_cast<double>(free_bytes) / 1048576.0;
                }
                std::fprintf(stderr,
                             "[wddm-governor] kv_pages shrink applied %u -> %u (idle contract; "
                             "free=%.1f MiB; expert pool stays %.0f MiB)\n",
                             before, after, wddm_free_mib_,
                             static_cast<double>(instance_.expert_pool_capacity() >> 20));
                publish_control_state(nullptr, 0);
            }
            std::fflush(stderr);
        } catch (const std::exception& error) {
            models::text_arch::execution::param_bus().note_value("kv_pages", before);
            std::fprintf(stderr,
                         "[ctl] kv resize refused: %s (capacity stays %u pages)\n", error.what(),
                         before);
            std::fflush(stderr);
        }
    }

    // THE idle question, in one place: is any request anywhere in its lifecycle? Used by the
    // offline scoring core's resize entry (which has no worker scheduling point of its own) and
    // by tests; the generation core's own contract goes through idle_state_held() while HOLDING
    // both the round and the queue lock, which is the stronger statement. `outstanding_` is the
    // request-lifecycle counter (bumped under queue_mutex_ by submit() *before* the request object
    // exists, released when its consumer lets go), so a request that is pre-queue, queued, binding,
    // resident or terminal-pending all answer "busy" - the queue -> lane hand-off has no gap left
    // to shrink.
    [[nodiscard]] bool any_inflight(std::string* why = nullptr) const {
        std::unique_lock execution_lock(execution_mutex_, std::try_to_lock);
        if (!execution_lock.owns_lock()) {
            if (why != nullptr) { *why = "an execution round holds the engine"; }
            return true;
        }
        const IdleVerdict verdict = [&] {
            std::lock_guard queue(queue_mutex_);
            return idle_state_held();
        }();
        if (why != nullptr) {
            *why = verdict.idle
                       ? std::string("idle under the queue lock (outstanding=0, queued=0, "
                                     "resident=0, paused=0, no decision)")
                       : verdict.why;
        }
        return !verdict.idle;
    }

    // One line per verdict, so a refusal recorded in a log names the state that refused it and
    // an acceptance names the edge it moved. Cheap: only the resize entry points call it.
    void log_resize_verdict(const char* which, const char* verdict, const std::string& detail) const {
        const RuntimeStats stats = runtime_stats();
        std::fprintf(stderr,
                     "[resize] %s %s: %s | gauges run=%u pref=%u ready=%u wait=%u pause=%u "
                     "replay=%u mat=%u capt=%u term=%u outstanding=%zu\n",
                     which, verdict, detail.c_str(), stats.running_requests,
                     stats.prefilling_requests, stats.decode_ready_requests,
                     stats.waiting_requests, stats.paused_requests, stats.replaying_requests,
                     stats.materializing_requests, stats.capture_pending_requests,
                     stats.terminal_pending_requests, outstanding_snapshot());
        std::fflush(stderr);
    }

    [[nodiscard]] std::size_t outstanding_snapshot() const {
        // Lock-free on purpose: the resize verdict logging calls this while it already holds
        // queue_mutex_ (the verdict and the mutation share that lock), so taking it again would
        // self-deadlock. The counter itself is still only mutated under queue_mutex_.
        return outstanding_.load(std::memory_order_acquire);
    }

    // Every accepted reallocation must have cleared a verdict that saw outstanding_ == 0. This
    // counter exists so the acceptance test can assert that invariant engine-side instead of
    // sampling a counter from outside (where a request finishing during the 80 ms settle grace,
    // or the next one being submitted right after the return, is indistinguishable from a
    // penetration). It must stay zero.
    [[nodiscard]] std::uint64_t resize_accepted_inflight_snapshot() const {
        return resize_accepted_inflight_.load(std::memory_order_relaxed);
    }
    // task-57: how many idle QSA host-tier resizes were refused by the sparse SSD backing.
    [[nodiscard]] std::uint64_t qsa_resize_ssd_refusal_snapshot() const noexcept {
        return qsa_resize_ssd_refusals_.load(std::memory_order_relaxed);
    }

private:

    void record_context_work(const typename ModelContract::ContextProgress& progress,
                             const std::shared_ptr<Request>& owner);

    bool progress_context_transaction(HostPhaseMeasurement& boundary) {
        if (!instance_.program->has_context_transaction()) { return false; }
        const auto owner = materializing_ ? materializing_->request : context_owner_;
        const auto cancellation =
            owner ? CancellationFlagView{&owner->cancelled} : CancellationFlagView{};
        models::text_arch::ContextProgress progress;
        bool ssd_refusal_handled = false;
        try {
            progress = instance_.program->poll_context(cancellation);
        } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
            // task-44: a checkpoint export/restore inside the context transaction hit the sparse
            // QSA SSD growth headroom. Unwind the transaction cleanly and fail only its owning
            // request; other lanes and the worker keep serving. If the unwind cannot clear the
            // context transaction, fall through to the worker's fail-all cleanup.
            const auto failed = materializing_ ? materializing_->request : context_owner_;
            if (!instance_.program->abort_context_transaction()) { throw; }
            materializing_.reset();
            materializing_since_ms_ = 0;
            context_owner_.reset();
            if (!failed) { throw; }
            if (failed->sequence) {
                auto aborted                = instance_.program->abort(*failed->sequence);
                failed->generation_timings = aborted.timings;
                failed->speculative_stats  = std::move(aborted.speculative);
            }
            complete_error(
                failed,
                std::make_exception_ptr(RequestError(
                    RequestErrorKind::Unavailable,
                    std::string("SSD backing growth refused: ") + refusal.what())));
            request_admission_check();
            ssd_refusal_handled = true;
        }
        if (ssd_refusal_handled) { return true; }
        if (!progress.complete) {
            // Watchdog: nothing else will ever time a stuck materialization out, and the lane stays
            // occupied meanwhile (`running 0 | materializing 1` is what it looks like from outside).
            constexpr std::uint64_t kMaterializeTimeoutMs = 120000;
            if (materializing_ && materializing_since_ms_ != 0 &&
                monotonic_ms() - materializing_since_ms_ > kMaterializeTimeoutMs) {
                const auto request = materializing_->request;
                materializing_.reset();
                materializing_since_ms_ = 0;
                complete_error(
                    request,
                    std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable,
                        "context materialization stalled for " +
                            std::to_string(kMaterializeTimeoutMs / 1000) +
                            " s (no progress from the binding path)")));
                request_admission_check();
                return true;
            }
            return progress.advanced;
        }
        record_context_work(progress, owner);
        if (owner && progress.request_timings) {
            owner->generation_timings = *progress.request_timings;
            owner->speculative_stats  = std::move(progress.request_speculative);
        }
        if (materializing_) {
            const auto control  = std::move(*materializing_);
            const auto& request = control.request;
            if (!progress.published) {
                materializing_.reset();
                complete_cancelled(request);
                request_admission_check();
                return true;
            }
            auto carried = progress.private_points;
            if (control.resumed) {
                for (const auto point : resources_.points(request->continuation_owner)) {
                    if (instance_.program->valid_checkpoint(point) &&
                        std::find(carried.begin(), carried.end(), point) == carried.end()) {
                        carried.push_back(point);
                    }
                }
            }
            // task-47: adopt the lane/sequence handles BEFORE resources_.adopt() so a typed SSD
            // refusal there is attributable to this request (abort(sequence) + complete_error).
            // The binding itself completed in poll_context(), so the handles are final here.
            request->lane     = control.destination;
            request->sequence = progress.sequence;
            if (!request->sequence) {
                throw std::logic_error("binding completed without a native sequence");
            }
            try {
                request->continuation_owner =
                    resources_.adopt(*instance_.program, control.source, *request->base_plan,
                                     request->publication_order, monotonic_ms(), carried,
                                     progress.retired_checkpoints);
                resources_.release_source(*instance_.program, request->id);
            } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                // task-47: poll_context() already cleared the Program context transaction, and
                // materializing_ was moved from above, so reset it before failing the request.
                // resources_.adopt() only prunes/releases checkpoints today and does not flush QSA
                // rows; this catch keeps a future export there from taking the worker down.
                materializing_.reset();
                materializing_since_ms_ = 0;
                if (!handle_ssd_backing_refusal(request, refusal)) {
                    throw SsdRefusalCleanupFailed{};
                }
                return true;
            }
            request->model_state = progress.recovery.route == GenerationRecoveryRoute::Replay
                                   ? EngineRequestState::Replay
                               : control.resumed ? request->resume_phase
                                                 : EngineRequestState::Prefill;
            if (control.resumed) {
                // Report the route the session actually took. Direct (no committed history) and
                // Snapshot are both non-replay restorations, and they used to be counted as one.
                request->recovery = progress.recovery;
                if (progress.recovery.route == GenerationRecoveryRoute::Snapshot) {
                    ++cumulative_stats_.snapshot_restores;
                    ++request->snapshot_restores;
                } else if (progress.recovery.route == GenerationRecoveryRoute::Direct) {
                    ++cumulative_stats_.direct_restores;
                    ++request->direct_restores;
                }
                request->suspended.reset();
                request->recovery_pending = instance_.program->recovery_pending(*request->sequence);
                if (request->paused_at) {
                    request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
                }
                request->paused_at.reset();
                observe_scheduling(request, GenerationSchedulingTransition::Restored);
            } else {
                request->initial_binding_ns = elapsed_ns(*request->admitted_at, Clock::now());
                if (control.summary.reused_prompt_tokens) {
                    ++cumulative_stats_.checkpoint_selections;
                } else {
                    ++cumulative_stats_.root_selections;
                }
                cumulative_stats_.reused_prompt_tokens += control.summary.reused_prompt_tokens;
                cumulative_stats_.prompt_tokens += control.summary.prompt_tokens;
                // Startup warmup counts are excluded by GenerationService's warmup scope
                // (cleared before listening); do not reset here, because real prompt routes can
                // already be accumulating by the time the first admission record is stored.
                adaptive_prompt_tokens_.store(control.summary.prompt_tokens,
                                              std::memory_order_release);
                cumulative_stats_.last_selected_frontier_tokens =
                    control.summary.reused_prompt_tokens;
                // Generation start was published when the first binding obtained its resources.
            }
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            slots_[control.destination.value] = request;
            materializing_.reset();
            boundary = begin_host_phase();
        } else if (context_owner_) {
            const auto request = context_owner_;
            if (request->model_state == EngineRequestState::Pausing) {
                const auto lane = request->lane->value;
                if (!progress.published) {
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    context_owner_.reset();
                    complete_cancelled(request);
                    request_admission_check();
                    boundary = begin_host_phase();
                    return true;
                }
                request->suspended      = std::move(progress.paused);
                request->model_state    = EngineRequestState::Paused;
                request->recovery_route = request->suspended->has_snapshot()
                                              ? GenerationRecoveryRoute::Snapshot
                                              : GenerationRecoveryRoute::Replay;
                observe_scheduling(request, GenerationSchedulingTransition::Paused);
                paused_.push_back(request);
                std::sort(paused_.begin(), paused_.end(),
                          [](const auto& a, const auto& b) { return a->id < b->id; });
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                slots_[lane].reset();
                request->lane.reset();
                request->sequence.reset();
                request_admission_check();
                boundary = begin_host_phase();
            } else {
                if (progress.published) {
                    ++cumulative_stats_.active_captures_completed;
                } else {
                    ++cumulative_stats_.active_captures_aborted;
                }
                request->capture_pending = false;
                request->model_state     = request->post_capture_state;
                try {
                    for (const auto point : progress.captured_checkpoints) {
                        resources_.publish(*instance_.program, request->continuation_owner, point,
                                           monotonic_ms());
                        // Only after the record exists and is owned: publishing an unowned checkpoint
                        // would hand the cache bytes that a later prune() is about to release.
                        if (request->base_plan) {
                            resources_.publish_to_cache(*instance_.program, *request->base_plan,
                                                       point, request->continuation_owner);
                        }
                    }
                } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                    // task-47: publish_to_cache() exports the checkpoint and, for streamed QSA,
                    // flushes the row's blocks to the host tier -- the sparse SSD backing can
                    // refuse that growth after poll_context() completed. The capture transaction
                    // is already closed, so fail this request only; the published checkpoint stays
                    // owned by the resource manager and is pruned normally.
                    context_owner_.reset();
                    if (!handle_ssd_backing_refusal(request, refusal)) {
                        throw SsdRefusalCleanupFailed{};
                    }
                    return true;
                }
            }
            context_owner_.reset();
        }
        request_admission_check();
        return true;
    }

    bool reclaim(ContextResourceUsage shortage, bool allow_pause,
                 std::span<const Checkpoint> excluded               = {},
                 typename ResourceManagement::ReclaimCursor* cursor = nullptr) {
        if (!shortage.state_slots && !shortage.main_kv_pages && !shortage.backend_kv_pages &&
            !shortage.host_bytes) {
            return false;
        }
        if (instance_.program->reclaim_capture_reservation(shortage)) {
            request_admission_check();
            return true;
        }
        const auto progress =
            cursor ? resources_.reclaim(*instance_.program, shortage, excluded, *cursor)
                   : resources_.reclaim(*instance_.program, shortage, excluded);
        if (progress != ReclaimProgress::Blocked) {
            if (progress == ReclaimProgress::Changed) {
                request_admission_check();
            }
            return true;
        }
        if (cursor && cursor->rights.purpose != ReclaimPurpose::Execution) { return false; }
        for (auto it = paused_.rbegin(); it != paused_.rend(); ++it) {
            auto& request = **it;
            if (!request.suspended || !request.suspended->has_snapshot()) { continue; }
            const auto handle = *request.suspended->snapshot_handle();
            if (std::find(excluded.begin(), excluded.end(), handle) != excluded.end()) { continue; }
            const auto resources = instance_.program->snapshot_resources(*request.suspended);
            if (((shortage.state_slots && resources.state_slots) ||
                 (shortage.main_kv_pages && resources.main_kv_pages) ||
                 (shortage.backend_kv_pages && resources.backend_kv_pages) ||
                 (shortage.host_bytes && resources.host_bytes)) &&
                instance_.program->revoke_snapshot(*request.suspended)) {
                request.recovery_route = GenerationRecoveryRoute::Replay;
                observe_scheduling(*it, GenerationSchedulingTransition::SnapshotRevoked);
                if (admission_decision_ && admission_decision_->request.get() == &request) {
                    admission_decision_.reset();
                }
                request_admission_check();
                return true;
            }
        }
        return allow_pause && pause_reclaim_victim();
    }

    bool pause_reclaim_victim() {
        const auto victim = scheduler_.preemption_victim(slots_, max_concurrency_);
        if (!victim) { return false; }
        return pause_resident(*victim);
    }

    // port (sm_89): is there a lane whose pages could be given back to grow `lane`? A candidate has
    // to sit OUTSIDE this round's batch - a batch member is executing the same pass, so pausing it
    // only moves the shortage to the next row of the same pass - and it has to hold resident KV at
    // all. When nothing answers, the shortage is not transient and pausing is the wrong answer (see
    // refuse_kv_residency_growth()).
    [[nodiscard]] bool resident_growth_can_preempt(
        std::uint32_t lane, std::span<const std::uint32_t> batch) const {
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            if (other == lane) { continue; }
            if (std::find(batch.begin(), batch.end(), other) != batch.end()) { continue; }
            const auto& candidate = slots_[other];
            if (!candidate || !candidate->sequence || candidate->is_model_finished() ||
                candidate->model_state == EngineRequestState::Pausing) {
                continue;
            }
            if (instance_.program->sequence_execution_frontier(*candidate->sequence) == 0) {
                continue;
            }
            return true;
        }
        return false;
    }

    // Could pausing somebody hand `lane` the pages it is short of? Another resident lane can be
    // paused, and a paused request can have its snapshot revoked. When neither exists, pausing this
    // lane is a self-inflicted deadlock: the only victim is the request itself, and nothing is left
    // running to drive it back.
    [[nodiscard]] bool other_pause_candidate(std::uint32_t lane) const {
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            if (other != lane && slots_[other]) { return true; }
        }
        for (const auto& request : paused_) {
            if (request && request->suspended && request->suspended->has_snapshot()) { return true; }
        }
        return false;
    }

    // The pool could not produce the page this step needs and there is no other holder to pause for
    // it. That is the arena being full, not a transient shortage, so the request is refused as the
    // length property it is. The sequence is aborted first so its pages go back: without that the
    // pool stays over its edge and the next request is refused in turn.
    void refuse_kv_pool_exhausted(const std::shared_ptr<Request>& request,
                                  ContextResourceUsage shortage) {
        const auto usage = instance_.program->physical_usage();
        if (request->sequence) {
            auto aborted                = instance_.program->abort(*request->sequence);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
        }
        complete_error(
            request,
            std::make_exception_ptr(RequestError(
                RequestErrorKind::ContextLengthExceeded,
                "the KV pool is full and nothing can be reclaimed for this step: needed_main_pages=" +
                    std::to_string(shortage.main_kv_pages) + " needed_backend_pages=" +
                    std::to_string(shortage.backend_kv_pages) + " needed_state_slots=" +
                    std::to_string(shortage.state_slots) + " needed_host_bytes=" +
                    std::to_string(shortage.host_bytes) + " resident=" +
                    std::to_string(usage.occupied.main_kv_pages) + " of " +
                    std::to_string(usage.capacity.main_kv_pages) +
                    " page(s) (a retained prefix and a request this size do not both fit: lower "
                    "max_context, or serve one long prefix at a time)")));
    }

    // task-47: request-level SSD-refusal cleanup that cannot restore Program/Engine consistency
    // (e.g. a context transaction that refuses to unwind). It is deliberately NOT a
    // KvStreamHostSsdRefused, so no enclosing request-level typed catch can attribute it to
    // another request: it reaches the worker's fail-all catch and stops the worker, preserving the
    // "cleanup failure falls back to fail-all" contract.
    struct SsdRefusalCleanupFailed final : std::exception {
        [[nodiscard]] const char* what() const noexcept override {
            return "SSD backing growth refusal could not be cleaned up at request level";
        }
    };

    // task-40/44: an SSD backing-growth refusal is a capacity failure of the request(s) whose QSA
    // host tier could not be pinned/flushed, not a reason to stop serving. The typed refusal
    // (KvStreamHostSsdRefused) guarantees the host-tier state was left consistent (dirty pages
    // preserved, no half-written window), so abort the affected sequence, complete its request
    // with Unavailable and keep the worker alive.
    //
    // Program state rules this helper handles (task-44):
    //  * a Program pending batch (wrap_pending() ran, commit()/abort_pending() not yet) makes
    //    ProgramImpl::abort() a no-op. discard_pending_transaction() clears that batch's lanes and
    //    resets pending_transaction_ first. If the thrower (ProgramImpl::commit()/decode() or the
    //    Engine's commit_pending() staging catch) already performed its own failure cleanup, both
    //    calls are harmless no-ops and only the Engine request remains to complete.
    //  * a context transaction (Bind/Capture/Demote/Pause) on THIS request's lane (or a
    //    materializing request still owned by it) is unwound with abort_context_transaction()
    //    before the lane is cleared; a transaction owned by a different lane is left alone.
    //  * any cleanup step that cannot restore Program consistency returns false so the caller
    //    rethrows into the existing fail-all cleanup (never leaves a half-aborted Program).
    bool handle_ssd_backing_refusal(const std::shared_ptr<Request>& request,
                                    const std::exception& refusal) {
        if (!request) { return false; }
        auto& program = *instance_.program;
        if (program.has_pending_transaction()) {
            const auto discarded = program.discard_pending_transaction();
            if (discarded.status != runtime::ConsumeStatus::Consumed) { return false; }
        }
        if (materializing_ && materializing_->request == request) {
            if (program.has_context_transaction() && !program.abort_context_transaction()) {
                return false;
            }
            materializing_.reset();
            materializing_since_ms_ = 0;
        }
        if (request->sequence) {
            if (program.has_context_transaction()) {
                std::uint32_t context_lane = 0;
                if (program.context_transaction_lane(&context_lane) && request->lane &&
                    request->lane->value == context_lane) {
                    if (!program.abort_context_transaction()) { return false; }
                }
            }
            auto aborted                = program.abort(*request->sequence);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
            // A non-Consumed abort is expected when ProgramImpl::commit()/decode() or
            // abort_pending() already cleared this lane on the throwing path. Only a context
            // transaction that still owns this lane means the cleanup did not take effect.
            if (aborted.status != runtime::ConsumeStatus::Consumed &&
                program.has_context_transaction()) {
                std::uint32_t context_lane = 0;
                if (program.context_transaction_lane(&context_lane) && request->lane &&
                    request->lane->value == context_lane) {
                    return false;
                }
            }
        } else if (program.has_context_transaction()) {
            // A binding request without a Program sequence yet: only the context-progress catch
            // (progress_context_transaction) owns that unwind.
            return false;
        }
        if (context_owner_ == request) { context_owner_.reset(); }
        complete_error(
            request,
            std::make_exception_ptr(RequestError(
                RequestErrorKind::Unavailable,
                std::string("SSD backing growth refused: ") + refusal.what())));
        return true;
    }

    bool pause_resident(std::uint32_t lane, bool force_replay = false) {
        if (instance_.program->has_context_transaction()) { return false; }
        auto request       = slots_[lane];
        bool save_snapshot = false;
        if (!force_replay) {
        if (const auto bytes = instance_.program->pause_host_bytes(*request->sequence)) {
            const auto usage = instance_.program->physical_usage();
            if (*bytes <= usage.capacity.host_bytes &&
                *bytes > usage.capacity.host_bytes - usage.occupied.host_bytes) {
                (void)instance_.program->release_redundant_host({}, request->sequence);
            }
            // appendix HB (plan item 5): order the sacrificed paused snapshots by RECOMPUTE COST rather
            // than by arrival. Revoking a snapshot forces its context to be replayed, whose cost is
            // linear in the tokens involved (appendix GQ measured 181 us/token), so picking the wrong
            // victim is ~300x worse than picking the right one. `later`'s index IS the snapshot_order
            // tie-break that resource_manager.h ranks by, so ordering here is the whole change.
            // ResumeState::frontier() (program.h:244) is the monotone cost proxy: a higher committed
            // frontier means more to replay. stable_sort keeps the previous youngest-first order among
            // equal costs, which also preserves its fairness property.
            std::vector<std::pair<std::uint32_t, Checkpoint>> later_by_cost;
            for (auto it = paused_.rbegin(); it != paused_.rend(); ++it) {
                if ((*it)->id > request->id && (*it)->suspended &&
                    (*it)->suspended->has_snapshot()) {
                    later_by_cost.emplace_back((*it)->suspended->frontier(),
                                               *(*it)->suspended->snapshot_handle());
                }
            }
            std::stable_sort(later_by_cost.begin(), later_by_cost.end(),
                             [](const auto& left, const auto& right) {
                                 return left.first < right.first;
                             });
            std::vector<Checkpoint> later;
            later.reserve(later_by_cost.size());
            for (const auto& entry : later_by_cost) { later.push_back(entry.second); }
            if (const auto victims =
                    resources_.host_victims(*instance_.program, *bytes, std::nullopt, later)) {
                for (const auto handle : *victims) {
                    const auto usage = instance_.program->physical_usage();
                    if (usage.capacity.host_bytes - usage.occupied.host_bytes >= *bytes) { break; }
                    if (resources_.erase(*instance_.program, handle)) { continue; }
                    const auto owner =
                        std::find_if(paused_.begin(), paused_.end(), [&](const auto& other) {
                            return other->suspended &&
                                   other->suspended->snapshot_handle() == handle;
                        });
                    if (owner == paused_.end() ||
                        !instance_.program->revoke_snapshot(*(*owner)->suspended)) {
                        throw std::logic_error("pause Host victim changed after preflight");
                    }
                    (*owner)->recovery_route = GenerationRecoveryRoute::Replay;
                    observe_scheduling(*owner, GenerationSchedulingTransition::SnapshotRevoked);
                }
                save_snapshot = true;
            }
        }
        }
        ProgramCallScope call(*this);
        const auto pause_started = Clock::now();
        bool pause_started_ok = false;
        try {
            pause_started_ok = instance_.program->start_pause(*request->sequence, save_snapshot,
                                                              &call.failed_timing());
        } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
            // task-47: the snapshot detach flushed sparse QSA rows and the SSD backing refused the
            // growth. ProgramImpl::detach_checkpoint() builds the QSA sidecar before mutating the
            // lane/state store, so start_pause() left the sequence intact: abort() clears it and
            // only this request fails. Returning true reports that the victim left the lane.
            call.finish(call.failed_timing());
            if (!handle_ssd_backing_refusal(request, refusal)) {
                throw SsdRefusalCleanupFailed{};
            }
            return true;
        }
        if (!pause_started_ok) {
            return false;
        }
        call.finish(call.failed_timing());
        if (!request->is_replaying()) { request->resume_phase = request->model_state; }
        request->model_state = EngineRequestState::Pausing;
        request->paused_at   = pause_started;
        ++request->preemption_count;
        ++cumulative_stats_.preemptions;
        request->recovery_route = GenerationRecoveryRoute::None;
        observe_scheduling(request, GenerationSchedulingTransition::PauseStarted, pause_started);
        context_owner_ = request;
        capture_decisions_[lane].reset();
        return true;
    }

    void finish_source_wait(const std::shared_ptr<Request>& request,
                            Clock::time_point now) noexcept {
        if (!request->source_wait_started) { return; }
        request->admission.source_wait_seconds +=
            static_cast<double>(elapsed_ns(*request->source_wait_started, now)) * 1.0e-9;
        request->source_wait_started.reset();
    }

    void retain_admission_source(const std::shared_ptr<Request>& request,
                                 const typename ResourceManagement::SourceChoice& choice,
                                 bool restoring) {
        resources_.retain_source(*instance_.program, request->id, choice);
        if (!restoring && choice.source.reused_tokens && !request->source_wait_started) {
            request->source_wait_started = Clock::now();
        } else if (!restoring && !choice.source.reused_tokens) {
            finish_source_wait(request, Clock::now());
        }
    }

    bool try_admit_one(bool restoring) {
        // Q67/S1: the batch container's step 0 is to overlap the next lane's bind/capture with the
        // current lane's chunk, so this probe counts what blocks admission today. Printed with the
        // prefill batch report; the counters only move under that switch.
        const bool admit_probe = prefill_batch_report_ && !restoring;
        if (admit_probe) { ++admit_probe_calls_; }
        admission_deferred_ = false;
        checkpoint_prefetch_waiting_ = false;
        if (instance_.program->has_context_transaction()) {
            if (admit_probe) { ++admit_probe_tx_busy_; }
            return false;
        }
        const auto lane = free_lane();
        if (admit_probe && !lane) { ++admit_probe_no_lane_; }
        // upstream a754fcf3: only the pressure service owner restores; a suspended request
        // that merely happens to be oldest cannot take the turn's capacity.
        const auto owner = scheduler_.progress_owner();
        const auto suspended =
            restoring ? std::find_if(paused_.begin(), paused_.end(),
                                     [&](const auto& request) { return request->id == owner; })
                      : paused_.end();
        if (restoring && suspended == paused_.end()) { return false; }
        if (!lane && restoring) {
            if (const auto victim = scheduler_.preemption_victim(slots_, max_concurrency_)) {
                return pause_resident(*victim);
            }
            return false;
        }
        if (admission_decision_ && (admission_decision_->restoring != restoring ||
                                    (restoring && *suspended != admission_decision_->request))) {
            admission_decision_.reset();
        }
        std::vector<std::shared_ptr<Request>> candidates;
        if (admission_decision_) {
            candidates.push_back(admission_decision_->request);
        } else if (restoring) {
            candidates.push_back(*suspended);
        } else {
            std::lock_guard lock(queue_mutex_);
            candidates = scheduler_.fresh_candidates(pending_, max_concurrency_);
        }
        for (const auto& request : candidates) {
            // task-47: a typed SSD refusal anywhere in this candidate's admission (start_binding
            // restore, checkpoint export during source preparation, reclaim/pause) fails only
            // this request; cleanup failures escalate to the worker's fail-all catch.
            try {
            const ReclaimRights rights{restoring ? ReclaimPurpose::Execution
                                                 : ReclaimPurpose::FreshAdmission,
                                       request->id};
            if (!admission_decision_) {
                if (!restoring) {
                    scheduler_.admission_candidate_checked(request->id);
                    if (request->admission_generation == admission_generation_) { continue; }
                    request->admission_generation = admission_generation_;
                }
                ensure_base_plan(request);
                // port (sm_89): a prompt the residency contract can never hold is refused HERE, before
                // any unit, snapshot or pause is booked for it. This is the only place with the whole
                // answer: the prompt length, the live pool edge, and no execution state to unwind.
                // The alternative was the pause-then-strand path described at refuse_kv_residency().
                if (!restoring) {
                    const std::uint32_t resident_limit =
                        instance_.program->kv_residency_token_limit();
                    const std::uint32_t prompt_tokens = request->base_plan->summary().prompt_tokens;
                    // Streamed QSA lanes hold their K/V in the 4-token-block stream authority and
                    // never read the old paged main KV planes. Its whole-history residency share
                    // therefore must not gate admission of the four independent long prompts.
                    const bool streamed_qsa = instance_.program->kv_streamed_qsa();
                    // port (sm_89, V10-84): with the page-in leg on, a prompt LONGER than the arena
                    // is not the impossibility it used to be - the step addresses sink + newest
                    // window + the selector's keep set, and a page the Device does not hold is
                    // copied back. So this whole-history pre-flight does not apply; the aggregate
                    // question below (which prices the read set) is the one that decides.
                    const bool read_priced = instance_.program->kv_read_priced();
                    if (!streamed_qsa && !read_priced && resident_limit != 0 &&
                        prompt_tokens > resident_limit) {
                        {
                            std::lock_guard lock(queue_mutex_);
                            std::erase(pending_, request);
                        }
                        refuse_kv_residency(request, prompt_tokens, resident_limit);
                        request_admission_check();
                        continue;
                    }
                    // port (sm_89): the pool is shared, so "this request fits" is not enough. Ask
                    // the Program what the lanes already resident hold (page-exact per lane, one
                    // Decode step of growth included - the part every resident lane is guaranteed),
                    // add this request's own page-rounded prompt + step, and refuse here when the
                    // sum does not fit the live pool edge. Without this, two legal requests could
                    // each reserve against the whole pool and then pause each other forever.
                    if (!streamed_qsa && resident_limit != 0) {
                        const auto budget = instance_.program->kv_residency_budget();
                        const std::uint32_t request_tokens =
                            instance_.program->kv_residency_request_tokens(prompt_tokens);
                        const KvResidencyShare share{budget.capacity_tokens, budget.live_tokens,
                                                     request_tokens};
                        if (!kv_residency_share_fits(share)) {
                            // terminal: a prompt the pool could not hold even with every lane empty.
                            // Nothing resident can make room for it, so it is the length property
                            // refuse_kv_residency() names, not a scheduling wait.
                            if (request_tokens > budget.capacity_tokens) {
                                {
                                    std::lock_guard lock(queue_mutex_);
                                    std::erase(pending_, request);
                                }
                                refuse_kv_residency(request, prompt_tokens,
                                                    budget.capacity_tokens);
                                request_admission_check();
                                continue;
                            }
                            // transient: what is missing is the resident lanes' share and they hand
                            // it back when they finish. Stay queued (the queue deadline, which
                            // already stretches with the work ahead, bounds the wait) and be
                            // offered again at the next admission generation, which the completing
                            // lane arms. Marking the scan deferred is what keeps this pass from
                            // re-arming itself: the retry must ride on a real capacity event.
                            note_kv_residency_wait(request, prompt_tokens, request_tokens, budget);
                            if (admit_probe) { ++admit_probe_kv_wait_; }
                            admission_deferred_ = true;
                            continue;
                        }
                        // The token arithmetic above is the contract with the KV pool, not with the
                        // box. When physical memory is nearly gone the next prefill's CUDA call
                        // fails and cuda_check aborts the process, so the newcomer waits for a
                        // resident lane to release its bytes.
                        if (available_physical_bytes() < kHostAdmissionReserveBytes) {
                            note_kv_residency_wait(request, prompt_tokens, request_tokens, budget);
                            if (admit_probe) { ++admit_probe_phys_wait_; }
                            admission_deferred_ = true;
                            continue;
                        }
                    }
                }
                const auto retained = resources_.retained_source(request->id);
                const auto revoked  = resources_.source_revocations(request->id);
                if (!restoring && revoked > request->admission.revoked_checkpoints) {
                    request->admission.revoked_checkpoints = revoked;
                    if (!retained) {
                        request->admission.fallback_reason = AdmissionFallbackReason::SourceRevoked;
                    }
                }
                std::vector<typename ResourceManagement::SourceChoice> sources;
                if (restoring && request->suspended->has_snapshot()) {
                    auto& choice                 = sources.emplace_back();
                    choice.resume_owner          = request->continuation_owner
                                                       ? std::optional(request->continuation_owner)
                                                       : std::nullopt;
                    choice.source.private_points = resources_.points(request->continuation_owner);
                    choice.source.take_private =
                        resources_.can_transfer_private(request->continuation_owner, request->id);
                } else {
                    bool checkpoint_prefetch_pending = false;
                    sources = resources_.candidates(*instance_.program, *request->base_plan,
                                                    restoring ? request->suspended->frontier()
                                                              : UINT32_MAX,
                                                    restoring && request->continuation_owner
                                                        ? std::optional(request->continuation_owner)
                                                        : std::nullopt,
                                                    request->id, request->publication_order,
                                                    restoring ? std::nullopt : lane,
                                                    restoring ? nullptr
                                                              : &checkpoint_prefetch_pending);
                    // Defence in depth: a pending external restore must never defer an admission
                    // that already has a local checkpoint candidate in hand. candidates() already
                    // short-circuits the external lookup on a local hit; checking the returned set
                    // too keeps that ordering true if the candidate builder changes.
                    const bool local_source_available =
                        std::any_of(sources.begin(), sources.end(), [](const auto& choice) {
                            return choice.source.checkpoint.has_value();
                        });
                    if (!restoring && checkpoint_prefetch_pending && !local_source_available) {
                        // Once the backend has left the v2 primary phase and committed to the old
                        // v1 whole-object fallback, waiting is only right when the cold prefill it
                        // would replace is estimated to be at least as slow. For a short prompt
                        // (309 tokens -> ~0.26 s cold against ~5 s for 299 MB of v1 state) admit
                        // cold now and let the prefetch worker keep the read alive for background
                        // v1->v2 migration. Long prompts keep waiting for the fallback.
                        const auto wait = resources_.prefetch_wait_info(request->id);
                        const std::uint32_t prompt_tokens =
                            request->base_plan->summary().prompt_tokens;
                        if (wait.v1_fallback_started &&
                            !lmcache_v1_wait_worthwhile(prompt_tokens, wait.v1_fallback_bytes)) {
                            resources_.abandon_prefetch(request->id);
                            std::fprintf(stderr,
                                         "[lmcache] v1 fallback wait skipped: prompt=%u "
                                         "fallback=%llu B; cold prefill preferred\n",
                                         prompt_tokens,
                                         static_cast<unsigned long long>(wait.v1_fallback_bytes));
                            std::fflush(stderr);
                            // Fall through to the existing cold-source admission path below.
                        } else {
                            // The external checkpoint is being fetched off this worker. Leave the
                            // request queued instead of prefilling it cold; the prefetch completion
                            // callback raises admission_check_pending and this scan retries. A cold
                            // prefill here would make the staging useless and spend the very tokens
                            // the retrieve is about to supply. Continue with the next queued request
                            // so a pending retrieve never blocks someone whose source is ready.
                            admission_deferred_ = true;
                            // A pending retrieve must not suppress the local-cache recheck: the
                            // local checkpoint for this prefix can be published by an active
                            // capture, a finishing owner or a concurrent restore while we wait.
                            // Admission must take that usable local source immediately instead of
                            // waiting for the 4 s LMCache trip. The worker re-arms a scan after a
                            // short interval; its local_checkpoint check then drops the claim and
                            // admits directly.
                            checkpoint_prefetch_waiting_ = true;
                            checkpoint_prefetch_recheck_at_ms_ =
                                monotonic_ms() + kCheckpointPrefetchRecheckMs;
                            continue;
                        }
                    }
                }
                if (!restoring && !sources.empty()) {
                    const auto preferred = sources.front().source.reused_tokens;
                    if (!request->admission_observed) {
                        request->admission.preferred_reused_tokens = preferred;
                        request->admission_observed                = true;
                    } else if (retained && preferred < retained->source.reused_tokens) {
                        request->admission.fallback_reason = AdmissionFallbackReason::CostChanged;
                    }
                }
                admission_decision_.emplace(AdmissionDecision{
                    request, restoring, std::move(sources), 0,
                    resources_.begin_reclaim(*instance_.program, std::nullopt, rights)});
            }
            auto& decision = *admission_decision_;
            ContextResourceUsage shortage;
            bool deferred = false;
            while (decision.current < decision.sources.size()) {
                auto& choice            = decision.sources[decision.current];
                const bool own_snapshot = restoring && request->suspended->has_snapshot();
                if (!own_snapshot &&
                    !resources_.prepare_source(*instance_.program, *request->base_plan, choice,
                                               request->id)) {
                    if (!restoring) {
                        request->admission.fallback_reason =
                            resources_.source_revocations(request->id) &&
                                    !resources_.retained_source(request->id)
                                ? AdmissionFallbackReason::SourceRevoked
                                : AdmissionFallbackReason::SourceInvalid;
                    }
                    ++decision.current;
                    continue;
                }
                if (!lane) {
                    if (prefill_batch_report_) { ++admit_probe_dec_no_lane_; }
                    retain_admission_source(request, choice, restoring);
                    deferred = true;
                    break;
                }
                // A new selection replaces its old waiting reference before capacity is
                // checked. The replacement is retained before any old point is released.
                if (resources_.has_source_record(request->id)) {
                    retain_admission_source(request, choice, restoring);
                }
                auto binding_started = Clock::now();
                worker_phase_        = "binding";
                std::exception_ptr binding_error;
                using BindResult = decltype(instance_.program->start_binding(
                    *request->base_plan, LaneId{*lane}, choice.source,
                    restoring ? &*request->suspended : nullptr, UnitKind::Prefill,
                    std::uint32_t{}));
                const auto bind      = [&](const auto& source) -> BindResult {
                    try {
                        return instance_.program->start_binding(
                            *request->base_plan, LaneId{*lane}, source,
                            restoring ? &*request->suspended : nullptr,
                            request->resume_phase == EngineRequestState::Prefill ? UnitKind::Prefill
                                 : request->resume_phase == EngineRequestState::ControlReady
                                     ? UnitKind::Control
                                     : UnitKind::Decode,
                            request->resume_phase == EngineRequestState::Prefill ? 0U
                                 : request->resume_phase == EngineRequestState::ControlReady
                                     ? static_cast<std::uint32_t>(
                                      request->output.pending_control_tokens().size())
                                     : 1U);
                    } catch (...) {
                        binding_error = std::current_exception();
                        return BindResult{};
                    }
                };
                const auto fail_binding = [&](std::exception_ptr error) -> bool {
                    // A transaction means start_binding got past initialize_prefill; that is not
                    // the request-level vision upload refusal this path handles, so preserve the
                    // existing worker-failure semantics for it.
                    try {
                        std::rethrow_exception(error);
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused&) {
                        // task-47: the sparse SSD backing refused growth inside start_binding().
                        // Propagate to the admission catch below, which unwinds any Bind context
                        // transaction and fails only this request with the standard message.
                        throw;
                    } catch (...) {}
                    if (instance_.program->has_context_transaction()) {
                        std::rethrow_exception(error);
                    }
                    std::string message = "vision-weight upload could not reserve device memory";
                    try {
                        std::rethrow_exception(error);
                    } catch (const std::exception& cause) {
                        if (cause.what() != nullptr && *cause.what() != '\0') {
                            message = cause.what();
                        }
                    } catch (...) {
                    }
                    {
                        std::lock_guard lock(queue_mutex_);
                        std::erase(pending_, request);
                        std::erase(paused_, request);
                    }
                    complete_error(request, std::make_exception_ptr(
                                                RequestError(RequestErrorKind::Unavailable, message)));
                    admission_decision_.reset();
                    admission_deferred_ = true;
                    request_admission_check();
                    return true;
                };
                auto reservation = bind(choice.source);
                if (binding_error) { return fail_binding(binding_error); }
                if (!reservation && !reservation.source_valid) {
                    if (!restoring) {
                        request->admission.fallback_reason =
                            resources_.source_revocations(request->id) &&
                                    !resources_.retained_source(request->id)
                                ? AdmissionFallbackReason::SourceRevoked
                                : AdmissionFallbackReason::SourceInvalid;
                    }
                    ++decision.current;
                    continue;
                }
                if (!reservation) {
                    shortage = reservation.shortage;
                    if (!own_snapshot) { retain_admission_source(request, choice, restoring); }
                    const auto protected_source = own_snapshot
                                                      ? request->suspended->snapshot_handle()
                                                      : choice.source.checkpoint;
                    const auto excluded         = protected_source
                                                      ? std::span<const Checkpoint>(&*protected_source, 1)
                                                      : std::span<const Checkpoint>{};
                    if (reclaim(shortage, restoring, excluded, &decision.reclaim)) {
                        if (instance_.program->has_context_transaction()) { return true; }
                        continue;
                    }
                    // Another waiting reference may be the only obstacle to a Move.
                    // Grant its revocation only when the resulting complete bind succeeds.
                    if (!own_snapshot) {
                        auto transferable = choice;
                        if (resources_.prepare_source(*instance_.program, *request->base_plan,
                                                      transferable, request->id, rights) &&
                            (transferable.source.consume_source != choice.source.consume_source ||
                             transferable.source.retired_points != choice.source.retired_points)) {
                            const auto transfer_started = Clock::now();
                            auto attempt                = bind(transferable.source);
                            if (binding_error) { return fail_binding(binding_error); }
                            if (attempt.source_valid) {
                                reservation.capacity_possible |= attempt.capacity_possible;
                            }
                            if (attempt) {
                                binding_started = transfer_started;
                                reservation     = std::move(attempt);
                                choice          = std::move(transferable);
                            }
                        }
                    }
                    if (!reservation) {
                        // Resident progress can release/unlock capacity. A root chunk's
                        // smaller initial allocation is not a reason to discard this source.
                        if (reservation.capacity_possible &&
                            (!resident_empty() || (!restoring && !paused_.empty()))) {
                            if (prefill_batch_report_) {
                                ++admit_probe_dec_capacity_;
                                // The shortage is the store's own arithmetic, not a scheduler guess:
                                // it says which quantity is missing and by how much, which is the
                                // difference between "really does not fit" and "fits but the pass
                                // never asks again".
                                if (admit_probe_dec_capacity_ <= 6) {
                                    // The store's own occupancy next to its shortage: "the slots are
                                    // all held" and "a released slot never came back" read the same
                                    // from the shortage alone.
                                    const auto usage = instance_.program->physical_usage();
                                    std::fprintf(stderr,
                                                 "[admit] capacity short: state_slots=%u main_pages=%u "
                                                 "backend_pages=%u host=%zu B | held state %u/%u "
                                                 "kv %u/%u\n",
                                                 shortage.state_slots, shortage.main_kv_pages,
                                                 shortage.backend_kv_pages, shortage.host_bytes,
                                                 usage.occupied.state_slots, usage.capacity.state_slots,
                                                 usage.occupied.main_kv_pages,
                                                 usage.capacity.main_kv_pages);
                                    std::fflush(stderr);
                                }
                            }
                            deferred = true;
                            break;
                        }
                        if (!restoring) {
                            request->admission.fallback_reason =
                                reservation.capacity_possible
                                    ? AdmissionFallbackReason::IsolatedCapacity
                                    : AdmissionFallbackReason::CapacityLimit;
                        }
                        ++decision.current;
                        continue;
                    }
                }
                resources_.binding_started(request->id, reservation.retired_points,
                                           reservation.consumed_source);
                const auto& source = choice.source;
                // A third-tier import is found inside binding, so there is no candidate here to read
                // a frontier from: the reservation reports what it actually reused. Reporting zero
                // would label a 296-token reuse as a root prefill in every observation.
                const std::uint32_t reused = reservation.reused_tokens != 0
                                                 ? reservation.reused_tokens
                                                 : source.reused_tokens;
                const BeginSummary begin{
                    .prompt_tokens        = request->base_plan->summary().prompt_tokens,
                    .reused_prompt_tokens = reused,
                    .prefix_reuse_path =
                        reused ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
                if (restoring) {
                    std::erase(paused_, request);
                    observe_scheduling(request, GenerationSchedulingTransition::RestoreStarted,
                                       binding_started);
                } else {
                    std::lock_guard lock(queue_mutex_);
                    scheduler_.admitted(pending_, *request, max_concurrency_);
                    std::erase(pending_, request);
                }
                request->model_state = EngineRequestState::Materializing;
                if (admit_probe) { ++admit_probe_ok_; }
                // The batching window's clock: a lane admitted now means the rest of the burst may
                // still be arriving, and the merged pass needs them to start together.
                prefill_admission_pass_ = scheduling_pass_;
                materializing_.emplace(
                    MaterializingRequest{request, LaneId{*lane}, begin, restoring, choice});
                materializing_since_ms_ = monotonic_ms();
                admission_decision_.reset();
                if (!restoring) {
                    finish_source_wait(request, binding_started);
                    request->admission.revoked_checkpoints =
                        resources_.source_revocations(request->id);
                    if (reservation.reused_tokens != 0) {
                        // The candidate said "root"; the binding turned out to reuse a third-tier
                        // run. Record what happened, not what was predicted.
                        request->admission.preferred_reused_tokens = reservation.reused_tokens;
                    }
                    request->admitted_at = binding_started;
                    request->host_timing.queue_wait_ns =
                        elapsed_ns(request->submitted, *request->admitted_at);
                    request->queue_wait_recorded = true;
                    publish_generation_start(request, begin);
                }
                checkpoint_prefetch_waiting_ = false;
                return true;
            }
                admission_decision_.reset();
                if (deferred) {
                    // Capacity, not ordering, is what refused this candidate. Remember it so the loop
                    // stops re-arming the scan until a real capacity event arrives.
                    admission_deferred_ = true;
                if (restoring) {
                    return false;
                }
                continue;
            }
            if (admission_check_pending_.load(std::memory_order_acquire)) { return true; }
            if (resident_empty()) {
                throw std::logic_error("isolated request cannot reserve its first legal unit after "
                                       "context reclamation: state=" +
                                       std::to_string(shortage.state_slots) +
                                       ", main_kv=" + std::to_string(shortage.main_kv_pages) +
                                       ", backend_kv=" + std::to_string(shortage.backend_kv_pages) +
                                       ", host_bytes=" + std::to_string(shortage.host_bytes));
            }
            if (restoring) {
                return false;
            }
            } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                // Entry requires no context transaction, and the only one that can be open here is
                // the Bind transaction start_binding() itself opened on this admission's lane
                // (reclaim()-opened transactions return true before any further throwing step).
                // Unwind that transaction; anything else cannot be attributed safely -> fail-all.
                if (instance_.program->has_context_transaction()) {
                    std::uint32_t context_lane = 0;
                    if (!lane || !instance_.program->context_transaction_lane(&context_lane) ||
                        context_lane != *lane ||
                        !instance_.program->abort_context_transaction()) {
                        throw SsdRefusalCleanupFailed{};
                    }
                }
                if (materializing_ && materializing_->request == request) {
                    materializing_.reset();
                    materializing_since_ms_ = 0;
                }
                {
                    std::lock_guard lock(queue_mutex_);
                    std::erase(pending_, request);
                    std::erase(paused_, request);
                }
                complete_error(request, std::make_exception_ptr(RequestError(
                    RequestErrorKind::Unavailable,
                    std::string("SSD backing growth refused: ") + refusal.what())));
                admission_decision_.reset();
                admission_deferred_ = true;
                request_admission_check();
                return true;
            }
        }
        return false;
    }

    void observe_scheduling(const std::shared_ptr<Request>& request,
                            GenerationSchedulingTransition transition, Clock::time_point now = {}) {
        if (!request->observation.scheduling) { return; }
        if (now == Clock::time_point{}) { now = Clock::now(); }
        const GenerationSchedulingObservation observation{
            .transition              = transition,
            .route                   = request->recovery_route,
            .engine_request_id       = request->id,
            .steady_ns               = elapsed_ns(Clock::time_point{}, now),
            .elapsed_ns              = elapsed_ns(request->submitted, now),
            .preemption_index        = request->preemption_count,
            .global_prefill_tokens   = cumulative_stats_.computed_prefill_tokens,
            .global_decode_tokens    = cumulative_stats_.committed_decode_tokens,
            .global_replayed_tokens  = cumulative_stats_.replayed_tokens,
            .request_prefill_tokens  = request->computed_prompt_tokens,
            .request_decode_tokens   = request->committed_decode_tokens,
            .request_replayed_tokens = request->replayed_tokens,
        };
        {
            std::lock_guard lock(request->mutex);
            request->events.emplace_back(
                std::make_unique<GenerationSchedulingObservation>(observation));
        }
        request->cv.notify_one();
    }

    void update_recovery(const std::shared_ptr<Request>& request, bool released = false) {
        if (!request->recovery_pending) { return; }
        request->recovery_pending = !released && request->sequence &&
                                    instance_.program->recovery_pending(*request->sequence);
        if (!request->recovery_pending) {
            if (!released) {
                observe_scheduling(request, GenerationSchedulingTransition::RecoveryComplete);
            }
            request_admission_check();
        }
    }

    // task-42: QSA host-tier long-prefill serial fallback. Runs at the scheduling point before
    // reserve_resident_units() chooses the single-lane prefill turn, so the lane handed the pass's
    // prefill unit is a lane the policy allows; the same hold mask is applied again at dispatch.
    // The pure decision (plan_host_tier_prefill_serial) holds only lanes whose remaining prompt
    // exceeds the host-tier window, and only while a merged pass cannot form. Decode/control
    // membership is built independently from slots_, so those lanes never see the mask.
    void update_host_tier_prefill_fallback() {
        host_tier_prefill_hold_mask_  = 0;
        host_tier_prefill_long_lanes_ = 0;
        host_tier_prefill_held_lanes_ = 0;
        if (!host_tier_prefill_serial_enabled_ || instance_.program == nullptr) {
            host_tier_prefill_window_tokens_ = 0;
            clear_host_tier_prefill_fallback(host_tier_prefill_serial_enabled_
                                                 ? "no program"
                                                 : "operator disabled");
            return;
        }
        const auto capacity = instance_.program->qsa_stream_capacity();
        const std::uint64_t window_blocks =
            !capacity.enabled ? 0U
            : capacity.window_blocks_after_min > 0 ? capacity.window_blocks_after_min
                                                   : capacity.window_blocks_after_max;
        const std::uint64_t window_tokens =
            models::text_arch::execution::qsa_host_tier_window_tokens(window_blocks);
        host_tier_prefill_window_tokens_ = window_tokens;
        if (window_tokens == 0) {
            clear_host_tier_prefill_fallback("no QSA host tier");
            return;
        }
        std::array<models::text_arch::execution::HostTierPrefillLane, kMaximumConcurrency> lanes{};
        std::size_t count = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !request->is_prefilling()) { continue; }
            const std::uint32_t remaining = instance_.program->prefill_remaining(lane);
            if (remaining == 0) { continue; }
            lanes[count++] = models::text_arch::execution::HostTierPrefillLane{
                .lane = lane,
                .remaining = remaining,
                .order = request->id,
                .prefilling = true,
                .dispatchable = !request->cancelled.load(std::memory_order_acquire) &&
                                !request->capture_pending,
            };
        }
        // "Merge can form this pass" mirrors the actual merged dispatch gate: merge enabled, no
        // capacity-progress owner (the merged attempt is skipped for it), and a rectangle of at
        // least two lanes priced by the same Program arithmetic the executor and fit block use.
        bool merge_can_form = false;
        if (prefill_merge_active() && !scheduler_.progress_owner()) {
            std::array<std::uint32_t, kMaximumConcurrency> priced{};
            const std::size_t queued = instance_.program->prefill_merge_candidate_counts(
                std::span<std::uint32_t>(priced.data(), priced.size()));
            const auto fit = models::text_arch::execution::prefill_batch_fit(
                std::span<const std::uint32_t>(priced.data(), queued));
            // task-40: candidate counts now skip ineligible lanes (capture-pending, vision/MTP
            // narrow, capture-frontier steps) and are priority-ordered. A priced rectangle can
            // therefore exist while the executor still declines this pass to give one lane its
            // single-lane turn; mirror that yield so the serial fallback does not hold the lane
            // the executor is about to dispatch.
            merge_can_form = fit.lanes >= 2 && fit.width > 0 &&
                             !instance_.program->prefill_merge_needs_single_lane_turn();
        }
        // A scheduler progress owner is a liveness turn (capacity handoff). It must never be
        // held, so while it is a dispatchable prefill lane it becomes the serial owner.
        std::uint32_t current_owner = host_tier_prefill_owner_;
        if (const auto progress = scheduler_.progress_owner(); progress.has_value()) {
            for (std::size_t i = 0; i < count; ++i) {
                if (slots_[lanes[i].lane]->id == *progress && lanes[i].dispatchable) {
                    current_owner = lanes[i].lane;
                    break;
                }
            }
        }
        const auto plan = models::text_arch::execution::plan_host_tier_prefill_serial(
            std::span<const models::text_arch::execution::HostTierPrefillLane>(lanes.data(),
                                                                                count),
            window_tokens, current_owner, merge_can_form, host_tier_prefill_serial_enabled_);
        host_tier_prefill_long_lanes_ = plan.long_lanes;
        host_tier_prefill_held_lanes_ = plan.held_lanes;
        host_tier_prefill_hold_mask_  = plan.hold_mask;
        const bool was_active         = host_tier_prefill_serial_active_;
        const std::uint32_t previous_owner = host_tier_prefill_owner_;
        host_tier_prefill_owner_ =
            plan.active ? plan.owner_lane : models::text_arch::execution::kHostTierPrefillNoLane;
        host_tier_prefill_serial_active_ = plan.active;
        if (plan.active != was_active ||
            (plan.active && previous_owner != plan.owner_lane)) {
            if (plan.active) {
                const auto& owner = slots_[plan.owner_lane];
                std::fprintf(stderr,
                             "[prefill-admission] host-tier long-prefill serial: ON owner=lane%u "
                             "id=%llu remaining=%u window=%llu tokens (%llu blocks) long=%u "
                             "held=%u mask=0x%x merge=unavailable\n",
                             plan.owner_lane, static_cast<unsigned long long>(owner->id),
                             instance_.program->prefill_remaining(plan.owner_lane),
                             static_cast<unsigned long long>(window_tokens),
                             static_cast<unsigned long long>(window_blocks), plan.long_lanes,
                             plan.held_lanes, plan.hold_mask);
            } else {
                std::fprintf(stderr,
                             "[prefill-admission] host-tier long-prefill serial: OFF long=%u "
                             "held=%u window=%llu tokens (%llu blocks)\n",
                             plan.long_lanes, plan.held_lanes,
                             static_cast<unsigned long long>(window_tokens),
                             static_cast<unsigned long long>(window_blocks));
            }
            std::fflush(stderr);
        }
    }

    void clear_host_tier_prefill_fallback(const char* reason) {
        if (host_tier_prefill_serial_active_) {
            std::fprintf(stderr,
                         "[prefill-admission] host-tier long-prefill serial: OFF (%s)\n", reason);
            std::fflush(stderr);
        }
        host_tier_prefill_serial_active_ = false;
        host_tier_prefill_owner_ = models::text_arch::execution::kHostTierPrefillNoLane;
        host_tier_prefill_hold_mask_  = 0;
        host_tier_prefill_long_lanes_ = 0;
        host_tier_prefill_held_lanes_ = 0;
    }

    enum class ReservationScope { Round, Prefill };

    void reserve_resident_units(ReservationScope scope = ReservationScope::Round) {
        runnable_units_.fill(false);
        // task-42: recompute the host-tier long-prefill fallback for this pass before choosing
        // the single-lane prefill candidate below.
        update_host_tier_prefill_fallback();
        // upstream a754fcf3: the service turn owns the next capacity handoff. Capacity released
        // for a suspended owner cannot be borrowed by resident growth, and non-owners may not
        // change capacity ownership while the turn is active.
        const auto owner = scheduler_.progress_owner();
        std::optional<std::uint32_t> priority;
        std::optional<std::uint32_t> recovering;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request || !request->sequence || request->is_model_finished()) { continue; }
            if (request->id == owner) { priority = lane; }
            if (request->recovery_pending) {
                if (recovering) { throw std::logic_error("multiple protected recoveries"); }
                recovering = lane;
            }
        }
        if (owner && !priority) { return; }
        // The owner's prefill/replay turn is the one this pass staffs first. Local prefill has
        // no continuation handle to yield (the merged-prefill container owns its rows), so the
        // owner simply takes the prefill slot instead of someone else's.
        const auto priority_prefill = priority && (slots_[*priority]->is_prefilling() ||
                                                   slots_[*priority]->is_replaying())
                                          ? priority
                                          : std::nullopt;
        // task-42: a held long prefill lane must not be handed this pass's single-lane prefill
        // turn, or the pass would reserve a unit for the lane and then leave it undispatched.
        // The short/medium lanes and the selected owner stay in the candidate view.
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> prefill_candidates = slots_;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (host_tier_prefill_hold_mask_ & (1U << lane)) { prefill_candidates[lane].reset(); }
        }
        const auto prefill = priority_prefill ? priority_prefill
                                              : scheduler_.next_prefill(prefill_candidates,
                                                                        max_concurrency_);
        std::vector<std::uint32_t> candidates;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request || request->capture_pending || !request->sequence ||
                request->cancelled.load(std::memory_order_acquire) ||
                instance_.program->context_blocks(*request->sequence)) {
                continue;
            }
            if (prefill == lane || (scope == ReservationScope::Round &&
                                    (request->is_control_ready() || request->is_decode_ready()))) {
                candidates.push_back(lane);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
            if (a == b) { return false; }
            if (priority == a || priority == b) { return priority == a; }
            if (recovering == a || recovering == b) { return recovering == a; }
            return slots_[a]->id < slots_[b]->id;
        });
        // port (sm_89): at most ONE growth refusal per pass. A refusal frees that lane's pages, so the
        // lanes still waiting in this list have room again on the next pass; refusing them all here
        // would answer a shared edge by failing every participant.
        bool refused_lane = false;
        for (const auto lane : candidates) {
            if (refused_lane) { break; }
            const auto request = slots_[lane];
            // Reclaiming for an earlier row may already have paused this candidate.
            if (!request || !request->sequence || request->capture_pending ||
                request->cancelled.load(std::memory_order_acquire) ||
                instance_.program->context_blocks(*request->sequence) ||
                !(request->is_control_ready() || request->is_decode_ready() ||
                  request->is_prefilling() || request->is_replaying())) {
                if (priority == lane) { return; }
                continue;
            }
            const ExecutionUnit unit{
                *request->sequence,
                request->is_control_ready()  ? UnitKind::Control
                : request->is_decode_ready() ? UnitKind::Decode
                : request->is_replaying()    ? UnitKind::Replay
                                             : UnitKind::Prefill,
                request->is_control_ready()
                    ? static_cast<std::uint32_t>(request->output.pending_control_tokens().size())
                : request->is_decode_ready()
                    ? (request->recovery_pending ? 1U
                                                 : request->output.model_token_budget_remaining(
                                                       request->budget->remaining()))
                    : 0U};
            // port (sm_89): the same bound the Program checks at the step, asked BEFORE the unit is
            // reserved - so an overrun is refused as one request instead of entering the
            // reclaim/pause path, where a request that can never obtain a legal unit ends up paused
            // with nobody driving it back. Prefill/Replay grow at most to the prompt, which admission
            // already bounded; a Control step grows by its own token count.
            if (const std::uint32_t resident_limit = instance_.program->kv_residency_token_limit();
                resident_limit != 0) {
                const std::uint32_t live =
                    instance_.program->sequence_execution_frontier(*request->sequence);
                const std::uint32_t growth =
                    request->is_control_ready()  ? unit.tokens
                    : request->is_decode_ready() ? instance_.program->kv_residency_step_growth()
                                                 : 0U;
                // port (sm_89, V10-84): under read-set pricing the quantity that has to fit is the
                // set this step addresses (plus its own growth), not the history the frontier
                // measures - a lane may legitimately grow past the arena, and then the step pages
                // its non-addressed pages back in. 0 means the lane is not priced that way (or is
                // empty), and the whole-history bound below is the right one for it. A Control step
                // keeps the whole-history bound on purpose: its write set is the control block's
                // own token count, which the Program never sees, so its price would be short.
                const bool read_priced_unit = instance_.program->kv_read_priced() &&
                                              !request->is_control_ready();
                const std::uint32_t priced = read_priced_unit
                                                 ? instance_.program->kv_read_set_lane_tokens(lane)
                                                 : 0U;
                if ((priced != 0 ? priced : live + growth) > resident_limit) {
                    refuse_kv_residency(request, live, resident_limit, priced);
                    continue;
                }
            }
            std::optional<typename ResourceManagement::ReclaimCursor> cursor;
            for (;;) {
                const auto result = instance_.program->reserve_units({&unit, 1});
                if (result) {
                    runnable_units_[lane] = true;
                    break;
                }
                if (instance_.program->has_context_transaction()) {
                    if (priority == lane) { return; }
                    break;
                }
                // Only the turn owner may change capacity ownership under pressure; a new
                // contender claims the next turn instead of borrowing the current one's.
                if (scheduler_.progress_owner() && scheduler_.progress_owner() != request->id) {
                    scheduler_.require_progress(request->id);
                    break;
                }
                if (!cursor) { cursor.emplace(resources_.begin_reclaim(*instance_.program)); }
                if (reclaim(result.shortage, false, {}, &*cursor)) {
                    if (!instance_.program->has_context_transaction()) { continue; }
                    break;
                }
                if (request->recovery_pending) {
                    throw std::logic_error("protected recovery exceeded its Native reservation");
                }
                // port (sm_89): under a residency contract a growth with no candidate to preempt is
                // not a shortage - it is this request's history no longer fitting beside its peers.
                // Only the Device KV pool turns a shortage into that property; a state-slot or Host
                // shortage is transient, and preemption stays the answer there.
                if (result.shortage.main_kv_pages != 0 &&
                    instance_.program->kv_residency_token_limit() != 0 &&
                    !resident_growth_can_preempt(lane, candidates)) {
                    refuse_kv_residency_growth(lane, request);
                    if (priority == lane) { return; }
                    // Leave the retry loop for this candidate (not the pass): the next lane gets its
                    // own turn, and the refused one is already finished.
                    refused_lane = true;
                    break;
                }
                // A pause is a promise that some other holder can give the pages back. When this is
                // the only resident request and nothing is paused with a snapshot, nobody can: the
                // victim would be this request, and no timer drives a paused lane back. Measured at
                // 256K (2026-11-22, reproduced with --spec none, so it is not the draft backend): a
                // 163k prompt cold-prefilling beside a 2558-page restored prefix filled the
                // 4,682-page pool, the next page would not come, and the only request paused itself
                // -- paused=1 running=0, 2% host, ten minutes, until the client gave up. Refusing it
                // is the length property it is: the caller gets an answer, and the engine keeps
                // serving.
                if (!other_pause_candidate(lane)) {
                    refuse_kv_pool_exhausted(request, result.shortage);
                    if (priority == lane) { return; }
                    refused_lane = true;
                    break;
                }
                // task-85: queued state growth owns the next capacity change; do not open a pause
                // context transaction that would block the grow and recreate the interlock.
                // Resident units that already reserved continue to execute.
                if (state_grow_priority_) { break; }
                scheduler_.require_progress(request->id);
                if (pause_resident(lane) || pause_reclaim_victim()) { return; }
                throw std::logic_error("progress owner cannot obtain its legal unit");
            }
        }
        if (prefill && runnable_units_[*prefill]) {
            // task-47: prepare_capture()/reclaim() inside the capture staging can hit a typed SSD
            // refusal (host-tier growth while staging or reclaiming). Fail only the capture's
            // request and keep the worker serving; keep its shared_ptr alive across the failure
            // because complete_error() clears slots_[lane].
            const auto capture_request = slots_[*prefill];
            const auto capture_started = Clock::now();
            bool capture_ready         = false;
            try {
                capture_ready = prepare_semantic_capture(capture_request);
            } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                if (!handle_ssd_backing_refusal(capture_request, refusal)) {
                    throw SsdRefusalCleanupFailed{};
                }
                capture_ready = false;
            }
            report_boundary_work(
                "capture stage", capture_request->id,
                std::chrono::duration<double>(Clock::now() - capture_started).count(),
                capture_request->base_plan ? capture_request->base_plan->summary().prompt_tokens
                                           : 0U);
            if (!capture_ready) { runnable_units_[*prefill] = false; }
        }
        // A pause may have selected an already licensed younger row. Its permit belongs
        // to Native cleanup, and it must not enter this cycle's compact execution batch.
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!slots_[lane] || slots_[lane]->model_state == EngineRequestState::Pausing ||
                (slots_[lane]->sequence &&
                 instance_.program->context_blocks(*slots_[lane]->sequence))) {
                runnable_units_[lane] = false;
            }
        }
    }

    // port (sm_89): NINFER_EXPERT_POOL_CYCLE="<round>,<percent>" hands part of the expert pool
    // back to the driver at a round boundary and restores it on the next round. This is a
    // measurement knob: dropping a window only costs that layer a re-upload, because every bank
    // keeps `window_slots` slots whatever the window count is.
    void maybe_cycle_expert_pool() {
        if (!expert_pool_cycle_parsed_) {
            expert_pool_cycle_parsed_ = true;
            if (const char* value = std::getenv("NINFER_EXPERT_POOL_CYCLE")) {
                unsigned long long step = 0;
                int percent             = 0;
                if (std::sscanf(value, "%llu,%d", &step, &percent) == 2 && percent > 0 &&
                    percent < 100) {
                    expert_pool_step_    = step;
                    expert_pool_percent_ = percent;
                    expert_pool_full_    = instance_.expert_pool_capacity();
                }
            }
        }
        const auto round = ++expert_pool_rounds_;
        if (expert_pool_percent_ == 0 || expert_pool_full_ == 0) { return; }
        if (round == expert_pool_step_) {
            (void)instance_.resize_expert_pool(expert_pool_full_ / 100 * expert_pool_percent_);
        } else if (round == expert_pool_step_ + 1) {
            (void)instance_.resize_expert_pool(expert_pool_full_);
        }
    }

    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        ProgramCallScope program_call(*this);
        RoundMasks masks;
        bool constrained = false;
        for (std::size_t row = 0; row < membership.size; ++row) {
            masks.outputs[row] = &slots_[membership.lane_span()[row]]->output;
            constrained |= masks.outputs[row]->constrained();
        }
        auto pending = instance_.program->decode(
            membership.sequence_span(), membership.budget_span(), &program_call.failed_timing(),
            constrained ? &masks : nullptr);
        program_call.finish(pending.execution_timing());
        commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
        publish_runtime_stats();
    }

    void run_control_batch(const ControlMembership& membership) {
        nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                        static_cast<std::uint64_t>(membership.size));
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() !=
                static_cast<std::size_t>(membership.row_stride) * membership.size) {
            throw std::logic_error("thinking control membership is invalid");
        }

        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        bool generated_staged         = false;
        const auto rollback_generated = [&]() {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < membership.size; ++row) {
                const auto& request = slots_[membership.lanes[row]];
                if (request != nullptr) { request->output.discard_preview(); }
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };

        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr) {
                throw std::logic_error("thinking control membership lost its request");
            }
            generated_sizes[row] = request->generated.size();
        }
        generated_staged = true;
        runtime::ExecutionTiming control_timing{};
        try {
            for (std::size_t row = 0; row < membership.size; ++row) {
                const std::uint32_t lane = membership.lanes[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->is_control_ready() ||
                    request->capture_pending || !request->budget || !request->sequence ||
                    !request->lane || request->lane->value != lane) {
                    throw std::logic_error("thinking control row lost its active request");
                }
                const std::span<const TokenId> tokens =
                    std::span<const TokenId>(membership.tokens)
                        .subspan(row * membership.row_stride, membership.row_stride);
                const OutputDecision decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                    decision.continuation != ContinuationAction::Decode ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                prefix_execution_splits[row] = decision.prefix_execution_split_after;
                if (request->generated.size() > request->generated.capacity() ||
                    tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error(
                        "admission did not reserve thinking-control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
            }
            phase.pause_range();
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
                membership.sequence_span(), membership.tokens, membership.row_stride,
                std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                              membership.size),
                &program_call.failed_timing());
            control_timing = timing;
            program_call.finish(timing);
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;

        ++cumulative_stats_.host_work.control_units;
        for (const std::uint32_t lane : membership.lane_span()) {
            ++slots_[lane]->host_timing.control_units;
            slots_[lane]->committed_decode_tokens += membership.row_stride;
        }
        cumulative_stats_.committed_decode_tokens += membership.size * membership.row_stride;

        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            request->budget->commit(membership.row_stride);
            record_service(request->id, membership.row_stride != 0,
                           execution_elapsed_ns(control_timing));
            auto timing = record_committed_output(request, membership.row_stride);
            append_output(request, request->output.commit_preview(), std::move(timing), &phase);
            if (fail_output(request)) { continue; }
            update_recovery(request);
            request->model_state = EngineRequestState::DecodeReady;
        }
        publish_runtime_stats();
    }

    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state.
    //
    // worker_phase_ is the last thing the pass said it was doing: a plain pointer store on the hot
    // path, read only when the worker dies. A failure that names only "KV address-space handle is
    // stale" does not say WHICH call held the stale handle, and the addresses involved are gone by
    // the time anyone reads the log - measured 2026-11-24, a checkpoint released at a publish left a
    // handle stale and the message alone left four candidate call sites.
    // Read by the worker on its failure path and by the hang watchdog from another thread, so it is
    // atomic: a plain pointer written by one thread and read by two is exactly the kind of race a
    // diagnostic must not introduce.
    std::atomic<const char*> worker_phase_{"idle"};

    // A hang is the one failure the worker cannot report: it is inside a turn that never returns.
    // Measured 2026-11-25: the engine logged nothing for 85 minutes mid-prefill (no throughput lines
    // at all, then "host 4798.7% (4m 0.2s)" when the blocked call finally returned) and 38 client
    // requests were lost with no indication of where the time went. This thread watches the heartbeat
    // and says which phase went quiet, once per stall and again every five minutes.
    static constexpr std::uint64_t kHangReportMs   = 20000;
    static constexpr std::uint64_t kHangReminderMs = 300000;

    void report_hang(std::uint64_t stalled_ms) const noexcept {
        RuntimeStats stats;
        {
            std::lock_guard lock(stats_mutex_);
            stats = published_stats_;
        }
        std::size_t waiting = 0;
        {
            std::lock_guard lock(queue_mutex_);
            waiting = pending_.size();
        }
        // Only a stall with work outstanding is a hang. An idle engine (nothing queued, no lane busy)
        // legitimately takes no turns - warmup and the gap between requests both look like that - and
        // reporting those would bury the real one.
        if (waiting == 0 && stats.prefilling_requests == 0 && stats.decode_ready_requests == 0) {
            return;
        }
        std::fprintf(stderr,
                     "[hang] no scheduling pass for %.1f s | phase=%s | waiting=%zu | "
                     "prefilling=%u decode_ready=%u\n",
                     static_cast<double>(stalled_ms) / 1000.0,
                     worker_phase_.load(std::memory_order_relaxed), waiting,
                     stats.prefilling_requests, stats.decode_ready_requests);
        std::fflush(stderr);
    }

    void hang_watchdog_loop() noexcept {
        bool reported              = false;
        std::uint64_t reported_at  = 0;
        while (!watchdog_stop_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const auto last = last_pass_ms_.load(std::memory_order_relaxed);
            if (last == 0) { continue; }
            const auto now = monotonic_ms();
            if (now <= last) { continue; }
            const auto stalled = now - last;
            if (stalled < kHangReportMs) {
                reported = false;
                continue;
            }
            if (reported && now - reported_at < kHangReminderMs) { continue; }
            reported    = true;
            reported_at = now;
            report_hang(stalled);
        }
    }

    void log_worker_failure(std::exception_ptr error) const noexcept {
        const auto report = [&](const char* reason) {
            std::fprintf(stderr,
                         "NInfer worker failed: %s | phase=%s progress_owner=%llu paused=%zu "
                         "context=%d materializing=%d\n",
                         reason, worker_phase_.load(std::memory_order_relaxed),
                         static_cast<unsigned long long>(scheduler_.progress_owner().value_or(0)),
                         paused_.size(), instance_.program->has_context_transaction() ? 1 : 0,
                         materializing_.has_value() ? 1 : 0);
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request) {
                    std::fprintf(stderr, "  request=%llu lane=%u state=%u recovery=%d\n",
                                 static_cast<unsigned long long>(request->id), lane,
                                 static_cast<unsigned>(request->model_state),
                                 request->recovery_pending ? 1 : 0);
                }
            }
            std::fflush(stderr);
        };
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& cause) { report(cause.what()); } catch (...) {
            report("non-standard exception");
        }
    }

    void fail_all_locked(std::exception_ptr error) noexcept {
        std::deque<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.swap(pending_);
        }
        scheduler_ = Scheduling{};
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        // Native retires all transfer readers before any external checkpoint owner is destroyed.
        instance_.program->fail_all_cleanup();
        materializing_.reset();
        admission_decision_.reset();
        for (auto& decision : capture_decisions_) { decision.reset(); }
        context_owner_.reset();
        std::vector<std::shared_ptr<Request>> paused;
        paused.swap(paused_);
        const auto residents = slots_;
        const auto release   = [&](const std::shared_ptr<Request>& request) {
            if (request && prepare_completion(request)) { release_request(request); }
        };
        for (const auto& request : paused) { release(request); }
        for (const auto& request : residents) { release(request); }
        release(materializing_request);
        for (const auto& request : pending) { release(request); }
        resources_.release_all(*instance_.program);
        publish_runtime_stats();
        const auto publish = [&](const std::shared_ptr<Request>& request) {
            if (request) { publish_completion(request, {}, error); }
        };
        for (const auto& request : paused) { publish(request); }
        for (const auto& request : residents) { publish(request); }
        publish(materializing_request);
        for (const auto& request : pending) { publish(request); }
    }

    // ---------------------------------------------------------------------------------------
    // Runtime WDDM governor (docs section 205; universal, opt-out NINFER_WDDM_GOVERNOR=0). The
    // startup auto-safe can only inspect free VRAM once, before
    // pools exist. This governor samples free VRAM at worker scheduling boundaries and applies
    // only controls whose safety contracts already exist:
    //   * effective scheduling mode auto/performance -> stable (saved requested mode restored);
    //   * admission concurrency -> 1 while pressure is active (in-flight lanes drain normally);
    //   * expert cache pool shrink through park_expert_pool_resize -> the idle contract. That is
    //     the only pool here whose resize returns VMM segments to the driver. If a request is in
    //     flight the target simply stays parked until outstanding==0; nothing is unmapped under a
    //     live kernel.
    // KV-page shrink only changes admission capacity (its driver reservation is never returned),
    // StateImage backing and QSA-stream planes are construction-fixed, and whole-step decode
    // graphs have no safe lazy re-instantiation path: the governor reports none of those as freed.
    // ---------------------------------------------------------------------------------------
    static double wddm_env_positive(const char* name, double fallback) noexcept {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') return fallback;
        char* end = nullptr;
        const double parsed = std::strtod(value, &end);
        return end != value && parsed > 0.0 ? parsed : fallback;
    }

    // The pre-pressure baseline and every post-release decision are read from this one snapshot;
    // no restore target is a literal. `static_seats` records whether the host tier owned a static
    // seat complement (the grow path replans it from the same profile rows and repivots).
    [[nodiscard]] WddmPressureSnapshot wddm_pressure_snapshot() const noexcept {
        WddmPressureSnapshot snapshot;
        snapshot.pool_bytes = instance_.expert_pool_capacity();
        if (instance_.program != nullptr) {
            const auto qsa = instance_.program->qsa_stream_capacity();
            snapshot.qsa_enabled = qsa.enabled;
            snapshot.qsa_slots = qsa.slots_after;
            snapshot.qsa_window_blocks = qsa.window_blocks_after_min;
            snapshot.graphs_released = instance_.program->decode_graphs_released();
            snapshot.graph_recapture_disabled =
                instance_.program->decode_graph_recapture_disabled();
        }
        if (instance_.expert_host_residency != nullptr) {
            snapshot.static_seats = instance_.expert_host_residency->static_seats();
        }
        return snapshot;
    }

    void init_wddm_governor() noexcept {
        requested_mode_ = models::text_arch::execution::policy_controller().mode;
        wddm_governor_enabled_ = ninfer::controller_wddm_governor_enabled();
        if (!wddm_governor_enabled_) return;
        // The gate only selects the recipe owner; WDDM memory policy belongs to an actually applied
        // recipe scene. A short-context precision/e2/q4native launch records variant recognition
        // but ignores recipe defaults, so it must not enter the governor's resize path either.
        if (ninfer::controller_recipe_explicit_requested() &&
            !ninfer::controller_recipe_startup().applied) {
            wddm_governor_enabled_ = false;
            std::fprintf(stderr,
                         "[wddm-governor] disabled: recipe gate is set but no recipe profile was "
                         "applied for this scene\n");
            std::fflush(stderr);
            return;
        }
        // Measured stable-EC target on the unified 262k layout: idle free ~1.1-1.2 GiB,
        // 132k prompt min free ~931 MiB without WDDM. Keep LOW below that transient floor
        // and HIGH below the target band so a pressure entry can release again.
        wddm_low_mib_ = wddm_env_positive("NINFER_WDDM_GOVERNOR_LOW_MIB", 850.0);
        wddm_high_mib_ = wddm_env_positive("NINFER_WDDM_GOVERNOR_HIGH_MIB", 1100.0);
        if (wddm_high_mib_ <= wddm_low_mib_) wddm_high_mib_ = wddm_low_mib_ + 300.0;
        wddm_sample_ms_ = static_cast<std::uint64_t>(
            std::max(10.0, wddm_env_positive("NINFER_WDDM_GOVERNOR_SAMPLE_MS", 200.0)));
        wddm_trigger_samples_ = static_cast<std::uint32_t>(
            std::max(1.0, wddm_env_positive("NINFER_WDDM_GOVERNOR_TRIGGER_SAMPLES", 3.0)));
        wddm_release_samples_ = static_cast<std::uint32_t>(
            std::max(1.0, wddm_env_positive("NINFER_WDDM_GOVERNOR_RELEASE_SAMPLES", 10.0)));
        wddm_step_mib_ =
            std::max(64.0, wddm_env_positive("NINFER_WDDM_GOVERNOR_STEP_MIB", 512.0));
        wddm_pool_floor_mib_ =
            std::max(1024.0, wddm_env_positive("NINFER_WDDM_GOVERNOR_POOL_FLOOR_MIB", 1024.0));
        // task-92: release retained caches proactively when free comes within this margin of
        // LOW (default 150 MiB), before 3 low samples enter pressure. "0" disables the early
        // drop; negative/invalid values fall back to the default.
        {
            // DEFAULT 0: early drop at low+150 MiB fired continuously during normal long-agent
            // traffic (free fluctuates 850-1000 while prefilling), invalidating every retained
            // prefix on each tick and turning every turn into a cold prefill. Retained caches are
            // bounded by the retained-cache quota; this margin is opt-in only for diagnostics.
            constexpr double kDefaultEarlyDropMarginMib = 0.0;
            const char* text = std::getenv("NINFER_WDDM_EARLY_DROP_MARGIN_MIB");
            double margin = kDefaultEarlyDropMarginMib;
            if (text != nullptr && *text != '\0') {
                char* end = nullptr;
                const double parsed = std::strtod(text, &end);
                if (end != text && parsed >= 0.0) { margin = parsed; }
            }
            wddm_early_drop_margin_mib_ = margin;
        }
        if (instance_.program != nullptr) {
            const auto qsa = instance_.program->qsa_stream_capacity();
            if (qsa.enabled) {
                qsa_resize_available_ = true;
                qsa_baseline_window_blocks_ = qsa.window_blocks_after_min;
                qsa_baseline_slots_ = qsa.slots_after;
                qsa_construction_window_blocks_ = qsa.window_blocks_after_min;
                qsa_construction_slots_ = qsa.slots_after;
                std::fprintf(stderr,
                             "[wddm-governor] QSA host-tier runtime resize available: slots=%d "
                             "window=%llu-%llu rows=%llu; pressure target slots=%d window=%llu "
                             "(mode cap %llu)\n",
                             qsa.slots_after,
                             static_cast<unsigned long long>(qsa.window_blocks_after_min),
                             static_cast<unsigned long long>(qsa.window_blocks_after_max),
                             static_cast<unsigned long long>(qsa.table_rows),
                             wddm_pressure_qsa_slots_target_for(
                                 qsa_pressure_slots_target_for(qsa_construction_slots_,
                                                               qsa.table_rows),
                                 qsa_pressure_slots_target_for(qsa.slots_after,
                                                               qsa.table_rows),
                                 qsa.slots_after),
                             static_cast<unsigned long long>(
                                 std::min<std::uint64_t>(
                                     qsa.window_blocks_after_min,
                                     state_profile_qsa_window_cap(requested_mode_))),
                             static_cast<unsigned long long>(
                                 state_profile_qsa_window_cap(requested_mode_)));
            }
        }
        std::fprintf(stderr,
                     "[wddm-governor] init enabled=1 low=%.0fMiB high=%.0fMiB sample=%llums "
                     "trigger=%u release=%u step=%.0fMiB pool_floor=%.0fMiB (recipe gate; "
                     "NINFER_WDDM_GOVERNOR=0 opts out)\n",
                     wddm_low_mib_, wddm_high_mib_,
                     static_cast<unsigned long long>(wddm_sample_ms_), wddm_trigger_samples_,
                     wddm_release_samples_, wddm_step_mib_, wddm_pool_floor_mib_);
        std::fflush(stderr);
    }

    void wddm_governor_request_shrink(double free_mib, std::uint64_t now) {
        if (pending_pool_resize_mb_.load(std::memory_order_acquire) > 0.0 ||
            pending_kv_pages_.load(std::memory_order_acquire) > 0.0) return;
        if (wddm_next_shrink_ms_ != 0 && now < wddm_next_shrink_ms_) return;
        const double cap_mb = static_cast<double>(instance_.expert_pool_capacity() >> 20);
        double safe_floor_mib = wddm_pool_floor_mib_;
        const double adaptive_floor_mib = instance_.adaptive_pool_floor_mib();
        if (adaptive_floor_mib > safe_floor_mib) {
            safe_floor_mib = std::ceil(adaptive_floor_mib);
        }
        if (cap_mb <= safe_floor_mib + 0.5) {
            std::fprintf(stderr,
                         "[wddm-governor] expert_pool cannot shrink further: capacity=%.0fMiB "
                         "floor=%.0fMiB (adaptive seat geometry floor=%.0fMiB) free=%.1fMiB "
                         "(other runtime-fixed pools are not claimed as freeable)\n",
                         cap_mb, safe_floor_mib, adaptive_floor_mib, free_mib);
            std::fflush(stderr);
            wddm_next_shrink_ms_ = now + std::max<std::uint64_t>(10000, wddm_sample_ms_ * 20);
            return;
        }
        // Aim above the release threshold, rounded up to at least one step, so one action can
        // leave the pressure band without repeated micro-shrinks. Never grow here.
        const double desired_free = wddm_high_mib_ + 128.0;
        const double deficit = std::max(0.0, desired_free - free_mib);
        double units = std::ceil(deficit / wddm_step_mib_);
        if (units < 1.0) units = 1.0;
        const double target =
            std::floor(std::max(safe_floor_mib, cap_mb - units * wddm_step_mib_));
        if (target >= cap_mb - 0.5) return;
        if (adaptive_floor_mib > 0.0 && target <= adaptive_floor_mib + 0.5 &&
            target > wddm_pool_floor_mib_ + 0.5) {
            std::fprintf(stderr,
                         "[wddm-governor] expert_pool shrink limited to safe seat floor %.0fMiB "
                         "(adaptive host window; free=%.1fMiB); cache relief/monitor continue\n",
                         target, free_mib);
            std::fflush(stderr);
        }
        if (!park_expert_pool_resize(target)) {
            std::fprintf(stderr, "[wddm-governor] expert_pool park refused target=%.0fMiB\n",
                         target);
            std::fflush(stderr);
            wddm_next_shrink_ms_ = now + 2000;
            return;
        }
        wddm_next_shrink_ms_ = now + std::max<std::uint64_t>(2000, wddm_sample_ms_ * 10);
        std::fprintf(stderr,
                     "[wddm-governor] expert_pool shrink requested %.0f -> %.0f MiB "
                     "(free=%.1fMiB low=%.0f high=%.0f; applies only through the existing idle "
                     "contract)\n",
                     cap_mb, target, free_mib, wddm_low_mib_, wddm_high_mib_);
        std::fflush(stderr);
    }

    void wddm_governor_enter(double free_mib, std::uint64_t now) {
        wddm_governor_active_ = true;
        wddm_low_count_ = 0;
        wddm_high_count_ = 0;
        wddm_recovery_retry_at_ms_ = 0;
        wddm_recovery_failures_ = 0;
        // Save the pre-pressure baseline before any governor mutation. The QSA window baseline is
        // clamped to the restored mode's cap only at release: the active Stable overlay must not
        // narrow the target restored to a Performance request.
        const auto baseline_snapshot = wddm_pressure_snapshot();
        if (wddm_recovery_.on_pressure_enter(baseline_snapshot)) {
            // The settled pre-pressure QSA geometry becomes the runtime baseline for later mode
            // changes as well; otherwise a post-recovery mode switch would park a stale
            // construction-capacity target and could undo the controller's QSA/pool trade.
            if (baseline_snapshot.qsa_enabled && baseline_snapshot.qsa_slots > 0 &&
                baseline_snapshot.qsa_window_blocks > 0) {
                qsa_baseline_slots_ = baseline_snapshot.qsa_slots;
                qsa_baseline_window_blocks_ = baseline_snapshot.qsa_window_blocks;
            }
            std::fprintf(stderr,
                         "[wddm-governor] pressure baseline saved: pool=%.0f MiB, QSA slots=%d "
                         "window=%llu (enabled=%d), static_host_seats=%d, graphs_released=%d "
                         "recapture_disabled=%d\n",
                         static_cast<double>(baseline_snapshot.pool_bytes) / 1048576.0,
                         baseline_snapshot.qsa_slots,
                         static_cast<unsigned long long>(baseline_snapshot.qsa_window_blocks),
                         baseline_snapshot.qsa_enabled ? 1 : 0,
                         baseline_snapshot.static_seats ? 1 : 0,
                         baseline_snapshot.graphs_released ? 1 : 0,
                         baseline_snapshot.graph_recapture_disabled ? 1 : 0);
            std::fflush(stderr);
        } else {
            std::fprintf(stderr,
                         "[wddm-governor] pressure re-entered before recovery finished: keeping "
                         "the original baseline pool=%.0f MiB (current %.0f MiB)\n",
                         static_cast<double>(wddm_recovery_.baseline().pool_bytes) / 1048576.0,
                         static_cast<double>(baseline_snapshot.pool_bytes) / 1048576.0);
            std::fflush(stderr);
        }
        // A QSA target parked before/under an earlier pressure decision must not land after the
        // pressure state changes; the governor recomputes its target from the saved baseline.
        pending_qsa_resize_.store(0, std::memory_order_release);
        // task-87: the state-profile intent is re-evaluated from the recovered baseline, never
        // carried across a pressure entry; EC headroom coordination is released as well.
        state_profile_qsa_pending_.store(false, std::memory_order_release);
        state_profile_qsa_hold_headroom_ = false;
        // A growth the dial parked before this sample must not land after the safety decision.
        // The governor owns the pool direction while pressure is active; the dial drops its
        // in-flight verdict and restarts its observation epoch.
        const double capacity_mb = static_cast<double>(instance_.expert_pool_capacity() >> 20);
        if (pending_pool_resize_mb_.load(std::memory_order_acquire) > capacity_mb + 0.5) {
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            models::text_arch::execution::policy_controller().note_pool_growth_cancelled();
            std::fprintf(stderr,
                         "[wddm-governor] pending expert_pool growth cancelled at pressure entry\n");
            std::fflush(stderr);
        }
        wddm_saved_concurrency_ = active_concurrency_.load(std::memory_order_acquire);
        auto& controller = models::text_arch::execution::policy_controller();
        const auto previous_effective = controller.mode;
        const bool loop_runtime = ninfer::loop::loop_adapter().loaded();
        if (!loop_runtime) {
            controller.mode = ninfer::ControllerMode::Stable;
            ninfer::set_controller_mode_runtime(ninfer::ControllerMode::Stable);
        }
        if (!loop_runtime && wddm_saved_concurrency_ > 1) {
            (void)apply_active_concurrency(1.0);
            models::text_arch::execution::param_bus().note_value("concurrency", 1.0);
        }
        if (loop_runtime) {
            std::fprintf(stderr,
                         "[wddm-governor] enter free=%.1fMiB < low=%.0fMiB for %u sample(s): "
                         "loop runtime keeps effective mode %s (requested=%s) and concurrency %u "
                         "(mode/clamp unchanged); safety action: invalidate all retained loop "
                         "prefix/checkpoint/StateImage/sidecar caches at the next idle contract "
                         "(cold recompute) and refresh the free sample; expert-pool shrink and "
                         "QSA pressure resize are deferred until after that drop and requested "
                         "only if free is still below low; graph release is recaptured after "
                         "pressure release when the baseline is restored. "
                         "Compare T1/T2 against stock at the same shrunk-pool capacity, not the "
                         "old unshrunk baseline.\n",
                         free_mib, wddm_low_mib_, wddm_trigger_samples_,
                         ninfer::controller_mode_name(previous_effective),
                         ninfer::controller_mode_name(requested_mode_),
                         wddm_saved_concurrency_);
        } else {
            std::fprintf(stderr,
                         "[wddm-governor] enter free=%.1fMiB < low=%.0fMiB for %u sample(s): "
                         "effective mode %s->stable (requested=%s), concurrency %u->1; retained "
                         "cache drop first at the idle contract, pool shrink/QSA pressure "
                         "deferred until the post-drop free sample is still below low\n",
                         free_mib, wddm_low_mib_, wddm_trigger_samples_,
                         ninfer::controller_mode_name(previous_effective),
                         ninfer::controller_mode_name(requested_mode_), wddm_saved_concurrency_);
        }
        std::fflush(stderr);
        wddm_force_cache_drop_.store(true, std::memory_order_release);
        // task-92: do NOT request the pool shrink / QSA pressure resize here. They are gated on
        // wddm_force_cache_drop_ in wddm_governor_tick(), so the retained-cache drop and its
        // fresh free sample happen first. The old ordering parked a 3x512 MiB shrink from the
        // pre-drop sample (free=0.0) and cascaded vision-reclaim static-seat replans/refills.
    }

    void wddm_governor_release(double free_mib, std::uint64_t now) {
        (void)now;
        // A pending shrink is cancelled if pressure vanished before the idle contract opened;
        // otherwise it would unnecessarily shrink the pool after recovery.
        if (pending_pool_resize_mb_.load(std::memory_order_acquire) > 0.0) {
            pending_pool_resize_mb_.store(0.0, std::memory_order_release);
            std::fprintf(stderr,
                         "[wddm-governor] pending expert_pool shrink cancelled at release\n");
        }
        wddm_governor_active_ = false;
        wddm_low_count_ = 0;
        wddm_high_count_ = 0;
        auto& controller = models::text_arch::execution::policy_controller();
        controller.mode = requested_mode_;
        ninfer::set_controller_mode_runtime(requested_mode_);
        if (wddm_saved_concurrency_ >= 1 && wddm_saved_concurrency_ <= max_concurrency_ &&
            active_concurrency_.load(std::memory_order_acquire) != wddm_saved_concurrency_) {
            (void)apply_active_concurrency(static_cast<double>(wddm_saved_concurrency_));
            models::text_arch::execution::param_bus().note_value(
                "concurrency", static_cast<double>(wddm_saved_concurrency_));
        }
        // The restored mode owns the host-tier window ceiling. Clamp the saved target now so the
        // recovery state machine converges to the policy of the mode that is actually in force.
        if (wddm_recovery_.has_baseline() && instance_.program != nullptr) {
            const auto qsa = instance_.program->qsa_stream_capacity();
            if (qsa.enabled) {
                // task-87/88: the shared effective-rows cap keeps a state-profile 131072 window
                // valid through the release; raw n_blocks would clamp it to 32768 and rebuild the
                // pinned window on every WDDM cycle.
                wddm_recovery_.clamp_qsa_window(state_profile_qsa_window_cap(controller.mode));
            }
        }
        // A resize parked under pressure must not land after release: the recovery state machine
        // recomputes every target from the saved baseline through the idle contract.
        pending_qsa_resize_.store(0, std::memory_order_release);
        state_profile_qsa_pending_.store(false, std::memory_order_release);
        state_profile_qsa_hold_headroom_ = false;
        qsa_resize_backoff_until_ms_ = 0;
        wddm_recovery_retry_at_ms_ = 0;
        wddm_recovery_failures_ = 0;
        const bool recovering = wddm_recovery_.on_pressure_release();
        if (recovering) {
            const auto snapshot = wddm_pressure_snapshot();
            const auto plan = wddm_recovery_.plan_restore(snapshot);
            std::fprintf(stderr,
                         "[wddm-governor] release free=%.1fMiB >= high=%.0fMiB for %u sample(s): "
                         "effective mode restored->%s, concurrency restored->%u; pressure recovery "
                         "queued: pool %.0f -> %.0f MiB (restore=%d), QSA slots %d -> %d window "
                         "%llu -> %llu (restore=%d), decode graphs %s (recapture=%d); idle retry "
                         "state machine, retained prefix/context kept\n",
                         free_mib, wddm_high_mib_, wddm_release_samples_,
                         ninfer::controller_mode_name(requested_mode_), wddm_saved_concurrency_,
                         static_cast<double>(snapshot.pool_bytes) / 1048576.0,
                         static_cast<double>(wddm_recovery_.baseline().pool_bytes) / 1048576.0,
                         plan.restore_pool ? 1 : 0,
                         snapshot.qsa_slots, wddm_recovery_.baseline().qsa_slots,
                         static_cast<unsigned long long>(snapshot.qsa_window_blocks),
                         static_cast<unsigned long long>(
                             wddm_recovery_.baseline().qsa_window_blocks),
                         plan.restore_qsa ? 1 : 0,
                         snapshot.graphs_released ? "eager" : "captured",
                         plan.recapture_graphs ? 1 : 0);
        } else {
            // No saved baseline (governor was not active for a full pressure cycle): keep the
            // pre-existing construction-capacity QSA restore.
            request_qsa_pressure_resize(false);
            std::fprintf(stderr,
                         "[wddm-governor] release free=%.1fMiB >= high=%.0fMiB for %u sample(s): "
                         "effective mode restored->%s, concurrency restored->%u (no pressure "
                         "baseline saved; QSA target uses construction capacity)\n",
                         free_mib, wddm_high_mib_, wddm_release_samples_,
                         ninfer::controller_mode_name(requested_mode_), wddm_saved_concurrency_);
        }
        std::fflush(stderr);
    }

    void wddm_governor_tick() noexcept {
        if (!wddm_governor_enabled_) return;
        const std::uint64_t now = monotonic_ms();
        if (wddm_last_sample_ms_ != 0 && now - wddm_last_sample_ms_ < wddm_sample_ms_) return;
        wddm_last_sample_ms_ = now;
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            if (!wddm_sample_error_logged_) {
                wddm_sample_error_logged_ = true;
                std::fprintf(stderr,
                             "[wddm-governor] cudaMemGetInfo failed; sampling will retry without "
                             "changing policy\n");
                std::fflush(stderr);
            }
            return;
        }
        wddm_sample_error_logged_ = false;
        const double free_mib = static_cast<double>(free_bytes) / 1048576.0;
        wddm_free_mib_ = free_mib;
        try {
            if (!wddm_governor_active_) {
                // task-92: drop retained checkpoints before free crosses LOW, so the idle
                // contract can hand their device residency back and the next sample reflects it.
                if (models::text_arch::execution::wddm_early_cache_drop_due(
                        free_mib, wddm_low_mib_, wddm_early_drop_margin_mib_) &&
                    !wddm_force_cache_drop_.load(std::memory_order_acquire)) {
                    wddm_force_cache_drop_.store(true, std::memory_order_release);
                    std::fprintf(stderr,
                                 "[wddm-governor] early retained-cache drop requested: "
                                 "free=%.1fMiB < low=%.0f + margin=%.0f "
                                 "(idle contract; no pressure entry yet)\n",
                                 free_mib, wddm_low_mib_, wddm_early_drop_margin_mib_);
                    std::fflush(stderr);
                }
                if (free_mib < wddm_low_mib_) {
                    if (++wddm_low_count_ >= wddm_trigger_samples_) {
                        wddm_governor_enter(free_mib, now);
                    }
                } else {
                    wddm_low_count_ = 0;
                }
            } else if (free_mib < wddm_low_mib_) {
                wddm_high_count_ = 0;
                // task-92: wait for the retained-cache drop + fresh free sample before paying
                // for a pool shrink / QSA pressure resize.
                if (models::text_arch::execution::wddm_shrink_allowed(
                        wddm_force_cache_drop_.load(std::memory_order_acquire))) {
                    wddm_governor_request_shrink(free_mib, now);
                    request_qsa_pressure_resize(true);
                }
            } else if (free_mib >= wddm_high_mib_) {
                if (++wddm_high_count_ >= wddm_release_samples_) {
                    wddm_governor_release(free_mib, now);
                }
            } else {
                wddm_high_count_ = 0;
            }
            // The free-headroom pool dial reads this before any growth: the governor is the
            // sampler while pressure is active, and its recovery state machine owns the geometry
            // until the baseline is restored. Treating recovery_pending as pressure too blocks
            // the pool dial and state-slot growth from parking targets against the saved baseline
            // while a queued request keeps the engine busy.
            const bool pressure_owner =
                wddm_governor_active_ || wddm_recovery_.recovery_pending();
            models::text_arch::execution::policy_controller().observe_device_pressure(
                pressure_owner, free_mib, wddm_high_mib_);
            // Refresh the public live view (free_mib / active / effective vs requested mode).
            publish_control_state(nullptr, 0);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[wddm-governor] tick failed: %s\n", error.what());
            std::fflush(stderr);
        }
    }

    void rebase_request_for_loop_switch(const std::shared_ptr<Request>& request,
                                        std::uint64_t new_loop_key) {
        if (!request->options.execution.loop_key_pinned) {
            request->options.execution.loop_key = new_loop_key;
        }
        if (request->base_plan) {
            auto fresh = instance_.program->replan_request(*request->base_plan,
                                                           request->options.execution);
            request->base_plan.emplace(std::move(fresh));
        }
        if (request->suspended) {
            if (!request->base_plan) {
                throw std::logic_error("paused loop request has no request plan to rebase");
            }
            instance_.program->rebase_resume(*request->suspended, *request->base_plan);
        }
    }

    // Worker-side half of a runtime loop switch. It runs while the worker owns execution_mutex_,
    // with every admitted lane either settled or parked in paused_ (no request remains attached to
    // a state/KV slot). The adapter/graph action executes on this worker thread; the normal
    // recovery path then replays the parked token ledgers under the fresh plan.
    bool advance_loop_switch(HostPhaseMeasurement& boundary) {
        if (!loop_switch_running_) { return false; }
        if (instance_.program->has_context_transaction()) {
            return progress_context_transaction(boundary);
        }
        // A materialization is a binding transaction already in flight; finish it normally before
        // freezing. New admissions are blocked by the running switch, so this is a bounded wait.
        if (materializing_) { return false; }
        (void)expire_pending_requests();
        (void)settle_terminal_requests(boundary);
        cancel_active_requests(snapshot_cancellations(), boundary);
        for (auto it = paused_.begin();
             !instance_.program->has_context_transaction() && it != paused_.end();) {
            const auto request = *it;
            if (!request->cancelled.load(std::memory_order_acquire)) {
                ++it;
                continue;
            }
            request->suspended.reset();
            it = paused_.erase(it);
            complete_cancelled(request);
        }
        if (instance_.program->has_context_transaction()) { return true; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request) { continue; }
            if (!request->sequence) { continue; }
            if (pause_resident(lane, true)) { return true; }
        }
        for (const auto& request : slots_) {
            if (request) {
                std::fprintf(stderr,
                             "[loop-switch] waiting to freeze req#%llu (state=%d seq=%d)\n",
                             static_cast<unsigned long long>(request->log_id()),
                             static_cast<int>(request->model_state),
                             request->sequence ? 1 : 0);
                std::fflush(stderr);
                return false;
            }
        }

        std::uint64_t sequence = 0;
        std::function<bool(std::string&)> apply;
        {
            std::lock_guard lock(loop_switch_mutex_);
            if (!loop_switch_.pending) {
                loop_switch_running_ = false;
                return false;
            }
            sequence = loop_switch_.sequence;
            apply    = std::move(loop_switch_.apply);
        }
        bool ok = false;
        std::string error;
        // A request that was already parked (for example by memory pressure) may still hold a host
        // snapshot of the old Loop generation. Such a snapshot is state for the old pass layout and
        // must never be restored under the new generation. Revoke it before capture so the capture
        // dry run also sees those state/KV resources free; the request will rebuild from its ledger.
        for (const auto& request : paused_) {
            if (!request->suspended || !request->suspended->has_snapshot()) { continue; }
            if (!instance_.program->revoke_snapshot(*request->suspended)) {
                error = "could not revoke a paused snapshot from the previous loop generation";
                ok    = false;
                apply = nullptr;
                break;
            }
            request->recovery_route = GenerationRecoveryRoute::Replay;
            observe_scheduling(request, GenerationSchedulingTransition::SnapshotRevoked);
        }
        try {
            if (apply) { ok = apply(error); }
            else if (error.empty()) { error = "loop switch had no apply action"; }
        } catch (const std::exception& cause) {
            ok    = false;
            error = cause.what();
        } catch (...) {
            ok    = false;
            error = "unknown exception while switching the loop schedule";
        }
        if (ok) {
            const auto& adapter = ninfer::loop::loop_adapter();
            const bool bypass   = ninfer::loop::loop_adapter_bypass();
            const int passes    = bypass ? 1 : adapter.active_passes;
            const std::uint64_t new_key = ninfer::loop::loop_cache_key_for(
                adapter.loaded(), passes, adapter.cd_omega, adapter.cd_thinking,
                adapter.think_start_id, adapter.think_end_id);
            for (auto it = paused_.begin(); it != paused_.end();) {
                const auto request = *it;
                try {
                    rebase_request_for_loop_switch(request, new_key);
                    ++it;
                } catch (const std::exception& cause) {
                    it = paused_.erase(it);
                    complete_error(request, std::make_exception_ptr(RequestError(
                                                RequestErrorKind::Unavailable,
                                                std::string("loop switch replay planning failed: ") +
                                                    cause.what())));
                }
            }
            std::vector<std::pair<std::shared_ptr<Request>, std::string>> failed_pending;
            {
                std::lock_guard queue_lock(queue_mutex_);
                for (auto it = pending_.begin(); it != pending_.end();) {
                    const auto request = *it;
                    try {
                        rebase_request_for_loop_switch(request, new_key);
                        ++it;
                    } catch (const std::exception& cause) {
                        failed_pending.emplace_back(request, cause.what());
                        it = pending_.erase(it);
                    }
                }
            }
            for (const auto& failed : failed_pending) {
                complete_error(failed.first, std::make_exception_ptr(RequestError(
                                                 RequestErrorKind::Unavailable,
                                                 std::string("loop switch request planning failed: ") +
                                                     failed.second)));
            }
            if (!paused_.empty() && !scheduler_.progress_owner()) {
                try {
                    scheduler_.require_progress(paused_.front()->id);
                } catch (const std::exception& cause) {
                    std::fprintf(stderr, "[loop-switch] cannot drive paused replay: %s\n",
                                 cause.what());
                    std::fflush(stderr);
                }
            }
            admission_decision_.reset();
            request_admission_check();
        } else if (!paused_.empty() && !scheduler_.progress_owner()) {
            // A failed apply leaves the old schedule installed. The frozen requests still have to
            // be driven back through replay, or the engine would sit with paused lanes forever.
            try {
                scheduler_.require_progress(paused_.front()->id);
            } catch (const std::exception& cause) {
                std::fprintf(stderr, "[loop-switch] cannot recover paused replay: %s\n",
                             cause.what());
                std::fflush(stderr);
            }
            admission_decision_.reset();
            request_admission_check();
        }
        {
            std::lock_guard lock(loop_switch_mutex_);
            loop_switch_.apply   = nullptr;
            loop_switch_.pending = false;
            loop_switch_.done    = true;
            loop_switch_.ok      = ok;
            loop_switch_.error   = error;
            (void)sequence;
        }
        loop_switch_pending_.store(false, std::memory_order_release);
        loop_switch_running_ = false;
        loop_switch_cv_.notify_all();
        std::fprintf(stderr,
                     "[loop-switch] frozen requests=%zu queued=%zu result=%s%s%s\n",
                     paused_.size(), pending_.size(), ok ? "applied" : "failed",
                     ok || error.empty() ? "" : ": ", error.c_str());
        std::fflush(stderr);
        return true;
    }

    void worker_loop() noexcept {
        // task-90: mark this thread as the engine worker for the lifetime of the loop. The
        // park_* helpers skip the wait-predicate queue_mutex_ handshake on this thread (the slow
        // dial runs here inside model execution / an idle-resize recapture that already owns
        // queue_mutex_); external callers keep the lock + notify.
        ScopedEngineWorkerThread worker_thread_scope;
        // v8 9.3 + 12.2: register this engine's concurrency executor on the parameter bus. The bus
        // is thread-local, and this worker thread is the thread that both runs the model (whose
        // PolicyController decides) and schedules lanes (whose count is the parameter), so the
        // registration and every later write are race-free by construction. Until this runs, the
        // concurrency actuator stays shadow - which is exactly right for every caller that is
        // not this engine (the single-threaded CLI, perplexity, tests).
        models::text_arch::execution::param_bus().attach_applier(
            "concurrency", max_concurrency_, 1.0, static_cast<double>(max_concurrency_),
            [this](double value) { return apply_active_concurrency(value); });
        models::text_arch::execution::param_bus().note_value("lanes", max_concurrency_);
        // 13.5: the merged prefill's executor, on the same thread and for the same reason. It is
        // attached only when the environment has not pinned the state: a pinned arm must not be
        // merged into by the controller, and without an applier the actuator stays a shadow that
        // reports what it would do.
        if (!prefill_merge_pinned_) {
            models::text_arch::execution::param_bus().attach_applier(
                "prefill_merge", prefill_merge_active() ? 1.0 : 0.0, 0.0, 1.0,
                [this](double value) { return apply_prefill_merge(value); });
        }
        // v8 12.5 step 4: the L1 slow dial's executor. Registered on the same thread-local bus,
        // pinned to the pool's real capacity (a model with no expert pool - dense - attaches
        // nothing, and the dial stays honestly no-executor there). The hi bound is the VMM
        // reservation this instance actually made at construction (>= the live capacity), not
        // the v8 12.3 19456 MiB ladder: a grow beyond the reservation would just be clamped by
        // ExpertCache::resize, and a card whose auto split is smaller would keep stepping into
        // that clamp. The executor only parks a target; the worker applies it when idle.
        const double pool_mb = static_cast<double>(instance_.expert_pool_capacity() >> 20);
        // task-66: generic runtime eligibility is the elastic slot-major StateImage store and
        // C>=2, independent of model family, recipe, variant or mode. C=1/non-elastic stores are
        // no-ops; Stable is checked at each action and never actively shrinks. This also applies
        // to models without an expert pool (state slot growth then has no EC credit to move).
        if (instance_.program != nullptr) {
            const auto state_active = instance_.program->state_image_active_base_slots();
            const auto state_max = instance_.program->state_image_max_base_slots();
            state_ec_dynamic_eligible_ =
                models::text_arch::execution::state_ec_dynamic_runtime_eligible(
                    instance_.program->state_image_elastic_enabled(), max_concurrency_,
                    state_active, state_max);
            if (state_ec_dynamic_eligible_) {
                state_ec_high_water_slots_ = state_active;
                state_ec_base_pool_bytes_ = instance_.expert_pool_capacity();
                state_ec_vmm_pool_limit_bytes_ = instance_.expert_pool_limit();
                const auto now = monotonic_ms();
                state_ec_last_busy_ms_ = now;
                state_ec_peak_window_start_ms_ = now;
                state_ec_last_state_change_ms_ = 0;
                state_ec_peak_demand_ = 0;
                state_ec_low_demand_since_ms_ = now;
                models::text_arch::execution::policy_controller()
                    .set_pool_headroom_burst_hold(false);
            }
        }
        if (pool_mb > 0.0) {
            const double vmm_limit_mb = std::max(
                pool_mb, static_cast<double>(instance_.expert_pool_limit() >> 20));
            // task-44 / task-102/R2: pass the startup EFFECTIVE physical StateImage base slots
            // (operator override <8 opts out of the true-8 cap) -- never the VMM address-space
            // max (which is always C for C8). task-102 S1 then fixes the growth ceiling at the
            // startup baseline for every scene: released-state credit is telemetry only and the
            // ceiling never relaxes to VMM on shrink, so 8->1 and 1->8 converge to the same
            // EC/free geometry. A WDDM shrink below baseline can still recover to the baseline.
            const std::uint32_t state_base_slots = startup_state_base_slots_;
            const double pool_limit_mb = ninfer::controller_recipe_pool_growth_ceiling_mb(
                ninfer::controller_recipe_startup(), state_base_slots, vmm_limit_mb, pool_mb);
            const double baseline_ceiling_mb =
                models::text_arch::execution::state_ec_fixed_pool_ceiling_mb(pool_limit_mb, pool_mb);
            if (state_ec_dynamic_eligible_) {
                state_ec_default_pool_ceiling_mb_ = baseline_ceiling_mb;
                std::fprintf(stderr,
                             "[state-slot-major] state<->EC dynamic eligible: runtime elastic "
                             "C=%u state_high_water=%u startup_state_base_slots=%u/"
                             "vmm_max_base_slots=%u pool_baseline=%.2f MiB "
                             "vmm_ceiling=%.2f MiB default_ceiling=%.2f MiB need_reclaim=1 "
                             "(S1 fixed startup baseline; state credit telemetry only; step1 min1; "
                             "idle>=%llu ms cooldown>=%llu ms; Stable never shrinks)\n",
                             max_concurrency_, state_ec_high_water_slots_, state_base_slots,
                             instance_.program ? instance_.program->state_image_max_base_slots()
                                               : 0U,
                             state_ec_base_pool_bytes_ / 1048576.0,
                             state_ec_vmm_pool_limit_bytes_ / 1048576.0,
                             state_ec_default_pool_ceiling_mb_,
                             static_cast<unsigned long long>(
                                 models::text_arch::execution::kStateEcIdleShrinkDelayMs),
                             static_cast<unsigned long long>(
                                 models::text_arch::execution::kStateEcChangeCooldownMs));
                std::fflush(stderr);
            }
            if (baseline_ceiling_mb < vmm_limit_mb) {
                std::fprintf(stderr,
                             "[ctl] expert pool dial ceiling %.0f MiB (startup baseline; "
                             "startup_state_base_slots=%u, state release credits telemetry only, "
                             "EC growth above the startup capacity disabled)\n",
                             baseline_ceiling_mb, state_base_slots);
                std::fflush(stderr);
            }
            models::text_arch::execution::param_bus().attach_applier(
                "expert_pool_mb", pool_mb, 1024.0, baseline_ceiling_mb,
                [this](double value) { return park_expert_pool_resize(value); });
            std::fprintf(stderr, "[ctl] expert pool dial attached at %.0f MiB (ceiling %.0f MiB)\n",
                         pool_mb, baseline_ceiling_mb);
            std::fflush(stderr);
        }
        // 13.4 + v8 12.3: the KV half of the L1 slow dial. Same shape as the pool row - pinned to
        // the pool's real edge, executor parks a target the worker applies through the idle
        // contract. The range's floor is the smallest edge the dial may ask for (16 page groups =
        // 1024 tokens at this page size); the ceiling is the construction capacity, because the
        // physical backing above it was never laid out.
        const std::uint32_t kv_edge = instance_.program->physical_usage().capacity.main_kv_pages;
        if (kv_edge > 0) {
            const double floor_pages =
                std::max(16.0, static_cast<double>(kv_edge) / 4.0);
            models::text_arch::execution::param_bus().attach_applier(
                "kv_pages", static_cast<double>(kv_edge), floor_pages,
                static_cast<double>(kv_edge),
                [this](double value) { return park_kv_resize_pages(value); });
            std::fprintf(stderr, "[ctl] kv page dial attached at %u page(s) (floor %.0f)\n", kv_edge,
                         floor_pages);
            std::fflush(stderr);
        }
        // The construction-time whole-step graph decision, mirrored for print (the [bus] row is        // no-executor by the honest register): expert_pool_pinned is set from graph_ok in
        // model_instance.cpp, and a pinned pool is exactly the state a captured decode graph
        // froze its offsets against.
        models::text_arch::execution::param_bus().note_value(
            "graph_on", instance_.expert_pool_pinned ? 1.0 : 0.0);
        // state-profile QSA changes only use the internal idle executor; there is no controller
        // trade callable (non-pressure QSA trading was removed 2026-12-26). The WDDM governor and
        // the opt-in state-residency ladder are the only owners of live QSA geometry.
        // task-87: capture the construction QSA geometry for the state-profile ladder even when
        // the WDDM governor is disabled (init_wddm_governor returns early then, but the profile
        // default-on must still know which geometry to restore at state>=3).
        if (instance_.program != nullptr) {
            const auto qsa = instance_.program->qsa_stream_capacity();
            if (qsa.enabled && qsa.slots_after > 0 && qsa.window_blocks_after_min > 0) {
                qsa_resize_available_ = true;
                qsa_baseline_window_blocks_ = qsa.window_blocks_after_min;
                qsa_baseline_slots_ = qsa.slots_after;
                qsa_construction_window_blocks_ = qsa.window_blocks_after_min;
                qsa_construction_slots_ = qsa.slots_after;
                // task-102/R1: canonical construction target for the state-profile restore. It
                // comes from the applied recipe/scene (not the startup operator state override),
                // so a state=1 launch restores the same 16384/32768 as an 8-lane startup for the
                // C8 near-vision scene. Fall back to the actual construction slots when no
                // canonical target is owned (non-q4native/gate off/C1/C2).
                qsa_restore_slots_ = static_cast<std::int32_t>(
                    ninfer::controller_recipe_qsa_restore_slots_default(
                        ninfer::controller_recipe_startup(), max_concurrency_, max_context_,
                        enable_vision_));
                if (qsa_restore_slots_ <= 0) { qsa_restore_slots_ = qsa.slots_after; }
                qsa_restore_window_blocks_ =
                    ninfer::qsa_state_profile_restore_window_blocks(
                        models::text_arch::execution::policy_controller().mode, qsa.n_blocks);
                if (qsa_restore_slots_ != qsa.slots_after) {
                    std::fprintf(stderr,
                                 "[state-profile] QSA canonical restore target slots=%d window=%llu "
                                 "(startup construction slots=%d; window follows the live mode cap; "
                                 "state-profile construction band)\n",
                                 qsa_restore_slots_,
                                 static_cast<unsigned long long>(qsa_restore_window_blocks_),
                                 qsa.slots_after);
                    std::fflush(stderr);
                }
            }
        }
        state_profile_qsa_start_ms_ = monotonic_ms();
        init_wddm_governor();
        // T131: the control plane's starting view. initial_freeze_* is the policy this process
        // configured (the bus read the environment once, at construction); auto/stable's bundle
        // restores exactly this value. Publishing here also means a GET before any write answers
        // the worker's real mode instead of a guess.
        {
            auto& bus = models::text_arch::execution::param_bus();
            const auto clamp_u32 = [](double value) {
                return value <= 0.0 ? 0U : static_cast<std::uint32_t>(value);
            };
            initial_freeze_after_    = clamp_u32(bus.get("freeze_after"));
            initial_freeze_reselect_ = clamp_u32(bus.get("freeze_reselect"));
            initial_freeze_thaw_     = bus.get("freeze_thaw_on_request") > 0.0;
            freeze_after_            = initial_freeze_after_;
            freeze_reselect_         = initial_freeze_reselect_;
            freeze_thaw_             = initial_freeze_thaw_;
            publish_control_state("startup", 0);
        }
        for (;;) {
            // Deferred loop auto refresh: a controller-mode write applied on an earlier pass may
            // still need an auto loop depth switch that could not start because another loop
            // switch was in flight. Retry before any idle/wait branch so it cannot be starved.
            if (loop_auto_refresh_wanted_ && loop_auto_refresh_after_control_) {
                loop_auto_refresh_wanted_ = !loop_auto_refresh_after_control_();
            }
            wddm_governor_tick();
            // task-58/66: track real active/running/waiting demand for the generic state<->EC
            // idle shrink window before the scheduling wait; this runs on every worker pass.
            sample_state_ec_demand();
            // task-87: state-residency-driven QSA profile (Auto/Performance default on; Stable
            // conservative; NINFER_STATE_PROFILE_QSA=0 opts out, =1 forces A/B). Re-evaluated
            // every pass: a shrunken elastic state residency parks the C1/C2-like QSA window/slots
            // for the idle executor; a grown residency restores construction. Runs BEFORE the EC
            // headroom step so a pending profile grow can withdraw/reserve the free bytes first
            // (the hold is released after a bounded wait; EC is never shrunk to fund QSA).
            request_state_profile_qsa_resize();
            // Whole-step CUDA graph decode never enters the host FFN split path, so the
            // split_path_window()/slow_pool_step() callback does not run there. Drive the
            // free-headroom dial from the worker's scheduling point instead: it uses the fresh
            // WDDM free sample, its own wall-clock window, and never needs decode_tps or a host
            // layer tick. QSA and state images are untouched (Stable is a no-op).
            if (!state_profile_qsa_hold_headroom_) {
                models::text_arch::execution::policy_controller().slow_pool_headroom_step();
            }
            // Heartbeat for the hang watchdog: stamped once per loop turn, so a turn that never
            // returns shows up as "no pass for N s" instead of an 85-minute silence.
            last_pass_ms_.store(monotonic_ms(), std::memory_order_relaxed);
            // V13-BF2: publish how many requests the engine is serving, at the start of every
            // scheduling pass. The host-tier backfill's auto mode uses this as its concurrency
            // criterion: a single-stream process always reads 1 (backfill off), while a serve with
            // several live requests reads the real count - including the passes that prefill one lane
            // at a time (lanes are bound one after another, but the rest of the burst is already
            // queued), which is exactly where the tier for the following decode gets prepopulated.
            // outstanding_ is the accepted-but-unfinished count and is already atomic; relaxed is
            // plenty for a heuristic.
            tier_backfill_rows().store(
                static_cast<std::uint32_t>(outstanding_.load(std::memory_order_relaxed)),
                std::memory_order_relaxed);
            bool idle_for_pool_dial = false;
            {
                std::unique_lock lock(queue_mutex_);
                const bool pool_dial_pending =
                    pending_pool_resize_mb_.load(std::memory_order_acquire) > 0.0;
                const bool kv_dial_pending =
                    pending_kv_pages_.load(std::memory_order_acquire) > 0.0;
                const bool cache_drop_pending =
                    wddm_force_cache_drop_.load(std::memory_order_acquire);
                const bool qsa_dial_pending =
                    pending_qsa_resize_.load(std::memory_order_acquire) != 0;
                const bool state_profile_qsa_due =
                    state_profile_qsa_pending_.load(std::memory_order_acquire);
                // Post-pressure recovery is due for its next restore step (the retry backoff
                // expired). It must not be parked behind the idle wait: the snapshot below runs
                // one step per idle scheduling point.
                const bool wddm_recovery_due =
                    wddm_recovery_.recovery_pending() && !wddm_governor_active_ &&
                    (wddm_recovery_retry_at_ms_ == 0 ||
                     monotonic_ms() >= wddm_recovery_retry_at_ms_);
                if (!stopping_ && pending_.empty() && resident_empty() && paused_.empty() &&
                    !instance_.program->has_context_transaction() && !pool_dial_pending &&
                    !kv_dial_pending && !cache_drop_pending && !qsa_dial_pending &&
                    !state_profile_qsa_due &&
                    !control_pending_.load(std::memory_order_acquire) &&
                    !loop_switch_pending_.load(std::memory_order_acquire) && !wddm_recovery_due) {
                    const auto wake = [&] {
                        return stopping_ || !pending_.empty() ||
                               pending_pool_resize_mb_.load(std::memory_order_acquire) > 0.0 ||
                               pending_kv_pages_.load(std::memory_order_acquire) > 0.0 ||
                               pending_qsa_resize_.load(std::memory_order_acquire) != 0 ||
                               state_profile_qsa_pending_.load(std::memory_order_acquire) ||
                               wddm_force_cache_drop_.load(std::memory_order_acquire) ||
                                vision_recapture_pending_.load(std::memory_order_acquire) ||
                                control_pending_.load(std::memory_order_acquire) ||
                                loop_switch_pending_.load(std::memory_order_acquire) ||
                                pool_graph_recapture_due() ||
                                tier0_graph_refresh_due() ||
                                ninfer::expert_profile_runtime_pending();
                    };
                    if (wddm_governor_enabled_ || ninfer::expert_route_adaptive_enabled() ||
                        ninfer::expert_profile_runtime_pending() ||
                        state_ec_dynamic_eligible_ ||
                        pending_qsa_resize_.load(std::memory_order_acquire) != 0 ||
                        state_profile_qsa_pending_.load(std::memory_order_acquire) ||
                        vision_recapture_pending_.load(std::memory_order_acquire)) {
                        // The idle engine still has to sample pressure and apply a parked shrink;
                        // a timed wait is the cheap wake-up. Without the governor the original
                        // untimed wait is unchanged.
                        (void)queue_cv_.wait_for(
                            lock, std::chrono::milliseconds(wddm_sample_ms_), wake);
                    } else {
                        queue_cv_.wait(lock, wake);
                    }
                }
                if (stopping_) {
                    lock.unlock();
                    std::scoped_lock execution_lock(execution_mutex_);
                    fail_all_locked(std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down")));
                    return;
                }
                // The idle window the slow dial needs, observed under the queue lock: nothing
                // queued, nothing resident, nothing paused, no transaction, and no request
                // anywhere in its lifecycle (outstanding_ - the same counter any_inflight()
                // answers from, so the worker's own scheduling point and the external entry
                // cannot disagree about what idle means). When this is false the parked target
                // STAYS parked - a busy engine is not a refusal, it is a "not yet", and the
                // dial's next window re-reads the bus either way.
                idle_for_pool_dial =
                    outstanding_ == 0 && pending_.empty() && resident_empty() && paused_.empty() &&
                    !instance_.program->has_context_transaction() &&
                    // The idle dial branch ends with `continue`, so it must not run while a
                    // control write or a loop switch is waiting for the scheduling point below.
                    // Otherwise adaptive seat policy (which keeps this branch eligible) starves
                    // the loop-switch handler: the worker spins here, wake() stays true because
                    // loop_switch_pending_ is set, and the pending switch never advances.
                    !control_pending_.load(std::memory_order_acquire) &&
                    !loop_switch_pending_.load(std::memory_order_acquire) &&
                    !loop_switch_running_ &&
                    (pending_pool_resize_mb_.load(std::memory_order_acquire) > 0.0 ||
                             pending_kv_pages_.load(std::memory_order_acquire) > 0.0 ||
                             pending_qsa_resize_.load(std::memory_order_acquire) != 0 ||
                             state_profile_qsa_pending_.load(std::memory_order_acquire) ||
                             wddm_force_cache_drop_.load(std::memory_order_acquire) ||
                              vision_recapture_pending_.load(std::memory_order_acquire) ||
                              pool_graph_recapture_due() ||
                              tier0_graph_refresh_due() ||
                              wddm_recovery_due ||
                             state_ec_idle_shrink_due(monotonic_ms()) ||
                             ninfer::expert_route_adaptive_enabled() ||
                             ninfer::expert_profile_runtime_pending());
            }
            if (idle_for_pool_dial) {
                apply_pending_pool_resize();
                // task-58/66: only the fully idle window can release a state tail slot. The
                // resize entry itself rechecks the idle contract, synchronizes and recaptures.
                (void)try_idle_state_ec_shrink();
                // task-80: active headroom growth may have left graphs eager because resident
                // lanes occupied every StateImage slot; rebuild them now that capture is idle.
                try_recapture_deferred_pool_graphs_idle();
                // P1: mode switches and adaptive row promotions rebuild the prefix cache and the
                // tier-0 merged Round family without restarting the process.
                try_refresh_tier0_decode_graphs_idle();
                continue; // re-evaluate the queue before the next round starts
            }
            // T131: the control plane's own scheduling point. A parked mode/freeze write is
            // applied here, on the thread that owns the controller and the streams, before the
            // next round reads them.
            apply_pending_control();
            // The frozen flag moves on its own clock (the freeze rule installs/thaws after 32
            // layers), so the published state is refreshed on the same window beat instead of
            // only when someone writes. Cheap: one modulo and one small copy per round.
            if (models::text_arch::execution::param_bus().layers() % 32 == 0) {
                publish_control_state(nullptr, 0);
                // 13.4: hand the KV dial this window's occupancy peak (see publish_runtime_stats)
                // and start a fresh window. One observation per window, on the thread that owns
                // both the controller and the pool counters.
                models::text_arch::execution::policy_controller().observe_kv_pool(kv_window_peak_);
                kv_window_peak_ = 0.0;
            }
            // task-78: pending admission prefers the lowest free StateImage base slots;
            // unreferenced retained checkpoints below that slot are evicted at this quiescent
            // point (active lane states are never moved). Then run demand grow and active shrink.
            (void)try_active_state_low_slot_hygiene();
            (void)try_resize_state_images_before_admission();
            // task-74: active-safe shrink at the quiescent worker point between rounds;
            // resident/decode-ready lanes stay live while only genuinely free tail slots and
            // unreferenced host-backed checkpoint replicas are released.
            (void)try_active_state_ec_shrink();
            // task-80: after state grow/shrink have consumed their demand/credit, apply a
            // parked EC headroom growth at this same quiescent point with resident lanes kept.
            (void)try_active_expert_pool_headroom_growth();
            std::unique_lock execution_lock(execution_mutex_);
            bool executed = false;
            try {
                if (!loop_switch_running_ &&
                    loop_switch_pending_.load(std::memory_order_acquire)) {
                    loop_switch_running_ = true;
                }
                if (loop_switch_running_) {
                    set_host_work_class(HostWorkClass::Control);
                    auto boundary = begin_host_phase();
                    executed = advance_loop_switch(boundary);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    publish_runtime_stats();
                    execution_lock.unlock();
                    if (!executed) {
                        std::unique_lock lock(queue_mutex_);
                        queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
                    }
                    continue;
                }
                // v8 9.3: the serial rule is judged on the lanes actually in service, not the
                // configured ceiling - serializing one busy lane is a no-op. One observation per
                // scheduling pass; the model code running later in this pass reads the previous
                // pass's count, which is the freshest input available at decision time.
                {
                    std::uint32_t busy_lanes = materializing_ ? 1U : 0U;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        if (slots_[lane]) { ++busy_lanes; }
                    }
                    models::text_arch::execution::policy_controller().observe_lanes(busy_lanes);
                }
                set_host_work_class(HostWorkClass::Control);
                auto boundary = begin_host_phase();
                (void)expire_pending_requests();
                executed = progress_context_transaction(boundary);
                if (!state_grow_priority_ &&
                    !instance_.program->has_context_transaction()) {
                    for (const auto& request : slots_) {
                        if (request && request->capture_pending) {
                            reserve_active_capture(request, request->post_capture_state);
                            break;
                        }
                    }
                }
                (void)settle_terminal_requests(boundary);
                cancel_active_requests(snapshot_cancellations(), boundary);
                for (auto it = paused_.begin();
                     !instance_.program->has_context_transaction() && it != paused_.end();) {
                    const auto request = *it;
                    if (!request->cancelled.load(std::memory_order_acquire)) {
                        ++it;
                        continue;
                    }
                    request->suspended.reset();
                    it = paused_.erase(it);
                    complete_cancelled(request);
                }
                const bool recovering =
                    std::any_of(slots_.begin(), slots_.end(),
                                [](const auto& r) { return r && r->recovery_pending; }) ||
                    (materializing_ && materializing_->resumed);
                if (!instance_.program->has_context_transaction() &&
                    scheduler_.advance_service(!paused_.empty(), recovering)) {
                    // An unused permit belongs to the previous turn. Retained recovery capacity
                    // is released only by Native after actual progress, never by this handoff.
                    for (const auto& request : slots_) {
                        if (request && request->sequence) {
                            instance_.program->release_units({&*request->sequence, 1});
                        }
                    }
                    admission_decision_.reset();
                    request_admission_check();
                }
                if (!state_grow_priority_ && !recovering && scheduler_.progress_owner()) {
                    (void)try_admit_one(true);
                    executed |= progress_context_transaction(boundary);
                }
                reserve_resident_units();
                // appendix HJ (plan item 4): the idle trigger - a SUPPLEMENT to the capacity-driven path
                // above, for the workload where sessions sit idle between turns while holding device
                // pages (chat / meeting style). Guards, all three required (appendix HC.1.3):
                //   * reachability: this is inert unless residency is actually kept high - the item-1
                //     demote default collapses a lane to its window, so the arena never fills;
                //   * REFUSE rather than degrade: if the Host arena cannot hold the snapshot, skip the
                //     pause entirely. Unlike the capacity path there is no emergency to pay seconds of
                //     recompute for (appendix GQ: ~8.4 s to replay against ~28 ms to fetch);
                //   * demote semantics: pause_resident keeps the bytes, so a resumed session fetches.
                // Off by default: no switch means no behavioural change whatsoever.
                // appendix HX (plan item 9b): the idle trigger, aimed at the object that actually
                // holds residency. Item 4 fired at a live LANE and was measured unreachable in every
                // workload (appendix HO/HP: a decode-ready lane always has work, a finished request
                // releases its lane, and the output path has no back-pressure, so nothing could
                // idle) - but a COMPLETED session does keep its KV: 9a made it a reusable
                // SharedPrefix checkpoint (appendix HU.1) whose pages stay on the device until
                // capacity pressure takes them. This gives those pages up when nobody has asked for
                // them for NINFER_KV_IDLE_RECLAIM_MS, KEEPING the bytes in the Host arena, so a later
                // request still reuses the prefix by fetching (appendix HW: h2d 49 pages,
                // `cache 46,283 (100.0%)`, TTFT 119 ms against 19.9 s to re-prefill).
                // Three guards, all deliberate: the sweep is skipped while the capacity path is
                // already active (a non-empty `paused_` means it had to pause someone) AND while the
                // device arena is under capacity pressure (appendix IE: the pool cannot already
                // spare the footprint the demotion would free - appendix ID measured the pressure
                // state this missed), so it never competes with it (criterion 5); and it runs at
                // most once per threshold window, so a refusal is counted per sweep instead of once
                // per round - the mistake appendix HM had to fix for the lane trigger. Off by
                // default: no switch, no change at all.
                if (idle_reclaim_ms_ != 0 && paused_.empty() && !scheduler_.progress_owner() &&
                    !instance_.program->has_context_transaction()) {
                    const std::uint64_t now_ms = monotonic_ms();
                    if (now_ms >= last_idle_sweep_ms_ &&
                        now_ms - last_idle_sweep_ms_ >= idle_reclaim_ms_) {
                        last_idle_sweep_ms_ = now_ms;
                        const auto idle = resources_.idle_shared(now_ms, idle_reclaim_ms_);
                        if (!idle.empty()) {
                            switch (resources_.demote_idle(*instance_.program, idle)) {
                            case ResourceManagement::IdleDemotion::Started:
                                ++cumulative_stats_.idle_reclaims;
                                break;
                            case ResourceManagement::IdleDemotion::Blocked:
                                // No capacity emergency here, so REFUSE rather than degrade: if the
                                // Host arena cannot take the bytes the demotion is simply not made
                                // (appendix HC.1.3 guard 1), which is why this counts refusals rather
                                // than failing anything.
                                ++cumulative_stats_.idle_reclaims_refused;
                                break;
                            case ResourceManagement::IdleDemotion::Deferred:
                                // appendix IE (criterion 5): the arena is under capacity pressure,
                                // so the capacity path keeps the decision. Counted separately so
                                // that "stood down" is distinguishable from "had no candidate".
                                ++cumulative_stats_.idle_reclaims_deferred;
                                break;
                            case ResourceManagement::IdleDemotion::Nothing:
                                break;
                            }
                        }
                    }
                }
                // A failed restore leaves spare resources available to fresh requests.
                // An in-flight restoration/reclaim keeps its own candidate until settled.
                if (!state_grow_priority_ && !scheduler_.progress_owner() &&
                    (!admission_decision_ || !admission_decision_->restoring)) {
                    if (!admission_decision_ && consume_admission_check()) {
                        ++admission_generation_;
                        scheduler_.begin_admission_scan();
                    }
                    if (admission_decision_ || scheduler_.admission_scan_pending()) {
                        (void)try_admit_one(false);
                    } else if ((!admission_deferred_ ||
                                (checkpoint_prefetch_waiting_ &&
                                 monotonic_ms() >= checkpoint_prefetch_recheck_at_ms_)) &&
                               free_lane() &&
                               !instance_.program->has_context_transaction() &&
                               (!prefill_pacing_ || queued_head_joins_prefill_window())) {
                        // Q67/S1 step 0: a queued request used to wait for the previous request's
                        // whole prefill, because the admission scan was only armed by a submission or
                        // a capacity event. While a lane is free and something is queued, arm it here
                        // instead - that is what lets the next lane's bind materialize while the
                        // current lane's chunk runs, which is the precondition a merged prefill has.
                        // With pacing on, the queued head only arms when it belongs to the current
                        // merge window (see queued_head_joins_prefill_window).
                        std::lock_guard lock(queue_mutex_);
                        if (!pending_.empty()) { scheduler_.begin_admission_scan(); }
                    }
                }
                if (instance_.program->has_context_transaction()) {
                    executed |= progress_context_transaction(boundary);
                    if (!instance_.program->has_context_transaction()) { reserve_resident_units(); }
                }
                const auto cancelled = snapshot_cancellations();
                auto controls = scheduler_.build_control_membership(slots_, max_concurrency_);
                ControlMembership selected_control;
                selected_control.row_stride = controls.row_stride;
                for (std::size_t row = 0; row < controls.size; ++row) {
                    if (!runnable_units_[controls.lanes[row]] ||
                        slots_[controls.lanes[row]]->cancelled.load(std::memory_order_acquire)) {
                        continue;
                    }
                    selected_control.lanes[selected_control.size]       = controls.lanes[row];
                    selected_control.sequences[selected_control.size++] = controls.sequences[row];
                    const auto begin = controls.tokens.begin() + row * controls.row_stride;
                    selected_control.tokens.insert(selected_control.tokens.end(), begin,
                                                   begin + controls.row_stride);
                }
                controls = std::move(selected_control);
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                if (!controls.empty()) {
                    set_host_work_class(HostWorkClass::Control);
                    // v8 9.3: control rounds are decode-family work for the serial rule's
                    // purposes (spec-decode tokens, one layer pass = one token).
                    models::text_arch::execution::policy_controller().observe_prefill(false);
                    try {
                        run_control_batch(controls);
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        // task-44: a typed SSD refusal from append_forced_tokens() (control batch
                        // execution) fails only the control rows of this membership.
                        bool handled = false;
                        for (std::size_t row = 0; row < controls.size; ++row) {
                            auto req = slots_[controls.lanes[row]];
                            if (!req) { continue; }
                            if (!handle_ssd_backing_refusal(req, refusal)) { throw SsdRefusalCleanupFailed{}; }
                            handled = true;
                        }
                        if (!handled) { throw SsdRefusalCleanupFailed{}; }
                    }
                    executed = true;
                }
                // P0-7: when prefill work is waiting, a pass may take up to
                // `decode_turns_per_prefill` decode turns before the prefill turn. With one turn the
                // chunk owns the pass and a decode lane gets one token per chunk - measured 7.8 tok/s
                // against 104 alone. The count is a mode property, so stable keeps the strict
                // alternation it sells. A pass with no prefill waiting takes exactly one turn, so a
                // pure decode load is unchanged.
                // P0-7: the pass runs exactly one decode round. Repeating it inside one pass would
                // re-dispatch a unit the previous turn settled (the Program refuses with "execution
                // does not match its reserved unit | phase=decode round"), so the rate is shaped on
                // the prefill side instead - see prefill_turn_allowed below.
                constexpr std::uint32_t decode_turns = 1U;
                for (std::uint32_t decode_turn = 0; decode_turn < decode_turns; ++decode_turn) {
                    // Control rows become decode-ready next cycle, after reserving their new unit.
                    auto decode = scheduler_.build_round_membership(slots_, max_concurrency_);
                    {
                        RoundMembership selected;
                    for (std::size_t row = 0; row < decode.size; ++row) {
                        if (!runnable_units_[decode.lanes[row]] ||
                            slots_[decode.lanes[row]]->cancelled.load(std::memory_order_acquire)) {
                            continue;
                        }
                        // A turn can finish a lane (output limit, stop token). The pass snapshot of
                        // runnable_units_ still says yes, so re-admitting it would hand a decode
                        // unit to a request whose pending no longer matches one - measured as
                        // "execution does not match its reserved unit | phase=decode round".
                        if (decode_turn > 0 && !slots_[decode.lanes[row]]->is_decode_ready()) {
                            continue;
                        }
                            if (std::find(controls.lane_span().begin(), controls.lane_span().end(),
                                          decode.lanes[row]) != controls.lane_span().end()) {
                                continue;
                            }
                            selected.lanes[selected.size]     = decode.lanes[row];
                            selected.sequences[selected.size] = decode.sequences[row];
                            selected.budgets[selected.size++] = decode.budgets[row];
                        }
                        decode = selected;
                    }
                    if (decode.empty()) { break; }
                    maybe_cycle_expert_pool();
                    set_host_work_class(HostWorkClass::Decode, decode.lane_span());
                    // v8 9.3: the serial rule is decided and verified on decode measurements
                    // only; a prefill layer pass carries a whole chunk and its interval reads as
                    // a fraction-of-a-token tps. This is the decode dispatch's own marker.
                    models::text_arch::execution::policy_controller().observe_prefill(false);
                    const auto decode_round_started = Clock::now();
                    worker_phase_ = "decode round";
                    try {
                        run_decode_round(decode, cancelled);
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        bool handled = false;
                        for (std::size_t row = 0; row < decode.size; ++row) {
                            auto req = slots_[decode.lanes[row]];
                            if (!req) { continue; }
                            if (!handle_ssd_backing_refusal(req, refusal)) { throw SsdRefusalCleanupFailed{}; }
                            handled = true;
                        }
                        if (!handled) { throw SsdRefusalCleanupFailed{}; }
                    }
                    observe_decode_round_wall(
                        std::chrono::duration<double>(Clock::now() - decode_round_started).count());
                    executed = true;
                }
                if (instance_.program->has_context_transaction()) {
                    set_host_work_class(HostWorkClass::Control);
                    auto progress_boundary = begin_host_phase();
                    worker_phase_         = "context transaction";
                    executed |= progress_context_transaction(progress_boundary);
                    if (!instance_.program->has_context_transaction()) {
                        // Control/Decode permits were consumed. Only the still-unexecuted
                        // Prefill/Replay turn can receive a new permit in this round.
                        reserve_resident_units(ReservationScope::Prefill);
                    }
                    finish_engine_phase(progress_boundary, EngineHostPhase::Boundary);
                }
                auto prefill_slots = slots_;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (!runnable_units_[lane] ||
                        (prefill_slots[lane] &&
                         prefill_slots[lane]->cancelled.load(std::memory_order_acquire)) ||
                        (host_tier_prefill_hold_mask_ & (1U << lane)) != 0) {
                        // task-42: held long prefill lanes wait here; decode/control lanes are
                        // not part of this view and keep their independent memberships.
                        prefill_slots[lane].reset();
                    }
                }
                // Q67/S1: what a merged prefill would be, before one exists. The batch container's
                // decision is pure arithmetic on the queued lanes' remaining prompt tokens, so the
                // prediction is printable while prefill is still one lane at a time: if the fit is
                // wrong here it is wrong in the batch too, and this is the cheap place to see it.
                // NINFER_PREFILL_BATCH turns the report on; the default keeps this branch compiled
                // out of the hot path entirely.
                // 13.5: the fit is arithmetic on the queued lanes' remaining prompt tokens, so the
                // controller can price a merge on every pass without a measurement window of its
                // own. Computed whenever more than one lane could contribute - the only case where
                // there is anything to decide - and the report below reuses the same numbers.
                std::size_t queued       = 0;
                std::size_t engine_state = 0;
                std::size_t capture_held = 0;
                std::size_t bound_ready  = 0;
                models::text_arch::execution::PrefillBatchFit fit{};
                ++scheduling_pass_;
                if (max_concurrency_ > 1) {
                    std::array<std::uint32_t, kMaximumConcurrency> remaining{};
                    // The fit/debug candidate set is the executor's own priced set: every lane with
                    // prefill work (not the runnable-filtered `prefill_slots`, which caps at one lane
                    // per pass), after the DFlash row cap, narrow-path eligibility and the
                    // capture-boundary clamp. The Program owns that derivation so the report, the
                    // controller's cost decision and advance_prefill_batch() share one arithmetic.
                    queued = instance_.program->prefill_merge_candidate_counts(
                        std::span<std::uint32_t>(remaining.data(), remaining.size()));
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        if (instance_.program->prefill_remaining(lane) == 0) { continue; }
                        const auto& resident = slots_[lane];
                        if (resident != nullptr && resident->is_prefilling()) { ++engine_state; }
                        if (resident != nullptr && resident->capture_pending) { ++capture_held; }
                        ++bound_ready;
                    }
                    fit = models::text_arch::execution::prefill_batch_fit(
                        std::span<const std::uint32_t>(remaining.data(), queued));
                    {
                        auto& control = models::text_arch::execution::policy_controller();
                        // task-47: the current fit rectangle is the measured throughput gate's
                        // shape key (lanes x class width); a changed shape opens a fresh probe.
                        control.observe_prefill_shape(static_cast<std::uint32_t>(fit.lanes),
                                                      static_cast<std::uint32_t>(fit.width));
                        // How many requests have prefill work but no row yet: the merge's bootstrap.
                        // Counted even when no row exists yet - that is exactly the state the
                        // bootstrap exists for, and gating the observation on `queued != 0` is what
                        // kept the switch off: a burst that had not started a row never armed it.
                        std::size_t waiting = 0;
                        {
                            std::lock_guard lock(queue_mutex_);
                            waiting = pending_.size() + (materializing_.has_value() ? 1U : 0U);
                        }
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            const auto& resident = slots_[lane];
                            if (resident == nullptr || resident->is_prefilling()) { continue; }
                            if (resident->model_state == EngineRequestState::DecodeReady ||
                                resident->model_state == EngineRequestState::ModelFinished) {
                                continue;
                            }
                            ++waiting;
                        }
                        control.observe_prefill_waiting(static_cast<std::uint32_t>(waiting));
                        prefill_merge_waiting_ = waiting;
                        if (queued != 0) {
                            control.observe_prefill_fit(static_cast<std::uint32_t>(queued),
                                                        fit.merged_ms, fit.separate_ms);
                        }
                        // The flip is applied here: this thread owns the criterion, the executor and
                        // the dispatch, so it does not need the parameter bus (whose tick only the
                        // expert-stream path advances). The actuator records for the panel.
                        const bool want = control.want_prefill_merge();
                        if (want != prefill_merge_active()) {
                            if (++prefill_merge_agree_ >= 2U) {
                                prefill_merge_agree_ = 0;
                                if (!prefill_merge_pinned_) {
                                    (void)apply_prefill_merge(want ? 1.0 : 0.0);
                                    control.note_prefill_merge(
                                        want,
                                        want ? "fit: one pass cheaper"
                                             : (control.prefill_merge_measured_blocked()
                                                    ? "measured: merged throughput below separate"
                                                    : "fit: rows apart cheaper"));
                                }
                            }
                        } else {
                            prefill_merge_agree_ = 0;
                        }
                    }
                }
                if (prefill_batch_report_) {
                    ++prefill_batch_reports_;
                    // NINFER_PREFILL_BATCH=all prints every dispatch, not just the first few: a
                    // sampled report hid whether the later dispatches already see two ready lanes,
                    // and that is the whole question this counter exists to answer.
                    if (prefill_batch_verbose_ || prefill_batch_reports_ <= 8 ||
                        prefill_batch_reports_ % 32 == 0) {
                        const auto& merge_measure =
                            models::text_arch::execution::policy_controller()
                                .prefill_merge_throughput;
                        const double merge_measure_ratio =
                            merge_measure.merged_tps > 0.0 && merge_measure.separate_tps > 0.0
                                ? merge_measure.merged_tps / merge_measure.separate_tps
                                : 0.0;
                        std::fprintf(stderr,
                                     "[prefill-batch] queued=%zu pick=%d lanes=%zu "
                                     "merged=%.0fms separate=%.0fms | merge=%d waiting=%u | "
                                     "host_tier_serial=%d owner=%d window=%llutok long=%u "
                                     "held=%u mask=0x%x | merge_tps=%.0f/%.0f ratio=%.2f "
                                     "meas_blocked=%d probing=%d warmup=%u shape_passes=%u "
                                     "shape_used=%d shapes=%llu |",
                                     queued, fit.width, fit.lanes, fit.merged_ms,
                                     fit.separate_ms, prefill_merge_active() ? 1 : 0,
                                     static_cast<unsigned>(prefill_merge_waiting_),
                                     host_tier_prefill_serial_active_ ? 1 : 0,
                                     host_tier_prefill_serial_active_
                                         ? static_cast<int>(host_tier_prefill_owner_)
                                         : -1,
                                     static_cast<unsigned long long>(
                                         host_tier_prefill_window_tokens_),
                                     static_cast<unsigned>(host_tier_prefill_long_lanes_),
                                     static_cast<unsigned>(host_tier_prefill_held_lanes_),
                                     static_cast<unsigned>(host_tier_prefill_hold_mask_),
                                     merge_measure.merged_tps > 0.0 ? merge_measure.merged_tps : 0.0,
                                     merge_measure.separate_tps > 0.0
                                         ? merge_measure.separate_tps
                                         : 0.0,
                                     merge_measure_ratio,
                                     merge_measure.blocked ? 1 : 0,
                                     merge_measure.probing ? 1 : 0,
                                     static_cast<unsigned>(
                                         merge_measure.merged_warmup_remaining),
                                     static_cast<unsigned>(merge_measure.shape_passes),
                                     merge_measure.shape_probe_used ? 1 : 0,
                                     static_cast<unsigned long long>(
                                         merge_measure.shape_changes));
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            const auto& resident = slots_[lane];
                            std::fprintf(stderr, " l%u[%d/%d/rem%u/%d]", lane,
                                         resident != nullptr ? 1 : 0,
                                         resident != nullptr && resident->is_prefilling() ? 1 : 0,
                                         instance_.program->prefill_remaining(lane),
                                         resident != nullptr
                                             ? static_cast<int>(resident->model_state)
                                             : -1);
                        }
                        std::fprintf(stderr, "\n");
                        std::fflush(stderr);
                    }
                    if (prefill_batch_verbose_) {
                        // Every lane the Program still owes prefill work, not just the ones this pass
                        // would dispatch: a lane held by a capture is exactly a lane a merged pass
                        // would want to include, and filtering on runnable_units_ hid that.
                        std::array<std::uint32_t, kMaximumConcurrency> ids{};
                        std::size_t id_count = 0;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            if (instance_.program->prefill_remaining(lane) == 0) { continue; }
                            ids[id_count++] = lane;
                        }
                        instance_.program->report_prefill_rows(
                            std::span<const std::uint32_t>(ids.data(), id_count));
                    }
                }
                // Q67/S1 step 0, second half: admission runs behind prefill. A queued lane is bound
                // only after the lane before it has finished its head chunk, so two lanes are never
                // both at "a full chunk of work" at the same dispatch (the per-call trace shows
                // 1570 -> 546 -> 7 for one lane while the next lane's 1570 starts only after that
                // lane is down to its 7-token tail). Holding the prefill dispatch for a pass while
                // a queued lane can still be bound is what puts two heads in the same pass; it is
                // opt-in until it has been measured.
                if (prefill_batch_report_ && prefill_batch_reports_ % 32 == 0) {
                    // Why the queued lanes are not in lanes yet, one counter per refusal branch, plus
                    // whether admission was even attempted while a request waited: a request that
                    // waits through passes with no attempt is a scheduling gap, not a refusal.
                    if (prefill_merge_waiting_ != 0 && admit_probe_calls_ == admit_probe_seen_) {
                        ++admit_probe_idle_waiting_;
                    }
                    admit_probe_seen_ = admit_probe_calls_;
                    std::fprintf(stderr,
                                 "[admit] calls=%llu ok=%llu tx_busy=%llu no_lane=%llu "
                                 "kv_wait=%llu phys_wait=%llu idle_wait=%llu\n",
                                 static_cast<unsigned long long>(admit_probe_calls_),
                                 static_cast<unsigned long long>(admit_probe_ok_),
                                 static_cast<unsigned long long>(admit_probe_tx_busy_),
                                 static_cast<unsigned long long>(admit_probe_no_lane_),
                                 static_cast<unsigned long long>(admit_probe_kv_wait_),
                                 static_cast<unsigned long long>(admit_probe_phys_wait_),
                                 static_cast<unsigned long long>(admit_probe_idle_waiting_));
                    std::fprintf(stderr, "[admit] decision: no_lane=%llu capacity=%llu\n",
                                 static_cast<unsigned long long>(admit_probe_dec_no_lane_),
                                 static_cast<unsigned long long>(admit_probe_dec_capacity_));
                    std::uint64_t tx_counts[4]{};
                    double tx_total[4]{};
                    double tx_worst[4]{};
                    instance_.program->context_transaction_timing(tx_counts, tx_total, tx_worst);
                    const auto tx_avg = [&](int kind) {
                        return tx_counts[kind] == 0
                                   ? 0.0
                                   : tx_total[kind] / static_cast<double>(tx_counts[kind]);
                    };
                    std::fprintf(stderr,
                                 "[tx] bind n=%llu avg=%.1f max=%.1f | capture n=%llu avg=%.1f "
                                 "max=%.1f | demote n=%llu avg=%.1f max=%.1f | pause n=%llu "
                                 "avg=%.1f max=%.1f (ms)\n",
                                 static_cast<unsigned long long>(tx_counts[0]), tx_avg(0),
                                 tx_worst[0], static_cast<unsigned long long>(tx_counts[1]),
                                 tx_avg(1), tx_worst[1],
                                 static_cast<unsigned long long>(tx_counts[2]), tx_avg(2),
                                 tx_worst[2], static_cast<unsigned long long>(tx_counts[3]),
                                 tx_avg(3), tx_worst[3]);
                    std::fflush(stderr);
                    int tx_open_kind = -1;
                    double tx_age_ms = 0.0;
                    std::uint64_t tx_opens = 0;
                    std::uint64_t tx_replaces = 0;
                    instance_.program->context_transaction_state(tx_open_kind, tx_age_ms, tx_opens,
                                                                 tx_replaces);
                    std::fprintf(stderr,
                                 "[tx] open=%d age=%.0fms opens=%llu replaces=%llu\n",
                                 tx_open_kind, tx_age_ms,
                                 static_cast<unsigned long long>(tx_opens),
                                 static_cast<unsigned long long>(tx_replaces));
                    double tx_phases[8]{};
                    instance_.program->context_transaction_phases(tx_phases);
                    std::fprintf(stderr, "[tx] ph=[%.0f %.0f %.0f %.0f]ms\n", tx_phases[0],
                                 tx_phases[1], tx_phases[2], tx_phases[3]);
                }
                // P0-7: rate-limit the prefill turn when a decode lane is ready for it. Every pass
                // still runs its decode round with its own unit reservation; this only decides
                // whether the prefill turn is allowed this pass, which is what stops a long chunk
                // from owning every pass and starving the decode lane.
                bool prefill_turn_allowed = true;
                {
                    const auto mode =
                        models::text_arch::execution::policy_controller().mode;
                    const std::uint32_t base_turns =
                        ninfer::controller_residency_policy(mode).decode_turns_per_prefill;
                    // task-52: P0-7's count is a pass quota. For a long single-lane prefill turn
                    // (measured wall > kPrefillDecodeLongTurnSeconds) scale it by the measured
                    // decode-round wall so decode may spend up to the configured time share of
                    // the prefill turn; merged turns and Stable (base=1) keep the mode quota.
                    const std::uint32_t turns =
                        base_turns <= 1U
                            ? base_turns
                            : std::max(base_turns, prefill_decode_turns_latched_);
                    if (turns != prefill_decode_turns_reported_) {
                        std::fprintf(stderr,
                                     "[ctl] prefill decode turns: %u -> %u (base=%u mode=%s "
                                     "single_lane_prefill=%.0fms decode_round=%.0fms share=%.2f)\n",
                                     prefill_decode_turns_reported_, turns, base_turns,
                                     ninfer::controller_mode_name(mode),
                                     single_lane_prefill_turn_seconds_ * 1000.0,
                                     decode_round_seconds_ * 1000.0,
                                     prefill_decode_time_share_);
                        std::fflush(stderr);
                        prefill_decode_turns_reported_ = turns;
                    }
                    if (base_turns > 1) {
                        bool decode_waiting = false;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            if (slots_[lane] != nullptr && slots_[lane]->is_decode_ready()) {
                                decode_waiting = true;
                                break;
                            }
                        }
                        if (decode_waiting) {
                            prefill_turn_allowed = ++prefill_turn_credit_ >= turns;
                            if (prefill_turn_allowed) { prefill_turn_credit_ = 0; }
                        } else {
                            prefill_turn_credit_ = 0;
                        }
                    } else {
                        prefill_turn_credit_ = 0;
                    }
                }
                bool hold_prefill = false;
                if (prefill_hold_active()) {
                    // Hold while anything is still queued - not only while a bind can start right
                    // now. Binding is a context transaction that opens and closes over several loop
                    // passes; holding only when it is free let a head slip in between two binds, and
                    // then no two lanes ever had a chunk at the same time.
                    std::lock_guard lock(queue_mutex_);
                    const bool pending_prefill =
                        (!pending_.empty() || materializing_.has_value()) && !admission_deferred_;
                    // The hold is a finite merge window, not an open-ended lock. While a context
                    // transaction (or a full state-slot set) keeps the next lane from binding, a
                    // pending request must not block the one already-bound prefill lane: that
                    // turned a concurrent burst into a solver spin (observed as a 50 s "boundary"
                    // wait with rem7 unchanged and every admission call tx-busy). After the window
                    // the single-lane prefill turn is allowed again; a later pass can still merge.
                    hold_prefill = pending_prefill &&
                                   (scheduling_pass_ - prefill_admission_pass_ < kMergeWindowPasses);
                }
                // 13.5: a batching window after the most recent admission. A merged pass can only
                // form if the lanes start their chunk together, and in the serve path each request is
                // admitted into a lane and dispatched the very next pass, so a burst never overlaps.
                // Holding for a few passes after an admission lets the rest of the burst arrive;
                // the window expires on its own, so a lone request pays a few passes of deferral and
                // nothing else - and at expiry the merged attempt runs BEFORE the single-lane turn,
                // which is what gives it the first shot at the lanes it just waited for.
                if (!hold_prefill && prefill_merge_active() &&
                    scheduling_pass_ - prefill_admission_pass_ < kMergeWindowPasses) {
                    hold_prefill = true;
                }
                // The merged attempt is NOT gated by the hold: the hold exists to keep the lanes
                // staged long enough for a batch to form, and the pass is what consumes it. Gating
                // the attempt on "not holding" meant the merge was only ever tried in the passes
                // where the hold had already released the lanes to the single-lane turn - measured:
                // zero [prefill-reject] lines in a whole burst, i.e. the pass was never attempted.
                // Only spend a merged pass when the fit, over exactly the counts the executor
                // prices, found a rectangle of at least two lanes. Without this gate the controller
                // stayed latched on (want_prefill_merge held its state when merged_ms<=0) and the
                // executor merged wasteful shapes such as [7, 1024] at width 1024.
                const bool merge_fit_ok = fit.lanes >= 2 && fit.width > 0;
                // task-47: the realized wall-clock of the merged branch, tokens it committed, is
                // the merged arm of the measured throughput gate (the separate arm is timed in
                // run_prefill_step). Started even when the attempt declines; only a committed
                // merged result is recorded.
                const auto merge_started = Clock::now();
                // The merged rectangle's member list is internal to the Program; on an SSD backing
                // refusal fail every runnable prefill/replay lane of this turn (a shared-backing
                // capacity event) so decode lanes and the worker keep going. Built by a lambda so
                // the optional is move-constructed (MergedPrefillResult has no assignment).
                auto advance_merged = [&]()
                    -> decltype(instance_.program->advance_prefill_batch()) {
                    if (!(prefill_turn_allowed && prefill_merge_active() && merge_fit_ok &&
                          !scheduler_.progress_owner())) {
                        return std::nullopt;
                    }
                    try {
                        return instance_.program->advance_prefill_batch();
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        bool handled = false;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            const auto& req = slots_[lane];
                            if (!req || !runnable_units_[lane] ||
                                !(req->is_prefilling() || req->is_replaying())) {
                                continue;
                            }
                            if (!handle_ssd_backing_refusal(req, refusal)) { throw SsdRefusalCleanupFailed{}; }
                            handled = true;
                        }
                        if (!handled) { throw SsdRefusalCleanupFailed{}; }
                        return std::nullopt;
                    }
                };
                auto merged = advance_merged();
                if (merged) {
                    // Q67/S1: one merged pass carried several lanes' chunks. Every row that finished
                    // owns a pending token, and committing a multi-row pending is the same call the
                    // decode batch uses.
                    for (std::size_t row = 0; row < merged->processed_count; ++row) {
                        auto& request = slots_[merged->processed_lanes[row]];
                        if (request != nullptr) {
                            request->computed_prompt_tokens += merged->processed_tokens[row];
                            cumulative_stats_.computed_prefill_tokens +=
                                merged->processed_tokens[row];
                        }
                    }
                    for (std::size_t row = 0; row < merged->count; ++row) {
                        if (auto& request = slots_[merged->lanes[row]]; request != nullptr) {
                            request->begin = merged->summaries[row];
                        }
                    }
                    bool merged_commit_refused = false;
                    if (merged->progress.pending) {
                        try {
                            commit_pending(
                                std::move(*merged->progress.pending),
                                std::span<const std::uint32_t>(merged->lanes.data(), merged->count),
                                false, snapshot_cancellations());
                        } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                            // task-44: a typed refusal during the merged batch's commit phase
                            // (commit()/pending transaction) is not wrapped by advance_merged().
                            // The Program's own commit catch has already cleared the pending
                            // lanes and reset pending_transaction_; fail only these requests.
                            bool handled = false;
                            for (std::size_t row = 0; row < merged->count; ++row) {
                                auto req = slots_[merged->lanes[row]];
                                if (!req) { continue; }
                                if (!handle_ssd_backing_refusal(req, refusal)) { throw SsdRefusalCleanupFailed{}; }
                                handled = true;
                            }
                            if (!handled) { throw SsdRefusalCleanupFailed{}; }
                            merged_commit_refused = true;
                        }
                    }
                    executed = true;
                    if (!merged_commit_refused) {
                        const double merge_seconds =
                            std::chrono::duration<double>(Clock::now() - merge_started).count();
                        const std::uint32_t merge_tokens = merged->progress.processed_prompt_tokens;
                        observe_prefill_turn_wall(merge_seconds, true);
                        if (merge_tokens != 0 && merge_seconds > 0.0) {
                            models::text_arch::execution::policy_controller()
                                .observe_prefill_merge_pass(merge_tokens, merge_seconds);
                        }
                    }
                } else if (hold_prefill || !prefill_turn_allowed) {
                    // A deliberate pass, not an idle one: the loop must not sleep waiting for work
                    // it just chose not to do.
                    executed = true;
                } else if (const auto lane = scheduler_.next_prefill(prefill_slots, max_concurrency_)) {
                    // v8 9.3: prefill/replay dispatch - the layers this pass runs are prefill
                    // layers, whatever the serial rule thinks of the traffic.
                    models::text_arch::execution::policy_controller().observe_prefill(true);
                    const auto request = slots_[*lane];
                    set_host_work_class(HostWorkClass::Prefill);
                    // task-52: the single-lane/replay turn wall is the long-prefill input for the
                    // dynamic P0-7 quota. Merged turns are recorded separately and keep the base.
                    const auto single_prefill_started = Clock::now();
                    bool prefill_request_refused = false;
                    try {
                        if (request->is_replaying()) {
                            ProgramCallScope call(*this);
                            auto progress = instance_.program->advance_replay(
                                *request->sequence, &call.failed_timing());
                            call.finish(progress.timing);
                            record_recovery(request->id, execution_elapsed_ns(progress.timing));
                            if (!request->first_output_timing) {
                                record_execution_work(request->replay_work, progress.timing);
                            }
                            request->replayed_tokens += progress.processed_tokens;
                            cumulative_stats_.replayed_tokens += progress.processed_tokens;
                            // The frontier advances only with completed work, and it is what a
                            // monitor reports as "how far the rebuild has got".
                            request->recovery.frontier = progress.frontier;
                            if (progress.capture_ready) {
                                if (state_grow_priority_) {
                                    instance_.program->skip_capture(*request->sequence);
                                    request->capture_pending = false;
                                } else {
                                    reserve_active_capture(request, EngineRequestState::Replay);
                                }
                            }
                            if (progress.complete) {
                                ++cumulative_stats_.replay_restores;
                                ++request->replay_restores;
                                request->model_state = request->resume_phase;
                                observe_scheduling(
                                    request, GenerationSchedulingTransition::ReplayComplete);
                            }
                        } else {
                            worker_phase_ = "prefill step";
                            run_prefill_step(*lane, snapshot_cancellations());
                        }
                    } catch (const ops::detail::qsa::KvStreamHostSsdRefused& refusal) {
                        if (!handle_ssd_backing_refusal(request, refusal)) { throw SsdRefusalCleanupFailed{}; }
                        prefill_request_refused = true;
                    }
                    if (!prefill_request_refused) {
                        observe_prefill_turn_wall(
                            std::chrono::duration<double>(Clock::now() - single_prefill_started)
                                .count(),
                            false);
                        scheduler_.prefill_executed(*lane, max_concurrency_);
                        update_recovery(request);
                    }
                    executed = true;
                }
                // docs/design-kv-address-lifecycle.md step 3: one reclaim per scheduling pass, on
                // the thread that owns the addresses. It runs before the gauges are published so
                // the reported occupancy already includes what this pass gave back. An address only
                // becomes Retired when its owner ends, so with nothing retired this is one counter
                // compare -- and a Retired address whose pages are still pinned stays Retired for
                // the next pass instead of aborting the engine.
                if (instance_.program != nullptr) {
                    worker_phase_ = "reclaim";
                    instance_.program->reclaim_retired();
                }
                publish_runtime_stats();
            } catch (...) {
                auto error = std::current_exception();
                log_worker_failure(error);
                fail_all_locked(error);
                return;
            }
            execution_lock.unlock();
            if (!executed) {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    const std::uint32_t max_context_;    const std::uint32_t max_concurrency_;
    const std::size_t max_outstanding_;
    // task-102: startup scene facts that survive runtime state changes (see constructor).
    bool enable_vision_ = false;
    std::uint32_t startup_state_base_slots_ = 0;
    // v8 9.3/12.2: the controller-owned lane limit. The buffers above stay sized for
    // max_concurrency_ forever - shrinking is an admission decision, never a reallocation - so
    // the only writers are the worker thread itself (bus applier) and the only reader is the
    // scheduling code on the same thread; the atomic is for the public setter's contract, not
    // for contention.
    std::atomic<std::uint32_t> active_concurrency_;
    const std::chrono::milliseconds pending_timeout_;
    ResourceManagement resources_;

    // v8 12.5 step 4: the parked expert-pool target, in MiB (0 = none). Written by the bus
    // executor from the worker thread itself (park_expert_pool_resize), read by the worker's
    // own scheduling point between rounds; the atomic is for the notify/wait handshake, not
    // for contention. resize_mutex_ serializes the two entry points of the idle contract
    // (external Engine::resize_expert_pool and the worker's apply_pending_pool_resize).
    std::atomic<double> pending_pool_resize_mb_{0.0};
    // task-23: an idle window deferred by host upload leases re-parks the same target for the
    // next idle cycle; bounded so a live lease cannot spin the worker forever.
    std::uint32_t pending_pool_resize_lease_retries_ = 0;
    // task-80: active-safe pool-headroom growth releases captured graphs (their expert offsets
    // bake the old pool geometry) but cannot always recapture while resident lanes occupy every
    // StateImage slot. Rebuild the families at the next full idle window; worker-thread owned.
    bool pool_graph_recapture_pending_ = false;
    std::uint64_t pool_graph_recapture_retry_at_ms_ = 0;
    // P1 tier-0 prefix cache / graph refresh retry gate (worker-thread owned).
    std::uint64_t tier0_graph_refresh_retry_at_ms_ = 0;
    // task-85: queued state demand is waiting on a grow blocked by an admission decision,
    // capture/context transaction or materializing admission. While set, the worker defers new
    // admission/capture attempts and lets an in-flight transaction reach its safe boundary so
    // the quiescent active-state grow can run; cleared when the grow succeeds or no demand
    // needs state slots. Worker-thread owned.
    bool state_grow_priority_ = false;
    std::string state_grow_blocked_reason_;
    std::uint64_t state_grow_blocked_log_ms_ = 0;
    // task-58/66: generic runtime state<->EC dynamic (worker-thread owned). Any model with an
    // elastic StateImage store and any C>=2 is eligible; C=1 and non-elastic stores are no-ops.
    // Auto/Performance may idle-shrink one tail slot per step down to1, credit the state bytes
    // actually released relative to the mapped high-water count to the pool dial ceiling, and
    // (where credit was binding) reclaim a grown pool to its startup baseline before a grow.
    // Stable never actively shrinks; QSA/window/merge and other layouts are untouched.
    bool state_ec_dynamic_eligible_ = false;
    std::uint32_t state_ec_high_water_slots_ = 0; // highest mapped active base slots observed
    std::uint64_t state_ec_base_pool_bytes_ = 0;
    std::uint64_t state_ec_vmm_pool_limit_bytes_ = 0;
    std::uint64_t state_ec_credit_bytes_ = 0;
    double state_ec_default_pool_ceiling_mb_ = 0.0; // pre-dynamic ceiling (VMM or true-C clamp)
    std::uint64_t state_ec_last_busy_ms_ = 0;
    std::uint64_t state_ec_peak_window_start_ms_ = 0;
    std::uint64_t state_ec_last_state_change_ms_ = 0;
    std::uint64_t state_ec_idle_retry_at_ms_ = 0;
    std::uint64_t state_ec_low_demand_since_ms_ = 0;
    std::uint32_t state_ec_peak_demand_ = 0;
    // 13.4: the parked KV page target (0 = none). Same handshake as the pool one; kept in page
    // groups because that is the unit the pool's edge is measured in.
    std::atomic<double> pending_kv_pages_{0.0};
    // task-18: parked QSA host-tier resize target, packed (window_blocks << 32) | slots (0 = none).
    // Written by request_qsa_pressure_resize(), consumed at the worker's idle scheduling point.
    std::atomic<std::uint64_t> pending_qsa_resize_{0};
    // task-87: state-residency-driven QSA profile. The worker loop re-evaluates the target on
    // every pass; this flag is the wake record for the idle executor. All other fields are
    // worker-thread state: dwell/hysteresis timers, failure backoff, WDDM suspend/cooldown,
    // EC-headroom hold and the rate-limited defer/lane log bookkeeping.
    std::atomic<bool> state_profile_qsa_pending_{false};
    std::uint64_t state_profile_qsa_retry_at_ms_ = 0;
    std::uint64_t state_profile_qsa_dwell_until_ms_ = 0;
    std::uint64_t state_profile_qsa_band_since_ms_ = 0;
    ninfer::QsaStateProfileBand state_profile_qsa_last_band_ =
        ninfer::QsaStateProfileBand::Unknown;
    std::uint32_t state_profile_qsa_last_observed_lanes_ = 0;
    std::uint32_t state_profile_qsa_parked_lanes_ = 0;
    std::uint32_t state_profile_qsa_last_logged_lanes_ = 0;
    std::uint32_t state_profile_qsa_failures_ = 0;
    std::uint32_t state_profile_qsa_headroom_refusals_ = 0;
    bool state_profile_qsa_guard_logged_ = false;
    bool state_profile_qsa_hold_headroom_ = false;
    std::uint64_t state_profile_qsa_hold_since_ms_ = 0;
    bool state_profile_qsa_wddm_suspend_ = false;
    ninfer::QsaStateProfileDefer state_profile_qsa_last_defer_ =
        ninfer::QsaStateProfileDefer::None;
    std::uint64_t state_profile_qsa_last_defer_log_ms_ = 0;
    std::uint64_t state_profile_qsa_start_ms_ = 0;
    std::mutex resize_mutex_;

    // T131: the control plane's parked write (see park_control). control_pending_ is the wake
    // predicate the worker's wait consults; the payload and the published state live behind
    // control_mutex_. The freeze values below are the worker's own copy: initial_* is what the
    // process configured (the "keep initial" half of the mode bundles), the bare names are what
    // is in force after the last control write.
    std::atomic<bool> control_pending_{false};
    mutable std::mutex control_mutex_;
    std::condition_variable control_cv_;
    ControlRequest pending_control_{};
    ControlState control_state_{};
    std::uint64_t control_sequence_      = 0;
    // Runtime loop-depth migration (freeze -> switch/capture -> rebase -> replay). The request
    // and completion handshake lives behind loop_switch_mutex_; loop_switch_pending_ is the wake
    // predicate, and loop_switch_running_ is worker-thread state.
    std::atomic<bool> loop_switch_pending_{false};
    bool loop_switch_running_ = false;
    mutable std::mutex loop_switch_mutex_;
    std::condition_variable loop_switch_cv_;
    LoopSwitchRequest loop_switch_{};
    std::uint64_t loop_switch_sequence_ = 0;
    // Controller-mode writes resolve an auto loop depth on the worker itself; this callback is
    // the owning Engine's deferred refresh. Worker-thread owned, like loop_switch_running_.
    std::function<bool()> loop_auto_refresh_after_control_;
    bool loop_auto_refresh_wanted_ = false;
    std::uint32_t initial_freeze_after_    = 4;
    std::uint32_t initial_freeze_reselect_ = 0;
    bool          initial_freeze_thaw_     = false;
    std::uint32_t freeze_after_    = 4;
    std::uint32_t freeze_reselect_ = 0;
    bool          freeze_thaw_     = false;
    bool          mode_from_control_ = false;
    // User-requested deployment mode. Normally equal to policy_controller().mode; while the WDDM
    // governor is active the effective mode is stable and this remembers what to restore.
    ninfer::ControllerMode requested_mode_ = ninfer::ControllerMode::Auto;

    // Runtime WDDM governor (docs section 205). Worker-thread owned; the control state publishes
    // a copy for GET /control/state. Disabled by default outside the controller recipe gate.
    bool wddm_governor_enabled_ = false;
    bool wddm_governor_active_ = false;
    double wddm_low_mib_ = 850.0;
    double wddm_high_mib_ = 1100.0;
    std::uint64_t wddm_sample_ms_ = 200;
    std::uint32_t wddm_trigger_samples_ = 3;
    std::uint32_t wddm_release_samples_ = 10;
    double wddm_step_mib_ = 512.0;
    double wddm_pool_floor_mib_ = 1024.0;
    double wddm_free_mib_ = -1.0;
    // task-92: proactive retained-cache drop margin above LOW (0 disables the early trigger).
    double wddm_early_drop_margin_mib_ = 0.0;
    std::uint32_t wddm_low_count_ = 0;
    std::uint32_t wddm_high_count_ = 0;
    std::uint64_t wddm_last_sample_ms_ = 0;
    std::uint64_t wddm_next_shrink_ms_ = 0;
    std::uint32_t wddm_saved_concurrency_ = 1;
    std::uint32_t wddm_pool_shrinks_ = 0;
    bool wddm_sample_error_logged_ = false;
    // Post-pressure recovery state machine (worker-thread owned): the pre-pressure baseline
    // snapshot, one restore step per idle scheduling point, and a bounded retry backoff that
    // keeps the baseline until pool/QSA/graphs are all back.
    WddmPressureRecovery wddm_recovery_;
    std::uint64_t wddm_recovery_retry_at_ms_ = 0;
    std::uint32_t wddm_recovery_failures_ = 0;
    std::uint32_t wddm_pool_restores_ = 0;
    std::uint32_t wddm_qsa_restores_ = 0;
    std::uint32_t wddm_graph_restores_ = 0;
    // task-18: QSA host-tier geometry (construction input and last settled runtime target) and
    // the retry backoff for a refused resize.
    bool qsa_resize_available_ = false;
    // Construction geometry (fixed for the process) is the input to the pressure target; the
    // settled baseline below is the last applied runtime geometry and is what a mode change /
    // pressure release restores. They differ after an alias or state-slot trade.
    std::uint64_t qsa_construction_window_blocks_ = 0;
    std::int32_t qsa_construction_slots_ = 0;
    // task-102/R1: canonical QSA slot count restored when the state profile returns to the
    // construction band (lanes >= 3); 0 = no recipe-owned canonical target (fall back to the
    // actual construction capacity). Window is derived from the current policy mode in
    // state_profile_qsa_targets().
    std::int32_t qsa_restore_slots_ = 0;
    std::uint64_t qsa_restore_window_blocks_ = 0; // startup-mode canonical window record
    std::uint64_t qsa_baseline_window_blocks_ = 0;
    std::int32_t qsa_baseline_slots_ = 0;
    std::uint64_t qsa_resize_backoff_until_ms_ = 0;
    // Set on governor enter; consumed at the next idle contract even when the expert pool has
    // reached its floor/no resize is pending. Dropping retained loop prefix checkpoints/StateImage/
    // sidecar mirrors and the whole-step graphs forces subsequent loop requests to recompute cold.
    std::atomic<bool> wddm_force_cache_drop_{false};
    std::atomic<std::uint32_t> adaptive_prompt_tokens_{0};
    // R2 smooth-swap budget input: high-water running lanes observed since the last idle round.
    std::atomic<std::uint32_t> adaptive_active_lane_peak_{0};

    // Timed so a caller that arrives during the settle round of a just-finished request can wait
    // a bounded 80 ms for it instead of being told the engine is busy (see the resize entries).
    mutable std::timed_mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    // Mutated only under queue_mutex_; atomic so the resize verdict log can read it while it
    // already holds that lock (see outstanding_snapshot).
    std::atomic<std::size_t> outstanding_{0};
    std::atomic<std::uint64_t> resize_accepted_inflight_{0};
    // task-57: idle QSA host-tier resizes refused because the sparse SSD backing could not grow.
    // Read lock-free by Engine::tier_policy_fallbacks() ("qsa_resize_ssd_refused").
    std::atomic<std::uint64_t> qsa_resize_ssd_refusals_{0};
    // Task-60: a vision-triggered pool shrink released whole-step graphs during binding; the
    // actual recapture is deferred to the worker's real idle scheduling point (recapture resets
    // PLE/KV/state tables that require no active request).
    std::atomic<bool> vision_recapture_pending_{false};
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    // When the current materialization started. A materialization that neither completes nor
    // advances is a hang: measured 2026-11-23, `materializing 1` with 0% host for minutes after a
    // cold 163k request. The lane is held for the whole time and nothing times it out, so a
    // watchdog here is the only exit.
    std::uint64_t materializing_since_ms_ = 0;
    std::optional<AdmissionDecision> admission_decision_;
    std::uint64_t admission_generation_ = 1;
    std::array<std::optional<CaptureDecision>, kMaximumConcurrency> capture_decisions_;
    std::shared_ptr<Request> context_owner_;
    // appendix HX (plan item 9b): the idle trigger's state. The threshold is read ONCE (not per
    // round, as item 4 did) and the sweep runs at most once per threshold window, so a refusal
    // cannot be counted once per round - the mistake appendix HM had to fix for the lane trigger.
    // 13.4: the KV slow dial's window input (peak edge occupancy since the last window).
    double kv_window_peak_ = 0.0;
    std::uint64_t idle_reclaim_ms_ = read_idle_reclaim_ms();
    std::uint64_t last_idle_sweep_ms_ = 0;
    // port (sm_89): one-shot validation of the elastic expert pool. NINFER_EXPERT_POOL_CYCLE
    // carries "step,percent": at that decode round the pool is handed back down to `percent` of
    // its capacity and restored on the next round. The knob exists to measure what the elastic
    // reservation costs and saves; nothing chooses it automatically yet.
    bool expert_pool_cycle_parsed_  = false;
    std::uint64_t expert_pool_step_ = 0;
    std::uint64_t expert_pool_full_ = 0;
    int expert_pool_percent_        = 0;
    std::uint64_t expert_pool_rounds_ = 0;
    std::vector<std::shared_ptr<Request>> paused_;
    Scheduling scheduler_;
    // Q67/S1: read once, so the report costs a pointer comparison per prefill pass and nothing on
    // the decode path. NINFER_PREFILL_BATCH prints what a merged prefill would be.
    bool prefill_batch_report_ = std::getenv("NINFER_PREFILL_BATCH") != nullptr;
    // 13.5: the merged prefill's state, promoted out of the environment. The controller owns it
    // (PolicyController::prefill_merge, driven by the measured fit of the queued lanes' token
    // counts); NINFER_PREFILL_BATCH_EXEC / NINFER_PREFILL_ADMIT_FIRST survive as explicit overrides
    // so an A/B arm can pin the state, and pinning turns the actuator into a shadow - a run that
    // says "merge off" must not be merged into by a controller halfway through.
    bool prefill_merge_from_env_      = std::getenv("NINFER_PREFILL_BATCH_EXEC") != nullptr;
    bool prefill_admit_from_env_      = std::getenv("NINFER_PREFILL_ADMIT_FIRST") != nullptr;
    bool prefill_merge_pinned_        = prefill_merge_from_env_ || prefill_admit_from_env_;
    std::atomic<bool> prefill_merge_enabled_{false};
    std::atomic<bool> prefill_admit_first_{false};
    // Last count of requests with prefill work that no row of a pass has picked up yet; printed by
    // the prefill report, which is how the merge bootstrap is observed.
    std::size_t prefill_merge_waiting_ = 0;
    // Consecutive passes that asked for the same flip; two is enough because the state it reacts to
    // lasts only a few passes per request burst.
    std::uint32_t prefill_merge_agree_ = 0;
    // task-42: QSA host-tier long-prefill serial fallback, owned by the worker thread. The default
    // is auto (enabled): the rule only acts while two or more lanes have remaining prompts larger
    // than the live host-tier window and a merged pass cannot form. NINFER_PREFILL_HOST_TIER_SERIAL
    // (0/off/false) is an explicit opt-out for an A/B arm; no env is needed to turn it on.
    bool host_tier_prefill_serial_enabled_ = true;
    bool host_tier_prefill_serial_active_  = false;
    std::uint32_t host_tier_prefill_owner_ =
        models::text_arch::execution::kHostTierPrefillNoLane;
    std::uint32_t host_tier_prefill_hold_mask_  = 0;
    std::uint32_t host_tier_prefill_long_lanes_ = 0;
    std::uint32_t host_tier_prefill_held_lanes_ = 0;
    std::uint64_t host_tier_prefill_window_tokens_ = 0;
    // P0-7: passes since the last prefill turn, while decode is ready. A pass always runs its decode
    // round; only every `decode_turns_per_prefill`-th pass also runs a prefill turn, so a long chunk
    // stops owning every pass and starving the decode lane (measured 7.8 tok/s against 104 alone).
    // Rate-limiting the prefill turn rather than repeating decode inside one pass keeps every pass's
    // execution-unit reservation exactly as it was: repeating decode inside a pass re-dispatches a
    // unit the previous turn already settled, which the Program refuses.
    std::uint32_t prefill_turn_credit_ = 0;
    // task-52: wall-time inputs and the dynamic quota for a long single-lane prefill beside a
    // ready decode lane. EWMA alpha 1/4 on both; 0 = not measured yet (keeps the mode base).
    double single_lane_prefill_turn_seconds_ = 0.0;
    double decode_round_seconds_            = 0.0;
    bool last_prefill_turn_single_lane_     = false;
    double prefill_decode_time_share_       = models::text_arch::execution::kPrefillDecodeTimeShare;
    std::uint32_t prefill_decode_turns_latched_  = 0; // time-share target latched per prefill turn
    std::uint32_t prefill_decode_turns_reported_ = 0;
    // Scheduling-pass clock and the last admission's stamp: the batching window that lets a burst
    // reach a dispatch together. Iterations of the scheduling loop, not milliseconds - the loop's
    // period varies with the work it does.
    static constexpr std::uint64_t kMergeWindowPasses = 8;
    std::uint64_t scheduling_pass_         = 0;
    std::uint64_t prefill_admission_pass_  = 0;
    // v8 13.4 item 4, second half: opt-in joiner pacing. NINFER_PREFILL_ADMIT_FIRST holds the
    // prefill until every queued joiner is bound; this knob holds a *new* joiner when the
    // merge-window column budget has no room for it, so it does not bind into a pass it cannot
    // join and waits for the next window instead.
    bool prefill_pacing_ = std::getenv("NINFER_PREFILL_PACING") != nullptr;
    // "all" (or any value starting with 'a') prints every dispatch instead of the first few.
    bool prefill_batch_verbose_ = [] {
        const char* value = std::getenv("NINFER_PREFILL_BATCH");
        return value != nullptr && (value[0] == 'a' || value[0] == 'A');
    }();
    // See the capture_ready branch: 0 keeps the prompt-frontier capture off the first-token path
    // and relies on the finish-time publish for the reusable record.
    bool capture_prompt_frontier_ = [] {
        const char* value = std::getenv("NINFER_CAPTURE_PROMPT_FRONTIER");
        return value == nullptr || value[0] != '0';
    }();
    std::uint64_t prefill_batch_reports_ = 0;
    // Q67/S1: admission probe counters, see try_admit_one.
    std::uint64_t admit_probe_calls_   = 0;
    std::uint64_t admit_probe_tx_busy_  = 0;
    std::uint64_t admit_probe_no_lane_  = 0;
    std::uint64_t admit_probe_ok_       = 0;
    // Why a queued request is not in a lane yet. One counter per refusal branch in try_admit_one,
    // so a burst can say "the arena's residency arithmetic is what holds the third lane" instead of
    // inferring it from lane states.
    std::uint64_t admit_probe_kv_wait_   = 0;
    std::uint64_t admit_probe_phys_wait_ = 0;
    // Passes that saw a waiting request and no admission attempt since the previous report.
    // Why admissse admission is deferred inside the decision loop, split by the two branches that can do it.
    std::uint64_t admit_probe_dec_no_lane_  = 0;
    std::uint64_t admit_probe_dec_capacity_ = 0;
    std::uint64_t admit_probe_idle_waiting_ = 0;
    std::uint64_t admit_probe_seen_         = 0;
    // Q67/S1: set by try_admit_one when a candidate was refused for capacity rather than ordering.
    bool admission_deferred_ = false;
    // A request deferred because its external prefetch is still Pending. This is not a capacity
    // deferral: a usable local checkpoint can appear at any moment (fresh capture, finished owner or
    // another request's restore) and must win without waiting for the LMCache completion callback.
    // The worker re-arms an admission scan every kCheckpointPrefetchRecheckMs while this is set.
    static constexpr std::uint64_t kCheckpointPrefetchRecheckMs = 20;
    bool checkpoint_prefetch_waiting_         = false;
    std::uint64_t checkpoint_prefetch_recheck_at_ms_ = 0;
    std::array<bool, kMaximumConcurrency> runnable_units_{};
    std::atomic<bool> admission_check_pending_{false};
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    std::vector<RequestSnapshot> published_requests_;
    // The memory gauges published with published_stats_ (see memory_summary). Written by the
    // worker at publication, read by the monitor threads under stats_mutex_.
    MemorySummary published_memory_;
    bool memory_published_ = false;
    bool stopping_ = false;
    bool failed_   = false;
    std::thread worker_;
    // Hang watchdog (see hang_watchdog_loop): the worker stamps last_pass_ms_ every loop turn, and a
    // second thread reports when the stamp stops moving. The worker cannot do this itself - the whole
    // failure mode is a turn that never returns.
    std::atomic<std::uint64_t> last_pass_ms_{0};
    std::atomic<bool> watchdog_stop_{false};
    std::thread watchdog_;
};

} // namespace ninfer::runtime

#include "runtime/engine/engine_metrics.inl"
