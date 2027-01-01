#include "ninfer/engine.h"

#include "core/device.h"
#include "core/expert_stage_stats.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "models/common/text_arch/execution/control_plane.h"
#include "models/common/text_arch/execution/host_expert_residency.h"
#include "ops/launcher/scalar.h"
#include "ops/loop/loop_adapter.hpp"
#include "ops/softmax_attention/qsa/qsa_tier_stats.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/slo_admission.h"
#include "runtime/engine/tier_budget.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

Engine::QsaStreamResizeState public_qsa_stream_state(
    const models::text_arch::QsaStreamResizeReport& report) {
    Engine::QsaStreamResizeState out;
    out.enabled = report.enabled;
    out.slots_before = report.slots_before;
    out.slots_after = report.slots_after;
    out.window_blocks_before_min = report.window_blocks_before_min;
    out.window_blocks_before_max = report.window_blocks_before_max;
    out.window_blocks_after_min = report.window_blocks_after_min;
    out.window_blocks_after_max = report.window_blocks_after_max;
    out.table_rows = report.table_rows;
    out.n_blocks = report.n_blocks;
    out.block_bytes = report.block_bytes;
    out.layers = report.layers;
    out.slot_bytes_before = report.slot_bytes_before;
    out.slot_bytes_after = report.slot_bytes_after;
    out.active_table_rows = report.active_table_rows;
    out.index_leaf_bytes = report.index_leaf_bytes;
    out.index_coarse_bytes = report.index_coarse_bytes;
    out.index_device_bytes = report.index_device_bytes;
    out.index_host_bytes = report.index_host_bytes;
    out.index_rows_before = report.index_rows_before;
    out.index_rows_after = report.index_rows_after;
    out.index_active_lanes_before = report.index_active_lanes_before;
    out.index_active_lanes_after = report.index_active_lanes_after;
    out.index_max_concurrency = report.index_max_concurrency;
    out.index_loop_passes = report.index_loop_passes;
    return out;
}

// port (sm_89): a throw on a destructor path reports as 0xC0000409 (terminate -> abort) and leaves
// nothing on stderr - the exception and the object that threw it are both lost, which is how the CLI's
// exit crash and the perplexity startup failure have stayed unexplained. With NINFER_TERMINATE_REPORT
// set, the handler prints what terminate was holding before it aborts.
void report_terminate() {
    if (const std::exception_ptr active = std::current_exception()) {
        try {
            std::rethrow_exception(active);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[terminate] std::exception: %s\n", error.what());
        } catch (...) {
            std::fprintf(stderr, "[terminate] non-std exception\n");
        }
    } else {
        std::fprintf(stderr, "[terminate] no active exception\n");
    }
    std::fflush(stderr);
    std::abort();
}

void install_terminate_report() {
    static const bool installed = [] {
        if (std::getenv("NINFER_TERMINATE_REPORT") == nullptr) { return false; }
        std::set_terminate(&report_terminate);
        return true;
    }();
    (void)installed;
}

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device);
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.loop_key                = options.execution.loop_key;
    resolved.execution.loop_key_pinned =
        options.execution.loop_key_pinned || options.execution.loop_key.has_value();
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    resolved.client_request_id                 = options.client_request_id;
    return resolved;
}

// How many of the logical pages the Device actually holds.
//
// A resolution from the fully resident path (no Host tier configured) leaves resident_page_groups
// at 0 because the Device holds every page; the residency split is only filled in when a Host tier
// exists. Reading the field literally prices the resident set at zero tokens: the CLI with
// --max-context 4096 refused a 3301-token prompt with "maximum context length is 0 tokens", which
// took every accuracy point in the regression suite down with it. The monitor already treats 0 as
// "fully resident" (EngineCore::memory_summary); the admission paths have to agree.
std::uint32_t resident_page_groups_of(const runtime::KvCapacityResolution& resolution) {
    return resolution.resident_page_groups != 0 ? resolution.resident_page_groups
                                                : resolution.main_page_groups;
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         models::text_arch::PreparedPrompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    models::text_arch::PreparedPrompt value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept()                                                    = default;
        virtual void wait_for_admission(const CancellationView& cancellation) = 0;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        void wait_for_admission(const CancellationView& cancellation) override {
            submission_.wait_for_admission(cancellation);
        }

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    void wait_for_admission(const CancellationView& cancellation) {
        state_->wait_for_admission(cancellation);
    }

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

void GenerationHandle::wait_for_admission(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    impl_->wait_for_admission(cancellation);
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using ScoringCore    = runtime::CausalScoreCore<runtime::ModelInstance>;
    using Core =
        std::variant<std::monostate, std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>>;

    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          device(initialize_device(options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        // port (sm_89) P3w': the artifact links one 1,319 MB sm_89 cubin (RDC device link), and CUDA
        // 12+ defaults to CUDA_MODULE_LOADING=LAZY, so the driver materializes that module on the
        // first launch that needs it - not at registration. Measured with nsys on the 4K prompt: the
        // first launch of the process was `ninfer::ops::set_i32_scalar_kernel` at the very top of the
        // first prefill, and the deferred driver work showed up inside that prefill's span as a
        // 1,491.5 ms host-only preamble (cuLibraryLoadData 1,290.7 ms + first cudaLaunchKernel
        // 207.7 ms, zero kernels and zero copies in between). A 5-token run carried the same
        // 1,499 ms, so it is a per-process startup bill and prompt-independent: exactly the kind of
        // cost that must not be charged to the first request.
        //
        // P3w paid it at the END of this constructor, inside the EngineLoad NVTX range, and the bill
        // left the first prefill - but the cost did not leave the wall clock: `engine ready` grew by
        // the same amount, so the only win was which timer owned it. The load is host-side driver
        // work (cuLibraryLoadData runs on the calling thread and the launch is synchronous up to
        // the module being materialized), while the body of construct_model() below is weight upload
        // (host read-ahead + H2D copies on device.transfer_stream) plus host-tier pinning - work that
        // does not need this thread to be the one paying the module bill. So the bill is launched on
        // a worker thread BEFORE that work starts, and joined once it is done: the two now overlap
        // instead of adding up.
        //
        // No device synchronize here or in the worker, on purpose: the materialization is a
        // synchronous host-side call inside the launch itself (that host time is the bill), while the
        // empty kernel's execution is microseconds and is ordered on `device.stream` ahead of
        // everything the request will queue, so there is nothing to wait for. An earlier revision
        // synchronized the whole device after the launch and measured `engine ready` 4.5s -> 15.1s,
        // because the sync also drained async work the request pipeline would otherwise overlap.
        // The join below happens before the constructor returns, which is before any real prefill is
        // enqueued, so kernel order and the numeric path are unchanged.
        //
        // One side effect, measured on this box: the materialized module stays resident in host memory
        // (~3.2 GiB of physical RAM) and takes ~42 MiB of Device memory. The host expert tier is sized
        // from free host RAM while the worker is in flight, so this arm plans its pinned prefix ~1.1 GiB
        // smaller than the load-at-the-end arm (16.5 -> 15.4 GiB here) - the tier is a cache, and the
        // plan is now made against RAM that really exists. Six interleaved 4K pairs showed no prefill
        // cost from it (2.78 -> 2.62 s), so the overlap is a straight win.
        std::exception_ptr warmup_failure;
        std::thread warmup_thread([this, &warmup_failure] {
            try {
                device.bind_to_current_thread();
                ops::detail::device_warmup_launch(device.stream);
            } catch (...) {
                warmup_failure = std::current_exception();
            }
        });
        // A joinable thread whose destructor runs would call std::terminate, so a failing model load
        // must join the worker before it unwinds - the launch below is the only path that can throw.
        const auto construct = [&] {
            try {
                return runtime::construct_model(options, device);
            } catch (...) {
                warmup_thread.join();
                throw;
            }
        };
        auto constructed    = construct();
        active              = std::move(constructed.instance);
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            core = std::make_unique<GenerationCore>(*active, device, options,
                                                    std::move(constructed.context_cost));
            // Controller-mode writes applied by the worker resolve an auto loop depth on the
            // worker itself (deferred, never waited on by the HTTP control thread).
            std::get<std::unique_ptr<GenerationCore>>(core)
                ->set_loop_auto_refresh_after_control(
                    [this] { return refresh_auto_loop_mode_on_worker(); });
        }
        finalize_phase.complete();
        // port (sm_89) P3w': join before the constructor returns, i.e. before anything can enqueue
        // real work - the module bill is paid, and a worker-side failure surfaces on the load path.
        warmup_thread.join();
        if (warmup_failure != nullptr) { std::rethrow_exception(warmup_failure); }
        // A loaded loop adapter starts in stock T=1 bypass only when the launch asked for it:
        // NINFER_LOOP_BYPASS=1 (set by the default NINFER_LOOP_AUTOLOAD discovery path, which
        // NINFER_LOOP_AUTOLOAD=0 opts out of, or by the operator). Keep the control-plane mode
        // consistent with that effective depth:
        // leaving it at "auto" would let a later controller-mode change resolve auto to
        // default_passes and silently lift the startup bypass to T>=2 even though nobody selected
        // a looped depth. Explicit /control/loop auto/tN still opt in.
        loop_mode.store(ninfer::loop::loop_adapter().loaded() &&
                                ninfer::loop::loop_adapter_bypass()
                            ? 1
                            : 0,
                        std::memory_order_release);
    }

    ~Impl() noexcept {
        // port (sm_89): the streaming layer's price is accumulated whether or not any timing switch is
        // on (core/expert_stage_stats.h), but nothing printed the total: the split timeline reports once
        // every forty layers and the per-turn probes sample. One line at teardown is enough to say how
        // much of a prefill the stream explains, which is the first number a host-side split needs.
        if (std::getenv("NINFER_STAGE_SUMMARY") != nullptr) {
            const auto& stage = core::expert_stage_stats();
            std::fprintf(stderr,
                         "[stage-sum] streamed_layers=%llu wall=%.3fs read=%.3fs copy=%.3fs "
                         "upload=%.1fMiB read_calls=%llu | ffn_layers=%llu ffn_wall=%.3fs "
                         "ffn_per_layer=%.2fms\n",
                         static_cast<unsigned long long>(stage.layers), stage.stage_seconds,
                         stage.read_seconds, stage.copy_seconds,
                         static_cast<double>(stage.upload_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(stage.read_calls),
                         static_cast<unsigned long long>(stage.ffn_layers), stage.ffn_seconds,
                         stage.ffn_layers == 0 ? 0.0
                                               : stage.ffn_seconds * 1000.0 /
                                                     static_cast<double>(stage.ffn_layers));
            std::fflush(stderr);
        }
        device.bind_to_current_thread_noexcept();
        core.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
    }

    // Builds the worker-side transaction that installs one loop-mode target: release the captured
    // decode graphs, re-fold the adapter for the target depth, flip bypass and recapture the
    // families under the new schedule. Shared by the control-plane setter (which waits for the
    // switch) and the deferred controller-mode auto refresh (which starts it on the worker).
    // `deferred_auto` marks the worker-owned refresh: if an explicit off/tN was installed while it
    // was queued, the explicit mode wins and this transaction must not touch the adapter/graphs.
    [[nodiscard]] std::function<bool(std::string&)> make_loop_switch_apply(int target,
                                                                          int selected_mode,
                                                                          bool deferred_auto) {
        return [this, target, selected_mode, deferred_auto](std::string& error) -> bool {
            if (deferred_auto && loop_mode.load(std::memory_order_acquire) != 0) {
                return true;
            }
            auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core);
            if (generation == nullptr || *generation == nullptr) {
                error = "loop mode requires a generation Engine";
                return false;
            }
            auto& adapter_now = ninfer::loop::loop_adapter();
            const bool was_bypass = ninfer::loop::loop_adapter_bypass();
            const bool changed = target >= 2
                                     ? (was_bypass || adapter_now.active_passes != target)
                                     : !was_bypass;
            const bool graphs_released = (*generation)->loop_decode_graphs_released();
            if (!changed && !graphs_released) {
                loop_mode.store(selected_mode, std::memory_order_release);
                return true;
            }
            if (changed && !(*generation)->release_decode_graphs_for_loop_schedule()) {
                error = "loop depth change could not release decode graphs (GPU synchronisation "
                        "failed); depth unchanged";
                return false;
            }
            if (target >= 2 && adapter_now.active_passes != target) {
                std::string summary;
                if (!ninfer::loop::loop_adapter_set_active_passes(target, summary, error)) {
                    error = "loop depth reload failed: " + error;
                    // The adapter restored the previous weight set. Rebuild the old generation so a
                    // rejected switch does not leave the engine permanently eager or graphless.
                    if ((*generation)->recapture_decode_graphs_for_loop_schedule()) {
                        error += "; previous generation recaptured";
                    } else {
                        (*generation)->note_recapture_pending_if_released(false);
                        error += "; previous generation recapture failed, eager until restart";
                    }
                    return false;
                }
                std::fprintf(stderr, "[loop] runtime depth switched on load: %s\n", summary.c_str());
                std::fflush(stderr);
            }
            if (changed) { ninfer::loop::loop_set_bypass(target < 2); }
            loop_mode.store(selected_mode, std::memory_order_release);
            // Capturing is part of the switch transaction. The worker still owns execution_mutex_,
            // and every live request has already been parked in the replay ledger store. A capture
            // failure leaves the families released, so the new schedule runs eagerly; it never
            // restores a graph from the previous generation.
            const bool captured = (*generation)->recapture_decode_graphs_for_loop_schedule();
            if (!captured) { (*generation)->note_recapture_pending_if_released(false); }
            std::fprintf(stderr,
                         "[loop] switch target T=%d bypass=%d graphs=%s requests=frozen-and-replaying\n",
                         target < 2 ? 1 : target, target < 2 ? 1 : 0,
                         captured ? "recaptured" : "eager(capture-failed-or-disabled)");
            std::fflush(stderr);
            return true;
        };
    }

    // Worker-thread only. A parked controller-mode write was just applied and published, so an
    // auto loop depth (loop_mode == 0) must follow the new requested mode. The switch is started
    // without waiting: worker_loop freezes the live requests and runs the transaction at its own
    // scheduling point. Explicit off/tN (loop_mode != 0), an unloaded adapter or a scoring core
    // need no refresh. Returns false when another loop switch is in flight (retry later).
    [[nodiscard]] bool refresh_auto_loop_mode_on_worker() {
        if (loop_mode.load(std::memory_order_acquire) != 0) { return true; }
        const auto& adapter = ninfer::loop::loop_adapter();
        if (!adapter.loaded()) { return true; }
        auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core);
        if (generation == nullptr || *generation == nullptr) { return true; }
        const auto control = (*generation)->control_state();
        const auto requested = static_cast<ninfer::ControllerMode>(control.requested_mode);
        int target = adapter.default_passes;
        if (requested == ninfer::ControllerMode::Performance) {
            target = adapter.num_passes;
        } else if (requested == ninfer::ControllerMode::Stable) {
            target = 1;
        }
        if (target < 1 || target > adapter.num_passes) { target = adapter.default_passes; }
        const bool was_bypass = ninfer::loop::loop_adapter_bypass();
        const bool changed = target >= 2 ? (was_bypass || adapter.active_passes != target)
                                         : !was_bypass;
        if (!changed && !(*generation)->loop_decode_graphs_released()) { return true; }
        (*generation)->prepare_loop_switch_graph_recapture();
        return (*generation)->start_loop_switch(make_loop_switch_apply(target, 0, true));
    }

    EngineOptions options;
    DeviceContext device;
    std::unique_ptr<runtime::ModelInstance> active;
    // Loop depth policy: 0=auto, 1=off (T=1), N=explicit tN. Written only while the serving
    // LoopRequestGate is exclusive; read from /control/state.
    std::atomic<int> loop_mode{0};
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    // 13.4: admission is the only place that can refuse before a queue entry exists. Off unless
    // NINFER_SLO_TTFT_MS / _TOTAL_MS / _MAX_WAITING names a budget.
    runtime::SloAdmission slo = runtime::SloAdmission::from_env();
    Core core;
};

Engine::Engine(EngineOptions options) {
    install_terminate_report();
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::uint32_t Engine::resident_token_capacity() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const auto& resolution = impl_->active->kv_capacity_resolution;
    if (resolution.main_page_groups == 0) { return impl_->active->capacity; }
    const std::uint64_t per_page = resolution.resolved_tokens / resolution.main_page_groups;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(per_page * resident_page_groups_of(resolution),
                                impl_->active->capacity));
}

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto prepared      = impl_->active->frontend.prepare(std::move(input), control);
    PromptSummary info = prepared.summary();
    const SamplingMode sampling_mode =
        info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
    // Admission against the RESIDENT pool, not max_context. With a tiered plan the device holds
    // only resident_page_groups of the logical pages, and a full-attention step addresses its
    // whole history, so a request above the resident set can never be served - it used to fail
    // inside a step after prefill work. Refuse it here, with the number that did not fit.
    {
        const auto& resolution = impl_->active->kv_capacity_resolution;
        const std::uint32_t resident_tokens =
            resolution.main_page_groups == 0
                ? impl_->active->capacity
                : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                      (resolution.resolved_tokens / resolution.main_page_groups) *
                          resident_page_groups_of(resolution),
                      impl_->active->capacity));
        if (info.prompt_tokens > resident_tokens) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               runtime::context_length_error_message(info.prompt_tokens,
                                                                   resident_tokens));
        }
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode,
                                                                 std::move(prepared)));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->active->capacity) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            runtime::context_length_error_message(token_ids.size(), impl_->active->capacity));
    }
    auto prepared =
        impl_->active->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
    PromptSummary info = prepared.summary();
    if (info.prompt_tokens > impl_->active->capacity) {
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        info, preparation, SamplingMode::Thinking, std::move(prepared)));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.tokenize_text(text);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    std::vector<float> result  = std::visit(
        [&](auto& core) -> std::vector<float> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                return core->score(std::move(prompt.impl_->value), first_target);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.size() != expected) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    return result;
}

ScoreTopK Engine::score_tokens_topk(std::vector<TokenId> tokens, std::uint32_t first_target,
                                    std::uint32_t k) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    // Same order and same messages as score_tokens: a caller that switches entry points for a KL
    // must not see a different verdict on a window the plain entry rejects.
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    if (k == 0 || k > kScoreTopkCapacity) {
        throw std::invalid_argument("score_tokens_topk k must be in [1,kScoreTopkCapacity]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    ScoreTopK result           = std::visit(
        [&](auto& core) -> ScoreTopK {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                return core->score_topk(std::move(prompt.impl_->value), first_target, k);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.ids.size() != expected * k || result.logprobs.size() != expected * k ||
        result.log_normalizer.size() != expected) {
        throw std::logic_error("target Program returned an invalid top-k score shape");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            runtime::context_length_error_message(prompt_summary.prompt_tokens,
                                                  impl_->options.max_context));
    }
    // A stop that has already been requested must refuse new work here rather than let it queue
    // behind a worker that is about to terminate: the serve layer calls request_stop() before it
    // joins its HTTP workers, so this is the window in which a late request arrives.
    if (!is_available()) {
        throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
    }
    // 13.4: SLO admission. The counters are sampled here rather than in a background thread: a
    // process with no traffic has no service rate to estimate, and its last rate is the best one.
    if (impl_->slo.enabled()) {
        const auto reason =
            impl_->slo.check(prompt_summary.prompt_tokens,
                             resolved_options.execution.requested_output_tokens, runtime_stats());
        if (reason) {
            impl_->slo.note_refusal();
            throw RequestError(RequestErrorKind::Overloaded, "SLO admission: " + *reason);
        }
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            void wait_for_admission(const CancellationView& cancellation) {
                try {
                    if (cancellation.requested()) {
                        result.finish_reason = FinishReason::Cancelled;
                    }
                } catch (...) {
                    result.finish_reason = FinishReason::Cancelled;
                    throw;
                }
                if (result.finish_reason == FinishReason::Cancelled) {
                    throw RequestError(RequestErrorKind::Cancelled,
                                       "inference request cancelled before admission");
                }
            }

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                auto submission =
                    core->submit(std::move(prompt.impl_->value), prompt_summary, prepare_seconds,
                                 std::move(resolved_options), consumer_mode, std::move(observation),
                                 pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

CacheGeometry Engine::cache_geometry() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [this](const auto& core) -> CacheGeometry {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return {};
            } else {
                CacheGeometry out;
                out.page_bytes        = core->cache_page_bytes();
                out.page_tokens       = core->cache_page_tokens();
                out.state_image_bytes = core->cache_state_image_bytes();
                out.kv_dtype_tag      = core->cache_kv_dtype_tag();
                out.kv_planes         = core->cache_kv_planes();
                out.max_concurrency   = impl_->options.max_concurrency;
                return out;
            }
        },
        impl_->core);
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->active->frontend.media_cache_summary();
}

std::size_t Engine::resize_accepted_inflight() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::size_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->resize_accepted_inflight_snapshot(); }) {
                return static_cast<std::size_t>(core->resize_accepted_inflight_snapshot());
            } else {
                return 0;
            }
        },
        impl_->core);
}

std::size_t Engine::outstanding_requests() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::size_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->outstanding_snapshot(); }) {
                return core->outstanding_snapshot();
            } else {
                // The offline scoring core owns no request lifecycle of its own.
                return 0;
            }
        },
        impl_->core);
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

std::vector<RequestSnapshot> Engine::request_snapshots() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::vector<RequestSnapshot> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                // The scoring core has no request lifecycle to project: it runs one synchronous
                // call and owns no lane.
                return {};
            } else {
                return core->request_snapshots();
            }
        },
        impl_->core);
}

std::uint64_t Engine::resize_expert_pool(std::uint64_t target_bytes) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    // v8 12.5 step 4 / 13.5-5: for the generation core the idle contract (nine gauges + live
    // try-lock, then a synchronize and a second read) lives in ONE place now -
    // EngineCore::resize_expert_pool_checked - because the L1 slow dial's worker scheduling
    // point walks the same code this public entry does. A second, weaker copy is exactly how a
    // controller path would end up bypassing the acceptance the external path still obeys.
    // The offline scoring core keeps its checks right here: it has no controller dial (its
    // worker attaches no bus executor), so this entry is the only path it will ever see.
    return std::visit(
        [&](auto& core) -> std::uint64_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState,
                                               std::unique_ptr<Impl::GenerationCore>>) {
                return core->resize_expert_pool_checked(target_bytes);
            } else {
                const RuntimeStats stats = runtime_stats();
                const std::uint64_t busy = static_cast<std::uint64_t>(stats.running_requests) +
                                           stats.prefilling_requests + stats.decode_ready_requests +
                                           stats.waiting_requests + stats.paused_requests +
                                           stats.replaying_requests + stats.materializing_requests +
                                           stats.capture_pending_requests +
                                           stats.terminal_pending_requests;
                if (busy != 0 || core->any_inflight()) {
                    throw std::logic_error("expert pool resize requires an idle engine");
                }
                impl_->device.synchronize();
                const RuntimeStats again = runtime_stats();
                if (core->any_inflight() || again.running_requests != 0 ||
                    again.waiting_requests != 0 || again.paused_requests != 0 ||
                    again.prefilling_requests != 0 || again.decode_ready_requests != 0) {
                    throw std::logic_error("expert pool resize lost its idle window");
                }
                return impl_->active->resize_expert_pool(target_bytes);
            }
        },
        impl_->core);
}

std::uint64_t Engine::expert_step_bytes() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint64_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return 0;
            } else {
                return core->instance().expert_step_bytes();
            }
        },
        impl_->core);
}

std::uint64_t Engine::expert_pool_capacity_bytes() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint64_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return 0;
            } else {
                return core->instance().expert_pool_capacity();
            }
        },
        impl_->core);
}

std::uint32_t Engine::resize_kv_pages(std::uint32_t target_pages) {    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (target_pages == 0) { throw std::invalid_argument("KV page target must be positive"); }
    // 13.5-5 / open #1: the generation core walks the SAME acceptance as the expert pool -
    // EngineCore::resize_kv_pages_checked - so there is one idle contract, one verdict log and one
    // request-lifecycle counter behind both. This entry keeps its own copy only for the offline
    // scoring core, which has no controller dial and no worker-side scheduling point.
    return std::visit(
        [&](auto& core) -> std::uint32_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState,
                                               std::unique_ptr<Impl::GenerationCore>>) {
                return core->resize_kv_pages_checked(target_pages);
            } else {
                const RuntimeStats stats  = runtime_stats();
                const std::uint64_t busy  = static_cast<std::uint64_t>(stats.running_requests) +
                                           stats.prefilling_requests + stats.decode_ready_requests +
                                           stats.waiting_requests + stats.paused_requests +
                                           stats.replaying_requests + stats.materializing_requests +
                                           stats.capture_pending_requests +
                                           stats.terminal_pending_requests;
                const bool inflight = core->any_inflight();
                // Same live-state leg as the expert pool entry: a KV shrink that slips through
                // between two all-zero gauge snapshots trims the free list underneath a batch
                // still allocating pages.
                if (busy != 0 || inflight) {
                    throw std::logic_error("KV pool resize requires an idle engine");
                }
                // Same two-read window as the expert pool: a request that started during the
                // synchronize is the one the second check refuses.
                impl_->device.synchronize();
                const RuntimeStats again = runtime_stats();
                const bool inflight_again = core->any_inflight();
                if (inflight_again || again.running_requests != 0 ||
                    again.waiting_requests != 0 || again.paused_requests != 0 ||
                    again.prefilling_requests != 0 || again.decode_ready_requests != 0) {
                    throw std::logic_error("KV pool resize lost its idle window");
                }
                return impl_->active->resize_kv_capacity(target_pages);
            }
        },
        impl_->core);
}

bool Engine::resize_state_image_slots(std::uint32_t target_base_slots) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> bool {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState,
                                               std::unique_ptr<Impl::GenerationCore>>) {
                return core->resize_state_image_slots_checked(target_base_slots);
            } else {
                throw std::logic_error(
                    "state image slot resize is only available on the generation core");
            }
        },
        impl_->core);
}

std::uint32_t Engine::state_image_active_base_slots() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint32_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return 0;
            } else {
                const auto& instance = core->instance();
                return instance.program ? instance.program->state_image_active_base_slots() : 0U;
            }
        },
        impl_->core);
}

std::uint32_t Engine::state_image_max_base_slots() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint32_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return 0;
            } else {
                const auto& instance = core->instance();
                return instance.program ? instance.program->state_image_max_base_slots() : 0U;
            }
        },
        impl_->core);
}

std::uint64_t Engine::state_image_bytes_per_base_slot() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint64_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return 0;
            } else {
                const auto& instance = core->instance();
                return instance.program ? instance.program->state_image_bytes_per_base_slot() : 0ULL;
            }
        },
        impl_->core);
}

Engine::QsaStreamResizeState Engine::qsa_stream_capacity() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> QsaStreamResizeState {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                QsaStreamResizeState out;
                const auto& instance = core->instance();
                if (!instance.program) return out;
                return public_qsa_stream_state(instance.program->qsa_stream_capacity());
            }
        },
        impl_->core);
}

Engine::QsaStreamResizeState Engine::resize_qsa_stream_capacity(
    std::int32_t target_slots, std::uint64_t target_window_blocks) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    // Same idle contract as resize_expert_pool / resize_kv_pages: the generation core's checked
    // entry owns the nine-gauge verdict, the try-locked execution round, the synchronize and the
    // graph release/recapture that the old window/slot pointers require. The scoring core has no
    // worker idle point (and no streamed QSA scene), so it is refused rather than given a weaker
    // second acceptance path.
    return std::visit(
        [&](auto& core) -> QsaStreamResizeState {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState,
                                               std::unique_ptr<Impl::GenerationCore>>) {
                const auto report = core->resize_qsa_stream_capacity_checked(
                    target_slots, target_window_blocks, /*drop_retained_context=*/false);
                return public_qsa_stream_state(report);
            } else {
                throw std::logic_error(
                    "QSA stream resize is only available on the generation core");
            }
        },
        impl_->core);
}

SsdTierObservation Engine::ssd_tier_observation() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> SsdTierObservation {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                SsdTierObservation out;
                const auto& instance = core->instance();
                if (!instance.program) return out;
                const auto stats = instance.program->ssd_tier_stats();
                constexpr double kMib = 1048576.0;
                out.observed = !stats.dir.empty() || stats.free_known || stats.qsa.enabled ||
                               stats.qsa.file_created || stats.qsa.logical_capacity_bytes != 0 ||
                               stats.spill.enabled || stats.spill.file_created ||
                               stats.spill.logical_capacity_bytes != 0;
                out.dir = stats.dir;
                out.free_mib = static_cast<double>(stats.free_bytes) / kMib;
                out.headroom_mib = static_cast<double>(stats.headroom_bytes) / kMib;
                out.qsa_capacity_mib =
                    static_cast<double>(stats.qsa.logical_capacity_bytes) / kMib;
                out.qsa_allocated_mib = static_cast<double>(stats.qsa.allocated_bytes) / kMib;
                out.qsa_written_mib = static_cast<double>(stats.qsa.written_bytes) / kMib;
                out.spill_capacity_mib =
                    static_cast<double>(stats.spill.logical_capacity_bytes) / kMib;
                out.spill_allocated_mib = static_cast<double>(stats.spill.allocated_bytes) / kMib;
                out.spill_written_mib = static_cast<double>(stats.spill.written_bytes) / kMib;
                out.stale_files = static_cast<std::int64_t>(stats.stale_files);
                out.counters_observed = true;
                out.qsa_backing_reads = stats.counters.qsa_backing_reads;
                out.qsa_backing_writes = stats.counters.qsa_backing_writes;
                out.qsa_backing_bytes_read = stats.counters.qsa_backing_bytes_read;
                out.qsa_backing_bytes_written = stats.counters.qsa_backing_bytes_written;
                out.spill_writes = stats.counters.spill_writes;
                out.spill_grow_refusals = stats.counters.spill_grow_refusals;
                out.kv_restored_bytes = stats.counters.kv_restored;
                // task-43: HostKVExtentStore::spill_redundant() counts spill-need events and
                // Program::ssd_tier_stats() overlays it (and KVSpillFile::spilled_bytes(), the
                // host-arena bytes given back by spill). Both are real zeros when nothing spilled.
                out.kv_spill_need_observed = true;
                out.kv_spill_need = stats.counters.spill_need;
                out.kv_spill_freed = stats.counters.spill_freed;
                out.kv_spill_freed_observed = true;
                return out;
            }
        },
        impl_->core);
}

std::uint64_t Engine::tree16_scratch_headroom_bytes() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::uint64_t {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->instance().tree16_scratch_headroom_bytes();
            }
        },
        impl_->core);
}

std::vector<std::string> Engine::tier_policy_fallbacks() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> std::vector<std::string> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                const auto& instance = core->instance();
                std::vector<std::string> out = instance.tier_policy_fallbacks();
                const auto add = [&out](const char* token) {
                    if (token == nullptr || *token == '\0') { return; }
                    for (const auto& existing : out) {
                        if (existing == token) { return; }
                    }
                    out.emplace_back(token);
                };
                // Dynamic fallbacks are read from live signals only: a token is published only
                // when the corresponding event actually happened (never a predicted/possible one).
                if (instance.program) {
                    const auto& program = *instance.program;
                    if (program.decode_graphs_released()) {
                        add("graph_released_for_memory");
                    }
                    if (program.decode_graphs_enabled() && !program.has_captured_decode_graphs()) {
                        add("graph_eager_fallback");
                    }
                    const auto ssd = program.ssd_tier_stats();
                    if (ssd.qsa.refusal_count > 0 || runtime::ssd_reason_is_refusal(ssd.qsa.refusal) ||
                        ssd.spill.refusal_count > 0 ||
                        runtime::ssd_reason_is_refusal(ssd.spill.refusal)) {
                        add("ssd_store_refused");
                    }
                    if (ssd.counters.spill_grow_refusals > 0) {
                        add("ssd_spill_grow_refused");
                    }
                    if (ssd.counters.qsa_backing_grow_refusals > 0) {
                        add("ssd_qsa_backing_grow_refused");
                    }
                }
                // task-57/61: an idle QSA host-tier resize refused by the sparse SSD backing (the
                // previous geometry was kept). Live signal: the engine-core counter only moves on
                // an actual refusal; the pure helper also deduplicates against existing tokens.
                if constexpr (requires { core->qsa_resize_ssd_refusal_snapshot(); }) {
                    runtime::qsa_resize_ssd::append_policy_fallback(
                        out, core->qsa_resize_ssd_refusal_snapshot());
                }
                // Process-wide QSA tier atomic: real zero until a pageable fallback runs.
                const auto& counters = ninfer::ops::detail::qsa::qsa_tier_counters();
                if (counters.pageable_fallbacks.load(std::memory_order_relaxed) > 0) {
                    add("qsa_pageable_tier_fallback");
                }
                // task-58: process-wide actual-event counters recorded by graphs.cpp (WDDM graph
                // family eviction) and context_cache/resource_manager.h (restore skip < 256 MiB).
                runtime::tier_policy_events::append_process_fallbacks(out);
                return out;
            }
        },
        impl_->core);
}

TierMemoryObservation Engine::tier_memory_observation() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const int device = impl_->options.device;
    return std::visit(
        [device](const auto& core) -> TierMemoryObservation {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                TierMemoryObservation out;
                const auto& instance = core->instance();
                constexpr double kMib = 1048576.0;
                // task-43: live VRAM used = total - free from one cudaMemGetInfo reading on the
                // Engine's device (device_memory_snapshot restores the previous current device).
                // A failed read leaves used unobserved (JSON null), never a fabricated zero.
                try {
                    const DeviceMemorySnapshot snapshot = device_memory_snapshot(device);
                    if (snapshot.total_bytes >= snapshot.free_bytes) {
                        out.vram_used_mib =
                            static_cast<double>(snapshot.total_bytes - snapshot.free_bytes) /
                            kMib;
                        out.vram_used_observed = true;
                    }
                } catch (const std::exception&) {
                    out.vram_used_observed = false;
                }
                // The VRAM gate always solves against the default [1200, 1300] MiB band:
                // build_vram_facts()/gate_facts leave target_free_* zero, so the policy constant
                // is the plan's target.
                out.target_free_observed = true;
                out.vram_target_free_mib =
                    static_cast<double>(ninfer::runtime::kTierVramBandHighBytes) / kMib;
                // task-43: the final tier-budget solve persists TierBudgetPlan.vram.reserve_bytes
                // on ModelInstance (instance.tier_vram_reserve_bytes_).
                out.reserve_observed = true;
                out.vram_reserve_mib =
                    static_cast<double>(instance.tier_vram_reserve_bytes()) / kMib;
                // Host expert arena: the three host rows of the core::TierPlan are the grants the
                // expert tier was built with (routed + read-ahead + second-chance). 0 without an
                // expert tier is a real zero.
                const auto& plan = instance.tier_plan;
                out.expert_arena_mib =
                    static_cast<double>(
                        plan.bytes_of(ninfer::core::Budget::HostExpertArena) +
                        plan.bytes_of(ninfer::core::Budget::HostReadahead) +
                        plan.bytes_of(ninfer::core::Budget::HostSecondChance)) /
                    kMib;
                out.expert_arena_observed = true;
                // task-43: HostExpertResidency::arena_bytes()/pinned_bytes(); the pageable tail
                // is arena - pinned. No host expert tier: 0/0 are real zeros.
                out.expert_pinned_observed = true;
                if (instance.expert_host_residency) {
                    const auto& host = *instance.expert_host_residency;
                    const std::uint64_t arena = host.arena_bytes();
                    const std::uint64_t pinned = std::min(host.pinned_bytes(), arena);
                    out.expert_pinned_mib = static_cast<double>(pinned) / kMib;
                    out.expert_pageable_mib = static_cast<double>(arena - pinned) / kMib;
                }
                if (instance.program) {
                    const auto qsa_bytes = instance.program->qsa_host_tier_bytes();
                    out.qsa_host_observed = true;
                    out.qsa_slot_table_mib =
                        static_cast<double>(qsa_bytes.slot_table_bytes) / kMib;
                    out.qsa_index_host_mib =
                        static_cast<double>(qsa_bytes.host_index_bytes) / kMib;
                    const auto replicas = instance.program->state_replica_counts();
                    out.checkpoint_replica_observed = true;
                    out.checkpoint_replica_dropped =
                        replicas.host_backed_device_replicas_dropped;
                    out.checkpoint_device_only_records_dropped =
                        replicas.device_only_checkpoint_records_dropped;
                }
                // Process-wide QSA tier atomics: real zeros when no QSA pass has run.
                const auto& counters = ninfer::ops::detail::qsa::qsa_tier_counters();
                out.qsa_counters_observed = true;
                out.qsa_slot_misses = counters.slot_misses.load(std::memory_order_relaxed);
                out.qsa_window_hits =
                    counters.demand_window_hits.load(std::memory_order_relaxed);
                return out;
            }
        },
        impl_->core);
}

bool Engine::park_qsa_stream_resize(std::int32_t target_slots,
                                    std::uint64_t target_window_blocks) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> bool {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState,
                                               std::unique_ptr<Impl::GenerationCore>>) {
                return core->park_qsa_resize(target_slots, target_window_blocks);
            } else {
                return false;
            }
        },
        impl_->core);
}

namespace {

// T131: EngineCore::ControlState -> the public, engine-owned view. The mode is a string on the
// wire because the control plane is spoken to by name ("auto" / "stable" / "performance"); the
// controller's own enum stays the single source of the three names.
template <class CoreState>
[[nodiscard]] Engine::ControllerControlState public_control_state(const CoreState& state) {
    Engine::ControllerControlState out;
    out.mode = ninfer::controller_mode_name(
        static_cast<ninfer::ControllerMode>(state.mode));
    out.requested_mode = ninfer::controller_mode_name(
        static_cast<ninfer::ControllerMode>(state.requested_mode));
    out.live                   = state.live;
    out.mode_live              = state.mode_live;
    out.freeze_after           = state.freeze_after;
    out.freeze_reselect        = state.freeze_reselect;
    out.freeze_thaw_on_request = state.freeze_thaw_on_request;
    out.freeze_armed           = state.freeze_armed;
    out.frozen                 = state.frozen;
    out.freeze_banks           = state.freeze_banks;
    out.sequence               = state.sequence;
    out.detail                 = state.detail;
    out.wddm_governor_enabled  = state.wddm_governor_enabled;
    out.wddm_governor_active   = state.wddm_governor_active;
    out.wddm_free_mib          = state.wddm_free_mib;
    out.wddm_pool_shrinks      = state.wddm_pool_shrinks;
    out.wddm_recovery_pending  = state.wddm_recovery_pending;
    out.wddm_pool_restores     = state.wddm_pool_restores;
    out.wddm_qsa_restores      = state.wddm_qsa_restores;
    out.wddm_graph_restores    = state.wddm_graph_restores;
    return out;
}

std::string loop_mode_name(int value) {
    if (value == 0) return "auto";
    if (value <= 1) return "off";
    return "t" + std::to_string(value);
}

Engine::LoopControlState make_loop_control_state(int mode) {
    Engine::LoopControlState out;
    const auto& adapter = ninfer::loop::loop_adapter();
    out.loaded = adapter.loaded();
    out.bypass = adapter.loaded() ? ninfer::loop::loop_adapter_bypass() : true;
    if (out.loaded) {
        out.default_passes = adapter.default_passes;
        out.max_passes     = adapter.num_passes;
        out.passes         = adapter.default_passes; // legacy: depth selected at startup
        out.active_passes  = out.bypass ? 1 : adapter.active_passes;
        for (int t = 2; t <= out.max_passes; ++t) out.available_passes.push_back(t);
    } else {
        out.default_passes = 1;
        out.max_passes = 1;
        out.passes = 1;
        out.active_passes = 1;
    }
    out.mode = out.loaded ? loop_mode_name(mode) : (mode == 0 ? "off" : loop_mode_name(mode));
    return out;
}

} // namespace

Engine::LoopControlState Engine::set_loop_passes(int passes) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded()) {
        throw std::invalid_argument("loop: no adapter is loaded; set NINFER_LOOP_ADAPTER at startup");
    }
    if (passes < 1 || passes > adapter.num_passes) {
        throw std::invalid_argument("loop: passes must be 1.." +
                                    std::to_string(adapter.num_passes) +
                                    " (loaded capacity)");
    }
    return set_loop_mode(passes == 1 ? "off" : ("t" + std::to_string(passes)));
}

Engine::LoopControlState Engine::set_loop_bypass(bool bypass) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded()) {
        ninfer::loop::loop_set_bypass(bypass);
        impl_->loop_mode.store(bypass ? 1 : 0, std::memory_order_release);
        return make_loop_control_state(impl_->loop_mode.load(std::memory_order_acquire));
    }
    // Legacy bypass=false means the startup-loaded depth (NINFER_LOOP_PASSES), not necessarily the
    // metadata maximum; new clients select T explicitly or use auto/performance.
    return set_loop_mode(bypass ? "off" : ("t" + std::to_string(adapter.default_passes)));
}

Engine::LoopControlState Engine::set_loop_mode(std::string_view mode) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const std::string text(mode);
    int target = 0;
    if (text == "auto") {
        target = 0;
    } else if (text == "off") {
        target = 1;
    } else if (text.size() >= 2 && text[0] == 't') {
        char* end = nullptr;
        const long parsed = std::strtol(text.c_str() + 1, &end, 10);
        if (end == text.c_str() + 1 || *end != '\0' || parsed < 1 || parsed > 8) {
            throw std::invalid_argument("loop mode must be auto, off, or t2..t8");
        }
        target = static_cast<int>(parsed);
    } else {
        throw std::invalid_argument("loop mode must be auto, off, or t2..t8");
    }
    const int selected_mode = target; // 0=auto, 1=off, N=explicit tN
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded()) {
        if (target <= 1) {
            impl_->loop_mode.store(target == 0 ? 0 : 1, std::memory_order_release);
            ninfer::loop::loop_set_bypass(true);
            return make_loop_control_state(impl_->loop_mode.load(std::memory_order_acquire));
        }
        throw std::invalid_argument("loop: no adapter is loaded; set NINFER_LOOP_ADAPTER at startup");
    }
    if (target > adapter.num_passes) {
        throw std::invalid_argument("loop: T=" + std::to_string(target) +
                                    " exceeds loaded capacity " + std::to_string(adapter.num_passes));
    }
    if (target == 0) {
        // Auto follows the requested controller mode (not a transient WDDM pressure overlay):
        // auto -> the startup depth, performance -> adapter capacity, stable -> stock T=1.
        const auto control = controller_control_state();
        const std::string effective_request =
            control.requested_mode.empty() ? control.mode : control.requested_mode;
        if (effective_request == "performance") {
            target = adapter.num_passes;
        } else if (effective_request == "stable") {
            target = 1;
        } else {
            target = adapter.default_passes;
            if (target < 1 || target > adapter.num_passes) target = adapter.default_passes;
        }
    }
    const bool loop_was_bypass = ninfer::loop::loop_adapter_bypass();
    const bool loop_schedule_changed =
        target >= 2 ? (loop_was_bypass || adapter.active_passes != target) : !loop_was_bypass;
    auto* generation = std::get_if<std::unique_ptr<Impl::GenerationCore>>(&impl_->core);
    if (generation == nullptr || *generation == nullptr) {
        throw std::logic_error("loop mode requires a generation Engine");
    }
    // A deferred auto refresh (started by the worker after a controller-mode write) may be in
    // flight right now with the adapter not yet flipped to its target. The explicit mode is
    // published only while no loop switch is pending (try_install_explicit_loop_mode holds
    // loop_switch_mutex_, the same lock start_loop_switch takes): either this store lands first
    // and the auto refresh's apply re-reads loop_mode and skips itself, or a switch is already
    // pending and this request falls through to the serialized transaction below, which
    // re-evaluates the installed adapter state and installs the explicit mode last.
    if (!loop_schedule_changed && !(*generation)->loop_decode_graphs_released()) {
        const int explicit_mode = selected_mode;
        if ((*generation)->try_install_explicit_loop_mode(
                [this, explicit_mode] {
                    impl_->loop_mode.store(explicit_mode, std::memory_order_release);
                })) {
            return make_loop_control_state(selected_mode);
        }
    }
    // Completed requests can fill every StateImage base slot with retained checkpoint replicas.
    // Open a capture slot on this idle caller before the worker parks the switch; otherwise the
    // recapture below throws StateImage reserve_reset bad_alloc and drops the engine to eager.
    // If the engine is busy (or a submission steals the window), the worker arms the existing
    // deferred idle recapture path after a failed capture.
    (*generation)->prepare_loop_switch_graph_recapture();
    // The depth, folded adapter weights and every captured decode graph are one global execution
    // generation. Install a new generation on the worker thread, where execution_mutex_ excludes
    // GPU work: active requests are first frozen at a token boundary into their replay ledgers,
    // then the adapter and graphs switch, then those ledgers are replanned for the new loop_key and
    // driven back through the ordinary recovery path. No full-idle wait is involved.
    auto apply = impl_->make_loop_switch_apply(target, selected_mode, /*deferred_auto=*/false);
    std::string switch_error;
    if (!(*generation)->request_loop_switch(std::move(apply), std::chrono::minutes(10),
                                            switch_error)) {
        throw std::runtime_error("loop switch failed: " + switch_error);
    }
    const auto out = make_loop_control_state(selected_mode);
    std::fprintf(stderr, "[loop] control mode=%s active T=%d (default=%d capacity=%d)\n",
                 loop_mode_name(selected_mode).c_str(), out.active_passes, out.default_passes,
                 out.max_passes);
    std::fflush(stderr);
    return out;
}

Engine::LoopControlState Engine::loop_control_state() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return make_loop_control_state(impl_->loop_mode.load(std::memory_order_acquire));
}

Engine::ControllerControlState Engine::apply_controller_mode(std::string_view mode) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    models::text_arch::execution::ModeBundle bundle;
    if (!models::text_arch::execution::parse_mode_bundle(mode, bundle)) {
        throw std::invalid_argument("controller mode must be auto|stable|performance");
    }
    auto result = std::visit(
        [&](auto& core) -> ControllerControlState {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>>) {
                typename Impl::GenerationCore::ControlRequest request;
                request.mode                = static_cast<int>(bundle.mode);
                request.freeze_valid        = true;
                request.freeze_keep_initial =
                    bundle.freeze == models::text_arch::execution::FreezeChoice::KeepInitial;
                const std::uint64_t sequence = core->park_control(request);
                const bool applied =
                    core->wait_control(sequence, std::chrono::milliseconds{1000});
                auto state = public_control_state(core->control_state());
                if (!applied) {
                    state.detail = "queued (engine mid-round; it will apply at the next "
                                   "scheduling point)";
                }
                return state;
            } else {
                throw std::logic_error("controller mode requires a generation Engine");
            }
        },
        impl_->core);
    // The loop auto depth refresh is never waited on here: after the worker applies and publishes
    // this parked control write it starts the loop switch itself (EngineCore: deferred auto
    // refresh in apply_pending_control -> Engine::Impl::refresh_auto_loop_mode_on_worker), which
    // freezes requests and recaptures on the worker thread. This HTTP control call returns as soon
    // as the controller write is applied or queued; GET /control/state.loop reflects the adapter
    // switch once the worker has completed it.
    return result;
}

Engine::ControllerControlState
Engine::apply_expert_freeze_policy(const ExpertFreezePolicy& policy) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::string reason;
    if (!models::text_arch::execution::freeze_policy_in_range(policy.freeze_after,
                                                            policy.reselect_after, &reason)) {
        throw std::invalid_argument(reason);
    }
    return std::visit(
        [&](auto& core) -> ControllerControlState {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>>) {
                typename Impl::GenerationCore::ControlRequest request;
                request.mode                 = -1; // the freeze half only
                request.freeze_valid         = true;
                request.freeze_after         = policy.freeze_after;
                request.freeze_reselect      = policy.reselect_after;
                request.freeze_thaw_on_request = policy.thaw_on_request;
                const std::uint64_t sequence = core->park_control(request);
                const bool applied =
                    core->wait_control(sequence, std::chrono::milliseconds{1000});
                auto state = public_control_state(core->control_state());
                if (!applied) {
                    state.detail = "queued (engine mid-round; it will apply at the next "
                                   "scheduling point)";
                }
                return state;
            } else {
                throw std::logic_error("freeze policy requires a generation Engine");
            }
        },
        impl_->core);
}

Engine::HotSetControlResult Engine::apply_hot_set_control(
    const HotSetControlRequest& input) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    ninfer::ExpertProfileRuntimeRequest request;
    request.adaptive_set = input.adaptive_set;
    request.adaptive = input.adaptive;
    request.policy_set = input.policy_set;
    request.policy = input.policy;
    request.action_set = input.action_set;
    request.action = input.action;
    request.profile_set = input.profile_set;
    request.profile = input.profile;
    const auto sequence = ninfer::note_expert_profile_runtime_request(request);
    return std::visit(
        [&](auto& core) -> HotSetControlResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>>) {
                typename Impl::GenerationCore::ControlRequest wake;
                wake.hot_set_wake = true;
                (void)core->park_control(wake);
                // Give an idle worker a short moment to apply; a busy engine stays queued and
                // the next idle scheduling point consumes the pending state-machine request.
                HotSetControlResult out;
                out.accepted = true;
                out.applied = !ninfer::expert_profile_runtime_pending();
                out.queued = !out.applied;
                out.detail = out.applied ? "applied at idle scheduling point"
                                         : "queued (engine mid-round; applies at next idle boundary)";
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds{120};
                while (ninfer::expert_profile_runtime_pending() &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{2});
                }
                out.applied = !ninfer::expert_profile_runtime_pending();
                out.queued = !out.applied;
                if (out.applied) out.detail = "applied at idle scheduling point";
                return out;
            } else {
                throw std::logic_error("hot-set control requires a generation Engine");
            }
        },
        impl_->core);
}

Engine::ControllerControlState Engine::controller_control_state() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> ControllerControlState {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::GenerationCore>>) {
                return public_control_state(core->control_state());
            } else {
                ControllerControlState out;
                out.detail = "no generation core (causal-scoring engine)";
                return out;
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

void Engine::request_stop() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                if (core != nullptr) { core->request_stop(); }
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

} // namespace ninfer
