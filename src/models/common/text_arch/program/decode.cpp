#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/tier0_vocab.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/parameters.h"
#include "models/common/ple.h"
#include "models/common/text_arch/execution/step_gate.h"
#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/program/graph_execution.h"
#include "models/common/text_arch/program/planning/graph_profiles.h"
#include "models/common/text_arch/program/loop_cd_flags.h"
#include "models/common/text_arch/program/speculative/mtp_cost_window.h"
#include "core/nvtx.h"
#include "core/device.h"
#include "ops/common/host/kernel_census.h"
#include "core/transfer.h"
#include "ninfer/ops/prepare_ragged_prefix.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"
#include "models/common/text_arch/execution/tree16_state.h"
#include "models/common/text_arch/execution/tree16_gdn.h"
#include "ops/dflash2/dflash2_tree16.h"
#include "core/controller_mode.h"
#include "ops/loop/loop_adapter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <intrin.h>
#endif

// P4.4g route-residency probe (defined in ops/moe/ggml/ggml_experts.cu): counts per MoE call how many
// routed experts the host tier serves, so the decode warm-up ramp can be attributed to seat-plan
// coverage instead of guessed. Armed with NINFER_HOST_ROUTE_PROBE.
extern "C" void moe_host_route_probe_enable();
extern "C" void moe_host_route_probe_reset(cudaStream_t);
extern "C" void moe_host_route_probe_take(unsigned long long*, unsigned long long*, cudaStream_t);

namespace ninfer::models::text_arch::execution {
namespace {

// Loop adapter (opt-in, T>=2 mechanics experiment): number of extra recurrent passes that run
// inside the SAME whole-token step. Each one writes its own KV table row (text.cpp's
// loop_kv_row_for_pass: pass p -> row p, single active row), so the host-leg graph pre-pin and the
// host-tier window guard below have to count those rows as well; they used to look at the pass-0
// ingress rows only, which left the extra pass reading unpinned blocks on replay. Unloaded adapter,
// runtime bypass (T=1 control-plane switch) -> 0, stock path unchanged. A loaded adapter is a
// base capability; there is no experiment env gate.
std::uint32_t loop_extra_pass_rows() {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || ninfer::loop::loop_adapter_bypass()) { return 0; }
    return adapter.active_passes > 1 ? static_cast<std::uint32_t>(adapter.active_passes - 1) : 0U;
}

auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::CausalAttentionExecutionEnvelope envelope) {
    return [&state, batch_size, envelope] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        text_arch::OrdinaryDecodeState& ordinary = state.frame;
        // port (sm_89): a token's 80-118 ms is 48 ms of layers and about 32 ms that nothing has
        // attributed yet, so the lambda's four phases are timed. `[layer]` already covers the inside of
        // `card.ordinary_decode_batch`'s layer loop; this says how the rest divides.
        const bool phase_timing = std::getenv("NINFER_STAGE_TIMING") != nullptr;
        const auto phase_a      = std::chrono::steady_clock::now();
        // V10-12: direction named at the call site.
        core::copy_bytes(ordinary.ingress.data, &state.host_ingress,
                         sizeof(text_arch::OrdinaryDecodeIngress),
                         core::TransferDirection::HostToDevice, state.execution.device.stream);

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr, state.execution.ple);
        card.set_ple_lane(state.host_ingress.ple_slots[0]);
        // A multi-row step names every row's lane: each row's n-gram history is its own, and the
        // window the PLE stage builds is one column wide across these rows.
        card.set_ple_lanes(std::span<const std::int32_t>(
            state.host_ingress.ple_slots.data(), static_cast<std::size_t>(batch_size)));
        const auto phase_b = std::chrono::steady_clock::now();

        Tensor tokens             = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions    = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions     = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows            = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor state_sources      = ordinary.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = ordinary.state_destination_slots.slice(0, 0, batch_size);
        Tensor hidden             = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits             = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled            = ordinary.sampled_tokens.slice(0, 0, batch_size);
        Tensor loop_cd_flags      = ordinary.loop_cd_flags.slice(0, 0, batch_size);

        card.ordinary_decode_batch(
            tokens,
            std::span<const std::int32_t>(state.host_ingress.tokens.data(),
                                          static_cast<std::size_t>(batch_size)),
            std::span<const std::int32_t>(state.host_ingress.cache_positions.data(),
                                          static_cast<std::size_t>(batch_size)),
            std::span<const std::int32_t>(state.host_ingress.text_kv_table_rows.data(),
                                          static_cast<std::size_t>(batch_size)),
            cache_positions, rope_positions, kv_rows, state_sources, state_destinations, envelope,
            hidden, logits, loop_cd_flag_gating_enabled() ? &loop_cd_flags : nullptr);
        const auto phase_c = std::chrono::steady_clock::now();
        ops::scatter(hidden, state_destinations, state.continuation_hidden_store,
                     state.execution.device.stream,
                     state.continuation_hidden_slot_stride_bytes);
        const auto phase_d = std::chrono::steady_clock::now();
        ops::sample(logits, sampled,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    ordinary.sampling, cache_positions, ops::kSamplePurposeDecode,
                    state.execution.work, state.execution.device.stream);
        const auto phase_e = std::chrono::steady_clock::now();
        core::copy_bytes(&state.host_egress, ordinary.egress.data,
                         sizeof(text_arch::OrdinaryDecodeEgress),
                         core::TransferDirection::DeviceToHost, state.execution.device.stream);
        if (phase_timing) {
            const auto ms = [](auto from, auto to) {
                return std::chrono::duration<double, std::milli>(to - from).count();
            };
            static double sum[5] = {};
            static std::uint64_t rounds = 0;
            sum[0] += ms(phase_a, phase_b); // ingress copy + TextContext
            sum[1] += ms(phase_b, phase_c); // the model: embedding, layers, final norm, head
            sum[2] += ms(phase_c, phase_d); // scatter
            sum[3] += ms(phase_d, phase_e); // sample over the full vocabulary
            sum[4] += ms(phase_e, std::chrono::steady_clock::now()); // egress copy
            if (++rounds % 8 == 0) {
                std::fprintf(stderr,
                             "[phase] prep=%.1f model=%.1f scatter=%.1f sample=%.1f egress=%.1f ms "
                             "per round\n",
                             sum[0] / 8.0, sum[1] / 8.0, sum[2] / 8.0, sum[3] / 8.0, sum[4] / 8.0);
                std::fflush(stderr);
                for (double& v : sum) { v = 0.0; }
            }
        }
    };
}

} // namespace

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    try {
        capture_graph(state, definition, body);
    } catch (const std::exception& error) {
        // Keep the first failure visible: the capture's own cleanup only reports the CUDA error
        // state, which an illegal host-side allocation during recording overwrites.
        std::fprintf(stderr, "[hl-graph] ordinary capture batch=%d failed: %s\n", batch_size,
                     error.what());
        std::fflush(stderr);
        throw;
    }
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable) {
    // port (sm_89): a token's host submit is 82 ms while the layer loop inside it is 48, so the rest
    // has to be attributed before anything else is optimised. The round is built (every op enqueued)
    // and then run; this pair says how much of the submit is the build and how much is the run.
    const bool split_timing = std::getenv("NINFER_STAGE_TIMING") != nullptr;
    const auto build_begin  = std::chrono::steady_clock::now();
    auto body = ordinary_batch_body(state, batch_size, envelope);
    const auto build_end = std::chrono::steady_clock::now();
    run_prepared(state, executable, body);
    if (split_timing) {
        const auto total_end = std::chrono::steady_clock::now();
        static double sum_build = 0.0, sum_run = 0.0;
        static std::uint64_t rounds = 0;
        sum_build += std::chrono::duration<double, std::milli>(build_end - build_begin).count();
        sum_run += std::chrono::duration<double, std::milli>(total_end - build_end).count();
        if (++rounds % 8 == 0) {
            std::fprintf(stderr, "[split] build=%.1f ms run=%.1f ms per round\n", sum_build / 8.0,
                         sum_run / 8.0);
            std::fflush(stderr);
            sum_build = 0.0;
            sum_run   = 0.0;
        }
    }
}

} // namespace ninfer::models::text_arch::execution

namespace ninfer::models::text_arch::detail {

namespace {} // namespace

namespace {
// A captured speculative graph runs host-fed seat doorbells. Keep the GPU upload service active
// for the graph launch and its completion poll so the uploading host thread never submits CUDA API
// calls while WDDM has the graph parked on a doorbell. Stop it before any eager body runs.
struct UploadServerRound {
    bool active = false;
    void start() {
        const cudaError_t status = ninfer_upload_server_begin();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("GPU upload server start failed: ") +
                                     cudaGetErrorString(status));
        }
        active = true;
    }
    void stop() {
        if (!active) { return; }
        active = false;
        const cudaError_t status = ninfer_upload_server_end();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("GPU upload server stop failed: ") +
                                     cudaGetErrorString(status));
        }
    }
    ~UploadServerRound() {
        if (active) { (void)ninfer_upload_server_end(); }
    }
};

// On WDDM the main thread must not block in cudaStreamSynchronize while the captured graph is
// still waiting on the host seat-upload thread. The upload thread's CUDA submissions can block
// until the device makes progress; a blocked main thread cannot retire the submission that keeps
// that queue moving. Poll the stream instead, with a short sleep so the upload thread's calls and
// the WDDM worker are not starved by a tight query loop.
void wait_decode_stream(cudaStream_t stream) {
    unsigned spins = 0;
    for (;;) {
        const cudaError_t status = cudaStreamQuery(stream);
        if (status == cudaSuccess) { return; }
        if (status != cudaErrorNotReady) {
            throw std::runtime_error(std::string("cudaStreamQuery failed: ") +
                                     cudaGetErrorString(status));
        }
        // Strata 0.2.41 (28e603d6e): on Windows a sleep_for(1ms) polls at the ~10-15.6 ms system
        // timer tick, stalling a completed decode graph behind the host seat-upload thread. Spin
        // briefly then yield so the upload/WDDM worker keeps running without an OS timer sleep.
#if defined(_WIN32)
        if (++spins < 4096) {
            _mm_pause();
        } else {
            std::this_thread::yield();
        }
#else
        (void) spins;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }
}

// P4.2d: the captured verify body runs the QSA host-tier "whole visible prefix pinned" branch
// (tier_window_direct is fixed at capture time). Before a verify graph launch, pin the blocks the
// rectangle's rows can read on the host, exactly as the ordinary host-leg decode pre-pin does.
// Returns false when the batch's total visible prefix does not fit the mapped window: the caller
// then runs this round eagerly (qsa_layer takes its demand branch there).
// Loop adapter (T>=2): every recurrent pass p owns a KV table row derived from the base row
// (row + p * max_concurrency, see text.cpp loop_prepare_pass_bindings). The verify graph runs
// all passes, so their rows' visible prefixes are part of the pin plan and the window guard.
template <class StreamRuntime>
bool pre_pin_qsa_verify(StreamRuntime* runtime, const std::int32_t* table_rows,
                        const std::int32_t* first_positions, const std::int32_t* last_positions,
                        std::size_t rows,
                        cudaStream_t stream) {
    if (runtime == nullptr || !runtime->enabled()) { return true; }
    std::vector<std::pair<std::int32_t, std::uint64_t>> plan;
    for (std::size_t row = 0; row < rows; ++row) {
        if (last_positions[row] < 0 || table_rows[row] < 0) { continue; }
        const std::uint64_t visible_blocks =
            (static_cast<std::uint64_t>(last_positions[row]) + 1ULL + 3ULL) / 4ULL;
        bool merged = false;
        for (auto& entry : plan) {
            if (entry.first == table_rows[row]) {
                entry.second = std::max(entry.second, visible_blocks);
                merged = true;
                break;
            }
        }
        if (!merged) { plan.emplace_back(table_rows[row], visible_blocks); }
    }
    if (plan.empty()) { return true; }
    if (const std::uint32_t loop_extra = execution::loop_extra_pass_rows(); loop_extra > 0) {
        const auto& loop_now = ninfer::loop::loop_adapter();
        const std::uint64_t loop_passes =
            static_cast<std::uint64_t>(std::max(1, loop_now.num_passes));
        const std::uint64_t table_rows_total = runtime->table_rows();
        if (table_rows_total == 0 || table_rows_total % loop_passes != 0) {
            throw std::logic_error("loop: QSA table row count is not a multiple of the pass count");
        }
        const auto max_concurrency = static_cast<std::int32_t>(table_rows_total / loop_passes);
        const std::size_t base_plan = plan.size();
        for (std::size_t index = 0; index < base_plan; ++index) {
            for (std::uint32_t pass = 1; pass <= loop_extra; ++pass) {
                const std::int32_t pass_row =
                    plan[index].first + static_cast<std::int32_t>(pass) * max_concurrency;
                const std::uint64_t visible_blocks = plan[index].second;
                bool pass_merged = false;
                for (std::size_t other = base_plan; other < plan.size(); ++other) {
                    if (plan[other].first == pass_row) {
                        plan[other].second = std::max(plan[other].second, visible_blocks);
                        pass_merged = true;
                        break;
                    }
                }
                if (!pass_merged) { plan.emplace_back(pass_row, visible_blocks); }
            }
        }
    }
    std::uint64_t total_blocks = 0;
    for (const auto& entry : plan) { total_blocks += entry.second; }
    std::uint64_t window_blocks = 0;
    for (std::uint32_t index = 0; index < runtime->layers(); ++index) {
        auto& layer = runtime->layer(index);
        if (!layer.tiered()) { continue; }
        window_blocks = window_blocks == 0
                            ? layer.host_tier->window_blocks()
                            : std::min(window_blocks, layer.host_tier->window_blocks());
    }
    if (window_blocks != 0 && total_blocks > window_blocks) { return false; }
    const std::uint64_t per_row = static_cast<std::uint64_t>(runtime->blocks_per_row());
    std::vector<std::uint64_t> pins;
    for (std::uint32_t index = 0; index < runtime->layers(); ++index) {
        auto& layer = runtime->layer(index);
        if (!layer.tiered()) { continue; }
        pins.clear();
        for (const auto& entry : plan) {
            for (std::uint64_t block = 0; block < entry.second; ++block) {
                pins.push_back(static_cast<std::uint64_t>(entry.first) * per_row + block);
            }
        }
        if (!pins.empty()) { layer.host_tier->pin_blocks(pins.data(), pins.size(), stream); }
    }
    // Captured verify replay writes each row's rectangle (first_position..last_position) through
    // the mapped window; the captured body does not run qsa_layer's host mark_dirty_global.
    // Mark the written block range dirty so the next demand-path eviction flushes it instead of
    // dropping the verify KV. Positions are clamped to the row's block capacity; ids outside the
    // tier are ignored by mark_dirty_global. A loop T>=2 verify graph also runs the pass rows
    // (table_row + pass * max_concurrency), mirroring the pin plan built above.
    const std::uint64_t table_rows_total = runtime->table_rows();
    const std::int64_t blocks_per_row = runtime->blocks_per_row();
    if (blocks_per_row > 0) {
        const std::int64_t max_position = blocks_per_row * 4;
        const std::uint32_t loop_extra_rows = execution::loop_extra_pass_rows();
        const std::uint64_t loop_passes_now =
            loop_extra_rows > 0
                ? static_cast<std::uint64_t>(
                      std::max(1, ninfer::loop::loop_adapter().num_passes))
                : 1ULL;
        const std::uint64_t pass_stride =
            loop_passes_now > 0 ? table_rows_total / loop_passes_now : table_rows_total;
        for (std::size_t row = 0; row < rows; ++row) {
            if (table_rows[row] < 0 || last_positions[row] < 0) { continue; }
            const std::uint64_t base_tr = static_cast<std::uint64_t>(table_rows[row]);
            if (base_tr >= table_rows_total) { continue; }
            const std::int64_t first = std::max<std::int64_t>(0, first_positions[row]);
            const std::int64_t last =
                std::min<std::int64_t>(std::max<std::int64_t>(first, last_positions[row]),
                                       max_position - 1);
            for (std::uint32_t pass = 0; pass <= loop_extra_rows; ++pass) {
                const std::uint64_t tr =
                    base_tr + static_cast<std::uint64_t>(pass) * pass_stride;
                if (tr >= table_rows_total) { continue; }
                for (std::int64_t p = first; p <= last; ++p) {
                    const std::uint64_t block =
                        tr * static_cast<std::uint64_t>(blocks_per_row) +
                        static_cast<std::uint64_t>(p) / 4ULL;
                    for (std::uint32_t index = 0; index < runtime->layers(); ++index) {
                        auto& layer = runtime->layer(index);
                        if (layer.tiered()) { layer.host_tier->mark_dirty_global(block); }
                    }
                }
            }
        }
    }
    return true;
}

// NINFER_MTP_SPEC_COST=1: Strata's cost-aware MTP window (STRATA_SPEC_COST=1, DraftPolicy's
// keep_draft/cost_ms/observe, speculative/mtp_cost_window.h) chooses between the planned wide and
// low frames. Read once; off leaves the prototype adaptive policy and the fixed wide window
// bit-identical.
bool mtp_spec_cost_enabled() {
    static const bool enabled = mtp_spec_cost_env_enabled();
    return enabled;
}

// NINFER_MTP_SPEC_COST_PROBS=1 / NINFER_MTP_SPEC_COST_PERSIST=1: V2 switches, only effective
// together with NINFER_MTP_SPEC_COST=1. Read once; unset keeps the V1 cost-aware path
// bit-identical (no egress copy, per-request policy reset).
bool mtp_spec_cost_probs_enabled() {
    static const bool enabled = mtp_spec_cost_enabled() && mtp_spec_cost_probs_env_enabled();
    return enabled;
}

bool mtp_spec_cost_persist_enabled() {
    static const bool enabled = mtp_spec_cost_enabled() && mtp_spec_cost_persist_env_enabled();
    return enabled;
}

// P0 adaptive MTP window: keep both frames resident and periodically compare expected licensed
// tokens per second. The first few rounds on each window are an exploration phase; afterwards the
// policy uses a 5% hysteresis and re-probes the non-selected window every 32 decisions so a change
// in the acceptance distribution (for example a much longer context) can still be tracked.
// `lane_policy` (NINFER_MTP_SPEC_COST_PERSIST=1) selects a Program-lifetime per-lane policy whose
// tables survive request boundaries; null keeps the per-request RequestControl policy of V1.
void mtp_adaptive_init(RequestControl& request, std::uint32_t wide, std::uint32_t low,
                       MtpCostWindowPolicy* lane_policy = nullptr) {
    if (low == 0) {
        request.mtp_adaptive_window = 0;
        return;
    }
    if (execution::loop_extra_pass_rows() > 0 &&
        std::getenv("NINFER_MTP_ADAPTIVE_LOOP") == nullptr) {
        // T>=2 loop replay is not width-invariant: a different draft window changes
        // the greedy trajectory (draft4/7/8 already diverge in the engine). Keep the
        // exact fixed-wide output for loop requests unless explicitly opted in.
        request.mtp_adaptive_window = 0;
        return;
    }
    const bool low_only = std::getenv("NINFER_MTP_ADAPTIVE_LOW_ONLY") != nullptr;
    request.mtp_adaptive_window       = low_only ? low : wide;
    request.mtp_window_rounds.assign(wide, 0);
    request.mtp_window_accepted.assign(wide, 0);
    request.mtp_window_wide_seconds    = 0.0;
    request.mtp_window_low_seconds     = 0.0;
    request.mtp_window_wide_rounds     = 0;
    request.mtp_window_low_rounds      = 0;
    request.mtp_adaptive_decisions     = 0;
    if (mtp_spec_cost_enabled()) {
        // Rows 1..wide+1: the widest planned frame is `wide` drafts plus the anchor. Strata calls
        // policy.set_robust(spec_cost) so a width's first round does not price it out and row
        // costs switch by context length. Persistent mode initialises the lane's tables on first
        // use only (robust() is the initialised mark and is never cleared afterwards); the
        // default path resets per request exactly as V1.
        MtpCostWindowPolicy& spec_cost =
            lane_policy != nullptr ? *lane_policy : request.mtp_spec_cost;
        if (lane_policy == nullptr || !spec_cost.robust()) {
            spec_cost.reset(static_cast<int>(wide) + 1);
            spec_cost.set_robust(true);
        }
    }
}

double mtp_adaptive_expected_tokens(const RequestControl& request, std::uint32_t window) {
    double expected = 1.0;
    for (std::uint32_t j = 0; j < window && j < request.mtp_window_rounds.size(); ++j) {
        const std::uint64_t rounds = request.mtp_window_rounds[j];
        if (rounds != 0) {
            const std::uint64_t accepted =
                std::min(request.mtp_window_accepted[j], rounds);
            expected += static_cast<double>(accepted) / static_cast<double>(rounds);
        } else {
            // Conservative prior for a position that has not been offered yet.
            expected += 0.5;
        }
    }
    return expected;
}

void mtp_adaptive_observe(RequestControl& request, std::uint32_t lane,
                          MtpCostWindowPolicy& spec_cost, std::uint32_t wide,
                          std::uint32_t low, std::uint32_t chosen, double seconds,
                          std::uint32_t offered, std::uint32_t accepted_count,
                          long long round_context_position, const float* draft_probs,
                          int draft_prob_count) {
    if (low == 0) { return; }
    if (execution::loop_extra_pass_rows() > 0 &&
        std::getenv("NINFER_MTP_ADAPTIVE_LOOP") == nullptr) {
        request.mtp_adaptive_window = 0;
        return;
    }
    if (request.mtp_window_rounds.size() != wide ||
        request.mtp_window_accepted.size() != wide) {
        mtp_adaptive_init(request, wide, low,
                          mtp_spec_cost_persist_enabled() ? &spec_cost : nullptr);
    }
    offered       = std::min(offered, wide);
    accepted_count = std::min(accepted_count, offered);
    for (std::uint32_t j = 0; j < offered; ++j) {
        ++request.mtp_window_rounds[j];
        if (j < accepted_count) { ++request.mtp_window_accepted[j]; }
    }
    if (chosen == low) {
        if (request.mtp_window_low_rounds != 0) {
            request.mtp_window_low_seconds =
                0.8 * request.mtp_window_low_seconds + 0.2 * seconds;
        } else {
            request.mtp_window_low_seconds = seconds;
        }
        ++request.mtp_window_low_rounds;
    } else {
        if (request.mtp_window_wide_rounds != 0) {
            request.mtp_window_wide_seconds =
                0.8 * request.mtp_window_wide_seconds + 0.2 * seconds;
        } else {
            request.mtp_window_wide_seconds = seconds;
        }
        ++request.mtp_window_wide_rounds;
    }
    ++request.mtp_adaptive_decisions;

    // NINFER_MTP_SPEC_COST=1 (Strata STRATA_SPEC_COST): the cost-aware rule replaces the prototype
    // two-width comparison below. The per-position counters above stay updated for diagnostics and
    // are mirrored into the policy; the round time is the same measured `seconds`. The cost sample
    // belongs to the frame that ran (rows = frame drafts + 1), and `round_context_position` is the
    // round's context position (Strata set_context before its round's observe).
    if (mtp_spec_cost_enabled()) {
        spec_cost.set_context(round_context_position);
        // draft_probs (NINFER_MTP_SPEC_COST_PROBS=1): this round's top-1 proposal probability per
        // draft step; null keeps the V1 per-position acceptance rule.
        spec_cost.observe_round(static_cast<int>(offered), static_cast<int>(accepted_count),
                                static_cast<int>(chosen) + 1, seconds * 1000.0, draft_probs,
                                draft_prob_count);
        const int rows_wide     = static_cast<int>(wide) + 1;
        const int rows_low      = static_cast<int>(low) + 1;
        const int candidates[2] = {rows_low, rows_wide};
        const int rows          = spec_cost.choose_rows(candidates, 2);
        std::uint32_t next      = rows == rows_low ? low : wide;
        if (std::getenv("NINFER_MTP_ADAPTIVE_LOW_ONLY") != nullptr) { next = low; }
        request.mtp_adaptive_window = next;
        if (std::getenv("NINFER_MTP_SPEC_COST_LOG") != nullptr) {
            std::fprintf(stderr,
                         "[draft-cost] lane=%u chosen=%u next=%u offered=%u accepted=%u bucket=%d "
                         "low=%.3fms/%.1f wide=%.3fms/%.1f e_low=%.3f e_wide=%.3f pcount=%d\n",
                         lane, chosen, next, offered, accepted_count, spec_cost.context_bucket(),
                         spec_cost.cost_ms(rows_low), spec_cost.cost_samples(rows_low),
                         spec_cost.cost_ms(rows_wide), spec_cost.cost_samples(rows_wide),
                         spec_cost.expected_tokens(rows_low), spec_cost.expected_tokens(rows_wide),
                         spec_cost.probability_count());
            std::fflush(stderr);
        }
        return;
    }

    const bool enough_wide = request.mtp_window_wide_rounds >= 4;
    const bool enough_low  = request.mtp_window_low_rounds >= 4;
    if (!enough_wide || !enough_low) {
        request.mtp_adaptive_window = enough_wide ? low : wide;
    } else {
        const double expected_wide = mtp_adaptive_expected_tokens(request, wide);
        const double expected_low  = mtp_adaptive_expected_tokens(request, low);
        const double score_wide    = expected_wide /
                                  std::max(request.mtp_window_wide_seconds, 1.0e-9);
        const double score_low = expected_low /
                                 std::max(request.mtp_window_low_seconds, 1.0e-9);
        std::uint32_t next = chosen;
        if (score_low > score_wide * 1.05) {
            next = low;
        } else if (score_wide > score_low * 1.05) {
            next = wide;
        }
        if (request.mtp_adaptive_decisions % 32 == 0) {
            next = chosen == wide ? low : wide;
        }
        if (std::getenv("NINFER_MTP_ADAPTIVE_LOW_ONLY") != nullptr) { next = low; }
        request.mtp_adaptive_window = next;
    }
    if (std::getenv("NINFER_MTP_ADAPTIVE_LOW_ONLY") != nullptr) {
        request.mtp_adaptive_window = low;
    }
    if (std::getenv("NINFER_MTP_ADAPTIVE_LOG") != nullptr) {
        std::fprintf(stderr,
                     "[draft-adaptive] lane=%u chosen=%u next=%u offered=%u accepted=%u "
                     "wide=%.4fs/%u low=%.4fs/%u expected_wide=%.3f expected_low=%.3f\n",
                     lane, chosen, request.mtp_adaptive_window, offered, accepted_count,
                     request.mtp_window_wide_seconds, request.mtp_window_wide_rounds,
                     request.mtp_window_low_seconds, request.mtp_window_low_rounds,
                     mtp_adaptive_expected_tokens(request, wide),
                     mtp_adaptive_expected_tokens(request, low));
        std::fflush(stderr);
    }
}
} // namespace

void ProgramImpl::install_sampling(SequenceState& sequence, RequestControl& request,
                                   const ops::SamplingConfig& config) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
    request.sampling_host     = config;
    request.speculative_stats = SpeculativeStats{
        .backend               = speculative_backend,
        .enabled               = speculative_backend != SpeculativeBackend::None,
        .draft_window          = draft_window,
        .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0),
    };
    MtpCostWindowPolicy* const lane_policy =
        mtp_spec_cost_persist_enabled() && sequence.lane < mtp_spec_cost_lanes.size()
            ? &mtp_spec_cost_lanes[sequence.lane]
            : nullptr;
    mtp_adaptive_init(request, draft_window, adaptive_draft_window, lane_policy);
    request.mtp_tier0_hold = 0;
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F;
    if (penalties) { CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream)); }
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    core::copy_bytes(config_lane.data, &request.sampling_host, sizeof(request.sampling_host),
                     core::TransferDirection::HostToDevice, device.stream);
}

void ProgramImpl::copy_tail(SequenceState& sequence, const Tensor& source) {
    // The tail is the lane's continuation frame, whose width the state image fixes (the model's
    // hidden size, or its four-stream residual width); the source has to be that same frame.
    if (source.dtype != DType::BF16 || source.ne[0] != sequence.tail_hidden.ne[0] ||
        source.ne[1] != 1) {
        throw std::logic_error("target tail hidden has an invalid shape");
    }
    core::copy_bytes(sequence.tail_hidden.data, source.data, sequence.tail_hidden.bytes(),
                     core::TransferDirection::DeviceToDevice, device.stream);
    sequence.tail_hidden_valid = true;
}

void ProgramImpl::copy_round_token() {
    core::copy_bytes(host_tokens, io.token.data, sizeof(TokenId),
                     core::TransferDirection::DeviceToHost, device.stream);
}

void ProgramImpl::mark_workspace_usage(std::size_t phase_bytes) noexcept {
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

void ProgramImpl::enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                                std::span<const std::uint32_t> starts,
                                                std::span<const std::uint32_t> counts) {
    if (!is_masked_draft_backend(speculative_backend) || !dflash || !io.dflash_decode ||
        lanes.empty() || lanes.size() > max_concurrency || starts.size() != lanes.size() ||
        counts.size() != lanes.size()) {
        throw std::logic_error("DFlash context append has invalid membership");
    }

    std::uint32_t minimum_count = draft_window + 1U;
    std::uint32_t maximum_count = 0;
    *dflash_host_ingress        = {};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || counts[row] == 0 || counts[row] > draft_window + 1U ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("DFlash context append contains an invalid row");
        }
        SequenceState& sequence   = active_sequence(lane);
        const std::uint32_t start = starts[row];
        const std::uint64_t end64 = static_cast<std::uint64_t>(start) + counts[row];
        const std::uint32_t end   = static_cast<std::uint32_t>(end64);
        if (!sequence.kv || text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            end64 > capacity) {
            throw std::logic_error("DFlash context append is outside retained target storage");
        }
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(start, "DFlash append context frontier");
        dflash_host_ingress->execution_frontiers[row] =
            checked_i32(end, "DFlash append target frontier");
        dflash_host_ingress->dflash_kv_table_rows[row] =
            sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
        dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(lane);
        const StateImageSelectors selectors               = state_selectors(sequence);
        dflash_host_ingress->state_source_slots[row]      = selectors.source;
        dflash_host_ingress->state_destination_slots[row] = selectors.destination;
        dflash_host_ingress->ple_slots[row]               = static_cast<std::int32_t>(lane);
        // Context append writes only the draft caches. Target execution owns Main KV
        // coverage, including any uncommitted suffix that survives until the round is settled.
        // DFlash2 has only fixed cyclic state; DFlash also grows its Full backend KV here.
        if (sequence.kv->backend) {
            backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend, end,
                                                          device.stream);
            // This site maps the backend KV directly; window it here too so the DFlash context
            // append follows the same eviction policy as the pooled rounds.
            if (PagedKVCache* cache = backend_kv_cache(); cache != nullptr) {
                apply_kv_eviction_window(*backend_kv_addresses, *cache, *sequence.kv->backend);
            }
        }
        minimum_count = std::min(minimum_count, counts[row]);
        maximum_count = std::max(maximum_count, counts[row]);
    }

    text_arch::DFlashDecodeState& frame = *io.dflash_decode;
    core::copy_bytes(frame.ingress.data, dflash_host_ingress,
                     sizeof(text_arch::DFlashDecodeIngress),
                     core::TransferDirection::HostToDevice, device.stream);
    const auto batch                = static_cast<std::int32_t>(lanes.size());
    Tensor active_lane_tensor       = frame.active_lanes.slice(0, 0, batch);
    Tensor state_destination_tensor = frame.state_destination_slots.slice(0, 0, batch);
    Tensor device_starts            = frame.context_frontiers.slice(0, 0, batch);
    Tensor device_ends              = frame.execution_frontiers.slice(0, 0, batch);
    Tensor table_rows               = frame.dflash_kv_table_rows.slice(0, 0, batch);
    Tensor positions                = frame.append_positions.slice(1, 0, batch);
    Tensor device_counts            = frame.append_counts.slice(0, 0, batch);

    work.reset();
    // The tap rows' width: the bound draft projection's K for the parameter-based drafter, the
    // pack's own tap count x hidden when the artifact carries the DF2P pack (no draft parameters).
    const std::int32_t feature_width = [&]() -> std::int32_t {
        const auto& config = parameters.model.config();
        if (config.draft && config.draft->pack_native) {
            return static_cast<std::int32_t>(config.draft->target_layer_ids.size()) *
                   static_cast<std::int32_t>(dimension(config.text.hidden_size));
        }
        return dimension(parameters.draft->feature_projection.weight.k);
    }();
    Tensor features = work.alloc(DType::BF16, {feature_width,
                                               static_cast<std::int32_t>(draft_window + 1U),
                                               batch});
    ops::prepare_ragged_prefix(dflash->pending_features, active_lane_tensor, device_starts,
                               device_ends, features, positions, device_counts, device.stream);

    execution::DFlashAppendContext state{{device, parameters, work, state_images->linear(),
                                          replay_records ? &*replay_records : nullptr, io,
                                          prefill_hidden, prefill_chunk, proposal_head,
                                          ple.get(), draft_conf},
                                         *dflash};
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        state.lanes[i] = static_cast<std::int32_t>(lanes[i]);
    }
    mark_workspace_usage(workspace_plan.dflash_context);
    execution::dflash_append_context(state, features, positions, device_counts,
                                     state_destination_tensor, table_rows,
                                     {minimum_count, maximum_count});
}

void ProgramImpl::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= dimension(parameters.model.resources().public_token_count)) {
            throw std::runtime_error("target returned a token outside the public token domain");
        }
    }
}

// P4.3'': the graph boundary is where Strata's `ple_stage_token` sits. A captured ordinary round
// cannot begin a PLE window (that is Host work), so the engine opens it here, waits for its
// preparation to finish, and only then records/launches the body. The body reads the window.
void ProgramImpl::stage_ordinary_ple_window(std::span<const std::uint32_t> lanes) {
    if (ple == nullptr || !ple->present()) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(lanes.size());
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::logic_error("ordinary decode batch state is incomplete");
    }
    std::array<std::int32_t, kMaximumConcurrency> ids{};
    std::array<std::int32_t, kMaximumConcurrency> slots{};
    std::array<std::uint32_t, kMaximumConcurrency> live{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        ids[row]   = ordinary_host_ingress->tokens[row];
        slots[row] = static_cast<std::int32_t>(active_sequence(lanes[row]).lane);
        live[row]  = 1;
    }
    const ple::PleStepWindow window{
        .ids           = std::span<const std::int32_t>(ids.data(), batch),
        .slots         = std::span<const std::int32_t>(slots.data(), batch),
        .valid_columns = std::span<const std::uint32_t>(live.data(), batch),
        .tokens        = 1};
    ple->stage().begin(window, device.execution_view(), /*defer_ready=*/true);
    ple->stage().await_ready(device.execution_view());
    // The captured body carries the PLE block, whose `window_open()` check is the Program's
    // pass-level marker: the pass that would normally set it is Host code and does not replay.
    // Stage the marker with the window, and let the release below close it (that close is also
    // where the Host hash tail advances by the round's own columns, exactly as an eager pass).
    ple->window_opened(1, /*deferred=*/false);
}

void ProgramImpl::release_ordinary_ple_window() {
    if (ple == nullptr || !ple->present()) { return; }
    ple->close_window(device.execution_view());
}

runtime::BatchedGeneratedRound ProgramImpl::decode_ordinary_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    // appendix FS: the ordinary round also serves a draft backend whose positions have left the
    // draft's trained range (decode_raw routes those batches here), so only refuse when the engine
    // as a whole was planned around the draft.
    if (speculative_backend != SpeculativeBackend::None &&
        !draft_needs_ordinary_fallback(parameters, capacity)) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("ordinary batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("ordinary batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto start = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* executable = nullptr;
        static const bool o1_graph = [] {
            return std::getenv("NINFER_O1_GRAPH") != nullptr &&
                   std::getenv("NINFER_O1_SKIP") != nullptr;
        }();
        // Windows std::getenv walks the environment block (~4us here): every diagnostic switch
        // read on the per-token path is resolved once, not once per token.
        static const bool o1_debug_on     = std::getenv("NINFER_O1_DEBUG") != nullptr;
        static const bool o1_slots_on     = std::getenv("NINFER_O1_SLOTS") != nullptr;
        static const bool o1_index_state_on = std::getenv("NINFER_O1_INDEX_STATE") != nullptr;
        static const bool o1_kv_meta_on   = std::getenv("NINFER_O1_KV_META") != nullptr;
        static const bool o1_qsa_full_on  = std::getenv("NINFER_O1_QSA_FULL_STATE") != nullptr;
        static const bool graph_expert_timing_on =
            std::getenv("NINFER_EXPERT_TIMING") != nullptr;
        static const bool pool_admit_check_on =
            std::getenv("NINFER_POOL_ADMIT_CHECK") != nullptr;
        static const bool pool_mask_readback_on =
            std::getenv("NINFER_POOL_MASK_READBACK") != nullptr;
        static const bool state_dump_on = std::getenv("NINFER_STATE_DUMP") != nullptr;
        // P4.2c: NINFER_HOST_LEG_GRAPH whole-token capture of the resident host-leg decode body.
        // The captured body still needs the host work a replay cannot do: the QSA block pinning
        // below and the permanent partition re-arm before the launch. Both stay outside the graph.
        static const bool host_leg_graph_launch = [] {
            const char* value = std::getenv("NINFER_HOST_LEG_GRAPH");
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        }();
        // Captured-doorbell mode: the graph body itself serves route misses through the mapped
        // doorbell (see split_moe_ffn), so the whole-token replay machinery of O1 is not used.
        const bool graph_doorbell_on = [] {
            return graph_feature_enabled("NINFER_CPU_DOORBELL") &&
                   graph_feature_enabled("NINFER_CPU_DOORBELL_GRAPH");
        }();
        // The exact frontier for this step. A captured graph replays under the profile's whole
        // frontier range (envelope below), but a dirty replay is an ordinary eager round and must
        // use the same exact envelope the baseline eager round uses: the sparse-GQA kernel family is
        // selected from the envelope, so the wider profile range would compute a different round.
        const ops::CausalAttentionExecutionEnvelope exact_envelope{maximum_frontier + 1,
                                                                   maximum_frontier + 1};
        ops::CausalAttentionExecutionEnvelope envelope = exact_envelope;
        // O1 captures only the single-lane family; a wider batch has no captured profile and runs
        // the eager body. select() would throw on missing coverage, so ask first.
        bool graph_executable =
            use_cuda_graph && !decode_graphs_released &&
            ordinary_graphs.covers(static_cast<std::uint32_t>(lanes.size()), maximum_frontier);
        // A loaded LOOP adapter captures the schedule currently installed: T>=2 captures the
        // looped schedule and T=1 bypass captures the stock single-pass schedule (graphs.cpp).
        // The engine releases and recaptures the family on a depth/bypass change, so a captured
        // graph may be replayed for either effective schedule; never force bypass to eager here.
        // A prefill chunk republished the split masks for its dynamic window set. The first decode
        // step after it runs the eager body once: ensure_split() rebuilds the static decode
        // partition that the captured graph's mask reads.
        if (graph_executable && graph_doorbell_on && execution::o1_take_prefill_rearm()) {
            graph_executable = false;
        }
        // Diagnostic: force the eager body on selected decode step numbers (1-based, the numbering
        // of [o1s]): NINFER_GD_EAGER_STEPS=5,6,7,8. Tells "the graph step itself computes a
        // different value" from "state drifted on earlier graph steps".
        static const char* const gd_eager_steps = std::getenv("NINFER_GD_EAGER_STEPS");
        static std::uint64_t gd_step_number = 0;
        if (graph_executable && graph_doorbell_on && gd_eager_steps != nullptr) {
            ++gd_step_number;
            bool listed = false;
            for (const char* p = gd_eager_steps; *p != '\0';) {
                char* end = nullptr;
                const long value = std::strtol(p, &end, 10);
                if (end == p) { break; }
                if (value == static_cast<long>(gd_step_number)) { listed = true; }
                p = end;
                while (*p == ',' || *p == ' ') { ++p; }
            }
            if (listed) { graph_executable = false; }
        }
        // QSA host-tier captured-step guard: a replayed host-leg step runs the captured
        // "whole visible prefix pinned" (tier_window_direct) branch, so every row's visible prefix
        // has to fit the mapped window at once. pin_blocks() can only evict slots that are not part
        // of the incoming batch; when the batch's total exceeds the window it throws ("unable to
        // reserve pin batch slots") or, worse, the captured kernel reads unmapped blocks. Measure
        // the same set the pre-pin below builds (ceil((position+1)/4) blocks per live row) and run
        // this one step eagerly when it does not fit: qsa_layer then takes the demand branch (pin
        // only the blocks this step writes, upload the resolver's misses). The graph resumes on
        // the next step whose prefix fits. The default window is 32768 blocks/layer (~16k
        // tokens/lane for 8 rows); this is what keeps a deep C=8 batch servable without the
        // ~11.4 GiB pinned full window.
        if (graph_executable && host_leg_graph_launch) {
            auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
            if (stream_runtime != nullptr && stream_runtime->enabled()) {
                // Loop adapter (T>=2): a lane's step owns T KV table rows (pass 0 plus one per extra
                // recurrent pass), each with the same visible prefix. The captured tier-window
                // branch reads all T rows, so the guard prices them as T rows per active lane and
                // the pre-pin below pins them. Without the adapter loaded these are exactly the
                // old rows.
                const std::uint32_t loop_passes = 1U + execution::loop_extra_pass_rows();
                std::uint64_t visible_blocks = 0;
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const std::uint32_t frontier = active_sequence(lanes[row]).execution_frontier;
                    visible_blocks += (static_cast<std::uint64_t>(frontier) + 4ULL) / 4ULL;
                }
                visible_blocks *= loop_passes;
                std::uint64_t window_blocks = 0;
                for (std::uint32_t index = 0; index < stream_runtime->layers(); ++index) {
                    auto& layer = stream_runtime->layer(index);
                    if (!layer.tiered()) { continue; }
                    window_blocks =
                        window_blocks == 0
                            ? layer.host_tier->window_blocks()
                            : std::min(window_blocks, layer.host_tier->window_blocks());
                }
                if (window_blocks != 0 && visible_blocks > window_blocks) {
                    graph_executable = false;
                    static bool reported = false;
                    if (!reported) {
                        reported = true;
                        std::fprintf(stderr,
                                     "[hl-graph] host-tier window: %llu visible blocks across %zu "
                                     "row(s) exceed the pinned window %llu; this decode step runs "
                                     "eagerly (demand paging) instead of replaying the captured "
                                     "tier-window branch\n",
                                     static_cast<unsigned long long>(visible_blocks),
                                     lanes.size() * loop_passes,
                                     static_cast<unsigned long long>(window_blocks));
                        std::fflush(stderr);
                    }
                }
            }
        }
        if (graph_executable) {
            // Q30: whether whole-layer capture is actually in force, as opposed to a planner flag
            // that a memory curve quietly turned off. One line, once - the alternative is inferring
            // it from a throughput number, which is exactly how "the graph is on" survived several
            // reports without being true.
            if (graph_expert_timing_on) {
                static bool announced = false;
                if (!announced) {
                    announced = true;
                    std::fprintf(stderr,
                                 "[graph] ordinary decode captures whole layers, lanes=%zu\n",
                                 lanes.size());
                    std::fflush(stderr);
                }
            }
            DecodeGraphProfile& profile =
                ordinary_graphs.select(static_cast<std::uint32_t>(lanes.size()), maximum_frontier);
            // Capture the O1 skip path: the host fetch and its cudaStreamSynchronize must not be
            // inside the captured body. At runtime a dirty verdict restores the saved state and
            // replays through the eager path below.
            if (o1_graph && lanes.size() == 1 && !graph_doorbell_on) {
                execution::o1_arm_skip(true);
            }
            executable = &ordinary_graphs.install(profile);
            envelope   = {profile.min_execution_frontier + 1, profile.max_execution_frontier + 1};
            // Replay-side twin of graphs.cpp's "[graph] capture schedule" line: record which
            // captured schedule is actually launched whenever it changes. A T=1 bypass replay and
            // a T>=2 replay must come from different capture generations (the engine releases and
            // recaptures on every depth/bypass change); this is the direct evidence that a
            // bypassed request is answered by the captured stock single-pass body.
            static const bool replay_schedule_trace =
                std::getenv("NINFER_GRAPH_TRACE") != nullptr;
            if (replay_schedule_trace) {
                const auto& replay_loop = ninfer::loop::loop_adapter();
                const bool replay_loaded = replay_loop.loaded();
                const bool replay_bypass =
                    replay_loaded && ninfer::loop::loop_adapter_bypass();
                const int replay_T =
                    replay_loaded && !replay_bypass ? std::max(1, replay_loop.active_passes) : 1;
                const int replay_schedule = !replay_loaded ? 0 : (replay_bypass ? 1 : 1 + replay_T);
                static int told_schedule = -1;
                if (replay_schedule != told_schedule) {
                    told_schedule = replay_schedule;
                    std::fprintf(stderr,
                                 "[graph] ordinary replay schedule: loop_loaded=%d bypass=%d T=%d "
                                 "lanes=%zu frontier=%u\n",
                                 replay_loaded ? 1 : 0, replay_bypass ? 1 : 0, replay_T, lanes.size(),
                                 maximum_frontier);
                    std::fflush(stderr);
                }
            }
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "ordinary batch RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors                 = state_selectors(sequence);
            ordinary_host_ingress->state_source_slots[row]      = selectors.source;
            ordinary_host_ingress->state_destination_slots[row] = selectors.destination;
            ordinary_host_ingress->ple_slots[row] =
                static_cast<std::int32_t>(sequence.lane);
            // port (sm_89): whether an ordinary step already runs with the two state slots apart
            // decides how O1's replay is built: apart means "discard the step" is free, in place
            // means it has to put 61.4 MiB back first.
            if (o1_slots_on) {
                static std::uint64_t shown = 0;
                if (shown++ < 8) {
                    std::fprintf(stderr, "[o1c] ordinary step row=%zu read=%d write=%d fork=%d\n", row,
                                 selectors.source, selectors.destination,
                                 static_cast<int>(sequence.state.fork_pending));
                    // Whether a snapshot needs a NEW slot or can use one the store already holds
                    // idle: with one sequence and two device slots, one of them is free.
                    std::fprintf(stderr, "[o1c] device slots occupied=%u capacity=%u free=%u\n",
                                 state_store->device_occupied(), state_store->device_capacity(),
                                 state_store->device_capacity() - state_store->device_occupied());
                    std::fflush(stderr);
                }
            }
            ordinary_host_ingress->sampling[row]                = request.sampling_host;
            ordinary_host_ingress->sampling[row].mask           = fill_grammar_mask(masks, row, {});
            ordinary_host_ingress->loop_cd_flags[row] =
                execution::loop_cd_flag_gating_enabled() &&
                        execution::loop_cd_sticky_seen(sequence.ledger.data(), sequence.ledger.size())
                    ? 1.0F
                    : 0.0F;
            ensure_sequence_kv_mapped(sequence, frontier + 1, 0);
        }
        // Q67/S1 batch container, first measurement: what a batch's rows actually are. The prefill
        // batch has to write several prompts' KV into these rows inside one pass, so the geometry it
        // must respect is (rows in this round, each row's address row, its page count, its frontier).
        // Printed every 64 rounds, not per round: the point is the shape of the container, not a
        // trace.
        static const bool batch_report = std::getenv("NINFER_BATCH_REPORT") != nullptr;
        if (batch_report) {
            static std::uint64_t reported = 0;
            static std::uint64_t multi    = 0;
            ++reported;
            if (lanes.size() > 1) { ++multi; }
            if (reported <= 3 || (lanes.size() > 1 && multi <= 4) || reported % 64 == 0) {
                std::fprintf(stderr, "[batch] rows=%zu frontier_max=%u", lanes.size(),
                             maximum_frontier);
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const SequenceState& sequence = active_sequence(lanes[row]);
                    std::fprintf(stderr, " %u:row%d/pages%u/frontier%u",
                                 static_cast<unsigned>(lanes[row]),
                                 text_kv_addresses->bound_row(sequence.kv->text),
                                 text_kv_addresses->page_count(sequence.kv->text),
                                 sequence.execution_frontier);
                }
                std::fprintf(stderr, "\n");
                std::fflush(stderr);
            }
        }

        execution::OrdinaryBatchContext schedule_state{
            {device, parameters, work, state_images->linear(),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, ple.get(), draft_conf},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            state_images->continuation_hidden_store(),
            state_images->continuation_hidden_slot_stride_bytes()};

        mark_workspace_usage(workspace_plan.ordinary_round);
        execution::step_miss_reset();
        // port (sm_89): O1's skip is taken for the whole step, so the state image that would have to
        // be put back is taken once, before it. The slot comes from the store's own free list: if the
        // pool has no spare destination the reservation fails and the step runs the normal way.
        bool o1_armed              = false;
        static bool o1_last_clean  = false;
        {
            if (execution::o1_skip_requested() && lanes.size() == 1 && !graph_doorbell_on) {
                if (!o1_step_image) { o1_step_image = state_store->reserve_destination(); }
                if (o1_step_image) {
                    const StateImageSelectors selectors = state_selectors(active_sequence(lanes[0]));
                    state_images->copy_slot(selectors.source,
                                            state_store->physical_slot(*o1_step_image), device.stream);
                    // The QSA tail lives outside StateImage: snapshot it too, or the eager replay
                    // would pool its index keys / first-RoPE from a tail the skipped body wrote.
                    // NINFER_O1_QSA_TAIL=0 is the A/B arm (the pre-fix behaviour).
                    static const bool o1_qsa_tail = [] {
                        const char* value = std::getenv("NINFER_O1_QSA_TAIL");
                        return value == nullptr || *value == '\0' || std::strtol(value, nullptr, 10) != 0;
                    }();
                    const std::size_t qsa_tail_bytes =
                        o1_qsa_tail ? decoder->text_kv.qsa_tail_bytes() : 0;
                    if (qsa_tail_bytes != 0) {
                        if (!o1_qsa_tail_snapshot ||
                            o1_qsa_tail_snapshot->bytes < qsa_tail_bytes) {
                            o1_qsa_tail_snapshot =
                                std::make_unique<DeviceBuffer>(qsa_tail_bytes);
                        }
                        decoder->text_kv.copy_qsa_tail_to(o1_qsa_tail_snapshot->p,
                                                         device.stream);
                    }
                    // PLE history/tail/started are per-lane state outside StateImage; the skipped
                    // body's PLE blocks advance the device convolution history, so snapshot the
                    // lane here (window closed) and import it back before the eager replay.
                    if (std::getenv("NINFER_O1_INDEX_STATE") != nullptr) {
                        auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
                        if (stream_runtime != nullptr && stream_runtime->enabled()) {
                            const std::size_t index_bytes = stream_runtime->index_snapshot_bytes();
                            if (index_bytes != 0) {
                                if (!o1_index_snapshot ||
                                    o1_index_snapshot->bytes < index_bytes) {
                                    o1_index_snapshot = std::make_unique<DeviceBuffer>(index_bytes);
                                }
                                stream_runtime->copy_index_snapshot_to(o1_index_snapshot->p,
                                                                       device.stream);
                            }
                        }
                    }
                    static const bool o1_qsa_full_state =
                        std::getenv("NINFER_O1_QSA_FULL_STATE") != nullptr;
                    if (o1_qsa_full_state) {
                        auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
                        if (stream_runtime != nullptr && stream_runtime->enabled()) {
                            const std::size_t state_bytes = stream_runtime->replay_snapshot_bytes();
                            if (state_bytes != 0) {
                                if (!o1_qsa_stream_snapshot ||
                                    o1_qsa_stream_snapshot->bytes < state_bytes) {
                                    o1_qsa_stream_snapshot =
                                        std::make_unique<DeviceBuffer>(state_bytes);
                                }
                                stream_runtime->copy_replay_snapshot_to(
                                    o1_qsa_stream_snapshot->p, device.stream);
                            }
                        }
                    }
                    // Debug arm: paged-KV page score / peak / recent planes. The attention kernels
                    // update them every step and they are not in StateImage; snapshot here and put
                    // them back before the eager replay.
                    if (std::getenv("NINFER_O1_KV_META") != nullptr) {
                        auto& tables = decoder->text_kv.execution_tables();
                        const Tensor& score = tables.page_score_matrix();
                        const Tensor& peak  = tables.page_score_peak_matrix();
                        const Tensor& recent = tables.page_score_recent_matrix();
                        const std::size_t total = score.bytes() + peak.bytes() + recent.bytes();
                        if (total != 0) {
                            if (!o1_kv_meta_snapshot || o1_kv_meta_snapshot->bytes < total) {
                                o1_kv_meta_snapshot = std::make_unique<DeviceBuffer>(total);
                            }
                            auto* out = static_cast<std::byte*>(o1_kv_meta_snapshot->p);
                            core::copy_bytes(out, score.data, score.bytes(),
                                             core::TransferDirection::DeviceToDevice, device.stream);
                            core::copy_bytes(out + score.bytes(), peak.data, peak.bytes(),
                                             core::TransferDirection::DeviceToDevice, device.stream);
                            core::copy_bytes(out + score.bytes() + peak.bytes(), recent.data,
                                             recent.bytes(), core::TransferDirection::DeviceToDevice,
                                             device.stream);
                        }
                    }
                    static const bool o1_ple_state = [] {
                        const char* value = std::getenv("NINFER_O1_PLE_STATE");
                        return value == nullptr || *value == '\0' ||
                               std::strtol(value, nullptr, 10) != 0;
                    }();
                    if (o1_ple_state && ple != nullptr && ple->present()) {
                        o1_ple_snapshot.emplace(ple->stage().export_slot(
                            static_cast<std::int32_t>(active_sequence(lanes[0]).lane),
                            device.execution_view()));
                    }
                    o1_armed = o1_last_clean;
                }
            }
            if (executable != nullptr && o1_graph && o1_step_image && lanes.size() == 1 &&
                !graph_doorbell_on) {
                // A captured body always takes the skip path; the device verdict decides whether
                // the token is kept or replayed.
                o1_armed = true;
            }
            execution::o1_arm_skip(o1_armed);
            if (o1_debug_on && !o1_armed) {
                static int unarmed_shown = 0;
                if (unarmed_shown++ < 6) {
                    std::fprintf(stderr,
                                 "[o1a] step unarmed: executable=%d image=%d lanes=%zu frontier=%u\n",
                                 int(executable != nullptr), int(o1_step_image.has_value()),
                                 lanes.size(), maximum_frontier);
                    std::fflush(stderr);
                }
            }
        }
        // port (sm_89): where a token's time goes, and whether host and Device overlap at all. The
        // expert tier's own panel says its host side is 5.0 ms of an 8.8 ms token and its Device side
        // 0.4-0.8 ms, which leaves 3.8 ms unexplained - so measure the round instead of inferring it:
        // how long the host spent enqueueing, how long the Device was busy (start of the first kernel
        // to the end of the last, gaps included), and how long the synchronise then waited.
        static const bool stage_timing = std::getenv("NINFER_STAGE_TIMING") != nullptr;
        static cudaEvent_t stage_begin = nullptr;
        static cudaEvent_t stage_end   = nullptr;
        // port (sm_89): where the 19.4 GiB pool's latched cudaErrorInvalidValue comes from. The first
        // routing check of a layer reported it, and asking before that launch showed the error was
        // already there - so it belongs to something in the round, and the round is where it has to be
        // cornered. Each checkpoint drains the error (that is what cudaGetLastError does) and prints
        // the first four occurrences; off unless NINFER_DEBUG_LATCH is set, because draining a failure
        // has to be a decision.
        static const bool latch_debug = std::getenv("NINFER_DEBUG_LATCH") != nullptr;
        const auto latch_check = [](const char* where) {
            if (!latch_debug) { return; }
            static std::uint64_t reported = 0;
            const cudaError_t latched     = cudaGetLastError();
            if (latched != cudaSuccess && reported++ < 8) {
                std::fprintf(stderr, "[latch] %s: %s\n", where, cudaGetErrorString(latched));
                std::fflush(stderr);
            }
        };
        latch_check("round start");
        if (stage_timing && stage_begin == nullptr) {
            CUDA_CHECK(cudaEventCreate(&stage_begin));
            latch_check("after event create");
            CUDA_CHECK(cudaEventCreate(&stage_end));
            latch_check("after event create 2");
        }
        if (stage_timing) { CUDA_CHECK(cudaEventRecord(stage_begin, device.stream)); }
        latch_check("after record begin");
        // P4.3'': the captured body reads a PLE window the engine staged on the near side of the
        // graph (Strata `ple_stage_token`); the eager path keeps opening it inside the pass.
        // P4.4''(b) scoping (NINFER_TOKEN_PHASE): the host leg of a token is split here - the gap
        // since the previous round returned (engine commit/emit + next-round setup), the PLE stage,
        // the graph launch, the synchronise, and the post-sync bookkeeping.
        static const bool token_phase = std::getenv("NINFER_TOKEN_PHASE") != nullptr;
        static Clock::time_point phase_last_return{};
        const auto ph_entry = Clock::now();
        const double ph_outside_ms =
            phase_last_return == Clock::time_point{}
                ? 0.0
                : std::chrono::duration<double, std::milli>(ph_entry - phase_last_return).count();
        // Diagnostic: NINFER_STAGE_PLE_EAGER runs the *eager* body under the staged PLE window path
        // (the same host staging a graph replay uses). Tests whether that path is numerically the
        // same as the body opening/closing its own window.
        static const bool stage_ple_eager = std::getenv("NINFER_STAGE_PLE_EAGER") != nullptr;
        const bool staged_ple =
            (executable != nullptr || stage_ple_eager) && ple != nullptr && ple->present();
        if (staged_ple) {
            set_ple_window_preset(true);
            // The captured graph reads the fixed capture embedding address: stage this token's E
            // into that same buffer (Strata `ple_stage_token`), not into the borrowed slot's E.
            ple->stage().set_capture_embedding(true);
            stage_ordinary_ple_window(lanes);
        }
        const auto ph_after_ple = Clock::now();
        // O1 graph + streamed QSA: the captured body cannot run the host-tier pin_blocks() that
        // qsa_layer does before its eager kernels. Without it the shared window slot table has no
        // mapping for the block a replayed step is about to write (a fresh 4-token block every
        // fourth position), so the masked QSA prepare writes through a stale entry and corrupts a
        // window block. Pin the active row's visible prefix on the host here, before the launch;
        // the captured kernel reads the shared slot table / window at replay. One lane only (same
        // gate as the O1 capture); eager rounds still pin their own blocks inside qsa_layer.
        // P4.2c: the host-leg graph replays a captured resident body on the QSA streamed runtime
        // too, so it needs the same pinning (without it the shared window slot table has no
        // mapping for the block a replayed step writes: the output varies run to run). A multi-lane
        // host-leg batch graph replays the same captured conservative branch for every row, so the
        // pin set is the union of the batch rows' visible prefixes (row-major block ids).
        const bool qsa_pin_single_lane = o1_graph && lanes.size() == 1;
        const bool qsa_pin_host_leg = host_leg_graph_launch && !lanes.empty();
        if (executable != nullptr && (qsa_pin_single_lane || qsa_pin_host_leg)) {
            auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
            if (stream_runtime != nullptr && stream_runtime->enabled()) {
                const std::size_t rows = qsa_pin_host_leg ? lanes.size() : std::size_t{1};
                const std::int64_t per_row = stream_runtime->blocks_per_row();
                // Loop adapter (opt-in, T>=2): each active lane's step also owns its recurrent
                // passes' KV table rows: row = lane row + pass * max_concurrency (the planned table
                // has T * max_concurrency rows). They hold the same visible prefix as the lane's
                // pass-0 row, and the captured tier-window branch reads all of them; a block
                // missing from the window slot table is read through slot -1. Add those rows to the
                // pin plan below.
                //
                // The plan is the union of (table row, visible blocks) over the active ingress rows
                // and the loop pass rows, merged by row: pin_blocks() charges every missing entry
                // (duplicates included), so a row is listed once with its widest prefix.
                std::vector<std::pair<std::int32_t, std::uint64_t>> pin_plan;
                auto add_pin_row = [&pin_plan](std::int32_t table_row, std::uint64_t visible) {
                    for (auto& entry : pin_plan) {
                        if (entry.first == table_row) {
                            entry.second = std::max(entry.second, visible);
                            return;
                        }
                    }
                    pin_plan.emplace_back(table_row, visible);
                };
                std::vector<std::pair<std::int32_t, std::uint64_t>> active_row_plan;
                for (std::size_t row = 0; row < rows; ++row) {
                    const int position = ordinary_host_ingress->cache_positions[row];
                    const int table_row = ordinary_host_ingress->text_kv_table_rows[row];
                    if (position < 0 || table_row < 0) { continue; }
                    const std::uint64_t visible_blocks =
                        (static_cast<std::uint64_t>(position) + 1 + 3) / 4;
                    active_row_plan.emplace_back(table_row, visible_blocks);
                    add_pin_row(table_row, visible_blocks);
                }
                const std::uint32_t loop_extra =
                    qsa_pin_host_leg ? execution::loop_extra_pass_rows() : 0U;
                if (loop_extra > 0) {
                    const std::uint64_t loop_table_rows = stream_runtime->table_rows();
                    // Rows are laid out for the startup capacity (max_concurrency * capacity);
                    // active T is only a prefix of those pass rows.
                    const auto& loop_now = ninfer::loop::loop_adapter();
                    const std::uint64_t loop_passes =
                        static_cast<std::uint64_t>(loop_now.num_passes);
                    if (loop_table_rows == 0 || loop_table_rows % loop_passes != 0) {
                        throw std::logic_error(
                            "loop: QSA table row count is not a multiple of the pass count");
                    }
                    const auto max_concurrency =
                        static_cast<std::int32_t>(loop_table_rows / loop_passes);
                    for (const auto& entry : active_row_plan) {
                        for (std::uint32_t pass = 1; pass <= loop_extra; ++pass) {
                            add_pin_row(
                                entry.first + static_cast<std::int32_t>(pass) * max_concurrency,
                                entry.second);
                        }
                    }
                }
                // NINFER_HL_PIN_INCREMENTAL=1 (default off): the captured host-leg step re-pinned
                // every visible block of every row on every token. task-98: incremental pin now
                // also applies when the pinned window is smaller than the block table (live
                // 131072 < 1048576) by keying each layer's cached prefix on the tier's
                // mapping/eviction epoch. Any eviction inside pin_blocks() (or a resize/drop)
                // advances the epoch and clears the prefix, so the next step falls back to a full
                // re-pin. This removes the O(rows*visible) union build + two scan passes per layer
                // when the visible prefix fits the window.
                static const bool pin_incremental = [] {
                    const char* value = std::getenv("NINFER_HL_PIN_INCREMENTAL");
                    if (value == nullptr || value[0] == '\0') { return false; }
                    char* end = nullptr;
                    const long parsed = std::strtol(value, &end, 10);
                    return end != value && parsed != 0;
                }();
                const std::uint64_t table_rows = stream_runtime->table_rows();
                bool incremental = pin_incremental && per_row > 0 && table_rows > 0;
                if (incremental) {
                    for (const auto& entry : pin_plan) {
                        if (entry.first < 0 ||
                            static_cast<std::uint64_t>(entry.first) >= table_rows ||
                            entry.second > static_cast<std::uint64_t>(per_row)) {
                            incremental = false;
                            break;
                        }
                    }
                }
                if (incremental) {
                    struct PinPrefixState {
                        const void* owner = nullptr;
                        std::vector<const void*> tiers;
                        std::vector<std::vector<std::uint64_t>> prefix;
                        // task-18: a runtime window rebuild keeps the same host_tier object but
                        // drops mappings/slot indices, so the cached prefix counts must reset.
                        std::uint64_t window_epoch = 0;
                        // task-98: per-layer mapping/eviction epoch; a victim eviction inside
                        // pin_blocks() (including one caused by another row) invalidates that
                        // layer's cached prefix and forces a full re-pin.
                        std::vector<std::uint64_t> mapping_epochs;
                        // The prefix vectors are sized by the table geometry the cache was built
                        // for. A freshly constructed runtime that happens to land on the same
                        // addresses (same owner/tier pointers, same layer count) must still be a
                        // cache miss when its row geometry differs. The window epoch is bumped by
                        // every capture generation in graphs.cpp, which is the primary guard for
                        // an address-reusing runtime replacement.
                        std::uint64_t table_rows = 0;
                        std::int64_t blocks_per_row = 0;
                    };
                    static PinPrefixState pin_prefix_state;
                    const std::uint32_t layers = stream_runtime->layers();
                    const std::uint64_t window_epoch =
                        ninfer::ops::detail::qsa::qsa_host_tier_window_epoch();
                    bool shape_ok =
                        pin_prefix_state.owner == stream_runtime &&
                        pin_prefix_state.tiers.size() == static_cast<std::size_t>(layers) &&
                        pin_prefix_state.mapping_epochs.size() ==
                            static_cast<std::size_t>(layers) &&
                        pin_prefix_state.table_rows == table_rows &&
                        pin_prefix_state.blocks_per_row == per_row &&
                        pin_prefix_state.window_epoch == window_epoch;
                    if (shape_ok) {
                        for (std::uint32_t index = 0; index < layers; ++index) {
                            auto& layer = stream_runtime->layer(index);
                            if (layer.tiered() &&
                                pin_prefix_state.tiers[index] != layer.host_tier.get()) {
                                shape_ok = false;
                                break;
                            }
                        }
                    }
                    if (!shape_ok) {
                        // Build the replacement storage before publishing any part of the new
                        // identity: if an allocation throws (bad_alloc), the old epoch/owner stay
                        // in place so the next call retries the reset instead of trusting a
                        // half-reset cache. window_epoch is committed last, mirroring the eager
                        // helper in qsa_stream_runtime.h.
                        std::vector<const void*> tiers(static_cast<std::size_t>(layers), nullptr);
                        std::vector<std::vector<std::uint64_t>> prefix(
                            static_cast<std::size_t>(layers));
                        std::vector<std::uint64_t> mapping_epochs(
                            static_cast<std::size_t>(layers), 0);
                        for (std::uint32_t index = 0; index < layers; ++index) {
                            auto& layer = stream_runtime->layer(index);
                            if (layer.tiered()) {
                                tiers[index] = layer.host_tier.get();
                                mapping_epochs[index] = layer.host_tier->mapping_epoch();
                                prefix[index].assign(static_cast<std::size_t>(table_rows), 0);
                            }
                        }
                        pin_prefix_state.owner = stream_runtime;
                        pin_prefix_state.table_rows = table_rows;
                        pin_prefix_state.blocks_per_row = per_row;
                        pin_prefix_state.tiers = std::move(tiers);
                        pin_prefix_state.prefix = std::move(prefix);
                        pin_prefix_state.mapping_epochs = std::move(mapping_epochs);
                        pin_prefix_state.window_epoch = window_epoch;
                    }
                    std::vector<std::uint64_t> pins;
                    for (std::uint32_t index = 0; index < layers; ++index) {
                        auto& layer = stream_runtime->layer(index);
                        if (!layer.tiered()) { continue; }
                        auto& prefix = pin_prefix_state.prefix[index];
                        const std::uint64_t mapping_before =
                            layer.host_tier->mapping_epoch();
                        if (pin_prefix_state.mapping_epochs[index] != mapping_before) {
                            std::fill(prefix.begin(), prefix.end(), std::uint64_t{0});
                            pin_prefix_state.mapping_epochs[index] = mapping_before;
                        }
                        pins.clear();
                        // Advance the cached prefix only after pin_blocks() returned normally.
                        // pin_blocks() skips blocks that are already mapped, so a failed batch
                        // can be re-issued safely; committing first would leave the cache naming
                        // mappings that were never established (missed pin on the retry).
                        std::vector<std::pair<std::size_t, std::uint64_t>> advances;
                        for (const auto& entry : pin_plan) {
                            const std::uint64_t visible_blocks = entry.second;
                            const auto tr = static_cast<std::size_t>(entry.first);
                            if (visible_blocks > prefix[tr]) {
                                for (std::uint64_t block = prefix[tr]; block < visible_blocks;
                                     ++block) {
                                    pins.push_back(static_cast<std::uint64_t>(entry.first) *
                                                       static_cast<std::uint64_t>(per_row) +
                                                   block);
                                }
                                advances.emplace_back(tr, visible_blocks);
                            }
                        }
                        if (!pins.empty()) {
                            layer.host_tier->pin_blocks(pins.data(), pins.size(), device.stream);
                            const std::uint64_t mapping_after =
                                layer.host_tier->mapping_epoch();
                            if (mapping_after != mapping_before) {
                                // A victim was evicted while pinning (possibly an earlier block of
                                // this cached prefix): do not publish the advances; the next step
                                // starts from zero and re-pins the full visible prefix.
                                std::fill(prefix.begin(), prefix.end(), std::uint64_t{0});
                                pin_prefix_state.mapping_epochs[index] = mapping_after;
                                continue;
                            }
                        }
                        for (const auto& advance : advances) {
                            prefix[advance.first] =
                                std::max(prefix[advance.first], advance.second);
                        }
                    }
                } else {
                    std::vector<std::uint64_t> pins;
                    for (std::uint32_t index = 0; index < stream_runtime->layers(); ++index) {
                        auto& layer = stream_runtime->layer(index);
                        if (!layer.tiered()) { continue; }
                        pins.clear();
                        for (const auto& entry : pin_plan) {
                            for (std::uint64_t block = 0; block < entry.second; ++block) {
                                pins.push_back(static_cast<std::uint64_t>(entry.first) *
                                                   static_cast<std::uint64_t>(per_row) +
                                               block);
                            }
                        }
                        if (!pins.empty()) {
                            layer.host_tier->pin_blocks(pins.data(), pins.size(), device.stream);
                        }
                    }
                }
                // Replay-time prepare writes through the mapped window, but the captured
                // qsa_layer host code (which marks target blocks dirty in eager) does not run.
                // Mark each active row's current token block (plus its loop pass rows) dirty so
                // the next demand-path eviction flushes the replay's latest bytes instead of
                // dropping them. The visible prefix was pinned above, so position / 4 is mapped.
                {
                    const std::uint32_t loop_extra_rows =
                        qsa_pin_host_leg ? execution::loop_extra_pass_rows() : 0U;
                    const std::uint64_t total_table_rows = stream_runtime->table_rows();
                    const std::uint64_t loop_passes_now =
                        loop_extra_rows > 0
                            ? static_cast<std::uint64_t>(
                                  ninfer::loop::loop_adapter().num_passes)
                            : 1ULL;
                    const std::uint64_t per_pass_rows =
                        loop_passes_now > 0 ? total_table_rows / loop_passes_now
                                            : total_table_rows;
                    for (std::size_t row = 0; row < rows; ++row) {
                        const int position = ordinary_host_ingress->cache_positions[row];
                        const int table_row = ordinary_host_ingress->text_kv_table_rows[row];
                        if (position < 0 || table_row < 0 || per_row <= 0) { continue; }
                        for (std::uint32_t pass = 0; pass <= loop_extra_rows; ++pass) {
                            const std::uint64_t tr =
                                static_cast<std::uint64_t>(table_row) +
                                static_cast<std::uint64_t>(pass) * per_pass_rows;
                            if (tr >= total_table_rows) { continue; }
                            const std::uint64_t block =
                                tr * static_cast<std::uint64_t>(per_row) +
                                static_cast<std::uint64_t>(position / 4);
                            for (std::uint32_t index = 0; index < stream_runtime->layers();
                                 ++index) {
                                auto& layer = stream_runtime->layer(index);
                                if (layer.tiered()) { layer.host_tier->mark_dirty_global(block); }
                            }
                        }
                    }
                }
            }
        }
        // Graph-doorbell: the captured body reads the per-step addressable mask/placement tables
        // through and3 (mask) and the grouped kernels. Eager ensure_split() re-publishes them every
        // step because host-placed experts (CPU fallback fills) move in and out of the addressable
        // set (mask 188 pool-only -> 208/206 with host placements, and the set changes per step);
        // a replayed step calls no ensure. Re-run the id-free placement publication for every split
        // MoE layer here, outside the capture, right before the launch.
        static const bool host_slots_dump_on =
            std::getenv("NINFER_HOST_SLOTS_DUMP") != nullptr;
        static const bool mask_count_on = std::getenv("NINFER_MASK_COUNT") != nullptr;
        if (host_slots_dump_on) {
            std::size_t placed = 0;
            std::uint64_t slot_hash = 1469598103934665603ULL;
            for (const auto& layer : parameters.text.layers) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                    moe != nullptr && moe->split.has_value() && moe->stream != nullptr) {
                    for (const auto slot : moe->stream->host_slot_snapshot(
                             execution::ExpertMatrixRole::Gate)) {
                        if (slot != 0xffffffffU) { ++placed; }
                        slot_hash ^= static_cast<std::uint32_t>(slot);
                        slot_hash *= 1099511628211ULL;
                    }
                }
            }
            std::fprintf(stderr, "[hostslots] placed=%zu hash=%016llx\n", placed,
                         static_cast<unsigned long long>(slot_hash));
            std::fflush(stderr);
        }
        if (graph_doorbell_on && executable != nullptr) {
            std::size_t refreshed = 0;
            for (const auto& layer : parameters.text.layers) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                    moe != nullptr && moe->split.has_value() && moe->stream != nullptr) {
                    moe->stream->refresh_split_placement(device.stream);
                    if (mask_count_on) {
                        int ones = 0;
                        std::uint64_t mask_hash = 1469598103934665603ULL;
                        for (const auto value : moe->stream->split_mask_host(
                                 execution::ExpertMatrixRole::Gate)) {
                            ones += value != 0 ? 1 : 0;
                            mask_hash ^= static_cast<std::uint32_t>(value);
                            mask_hash *= 1099511628211ULL;
                        }
                        const auto host_slot_snapshot =
                            moe->stream->host_slot_snapshot(execution::ExpertMatrixRole::Gate);
                        std::size_t host_placed = 0;
                        for (const auto slot : host_slot_snapshot) {
                            if (slot != 0xffffffffU) { ++host_placed; }
                        }
                        std::fprintf(stderr,
                                     "[gdmask] layer=%u ones=%d hash=%016llx host_snapshot=%zu "
                                     "host_placed=%zu pool_resident=%u\n",
                                     moe->stream->split_bank(execution::ExpertMatrixRole::Gate),
                                     ones, static_cast<unsigned long long>(mask_hash),
                                     host_slot_snapshot.size(), host_placed,
                                     moe->stream->split_resident(
                                         execution::ExpertMatrixRole::Gate));
                    }
                    ++refreshed;
                }
            }
            static bool refreshed_announced = false;
            if (!refreshed_announced && o1_debug_on) {
                refreshed_announced = true;
                std::fprintf(stderr,
                             "[doorbell-graph] refresh_split_placement: %zu MoE streams / step\n",
                             refreshed);
                std::fflush(stderr);
            }
        }
        // P4.2c: NINFER_HOST_LEG_GRAPH whole-token capture. A replayed graph never runs the host
        // ensure_split() an eager step uses, and a prefill chunk's dynamic ensure_split() re-arms
        // the pivot (pivot_reset()) and republishes the occupied sets. Put the permanent partition
        // back here, outside the graph, before the launch. The eager step reaches that state by
        // calling ensure() inside the layer; the exact same call is made here for every host-leg
        // stream with the route pointer left null, because ensure_split() returns from its
        // host_leg_decode branch before it ever reads the ids: it sets decode_step_, arms the seat
        // partition, runs the one-off pivot if needed, rebases the views and returns.
        // ffn marks a prefill chunk (columns > 1), so this loop runs on the first graph decode step
        // after a prefill and the other steps pay only the launch. Host work only; no capture-time
        // path reaches it.
        if (host_leg_graph_launch && executable != nullptr) {
            const auto partition_begin = Clock::now();
            const bool rearm_needed = execution::o1_take_prefill_rearm();
            std::size_t rearmed     = 0;
            if (rearm_needed) {
                // A prefill chunk republished the tables and reset the pivot; this is the first
                // graph decode step after it. Re-arm once, then the partition stays live and the
                // remaining graph steps only pay the launch.
                for (const auto& layer : parameters.text.layers) {
                    const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                    if (moe == nullptr || moe->stream == nullptr) { continue; }
                    if (!moe->stream->host_leg_decode(1)) { continue; }
                    if (!moe->stream->ensure(nullptr, moe->profile.routed.top_k, 1, device.stream)) {
                        throw std::runtime_error(
                            "host-leg graph: the expert pool refused its permanent placement");
                    }
                    ++rearmed;
                }
            }
            static std::uint64_t launches = 0;
            if (launches++ == 0) {
                std::fprintf(stderr,
                             "[hl-graph] resident host-leg decode launch: lanes=%zu rearmed=%d "
                             "streams=%zu rearm=%.2f ms (first graph launch; prefill+prologue "
                             "excluded)\n",
                             lanes.size(), int(rearm_needed), rearmed,
                             std::chrono::duration<double, std::milli>(Clock::now() - partition_begin)
                                 .count());
                std::fflush(stderr);
            }
        }
        execution::ordinary_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                         envelope, executable);
        const auto ph_after_launch = Clock::now();
        if (staged_ple) {
            set_ple_window_preset(false);
            ple->stage().set_capture_embedding(false);
            // The staged PLE window is closed after the verdict below, not here. close_window()
            // advances the Host hash tail by this round's columns; on a dirty step the eager
            // replay opens its own window and would advance the tail a second time for the same
            // token, corrupting the n-gram history the next steps read. On a clean step the
            // deferred close is the same single advance the eager pass would have made.
        }
        latch_check("after batch");
        if (stage_timing) { CUDA_CHECK(cudaEventRecord(stage_end, device.stream)); }
        latch_check("after record end");
        submit_range.reset();
        const auto wait_begin = Clock::now();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        }
        latch_check("after sync");
        // Graph-native pool admission prototype validation: after a graph step, replay the host
        // admission rule over the shadow set from the device state + the ids the kernel saved.
        if (executable != nullptr && pool_admit_check_on) {
            execution::graph_pool_admit_check(device.stream);
        }
        if (executable != nullptr && pool_mask_readback_on) {
            for (const auto& layer : parameters.text.layers) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                    moe != nullptr && moe->split.has_value() && moe->stream != nullptr) {
                    const void* mask_dev = moe->stream->split_mask_device(
                        execution::ExpertMatrixRole::Gate);
                    if (mask_dev == nullptr) { continue; }
                    std::vector<std::int32_t> host(static_cast<std::size_t>(moe->stream->count()), 0);
                    (void)cudaMemcpy(host.data(), mask_dev, host.size() * sizeof(std::int32_t),
                                     cudaMemcpyDeviceToHost);
                    int ones = 0;
                    std::uint64_t mask_hash = 1469598103934665603ULL;
                    for (const auto value : host) {
                        ones += value != 0 ? 1 : 0;
                        mask_hash ^= static_cast<std::uint32_t>(value);
                        mask_hash *= 1099511628211ULL;
                    }
                    std::fprintf(stderr, "[gdmaskdev] layer=%u ones=%d hash=%016llx\n",
                                 moe->stream->split_bank(execution::ExpertMatrixRole::Gate), ones,
                                 static_cast<unsigned long long>(mask_hash));
                }
            }
            std::fflush(stderr);
        }

        const auto ph_after_sync = Clock::now();
        if (stage_timing) {
            const double wait_ms = std::chrono::duration<double, std::milli>(
                                       Clock::now() - wait_begin)
                                       .count();
            float gpu_ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, stage_begin, stage_end));
            latch_check("after elapsed");
            const double submit_ms = std::chrono::duration<double, std::milli>(
                                         wait_begin - start)
                                         .count();
            static std::uint64_t rounds = 0;
            static double sum_submit = 0.0, sum_gpu = 0.0, sum_wait = 0.0;
            sum_submit += submit_ms;
            sum_gpu += gpu_ms;
            sum_wait += wait_ms;
            // port (sm_89): eight rounds, not forty. A short generation never reached a 40-round
            // window, so the reference container (which stops on its own token at 36 ids) printed
            // nothing at all and its round look like a missing feature rather than a silent window.
            // Same arithmetic, same words - only the window is small enough to see one request.
            constexpr std::uint64_t kStageWindow = 8;
            if (++rounds % kStageWindow == 0) {
                std::fprintf(stderr,
                             "[stage] round: host_submit=%.1f ms gpu_span=%.1f ms wait=%.1f ms "
                             "(token %.1f ms)\n",
                             sum_submit / kStageWindow, sum_gpu / kStageWindow,
                             sum_wait / kStageWindow,
                             (sum_submit + sum_wait) / kStageWindow);
                // P4.4g: the same 8-token window, with the ratio of the routes the host tier served
                // (the probe counts inside the MoE kernels; the read is free here - the step already
                // synchronised above). Armed once on the first window, then taken and reset per
                // window, so window k names exactly the tokens this window decoded.
                static const bool host_route_probe = std::getenv("NINFER_HOST_ROUTE_PROBE") != nullptr;
                static bool host_route_armed = false;
                if (host_route_probe) {
                    if (!host_route_armed) {
                        moe_host_route_probe_enable();
                        moe_host_route_probe_reset(device.stream);
                        host_route_armed = true;
                    } else {
                        unsigned long long host_routes = 0, total_routes = 0;
                        moe_host_route_probe_take(&host_routes, &total_routes, device.stream);
                        std::fprintf(stderr,
                                     "[host-route] window=%llu host=%llu total=%llu (%.1f%%)\n",
                                     static_cast<unsigned long long>(rounds / kStageWindow),
                                     host_routes, total_routes,
                                     total_routes != 0
                                         ? 100.0 * static_cast<double>(host_routes) /
                                               static_cast<double>(total_routes)
                                         : 0.0);
                    }
                }
                std::fflush(stderr);
                // port (sm_89): the census rides the same window. Its atexit hook never fired on this
                // image, and a counter that only prints when the process is allowed to end cannot be
                // read from a run that is killed on a timeout - which is every long benchmark here.
                if (std::getenv("NINFER_KERNEL_CENSUS") != nullptr) {
                    ninfer::ops::detail::kernel_census_dump();
                    ninfer::ops::detail::kernel_census_reset();
                }
                sum_submit = sum_gpu = sum_wait = 0.0;
            }
        }
        // output is wrong and no later layer can repair it: put the state back to where it was before
        // the step and run the same step again with the read-back on. Once only - a second dirty
        // answer through the normal path is not a prediction any more.
        //
        // port (sm_89): the verdict is taken once, here, and reported from this variable. The panel
        // below used to read the word itself - after this block had already reset it and, when it
        // fired, after a second, clean run had overwritten it. It therefore printed `dirty=0` through
        // a session in which every single step replayed, which is exactly the kind of number that
        // makes a losing design look free.
        const std::uint32_t step_verdict = execution::step_miss_read();
        // Debug A/B: treat every armed step as dirty so the captured body's own result never feeds
        // the next step. If the token stream then matches baseline, the replay is exact and any
        // remaining difference is in the captured (masked) body's arithmetic.
        const bool o1_force_replay =
            std::getenv("NINFER_O1_FORCE_REPLAY") != nullptr && o1_armed;
        const bool o1_replay = o1_armed && (step_verdict != 0 || o1_force_replay);
        if (staged_ple) {
            static const bool o1_ple_state_import = [] {
                const char* value = std::getenv("NINFER_O1_PLE_STATE");
                return value == nullptr || *value == '\0' || std::strtol(value, nullptr, 10) != 0;
            }();
            if (o1_replay) {
                // Abandon the captured body's staged window WITHOUT moving the Host hash tail,
                // then put the lane's PLE state back (device nine-column history + Host tail +
                // started flag): the skipped body's PLE blocks already advanced the history, so
                // the eager replay must start from the pre-step snapshot, not from that state.
                ple->abort_window(device.execution_view());
                if (o1_ple_snapshot.has_value() && o1_ple_state_import) {
                    ple->stage().import_slot(
                        static_cast<std::int32_t>(active_sequence(lanes[0]).lane),
                        *o1_ple_snapshot, device.execution_view());
                }
            } else {
                release_ordinary_ple_window();
            }
        }
        // Diagnostic (NINFER_STATE_DUMP): per-step hashes of the persistent state pieces that are
        // NOT hidden state by arithmetic accident - StateImage slots, the QSA streamed tail, the
        // PLE history, and the paged-KV page-score planes. Two runs that differ only in whether a
        // step is eager or a graph replay can be compared line by line to find what the captured
        // body computes differently.
        if (state_dump_on) {
            static std::uint64_t dump_step = 0;
            ++dump_step;
            const auto fnv = [](const void* data, const std::size_t size) {
                const auto* bytes = static_cast<const std::byte*>(data);
                std::uint64_t hash = 1469598103934665603ULL;
                for (std::size_t i = 0; i < size; ++i) {
                    hash ^= static_cast<unsigned char>(bytes[i]);
                    hash *= 1099511628211ULL;
                }
                return hash;
            };
            const auto dump_device = [&](const char* name, const void* data, std::size_t bytes) {
                std::vector<std::byte> host(bytes);
                core::copy_bytes(host.data(), data, bytes,
                                 core::TransferDirection::DeviceToHost, device.stream);
                (void)cudaStreamSynchronize(device.stream);
                std::fprintf(stderr, "[sdump] step=%llu %s hash=%016llx bytes=%zu\n",
                             static_cast<unsigned long long>(dump_step), name,
                             static_cast<unsigned long long>(fnv(host.data(), host.size())),
                             bytes);
                std::fflush(stderr);
            };
            static const bool dump_layers = std::getenv("NINFER_STATE_DUMP_LAYERS") != nullptr;
            for (std::int32_t slot = 0; slot < state_images->slot_count(); ++slot) {
                const auto view = state_images->slot_view(slot);
                const auto& linear = view.linear;
                std::vector<std::byte> all;
                all.reserve(static_cast<std::size_t>(linear.layers) *
                                (linear.conv_layer_bytes + linear.recurrent_layer_bytes) +
                            view.continuation_hidden.bytes());
                for (std::uint32_t layer = 0; layer < linear.layers; ++layer) {
                    std::vector<std::byte> part(linear.conv_layer_bytes);
                    core::copy_bytes(part.data(),
                                     static_cast<const std::byte*>(linear.conv_layer0.data) +
                                         static_cast<std::ptrdiff_t>(layer) *
                                             linear.conv_layer_pitch_bytes,
                                     linear.conv_layer_bytes,
                                     core::TransferDirection::DeviceToHost, device.stream);
                    (void)cudaStreamSynchronize(device.stream);
                    if (dump_layers) {
                        std::fprintf(stderr,
                                     "[sdump-layer] step=%llu slot=%d layer=%u conv=%016llx\n",
                                     static_cast<unsigned long long>(dump_step), slot, layer,
                                     static_cast<unsigned long long>(fnv(part.data(), part.size())));
                    }
                    all.insert(all.end(), part.begin(), part.end());
                    part.resize(linear.recurrent_layer_bytes);
                    core::copy_bytes(part.data(),
                                     static_cast<const std::byte*>(linear.recurrent_layer0.data) +
                                         static_cast<std::ptrdiff_t>(layer) *
                                             linear.recurrent_layer_pitch_bytes,
                                     linear.recurrent_layer_bytes,
                                     core::TransferDirection::DeviceToHost, device.stream);
                    (void)cudaStreamSynchronize(device.stream);
                    if (dump_layers) {
                        std::fprintf(stderr,
                                     "[sdump-layer] step=%llu slot=%d layer=%u recurrent=%016llx\n",
                                     static_cast<unsigned long long>(dump_step), slot, layer,
                                     static_cast<unsigned long long>(fnv(part.data(), part.size())));
                    }
                    all.insert(all.end(), part.begin(), part.end());
                }
                const Tensor hidden = view.continuation_hidden;
                {
                    std::vector<std::byte> part(hidden.bytes());
                    core::copy_bytes(part.data(), hidden.data, hidden.bytes(),
                                     core::TransferDirection::DeviceToHost, device.stream);
                    (void)cudaStreamSynchronize(device.stream);
                    if (dump_layers) {
                        std::fprintf(stderr,
                                     "[sdump-layer] step=%llu slot=%d continuation_hidden=%016llx\n",
                                     static_cast<unsigned long long>(dump_step), slot,
                                     static_cast<unsigned long long>(fnv(part.data(), part.size())));
                    }
                    all.insert(all.end(), part.begin(), part.end());
                }
                const char* const file_step = std::getenv("NINFER_STATE_FILE_STEP");
                const bool file_step_match =
                    file_step == nullptr ||
                    std::strtoull(file_step, nullptr, 10) == dump_step;
                if (const char* const prefix = std::getenv("NINFER_STATE_FILE_PREFIX");
                    prefix != nullptr && file_step_match) {
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s.s%llu.slot%d.bin", prefix,
                                  static_cast<unsigned long long>(dump_step), slot);
                    if (FILE* file = std::fopen(path, "wb")) {
                        (void)std::fwrite(all.data(), 1, all.size(), file);
                        (void)std::fclose(file);
                    }
                }
                char name[64];
                std::snprintf(name, sizeof(name), "image_slot%d", slot);
                std::fprintf(stderr, "[sdump] step=%llu %s hash=%016llx bytes=%zu\n",
                             static_cast<unsigned long long>(dump_step), name,
                             static_cast<unsigned long long>(fnv(all.data(), all.size())),
                             all.size());
                std::fflush(stderr);
            }
            const std::size_t tail_bytes = decoder->text_kv.qsa_tail_bytes();
            if (tail_bytes != 0) {
                static std::unique_ptr<DeviceBuffer> dump_tail;
                if (!dump_tail || dump_tail->bytes < tail_bytes) {
                    dump_tail = std::make_unique<DeviceBuffer>(tail_bytes);
                }
                decoder->text_kv.copy_qsa_tail_to(dump_tail->p, device.stream);
                dump_device("qsa_tail", dump_tail->p, tail_bytes);
            }
            if (ple != nullptr && ple->present()) {
                const auto snapshot = ple->stage().export_slot(
                    static_cast<std::int32_t>(active_sequence(lanes[0]).lane),
                    device.execution_view());
                std::fprintf(stderr,
                             "[sdump] step=%llu ple_history hash=%016llx bytes=%zu tail=%d started=%d\n",
                             static_cast<unsigned long long>(dump_step),
                             static_cast<unsigned long long>(
                                 fnv(snapshot.history.data(), snapshot.history.size())),
                             snapshot.history.size(), snapshot.tail, int(snapshot.started));
                std::fflush(stderr);
            }
            {
                auto& tables = decoder->text_kv.execution_tables();
                const Tensor& score = tables.page_score_matrix();
                const Tensor& peak = tables.page_score_peak_matrix();
                const Tensor& recent = tables.page_score_recent_matrix();
                dump_device("page_score", score.data, score.bytes());
                dump_device("page_score_peak", peak.data, peak.bytes());
                dump_device("page_score_recent", recent.data, recent.bytes());
            }
        }
        if (o1_replay) {
            if (o1_debug_on) {
                static std::uint64_t replays = 0;
                std::fprintf(stderr, "[o1k] replay %llu: armed step was dirty on %u routes\n",
                             static_cast<unsigned long long>(++replays), step_verdict);
                std::fflush(stderr);
            }
            const StateImageSelectors selectors = state_selectors(active_sequence(lanes[0]));
            state_images->copy_slot(state_store->physical_slot(*o1_step_image), selectors.source,
                                    device.stream);
            if (o1_qsa_tail_snapshot) {
                decoder->text_kv.copy_qsa_tail_from(o1_qsa_tail_snapshot->p, device.stream);
            }
            if (o1_index_state_on && o1_index_snapshot) {
                auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
                if (stream_runtime != nullptr && stream_runtime->enabled()) {
                    stream_runtime->copy_index_snapshot_from(o1_index_snapshot->p, device.stream);
                }
            }
            if (o1_kv_meta_on && o1_kv_meta_snapshot) {
                auto& tables = decoder->text_kv.execution_tables();
                const Tensor& score = tables.page_score_matrix();
                const Tensor& peak  = tables.page_score_peak_matrix();
                const Tensor& recent = tables.page_score_recent_matrix();
                const auto* in = static_cast<const std::byte*>(o1_kv_meta_snapshot->p);
                core::copy_bytes(score.data, in, score.bytes(),
                                 core::TransferDirection::DeviceToDevice, device.stream);
                core::copy_bytes(peak.data, in + score.bytes(), peak.bytes(),
                                 core::TransferDirection::DeviceToDevice, device.stream);
                core::copy_bytes(recent.data, in + score.bytes() + peak.bytes(), recent.bytes(),
                                 core::TransferDirection::DeviceToDevice, device.stream);
            }
            // The streamed-QSA residency map evolved with the skipped body's resolver calls and is
            // not in StateImage. Restoring a snapshot of it is not enough (a slot it names may
            // hold bytes the skipped body uploaded for another block), so put the map back to the
            // cold state: the replay's resolver then uploads its read set again from the host-tier
            // window, which is authoritative for those blocks.
            {
                auto* stream_runtime = decoder->text_kv.qsa_stream_runtime();
                if (stream_runtime != nullptr && stream_runtime->enabled()) {
                if (o1_qsa_full_on &&
                        o1_qsa_stream_snapshot) {
                        stream_runtime->copy_replay_snapshot_from(o1_qsa_stream_snapshot->p,
                                                                  device.stream);
                    } else {
                        stream_runtime->reset_replay_state(device.stream);
                    }
                }
            }
            device.synchronize();
            execution::o1_arm_skip(false);
            execution::step_miss_reset();
            // The captured body took the skip path; a replay must execute the eager fetch path
            // with the exact round envelope (not the graph profile's wider resource envelope).
            execution::ordinary_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                             exact_envelope, nullptr);
            device.synchronize();
            if (execution::step_miss_read() != 0) {
                throw std::logic_error("O1 replay ran dirty on the normal path");
            }
        }
        execution::o1_arm_skip(false);
        // The next step may skip only if this one ended clean - including the replay, when there was
        // one. Without this the arm never rises and the skip is dead code that measures nothing.
        if (execution::o1_skip_requested()) {
            o1_last_clean = step_verdict == 0;
        }
        timing.end_wait();

        // port (sm_89): O1's step verdict, read where the step already pays for a synchronise. A
        // nonzero count means some layer of this step dropped routes - exactly the case a predicted
        // skip cannot resolve without replaying the token.
        {
            static std::uint64_t steps = 0, dirty = 0, routes = 0, skipped = 0;
            if (o1_debug_on) {
                std::fprintf(stderr, "[o1s] step=%llu verdict=%u armed=%d token=%d\n",
                             static_cast<unsigned long long>(steps + 1), step_verdict,
                             int(o1_armed), int(ordinary_host_egress->sampled_tokens[0]));
                std::fflush(stderr);
            }
            if (o1_armed) { ++skipped; }
            if (step_verdict != 0) {
                ++dirty;
                routes += step_verdict;
            }
            if (++steps % 64 == 0) {
                std::fprintf(stderr, "[o1t] steps=%llu dirty=%llu routes=%llu skipped=%llu\n",
                             static_cast<unsigned long long>(steps),
                             static_cast<unsigned long long>(dirty),
                             static_cast<unsigned long long>(routes),
                             static_cast<unsigned long long>(skipped));
                std::fflush(stderr);
            }
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = active_sequence(lanes[row]);
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            const TokenId token        = ordinary_host_egress->sampled_tokens[row];
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            sequence.text_kv_valid = base_E + 1;
            commit_sequence_kv(sequence, sequence.text_kv_valid, 0);
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            sequence.prefix_digests.append_generated(std::span<const TokenId>(&token, 1),
                                                     sequence.rope_delta);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        const auto ph_end = Clock::now();
        if (token_phase) {
            const auto ms = [](auto from, auto to) {
                return std::chrono::duration<double, std::milli>(to - from).count();
            };
            static double sums[6] = {};
            static std::uint64_t phase_rounds = 0;
            sums[0] += ph_outside_ms;                    // previous return -> this entry (engine leg)
            sums[1] += ms(ph_entry, ph_after_ple);       // PLE stage (or eager pass start)
            sums[2] += ms(ph_after_ple, ph_after_launch); // graph launch / eager body submit
            sums[3] += ms(ph_after_launch, ph_after_sync); // device synchronise
            sums[4] += ms(ph_after_sync, ph_end);        // bookkeeping after the sync
            sums[5] += ms(ph_entry, ph_end);             // whole round inside this function
            if (++phase_rounds % 8 == 0) {
                std::fprintf(stderr,
                             "[tphase] outside=%.2f ple=%.2f launch=%.2f sync=%.2f book=%.2f "
                             "round=%.2f ms\n",
                             sums[0] / 8.0, sums[1] / 8.0, sums[2] / 8.0, sums[3] / 8.0,
                             sums[4] / 8.0, sums[5] / 8.0);
                std::fflush(stderr);
                for (double& value : sums) { value = 0.0; }
            }
        }
        phase_last_return = ph_end;
        return runtime::BatchedGeneratedRound{
            .tokens =
                std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(), lanes.size()),
            .timing = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_mtp_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("MTP batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            backend_kv_addresses->bound_row(*sequence.kv->backend) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier ||
            sequence.mtp_draft_count > draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    // P0: choose one decode window for the whole batch. A lane opts toward the narrow frame when
    // its policy says so; a strict majority wins, so a single lane keeps its own choice while mixed
    // batches stay on the wide frame. The narrow frame is eager-only; the captured family keeps
    // covering the configured wide window.
    const bool adaptive = adaptive_draft_window != 0 && io.mtp_decode_low.has_value();
    std::uint32_t chosen_window = draft_window;
    if (adaptive) {
        std::size_t low_votes = 0;
        for (const std::uint32_t lane : lanes) {
            if (requests[lane].mtp_adaptive_window == adaptive_draft_window) { ++low_votes; }
        }
        if (low_votes * 2 > lanes.size()) { chosen_window = adaptive_draft_window; }
    }
    if (chosen_window != draft_window && chosen_window != adaptive_draft_window) {
        throw std::logic_error("MTP adaptive window is not one of the planned frames");
    }
    text_arch::MtpDecodeState* mtp_frame = &*io.mtp_decode;
    if (chosen_window == adaptive_draft_window) {
        if (!io.mtp_decode_low) { throw std::logic_error("MTP adaptive frame is missing"); }
        mtp_frame = &*io.mtp_decode_low;
    }
    const std::uint32_t width = chosen_window + 1U;
    // P1: the tier-0 proposal head is cached only as a prefix of an identity-row head
    // (token_ids==null). With a mapped proposal head the whole vocabulary mapping would be
    // needed, so the opt-in stays on the full head and the merged Round graph is not refused.
    const execution::LinearParameters* const tier0_head =
        execution::mtp_tier0_proposal_head(parameters);
    const std::uint32_t tier0_rows = execution::mtp_tier0_vocab_rows();
    const bool tier0_eligible =
        execution::mtp_tier0_vocab_enabled() &&
        tier0_head != nullptr && tier0_head->weight.qdata != nullptr &&
        static_cast<std::size_t>(tier0_rows) <
            static_cast<std::size_t>(parameters.model.resources().public_token_count);
    bool tier0_active = tier0_eligible;
    if (tier0_active) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (requests[lanes[row]].mtp_tier0_hold != 0) {
                tier0_active = false;
                break;
            }
        }
    }

    // NINFER_MTP_SPEC_COST_PROBS=1: pinned destination for this round's proposal_q read-back.
    // Allocated here, before any submit, so a first-use cudaMallocHost never runs while the round
    // graph is in flight. A refused allocation disables the probability path for this Program
    // (the policy falls back to the per-position rule) instead of failing the request.
    // Only when the cost-aware policy actually runs this round: the switch without a planned low
    // frame, or a loop request under the shared loop guard, must not pay for an unused copy.
    const bool spec_cost_probs_active =
        mtp_spec_cost_probs_enabled() && adaptive_draft_window != 0 &&
        !(execution::loop_extra_pass_rows() > 0 &&
          std::getenv("NINFER_MTP_ADAPTIVE_LOOP") == nullptr);
    if (spec_cost_probs_active && mtp_cost_probs == nullptr && !mtp_cost_probs_unavailable) {
        try {
            mtp_cost_probs_host.emplace(16ULL * kMtpDecodeMaximumDrafts * kMaximumConcurrency *
                                        sizeof(float));
            mtp_cost_probs = static_cast<float*>(mtp_cost_probs_host->data());
        } catch (const std::exception&) {
            mtp_cost_probs_unavailable = true;
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr,
                             "[draft-cost] proposal_q egress disabled: pinned staging allocation "
                             "failed\n");
                std::fflush(stderr);
            }
        }
    }

    const auto started = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeMtpSubmit, nvtx::Category::Mtp,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* round  = nullptr;
        bool mtp_draft_ran            = false;
        execution::MtpCausalAttentionEnvelopes envelopes =
            mtp_causal_attention_envelopes(maximum_frontier, chosen_window, capacity);
        if (chosen_window == draft_window && use_cuda_graph && !decode_graphs_released &&
            execution::mtp_round_graph_enabled()) {
            const auto batch = static_cast<std::uint32_t>(lanes.size());
            // task-57 P2: the captured round body places its verify routes with the device-only
            // admission/seat kernels. A round whose geometry has no captured profile (capacity
            // fallback at capture) or whose host pre-stage cannot present the planned partition
            // runs the eager body for this whole round.
            // task-70: the graph-churned static set is dropped at the request boundary / prefill
            // reset (see expert_stream.cpp). task-90/task-91: the remaining C2/C4 cross-request
            // drift was an upload source race - HostExpertResidency::arena_image handed upload_one
            // a raw arena slot pointer while fill_parallel's middle phase could overwrite the slot.
            // upload_one now takes a validated snapshot under both tier locks. The captured MTP
            // task-30: the merged Round graph and its placement service are engine defaults for
            // every MTP backend; NINFER_MTP_GRAPH_ROUND=0 is only the split-path opt-out.
            // P1: choose the family whose captured proposal head and tuned rows match this round's
            // controller state. Auto/performance without a hold use the tier-0 family; stable,
            // hold rounds, or a freshly changed mode/rows (before the idle refresh rebuilds the
            // capture) use the full-head family instead of launching a stale proposal pointer.
            DecodeGraphFamily* const round_family =
                tier0_active && tier0_head != nullptr &&
                        speculative_round_tier0_source == tier0_head->weight.qdata &&
                        speculative_round_tier0_rows == tier0_rows &&
                        speculative_round_tier0_graphs.covers(batch, maximum_frontier)
                    ? &speculative_round_tier0_graphs
                    : &speculative_round_graphs;
            if (round_family->covers(batch, maximum_frontier) &&
                execution::spec_verify_device_prepare(parameters, device.stream)) {
                auto& profile = round_family->select(batch, maximum_frontier);
                round         = &round_family->install(profile);
                const bool graph_trace = std::getenv("NINFER_GRAPH_TRACE") != nullptr;
                static bool mtp_graph_warned = false;
                if (graph_trace && !mtp_graph_warned) {
                    mtp_graph_warned = true;
                    std::fprintf(stderr,
                                 "[spec-graph] MTP merged Round graph enabled by default "
                                 "(NINFER_MTP_GRAPH_ROUND=0 opts back to VerifyAccept + eager Draft)\n");
                    std::fflush(stderr);
                }
                if (graph_trace && round_family == &speculative_round_tier0_graphs) {
                    static bool tier0_graph_told = false;
                    if (!tier0_graph_told) {
                        tier0_graph_told = true;
                        std::fprintf(stderr,
                                     "[spec-graph] MTP tier0 merged Round graph selected "
                                     "batch=%u rows=%u\n",
                                     batch, tier0_rows);
                        std::fflush(stderr);
                    }
                } else if (graph_trace && tier0_active) {
                    static bool tier0_fallback_told = false;
                    if (!tier0_fallback_told) {
                        tier0_fallback_told = true;
                        std::fprintf(stderr,
                                     "[spec-graph] tier0 Round graph unavailable for batch=%u; "
                                     "serving the full-head family\n",
                                     batch);
                        std::fflush(stderr);
                    }
                }
                envelopes = mtp_causal_attention_envelopes(profile.max_execution_frontier,
                                                           chosen_window, capacity);
            } else {
                static bool told = false;
                if (!told) {
                    told = true;
                    std::fprintf(stderr,
                                 "[spec-graph] MTP round batch=%u has no captured verify profile / "
                                 "device placement; this round runs eagerly\n",
                                 batch);
                    std::fflush(stderr);
                }
            }
        }

        const bool loop_cd_gating = execution::loop_cd_flag_gating_enabled();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1
                                                    : 0;
            const std::uint32_t extent =
                std::min({sequence.mtp_draft_count, chosen_window, max_by_budget,
                          capacity - sequence.execution_frontier - 1});
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < chosen_window; ++j) {
                mtp_host_ingress->current_drafts[row * chosen_window + j] =
                    j < extent ? sequence.mtp_drafts[j] : sequence.ledger.back();
            }
            // Loop dual-coda sticky gate, one flag per verify column in flat b*width+t order:
            // column 0 is the anchor (the ledger already holds it, so its flag is the ledger's
            // sticky state); column c is candidate draft c-1 and closes the gate at the first
            // think_end token, sticky for the rest of the rectangle (the same per-token rule as
            // prefill's loop_cd_fill_omega). Not gated (or T=1 bypass): every column stays zero.
            const auto& loop_now = ninfer::loop::loop_adapter();
            bool loop_closed     = loop_cd_gating && execution::loop_cd_sticky_seen(
                                                        sequence.ledger.data(), sequence.ledger.size());
            mtp_host_ingress->loop_cd_flags[row * width] = loop_closed ? 1.0F : 0.0F;
            for (std::uint32_t column = 1; column < width; ++column) {
                const TokenId token = column - 1 < extent ? sequence.mtp_drafts[column - 1]
                                                          : sequence.ledger.back();
                loop_closed =
                    loop_cd_gating &&
                    ninfer::loop::loop_think_step(loop_closed, static_cast<std::int64_t>(token),
                                                  loop_now.think_start_id, loop_now.think_end_id);
                mtp_host_ingress->loop_cd_flags[row * width + column] = loop_closed ? 1.0F : 0.0F;
            }
            for (std::uint32_t j = 0; j < width; ++j) {
                const std::uint32_t position = frontier + std::min(j, extent);
                mtp_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "MTP batch RoPE position") + sequence.rope_delta;
            }
            mtp_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            mtp_host_ingress->mtp_kv_table_rows[row] =
                backend_kv_addresses->bound_row(*sequence.kv->backend);
            const StateImageSelectors selectors            = state_selectors(sequence);
            mtp_host_ingress->state_source_slots[row]      = selectors.source;
            mtp_host_ingress->state_destination_slots[row] = selectors.destination;
            mtp_host_ingress->ple_slots[row]               = static_cast<std::int32_t>(sequence.lane);
            mtp_host_ingress->rope_deltas[row]             = sequence.rope_delta;
            mtp_host_ingress->sampling[row]                = request.sampling_host;
            mtp_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            mtp_host_ingress->verify_masks[row]            = bind_verify_mask(masks, row);
            if (const char* probe = std::getenv("NINFER_VERIFY_INGRESS_PROBE")) {
                static bool told = false;
                if (!told) {
                    told = true;
                    std::fprintf(stderr,
                                 "[ingress %s] %s row=%zu anchor=%d frontier=%d extent=%d vslots=%d "
                                 "src=%d dst=%d text_row=%d rope_delta=%d temp=%.3f top_k=%d "
                                 "top_p=%.3f mask=%p\n",
                                 probe, "mtp", row, mtp_host_ingress->anchors[row], int(frontier),
                                 int(extent), mtp_host_ingress->target_valid_columns[row],
                                 mtp_host_ingress->state_source_slots[row],
                                 mtp_host_ingress->state_destination_slots[row],
                                 mtp_host_ingress->text_kv_table_rows[row],
                                 mtp_host_ingress->rope_deltas[row],
                                 double(request.sampling_host.temperature),
                                 int(request.sampling_host.top_k),
                                 double(request.sampling_host.top_p),
                                 mtp_host_ingress->sampling[row].mask.words);
                    std::fflush(stderr);
                }
            }
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1,
                                      std::min(capacity, frontier + extent + chosen_window));
        }

        const GdnReplayRecords* round_replay_records =
            replay_records ? &*replay_records : nullptr;
        if (chosen_window != draft_window) {
            if (!replay_records_low) {
                throw std::logic_error("MTP adaptive frame has no low-width ReplaySSM records");
            }
            round_replay_records = &*replay_records_low;
        }
        std::vector<std::vector<std::byte>> mtp_qsa_tail_snapshots;
        execution::MtpBatchContext schedule_state{{device, parameters, work, state_images->linear(),
                                                   round_replay_records, io,
                                                   prefill_hidden, prefill_chunk, proposal_head,
                                                   ple.get(), draft_conf},
                                                   decoder->text_kv,
                                                   *decoder->mtp_cache(),
                                                   *mtp_frame,
                                                  *mtp_host_ingress,
                                                  *mtp_host_egress,
                                                  state_images->continuation_hidden_store(),
                                                  &mtp_qsa_tail_snapshots,
                                                  state_images->continuation_hidden_slot_stride_bytes(),
                                                  tier0_active};

        mark_workspace_usage(workspace_plan.mtp_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const auto extent = static_cast<std::size_t>(mtp_host_ingress->current_extents[row]);
            (void)fill_grammar_mask(masks, row,
                                    {active_sequence(lanes[row]).mtp_drafts.data(), extent});
        }
        UploadServerRound upload_server_round;
        if (round != nullptr) {
            auto* qsa_runtime = decoder->text_kv.qsa_stream_runtime();
            if (qsa_runtime != nullptr && qsa_runtime->enabled()) {
                std::vector<std::int32_t> qsa_rows(lanes.size());
                std::vector<std::int32_t> qsa_first(lanes.size());
                std::vector<std::int32_t> qsa_last(lanes.size());
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const std::int32_t extent = std::max(
                        0, std::min(static_cast<std::int32_t>(mtp_host_ingress->current_extents[row]),
                                    static_cast<std::int32_t>(chosen_window)));
                    qsa_rows[row] = mtp_host_ingress->text_kv_table_rows[row];
                    qsa_first[row] = mtp_host_ingress->base_frontiers[row];
                    qsa_last[row] = mtp_host_ingress->base_frontiers[row] + extent;
                }
                if (!pre_pin_qsa_verify(qsa_runtime, qsa_rows.data(), qsa_first.data(),
                                        qsa_last.data(),
                                        lanes.size(), device.stream)) {
                    round = nullptr;
                    static bool told = false;
                    if (!told) {
                        told = true;
                        std::fprintf(stderr,
                                     "[spec-graph] QSA host-tier window cannot hold the verify visible "
                                     "prefix; this MTP round runs eagerly (demand paging)\n");
                        std::fflush(stderr);
                    }
                }
            }
        }
        // P4.2d: the captured MTP round opens its PLE verify window from the Host side of the graph
        // boundary. Every id it needs is already in this round's Host ingress (anchors, drafts,
        // extents), so stage the window here, outside the launch; the body's target_verify and
        // target_accept then only read the staged window and queue the device commits.
        if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
            // task-57 P2y: cross-request state probe — the text layer 0 and draft-block stream
            // static sets / capacities at the top of every (batch-1) round, graph and eager alike.
            const auto state_of = [&](const char* tag, const void* moe_ptr) {
                const auto* moe = static_cast<const execution::RoutedMoeParameters*>(moe_ptr);
                if (moe == nullptr || moe->stream == nullptr || !moe->stream->split_banks()) { return; }
                auto* s = moe->stream.get();
                const auto set = s->split_set_host(execution::ExpertMatrixRole::Gate);
                std::uint64_t h = 1469598103934665603ULL;
                for (const auto e : set) { h ^= e; h *= 1099511628211ULL; }
                std::uint64_t mh = 1469598103934665603ULL;
                std::size_t ones = 0;
                for (const auto m : s->split_mask_host(execution::ExpertMatrixRole::Gate)) {
                    if (m != 0) { ++ones; }
                    mh ^= static_cast<std::uint32_t>(m);
                    mh *= 1099511628211ULL;
                }
                std::fprintf(stderr,
                             "[spec-mtp] state frontier=%u graph=%d %s bank=%u set=%zu h=%016llx "
                             "mask1=%zu mh=%016llx cap=%u resident=%u\n",
                             maximum_frontier, round != nullptr ? 1 : 0, tag,
                             s->split_bank(execution::ExpertMatrixRole::Gate), set.size(),
                             static_cast<unsigned long long>(h), ones,
                             static_cast<unsigned long long>(mh),
                             s->split_resident_capacity(execution::ExpertMatrixRole::Gate),
                             s->split_resident(execution::ExpertMatrixRole::Gate));
                std::fflush(stderr);
            };
            for (const auto& layer : parameters.text.layers) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn)) {
                    state_of("text0", moe);
                    break;
                }
            }
            if (parameters.mtp.has_value()) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(
                        &parameters.mtp->ffn)) {
                    state_of("mtp", moe);
                }
            }
        }
        if (round != nullptr && execution::o1_take_prefill_rearm()) {
            // A prefill chunk reset the permanent partition; put it back before the round graph
            // reads its tables. ensure(nullptr, ..., 1) takes the host-leg branch and rebases.
            for (const auto& layer : parameters.text.layers) {
                const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                if (moe == nullptr || moe->stream == nullptr) { continue; }
                if (!moe->stream->host_leg_decode(1)) { continue; }
                (void)moe->stream->ensure(nullptr, moe->profile.routed.top_k, 1, device.stream);
            }
        }
        const bool spec_ple_graph = round != nullptr && ple != nullptr && ple->present();
        if (spec_ple_graph) {
            std::vector<std::int32_t> ids(lanes.size() * width);
            std::vector<std::int32_t> slots(lanes.size());
            std::vector<std::uint32_t> live(lanes.size());
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const std::int32_t extent = std::max(
                    0, std::min(static_cast<std::int32_t>(mtp_host_ingress->current_extents[row]),
                                static_cast<std::int32_t>(chosen_window)));
                const std::int32_t anchor = mtp_host_ingress->anchors[row];
                for (std::uint32_t column = 0; column < width; ++column) {
                    std::int32_t token = anchor;
                    if (column >= 1 && column <= static_cast<std::uint32_t>(extent)) {
                        token = mtp_host_ingress->current_drafts[static_cast<std::size_t>(row) *
                                                                    chosen_window +
                                                                 (column - 1)];
                    }
                    ids[row * width + column] = token;
                }
                slots[row] = mtp_host_ingress->ple_slots[row];
                live[row]  = static_cast<std::uint32_t>(extent + 1);
            }
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(ids.data(), ids.size()),
                .slots         = std::span<const std::int32_t>(slots.data(), slots.size()),
                .valid_columns = std::span<const std::uint32_t>(live.data(), live.size()),
                .tokens        = static_cast<std::int32_t>(width)};
            ple->stage().set_capture_embedding(true);
            ple->stage().begin(window, device.execution_view(), /*defer_ready=*/false);
            ple->window_opened(static_cast<std::int32_t>(width), /*deferred=*/true);
        }
        {
            // task-57 P2q: target verify + accept is the captured body (VerifyAccept); the
            // alignment / autoregressive draft pass runs as a second eager body call (Draft) so the
            // captured family can be the verify+accept alone (P2m isolation experiment).
            if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
                std::fprintf(stderr, "[spec-mtp] round batch=%zu frontier=%u graph=%d\n",
                             lanes.size(), maximum_frontier, round != nullptr ? 1 : 0);
                // task-70 probe: the anchor and the drafts this round verifies (first row only),
                // so a graph-vs-eager trace can tell whether the divergence is in the prefill's
                // proposal already or in the verify/accept round itself.
                std::fprintf(stderr,
                             "[spec-mtp] round-in row0 lane=%u anchor=%d extent=%d "
                             "drafts=%d,%d,%d,%d state_src=%d state_dst=%d text_row=%d mtp_row=%d\n",
                             lanes[0],
                             mtp_host_ingress->anchors[0], mtp_host_ingress->current_extents[0],
                             mtp_host_ingress->current_drafts[0], mtp_host_ingress->current_drafts[1],
                             mtp_host_ingress->current_drafts[2], mtp_host_ingress->current_drafts[3],
                             mtp_host_ingress->state_source_slots[0],
                             mtp_host_ingress->state_destination_slots[0],
                             mtp_host_ingress->text_kv_table_rows[0],
                             mtp_host_ingress->mtp_kv_table_rows[0]);
                std::fflush(stderr);
            }
            // task131/task30: the merged Round capture is the default: verify + accept +
            // alignment/AR draft in one graph. The captured body reads no host
            // state back between accept and draft (the draft consumes device tensors only), so the
            // mid-round synchronize and the second eager Draft body are not taken on this path.
            // The switch is refused for MTP QSA / draft-probe combinations, with the same answer in
            // graphs.cpp, so the captured family and the launch always agree. Off or refused, the
            // code in the else branch is the unchanged VerifyAccept + Draft split.
            const bool round_graph =
                round != nullptr && execution::mtp_round_graph_enabled();
            if (round_graph) {
                upload_server_round.start();
                ::SpecVerifyGraphScope verify_scope(true);
                execution::mtp_decode_batch(schedule_state, batch, chosen_window, envelopes, round,
                                            execution::SpeculativePhase::Round);
                mtp_draft_ran = true;
                if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
                    std::fprintf(stderr,
                                 "[spec-mtp] merged round graph queued (verify+accept+draft)\n");
                    std::fflush(stderr);
                }
            } else {
                if (round != nullptr) { upload_server_round.start(); }
                {
                    ::SpecVerifyGraphScope verify_scope(round != nullptr);
                    execution::mtp_decode_batch(schedule_state, batch, chosen_window, envelopes,
                                                round, execution::SpeculativePhase::VerifyAccept);
                }
                if (round != nullptr) {
                    // task-57 P2v: drain the captured verify+accept graph before the eager Draft body
                    // submits its first host-side CUDA API call. Without this barrier the Draft body's
                    // draft-block ffn (columns=4) stopped right after route-select, in
                    // RouteIdsPipeline::issue (the first cudaEventRecord after the graph launch), and
                    // the scheduling pass never returned. Poll rather than block here because this
                    // graph also has doorbell waits fed by the host seat-upload thread.
                    wait_decode_stream(device.stream);
                    // Stop the GPU upload service before the eager Draft body submits its host-side
                    // CUDA work. On WDDM an eager launch made while the server kernel is resident
                    // can block behind the waiting graphics context.
                    upload_server_round.stop();
                    if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
                        std::fprintf(stderr, "[spec-mtp] verify-accept graph completed (synced)\n");
                        std::fflush(stderr);
                    }
                }
                // task-57 P2u: the draft pass is an eager body, not part of the captured verify: run
                // it outside the verify-graph scope. Inside the scope `spec_verify_place` sent the
                // draft block (banks 120-122) to the device-only admit/seat path, which blocked on
                // the seat-upload service (hang in the first decode round after the seat restore);
                // outside the scope the ordinary eager split path runs, as in the eager (no graph)
                // run and the prefill AR step.
                // task-57 P2q diagnostic: NINFER_MTP_SKIP_DRAFT=1 drops the eager draft call to see
                // whether the post-repivot crash lives in the verify+accept half or the draft half.
                if (std::getenv("NINFER_MTP_SKIP_DRAFT") == nullptr) {
                    execution::mtp_decode_batch(schedule_state, batch, chosen_window, envelopes,
                                                nullptr, execution::SpeculativePhase::Draft);
                    mtp_draft_ran = true;
                }
            }
        }
        // NINFER_MTP_SPEC_COST_PROBS=1: read this round's raw proposal_q ([16, chosen_window,
        // batch] FP32: the top-16 candidate probabilities per draft step and row) back to pinned
        // host memory. Enqueued on the round's stream after the draft launch and before the single
        // existing round wait, so it rides that completion with no extra host synchronize.
        const bool spec_cost_probs_ready =
            spec_cost_probs_active && mtp_cost_probs != nullptr && mtp_draft_ran &&
            chosen_window != 0 && batch > 0;
        if (spec_cost_probs_ready) {
            const std::size_t prob_bytes = std::size_t{16} * chosen_window *
                                           static_cast<std::size_t>(batch) * sizeof(float);
            core::copy_bytes(mtp_cost_probs, mtp_frame->proposal_q.data, prob_bytes,
                             core::TransferDirection::DeviceToHost, device.stream);
        }
        if (spec_ple_graph) { ple->stage().set_capture_embedding(false); }
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            wait_decode_stream(device.stream);
        }
        timing.end_wait();
        upload_server_round.stop();
        if (ple != nullptr && ple->present() && ple->window_deferred()) {
            // The captured accept queued the per-layer PLE device commits; finish the Host half
            // (hash tail + stage end) now that the licensed counts are on the Host.
            std::array<std::uint32_t, kMaximumConcurrency> accepted{};
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                accepted[row] = static_cast<std::uint32_t>(mtp_host_egress->licensed_counts[row]);
            }
            ple->finish_verify_after_graph(
                std::span<const std::uint32_t>(accepted.data(), lanes.size()),
                device.execution_view());
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(chosen_window) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (tier0_eligible) {
                // Tune first using the rows the round was launched with; the new rows take effect
                // for the next call, never for the hold classification of these already-produced
                // tokens. An explicit NINFER_MTP_TIER0_ROWS override locks the tuner off.
                execution::observe_mtp_tier0_tokens(
                    row_tokens.data(), row_tokens.size(),
                    static_cast<std::uint32_t>(parameters.model.resources().public_token_count));
                bool needs_full_head = false;
                for (const TokenId token : row_tokens) {
                    if (static_cast<std::uint32_t>(token) >= tier0_rows) {
                        needs_full_head = true;
                        break;
                    }
                }
                if (needs_full_head) {
                    const std::uint32_t previous_hold = request.mtp_tier0_hold;
                    request.mtp_tier0_hold = execution::mtp_tier0_hold_rounds();
                    if (previous_hold == 0 && std::getenv("NINFER_MTP_TIER0_LOG") != nullptr) {
                        std::fprintf(stderr, "[mtp-tier0] hold set rounds=%u row=%zu\n",
                                     request.mtp_tier0_hold, row);
                        std::fflush(stderr);
                    }
                } else if (request.mtp_tier0_hold != 0) {
                    --request.mtp_tier0_hold;
                    if (request.mtp_tier0_hold == 0 &&
                        std::getenv("NINFER_MTP_TIER0_LOG") != nullptr) {
                        std::fprintf(stderr, "[mtp-tier0] hold cleared row=%zu\n", row);
                        std::fflush(stderr);
                    }
                }
            }
            if (std::getenv("NINFER_SPEC_TRACE") != nullptr) {
                std::fprintf(stderr,
                             "[spec-mtp] round-out row=%zu frontier=%u count=%d accepted=%d "
                             "tokens=%d,%d,%d,%d\n",
                             row, base_E, count_i, accepted_i,
                             count_i > 0 ? static_cast<int>(row_tokens[0]) : -1,
                             count_i > 1 ? static_cast<int>(row_tokens[1]) : -1,
                             count_i > 2 ? static_cast<int>(row_tokens[2]) : -1,
                             count_i > 3 ? static_cast<int>(row_tokens[3]) : -1);
                std::fflush(stderr);
            }
            const std::uint32_t pcur =
                static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (pcur == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += pcur;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            // Top-1 probability per draft step for this row (the greedy draft token's probability;
            // proposal_q already carries the full-vocabulary softmax probabilities).
            std::array<float, kMtpDecodeMaximumDrafts> row_draft_probs{};
            int row_draft_prob_count = 0;
            if (spec_cost_probs_ready) {
                row_draft_prob_count = static_cast<int>(chosen_window);
                for (int j = 0; j < row_draft_prob_count; ++j) {
                    const float* const candidate_probs =
                        mtp_cost_probs +
                        (row * static_cast<std::size_t>(chosen_window) +
                         static_cast<std::size_t>(j)) *
                            16U;
                    float top1 = candidate_probs[0];
                    for (int c = 1; c < 16; ++c) {
                        if (candidate_probs[c] > top1) { top1 = candidate_probs[c]; }
                    }
                    row_draft_probs[static_cast<std::size_t>(j)] = top1;
                }
            }
            MtpCostWindowPolicy& spec_cost =
                mtp_spec_cost_persist_enabled() ? mtp_spec_cost_lanes[lanes[row]]
                                                : request.mtp_spec_cost;
            mtp_adaptive_observe(request, lanes[row], spec_cost, draft_window,
                                 adaptive_draft_window, chosen_window, seconds, pcur,
                                 accepted_i > 0 ? static_cast<std::uint32_t>(accepted_i) : 0U,
                                 static_cast<long long>(base_E),
                                 spec_cost_probs_ready ? row_draft_probs.data() : nullptr,
                                 spec_cost_probs_ready ? row_draft_prob_count : 0);
            request.pending = PendingCandidate{
                .kind          = PendingKind::Speculative,
                .base_E        = base_E,
                .base_S        = base_S,
                .prompt_tokens = 0,
                .produced      = static_cast<std::uint32_t>(count_i),
                .mtp_window    = chosen_window,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_dflash_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeDFlashRound, nvtx::Category::DFlash,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    // Where a speculative round stops. The worker's hang report says only "decode round", and every
    // step below either submits GPU work or waits for it, so the last marker printed names the step
    // that never returned. Off unless NINFER_SPEC_TRACE is set.
    const bool spec_trace = std::getenv("NINFER_SPEC_TRACE") != nullptr;
    const auto trace      = [spec_trace](const char* what) {
        if (!spec_trace) { return; }
        std::fprintf(stderr, "[spec] %s\n", what);
        std::fflush(stderr);
    };
    trace("enter");
    if (!is_masked_draft_backend(speculative_backend) || !io.dflash_decode || !dflash) {
        throw std::logic_error("DFlash batch execution requires the DFlash backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DFlash batch membership is invalid");
    }

    const std::uint32_t width           = draft_window + 1U;
    std::uint32_t maximum_frontier      = 0;
    std::uint32_t maximum_target_tokens = 1;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("DFlash batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            sequence.execution_frontier >= capacity ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            sequence.dflash_context_frontier > sequence.execution_frontier ||
            sequence.execution_frontier - sequence.dflash_context_frontier > width ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier) {
            std::fprintf(stderr,
                         "[dflash-ready] row=%zu lane=%u frontier=%u capacity=%u text_valid=%u "
                         "dflash_context=%u width=%u ledger_frontier=%u ledger_size=%zu "
                         "prefix_identity=%zu prefix_digests=%zu lifecycle=%d budget=%u\n",
                         row, lane, sequence.execution_frontier, capacity, sequence.text_kv_valid,
                         sequence.dflash_context_frontier, width, sequence.ledger_frontier,
                         sequence.ledger.size(), sequence.prefix_identity.size(),
                         sequence.prefix_digests.size(), static_cast<int>(request.lifecycle),
                         budgets[row].generated_tokens_remaining);
            std::fflush(stderr);
            throw std::logic_error("DFlash batch row is not decode-ready");
        }
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1U
                                                : 0U;
        const std::uint32_t extent =
            std::min({draft_window, max_by_budget, capacity - sequence.execution_frontier - 1U});
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
        maximum_target_tokens =
            std::max(maximum_target_tokens, sequence.execution_frontier + extent + 1U);
    }

    // P1: the eager DFlash2 draft can propose from the cached prefix of the target output head.
    // The same prefix head is shared with MTP; a lane that has produced a token outside the prefix
    // holds the batch on the full head for a few rounds (see the resolution below).
    const std::uint32_t tier0_rows = execution::mtp_tier0_vocab_rows();
    const bool tier0_eligible =
        execution::mtp_tier0_vocab_enabled() &&
        !(parameters.proposal && parameters.proposal->token_ids.has_value()) &&
        static_cast<std::size_t>(tier0_rows) <
            static_cast<std::size_t>(parameters.model.resources().public_token_count);
    bool dflash_tier0_active = tier0_eligible;
    if (dflash_tier0_active) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (requests[lanes[row]].mtp_tier0_hold != 0) {
                dflash_tier0_active = false;
                break;
            }
        }
    }

    const auto started = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeDFlashSubmit, nvtx::Category::DFlash,
                             static_cast<std::uint64_t>(lanes.size()));
        bool constrained = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            grammar_dead_positions[row] = 0;
            constrained |= masks && masks->constrained(row);
        }
        // P4.2d: the DFlash2 draft phase (pack-native context append + proposal) stays eager; the
        // Finish phase now carries target verify + accept and is the captured graph.
        DecodeGraphExecutable* forward       = nullptr;
        DecodeGraphExecutable* finish        = nullptr;
        execution::DFlashEnvelopes envelopes = dflash_envelopes(maximum_frontier, draft_window);
        ops::CausalAttentionExecutionEnvelope target_envelope{1, maximum_target_tokens};

        const bool loop_cd_gating = execution::loop_cd_flag_gating_enabled();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1U
                                                    : 0U;
            const std::uint32_t extent =
                std::min({draft_window, max_by_budget, capacity - frontier - 1U});
            dflash_host_ingress->anchors[row] = sequence.ledger.back();
            dflash_host_ingress->execution_frontiers[row] =
                checked_i32(frontier, "DFlash batch frontier");
            dflash_host_ingress->context_frontiers[row] =
                checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
            dflash_host_ingress->proposal_valid_columns[row] = static_cast<std::int32_t>(width);
            dflash_host_ingress->proposal_extents[row]       = static_cast<std::int32_t>(extent);
            dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            for (std::uint32_t column = 0; column < width; ++column) {
                const std::uint32_t position = frontier + std::min(column, extent);
                dflash_host_ingress->target_rope_positions[row * width + column] =
                    checked_i32(position, "DFlash target RoPE position") + sequence.rope_delta;
            }
            // Loop dual-coda sticky gate: the anchor column is the ledger's sticky state. The
            // candidate columns are not known on the Host yet (the proposal runs on the device in
            // Forward), so they start at the anchor state and are refined from the host drafts
            // once the draft handoff is ready, before the Finish launch reads them.
            const float loop_anchor_flag =
                loop_cd_gating && execution::loop_cd_sticky_seen(sequence.ledger.data(),
                                                                 sequence.ledger.size())
                    ? 1.0F
                    : 0.0F;
            for (std::uint32_t column = 0; column < width; ++column) {
                dflash_host_ingress->loop_cd_flags[row * width + column] = loop_anchor_flag;
            }
            dflash_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            dflash_host_ingress->dflash_kv_table_rows[row] =
                sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
            dflash_host_ingress->active_lanes[row]       = static_cast<std::int32_t>(sequence.lane);
            const StateImageSelectors selectors          = state_selectors(sequence);
            dflash_host_ingress->state_source_slots[row] = selectors.source;
            dflash_host_ingress->state_destination_slots[row] = selectors.destination;
            dflash_host_ingress->ple_slots[row] = static_cast<std::int32_t>(sequence.lane);
            dflash_host_ingress->sampling[row]                = request.sampling_host;
            dflash_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            dflash_host_ingress->verify_masks[row]            = bind_verify_mask(masks, row);
            if (const char* probe = std::getenv("NINFER_VERIFY_INGRESS_PROBE")) {
                static bool told = false;
                if (!told) {
                    told = true;
                    std::fprintf(stderr,
                                 "[ingress %s] %s row=%zu anchor=%d frontier=%d extent=%d vslots=%d "
                                 "src=%d dst=%d text_row=%d ctx_frontier=%d rope_delta=%d temp=%.3f "
                                 "top_k=%d top_p=%.3f mask=%p\n",
                                 probe, "dflash2", row, dflash_host_ingress->anchors[row],
                                 int(frontier), int(extent),
                                 dflash_host_ingress->target_valid_columns[row],
                                 dflash_host_ingress->state_source_slots[row],
                                 dflash_host_ingress->state_destination_slots[row],
                                 dflash_host_ingress->text_kv_table_rows[row],
                                 dflash_host_ingress->context_frontiers[row],
                                 sequence.rope_delta, double(request.sampling_host.temperature),
                                 int(request.sampling_host.top_k),
                                 double(request.sampling_host.top_p),
                                 dflash_host_ingress->sampling[row].mask.words);
                    std::fflush(stderr);
                }
            }
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1U,
                                      backend_kv_cache() ? frontier : 0U);
        }

        trace("ingress");
        // NINFER_SPEC_ROUND_TIMING: host-side clock stamps for the DFlash2 round boundary. This is
        // deliberately outside the captured body; it distinguishes Forward queue, Finish prepare,
        // draft handoff, QSA pre-pin, PLE staging, graph launch and the final device wait.
        const bool round_timing = std::getenv("NINFER_SPEC_ROUND_TIMING") != nullptr;
        const auto round_timing_start = Clock::now();
        static std::uint64_t round_timing_next = 0;
        const std::uint64_t round_timing_id = round_timing_next++;
        const auto round_stamp = [&](const char* what) {
            if (!round_timing) { return; }
            const double ms =
                std::chrono::duration<double, std::milli>(Clock::now() - round_timing_start).count();
            std::fprintf(stderr, "[spec-round] id=%llu graph=%d what=%s ms=%.3f\n",
                         static_cast<unsigned long long>(round_timing_id),
                         finish != nullptr ? 1 : 0, what, ms);
            std::fflush(stderr);
        };
        // task-80: per-stage host/GPU wall split around the captured Finish body. The existing
        // NINFER_SPEC_ROUND_TIMING stamps give cumulative points; this line isolates the
        // captured-only host steps (spec_verify_device_prepare, QSA pre-pin, PLE stage, upload
        // server, graph launch, device wait) and also works for the eager arm (prepare/PLE zero).
        const bool capture_timing = std::getenv("NINFER_DFLASH_CAPTURE_TIMING") != nullptr;
        const auto capture_ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        double capture_prepare_ms = 0.0;
        double capture_prepin_ms  = 0.0;
        double capture_ple_ms     = 0.0;
        double capture_upload_start_ms = 0.0;
        double capture_launch_ms  = 0.0;
        double capture_wait_ms    = 0.0;
        double capture_upload_stop_ms = 0.0;
        round_stamp("ingress");
        execution::DFlashBatchContext schedule_state{
            {device, parameters, work, state_images->linear(),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, ple.get(), draft_conf, tree16_scratch_headroom_bytes},
            decoder->text_kv,
            *dflash,
            *io.dflash_decode,
            *dflash_host_ingress,
            *dflash_host_egress,
            state_images->continuation_hidden_store(),
            dflash_draft_handoff->tokens(),
            dflash_draft_handoff->ready,
            state_images->continuation_hidden_slot_stride_bytes()};
        schedule_state.dflash_tier0_active = dflash_tier0_active;

        mark_workspace_usage(workspace_plan.dflash_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        // T16 task-86: clear the host-only EV pending table for this round (no device work). The
        // Finish pass records a lane's staged tree width T only when the tree verifier actually
        // ran; the row loop below feeds observe() using the round's measured seconds + accepted_i.
        execution::tree16_ev_round_begin();
        execution::dflash_decode_batch(schedule_state, batch, draft_window, envelopes,
                                       target_envelope, forward,
                                       execution::SpeculativePhase::Forward);
        trace("forward");
        round_stamp("forward_queued");
        // The Finish graph's host pre-stage (partition rebase, admission seed and its final stream
        // sync) depends only on state the target layers own. DFlash2 Forward is the draft-only
        // pack pass and does not touch those target streams, so queue it first and let the host
        // prepare while the draft pass runs on the GPU. The prepare's stream sync also publishes
        // the draft D2H copy, so the handoff wait below is already satisfied. Forward keeps the
        // exact frontier envelope; only Finish widens to the captured profile.
        // ---- Tree-16 task-65: tree-eligible rounds bypass the Finish graph ---------------------
        // With CUDA Graph on, DFlash2 Finish rounds are normally captured (capturing == true in
        // draft.cpp), which forces the chain verifier. A tree-eligible round instead leaves
        // `finish` null so verify + accept run eagerly (draft.cpp facts.env_on =
        // tree16_enabled() && !capturing), while every other round keeps the captured Finish graph.
        // NINFER_DF2_TREE16_CAPTURE=0 disables the bypass (old captured->chain gate).
        bool tree16_eager_round = false;
        if (use_cuda_graph && !decode_graphs_released &&
            execution::tree16_capture_bypass_enabled() &&
            strata::spec::df2_tree16_cal_enabled() && tree16_scratch_headroom_bytes != 0) {
            const auto& tree_text = parameters.model.config().text;
            execution::Tree16CaptureRoundFacts tree_facts;
            tree_facts.capture_bypass_enabled = true;
            tree_facts.tree_env_on = true;
            tree_facts.all_rows_greedy = true;
            tree_facts.any_grammar_masked = constrained;
            tree_facts.full_extent = true;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const auto& sampling = dflash_host_ingress->sampling[row];
                if (sampling.temperature > 0.0f || sampling.presence_penalty != 0.0f ||
                    sampling.frequency_penalty != 0.0f) {
                    tree_facts.all_rows_greedy = false;
                }
                if (sampling.mask.words != nullptr) { tree_facts.any_grammar_masked = true; }
                if (dflash_host_ingress->proposal_extents[row] < 0 ||
                    static_cast<std::uint32_t>(dflash_host_ingress->proposal_extents[row]) + 1U !=
                        width) {
                    tree_facts.full_extent = false;
                }
            }
            const bool qsa_streamed =
                decoder->text_kv.has_qsa() &&
                qsa_streamed_enabled(controller_mode(), decoder->text_kv.max_context());
            bool dense_kv_bf16 = true;
            bool indexed_kv_ok = true;
            if (qsa_streamed) {
                // T16 task-66: mirror draft.cpp's streamed eligibility (streamed device subset
                // ready, all attention layers indexed, BF16/rk4v4 stream storage). Placeholder is
                // false until the QSA streamed marker is declared.
                bool all_indexed = tree_text.indexed_attention_layers != 0;
                if (!tree_text.layer_types.empty()) {
                    for (const MixerKind kind : tree_text.layer_types) {
                        if (kind == MixerKind::LinearAttention) { continue; }
                        if (kind != MixerKind::IndexedAttention) { all_indexed = false; }
                    }
                } else {
                    all_indexed = false;
                }
                const bool streamed_storage_ok =
                    ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                        decoder->text_kv.storage());
                indexed_kv_ok = execution::tree16_streamed_qsa_tree_supported(
                    execution::tree16_streamed_qsa_device_ready, all_indexed,
                    streamed_storage_ok);
                dense_kv_bf16 = indexed_kv_ok; // all-indexed layout: no dense layers to check
            } else if (tree_text.layer_types.empty()) {
                dense_kv_bf16 = decoder->text_kv.storage() == KvCacheStorage::BFloat16;
                indexed_kv_ok = ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                    decoder->text_kv.storage());
            } else {
                std::uint32_t compact_attention = 0;
                for (std::size_t layer = 0; layer < tree_text.layer_types.size(); ++layer) {
                    const MixerKind kind = tree_text.layer_types[layer];
                    if (kind == MixerKind::LinearAttention) { continue; }
                    const KvCacheStorage layer_storage =
                        decoder->text_kv.batch_layer_view(compact_attention++).storage;
                    if (kind == MixerKind::IndexedAttention) {
                        if (!ninfer::ops::detail::qsa::qsa_tree16_paged_storage_supported(
                                layer_storage)) {
                            indexed_kv_ok = false;
                        }
                    } else if (layer_storage != KvCacheStorage::BFloat16) {
                        dense_kv_bf16 = false;
                    }
                }
            }
            tree_facts.attention_kv_supported = dense_kv_bf16 && indexed_kv_ok;
            tree_facts.gdn_supported =
                tree_text.linear_attention_layers == 0 ||
                (tree_text.gdn.has_value() &&
                 execution::tree16_gdn_geometry(*tree_text.gdn).valid);
            tree_facts.ple_supported = true; // PLE per-node wired (task-51)
            tree_facts.headroom_granted = true; // checked above (!= 0)
            bool qsa_subset_ok = true;
            if (tree_text.indexed_attention_layers != 0) {
                const int selection_blocks =
                    tree_text.indexer.has_value()
                        ? static_cast<int>(tree_text.indexer->selection_blocks())
                        : 0;
                const std::int64_t limit =
                    execution::tree16_qsa_dense_subset_visible_limit(selection_blocks);
                qsa_subset_ok = limit > 0;
                if (qsa_subset_ok) {
                    for (std::size_t row = 0; row < lanes.size(); ++row) {
                        const std::int64_t frontier =
                            dflash_host_ingress->execution_frontiers[row];
                        // Conservative worst case live_T = width (any tree plan has T <= width).
                        if (frontier < 0 || frontier + static_cast<std::int64_t>(width) > limit) {
                            qsa_subset_ok = false;
                            break;
                        }
                    }
                }
            }
            tree_facts.qsa_subset_ok = qsa_subset_ok;
            tree16_eager_round = execution::tree16_capture_bypass_eligible(tree_facts);
        }
        execution::DFlashEnvelopes finish_envelopes = envelopes;
        if (tree16_eager_round) {
            static bool told_tree16 = false;
            if (!told_tree16) {
                told_tree16 = true;
                std::fprintf(stderr,
                             "[tree16] CUDA Graph on: tree-eligible DFlash2 round bypasses the "
                             "Finish graph (eager verify/accept); other rounds keep the captured "
                             "graph\n");
                std::fflush(stderr);
            }
        } else if (use_cuda_graph && !decode_graphs_released) {
            const auto graph_batch = static_cast<std::uint32_t>(lanes.size());
            const auto forward_profiles =
                dflash_graph_profiles(speculative_backend, capacity, draft_window);
            const GraphExecutionProfile* chosen = nullptr;
            for (const auto& candidate : forward_profiles) {
                if (candidate.min <= maximum_frontier && maximum_frontier <= candidate.max) {
                    chosen = &candidate;
                    break;
                }
            }
            // task-74 hybrid Finish capture: the captured graph bakes chosen->max as its attention
            // envelope. Only profiles whose envelope is within the hybrid threshold are captured
            // and replayed; wider frontiers (e.g. the capacity-wide 262K bucket) stay on the exact
            // eager path below (finish == nullptr), including the skipped host pre-stage/stream
            // sync in spec_verify_device_prepare.
            const bool hybrid_rejects_profile =
                chosen == nullptr ||
                !dflash2_finish_graph_frontier_allowed(chosen->max);
            const bool force_eager_replay = dflash2_finish_graph_replay_forced_eager();
            const bool covers_profile =
                !hybrid_rejects_profile &&
                speculative_finish_graphs.covers(graph_batch, maximum_frontier);
            const auto prepare_begin = Clock::now();
            const bool device_prepared =
                !force_eager_replay && covers_profile &&
                execution::spec_verify_device_prepare(parameters, device.stream);
            if (capture_timing) { capture_prepare_ms = capture_ms(prepare_begin, Clock::now()); }
            if (device_prepared) {
                if (chosen == nullptr) {
                    throw std::logic_error("DFlash graph profile coverage is incomplete");
                }
                finish = &speculative_finish_graphs.install(
                    speculative_finish_graphs.select(graph_batch, maximum_frontier));
                finish_envelopes = dflash_envelopes(chosen->max, draft_window);
                target_envelope = {
                    1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                           capacity, static_cast<std::uint64_t>(chosen->max) +
                                         draft_window + 1ULL))};
            } else if (force_eager_replay) {
                static bool told_force_eager = false;
                if (!told_force_eager) {
                    told_force_eager = true;
                    std::fprintf(stderr,
                                 "[spec-finish] hybrid diagnostic: NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER "
                                 "keeps the captured family but runs DFlash2 Finish eagerly\n");
                    std::fflush(stderr);
                }
            } else if (chosen != nullptr && hybrid_rejects_profile) {
                static bool told_hybrid = false;
                if (!told_hybrid) {
                    told_hybrid = true;
                    std::fprintf(stderr,
                                 "[spec-finish] hybrid: frontier=%u envelope_max=%u exceeds "
                                 "max_frontier=%u; DFlash2 Finish runs eagerly (no host pre-stage/"
                                 "sync)\n",
                                 maximum_frontier, chosen->max,
                                 dflash2_finish_graph_max_frontier());
                    std::fflush(stderr);
                }
            } else {
                static bool told = false;
                if (!told) {
                    told = true;
                    std::fprintf(stderr,
                                 "[spec-graph] DFlash2 batch=%u has no captured verify profile / "
                                 "device placement; this round runs eagerly\n",
                                 graph_batch);
                    std::fflush(stderr);
                }
            }
        }
        round_stamp("finish_prepare_done");
        if (constrained) {
            // The Forward pass signals draft readiness; the constrained verifier needs the drafts
            // on the Host to refresh its grammar masks before the Finish launch.
            timing.begin_constraint_wait();
            dflash_draft_handoff->ready.synchronize();
            timing.end_constraint_wait();
            timing.resume_submit();
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const auto extent =
                    static_cast<std::size_t>(dflash_host_ingress->proposal_extents[row]);
                (void)fill_grammar_mask(
                    masks, row, schedule_state.host_drafts.subspan(row * draft_window, extent));
            }
        } else if (finish != nullptr || loop_cd_gating) {
            // P4.2d: the captured Finish graph needs the PLE verify window staged on the Host, and
            // that window names this round's device-produced drafts. Wait for the draft D2H copy
            // (recorded as an external event at the end of the proposal) before reading host_drafts.
            // Loop dual-coda gating also needs the host drafts before Finish: the per-column gate
            // of the verify rectangle closes at the first candidate that is the think_end token.
            dflash_draft_handoff->ready.synchronize();
        }
        if (loop_cd_gating) {
            // Refine the per-column gate from the host drafts: column 0 is the anchor (already in
            // the ledger, so its flag is the ledger's sticky state); column c in 1..extent is
            // candidate draft c-1, closing the gate at the first think_end token and staying
            // closed for the rest of the rectangle (the same rule as prefill's per-token flags).
            const auto& loop_now = ninfer::loop::loop_adapter();
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const TokenId anchor = dflash_host_ingress->anchors[row];
                const auto extent    = static_cast<std::uint32_t>(std::max(
                    0, std::min(static_cast<std::int32_t>(
                                    dflash_host_ingress->proposal_extents[row]),
                                static_cast<std::int32_t>(draft_window))));
                const SequenceState& sequence = active_sequence(lanes[row]);
                bool loop_closed              = execution::loop_cd_sticky_seen(sequence.ledger.data(),
                                                                               sequence.ledger.size());
                dflash_host_ingress->loop_cd_flags[row * width] = loop_closed ? 1.0F : 0.0F;
                for (std::uint32_t column = 1; column < width; ++column) {
                    const TokenId token =
                        column <= extent
                            ? schedule_state.host_drafts[static_cast<std::size_t>(row) * draft_window +
                                                         (column - 1)]
                            : anchor;
                    loop_closed = ninfer::loop::loop_think_step(
                        loop_closed, static_cast<std::int64_t>(token), loop_now.think_start_id,
                        loop_now.think_end_id);
                    dflash_host_ingress->loop_cd_flags[row * width + column] =
                        loop_closed ? 1.0F : 0.0F;
                }
            }
            // The Forward body copied the whole ingress (with the anchor-state approximation)
            // into the device frame; publish the draft-refined columns before Finish reads them.
            // This runs outside any graph capture, so a captured Finish replay sees the values.
            core::copy_bytes(io.dflash_decode->loop_cd_flags.data,
                             dflash_host_ingress->loop_cd_flags.data(),
                             sizeof(dflash_host_ingress->loop_cd_flags),
                             core::TransferDirection::HostToDevice, device.stream);
        }
        round_stamp("draft_ready");
        if (finish != nullptr && execution::o1_take_prefill_rearm()) {
            for (const auto& layer : parameters.text.layers) {
                const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn);
                if (moe == nullptr || moe->stream == nullptr) { continue; }
                if (!moe->stream->host_leg_decode(1)) { continue; }
                (void)moe->stream->ensure(nullptr, moe->profile.routed.top_k, 1, device.stream);
            }
        }
        if (finish != nullptr) {
            const auto prepin_begin = capture_timing ? Clock::now() : Clock::time_point{};
            auto* qsa_runtime = decoder->text_kv.qsa_stream_runtime();
            if (qsa_runtime != nullptr && qsa_runtime->enabled()) {
                std::vector<std::int32_t> qsa_rows(lanes.size());
                std::vector<std::int32_t> qsa_first(lanes.size());
                std::vector<std::int32_t> qsa_last(lanes.size());
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const std::int32_t extent = std::max(
                        0, std::min(static_cast<std::int32_t>(dflash_host_ingress->proposal_extents[row]),
                                    static_cast<std::int32_t>(draft_window)));
                    qsa_rows[row] = dflash_host_ingress->text_kv_table_rows[row];
                    qsa_first[row] = dflash_host_ingress->execution_frontiers[row];
                    qsa_last[row] = dflash_host_ingress->execution_frontiers[row] + extent;
                }
                if (!pre_pin_qsa_verify(qsa_runtime, qsa_rows.data(), qsa_first.data(),
                                        qsa_last.data(), lanes.size(),
                                        device.stream)) {
                    finish = nullptr;
                    static bool told = false;
                    if (!told) {
                        told = true;
                        std::fprintf(stderr,
                                     "[spec-graph] QSA host-tier window cannot hold the verify visible "
                                     "prefix; this DFlash2 round runs eagerly (demand paging)\n");
                        std::fflush(stderr);
                    }
                }
            }
            if (capture_timing) { capture_prepin_ms = capture_ms(prepin_begin, Clock::now()); }
        }
        round_stamp("qsa_prepin_done");
        const bool spec_ple_finish = finish != nullptr && ple != nullptr && ple->present();
        if (spec_ple_finish) {
            const auto ple_begin = capture_timing ? Clock::now() : Clock::time_point{};
            std::vector<std::int32_t> ids(lanes.size() * width);
            std::vector<std::int32_t> slots(lanes.size());
            std::vector<std::uint32_t> live(lanes.size());
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const std::int32_t extent = std::max(
                    0, std::min(static_cast<std::int32_t>(dflash_host_ingress->proposal_extents[row]),
                                static_cast<std::int32_t>(draft_window)));
                const std::int32_t anchor = dflash_host_ingress->anchors[row];
                for (std::uint32_t column = 0; column < width; ++column) {
                    std::int32_t token = anchor;
                    if (column >= 1 && column <= static_cast<std::uint32_t>(extent)) {
                        token = static_cast<std::int32_t>(
                            schedule_state.host_drafts[row * draft_window + (column - 1)]);
                    }
                    ids[row * width + column] = token;
                }
                slots[row] = dflash_host_ingress->ple_slots[row];
                live[row]  = static_cast<std::uint32_t>(extent + 1);
            }
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(ids.data(), ids.size()),
                .slots         = std::span<const std::int32_t>(slots.data(), slots.size()),
                .valid_columns = std::span<const std::uint32_t>(live.data(), live.size()),
                .tokens        = static_cast<std::int32_t>(width)};
            ple->stage().set_capture_embedding(true);
            ple->stage().begin(window, device.execution_view(), /*defer_ready=*/false);
            ple->window_opened(static_cast<std::int32_t>(width), /*deferred=*/true);
            if (capture_timing) { capture_ple_ms = capture_ms(ple_begin, Clock::now()); }
        }
        round_stamp("ple_staged");
        trace("forward");
        UploadServerRound finish_upload_server;
        if (finish != nullptr) {
            const auto upload_begin = capture_timing ? Clock::now() : Clock::time_point{};
            finish_upload_server.start();
            if (capture_timing) {
                capture_upload_start_ms = capture_ms(upload_begin, Clock::now());
            }
        }
        {
            const auto launch_begin = capture_timing ? Clock::now() : Clock::time_point{};
            ::SpecVerifyGraphScope verify_scope(finish != nullptr);
            execution::dflash_decode_batch(schedule_state, batch, draft_window, finish_envelopes,
                                           target_envelope, finish,
                                           execution::SpeculativePhase::Finish);
            if (capture_timing) { capture_launch_ms = capture_ms(launch_begin, Clock::now()); }
        }
        round_stamp("finish_queued");
        if (spec_ple_finish) { ple->stage().set_capture_embedding(false); }
        trace("finish");
        submit_range.reset();
        timing.begin_wait();
        {
            const auto wait_begin = capture_timing ? Clock::now() : Clock::time_point{};
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeDFlashWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            wait_decode_stream(device.stream);
            if (capture_timing) { capture_wait_ms = capture_ms(wait_begin, Clock::now()); }
        }
        round_stamp("device_done");
        {
            const auto stop_begin = capture_timing ? Clock::now() : Clock::time_point{};
            finish_upload_server.stop();
            if (capture_timing) {
                capture_upload_stop_ms = capture_ms(stop_begin, Clock::now());
            }
        }
        if (finish != nullptr && std::getenv("NINFER_POOL_ADMIT_CHECK") != nullptr) {
            // task-80 diagnostic: replay the host admission rule over the shadow set and report
            // device/host disagreements (including a device seat/admit drop at 7K captured).
            execution::graph_pool_admit_check(device.stream);
        }
        if (capture_timing) {
            std::fprintf(stderr,
                         "[spec-finish-t] round=%llu graph=%d prepare=%.3f prepin=%.3f ple=%.3f "
                         "upload_start=%.3f launch=%.3f wait=%.3f upload_stop=%.3f ms\n",
                         static_cast<unsigned long long>(round_timing_id), finish != nullptr ? 1 : 0,
                         capture_prepare_ms, capture_prepin_ms, capture_ple_ms,
                         capture_upload_start_ms, capture_launch_ms, capture_wait_ms,
                         capture_upload_stop_ms);
            std::fflush(stderr);
        }
        trace("sync");
        timing.end_wait();
        if (ple != nullptr && ple->present() && ple->window_deferred()) {
            std::array<std::uint32_t, kMaximumConcurrency> accepted{};
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                accepted[row] = static_cast<std::uint32_t>(dflash_host_egress->licensed_counts[row]);
            }
            ple->finish_verify_after_graph(
                std::span<const std::uint32_t>(accepted.data(), lanes.size()),
                device.execution_view());
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = dflash_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[row];
            const std::uint32_t extent =
                static_cast<std::uint32_t>(dflash_host_ingress->proposal_extents[row]);
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || accepted_i > static_cast<std::int32_t>(extent) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("DFlash batch returned invalid row metadata");
            }
            // T16 task-86: online EV feedback (EV on only; no-op otherwise). Host-only: consumes
            // the staged tree width T recorded by Finish and feeds the selector's ms[T]/acceptance
            // EWMA with the round's already-measured wall time and accepted draft count. No D2H
            // copy and no synchronization are added here.
            execution::tree16_ev_observe_round(
                static_cast<int>(lanes[row]), accepted_i, seconds * 1000.0);
            const std::span<const TokenId> row_tokens(dflash_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (tier0_eligible) {
                execution::observe_mtp_tier0_tokens(
                    row_tokens.data(), row_tokens.size(),
                    static_cast<std::uint32_t>(parameters.model.resources().public_token_count));
                bool needs_full_head = false;
                for (const TokenId token : row_tokens) {
                    if (static_cast<std::uint32_t>(token) >= tier0_rows) {
                        needs_full_head = true;
                        break;
                    }
                }
                if (needs_full_head) {
                    const std::uint32_t previous_hold = request.mtp_tier0_hold;
                    request.mtp_tier0_hold = execution::mtp_tier0_hold_rounds();
                    if (previous_hold == 0 && std::getenv("NINFER_MTP_TIER0_LOG") != nullptr) {
                        std::fprintf(stderr, "[dflash2-tier0] hold set rounds=%u row=%zu\n",
                                     request.mtp_tier0_hold, row);
                        std::fflush(stderr);
                    }
                } else if (request.mtp_tier0_hold != 0) {
                    --request.mtp_tier0_hold;
                    if (request.mtp_tier0_hold == 0 &&
                        std::getenv("NINFER_MTP_TIER0_LOG") != nullptr) {
                        std::fprintf(stderr, "[dflash2-tier0] hold cleared row=%zu\n", row);
                        std::fflush(stderr);
                    }
                }
            }
            if (extent == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += extent;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            sequence.dflash_context_frontier = base_E;
            request.pending                  = PendingCandidate{
                                 .kind          = PendingKind::Speculative,
                                 .base_E        = base_E,
                                 .base_S        = base_S,
                                 .prompt_tokens = 0,
                                 .produced      = static_cast<std::uint32_t>(count_i),
                                 .tree_gdn_committed =
                                     dflash_host_egress->tree_gdn_committed[row] != 0,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeDFlashWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_raw(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    if (speculative_backend == SpeculativeBackend::None) {
        return decode_ordinary_batch(lanes, budgets, failed_timing, masks);
    }
    // appendix FS (S-A): the masked draft is worth running only while the positions it would touch
    // stay inside its trained range - past that it produces the no-speculation rate (FR.3) - so such
    // a batch takes the ordinary round instead of paying for worthless drafts. Per batch, because a
    // request can cross the boundary mid-generation.
    //
    // The test below MIRRORS the draft round's own precondition (decode_dflash_batch) rather than
    // approximating it, because the two must agree: a lane the draft round would refuse has to have
    // been routed here. That is why the lag on the draft's context is part of it - the ordinary round
    // never advances dflash_context_frontier, so a lane batched with an out-of-range lane drifts, and
    // handing such a lane back to the draft once the drift passed its width would be a hard error.
    if (draft_needs_ordinary_fallback(parameters, capacity) && budgets.size() == lanes.size()) {
        const auto& draft             = parameters.model.config().draft;
        const std::uint32_t lag_limit = draft_window + 1U;
        bool ordinary                 = false;
        for (std::size_t row = 0; row < lanes.size() && !ordinary; ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency) { continue; }
            const SequenceState& sequence = sequences[lane];
            if (sequence.execution_frontier >= capacity ||
                sequence.dflash_context_frontier > sequence.execution_frontier) {
                continue;  // the draft round rejects these itself, and reports why
            }
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1U
                                                    : 0U;
            const std::uint32_t extent =
                std::min({draft_window, max_by_budget, capacity - sequence.execution_frontier - 1U});
            ordinary = static_cast<std::uint64_t>(sequence.execution_frontier) + extent >=
                           draft->max_position_embeddings ||
                       sequence.execution_frontier - sequence.dflash_context_frontier > lag_limit;
        }
        if (ordinary) { return decode_ordinary_batch(lanes, budgets, failed_timing, masks); }
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        return decode_mtp_batch(lanes, budgets, failed_timing, masks);
    }
    return decode_dflash_batch(lanes, budgets, failed_timing, masks);
}

runtime::ExecutionTiming ProgramImpl::resolve_non_speculative_pending(
    SequenceState& sequence, RequestControl& request, std::uint32_t accepted_tokens, bool terminal,
    std::optional<std::uint32_t> prefix_execution_split_after,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (request.lifecycle != Lifecycle::Pending) {
        throw std::logic_error("pending resolution requires a pending generated round");
    }
    if ((request.pending.kind != PendingKind::Begin &&
         request.pending.kind != PendingKind::Ordinary) ||
        request.pending.produced != 1 || accepted_tokens != 1) {
        throw std::logic_error("non-speculative pending round must commit its single token");
    }

    const std::uint32_t base_ledger_frontier = request.pending.kind == PendingKind::Begin
                                                   ? request.pending.prompt_tokens
                                                   : request.pending.base_S;
    commit_generated_prefix_identity(
        sequence, base_ledger_frontier,
        std::span<const TokenId>(sequence.ledger).subspan(base_ledger_frontier, accepted_tokens),
        prefix_execution_split_after);

    switch (request.pending.kind) {
    case PendingKind::Begin:
        sequence.execution_frontier = request.pending.prompt_tokens;
        sequence.ledger_frontier    = request.pending.prompt_tokens + 1;
        break;
    case PendingKind::Ordinary:
        sequence.execution_frontier = request.pending.base_E + request.pending.produced;
        sequence.ledger_frontier    = request.pending.base_S + request.pending.produced;
        break;
    case PendingKind::Speculative:
    case PendingKind::None:
        throw std::logic_error("non-speculative pending round has an invalid kind");
    }
    if (sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier ||
        sequence.prefix_digests.size() != sequence.ledger_frontier) {
        throw std::logic_error("resolved round did not establish a valid frontier");
    }
    // Begin publishes a sampled token but does not execute it through the target. An exact-hit
    // Fork therefore still names an immutable read source and an unwritten destination here; the
    // first state-mutating decode commit closes it. A suffix prefill already closed its Fork at
    // the committed prefill frontier.
    if (request.pending.kind == PendingKind::Begin && terminal && sequence.state.fork_pending) {
        const StateImageSelectors selectors = state_selectors(sequence);
        timing.resume_submit();
        state_images->copy_slot(selectors.source, selectors.destination, device.stream);
        // Loop adapter (T>=2): the recurrent-pass state slots sit after the base range; closing the
        // exact-hit Begin fork by copying the base image must copy each pass's slot set as well.
        if (const auto& loop_adapter_now = ninfer::loop::loop_adapter();
            loop_adapter_now.loaded() && loop_adapter_now.num_passes >= 2) {
            const auto passes = static_cast<std::uint64_t>(loop_adapter_now.num_passes);
            const auto total_slots = static_cast<std::uint64_t>(state_images->slot_count());
            if (total_slots % passes != 0) {
                throw std::logic_error("loop: state image slots are not divisible by passes");
            }
            const auto base_slots = total_slots / passes;
            for (std::uint64_t pass = 1; pass < passes; ++pass) {
                const auto offset = static_cast<std::int32_t>(pass * base_slots);
                state_images->copy_slot(selectors.source + offset,
                                        selectors.destination + offset, device.stream);
            }
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        settle_state_fork(sequence);
    } else if (request.pending.kind == PendingKind::Ordinary) {
        settle_state_fork(sequence);
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    if (terminal) { sequence.mtp_draft_count = 0; }
    request.lifecycle = terminal ? Lifecycle::Finishable : Lifecycle::Active;
    request.pending   = {};
    return timing.finish();
}


} // namespace ninfer::models::text_arch::detail
