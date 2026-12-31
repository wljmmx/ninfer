#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/program/loop_cd_flags.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/shape_class.h"
#include "models/common/text_arch/execution/linear.h"
#include "core/device.h"
#include "core/transfer.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::execution {
namespace {

DFlashFeatureSink make_dflash_prefill_sink(PrefillContext& state) {
    if (!state.execution.io.dflash_prefill || state.dflash_prefill_host_ingress == nullptr) {
        throw std::logic_error("DFlash prefill controls are unavailable");
    }
    return dflash_feature_sink(
        state, [&state](const Tensor& features, const Tensor& positions, bool rewrite_checkpoint) {
            auto& frame = *state.execution.io.dflash_prefill;
            // Target execution and draft append use the same chunk bindings. Decode may have
            // used another compact row, or a checkpoint may have forked the destination slot.
            *state.dflash_prefill_host_ingress = {
                .append_count           = features.ne[1],
                .state_destination_slot = state.state_destination_slot,
                .full_kv_table_row      = state.dflash_kv_table_row,
            };
            // V10-12: the direction is an argument, not a cudaMemcpyKind to decode.
            core::copy_bytes(frame.ingress.data, state.dflash_prefill_host_ingress,
                             sizeof(text_arch::DFlashPrefillIngress),
                             core::TransferDirection::HostToDevice,
                             state.execution.device.stream);
            const auto exact = static_cast<std::uint32_t>(features.ne[1]);
            dflash_append_context(state, features, positions, frame.append_count,
                                  frame.state_destination_slot, frame.full_kv_table_row,
                                  {exact, exact});
            (void)rewrite_checkpoint;
        });
}

} // namespace

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent) {
    card.set_sampling(sampling);
    card.set_linear_state_slots(state_source_slot, state_destination_slot);
    card.set_gdn_state_action(GdnStateAction::UpdateInPlace, nullptr);
    card.set_mtp_proposal_extent(mtp_proposal_extent);
    if (execution.proposal_head == ProposalHead::Full) {
        card.set_proposal_head(nullptr, nullptr, 0);
        return;
    }
    if (card.proposal_head() == nullptr || card.proposal_head_n() <= 0) {
        throw std::runtime_error("optimized proposal head is unavailable");
    }
}

void prefill_batch_pass(PrefillContext& state, const PrefillBatchPass& pass,
                        ops::CausalAttentionExecutionEnvelope envelope,
                        std::span<std::int32_t> next_tokens,
                        std::span<Tensor* const> tail_hidden_rows) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache,
                     state.execution.ple);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_ple_lane(state.lane);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.prefill_batch(pass.ids, pass.positions, pass.rope_positions, pass.valid_columns,
                       pass.kv_table_rows, pass.state_source_slots, pass.state_destination_slots,
                       pass.ple_slots, pass.width, pass.batch, envelope, next_tokens,
                       tail_hidden_rows, pass.dflash_sink, pass.dflash_consume,
                       pass.loop_cd_flags);
}

PrefillChunkResult prefill_text_chunk(PrefillContext& state, std::span<const TokenId> ids,
                                      std::uint32_t nominal_length,
                                      std::optional<std::uint32_t> split_frontier,
                                      bool finalize_at_end) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache,
                     state.execution.ple);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_ple_lane(state.lane);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_head_sample_output(state.head_sample);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_qsa_table_row_host(state.text_kv_table_row_host);
    const std::span<const int> prompt(ids.data(), ids.size());
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                                  sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end);
}

PrefillChunkResult prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                                            VisionPrefillSession& vision,
                                            std::uint32_t nominal_length,
                                            std::optional<std::uint32_t> split_frontier,
                                            bool finalize_at_end) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache,
                     state.execution.ple);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_ple_lane(state.lane);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision,
                                  finalize_at_end, sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision, finalize_at_end);
}

void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge) {
    if (!state.mtp_kv.valid() || bridge.previous_hidden == nullptr || state.text_kv_base == 0 ||
        bridge.position < 0 ||
        static_cast<std::uint32_t>(bridge.position) + 1 != state.text_kv_base) {
        throw std::logic_error("multimodal MTP bridge does not match the reusable frontier");
    }

    Tensor bridge_token = state.execution.io.mtp->target_input_ids.slice(0, 0, 1);
    const TokenId token = prompt.token_ids[state.text_kv_base];
    core::copy_bytes(bridge_token.data, &token, sizeof(token),
                     core::TransferDirection::HostToDevice, state.execution.device.stream);

    Tensor visual_embedding;
    const Tensor* composed_embedding = nullptr;
    if (prompt.token_types[state.text_kv_base] != 0) {
        const VisionChunk chunk = vision.prepare_chunk(state.text_kv_base, 1);
        if (chunk.control == nullptr) {
            throw std::logic_error("visual MTP bridge has no encoded Vision item");
        }
        const auto& scatter = chunk.control->scatter_indices;
        const auto column   = std::lower_bound(scatter.begin(), scatter.end(),
                                               static_cast<std::int32_t>(state.text_kv_base));
        if (column == scatter.end() || *column != static_cast<std::int32_t>(state.text_kv_base) ||
            static_cast<std::uint8_t>(chunk.control->modality) !=
                prompt.token_types[state.text_kv_base]) {
            throw std::logic_error("visual MTP bridge does not match Vision scatter metadata");
        }
        visual_embedding =
            chunk.embeddings.slice(1, static_cast<std::int32_t>(column - scatter.begin()), 1);
        composed_embedding = &visual_embedding;
    }

    mtp_bridge_and_propose(state, bridge_token, *bridge.previous_hidden, bridge.position,
                           bridge.rope_position, false, composed_embedding);
}

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose) {
    if (hidden.dtype != DType::BF16 ||
        hidden.ne[0] != dimension(state.execution.parameters.model.config().text.hidden_size) ||
        hidden.ne[1] != 1 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || hidden.data == nullptr) {
        throw std::invalid_argument("sample_from_hidden requires BF16 [hidden,1]");
    }
    state.execution.work.reset();
    Tensor logits = state.execution.io.logits.slice(1, 0, 1);
    project(hidden, state.execution.parameters.text.output_head, logits, state.execution.work,
            state.execution.device.stream);
    core::copy_bytes(state.execution.io.pos.data, &absolute_position,
                     sizeof(absolute_position), core::TransferDirection::HostToDevice,
                     state.execution.device.stream);
    ops::sample(logits, state.execution.io.token,
                dimension(state.execution.parameters.model.resources().public_token_count),
                state.sampling, state.execution.io.pos, purpose, state.execution.work,
                state.execution.device.stream);
    state.execution.work.reset();
}

} // namespace ninfer::models::text_arch::execution

namespace ninfer::models::text_arch::detail {

namespace {

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token);

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

} // namespace

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle handle,
                                             runtime::ExecutionTiming* timing,
                                             runtime::TokenMaskProvider* masks) {
    if (!valid_sequence(handle)) { throw std::logic_error("prefill has a stale lane"); }
    const auto lane = ContractAccess::lane(handle).value;
    require_unit(lane, ExecutionUnitKind::Prefill);
    auto& state = sequences[lane];
    prepare_capture_boundary(lane);
    const auto permit = *requests[lane].permit;
    ensure_sequence_kv_mapped(state, permit.main_frontier, permit.backend_frontier);
    set_device_i32(io.text_kv_table_row, text_kv_addresses->bound_row(state.kv->text));
    if (state.kv->backend) {
        set_device_i32(io.backend_kv_table_row,
                       backend_kv_addresses->bound_row(*state.kv->backend));
    }
    grammar_dead_positions[0] = 0;
    if (requests[lane].prefill && permit.main_frontier >= requests[lane].prefill->prompt_tokens &&
        masks && masks->constrained(0)) {
        auto& config       = static_cast<text_arch::PrefillRoundHost*>(round_host->data())->sampling;
        config             = requests[lane].sampling_host;
        config.mask        = fill_grammar_mask(masks, 0, {});
        Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(lane), 1);
        core::copy_bytes(config_lane.data, &config, sizeof(config),
                         core::TransferDirection::HostToDevice, device.stream);
    }
    auto progress = wrap_prefill(lane, advance_prefill_raw(lane, timing));
    if (!progress.complete) { settle_unit(lane); }
    return progress;
}

runtime::PrefillStepResult
ProgramImpl::advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    // Q67/S1 step 0, the probe that decides the next change: does a lane keep its remaining tokens
    // across loop passes, or does one call drain the whole prompt? NINFER_PREFILL_BATCH=all logs
    // every call, because the question is the cadence, not an average.
    const bool trace  = std::getenv("NINFER_PREFILL_BATCH") != nullptr &&
                        std::getenv("NINFER_PREFILL_BATCH")[0] == 'a';
    const std::uint32_t before = trace ? prefill_remaining(lane) : 0;
    if (std::getenv("NINFER_CAPTURE_SKIP_PROBE") != nullptr) {
        const auto& rq = requests[lane];
        const std::uint32_t cursor = rq.prefill ? rq.prefill->cursor : 0U;
        const std::uint32_t prompt = rq.prefill ? rq.prefill->prompt_tokens : 0U;
        const std::uint32_t next   = rq.next_capture < rq.capture_groups.size()
                                         ? rq.capture_groups[rq.next_capture].frontier
                                         : 0U;
        std::fprintf(stderr,
                     "[capture-trace] prefill lane=%u cursor=%u prompt=%u next=%zu/%zu "
                     "next_frontier=%u pending=%d permit=%u\n",
                     lane, cursor, prompt, rq.next_capture, rq.capture_groups.size(), next,
                     rq.capture_pending ? 1 : 0,
                     rq.permit ? rq.permit->main_frontier : 0U);
        std::fflush(stderr);
    }
    auto result                = advance_prefill(active_sequence(lane), requests[lane], failed_timing);
    if (trace) {
        std::fprintf(stderr, "[prefill-call] lane=%u before=%u processed=%u after=%u complete=%d\n",
                     lane, before, result.processed_prompt_tokens,
                     prefill_remaining(lane), result.complete ? 1 : 0);
        std::fflush(stderr);
    }
    return result;
}

runtime::ExecutionTiming ProgramImpl::resolve_prefill_raw(std::uint32_t lane, bool terminal,
                                                           runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("prefill resolution requires a pending prefill token");
    }
    return resolve_non_speculative_pending(active_sequence(lane), requests[lane], 1, terminal,
                                           std::nullopt, failed_timing);
}

std::uint32_t ProgramImpl::prefill_remaining(std::uint32_t lane) const {
    if (lane >= max_concurrency) { return 0; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return 0; }
    const RequestControl::Prefill& staged = *request.prefill;
    return staged.cursor >= staged.prompt_tokens ? 0U : staged.prompt_tokens - staged.cursor;
}

std::uint32_t ProgramImpl::prefill_merged_row_cap() const {
    const auto& draft_config = parameters.model.config().draft;
    const bool dflash_merged =
        is_masked_draft_backend(speculative_backend) && draft_config && draft_config->pack_native;
    if (is_masked_draft_backend(speculative_backend) && !dflash_merged) { return 0U; }
    // task46: there is no fixed per-row width any more. The DFlash2 1024 cap was a workspace-budget
    // choice; the transient [feature,width,batch] tap plane is budgeted for the full prefill_chunk
    // columns now (startup.cpp dflash_prefill_features), and the adaptive width
    // (prefill_merge_width_for_lanes) keeps a rectangle inside that column budget. The only
    // backend without a merged sink is a masked draft that is not pack-native.
    return std::numeric_limits<std::uint32_t>::max();
}

std::size_t ProgramImpl::prefill_merge_candidates(
    std::span<execution::PrefillMergeCandidate> out, bool& single_lane_turn_needed) const {
    std::array<execution::PrefillMergeLane, kMaximumConcurrency> lanes{};
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const std::uint32_t remaining = prefill_remaining(lane);
        if (remaining == 0) { continue; }
        const RequestControl& request = requests[lane];
        // prefill_remaining() already requires a staged prefill; keep the guard explicit so a
        // corrupt lane is skipped rather than dereferenced.
        const RequestControl::Prefill* staged = request.prefill ? &*request.prefill : nullptr;
        if (staged == nullptr) { continue; }
        execution::PrefillMergeLane& input = lanes[lane];
        input.lane            = lane;
        input.cursor          = staged->cursor;
        input.prompt_tokens   = staged->prompt_tokens;
        input.capture_pending = request.capture_pending;
        input.narrow_path = staged->prepare_mtp || staged->vision ||
                            staged->mtp_bridge != MtpBridgeMode::None;
        input.kv          = sequences[lane].kv != nullptr;
        if (request.next_capture < request.capture_groups.size()) {
            input.capture_frontier = request.capture_groups[request.next_capture].frontier;
        }
    }
    const auto scan = execution::prefill_merge_scan(
        std::span<const execution::PrefillMergeLane>(lanes.data(), max_concurrency), out,
        prefill_chunk, prefill_chunk, prefill_merged_row_cap());
    single_lane_turn_needed = scan.single_lane_turn_needed;
    return scan.count;
}

std::size_t ProgramImpl::prefill_merge_candidate_counts(std::span<std::uint32_t> out) const {
    if (out.size() < max_concurrency) {
        throw std::invalid_argument("merged prefill candidate span is too small");
    }
    std::array<execution::PrefillMergeCandidate, kMaximumConcurrency> candidates{};
    bool single_lane_turn_needed = false;
    std::size_t count = prefill_merge_candidates(candidates, single_lane_turn_needed);
    execution::prefill_merge_priority_order(std::span<execution::PrefillMergeCandidate>(
        candidates.data(), count));
    for (std::size_t i = 0; i < count; ++i) { out[i] = candidates[i].tokens; }
    return count;
}

bool ProgramImpl::prefill_merge_needs_single_lane_turn() const {
    std::array<execution::PrefillMergeCandidate, kMaximumConcurrency> candidates{};
    bool single_lane_turn_needed = false;
    (void)prefill_merge_candidates(candidates, single_lane_turn_needed);
    return single_lane_turn_needed;
}

namespace {

// Diagnosis (NINFER_MERGE_PROBE): a row's tail hidden is the one tensor both arms fill with the same
// meaning - the chunk's last hidden column, before the head - so hashing it answers "did the merged
// row compute what the single-lane turn computes" without dumping whole planes. 0 means "not
// measurable here", which is a different answer from a mismatching hash.
std::uint64_t tail_hidden_checksum(const Tensor& hidden, cudaStream_t stream) {
    if (hidden.data == nullptr || hidden.bytes() == 0) { return 0; }
    std::vector<std::uint8_t> host(static_cast<std::size_t>(hidden.bytes()));
    if (cudaMemcpyAsync(host.data(), hidden.data, host.size(), cudaMemcpyDeviceToHost, stream) !=
        cudaSuccess) {
        return 0;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return 0; }
    std::uint64_t hash = 1469598103934665603ULL; // FNV-1a, 64 bit
    for (const std::uint8_t byte : host) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

std::size_t ProgramImpl::prefill_batch_rows(std::span<const std::uint32_t> lanes,
                                            std::span<execution::PrefillRow> out) {
    std::size_t count = 0;
    for (const auto lane : lanes) {
        if (count >= out.size()) { break; }
        if (lane >= max_concurrency) { continue; }
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { continue; }
        const SequenceState& sequence = active_sequence(lane);
        if (!sequence.kv) { continue; }
        const auto row = text_kv_addresses->bound_row(sequence.kv->text);
        if (row < 0) { continue; }
        const RequestControl::Prefill& staged = *request.prefill;
        if (staged.cursor >= staged.prompt_tokens) { continue; }
        const StateImageSelectors selectors = state_selectors(sequence);
        execution::PrefillRow& target         = out[count++];
        target.lane                           = lane;
        target.kv_row                         = static_cast<std::uint32_t>(row);
        target.base                           = staged.cursor;
        target.count = std::min(prefill_chunk, staged.prompt_tokens - staged.cursor);
        target.state_source      = selectors.source;
        target.state_destination = selectors.destination;
    }
    return count;
}

void ProgramImpl::report_prefill_rows(std::span<const std::uint32_t> lanes) {
    std::array<execution::PrefillRow, kMaximumConcurrency> rows{};
    const std::size_t count = prefill_batch_rows(lanes, rows);
    std::fprintf(stderr, "[prefill-rows] n=%zu", count);
    for (std::size_t i = 0; i < count; ++i) {
        std::fprintf(stderr, " | lane=%u kv=%u base=%u count=%u ss=%d sd=%d", rows[i].lane,
                     rows[i].kv_row, rows[i].base, rows[i].count, rows[i].state_source,
                     rows[i].state_destination);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

std::optional<Program::MergedPrefillResult> ProgramImpl::advance_prefill_batch() {
    // The switch is the engine's now (PolicyController::prefill_merge, with the environment as a
    // pinned override): the caller only gets here when a merged pass is allowed, so a second gate on
    // the same variable made the promoted path unreachable - measured: zero [prefill-reject] lines
    // across a whole burst, because this returned before the first guard could print.

    // Diagnosis only: every early return says why it happened, at most 400 lines per process.
    // Gated by NINFER_MERGE_PROBE like the merge-state dump below: without the env switch a normal
    // single-lane request used to print "[prefill-reject] lane_count a=1 b=0" on every pass.
    const auto reject = [](const char* why, std::size_t a, std::size_t b) {
        static const bool probe = std::getenv("NINFER_MERGE_PROBE") != nullptr;
        if (!probe) { return; }
        static std::uint64_t n = 0;
        if (++n > 400) { return; }
        std::fprintf(stderr, "[prefill-reject] %s a=%zu b=%zu\n", why, a, b);
        std::fflush(stderr);
    };

    // The pack-native DFlash2 drafter can consume a merged pass through its compact batch feature
    // sink. DFlash v1 (non pack-native) and other masked backends still have no merged-pass sink.
    const auto& draft_config = parameters.model.config().draft;
    const bool dflash_merged =
        is_masked_draft_backend(speculative_backend) && draft_config &&
        draft_config->pack_native;
    if (is_masked_draft_backend(speculative_backend) && !dflash_merged) {
        reject("masked_draft_context", 1, 0);
        return std::nullopt;
    }

    // task40: the candidate set is the executor's own scan, shared with
    // prefill_merge_candidate_counts() - the engine prices exactly these rows. A lane that cannot
    // be a merged row is skipped rather than zeroing the rest of the set: a capture transaction in
    // flight, a Vision session, an MTP bridge/head. Only the latter two need a single-lane turn
    // (the capture finishes on its own), and while one is pending the rectangle is declined below
    // so the engine's single-lane dispatch gets its turn; otherwise a fit among the remaining
    // lanes stays good on every pass and that lane would starve.
    std::array<execution::PrefillMergeCandidate, kMaximumConcurrency> candidates{};
    bool single_lane_turn_needed = false;
    const std::size_t candidate_count =
        prefill_merge_candidates(candidates, single_lane_turn_needed);
    if (candidate_count < 2) {
        if (std::getenv("NINFER_MERGE_PROBE") != nullptr) {
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const RequestControl& r = requests[lane];
                std::fprintf(stderr,
                             "[merge-state] lane=%u lifecycle=%d prefill=%d cursor=%u prompt=%u\n",
                             lane, static_cast<int>(r.lifecycle), r.prefill ? 1 : 0,
                             r.prefill ? r.prefill->cursor : 0U,
                             r.prefill ? r.prefill->prompt_tokens : 0U);
            }
            std::fflush(stderr);
        }
        reject("lane_count", candidate_count, 0);
        return std::nullopt;
    }
    if (single_lane_turn_needed) {
        reject("single_lane_turn", candidate_count, 0);
        return std::nullopt;
    }
    // task40: fairness order. task46's adaptive width normally carries every eligible lane in the
    // rectangle (8x512 at 4096 columns, 4x1024, 3x1024, 2x2048), so the order decides which prefix
    // the fit prices when it cannot take the whole set; ordering by remaining prompt work means the
    // lanes that were left out are the largest next pass and no fixed lane-order prefix starves.
    execution::prefill_merge_priority_order(
        std::span<execution::PrefillMergeCandidate>(candidates.data(), candidate_count));

    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    for (std::size_t i = 0; i < candidate_count; ++i) { lanes[i] = candidates[i].lane; }
    std::array<execution::PrefillRow, kMaximumConcurrency> rows{};
    const std::size_t built = prefill_batch_rows(
        std::span<const std::uint32_t>(lanes.data(), candidate_count), rows);
    if (built != candidate_count) {
        reject("built", built, candidate_count);
        return std::nullopt;
    }
    for (std::size_t i = 0; i < built; ++i) {
        // The scan applied the adaptive per-row width and the capture-frontier clamp;
        // prefill_batch_rows only knows the raw chunk. Keep the two on one count (and one
        // arithmetic).
        rows[i].count = candidates[i].tokens;
    }

    // Rows may end their prompt here: a finishing row's token comes straight out of the pass, so
    // interior and final chunks can share one rectangle. Short lanes are padded with zero-weight
    // columns, and `valid_columns` says how many each row really owns.
    // Price the rectangle on the counts after the row cap and the capture-boundary clamp. The
    // executor used to take the longest prefix that fits the column budget without consulting the
    // cost model: that merged counts like [7, 1024] into a padded 1024-wide rectangle and stayed
    // enabled (want_prefill_merge() held its state when no fit existed). Use the same fit here so
    // the engine's gate, the controller and this dispatch make one decision from one arithmetic.
    std::array<std::uint32_t, kMaximumConcurrency> priced{};
    for (std::size_t i = 0; i < built; ++i) { priced[i] = rows[i].count; }
    const std::uint32_t columns_cap = std::min<std::uint32_t>(
        prefill_chunk,
        static_cast<std::uint32_t>(
            execution::kPrefillShapeClasses[std::size(execution::kPrefillShapeClasses) - 1]));
    const auto decision = models::text_arch::execution::prefill_batch_fit(
        std::span<const std::uint32_t>(priced.data(), built),
        models::text_arch::execution::PrefillCostModel{},
        static_cast<std::int32_t>(columns_cap));
    if (decision.lanes < 2 || decision.width <= 0) {
        reject("fit", decision.lanes, decision.width);
        return std::nullopt;
    }
    std::array<std::size_t, kMaximumConcurrency> selected{};
    const std::size_t batch = decision.lanes;
    std::uint32_t widest    = static_cast<std::uint32_t>(decision.width);
    for (std::size_t i = 0; i < batch; ++i) { selected[i] = i; }

    // The three GDN bounds that used to refuse here are gone because the kernels now serve the
    // rectangle: the wide-batch conv snapshot domain (op-level, its own criterion), the delta
    // net's batched chunked entry, and - decisively - the conv form the merged pass binds. The
    // pass no longer borrows the conv-state pool as snapshot column scratch at all: it runs the
    // single-lane prefill chunk's own causal_conv1d_silu_split per row, so a rectangle needs only
    // the rows' own state slots and no slot-span planning, and the row's final conv state lands
    // in its destination slot where the fork settle expects it.

    // The pass holds its own execution units (13.4c item 2). The engine dispatches it between
    // the single-lane turn reservations, so a row whose interior unit settled - every tail chunk
    // of a multi-chunk prompt - holds neither a permit nor growth, and mapping it would demand
    // pages nobody reserved. Reserving Prefill units for the selected rows here gives each one a
    // permit whose frontier covers exactly the columns the pass will execute, through the same
    // reserve_units the single-lane turn uses; the rows settle at the bottom of the pass. A
    // page shortage refuses the whole rectangle and leaves the rows queued, because the
    // single-lane path reclaims and retries per lane.
    std::array<SequenceHandle, kMaximumConcurrency> unit_sequences{};
    std::array<ExecutionUnit, kMaximumConcurrency> units{};
    for (std::size_t b = 0; b < batch; ++b) {
        unit_sequences[b]      = sequence_handle(rows[selected[b]].lane);
        units[b]               = ExecutionUnit{unit_sequences[b], ExecutionUnitKind::Prefill, 0};
    }
    const auto reservation =
        reserve_units(std::span<const ExecutionUnit>(units.data(), batch));
    if (!reservation.reserved) {
        reject("reserve", reservation.shortage.main_kv_pages,
               reservation.shortage.backend_kv_pages);
        return std::nullopt;
    }

    const std::int32_t width =
        models::text_arch::execution::prefill_class_for(static_cast<std::int32_t>(widest));
    const std::int32_t rows_n = static_cast<std::int32_t>(batch);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(width) * batch, 0);
    std::vector<std::int32_t> positions(ids.size(), 0);
    std::vector<std::int32_t> rope(ids.size(), 0);
    std::vector<std::int32_t> valid(batch, 0);
    std::vector<std::int32_t> kv_rows(batch, 0);
    std::vector<std::int32_t> src(batch, 0);
    std::vector<std::int32_t> dst(batch, 0);
    // One PLE lane per row, in the same row order as every other column of the rectangle.
    std::vector<std::int32_t> ple_slots(batch, 0);
    std::vector<std::int32_t> next_tokens(batch, 0);
    std::vector<float> loop_cd_flags;
    std::vector<float> row_loop_cd_flags;
    const bool loop_cd_gating = execution::loop_cd_flag_gating_enabled();
    if (loop_cd_gating) { loop_cd_flags.assign(ids.size(), 0.0F); }
    std::array<Tensor*, kMaximumConcurrency> tails{};
    std::array<bool, kMaximumConcurrency> finishes{};

    std::uint32_t visible   = 0;
    std::uint32_t processed = 0;
    for (std::size_t b = 0; b < batch; ++b) {
        const execution::PrefillRow& row = rows[selected[b]];
        SequenceState& sequence          = active_sequence(row.lane);
        const RequestControl::Prefill& staged = *requests[row.lane].prefill;
        // Map through the admission permit, exactly like the single-lane path does (prefill.cpp, the
        // advance_prefill entry): the permit's frontier is the coverage the unit reserved at bind time.
        // Mapping to `row.base + row.count` alone asks for pages nobody reserved, which is the
        // "required_pages=17 mapped_pages=16 reserved_pages=0" failure at a prompt that ends on a new
        // page.
        const std::uint32_t need = row.base + row.count;
        const auto& permit       = requests[row.lane].permit;
        const std::uint32_t main_coverage =
            permit ? std::max(permit->main_frontier, need) : need;
        const std::uint32_t backend_coverage = permit ? permit->backend_frontier : 0U;
        ensure_sequence_kv_mapped(sequence, main_coverage, backend_coverage);
        valid[b]     = static_cast<std::int32_t>(row.count);
        kv_rows[b]   = static_cast<std::int32_t>(row.kv_row);
        src[b]       = row.state_source;
        dst[b]       = row.state_destination;
        ple_slots[b] = static_cast<std::int32_t>(row.lane);
        tails[b]     = &sequence.tail_hidden;
        finishes[b]  = row.base + row.count >= staged.prompt_tokens;
        for (std::uint32_t t = 0; t < row.count; ++t) {
            const std::size_t at = static_cast<std::size_t>(
                models::text_arch::execution::prefill_batch_flat_column(
                    static_cast<std::int32_t>(t), static_cast<std::int32_t>(b), width));
            ids[at]       = staged.prompt.token_ids[row.base + t];
            positions[at] = static_cast<std::int32_t>(row.base + t);
            rope[at]      = static_cast<std::int32_t>(row.base + t + sequence.rope_delta);
        }
        if (loop_cd_gating && row.count > 0) {
            const auto& adapter = ninfer::loop::loop_adapter();
            const auto& prompt_tokens = staged.prompt.token_ids;
            row_loop_cd_flags.resize(row.count);
            const bool in_thinking = ninfer::loop::loop_think_state_after(
                prompt_tokens.data(), row.base, adapter.think_start_id, adapter.think_end_id, false);
            ninfer::loop::loop_cd_fill_omega(prompt_tokens.data() + row.base, row.count,
                                             adapter.cd_omega, adapter.cd_thinking,
                                             adapter.think_start_id, adapter.think_end_id, in_thinking,
                                             row_loop_cd_flags.data());
            for (std::uint32_t t = 0; t < row.count; ++t) {
                const std::size_t at = static_cast<std::size_t>(
                    models::text_arch::execution::prefill_batch_flat_column(
                        static_cast<std::int32_t>(t), static_cast<std::int32_t>(b), width));
                loop_cd_flags[at] = row_loop_cd_flags[t];
            }
        }
        visible = std::max(visible, row.base + row.count);
        processed += row.count;
    }

    const SequenceState& first = active_sequence(rows[selected[0]].lane);
    execution::PrefillContext schedule_state{
        {device, parameters, work, state_images->linear(),
         replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
         proposal_head, ple.get(), draft_conf},
        text_kv_view(first),
        {},
        decoder->text_kv,
        decoder->mtp_cache(),
        dflash ? &*dflash : nullptr,
        0,
        nullptr,
        nullptr,
        0,
        0,
        0,
        0,
        nullptr,
        0,
        &prefill_gpu_timer_};

    std::optional<execution::DFlashFeatureSink> dflash_sink;
    std::optional<execution::DFlashAppendContext> dflash_append_state;
    if (dflash_merged) {
        dflash_sink.emplace();
        dflash_sink->layers = std::span<const std::uint32_t>(draft_config->target_layer_ids);
        dflash_append_state.emplace(execution::DFlashAppendContext{schedule_state.execution,
                                                                   *dflash});
        for (std::size_t b = 0; b < batch; ++b) {
            dflash_append_state->lanes[b] =
                static_cast<std::int32_t>(rows[selected[b]].lane);
        }
    }
    execution::PrefillBatchPass pass{ids, positions, rope, valid, kv_rows, src, dst, ple_slots,
                                     width, rows_n};
    if (!loop_cd_flags.empty()) {
        pass.loop_cd_flags = std::span<const float>(loop_cd_flags);
    }
    if (dflash_sink && std::getenv("NINFER_DFLASH_BATCH_NO_CAPTURE") == nullptr) {
        pass.dflash_sink = &*dflash_sink;
        auto* append_state = &*dflash_append_state;
        pass.dflash_consume = [append_state](const Tensor& features, const Tensor& positions,
                                             const Tensor& counts) {
            execution::dflash_append_prefill_batch(*append_state, features, positions, counts);
        };
    }
    mark_workspace_usage(workspace_plan.text_prefill);
    const auto batch_started = Clock::now();
    execution::prefill_batch_pass(schedule_state, pass,
                                  ops::CausalAttentionExecutionEnvelope{visible, visible},
                                  next_tokens, std::span<Tensor* const>(tails.data(), batch));
    device.synchronize();
    const double merged_seconds =
        std::chrono::duration<double>(Clock::now() - batch_started).count();
    if (std::getenv("NINFER_PREFILL_BATCH_TIMING") != nullptr) {
        const double wall_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - batch_started).count();
        std::fprintf(stderr, "[prefill-merged-time] rows=%zu width=%d columns=%zu wall_ms=%.1f\n",
                     batch, width, static_cast<std::size_t>(width) * batch, wall_ms);
        std::fflush(stderr);
    }

    if (std::getenv("NINFER_MERGE_PROBE") != nullptr) {
        std::fprintf(stderr, "[merge-probe] batch=%zu width=%d visible=%u", batch, width, visible);
        for (std::size_t b = 0; b < batch; ++b) {
            const execution::PrefillRow& row = rows[selected[b]];
            std::fprintf(stderr,
                         " | b=%zu lane=%u kv=%u base=%u count=%u src=%d dst=%d tok=%d hid=%016llx",
                         b, row.lane, row.kv_row, row.base, row.count, src[b], dst[b],
                         next_tokens[b],
                         static_cast<unsigned long long>(
                             tail_hidden_checksum(*tails[b], device.stream)));
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }

    Program::MergedPrefillResult result;
    std::array<TokenId, kMaximumConcurrency> finished_tokens{};
    for (std::size_t b = 0; b < batch; ++b) {
        const execution::PrefillRow& row = rows[selected[b]];
        SequenceState& sequence          = active_sequence(row.lane);
        RequestControl& request          = requests[row.lane];
        RequestControl::Prefill& staged  = *request.prefill;
        // This merged pass owns the work for every selected row, so its wall time belongs in each
        // row's prefill total. Only the single-lane path accumulated this field before, leaving
        // rows finished by a merged pass with just an earlier fragment (or zero) and hiding
        // seconds of prefill from request timing and benchmarks.
        staged.elapsed_seconds += merged_seconds;
        const std::uint32_t prompt_tokens = staged.prompt_tokens;
        const std::uint32_t reused_base   = staged.base;
        const PrefixReusePath reused_path = staged.reuse;
        staged.cursor += row.count;
        sequence.text_kv_valid = staged.cursor;
        if (is_masked_draft_backend(speculative_backend)) {
            sequence.dflash_context_frontier = staged.cursor;
        }
        commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
        if (!finishes[b]) { continue; }
        if (staged.cursor != prompt_tokens) {
            throw std::logic_error("merged prefill finished a row off its frontier");
        }
        const TokenId token = static_cast<TokenId>(next_tokens[b]);
        validate_licensed_tokens(std::span<const TokenId>(&token, 1));
        if (sequence.ledger.size() != prompt_tokens) {
            throw std::logic_error("merged prefill ledger does not match prompt length");
        }
        sequence.ledger.push_back(token);
        sequence.prefix_identity.append_generated(1, sequence.rope_delta);
        sequence.prefix_digests.append_generated(std::span<const TokenId>(&token, 1),
                                                 sequence.rope_delta);
        sequence.text_kv_valid     = prompt_tokens;
        sequence.tail_hidden_valid = true;
        request.timings.prefill_seconds =
            std::max(0.0, staged.elapsed_seconds - staged.retired_vision_seconds);
        const bool prompt_frontier_capture =
            request.next_capture < request.capture_groups.size() &&
            request.capture_groups[request.next_capture].frontier == prompt_tokens;
        if (!prompt_frontier_capture) { request.prefill.reset(); }
        request.pending = PendingCandidate{.kind          = PendingKind::Begin,
                                           .base_E        = 0,
                                           .base_S        = 0,
                                           .prompt_tokens = prompt_tokens,
                                           .produced      = 1};
        request.lifecycle = Lifecycle::Pending;
        const std::size_t index    = result.count;
        result.lanes[index]        = row.lane;
        result.summaries[index]    = runtime::BeginSummary{.prompt_tokens = prompt_tokens,
                                                           .reused_prompt_tokens = reused_base,
                                                           .prefix_reuse_path    = reused_path};
        finished_tokens[index]     = token;
        ++result.count;
    }

    result.progress.processed_prompt_tokens = processed;
    for (std::size_t b = 0; b < batch; ++b) {
        result.processed_lanes[b]  = rows[selected[b]].lane;
        result.processed_tokens[b] = rows[selected[b]].count;
        ++result.processed_count;
    }
    if (result.count != 0) {
        result.progress.complete = true;
        const runtime::BatchedGeneratedRound round{
            .tokens     = std::span<const TokenId>(finished_tokens.data(), result.count),
            .row_counts = {},
            .row_stride = 1,
        };
        result.progress.pending.emplace(
            wrap_pending(std::span<const std::uint32_t>(result.lanes.data(), result.count), round));
    }
    if (std::getenv("NINFER_PREFILL_BATCH_EXEC") != nullptr) {
        std::fprintf(stderr, "[prefill-merged] rows=%zu width=%d columns=%zu finished=%zu\n", batch,
                     width, static_cast<std::size_t>(width) * batch, result.count);
        std::fflush(stderr);
    }
    // The pass held its own execution units: release them now, exactly as the engine's
    // single-lane cycle releases its turn's units. Settling is valid for both a continuing row
    // (its growth hands back to the committed frontier) and a finished one (the frontier is the
    // whole prompt); either way the lane's next unit reserves through the normal path again.
    for (std::size_t b = 0; b < batch; ++b) { settle_unit(rows[selected[b]].lane); }
    return result;
}
runtime::ExecutionTiming ProgramImpl::resolve_pending_raw(
    std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
    std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> discarded,
    std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (lanes.empty() || lanes.size() > max_concurrency || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || discarded.size() != lanes.size() ||
        prefix_execution_splits.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }

    if (lanes.size() == 1 && lanes.front() < max_concurrency &&
        requests[lanes.front()].pending.kind == PendingKind::Begin) {
        const std::uint32_t lane = lanes.front();
        if (requests[lane].lifecycle != Lifecycle::Pending) {
            throw std::logic_error("prefill pending token no longer matches Program state");
        }
        if (discarded.front()) {
            if (accepted_tokens.front() != 0 || !terminal.front()) {
                throw std::logic_error("discarded prefill pending decision is invalid");
            }
            clear_lane(active_sequence(lane), requests[lane]);
        } else {
            timing.pause();
            timing.include(resolve_non_speculative_pending(
                active_sequence(lane), requests[lane], accepted_tokens.front(),
                terminal.front() != 0, prefix_execution_splits.front(), failed_timing));
            timing.resume_post();
            // P4.2b: the prompt is complete. Start the permanent decode partition here, so its
            // one-off materialisation lands between the two phases instead of inside the first
            // decode window (a no-op unless the static placement form is planned).
            ninfer::models::text_arch::execution::pivot_experts_for_decode(device.stream);
        }
        return timing.finish();
    }

    // A merged prefill pass finishes several rows at once and every one of them carries the same Begin
    // kind, so the single-lane branch above is just the one-row case of this. Without this branch a
    // merged pass could execute and then have nowhere to commit, which is exactly the dead end the
    // feature sat in.
    const bool begin_batch = std::all_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) {
        return lane < max_concurrency && requests[lane].lifecycle == Lifecycle::Pending &&
               requests[lane].pending.kind == PendingKind::Begin;
    });
    if (begin_batch && lanes.size() > 1) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (discarded[row]) {
                if (accepted_tokens[row] != 0 || !terminal[row]) {
                    throw std::logic_error("discarded prefill pending decision is invalid");
                }
                clear_lane(active_sequence(lane), requests[lane]);
                continue;
            }
            timing.pause();
            timing.include(resolve_non_speculative_pending(
                active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                prefix_execution_splits[row], failed_timing));
            timing.resume_post();
        }
        // P4.2b deliberately does NOT start the partition here. This branch finishes several rows
        // at once while the remaining lanes of the same backend may still be prefilling; freezing
        // the pool mid-batch would leave that work without a seat. The permanent partition form is
        // single-lane only (the product form this route is measured on), and a multi-lane pass keeps
        // the historic first-decode-step pivot.
        return timing.finish();
    }

    // appendix FS (S-A): the dispatch follows the batch's pending KIND, not the engine's backend.
    // Past the draft's trained range decode_raw submits an ordinary round even under a masked draft,
    // and such a round is a complete single-token target step: PendingKind::Ordinary already means the
    // state advance is committed by the graph, so there is no draft prefix for the speculative replay
    // fold to accept. A batch never mixes the two kinds - the round type is per batch, and every lane
    // is resolved by the round that produced it - so "every row is ordinary" is the whole test, and
    // the loop below still rejects a row whose kind or lifecycle disagrees.
    const bool ordinary_batch =
        speculative_backend == SpeculativeBackend::None ||
        std::all_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) {
            return lane < max_concurrency && requests[lane].lifecycle == Lifecycle::Pending &&
                   requests[lane].pending.kind == PendingKind::Ordinary;
        });
    if (ordinary_batch) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (discarded[row]) {
                clear_lane(active_sequence(lane), requests[lane]);
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], failed_timing));
                timing.resume_post();
            }
        }
        return timing.finish();
    }

    const std::uint32_t fold_window =
        speculative_backend == SpeculativeBackend::Mtp && !lanes.empty()
            ? requests[lanes.front()].pending.mtp_window
            : 0U;
    const bool low_fold = fold_window != 0 && fold_window != draft_window;
    if (low_fold && (fold_window != adaptive_draft_window || !replay_fold_low)) {
        throw std::logic_error("MTP pending batch has no matching low-width ReplaySSM fold");
    }
    if (low_fold) {
        for (const std::uint32_t lane : lanes) {
            if (requests[lane].pending.mtp_window != fold_window) {
                throw std::logic_error("MTP pending batch has mixed ReplaySSM fold widths");
            }
        }
    }
    const ops::GdnReplayFoldPlan* active_fold =
        low_fold ? &*replay_fold_low : (replay_fold ? &*replay_fold : nullptr);
    if (!active_fold) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    // Loop-aware verification records pass 0 in the base replay bank and every extra pass p >= 1 in
    // the compact extra-pass bank. Fold exactly the passes the verifier executed: the active depth
    // of the loop adapter when the loop schedule ran (T = 1 keeps the single-pass record bank and
    // the old fold call). A physical pass-p state lives at base + p * base_slots, the same offset
    // loop_prepare_pass_bindings binds for the recurrent passes (base_slots is the active base
    // range, else slot_count / planned passes).
    const auto& loop_now = ninfer::loop::loop_adapter();
    const std::int32_t active_passes =
        (loop_now.loaded() && !ninfer::loop::loop_adapter_bypass())
            ? static_cast<std::int32_t>(loop_now.active_passes)
            : 1;
    if (active_passes < 1 || active_passes > kMaximumGdnReplayPasses) {
        throw std::logic_error("speculative pending batch has an unsupported loop pass count");
    }
    std::int32_t base_state_slots = 0;
    if (active_passes > 1) {
        const std::int32_t planned_passes = std::max<std::int32_t>(loop_now.num_passes, 1);
        const auto& linear_state          = state_images->linear();
        const std::int32_t state_slots    = linear_state.slot_count();
        if (state_slots <= 0 || state_slots % planned_passes != 0) {
            throw std::logic_error("loop: state image slots are not divisible by the pass count");
        }
        base_state_slots = linear_state.active_base_slots() > 0 ? linear_state.active_base_slots()
                                                                 : state_slots / planned_passes;
        if (base_state_slots <= 0 || base_state_slots > state_slots / planned_passes) {
            throw std::logic_error("loop: linear state base slots cannot carry the active passes");
        }
    }

    const std::size_t active_batch = lanes.size();
    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency * kMaximumGdnReplayPasses> fold_rows{};
    std::array<std::int32_t, kMaximumConcurrency> hidden_selectors{};
    bool needs_hidden_correction = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        const SequenceState& sequence   = active_sequence(lane);
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.prefix_identity.size() != pending.base_S ||
            sequence.prefix_digests.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (is_masked_draft_backend(speculative_backend) &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = discarded[row] ? 0U : accepted_tokens[row];
        if ((discarded[row] && accepted_tokens[row] != 0) ||
            (!discarded[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        const StateImageSelectors selectors = state_selectors(sequence);
        if (pending.tree_gdn_committed && std::getenv("NINFER_DF2_TREE16_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[tree16] pending fold skip row=%zu lane=%u source=%d destination=%d "
                         "produced=%u committed=%u\n",
                         row, lane, selectors.source, selectors.destination, pending.produced,
                         committed);
            std::fflush(stderr);
        }
        // Pass-major rows[p * active_batch + row]: pass p folds record row `row` of the compact
        // layer bank written by the verifier's pass p into the pass-p copy of the sequence's slot.
        for (std::int32_t pass = 0; pass < active_passes; ++pass) {
            fold_rows[static_cast<std::size_t>(pass) * active_batch + row] =
                ops::GdnReplayFoldRow{
                    .source_state_slot = selectors.source + pass * base_state_slots,
                    .destination_state_slot = selectors.destination + pass * base_state_slots,
                    // Tree-16 accept already committed the accepted GDN path into the destination
                    // slot (draft.cpp tree16_gdn_commit_path). Folding the tree-node record
                    // columns again as a chain rectangle would overwrite that state with the wrong
                    // node order; commit_columns=0 is the fold's documented no-op for the row.
                    .commit_columns = pending.tree_gdn_committed
                                          ? 0
                                          : static_cast<std::int32_t>(committed)};
        }
        const bool partial_terminal =
            !discarded[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    const auto tail_started = Clock::now();
    try {
        timing.resume_submit();
        if (active_passes == 1) {
            active_fold->execute(
                std::span<const ops::GdnReplayFoldRow>(fold_rows.data(), active_batch), device.stream);
        } else {
            // One fold launch over every pass: pass 0 reads the base layer bank, passes >= 1 read
            // the compact extra-pass bank, so no pass's GDN state commit is skipped.
            active_fold->execute(
                std::span<const ops::GdnReplayFoldRow>(fold_rows.data(),
                                                       active_batch * active_passes),
                static_cast<std::int32_t>(active_batch), active_passes, device.stream);
        }

        // Sparse acceptance reads counts. Publish only the prefix licensed by the Frontend.
        if (speculative_backend == SpeculativeBackend::DFlash2) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (discarded[row] || !requests[lanes[row]].sampling_host.token_counts) {
                    continue;
                }
                const auto count = static_cast<std::int32_t>(accepted_tokens[row]);
                Tensor ids =
                    io.dflash_decode->licensed_tokens.slice(1, static_cast<std::int32_t>(row), 1)
                        .slice(0, 0, count)
                        .view({count});
                Tensor counts =
                    token_counts.slice(1, static_cast<std::int32_t>(lanes[row]), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
                ops::increment_token_counts(ids, counts, device.stream);
            }
        }

        if (needs_hidden_correction) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if (speculative_backend == SpeculativeBackend::Mtp && io.mtp_decode) {
                const std::uint32_t round_window = requests[lanes.front()].pending.mtp_window;
                for (const std::uint32_t lane : lanes) {
                    if (requests[lane].pending.mtp_window != round_window) {
                        throw std::logic_error(
                            "MTP pending batch has mixed adaptive draft windows");
                    }
                }
                text_arch::MtpDecodeState* frame_ptr = &*io.mtp_decode;
                if (round_window != 0 && round_window != draft_window) {
                    if (round_window != adaptive_draft_window || !io.mtp_decode_low) {
                        throw std::logic_error("MTP pending batch has no matching adaptive frame");
                    }
                    frame_ptr = &*io.mtp_decode_low;
                }
                text_arch::MtpDecodeState& frame = *frame_ptr;
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else if (is_masked_draft_backend(speculative_backend) && io.dflash_decode) {
                text_arch::DFlashDecodeState& frame = *io.dflash_decode;
                selector_tensor                   = frame.proposal_extents.slice(0, 0, batch);
                hidden                            = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            core::copy_bytes(selector_tensor.data, hidden_selectors.data(),
                             lanes.size() * sizeof(std::int32_t),
                             core::TransferDirection::HostToDevice, device.stream);
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, state_images->continuation_hidden_store(),
                         device.stream,
                         state_images->continuation_hidden_slot_stride_bytes());
        }

        if (is_masked_draft_backend(speculative_backend)) {
            std::array<std::uint32_t, kMaximumConcurrency> append_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> append_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!discarded[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
            }
        }

        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        clear_execution_failure_lanes(lanes);
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = active_sequence(lanes[row]);
            RequestControl& request = requests[lanes[row]];
            if (discarded[row]) {
                clear_lane(sequence, request);
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            const std::uint32_t pending_window =
                speculative_backend == SpeculativeBackend::Mtp && pending.mtp_window != 0
                    ? pending.mtp_window
                    : draft_window;
            const std::uint32_t width = pending_window + 1U;
            settle_state_fork(sequence);
            if (const char* gdn_dump = std::getenv("NINFER_GDN_STATE_DUMP")) {
                // Diagnostic: hash every GDN layer's persistent conv/recurrent state for this row's
                // settled slot, so chain and tree commits after the same accepted tokens can be
                // compared without a debugger.
                try {
                    const int slot = state_store->physical_slot(sequence.state.read);
                    const auto& linear = state_images->linear();
                    std::FILE* file = std::fopen(gdn_dump, "ab");
                    if (file != nullptr) {
                        for (std::uint32_t layer = 0; layer < linear.layer_count(); ++layer) {
                            const Tensor conv = linear.conv_slot(layer, slot);
                            const Tensor rec  = linear.recurrent_slot(layer, slot);
                            std::vector<unsigned char> cb(conv.bytes());
                            std::vector<unsigned char> rb(rec.bytes());
                            CUDA_CHECK(cudaMemcpy(cb.data(), conv.data, cb.size(),
                                                  cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(rb.data(), rec.data, rb.size(),
                                                  cudaMemcpyDeviceToHost));
                            auto fnv = [](const std::vector<unsigned char>& bytes) {
                                std::uint64_t h = 1469598103934665603ULL;
                                for (const unsigned char b : bytes) {
                                    h ^= b;
                                    h *= 1099511628211ULL;
                                }
                                return h;
                            };
                            if (layer == 0) {
                                const std::string base(gdn_dump);
                                if (std::FILE* raw = std::fopen((base + ".conv").c_str(), "wb")) {
                                    std::fwrite(cb.data(), 1, cb.size(), raw);
                                    std::fclose(raw);
                                }
                                if (std::FILE* raw = std::fopen((base + ".rec").c_str(), "wb")) {
                                    std::fwrite(rb.data(), 1, rb.size(), raw);
                                    std::fclose(raw);
                                }
                            }
                            std::fprintf(file,
                                         "row=%zu lane=%u slot=%d layer=%u conv=%016llx "
                                         "rec=%016llx\n",
                                         row, lanes[row], slot, layer,
                                         static_cast<unsigned long long>(fnv(cb)),
                                         static_cast<unsigned long long>(fnv(rb)));
                        }
                        std::fflush(file);
                        std::fclose(file);
                    }
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "[gdn-state-dump] failed: %s\n", error.what());
                    std::fflush(stderr);
                }
            }
            const TokenId* token_base =
                speculative_backend == SpeculativeBackend::Mtp
                    ? mtp_host_egress->licensed_tokens.data() + row * width
                    : dflash_host_egress->licensed_tokens.data() + row * width;
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            commit_generated_prefix_identity(sequence, pending.base_S,
                                             std::span<const TokenId>(token_base, committed),
                                             prefix_execution_splits[row]);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count = 0;
                } else {
                    const std::int32_t next  = mtp_host_egress->next_extents[row];
                    sequence.mtp_draft_count = static_cast<std::uint32_t>(next);
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        sequence.mtp_drafts[step] =
                            mtp_host_egress->next_drafts[step * max_concurrency + row];
                    }
                }
            } else {
                sequence.dflash_context_frontier =
                    terminal[row] ? sequence.execution_frontier : pending.base_E;
            }

            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            if (terminal[row]) {
                request.lifecycle = Lifecycle::Finishable;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
        }
    } catch (...) {
        clear_execution_failure_lanes(lanes);
        throw;
    }
    return timing.finish();
}

runtime::PrefillStepResult ProgramImpl::advance_prefill(SequenceState& sequence,
                                                        RequestControl& request,
                                                        runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }

    RequestControl::Prefill& staged = *request.prefill;
    if (request.capture_pending) {
        throw std::logic_error("prefill cannot advance while a capture is pending");
    }
    const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                        .reused_prompt_tokens = staged.base,
                                        .prefix_reuse_path    = staged.reuse};
    std::uint32_t processed_prompt_tokens = 0;
    const auto started                    = Clock::now();
    try {
        StateImageSelectors selectors = state_selectors(sequence);
        Tensor rewrite_capture_hidden;
        Tensor* rewrite_capture_hidden_ptr = nullptr;
        if (request.next_capture < request.capture_groups.size()) {
            rewrite_capture_hidden = state_images->continuation_hidden_slot(selectors.destination);
            rewrite_capture_hidden_ptr = &rewrite_capture_hidden;
        }
        execution::PrefillContext schedule_state{
            {device, parameters, work, state_images->linear(),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, ple.get(), draft_conf},
            text_kv_view(sequence),
            mtp_kv_view(sequence),
            decoder->text_kv,
            decoder->mtp_cache(),
            dflash ? &*dflash : nullptr,
            staged.cursor,
            static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
            rewrite_capture_hidden_ptr,
            selectors.source,
            selectors.destination,
            staged.initial_mtp_extent,
            0,
            dflash_prefill_host_ingress,
            sequence.rope_delta,
            nullptr,
            {},
            static_cast<std::int32_t>(sequence.lane)};
        schedule_state.prefill_gpu_timer = &prefill_gpu_timer_;
        schedule_state.text_kv_table_row_host =
            text_kv_addresses->bound_row(sequence.kv->text);

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = sequence.tail_hidden;
            const execution::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            if (staged.vision) {
                execution::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                 bridge);
            } else {
                Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                const TokenId token = staged.prompt.token_ids[staged.base];
                core::copy_bytes(bridge_token.data, &token, sizeof(token),
                                 core::TransferDirection::HostToDevice, device.stream);
                execution::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                  bridge.position, bridge.rope_position, false);
            }
            sequence.mtp_kv_valid = staged.base;
            commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
            staged.mtp_bridge = MtpBridgeMode::None;
        }

        if (staged.cursor < staged.prompt_tokens) {
            const std::uint32_t nominal =
                std::min(prefill_chunk, staged.prompt_tokens - staged.cursor);
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            if (is_masked_draft_backend(speculative_backend)) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            std::uint32_t remaining          = nominal;
            std::uint32_t final_chunk_tokens = 0;
            bool finalized                   = false;
            while (remaining != 0) {
                schedule_state.text_kv_base           = staged.cursor;
                selectors                             = state_selectors(sequence);
                schedule_state.state_source_slot      = selectors.source;
                schedule_state.state_destination_slot = selectors.destination;
                schedule_state.dflash_kv_table_row =
                    sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend)
                                         : 0;
                if (request.next_capture < request.capture_groups.size()) {
                    rewrite_capture_hidden =
                        state_images->continuation_hidden_slot(selectors.destination);
                    schedule_state.rewrite_checkpoint_hidden = &rewrite_capture_hidden;
                } else {
                    schedule_state.rewrite_checkpoint_hidden = nullptr;
                }

                const bool final_candidate = staged.cursor + remaining == staged.prompt_tokens;
                const std::optional<std::uint32_t> capture_frontier =
                    request.next_capture < request.capture_groups.size()
                        ? std::optional<std::uint32_t>(
                              request.capture_groups[request.next_capture].frontier)
                        : std::nullopt;
                std::optional<std::uint32_t> split_frontier = capture_frontier;
                const auto rewrite_split                    = std::upper_bound(
                    staged.prompt.identity.rewrite_execution_frontiers.begin(),
                    staged.prompt.identity.rewrite_execution_frontiers.end(), staged.cursor);
                if (rewrite_split != staged.prompt.identity.rewrite_execution_frontiers.end() &&
                    (!split_frontier || *rewrite_split < *split_frontier)) {
                    split_frontier = *rewrite_split;
                }
                execution::PrefillChunkResult result;
                timing.pause();
                if (staged.vision) {
                    if (!workspace_plan.vision) {
                        throw std::logic_error("active Vision prefill lost its workspace plan");
                    }
                    mark_workspace_usage(workspace_plan.vision->capacity_bytes);
                    result = execution::prefill_multimodal_chunk(schedule_state, staged.prompt,
                                                                 *staged.vision, remaining,
                                                                 split_frontier, final_candidate);
                } else {
                    result = execution::prefill_text_chunk(
                        schedule_state, std::span<const TokenId>(staged.prompt.token_ids),
                        remaining, split_frontier, final_candidate);
                }
                timing.include(result.timing);
                // NINFER_PREFILL_TIMING brackets the whole chunk on the device (NINFER_DFLASH_TIMING's
                // segment tables add a sync per segment, this one adds none), so a draft segment
                // table can be read against what the chunk actually cost.
                if (std::getenv("NINFER_PREFILL_TIMING") != nullptr &&
                    schedule_state.prefill_gpu_timer != nullptr) {
                    std::fprintf(stderr, "[df] chunk tokens=%u gpu=%.2f ms\n",
                                 result.processed_tokens,
                                 static_cast<double>(schedule_state.prefill_gpu_timer->elapsed_ms()));
                    std::fflush(stderr);
                }
                timing.resume_post();
                if (result.processed_tokens == 0 || result.processed_tokens > remaining) {
                    throw std::logic_error("ordinary prefill chunk made invalid progress");
                }
                staged.cursor += result.processed_tokens;
                processed_prompt_tokens += result.processed_tokens;
                remaining -= result.processed_tokens;
                final_chunk_tokens     = result.processed_tokens;
                sequence.text_kv_valid = staged.cursor;
                if (staged.prepare_mtp) { sequence.mtp_kv_valid = staged.cursor; }
                if (is_masked_draft_backend(speculative_backend)) {
                    sequence.dflash_context_frontier = staged.cursor;
                }
                commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));

                // Prompt transitions are canonical immediately. If this was the first write after
                // an immutable source, close the Fork before potentially freezing a new rewrite.
                settle_state_fork(sequence);
                if (!result.last_layer_pruned) {
                    copy_tail(sequence,
                              prefill_hidden.slice(
                                  1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
                    sequence.tail_hidden_valid = true;
                } else {
                    // task-29: the pruned intermediate chunk skipped the last layer's hidden fold,
                    // so prefill_hidden holds no frame for its final column. Leave the tail hidden
                    // invalid; a later unpruned chunk (final or capture frontier) publishes it.
                    sequence.tail_hidden_valid = false;
                }
                const bool reached_capture = capture_frontier && staged.cursor == *capture_frontier;
                if (reached_capture) {
                    if (result.finalized) {
                        // The prompt-frontier state becomes publishable only after the generated
                        // Begin token is committed. commit() marks this capture group ready.
                    } else {
                        staged.elapsed_seconds +=
                            std::chrono::duration<double>(Clock::now() - started).count();

                        request.capture_pending = true;
                        return runtime::PrefillStepResult{
                            .summary                 = summary,
                            .processed_prompt_tokens = processed_prompt_tokens,
                            .timing                  = timing.finish(),
                        };
                    }
                }

                finalized = result.finalized;
                if (finalized || remaining == 0) { break; }
            }

            if (!finalized) {
                if (staged.cursor == staged.prompt_tokens) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                return runtime::PrefillStepResult{
                    .summary                 = summary,
                    .processed_prompt_tokens = processed_prompt_tokens,
                    .timing                  = timing.finish(),
                };
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            timing.resume_submit();
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(final_chunk_tokens) - 1, 1));
            // The other half of NINFER_MERGE_PROBE: the same story the merged pass prints, for the
            // lane that ran its chunk alone, so the two rows can be compared per lane.
            if (std::getenv("NINFER_MERGE_PROBE") != nullptr) {
                std::fprintf(
                    stderr,
                    "[merge-probe] single lane=%u base=%u count=%u src=%d dst=%d hid=%016llx\n",
                    sequence.lane, staged.prompt_tokens - final_chunk_tokens, final_chunk_tokens,
                    selectors.source, selectors.destination,
                    static_cast<unsigned long long>(
                        tail_hidden_checksum(sequence.tail_hidden, device.stream)));
                std::fflush(stderr);
            }
        } else {
            mark_workspace_usage(workspace_plan.ordinary_round);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            execution::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                          checked_i32(staged.prompt_tokens, "sample position"),
                                          ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (staged.prepare_mtp) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill);
                const auto bridge_rope =
                    prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                execution::mtp_bridge_and_propose(
                    schedule_state, io.token, sequence.tail_hidden,
                    checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                    bridge_rope, staged.initial_mtp_extent != 0);
                sequence.mtp_kv_valid = staged.prompt_tokens;
                commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
                staged.mtp_bridge = MtpBridgeMode::None;
            }
        }

        copy_round_token();
        std::array<TokenId, text_arch::kMtpDecodeMaximumDrafts> initial_drafts{};
        if (staged.prepare_mtp && staged.initial_mtp_extent != 0) {
            core::copy_bytes(initial_drafts.data(), io.mtp->draft_tokens.data,
                             staged.initial_mtp_extent * sizeof(TokenId),
                             core::TransferDirection::DeviceToHost, device.stream);
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        const double vision_seconds = staged.retired_vision_seconds +
                                      (staged.vision ? staged.vision->elapsed_seconds() : 0.0);
        const std::uint32_t prompt_tokens = staged.prompt_tokens;

        validate_licensed_tokens(std::span<const TokenId>(host_tokens, 1));
        if (sequence.ledger.size() != prompt_tokens) {
            throw std::logic_error("candidate token ledger does not match prompt length");
        }
        sequence.ledger.push_back(host_tokens[0]);
        sequence.prefix_identity.append_generated(1, sequence.rope_delta);
        sequence.prefix_digests.append_generated(std::span<const TokenId>(host_tokens, 1),
                                                 sequence.rope_delta);
        sequence.text_kv_valid = prompt_tokens;
        if (staged.prepare_mtp) {
            if (sequence.mtp_kv_valid != prompt_tokens) {
                throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
            }
            sequence.mtp_draft_count = staged.initial_mtp_extent;
            std::copy_n(initial_drafts.begin(), staged.initial_mtp_extent,
                        sequence.mtp_drafts.begin());
        } else if (is_masked_draft_backend(speculative_backend) &&
                   sequence.dflash_context_frontier != prompt_tokens) {
            throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
        }
        sequence.tail_hidden_valid = true;
        request.timings.vision_seconds += vision_seconds;
        request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
        if (staged.vision) { staged.vision->retire_handoff(); }

        const bool prompt_frontier_capture =
            request.next_capture < request.capture_groups.size() &&
            request.capture_groups[request.next_capture].frontier == prompt_tokens;
        if (!prompt_frontier_capture) { request.prefill.reset(); }
        request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                             .base_E        = 0,
                                             .base_S        = 0,
                                             .prompt_tokens = prompt_tokens,
                                             .produced      = 1};
        request.lifecycle = Lifecycle::Pending;
        return runtime::PrefillStepResult{
            .summary = summary,
            .round   = runtime::GeneratedRound{.tokens = std::span<const TokenId>(host_tokens, 1)},
            .processed_prompt_tokens = processed_prompt_tokens,
            .complete                = true,
            .timing                  = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        const std::uint32_t lane = sequence.lane;
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        throw;
    }
}


} // namespace ninfer::models::text_arch::detail
