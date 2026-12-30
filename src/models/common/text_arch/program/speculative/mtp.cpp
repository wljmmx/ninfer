#include "ninfer/ops/speculative_round.h"
#include "models/common/text_arch/program/graph_execution.h"
#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "core/nvtx.h"
#include "core/transfer.h"
#include "ninfer/ops/mtp_round.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/scalar.h"
#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace ninfer::models::text_arch::execution {
namespace {

// NINFER_MTP_DRAFT_PROBE=1 (eager path only): the teacher-forcing view of one MTP round - each
// draft column's token against the target's own greedy token for that column, without the
// accepted-prefix gating `accepted_per_position` applies. A position whose standalone agreement is
// high while the accepted count is zero points at the chain/verify bookkeeping, not the draft math.
void mtp_draft_probe(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k) {
    static const bool enabled = std::getenv("NINFER_MTP_DRAFT_PROBE") != nullptr;
    if (!enabled || batch_size < 1 || k == 0) { return; }
    auto& frame = state.frame;
    cudaStream_t stream = state.execution.device.stream;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * batch_size);
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(k + 1) * batch_size);
    std::vector<std::int32_t> accepted(static_cast<std::size_t>(batch_size));
    core::copy_bytes(drafts.data(), frame.current_drafts.data, drafts.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, stream);
    core::copy_bytes(tokens.data(), frame.target_argmax.data, tokens.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, stream);
    core::copy_bytes(accepted.data(), frame.accepted_drafts.data,
                     accepted.size() * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::int32_t row = 0; row < batch_size; ++row) {
        std::fprintf(stderr, "[mtp-draft-probe] k=%u accepted=%d drafts=[", k, accepted[row]);
        for (std::uint32_t j = 0; j < k; ++j) {
            std::fprintf(stderr, "%d%s", drafts[static_cast<std::size_t>(j) * batch_size + row],
                         j + 1 == k ? "" : ",");
        }
        std::fprintf(stderr, "] target=[");
        for (std::uint32_t j = 0; j < k; ++j) {
            std::fprintf(stderr, "%d%s", tokens[static_cast<std::size_t>(j) * batch_size + row],
                         j + 1 == k ? "" : ",");
        }
        std::fprintf(stderr, "] agree=[");
        for (std::uint32_t j = 0; j < k; ++j) {
            const bool agree =
                drafts[static_cast<std::size_t>(j) * batch_size + row] ==
                tokens[static_cast<std::size_t>(j) * batch_size + row];
            std::fprintf(stderr, "%d%s", agree ? 1 : 0, j + 1 == k ? "" : ",");
        }
        std::fprintf(stderr, "]\n");
    }
    std::fflush(stderr);
}
} // namespace

void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding) {
    if (!state.mtp_kv.valid() || !state.execution.io.mtp) {
        throw std::logic_error("MTP bridge requires MTP storage");
    }
    if (rope_position.size() != 3) {
        throw std::invalid_argument("MTP bridge requires one three-axis rope position");
    }
    state.execution.work.reset();
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache,
                     state.execution.ple);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);

    Tensor position_view = state.execution.io.mtp->target_positions.slice(0, 0, 1);
    ops::set_i32_scalar(position_view, position, state.execution.device.stream);
    Tensor mtp_hidden         = state.execution.io.mtp->ar_hidden;
    Tensor conditioning       = state.execution.io.mtp->ar_conditioning;
    Tensor logits             = state.execution.io.logits.slice(1, 0, 1);
    Tensor draft0             = state.execution.io.mtp->draft_tokens.slice(0, 0, 1);
    Tensor rope_position_view = state.execution.work.alloc(DType::I32, {1, 3});
    // V10-12: direction named at the call site.
    core::copy_bytes(rope_position_view.data, rope_position.data(), rope_position.size_bytes(),
                     core::TransferDirection::HostToDevice, state.execution.device.stream);
    const auto bridge_visible = static_cast<std::uint32_t>(position + 1);
    const ops::CausalAttentionExecutionEnvelope bridge_envelope{bridge_visible, bridge_visible};
    card.mtp_forward_batch(next_token, previous_hidden, position_view, bridge_envelope, mtp_hidden,
                           build_proposal ? 0 : -1, build_proposal ? &logits : nullptr,
                           build_proposal ? &draft0 : nullptr, &rope_position_view, next_embedding,
                           &conditioning);
    if (!build_proposal) { return; }

    if (state.mtp_proposal_extent == 0 ||
        state.mtp_proposal_extent >
            static_cast<std::uint32_t>(state.execution.io.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP bridge proposal extent is outside the configured window");
    }

    Tensor ar_position = state.execution.io.mtp->position.slice(0, 0, 1);
    ops::set_i32_scalar(ar_position, position + 1, state.execution.device.stream);
    for (int i = 1; i < static_cast<int>(state.mtp_proposal_extent); ++i) {
        Tensor previous_token = state.execution.io.mtp->draft_tokens.slice(0, i - 1, 1);
        Tensor next_draft     = state.execution.io.mtp->draft_tokens.slice(0, i, 1);
        const auto visible    = static_cast<std::uint32_t>(position + i + 1);
        const ops::CausalAttentionExecutionEnvelope envelope{visible, visible};
        // The step conditions on the previous step's residual (the four-stream form's pre-final-mixer
        // feature) and publishes the head's sample for the proposal; the two are one tensor on a
        // single-stream model.
        card.mtp_forward_ar_step(previous_token, conditioning, ar_position, envelope, mtp_hidden,
                                 logits, next_draft, {}, &conditioning);
        ops::increment_i32_scalar(ar_position, state.execution.device.stream);
    }
}

auto mtp_decode_batch_body(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                           MtpCausalAttentionEnvelopes envelopes, SpeculativePhase phase) {
    return [&state, batch_size, k, envelopes, phase] {
        const bool mtp_trace = std::getenv("NINFER_SPEC_TRACE") != nullptr;
        if (mtp_trace) {
            std::fprintf(stderr, "[spec-body] enter batch=%d k=%u phase=%d\n", batch_size, k,
                         static_cast<int>(phase));
            std::fflush(stderr);
        }
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency) ||
            k == 0 || k > kMtpDecodeMaximumDrafts) {
            throw std::logic_error("MTP decode batch state is incomplete");
        }

        text_arch::MtpDecodeState& frame = state.frame;
        const std::int32_t width       = static_cast<std::int32_t>(k) + 1;
        // Two widths: the conditioning frame the draft block reads (hidden*count on a four-stream
        // model, hidden otherwise) and the head's 2560-wide sample.
        const auto& text_config = state.execution.parameters.model.config().text;
        const std::int32_t frame_width =
            text_config.hc ? dimension(text_config.hc->stream_width(text_config.hidden_size))
                           : dimension(text_config.hidden_size);
        const std::int32_t sample_width = dimension(text_config.hidden_size);
        state.execution.work.reset();
        // Round merges the Forward and Finish phases into one captured graph so the
        // engine submits one cudaGraphLaunch per decode round instead of two (each
        // extra WDDM submission costs ~2.5 ms of GPU idle time on sm_89). The H2D
        // ingress copy is shared; a work.reset() between the phases preserves the
        // per-phase workspace footprint the capture was sized for.
        const bool round = phase == SpeculativePhase::Round;
        // task-57 P2q: verify+accept-only phase (draft stays in a separate eager Draft call) so the
        // captured family can be the target verify + accept alone. Two new phases:
        //   VerifyAccept = ingress copy + target verify + target accept, returns before the draft;
        //   Draft        = the alignment / AR / proposal pass only (no verify, no accept).
        const bool verify_accept = phase == SpeculativePhase::VerifyAccept;
        if (phase == SpeculativePhase::Forward || round || verify_accept) {
            core::copy_bytes(frame.ingress.data, &state.host_ingress,
                             sizeof(text_arch::MtpDecodeIngress),
                             core::TransferDirection::HostToDevice,
                             state.execution.device.stream);
        }
        if (mtp_trace) {
            std::fprintf(stderr, "[spec-body] ingress staged\n");
            std::fflush(stderr);
        }

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, &state.mtp_cache, state.execution.ple);
        // The merged Round body runs the draft/proposal inside the same capture as verify+accept,
        // so it must honour the tier-0 head too (not only the split eager Draft phase).
        card.set_mtp_tier0_active(state.mtp_tier0_active);
        Tensor anchors            = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers          = frame.base_frontiers.slice(0, 0, batch_size);
        Tensor budgets            = frame.remaining_budgets.slice(0, 0, batch_size);
        Tensor current_extents    = frame.current_extents.slice(0, 0, batch_size);
        Tensor target_valid       = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor current_drafts     = frame.current_drafts.slice(1, 0, batch_size);
        Tensor target_rope        = frame.target_rope_positions.slice(1, 0, batch_size);
        Tensor text_rows          = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor mtp_rows           = frame.mtp_kv_table_rows.slice(0, 0, batch_size);
        Tensor state_sources      = frame.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = frame.state_destination_slots.slice(0, 0, batch_size);
        Tensor rope_deltas        = frame.rope_deltas.slice(0, 0, batch_size);
        Tensor verify_ids         = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions   = frame.target_positions.slice(1, 0, batch_size);
        Tensor target_tokens      = frame.target_argmax.slice(1, 0, batch_size);
        Tensor target_logits      = frame.target_logits.slice(2, 0, batch_size);
        Tensor target_hidden      = frame.target_hidden.slice(2, 0, batch_size);
        Tensor selected_hidden    = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens    = frame.licensed_tokens.slice(1, 0, batch_size);
        Tensor licensed_counts    = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted           = frame.accepted_drafts.slice(0, 0, batch_size);
        Tensor next_extents       = frame.next_extents.slice(0, 0, batch_size);
        Tensor alignment_ids      = frame.alignment_ids.slice(1, 0, batch_size);
        Tensor alignment_hidden   = frame.alignment_hidden.slice(2, 0, batch_size);
        Tensor ar_hidden          = frame.ar_hidden.slice(1, 0, batch_size);
        Tensor next_hidden        = frame.next_hidden.slice(1, 0, batch_size);
        Tensor ar_positions       = frame.ar_positions.slice(0, 0, batch_size);
        Tensor ar_rope_positions  = frame.ar_rope_positions.slice(0, 0, batch_size);
        Tensor ar_valid_columns   = frame.ar_valid_columns.slice(0, 0, batch_size);
        Tensor next_drafts        = frame.next_drafts.slice(0, 0, batch_size);
        Tensor candidate_ids      = frame.candidate_ids.slice(2, 0, batch_size);
        Tensor proposal_q         = frame.proposal_q.slice(2, 0, batch_size);
        // Per-column Loop dual-coda gate, flat b*width+t like verify_ids (the bound tensor is
        // [width, batch_capacity]; the leading batch_size rows are contiguous from its address).
        Tensor loop_cd_flags      = frame.loop_cd_flags.slice(1, 0, batch_size);
        // The conditioning frames are sized for the maximum batch, so they need the same per-round
        // slice as every other tensor here: the decode-batch entry point checks an exact
        // [frame, width, batch] shape, and a max-batch buffer is not that shape when a round runs
        // with fewer rows (measured: {5120,4,8} passed for a batch=1 round -> "MTP decode batch
        // conditioning shape mismatch").
        Tensor alignment_conditioning = frame.alignment_conditioning.slice(2, 0, batch_size);
        Tensor ar_conditioning        = frame.ar_conditioning.slice(1, 0, batch_size);

        // P4.2d: Host mirrors of the verify rectangle's QSA metadata (see TargetVerifyFrameView).
        std::vector<std::int32_t> host_verify_positions(static_cast<std::size_t>(width) * batch_size);
        std::vector<std::int32_t> host_verify_valid(batch_size);
        std::vector<std::int32_t> host_verify_rows(batch_size);
        for (std::int32_t row = 0; row < batch_size; ++row) {
            const std::int32_t extent = std::max(
                0, std::min(state.host_ingress.current_extents[row],
                            static_cast<std::int32_t>(k)));
            for (std::int32_t column = 0; column < width; ++column) {
                host_verify_positions[static_cast<std::size_t>(row) * width + column] =
                    state.host_ingress.base_frontiers[row] + std::min(column, extent);
            }
            host_verify_valid[row] = state.host_ingress.target_valid_columns[row];
            host_verify_rows[row]  = state.host_ingress.text_kv_table_rows[row];
        }
        TargetVerifyFrameView verify{            .ids                     = verify_ids,
            .cache_positions         = target_positions,
            .rope_positions          = target_rope,
            .valid_columns           = target_valid,
            .kv_table_rows           = text_rows,
            .state_source_slots      = state_sources,
            .state_destination_slots = state_destinations,
            .target_hidden           = target_hidden,
            .target_logits           = target_logits,
            .target_tokens           = target_tokens,
            .drafts                  = current_drafts,
            .current_extents         = current_extents,
            .candidate_ids           = candidate_ids,
            .proposal_q              = proposal_q,
            .frontiers               = frontiers,
            .anchors                 = anchors,
            .licensed_tokens         = licensed_tokens,
            .licensed_counts         = licensed_counts,
            .accepted_drafts         = accepted,
            .selected_hidden         = selected_hidden,
            // The verify rectangle's PLE slots are the rows' lanes, which this round's ingress
            // already carries on the Host: a window names one slot per row, and only the accepted
            // prefix of each row enters that slot's nine-column history.
            .ple_slots               = std::span<const std::int32_t>(state.host_ingress.ple_slots.data(),
                                                                     static_cast<std::size_t>(batch_size)),
            .replay_records          = state.execution.replay_records,
            .sampling                = frame.sampling,
            // The rectangle argmaxes under these bitmaps, so its bonus column answers with a token
            // the request's grammar admits. One bitmap position per column: `width` is `k + 1`,
            // which is exactly the `draft_window + 1` positions the row's block holds. Every row is
            // bound - an unconstrained one carries all ones, refreshed this round - so neither the
            // pointer nor the decision to read it changes between requests of the same shape.
            .row_masks      = std::span<const ops::SamplingMask>(
                state.host_ingress.verify_masks.data(), static_cast<std::size_t>(batch_size)),
            .mask_positions = static_cast<std::int32_t>(k) + 1,
            .host_cache_positions = host_verify_positions,
            .host_valid_columns   = host_verify_valid,
            .host_table_rows      = host_verify_rows,
            .loop_cd_flags        = &loop_cd_flags,
        };
        if (phase == SpeculativePhase::Forward) {
            ops::speculative_prepare_verify_inputs(anchors, current_drafts, frontiers,
                                                   current_extents, verify_ids, target_positions,
                                                   state.execution.device.stream);
            nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp,
                                           static_cast<std::uint64_t>(width) * batch_size);
            // Name the frame the target verify ran with: a shape failure here is otherwise a bare
            // Op message, and the frame width is the one property this file widens for HC models.
            try {
                target_verify_forward(state.execution, card, verify, envelopes.target_verify);
            } catch (const std::exception& error) {
                throw std::runtime_error(std::string("MTP target verify (frame ") +
                                         std::to_string(frame_width) + "): " + error.what());
            }
            return;
        }
        if (round || verify_accept) {
            ops::speculative_prepare_verify_inputs(anchors, current_drafts, frontiers,
                                                   current_extents, verify_ids, target_positions,
                                                   state.execution.device.stream);
            if (mtp_trace) {
                std::fprintf(stderr, "[spec-body] verify inputs prepared\n");
                std::fflush(stderr);
            }
            nvtx::ScopedRange target_range(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp,
                                           static_cast<std::uint64_t>(width) * batch_size);
            target_verify_forward(state.execution, card, verify, envelopes.target_verify);
            if (mtp_trace) {
                std::fprintf(stderr, "[spec-body] target verify returned\n");
                std::fflush(stderr);
            }
            // Forward's workspace (partial splits, attention tiles) is dead now;
            // reset so the Finish portion reuses the same arena footprint the
            // split-phase capture was sized for.
            state.execution.work.reset();
        }
        if (phase != SpeculativePhase::Draft) {
        target_accept(state.execution, state.continuation_hidden_store, verify,
                      state.continuation_hidden_slot_stride_bytes);
        }
        if (mtp_trace) {
            std::fprintf(stderr, "[spec-body] target accept returned\n");
            std::fflush(stderr);
        }
        if (verify_accept) {
            // The Host must see the accepted counts before the eager Draft body can place its
            // QSA tail snapshot. The captured Round body already copies egress at the end; do
            // the same for the split verify+accept phase so the existing synchronize in
            // decode_mtp_batch publishes licensed_counts/accepted_drafts.
            core::copy_bytes(&state.host_egress, frame.egress.data,
                             sizeof(text_arch::MtpDecodeEgress),
                             core::TransferDirection::DeviceToHost,
                             state.execution.device.stream);
            return;
        }

        // NINFER_MTP_ALIGN_PROBE=<tag>: teacher-forced per-column read-out over the first rounds.
        // The alignment pass ran the draft block over the verify window on the TARGET's pre-final
        // frames, so column j's head output is the draft quality at that position given the window
        // prefix (teacher forcing), not the auto-regressive chain's own frame. Cumulative agreement
        // per column separates "tail miss is chain roll-out" from "draft quality decays".
        if (const char* tag = std::getenv("NINFER_MTP_ALIGN_PROBE")) {
            static std::array<std::int64_t, 32> align_agree{};
            static std::int64_t align_rounds = 0;
            ++align_rounds;
            cudaStream_t s = state.execution.device.stream;
            const auto& text_config = state.execution.parameters.model.config().text;
            const auto vocab = dimension(text_config.vocab_size);
            const auto hidden = dimension(text_config.hidden_size);
            const int width = static_cast<int>(verify_ids.ne[0]);
            void* logits_dev = nullptr;
            void* token_dev = nullptr;
            CUDA_CHECK(cudaMalloc(&logits_dev, static_cast<std::size_t>(vocab) *
                                                   sizeof(std::uint16_t) * batch_size));
            CUDA_CHECK(cudaMalloc(&token_dev, sizeof(std::int32_t) * batch_size));
            Tensor logits(logits_dev, DType::BF16, {vocab, batch_size});
            Tensor token(token_dev, DType::I32, {batch_size});
            std::fprintf(stderr, "[mtp-align %s] rounds=%lld", tag,
                         static_cast<long long>(align_rounds));
            for (int column = 0; column < width && column < 32; ++column) {
                auto* base = static_cast<unsigned char*>(alignment_hidden.data) +
                             static_cast<std::size_t>(column) * hidden * batch_size *
                                 dtype_size(DType::BF16);
                Tensor hidden_col(base, DType::BF16, {hidden, batch_size});
                card.mtp_propose_batch(hidden_col, logits, token);
                std::vector<std::int32_t> token_host(static_cast<std::size_t>(batch_size));
                std::vector<std::int32_t> target_host(static_cast<std::size_t>(batch_size));
                CUDA_CHECK(cudaMemcpyAsync(token_host.data(), token_dev,
                                           token_host.size() * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, s));
                const auto* targets = static_cast<const std::int32_t*>(target_tokens.data) +
                                      static_cast<std::size_t>(column) * batch_size;
                CUDA_CHECK(cudaMemcpyAsync(target_host.data(), targets,
                                           target_host.size() * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                for (int row = 0; row < batch_size; ++row) {
                    align_agree[column] += token_host[static_cast<std::size_t>(row)] ==
                                                   target_host[static_cast<std::size_t>(row)]
                                               ? 1
                                               : 0;
                }
                std::fprintf(stderr, " c%d=%lld/%lld", column,
                             static_cast<long long>(align_agree[column]),
                             static_cast<long long>(align_rounds * batch_size));
            }
            std::fputc('\n', stderr);
            std::fflush(stderr);
            CUDA_CHECK(cudaFree(logits_dev));
            CUDA_CHECK(cudaFree(token_dev));
        }

        // NINFER_MTP_COLUMN_PROBE=<tag>: the same per-column read-out the DFlash2 path publishes,
        // so the two backends' verify rectangles can be compared column by column on one artifact.
        // One round only - the read-back is a full column of the vocabulary per column.
        if (const char* tag = std::getenv("NINFER_MTP_COLUMN_PROBE")) {
            static bool told = false;
            if (!told) {
                told = true;
                cudaStream_t s = state.execution.device.stream;
                const auto vocab = dimension(
                    state.execution.parameters.model.config().text.vocab_size);
                const auto width = verify_ids.ne[0];
                std::vector<std::uint16_t> raw(static_cast<std::size_t>(vocab));
                std::vector<float> logits(static_cast<std::size_t>(vocab));
                std::fprintf(stderr, "[mtp-cols %s]", tag);
                for (std::int32_t column = 0; column < width; ++column) {
                    const Tensor logit_column =
                        target_logits.slice(1, column, 1).slice(2, 0, 1).view({vocab});
                    core::copy_bytes(raw.data(), logit_column.data,
                                     raw.size() * sizeof(std::uint16_t),
                                     core::TransferDirection::DeviceToHost, s);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    float top1 = -1e30F, top2 = -1e30F;
                    std::int32_t best = 0;
                    for (std::size_t i = 0; i < raw.size(); ++i) {
                        const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16U;
                        float value              = 0.0F;
                        std::memcpy(&value, &bits, sizeof(float));
                        if (value > top1) {
                            top2 = top1;
                            top1 = value;
                            best = static_cast<std::int32_t>(i);
                        } else if (value > top2) {
                            top2 = value;
                        }
                    }
                    std::fprintf(stderr, " c%d=(%d,%.2f)", column, best, double(top1 - top2));
                }
                std::fputc('\n', stderr);
                std::fflush(stderr);
            }
        }

        {
            nvtx::ScopedRange draft_range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Mtp,
                                          static_cast<std::uint64_t>(k) * batch_size);
            ops::mtp_prepare_next_round(verify_ids, anchors, accepted, frontiers, budgets,
                                        licensed_counts, rope_deltas, alignment_ids, next_extents,
                                        ar_positions, ar_rope_positions, ar_valid_columns,
                                        static_cast<std::int32_t>(state.text_cache.max_context()),
                                        state.execution.device.stream);
            {
                // P0 (task-57): the alignment block consumes the wide verify rectangle's columns;
                // it must not take the one-token host-leg partition either (this was the MTP
                // near-tier crash with host_leg + a 123-bank seat plan). The per-step AR draft
                // calls below keep host-leg for columns==1.
                ::VerificationPassScope alignment_verify_scope;
                card.mtp_forward_decode_batch(alignment_ids, target_hidden, target_positions,
                                              target_rope, licensed_counts, mtp_rows,
                                              envelopes.batch, alignment_hidden,
                                              &alignment_conditioning);
            }
            if (phase == SpeculativePhase::Draft && state.mtp_cache.has_qsa() &&
                state.qsa_tail_snapshots != nullptr) {
                auto& mtp_cache = const_cast<text_arch::PagedKVCache&>(state.mtp_cache);
                const std::size_t snapshot_bytes = state.mtp_cache.qsa_tail_slot_bytes();
                static const bool profile =
                    std::getenv("NINFER_MTP_QSA_SNAPSHOT_PROFILE") != nullptr;
                const auto snapshot_begin = std::chrono::steady_clock::now();
                state.qsa_tail_snapshots->assign(static_cast<std::size_t>(batch_size),
                                                 std::vector<std::byte>(snapshot_bytes));
                for (std::int32_t row = 0; row < batch_size; ++row) {
                    const std::int32_t slot = state.host_ingress.mtp_kv_table_rows[row];
                    mtp_cache.copy_qsa_tail_slot_to(
                        slot, (*state.qsa_tail_snapshots)[static_cast<std::size_t>(row)].data(),
                        state.execution.device.stream);
                }
                const auto snapshot_enqueued = std::chrono::steady_clock::now();
                // The D2H snapshot is consumed only after the AR chain; make it visible before
                // any later restore enqueues its H2D copy on the same stream.
                if (cudaStreamSynchronize(state.execution.device.stream) != cudaSuccess) {
                    throw std::runtime_error("MTP QSA tail snapshot synchronize failed");
                }
                if (profile) {
                    const auto snapshot_synced = std::chrono::steady_clock::now();
                    const auto enqueue_ms = std::chrono::duration<double, std::milli>(
                                                snapshot_enqueued - snapshot_begin)
                                                .count();
                    const auto sync_ms = std::chrono::duration<double, std::milli>(
                                             snapshot_synced - snapshot_enqueued)
                                             .count();
                    std::fprintf(stderr,
                                 "[mtp-qsa-profile] call phase=snapshot rows=%d bytes=%zu "
                                 "enqueue_ms=%.4f sync_ms=%.4f total_ms=%.4f\n",
                                 batch_size, snapshot_bytes, enqueue_ms, sync_ms,
                                 enqueue_ms + sync_ms);
                    std::fflush(stderr);
                }
            }
            ops::speculative_select_accepted_hidden(alignment_hidden, accepted, ar_hidden,
                                                    state.execution.device.stream);
            // The selector op takes the batch from hidden.ne[2], so the source and destination have
            // to be this round's slices: the max-batch regions carry eight columns and would be
            // rejected against a batch=1 selector vector.
            ops::speculative_select_accepted_hidden(alignment_conditioning, accepted,
                                                    ar_conditioning,
                                                    state.execution.device.stream);

            Tensor proposal_logits = frame.proposal_logits.slice(1, 0, batch_size);
            Tensor draft0          = next_drafts.slice(1, 0, 1).view({batch_size});

            // Top-16 proposal: fills candidate_ids[:, step, :] and proposal_q[:, step, :]
            // using the logits_topk_softmax kernel with column_stride = 16 * k (the
            // [16, k, batch] tensor's batch stride). The base pointer is offset by
            // step * 16 to write into the correct draft position.
            constexpr std::int32_t topk_width = 16;
            const std::int32_t candidate_stride = topk_width * static_cast<std::int32_t>(k);
            auto step_candidate_view = [&](std::int32_t step) {
                return Tensor(
                    static_cast<unsigned char*>(candidate_ids.data) +
                        static_cast<std::size_t>(step) * topk_width * sizeof(std::int32_t),
                    DType::I32, {topk_width, batch_size});
            };
            auto step_proposal_view = [&](std::int32_t step) {
                return Tensor(
                    static_cast<unsigned char*>(proposal_q.data) +
                        static_cast<std::size_t>(step) * topk_width * sizeof(float),
                    DType::FP32, {topk_width, batch_size});
            };

            Tensor step0_ids   = step_candidate_view(0);
            Tensor step0_probs = step_proposal_view(0);
            // The proposal head is trained on its own reduced distribution, so leaving it unmasked
            // keeps the top-k candidates where the model actually puts them and lets the verifier
            // reject the illegal ones. Masking it instead forces the full-vocabulary head (the
            // bitmap is over the public vocabulary) and measured 0.370 against 0.465 acceptance.
            // NINFER_MTP_MASK_PROPOSAL=1 restores the masked proposal for comparison.
            const ops::SamplingMask proposal_mask =
                std::getenv("NINFER_MTP_MASK_PROPOSAL") != nullptr
                    ? state.host_ingress.sampling[0].mask
                    : ops::SamplingMask{};
            card.mtp_propose_topk_strided(ar_hidden, proposal_logits, draft0, step0_ids,
                                          step0_probs, topk_width, candidate_stride,
                                          proposal_mask, 0,
                                          static_cast<std::int32_t>(k + 1) *
                                              proposal_mask.stride);
            for (std::uint32_t step = 0; step + 1 < k; ++step) {
                Tensor previous =
                    next_drafts.slice(1, static_cast<std::int32_t>(step), 1).view({batch_size});
                Tensor next =
                    next_drafts.slice(1, static_cast<std::int32_t>(step + 1), 1).view({batch_size});
                Tensor position =
                    ar_positions.slice(1, static_cast<std::int32_t>(step), 1).view({1, batch_size});
                Tensor rope = ar_rope_positions.slice(1, static_cast<std::int32_t>(step), 1)
                                  .view({1, batch_size});
                Tensor valid = ar_valid_columns.slice(1, static_cast<std::int32_t>(step), 1)
                                   .view({batch_size});
                Tensor previous_batch = previous.view({1, batch_size});
                Tensor hidden_batch   = ar_conditioning.view({frame_width, 1, batch_size});
                Tensor ar_conditioning_batch = hidden_batch;
                Tensor next_hidden_batch = next_hidden.view({sample_width, 1, batch_size});
                card.mtp_forward_decode_batch(previous_batch, hidden_batch, position, rope, valid,
                                              mtp_rows, envelopes.ar[step], next_hidden_batch,
                                              // Same storage as the step's input, but the decode-batch
                                              // entry point checks a [frame, width, batch] frame.
                                              &ar_conditioning_batch);
                Tensor step_ids   = step_candidate_view(static_cast<std::int32_t>(step) + 1);
                Tensor step_probs = step_proposal_view(static_cast<std::int32_t>(step) + 1);
                card.mtp_propose_topk_strided(next_hidden, proposal_logits, next, step_ids,
                                              step_probs, topk_width, candidate_stride,
                                              proposal_mask, static_cast<std::int32_t>(step) + 1,
                                              static_cast<std::int32_t>(k + 1) *
                                                  proposal_mask.stride);
                core::copy_bytes(ar_hidden.data, next_hidden.data, ar_hidden.bytes(),
                                 core::TransferDirection::DeviceToDevice,
                                 state.execution.device.stream);
            }

            // Draft-confidence pruning for the next round's verify window. MTP's proposal_q is
            // already the top-16 full-vocabulary softmax probability, so confidence is its
            // per-column maximum; the new op does NOT softmax it again. The kernel truncates the
            // prefix at the first unconfident column (next_extents also carries budget/context).
            // This is a capture-safe kernel on the same stream; threshold is startup-fixed.
            if (state.execution.draft_conf > 0.0F) {
                ops::speculative_draft_conf_extent_probs(
                    proposal_q, next_extents, static_cast<std::int32_t>(k),
                    state.execution.draft_conf, state.execution.device.stream);
            }
        }

        if (phase == SpeculativePhase::Draft && state.mtp_cache.has_qsa() &&
            state.qsa_tail_snapshots != nullptr &&
            !state.qsa_tail_snapshots->empty()) {
            auto& mtp_cache = const_cast<text_arch::PagedKVCache&>(state.mtp_cache);
            static const bool profile =
                std::getenv("NINFER_MTP_QSA_SNAPSHOT_PROFILE") != nullptr;
            const auto restore_begin = std::chrono::steady_clock::now();
            for (std::int32_t row = 0; row < batch_size; ++row) {
                const std::int32_t slot = state.host_ingress.mtp_kv_table_rows[row];
                mtp_cache.copy_qsa_tail_slot_from(
                    slot, (*state.qsa_tail_snapshots)[static_cast<std::size_t>(row)].data(),
                    state.execution.device.stream);
            }
            if (profile) {
                const auto restore_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - restore_begin)
                                            .count();
                std::fprintf(stderr,
                             "[mtp-qsa-profile] call phase=restore rows=%d bytes=%zu enqueue_ms=%.4f\n",
                             batch_size,
                             (*state.qsa_tail_snapshots)[static_cast<std::size_t>(0)].size(),
                             restore_ms);
                std::fflush(stderr);
            }
        }

        core::copy_bytes(&state.host_egress, frame.egress.data,
                         sizeof(text_arch::MtpDecodeEgress),
                         core::TransferDirection::DeviceToHost, state.execution.device.stream);
    };
}

void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition, SpeculativePhase phase) {
    auto body = mtp_decode_batch_body(state, batch_size, k, envelopes, phase);
    capture_graph(state, definition, body);
}

void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpCausalAttentionEnvelopes envelopes, DecodeGraphExecutable* executable,
                      SpeculativePhase phase) {
    auto body = mtp_decode_batch_body(state, batch_size, k, envelopes, phase);
    run_prepared(state, executable, body);
    if (phase == SpeculativePhase::Round) { mtp_draft_probe(state, batch_size, k); }
}

} // namespace ninfer::models::text_arch::execution
