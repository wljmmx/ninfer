#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

#include <cstdio>
#include <cstdlib>

namespace ninfer::models::text_arch::execution {

namespace {
// Step markers for the accept phase, which is where a speculative round was measured to stop with the
// device idle and the host inside this function. Same switch as the round's own trace.
void accept_trace(const char* what) {
    if (std::getenv("NINFER_DFLASH_TRACE") == nullptr) { return; }
    std::fprintf(stderr, "[dfl] accept/%s\n", what);
    std::fflush(stderr);
}
} // namespace

void target_verify_forward(ExecutionCore& execution, TextContext& card, TargetVerifyFrameView frame,
                           ops::CausalAttentionExecutionEnvelope envelope) {
    if (frame.replay_records == nullptr) {
        throw std::logic_error("speculative target verify has no ReplaySSM record storage");
    }
    // An unbound destination is "no explicit base binding" for the verify, not an empty I32 {batch}
    // tensor: the callee validates a supplied destination as I32 {batch}. A frame that carries the
    // per-row destination mirror (every Mtp/DFlash verify frame does) binds it as pass 0's base.
    const Tensor* destination =
        frame.state_destination_slots.data != nullptr ? &frame.state_destination_slots : nullptr;
    card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    if (frame.feature_sink != nullptr) {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 frame.ple_slots, envelope, frame.target_hidden,
                                 frame.target_logits, frame.target_tokens, *frame.feature_sink,
                                 frame.row_masks, frame.mask_positions,
                                 frame.host_cache_positions, frame.host_valid_columns,
                                 frame.host_table_rows, destination,
                                 frame.loop_cd_flags);
    } else {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 frame.ple_slots, envelope, frame.target_hidden,
                                 frame.target_logits, frame.target_tokens, frame.row_masks,
                                 frame.mask_positions, frame.host_cache_positions,
                                 frame.host_valid_columns, frame.host_table_rows,
                                 destination, frame.loop_cd_flags);
    }
}

void target_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                   TargetVerifyFrameView frame,
                   std::int64_t continuation_hidden_slot_stride_bytes) {
    accept_trace("enter");
    if (frame.proposal_q.data != nullptr) {
        ops::speculative_accept_sparse_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.candidate_ids,
            frame.proposal_q, frame.current_extents, frame.frontiers, frame.anchors,
            frame.licensed_tokens, frame.licensed_counts, frame.accepted_drafts,
            dimension(execution.parameters.model.resources().public_token_count), frame.sampling,
            {false}, execution.work, execution.device.stream);
    } else {
        ops::speculative_accept_greedy_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.current_extents,
            frame.frontiers, frame.anchors, frame.licensed_tokens, frame.licensed_counts,
            frame.accepted_drafts,
            dimension(execution.parameters.model.resources().public_token_count), frame.sampling,
            execution.work, execution.device.stream);
    }
    accept_trace("licensed");
    ops::speculative_select_accepted_hidden(frame.target_hidden, frame.accepted_drafts,
                                            frame.selected_hidden, execution.device.stream);
    accept_trace("selected-hidden");
    ops::scatter(frame.selected_hidden, frame.state_destination_slots, continuation_hidden_store,
                 execution.device.stream, continuation_hidden_slot_stride_bytes);
    accept_trace("scatter");
    // PLE after a verify rectangle: the window was opened over every candidate column, and only the
    // columns the verifier licensed may advance the nine-column history. `licensed_counts` is the
    // accepted column count per row - the anchor plus the accepted drafts - which is exactly the
    // prefix of the rectangle that became tokens. Without this the next round would convolve over a
    // history that either skipped the round or kept a rejected draft.
    if (execution.ple != nullptr && execution.ple->window_deferred()) {
        accept_trace("ple-window");
        const bool committed =
            window_capture()
                ? execution.ple->commit_verify_capture(frame.licensed_counts,
                                                        execution.parameters.text.layers.size(),
                                                        execution.device.execution_view())
                : execution.ple->commit_verify(frame.licensed_counts,
                                               execution.parameters.text.layers.size(),
                                               execution.device.execution_view());
        if (!committed) {
            throw std::logic_error("speculative target accept found no PLE window to commit");
        }
        accept_trace("ple-done");
    }
    accept_trace("done");
}


} // namespace ninfer::models::text_arch::execution
