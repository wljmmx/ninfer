#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/tree16_verify.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"
#include "ops/dflash2/strata/kernels/dflash2.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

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
    // T16 dense-only tree verify (default off; empty tree_forward is the chain rectangle). The
    // binding is a pointer view of the per-row frames staged by draft.cpp; attn_mix consumes it
    // only for Phase::Verify and leaves QSA/GDN/PLE on their chain paths.
    std::vector<Tree16AttentionRow> tree_rows;
    Tree16AttentionBinding tree_binding;
    if (!frame.tree_forward.empty()) {
        tree_rows.resize(frame.tree_forward.size());
        for (std::size_t row = 0; row < tree_rows.size(); ++row) {
            const Tree16VerifyRow& source = frame.tree_forward[row];
            tree_rows[row] = {source.cache_positions, source.visible, source.valid_nodes,
                              source.kv_k, source.kv_v};
        }
        tree_binding = {tree_rows.data(),
                        static_cast<int>(tree_rows.size()),
                        frame.tree_forward[0].columns,
                        frame.tree_kv_layer_stride_bytes,
                        frame.tree_parents_host,
                        frame.tree_live_nodes_host,
                        frame.tree_state_source_slots_host,
                        frame.tree_state_destination_slots_host,
                        frame.tree_gdn_scratch,
                        frame.tree_gdn_state_copies};
        card.set_tree16_attention(&tree_binding);
    }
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
    if (!frame.tree_forward.empty()) { card.set_tree16_attention(nullptr); }
}

void target_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                   TargetVerifyFrameView frame,
                   std::int64_t continuation_hidden_slot_stride_bytes) {
    accept_trace("enter");
    Tensor tree_path;
    if (!frame.tree_rows.empty()) {
        // T16-E: dense greedy tree accept. Callers fill tree_rows only when target_verify_forward
        // ran the tree-shaped verifier (never on a chain-verified rectangle).
        const auto rows = static_cast<std::int32_t>(frame.tree_rows.size());
        const std::int32_t columns = frame.licensed_tokens.ne[0];
        if (columns < 1 || columns > 16 || frame.target_tokens.ne[0] != columns ||
            frame.licensed_counts.ne[0] != rows || frame.accepted_drafts.ne[0] != rows ||
            frame.target_hidden.ne[1] != columns || frame.target_hidden.ne[2] != rows) {
            throw std::invalid_argument("tree target accept: frame shape does not match tree rows");
        }
        tree_path = execution.work.alloc(DType::I32, {columns, rows});
        Tensor& path = tree_path;
        Tensor emitted = execution.work.alloc(DType::I32, {columns, rows});
        auto* const path_data = static_cast<std::int32_t*>(path.data);
        auto* const emitted_data = static_cast<std::int32_t*>(emitted.data);
        auto* const target_tokens = static_cast<const std::int32_t*>(frame.target_tokens.data);
        auto* const accepted = static_cast<std::int32_t*>(frame.accepted_drafts.data);
        auto* const counts = static_cast<std::int32_t*>(frame.licensed_counts.data);
        auto* const tokens = static_cast<std::int32_t*>(frame.licensed_tokens.data);
        for (std::int32_t row = 0; row < rows; ++row) {
            strata::kernels::df2_tree16_accept_greedy(
                frame.tree_rows[static_cast<std::size_t>(row)].ids,
                frame.tree_rows[static_cast<std::size_t>(row)].parent,
                target_tokens + static_cast<std::size_t>(row) * columns, columns, columns,
                path_data + static_cast<std::size_t>(row) * columns,
                emitted_data + static_cast<std::size_t>(row) * columns, accepted + row, counts + row,
                tokens + static_cast<std::size_t>(row) * columns, execution.device.stream);
        }
        accept_trace("tree-licensed");
        // The continuation hidden is the hidden at the last accepted node column path[accepted].
        strata::kernels::df2_tree16_gather_hidden_bf16(
            frame.target_hidden.data, static_cast<const std::int32_t*>(path.data),
            static_cast<const std::int32_t*>(frame.accepted_drafts.data),
            frame.selected_hidden.data, frame.target_hidden.ne[0], columns, rows,
            execution.device.stream);
        accept_trace("tree-selected-hidden");
        if (execution.ple != nullptr && execution.ple->window_deferred()) {
            // T16 PLE per-node (task-51): commit the nine-column history along the accepted path
            // (path columns, not the rectangle prefix) and retire the tree window. Eager-only: the
            // stage reads path/counts back to advance its hash tail.
            if (!execution.ple->commit_verify_path(path, frame.licensed_counts,
                                                   execution.device.execution_view())) {
                throw std::logic_error("tree target accept found no PLE window to commit");
            }
            accept_trace("ple-path-done");
        }
    } else {
        if (frame.proposal_q.data != nullptr) {
            ops::speculative_accept_sparse_drafts(
                frame.target_tokens, frame.target_logits, frame.drafts, frame.candidate_ids,
                frame.proposal_q, frame.current_extents, frame.frontiers, frame.anchors,
                frame.licensed_tokens, frame.licensed_counts, frame.accepted_drafts,
                dimension(execution.parameters.model.resources().public_token_count),
                frame.sampling, {false}, execution.work, execution.device.stream);
        } else {
            ops::speculative_accept_greedy_drafts(
                frame.target_tokens, frame.target_logits, frame.drafts, frame.current_extents,
                frame.frontiers, frame.anchors, frame.licensed_tokens, frame.licensed_counts,
                frame.accepted_drafts,
                dimension(execution.parameters.model.resources().public_token_count),
                frame.sampling, execution.work, execution.device.stream);
        }
        ops::speculative_select_accepted_hidden(frame.target_hidden, frame.accepted_drafts,
                                                frame.selected_hidden, execution.device.stream);
    }
    accept_trace("licensed");
    if (frame.tree_rows.empty()) { accept_trace("selected-hidden"); }
    ops::scatter(frame.selected_hidden, frame.state_destination_slots, continuation_hidden_store,
                 execution.device.stream, continuation_hidden_slot_stride_bytes);
    accept_trace("scatter");
    // PLE after a verify rectangle: the window was opened over every candidate column, and only the
    // columns the verifier licensed may advance the nine-column history. `licensed_counts` is the
    // accepted column count per row - the anchor plus the accepted drafts - which is exactly the
    // prefix of the rectangle that became tokens. Without this the next round would convolve over a
    // history that either skipped the round or kept a rejected draft.
    if (frame.tree_rows.empty() && execution.ple != nullptr && execution.ple->window_deferred()) {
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
