#pragma once

// Tree-16 GDN per-node verify and accepted-path commit (task-50).
//
// Verify side (called from TextContext::gdn_mix per GDN layer when the tree binding is active):
//   * one layer-local GDN scratch region per lane holds kTree16StateCopies copies of
//     [conv history (C,3) BF16 | recurrent state (128,128,Hv) FP32] = 2,146,304 B (Qwen4 35B);
//     copy 0 is the working copy and DFS saved slot s is copy s+1 (tree16_state.h layout: GDN is
//     layer-local, gdn_layers_budgeted = 1, so the same scratch is reused by every GDN layer);
//   * the persistent StateImage slot (source_slot) is read once into the working copy and is never
//     written by the verify pass;
//   * the host DFS schedule comes from tree16_build_dfs_schedule on the lane's parent array
//     (host copy from PackDrafter::read_tree16_plan; the Tree-16 verify frame's parent is a device
//     array, so draft.cpp must also stage a host parent copy per lane for the round);
//   * for each DFS step: optional restore (saved slot -> working), a single-token conv
//     (ops::causal_conv1d_silu_split on the node's column of the projection output), a single-token
//     recurrence (ops::gated_delta_net distinct-state form, T=1 -- the sequential kernel, which is
//     bit-identical to the chain row for live widths < 16; a 16-live-node row's chain comparison is
//     the chunked route and is allowed to differ in accumulation order), optional save
//     (working -> saved slot). Node columns are the tree columns [0, live_nodes), written into the
//     verify rectangle's query/key/value/recurrence columns at row*columns + node;
//   * per-column ReplaySSM records (qkv projection, post-conv key/value, {g,beta}) are written into
//     the existing GdnReplayRecords layer for this GDN layer (the spec-verify buffer, width =
//     verify width, rows = max_concurrency), so the accepted path can be folded from records.
//   * verify-rectangle trim (NINFER_DF2_TREE16_TRIM, batch == 1, CAL+EV): the rectangle can be
//     narrower than the draft width (tree.columns = W = T < k+1) while the launch-time
//     GdnReplayRecordSpec.width stays k+1. tree16_gdn_verify accepts spec.width >= tree.columns and,
//     when narrower, only batch == 1; the record layer's width axis is trimmed to [0, columns)
//     with its strides preserved (row 0 starts at the plane base, so the first `columns` columns
//     have exactly the addresses a full-width capture would write). The commit fold keeps reading
//     the records with the spec.width row stride and path columns in [0, W).
//
// Accept side: tree16_gdn_commit_path replays each row's accepted path record columns
// path[0..licensed_count) in path order through every GDN layer from the persistent source slot into
// the persistent destination StateImage slot (ops::gated_delta_net_replay_fold_path). Only the
// accepted path is committed; rejected nodes leave no trace. With path[k] == k the fold is
// bit-identical to the chain GdnReplayFoldPlan (same kernel math, column identity).
//
// Default OFF: nothing here runs unless text.cpp's gdn_mix calls it under an active tree binding.
// The chain path (the gdn_mix Verify branches and gdn_replay_fold) is unchanged.

#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "models/common/text_arch/config.h"
#include "models/common/text_arch/execution/parameters.h"
#include "models/common/text_arch/execution/tree16_state.h"

#include <cstdint>

namespace ninfer::models::text_arch::execution {

// Geometry of one GDN layer state copy. Only the geometries the GDN kernels register are valid:
// head dim 128, conv kernel 4 (state width 3), (qk,value) heads in {(8,24),(16,32),(16,48)} with
// conv channels 2*key_width + value_width = {5120, 8192, 10240}.
struct Tree16GdnGeometry {
    bool valid                   = false;
    std::int32_t conv_channels   = 0;
    std::int32_t conv_width      = 0;
    std::int32_t key_heads       = 0;
    std::int32_t value_heads     = 0;
    std::int32_t key_head_dim    = 0;
    std::int32_t value_head_dim  = 0;
    std::uint64_t conv_state_bytes      = 0; // C * 3 * 2
    std::uint64_t recurrent_state_bytes = 0; // 128 * 128 * Hv * 4
    std::uint64_t layer_state_bytes     = 0; // conv + recurrent (tree16_state gdn_layer_state_bytes)
    [[nodiscard]] bool matches_state_plan(const Tree16StatePlan& plan) const noexcept {
        return plan.valid && plan.gdn_scratch_bytes != 0 && plan.state_copies >= 1 &&
               plan.state_copies <= kTree16StateCopies &&
               static_cast<std::uint64_t>(plan.lanes) * static_cast<std::uint64_t>(plan.state_copies) *
                       layer_state_bytes ==
                   plan.gdn_scratch_bytes;
    }
};

// Geometry profiles registered by the GDN kernels (gated_delta_net head maps and the
// causal_conv1d_silu_split row profiles): head dim 128, conv kernel 4 (state width 3),
// (qk,value) heads in {(8,24),(16,32),(16,48)}.
[[nodiscard]] inline Tree16GdnGeometry tree16_gdn_geometry(const GdnConfig& config) noexcept {
    Tree16GdnGeometry g;
    if (config.linear_num_key_heads == 0 || config.linear_num_value_heads == 0 ||
        config.linear_key_head_dim == 0 || config.linear_value_head_dim == 0 ||
        config.linear_conv_kernel_dim < 2) {
        return g;
    }
    if (config.linear_num_value_heads % config.linear_num_key_heads != 0) { return g; }
    if (config.linear_key_head_dim != 128 || config.linear_value_head_dim != 128) { return g; }
    const bool profile = (config.linear_num_key_heads == 8 && config.linear_num_value_heads == 24) ||
                         (config.linear_num_key_heads == 16 &&
                          config.linear_num_value_heads == 32) ||
                         (config.linear_num_key_heads == 16 &&
                          config.linear_num_value_heads == 48);
    if (!profile) { return g; }
    const std::uint64_t conv_width = config.linear_conv_kernel_dim - 1;
    const std::uint64_t conv_channels =
        2 * std::uint64_t(config.linear_num_key_heads) * config.linear_key_head_dim +
        std::uint64_t(config.linear_num_value_heads) * config.linear_value_head_dim;
    if (conv_width != 3 || conv_channels == 0) { return g; }
    g.conv_channels  = static_cast<std::int32_t>(conv_channels);
    g.conv_width     = static_cast<std::int32_t>(conv_width);
    g.key_heads      = static_cast<std::int32_t>(config.linear_num_key_heads);
    g.value_heads    = static_cast<std::int32_t>(config.linear_num_value_heads);
    g.key_head_dim   = static_cast<std::int32_t>(config.linear_key_head_dim);
    g.value_head_dim = static_cast<std::int32_t>(config.linear_value_head_dim);
    g.conv_state_bytes =
        static_cast<std::uint64_t>(g.conv_channels) * conv_width * sizeof(std::uint16_t);
    g.recurrent_state_bytes = static_cast<std::uint64_t>(g.key_head_dim) *
                              static_cast<std::uint64_t>(g.value_head_dim) *
                              static_cast<std::uint64_t>(g.value_heads) * sizeof(float);
    g.layer_state_bytes = g.conv_state_bytes + g.recurrent_state_bytes;
    // The ops require 16-byte aligned state starts; the copy stride is the plan's layer state size.
    if ((g.conv_state_bytes % 16) != 0 || (g.layer_state_bytes % 16) != 0) { return g; }
    g.valid = true;
    return g;
}

// Scratch layout inside the plan's GDN region: [lane][copy][conv | recurrent]. Copy s of a lane is
// at lane_base + s * layer_state_bytes; the recurrent state starts at + conv_state_bytes.
[[nodiscard]] inline std::size_t tree16_gdn_copy_offset_bytes(const Tree16GdnGeometry& geometry,
                                                              int copy) noexcept {
    return geometry.valid && copy >= 0 && copy < kTree16StateCopies
               ? static_cast<std::size_t>(copy) * static_cast<std::size_t>(geometry.layer_state_bytes)
               : 0;
}
[[nodiscard]] inline std::size_t tree16_gdn_lane_scratch_bytes(const Tree16GdnGeometry& geometry,
                                                               int state_copies) noexcept {
    return geometry.valid && state_copies >= 1 && state_copies <= kTree16StateCopies
               ? static_cast<std::size_t>(state_copies) *
                     static_cast<std::size_t>(geometry.layer_state_bytes)
               : 0;
}

// Record-plane rule for a verify rectangle of `columns` over a ReplaySSM record plane of
// `spec_width` (launch-time GdnReplayRecordSpec.width = draft_window + 1):
//   * the rectangle is never wider than the record plane;
//   * a narrower rectangle is the opt-in verify trim (batch == 1, CAL+EV): only batch == 1 is
//     allowed, because the single record row is dense in the width axis and its first `columns`
//     columns sit at the same addresses as the full-width plane. With batch > 1 the record rows are
//     `spec_width` apart and the dense capture kernel (flat = row * width + col) would write the
//     wrong rows, so that combination is rejected instead of silently corrupting records.
[[nodiscard]] inline bool tree16_gdn_record_trim_allowed(std::int32_t spec_width,
                                                        std::int32_t columns,
                                                        std::int32_t batch) noexcept {
    return columns >= 2 && columns <= static_cast<int>(kTree16VerifyColumns) && batch >= 1 &&
           batch <= 8 && spec_width >= columns && (spec_width == columns || batch == 1);
}

// Trims one GDN layer's record planes to the verify rectangle's width axis [0, columns):
//   conv       [C, width, rows]            -> [C, columns, rows]            (dim 1)
//   key/value  [128, H, width, rows]       -> [128, H, columns, rows]       (dim 2)
//   gate       [2, Hv, width, rows]        -> [2, Hv, columns, rows]        (dim 2)
// Tensor::slice keeps every stride and offset the same and only shortens the width extent, so the
// base pointer is unchanged and, for batch == 1, column col sits at the same address as in the
// full-width plane. The trimmed views are therefore not contiguous for rows == 1 (the row stride
// still spans spec.width) - the capture kernel addresses the record planes through the base pointer
// and `width`, never through the strides, which is why it may consume these views for batch == 1.
// `columns` equal to the plane width returns the layer unchanged.
[[nodiscard]] inline GdnReplayRecordLayer tree16_gdn_trim_record_layer(
    const GdnReplayRecordLayer& layer, std::int32_t columns) {
    if (layer.conv.ne[1] == columns) { return layer; }
    GdnReplayRecordLayer trimmed;
    trimmed.conv  = layer.conv.slice(1, 0, columns);
    trimmed.key   = layer.key.slice(2, 0, columns);
    trimmed.value = layer.value.slice(2, 0, columns);
    trimmed.gate  = layer.gate.slice(2, 0, columns);
    return trimmed;
}

// Host DFS schedule for one row: steps[k].node are the live tree columns [0, live_nodes), each
// visited exactly once, with restore/save slots in [0, stack_peak). Returns false on an invalid
// parent array / width / live count (tree16_build_dfs_schedule contract: parent[0] == -1 and
// 0 <= parent[u] < u for u in [1, live_nodes)).
struct Tree16GdnRowPlan {
    bool valid                = false;
    std::int32_t columns      = 0;
    std::int32_t live_nodes   = 0;
    std::int32_t stack_peak   = 0;
    Tree16DfsStep steps[kTree16VerifyColumns] = {};
};

[[nodiscard]] inline bool tree16_gdn_plan_row(const std::int32_t* parent,
                                              std::int32_t live_nodes, std::int32_t columns,
                                              Tree16GdnRowPlan& out) noexcept {
    out = Tree16GdnRowPlan{};
    if (parent == nullptr || columns < 1 || columns > static_cast<int>(kTree16VerifyColumns) ||
        live_nodes < 1 || live_nodes > columns || parent[0] != -1) {
        return false;
    }
    Tree16DfsStep steps[kTree16VerifyColumns] = {};
    const int peak = tree16_build_dfs_schedule(parent, static_cast<int>(live_nodes), steps);
    if (peak < 0 || peak > kTree16MaxDfsStack) { return false; }
    bool seen[kTree16VerifyColumns] = {};
    for (int k = 0; k < live_nodes; ++k) {
        const int node = steps[k].node;
        if (node < 0 || node >= live_nodes || seen[node]) { return false; }
        seen[node] = true;
        if (steps[k].restore_slot >= peak || steps[k].save_slot >= peak) { return false; }
        out.steps[k] = steps[k];
    }
    out.columns    = columns;
    out.live_nodes = live_nodes;
    out.stack_peak = peak;
    out.valid      = true;
    return true;
}

struct Tree16GdnRow {
    const Tree16GdnRowPlan* plan = nullptr; // host schedule, one per row
    std::int32_t source_slot       = -1;    // persistent StateImage slot read by verify / fold base
    std::int32_t destination_slot  = -1;    // commit destination (commit path only)
    void* scratch                  = nullptr; // per-lane GDN scratch: copies * layer_state_bytes
};

struct Tree16GdnVerifyBinding {
    const Tree16GdnRow* rows = nullptr;
    std::int32_t batch       = 0;
    std::int32_t columns     = 0; // verify rectangle width per row
    std::int32_t state_copies = kTree16StateCopies;
    GdnReplayRecords* records = nullptr; // persistent spec-verify record planes (all GDN layers)
    std::int32_t record_layer = 0;       // compact GDN layer index (gdn_mix gidx)
};

// Runs projection (full rectangle) + per-node DFS conv/recurrent for one GDN layer.
//   hidden        BF16 [hidden, T] (the layer's normalized mixer input; T = columns * batch)
//   g, beta       FP32 [value_heads, T] from the control projection (column-independent)
//   conv_states   BF16 [C, 3, slots] layer view of the persistent linear-attention state
//   recurrent     FP32 [128, 128, Hv, slots] layer view
//   query_out     BF16 [key_width, T]      key_out    BF16 [key_width, T]
//   value_out     BF16 [value_width, T]    gate_out   BF16 [value_width, T] (z from projection)
//   recurrence_out BF16 [value_width, T]   (layout [value_head_dim, value_heads, T] as row views)
// Persistent StateImage slots are read-only here; only the per-lane scratch and the record planes
// are written. Throws std::invalid_argument on geometry/binding mismatch and propagates Op errors.
void tree16_gdn_verify(const Tensor& hidden, const GdnParameters& parameters, const GdnConfig& config,
                       const Tensor& g, const Tensor& beta, const Tensor& conv_states,
                       const Tensor& recurrent_states, std::int64_t conv_slot_stride_bytes,
                       std::int64_t recurrent_slot_stride_bytes, const Tree16GdnVerifyBinding& tree,
                       WorkspaceArena& workspace, DeviceExecutionView execution, Tensor& query_out,
                       Tensor& key_out, Tensor& value_out, Tensor& gate_out, Tensor& recurrence_out);

struct Tree16GdnCommitRow {
    std::int32_t source_slot      = -1;
    std::int32_t destination_slot = -1;
    const std::int32_t* path      = nullptr; // device I32 [licensed_count], accepted node columns
    std::int32_t licensed_count   = 0;       // accepted + 1, in [0, records.spec.width]
};

// A committed extent (accepted + 1) must stay inside the record plane the fold reads with the
// launch-time `spec.width` row stride; the accepted path columns are in [0, licensed_count) <= W.
[[nodiscard]] inline bool tree16_gdn_commit_extent_allowed(std::int32_t spec_width,
                                                           std::int32_t licensed_count) noexcept {
    return licensed_count >= 0 && licensed_count <= spec_width;
}

// Accepted-path fold: replays records along path[0..licensed_count) for every row through every GDN
// layer, source_slot -> destination_slot. commit 0 is a no-op for the row. Only the accepted path is
// written; persistent slots not named as destinations are untouched.
void tree16_gdn_commit_path(const LinearAttentionStatePool& state, const GdnReplayRecords& records,
                            const Tree16GdnCommitRow* rows, std::int32_t batch,
                            cudaStream_t stream);

} // namespace ninfer::models::text_arch::execution
