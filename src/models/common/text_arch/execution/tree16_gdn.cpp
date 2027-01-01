#include "models/common/text_arch/execution/tree16_gdn.h"

#include "models/common/text_arch/execution/gdn.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ops/linear_attention/gated_delta_net/tree16_gdn.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::text_arch::execution {
namespace {

constexpr std::int32_t kGdnStateDim = 128;
constexpr std::int32_t kConvHistoryWidth = 3;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("tree16_gdn: ") + message); }
}

bool tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape) {
    if (t.dtype != dtype || t.data == nullptr || !t.is_contiguous()) { return false; }
    std::int32_t expected[4] = {1, 1, 1, 1};
    int index = 0;
    for (const std::int32_t dim : shape) {
        if (index >= 4) { return false; }
        expected[index++] = dim;
    }
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] != expected[i]) { return false; }
    }
    return true;
}

} // namespace

void tree16_gdn_verify(const Tensor& hidden, const GdnParameters& parameters, const GdnConfig& config,
                       const Tensor& g, const Tensor& beta, const Tensor& conv_states,
                       const Tensor& recurrent_states, std::int64_t conv_slot_stride_bytes,
                       std::int64_t recurrent_slot_stride_bytes, const Tree16GdnVerifyBinding& tree,
                       WorkspaceArena& workspace, DeviceExecutionView execution, Tensor& query_out,
                       Tensor& key_out, Tensor& value_out, Tensor& gate_out, Tensor& recurrence_out) {
    const Tree16GdnGeometry geometry = tree16_gdn_geometry(config);
    require(geometry.valid, "invalid GDN geometry for the per-node tree path");
    require(tree.rows != nullptr && tree.batch >= 1 && tree.batch <= 8, "invalid row binding");
    require(tree.columns >= 2 && tree.columns <= static_cast<int>(kTree16VerifyColumns),
            "invalid verify width");
    require(tree.state_copies >= 1 && tree.state_copies <= kTree16StateCopies,
            "invalid state copy count");
    require(tree.records != nullptr, "tree verify needs the ReplaySSM record planes");
    const GdnReplayRecordSpec& spec = tree.records->spec;
    require(tree.record_layer >= 0 && tree.record_layer < spec.layers, "record layer out of range");
    // Default verify width equals the record plane width (W = k+1). Under the opt-in rectangle
    // trim (batch == 1, CAL+EV) the rectangle is narrower than the launch-time draft width k+1, so
    // spec.width >= tree.columns is accepted for batch == 1; a narrower plane with batch > 1 is
    // rejected (the dense capture kernel would write wrong record rows).
    require(spec.record_capacity >= tree.batch &&
                tree16_gdn_record_trim_allowed(spec.width, tree.columns, tree.batch),
            "record plane does not match the verify rectangle "
            "(a narrower verify width requires batch == 1)");
    require(spec.conv_channels == geometry.conv_channels && spec.qk_heads == geometry.key_heads &&
                spec.value_heads == geometry.value_heads && spec.key_dim == kGdnStateDim &&
                spec.value_dim == kGdnStateDim,
            "record geometry does not match the GDN layer");

    const std::int32_t columns = tree.columns;
    const std::int32_t batch   = tree.batch;
    const std::int32_t total   = columns * batch;
    const std::int32_t key_width   = geometry.key_heads * geometry.key_head_dim;
    const std::int32_t value_width = geometry.value_heads * geometry.value_head_dim;
    const std::int32_t hidden_width = hidden.ne[0];
    require(hidden_width > 0 && tensor_shape(hidden, DType::BF16, {hidden_width, total}),
            "hidden must be contiguous BF16 [hidden,T]");
    require(tensor_shape(g, DType::FP32, {geometry.value_heads, total}) &&
                tensor_shape(beta, DType::FP32, {geometry.value_heads, total}),
            "g/beta must be contiguous FP32 [value_heads,T]");
    require(tensor_shape(query_out, DType::BF16, {key_width, total}) &&
                tensor_shape(key_out, DType::BF16, {key_width, total}),
            "query/key outputs must be contiguous BF16 [key_width,T]");
    require(tensor_shape(value_out, DType::BF16, {value_width, total}) &&
                tensor_shape(gate_out, DType::BF16, {value_width, total}) &&
                tensor_shape(recurrence_out, DType::BF16, {value_width, total}),
            "value/gate/recurrence outputs must be contiguous BF16 [value_width,T]");

    const std::int32_t slots = conv_states.ne[2];
    require(slots > 0 && tensor_shape(conv_states, DType::BF16,
                                      {geometry.conv_channels, geometry.conv_width, slots}),
            "conv state layer view must be BF16 [C,3,slots]");
    require(tensor_shape(recurrent_states, DType::FP32,
                         {geometry.key_head_dim, geometry.value_head_dim, geometry.value_heads,
                          slots}),
            "recurrent state layer view must be FP32 [128,128,Hv,slots]");
    const std::int64_t conv_slot_bytes =
        conv_slot_stride_bytes > 0 ? conv_slot_stride_bytes
                                   : static_cast<std::int64_t>(geometry.conv_state_bytes);
    const std::int64_t recurrent_slot_bytes =
        recurrent_slot_stride_bytes > 0
            ? recurrent_slot_stride_bytes
            : static_cast<std::int64_t>(geometry.recurrent_state_bytes);
    require(conv_slot_bytes >= static_cast<std::int64_t>(geometry.conv_state_bytes) &&
                recurrent_slot_bytes >= static_cast<std::int64_t>(geometry.recurrent_state_bytes),
            "state slot stride is shorter than one state");
    for (std::int32_t row = 0; row < batch; ++row) {
        const Tree16GdnRow& r = tree.rows[row];
        require(r.plan != nullptr && r.plan->valid && r.plan->columns == columns,
                "row plan is missing or has the wrong width");
        require(r.plan->live_nodes >= 1 && r.plan->live_nodes <= columns,
                "row live node count is out of range");
        require(r.plan->stack_peak + 1 <= tree.state_copies,
                "row plan needs more DFS saved slots than the binding provides");
        require(r.source_slot >= 0 && r.source_slot < slots, "row source slot out of range");
        require(r.scratch != nullptr &&
                    (reinterpret_cast<std::uintptr_t>(r.scratch) & 15U) == 0,
                "row scratch must be 16-byte aligned");
    }

    // Projection over the whole rectangle (column-independent, same op as the chain prefill path).
    const std::size_t qkv_bytes =
        static_cast<std::size_t>(geometry.conv_channels) * static_cast<std::size_t>(total) *
        sizeof(std::uint16_t);
    auto scope = workspace.scope();
    const DeviceSpan qkv_storage = workspace.alloc_bytes(qkv_bytes, 256);
    require(qkv_storage.data != nullptr && qkv_storage.bytes >= qkv_bytes, "qkv workspace too small");
    Tensor qkv(qkv_storage.data, DType::BF16, {geometry.conv_channels, total});
    gdn_projection(hidden, parameters, qkv, gate_out, workspace, execution.stream);

    const float scale = 1.0f / std::sqrt(static_cast<float>(geometry.key_head_dim));
    const std::int32_t conv_width = geometry.conv_width;
    for (std::int32_t row = 0; row < batch; ++row) {
        const Tree16GdnRow& r = tree.rows[row];
        char* const scratch_base = static_cast<char*>(r.scratch);
        char* const conv_work    = scratch_base;
        char* const rec_work     = scratch_base + geometry.conv_state_bytes;
        const char* const conv_source =
            static_cast<const char*>(conv_states.data) +
            static_cast<std::int64_t>(r.source_slot) * conv_slot_bytes;
        const char* const rec_source =
            static_cast<const char*>(recurrent_states.data) +
            static_cast<std::int64_t>(r.source_slot) * recurrent_slot_bytes;
        CUDA_CHECK(cudaMemcpyAsync(conv_work, conv_source, geometry.conv_state_bytes,
                                   cudaMemcpyDeviceToDevice, execution.stream));
        CUDA_CHECK(cudaMemcpyAsync(rec_work, rec_source, geometry.recurrent_state_bytes,
                                   cudaMemcpyDeviceToDevice, execution.stream));

        const Tree16GdnRowPlan& plan = *r.plan;
        for (std::int32_t k = 0; k < plan.live_nodes; ++k) {
            const Tree16DfsStep& step = plan.steps[k];
            if (step.restore_slot >= 0) {
                const char* const saved =
                    scratch_base + tree16_gdn_copy_offset_bytes(geometry, step.restore_slot + 1);
                CUDA_CHECK(cudaMemcpyAsync(scratch_base, saved, geometry.layer_state_bytes,
                                           cudaMemcpyDeviceToDevice, execution.stream));
            }
            const std::int64_t column = static_cast<std::int64_t>(row) * columns + step.node;
            Tensor x_col(static_cast<char*>(qkv.data) + column * qkv.nb[1], DType::BF16,
                         {geometry.conv_channels, 1});
            Tensor q_col(static_cast<char*>(query_out.data) + column * query_out.nb[1], DType::BF16,
                         {key_width, 1});
            Tensor k_col(static_cast<char*>(key_out.data) + column * key_out.nb[1], DType::BF16,
                         {key_width, 1});
            Tensor v_col(static_cast<char*>(value_out.data) + column * value_out.nb[1], DType::BF16,
                         {value_width, 1});
            Tensor conv_state(conv_work, DType::BF16, {geometry.conv_channels, conv_width});
            // In-place conv state update: the op admits state_in == state_out exactly.
            ops::causal_conv1d_silu_split(x_col, parameters.convolution, conv_state, conv_state,
                                          q_col, k_col, v_col, execution.stream);

            Tensor q_rec(static_cast<char*>(q_col.data), DType::BF16,
                         {geometry.key_head_dim, geometry.key_heads, 1});
            Tensor k_rec(static_cast<char*>(k_col.data), DType::BF16,
                         {geometry.key_head_dim, geometry.key_heads, 1});
            Tensor v_rec(static_cast<char*>(v_col.data), DType::BF16,
                         {geometry.value_head_dim, geometry.value_heads, 1});
            Tensor g_col(static_cast<char*>(g.data) + column * g.nb[1], DType::FP32,
                         {geometry.value_heads, 1});
            Tensor beta_col(static_cast<char*>(beta.data) + column * beta.nb[1], DType::FP32,
                            {geometry.value_heads, 1});
            Tensor out_col(static_cast<char*>(recurrence_out.data) + column * recurrence_out.nb[1],
                           DType::BF16, {geometry.value_head_dim, geometry.value_heads, 1});
            Tensor ssm(rec_work, DType::FP32,
                       {geometry.key_head_dim, geometry.value_head_dim, geometry.value_heads});
            // T=1 distinct-state recurrence: sequential kernel, in-place state allowed exactly.
            ops::gated_delta_net(q_rec, k_rec, v_rec, g_col, beta_col, scale, /*normalize_qk=*/true,
                                 workspace, ssm, ssm, out_col, execution);
            if (step.save_slot >= 0) {
                char* const saved =
                    scratch_base + tree16_gdn_copy_offset_bytes(geometry, step.save_slot + 1);
                CUDA_CHECK(cudaMemcpyAsync(saved, scratch_base, geometry.layer_state_bytes,
                                           cudaMemcpyDeviceToDevice, execution.stream));
            }
        }
    }

    // Per-column records for the accepted-path fold: pre-conv projection, post-conv key/value and
    // the control columns. Only live columns are written. Under the verify trim (batch == 1,
    // tree.columns < spec.width) the layer is trimmed to [0, columns) on its width axis with the
    // original strides: row 0 starts at the plane base and the first `columns` columns are the same
    // addresses a full-width capture would fill.
    std::int32_t live[8] = {};
    for (std::int32_t row = 0; row < batch; ++row) { live[row] = tree.rows[row].plan->live_nodes; }
    const GdnReplayRecordLayer full_records = tree.records->layer(tree.record_layer, batch);
    const GdnReplayRecordLayer layer_records =
        tree16_gdn_trim_record_layer(full_records, columns);
    ops::gated_delta_net_tree_capture_records(qkv, key_out, value_out, g, beta, layer_records,
                                              columns, batch, live, execution.stream);
}

void tree16_gdn_commit_path(const LinearAttentionStatePool& state, const GdnReplayRecords& records,
                            const Tree16GdnCommitRow* rows, std::int32_t batch,
                            cudaStream_t stream) {
    require(rows != nullptr && batch >= 1 && batch <= records.spec.record_capacity && batch <= 8,
            "invalid commit row binding");
    require(state.layer_count() == static_cast<std::uint32_t>(records.spec.layers),
            "state pool layers do not match the records");
    std::vector<ops::GdnReplayPathFoldRow> fold_rows(static_cast<std::size_t>(batch));
    const std::int32_t slots = state.slot_count();
    for (std::int32_t row = 0; row < batch; ++row) {
        require(rows[row].source_slot >= 0 && rows[row].source_slot < slots &&
                    rows[row].destination_slot >= 0 && rows[row].destination_slot < slots,
                "commit slot out of range");
        // spec.width is the launch-time draft width (k+1); an accepted path trimmed to W <= k+1 has
        // licensed_count <= W <= spec.width and the fold reads its path columns with the unchanged
        // spec.width row stride.
        require(tree16_gdn_commit_extent_allowed(records.spec.width, rows[row].licensed_count),
                "commit extent out of range");
        require(rows[row].licensed_count == 0 || rows[row].path != nullptr,
                "a positive commit needs a device path");
        fold_rows[static_cast<std::size_t>(row)] = {rows[row].source_slot,
                                                    rows[row].destination_slot, rows[row].path,
                                                    rows[row].licensed_count};
    }
    ops::gated_delta_net_replay_fold_path(records, state.all_layers_view(), fold_rows, stream);
}

} // namespace ninfer::models::text_arch::execution
