#include "models/common/text_arch/execution/gdn.h"

#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/w4a8.h"
// The separate-parent record route finishes with the projected-conv kernel the composed record
// routes inside gdn_input_proj already use (`compose_record` in src/ops/wrapper/gdn_input_proj.cpp
// calls exactly this launch). It stays private to ninfer_ops because the fused parents reach it
// through that wrapper; the model layer needs it because a separate-parent artifact has no fused
// parent to route through. Same kernel, same publish-less record form, so the record and snapshot
// outputs stay bit-identical by construction rather than by a second implementation agreeing.
#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::models::text_arch::execution {
namespace {

constexpr std::int32_t kExactHiddenRows = 2048;
constexpr std::int32_t kExactQkvRows    = 8192;
constexpr std::int32_t kExactValueRows  = 4096;
constexpr std::int32_t kExactZRows      = 4096;

// NINFER_MTP_EXACT_VERIFY=1 (opt-in, default OFF; task-59): a shared GDN input-projection
// numeric contract for decode (gdn_projection_snapshot) and speculative verify
// (gdn_projection_record). Default decode runs the fused Q8 decode route (DecodeFused: T=1 GEMV
// feeding FP32 projection accumulators into a fused conv epilogue) while verify/RecordForReplay
// runs compose_record (T=8 SplitK-MMA projection materialised to BF16 + generic conv). Those two
// contracts cannot agree bitwise even for one token: the projection kernel differs by T and the
// conv consumes FP32 accumulators on one side and a BF16 plane on the other. Under this switch
// BOTH sides use the composed contract with the T=1 projection kernel per column: project every
// physical column with the plain single-parent Q8 op (the same DecodeR8Direct GEMV a T=1 decode
// uses, writing BF16), then run the generic projected conv (gdn_projected_conv_kernel) with the
// same BF16 plane. The conv epilogue still reads the BF16 plane (compose_record's contract), so
// the record plane is exactly the projection plane and fold's published history equals the
// history the snapshot writes. The switch must be set for BOTH `--spec none` and `--spec mtp`
// runs being compared; it changes decode's GDN numerics and costs one projection launch per
// column, so it is a verification/diagnostic mode, never a default.
bool mtp_exact_verify_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_MTP_EXACT_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// Only the released Qwen4-35B-A3B geometry (hidden 2048, q/k 2048, v/z 4096, conv width 4,
// single row-split Q8 parent) takes the exact route; every other artifact keeps its default.
const LinearParameters* exact_q8_projection(const GdnParameters& parameters,
                                            const GdnConfig& config) {
    if (!mtp_exact_verify_enabled()) { return nullptr; }
    const auto* single = std::get_if<LinearParameters>(&parameters.projection);
    if (single == nullptr || single->weight.qtype != QType::Q8_G32_FP16) { return nullptr; }
    if (single->weight.n != kExactQkvRows + kExactZRows || single->weight.k != kExactHiddenRows) {
        return nullptr;
    }
    if (config.key_width() != kExactHiddenRows || config.value_width() != kExactZRows ||
        config.linear_conv_kernel_dim != 4) {
        return nullptr;
    }
    return single;
}

bool exact_aligned16(const void* data) {
    return data != nullptr && (reinterpret_cast<std::uintptr_t>(data) & 15U) == 0;
}

bool exact_bf16_layer(const Tensor& tensor, std::int32_t rows, std::int32_t width,
                      std::int32_t batch) {
    return tensor.dtype == DType::BF16 && tensor.ne[0] == rows && tensor.ne[1] == width &&
           tensor.ne[2] == batch && tensor.ne[3] == 1 && tensor.is_contiguous() &&
           exact_aligned16(tensor.data);
}

bool exact_selector(const Tensor& tensor, std::int32_t batch) {
    return tensor.dtype == DType::I32 && tensor.ne[0] == batch && tensor.ne[1] == 1 &&
           tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.is_contiguous() &&
           tensor.data != nullptr;
}

bool exact_conv_weight(const Tensor& tensor) {
    return tensor.dtype == DType::BF16 && tensor.ne[0] == kExactQkvRows && tensor.ne[1] == 4 &&
           tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.is_contiguous() &&
           exact_aligned16(tensor.data);
}

bool exact_conv_states(const Tensor& tensor, std::int32_t min_slots) {
    return tensor.dtype == DType::BF16 && tensor.ne[0] == kExactQkvRows && tensor.ne[1] == 3 &&
           tensor.ne[2] >= min_slots && tensor.ne[3] == 1 && tensor.is_contiguous() &&
           exact_aligned16(tensor.data);
}

bool exact_snapshot_domain(const GdnParameters& parameters, const Tensor& hidden,
                           const Tensor& conv_states, const Tensor& valid_columns,
                           const Tensor& initial_slots, const Tensor& destination_slots,
                           const Tensor& query, const Tensor& key, const Tensor& value,
                           const Tensor& z) {
    const std::int32_t width = hidden.ne[1];
    const std::int32_t batch = hidden.ne[2];
    if (width <= 0 || batch <= 0 || batch > 8 ||
        static_cast<std::int64_t>(width) * batch > 8192) {
        return false;
    }
    if (!exact_bf16_layer(hidden, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(query, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(key, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(value, kExactValueRows, width, batch) ||
        !exact_bf16_layer(z, kExactZRows, width, batch)) {
        return false;
    }
    if (!exact_conv_weight(parameters.convolution) ||
        !exact_conv_states(conv_states, width * batch)) {
        return false;
    }
    if (!exact_selector(initial_slots, batch) || !exact_selector(destination_slots, batch)) {
        return false;
    }
    if (valid_columns.data != nullptr && !exact_selector(valid_columns, batch)) { return false; }
    return true;
}

bool exact_record_domain(const GdnParameters& parameters, const Tensor& hidden,
                         const Tensor& conv_states, const Tensor& valid_columns,
                         const Tensor& initial_slots, const Tensor& conv_record,
                         const Tensor& query, const Tensor& key, const Tensor& value,
                         const Tensor& z) {
    const std::int32_t width = hidden.ne[1];
    const std::int32_t batch = hidden.ne[2];
    if (width < 2 || width > 16 || batch <= 0 || batch > 8) { return false; }
    if (!exact_bf16_layer(hidden, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(conv_record, kExactQkvRows, width, batch) ||
        !exact_bf16_layer(query, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(key, kExactHiddenRows, width, batch) ||
        !exact_bf16_layer(value, kExactValueRows, width, batch) ||
        !exact_bf16_layer(z, kExactZRows, width, batch)) {
        return false;
    }
    if (!exact_conv_weight(parameters.convolution) || !exact_conv_states(conv_states, 1)) {
        return false;
    }
    if (!exact_selector(initial_slots, batch)) { return false; }
    if (valid_columns.data != nullptr && !exact_selector(valid_columns, batch)) { return false; }
    return true;
}

} // namespace

std::size_t gdn_projection_workspace_bytes(const GdnParameters& parameters, std::int32_t first,
                                           std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("GDN projection: invalid column interval");
    }
    if (const auto* single = std::get_if<LinearParameters>(&parameters.projection)) {
        const auto& w = single->weight;
        return ops::gdn_input_proj_workspace_capacity_bytes(w.qtype, w.n, w.k, single->policy,
                                                            first, last);
    }
    const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection);
    if (separate != nullptr) {
        // One Linear per projection: the widest capacity covers all four.
        std::size_t bytes = 0;
        for (const auto& row : separate->rows) {
            const auto& w = row.weight;
            bytes = std::max(bytes, ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k,
                                                                         row.policy, first, last));
        }
        // The packed placement scratch: query/key/value project into it before their columns land
        // in the shared qkv parent at that parent's stride.
        const std::int32_t widest = std::max(
            std::max<std::int32_t>(separate->rows[0].weight.n, separate->rows[1].weight.n),
            separate->rows[2].weight.n);
        return std::max(bytes, ops::gdn_input_proj_placement_workspace_bytes(widest, last));
    }
    const auto* pair = std::get_if<ops::PairedProjectionWeights>(&parameters.projection);
    return pair == nullptr ? 0
                           : ops::w4a8_gdn_input_workspace_capacity_bytes(
                                 pair->first.n, pair->second.n, pair->first.k, first, last);
}

std::size_t gdn_snapshot_workspace_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                         std::int32_t batch, std::int32_t first_width,
                                         std::int32_t last_width) {
    if (const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection)) {
        // Composed route: packed projection rectangle plus the projection's placement scratch, both
        // live at once; the four Linear calls may add scratch of their own on top.
        std::size_t linear_bytes = 0;
        for (const auto& row : separate->rows) {
            linear_bytes = std::max(linear_bytes,
                                    ops::linear_workspace_capacity_bytes(
                                        row.weight.qtype, row.weight.n, row.weight.k, row.policy,
                                        first_width, last_width));
        }
        return ops::gdn_input_proj_conv_snapshot_separate_workspace_capacity_bytes(
                   separate->rows[0].weight.n, separate->rows[1].weight.n, separate->rows[2].weight.n,
                   batch, first_width, last_width) +
               linear_bytes;
    }
    const auto* single = std::get_if<LinearParameters>(&parameters.projection);
    std::size_t bytes;
    if (single && single->weight.qtype != QType::Q8_G32_FP16) {
        const auto& w = single->weight;
        bytes         = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            w.qtype, w.n, w.k, single->policy, batch, first_width, last_width);
    } else {
        bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.value_width()), batch, first_width, last_width);
    }
    // Exact mode materialises the [channels, width*batch] BF16 projection plane in the caller
    // arena before the generic projected conv (the default fused routes need no such plane).
    if (batch > 0 && last_width > 0 && exact_q8_projection(parameters, config) != nullptr) {
        const std::size_t columns =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(last_width);
        const std::size_t plane = static_cast<std::size_t>(config.conv_channels()) * columns *
                                  sizeof(std::uint16_t);
        bytes = std::max(bytes, plane + 256);
    }
    // The native overlap contract takes a disjoint span even for a zero-scratch fused route.
    return std::max(std::size_t{1}, bytes);
}

std::size_t gdn_record_workspace_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                       std::int32_t batch, std::int32_t first_width,
                                       std::int32_t last_width) {
    if (const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection)) {
        // Composition route: the projection writes conv_record at that record's own channel stride
        // through the placement scratch of gdn_input_proj's four-parent form, and each of those
        // four Linear calls may add its own transient bytes (zero for the groupwise formats,
        // nonzero for the block-scaled ones). Both are live at the same time. The convolution that
        // follows needs no arena at all - it reads conv_record and the state pool in place.
        const std::int32_t columns = batch * last_width;
        std::size_t linear_bytes   = 0;
        for (const auto& row : separate->rows) {
            linear_bytes =
                std::max(linear_bytes, ops::linear_workspace_capacity_bytes(
                                           row.weight.qtype, row.weight.n, row.weight.k, row.policy,
                                           first_width, last_width));
        }
        const std::int32_t widest = std::max(
            std::max<std::int32_t>(separate->rows[0].weight.n, separate->rows[1].weight.n),
            separate->rows[2].weight.n);
        return std::max(std::size_t{1},
                        ops::gdn_input_proj_placement_workspace_bytes(widest, columns) +
                            linear_bytes);
    }
    const auto* single = std::get_if<LinearParameters>(&parameters.projection);
    std::size_t bytes;
    if (single && single->weight.qtype != QType::Q8_G32_FP16) {
        const auto& w = single->weight;
        bytes         = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            w.qtype, w.n, w.k, single->policy, batch, first_width, last_width);
    } else {
        bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.value_width()), batch, first_width, last_width);
    }
    return std::max(std::size_t{1}, bytes);
}

void gdn_projection(const Tensor& hidden, const GdnParameters& parameters, Tensor& qkv, Tensor& z,
                    WorkspaceArena& workspace, cudaStream_t stream) {
    const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection);
    const auto* pair     = std::get_if<ops::PairedProjectionWeights>(&parameters.projection);
    if (separate != nullptr) {
        // rows holds query, key, value, z; the operator writes the first three into qkv in order.
        ops::gdn_input_proj(hidden, separate->rows[0].weight, separate->rows[1].weight,
                            separate->rows[2].weight, separate->rows[3].weight, qkv, z,
                            separate->rows[0].policy, workspace, stream);
    } else if (pair != nullptr) {
        ops::gdn_input_proj(hidden, pair->first, pair->second, qkv, z,
                            ops::LinearPolicy::AllowA8, workspace, stream);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj(hidden, single.weight, qkv, z, single.policy, workspace, stream);
    }
}

void gdn_norm_control(const Tensor& residual, const Tensor& norm, float epsilon,
                      const GdnParameters& parameters, Tensor& hidden, Tensor& g, Tensor& beta,
                      WorkspaceArena& workspace, DeviceExecutionView execution) {
    ops::gdn_norm_control_proj(residual, norm, epsilon, parameters.control, parameters.a_log,
                               parameters.dt_bias, {hidden, {g, beta}}, workspace, execution);
}

void gdn_projection_snapshot(const Tensor& hidden, const GdnParameters& parameters,
                             const GdnConfig& config, Tensor& conv_states,
                             const Tensor& valid_columns, const Tensor& initial_slots,
                             const Tensor& destination_slots, Tensor& query, Tensor& key,
                             Tensor& value, Tensor& z, WorkspaceArena& workspace,
                             cudaStream_t stream, std::int64_t conv_slot_stride) {
    const bool exact =
        exact_q8_projection(parameters, config) != nullptr &&
        exact_snapshot_domain(parameters, hidden, conv_states, valid_columns, initial_slots,
                              destination_slots, query, key, value, z);
    if (exact) {
        const std::int32_t width   = hidden.ne[1];
        const std::int32_t batch   = hidden.ne[2];
        const std::int32_t columns = width * batch;
        auto scope                 = workspace.scope();
        WorkspaceArena scratch(workspace.alloc_bytes(gdn_snapshot_workspace_bytes(
            parameters, config, batch, width, width)));
        Tensor projected = scratch.alloc(DType::BF16, {kExactQkvRows, columns});
        for (std::int32_t col = 0; col < columns; ++col) {
            auto* hidden_col_data = static_cast<char*>(hidden.data) +
                                    static_cast<std::size_t>(col) * kExactHiddenRows *
                                        sizeof(std::uint16_t);
            auto* projected_col_data = static_cast<char*>(projected.data) +
                                       static_cast<std::size_t>(col) * kExactQkvRows *
                                           sizeof(std::uint16_t);
            auto* z_col_data = static_cast<char*>(z.data) +
                               static_cast<std::size_t>(col) * kExactZRows *
                                   sizeof(std::uint16_t);
            const Tensor hidden_col(hidden_col_data, DType::BF16, {kExactHiddenRows, 1});
            Tensor projected_col(projected_col_data, DType::BF16, {kExactQkvRows, 1});
            Tensor z_col(z_col_data, DType::BF16, {kExactZRows, 1});
            gdn_projection(hidden_col, parameters, projected_col, z_col, scratch, stream);
        }
        Tensor projected_layer(projected.data, DType::BF16, {kExactQkvRows, width, batch});
        ops::detail::gdn_projected_conv_snapshot_launch(
            projected_layer, parameters.convolution, conv_states, valid_columns, initial_slots,
            destination_slots, query, key, value, stream, conv_slot_stride);
        return;
    }
    auto scope = workspace.scope();
    WorkspaceArena scratch(workspace.alloc_bytes(gdn_snapshot_workspace_bytes(
        parameters, config, hidden.ne[2], hidden.ne[1], hidden.ne[1])));
    if (const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection)) {
        // No fused parent row order exists here, so the state-writing form cannot fuse the
        // projection into the convolution. It runs as the composition instead: project the
        // rectangle, then convolve it and publish the destination history. The row windows below
        // (query/output_gate and friends) are already packed per projection, which is exactly what
        // that composition writes.
        ops::gdn_input_proj_conv_snapshot(hidden, separate->rows[0].weight, separate->rows[1].weight,
                                          separate->rows[2].weight, separate->rows[3].weight,
                                          parameters.convolution, conv_states, valid_columns,
                                          initial_slots, destination_slots, query, key, value, z,
                                          separate->rows[0].policy, scratch, stream,
                                          conv_slot_stride);
        return;
    }
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_snapshot(hidden, pair->first, pair->second, parameters.convolution,
                                          conv_states, valid_columns, initial_slots,
                                          destination_slots, query, key, value, z, scratch, stream,
                                          conv_slot_stride);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj_conv_snapshot(
            hidden, single.weight, parameters.convolution, conv_states, valid_columns,
            initial_slots, destination_slots, query, key, value, z, single.policy, scratch, stream,
            conv_slot_stride);
    }
}

void gdn_projection_record(const Tensor& hidden, const GdnParameters& parameters,
                           const GdnConfig& config, const Tensor& conv_states,
                           const Tensor& valid_columns, const Tensor& initial_slots,
                           Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                           Tensor& z, WorkspaceArena& workspace, cudaStream_t stream,
                           std::int64_t conv_slot_stride) {
    const bool exact =
        exact_q8_projection(parameters, config) != nullptr &&
        exact_record_domain(parameters, hidden, conv_states, valid_columns, initial_slots,
                            conv_record, query, key, value, z);
    if (exact) {
        const std::int32_t width   = hidden.ne[1];
        const std::int32_t batch   = hidden.ne[2];
        const std::int32_t columns = width * batch;
        auto scope                 = workspace.scope();
        WorkspaceArena scratch(workspace.alloc_bytes(
            gdn_record_workspace_bytes(parameters, config, batch, width, width)));
        for (std::int32_t col = 0; col < columns; ++col) {
            auto* hidden_col_data = static_cast<char*>(hidden.data) +
                                    static_cast<std::size_t>(col) * kExactHiddenRows *
                                        sizeof(std::uint16_t);
            auto* record_col_data = static_cast<char*>(conv_record.data) +
                                    static_cast<std::size_t>(col) * kExactQkvRows *
                                        sizeof(std::uint16_t);
            auto* z_col_data = static_cast<char*>(z.data) +
                               static_cast<std::size_t>(col) * kExactZRows *
                                   sizeof(std::uint16_t);
            const Tensor hidden_col(hidden_col_data, DType::BF16, {kExactHiddenRows, 1});
            Tensor record_col(record_col_data, DType::BF16, {kExactQkvRows, 1});
            Tensor z_col(z_col_data, DType::BF16, {kExactZRows, 1});
            gdn_projection(hidden_col, parameters, record_col, z_col, scratch, stream);
        }
        ops::detail::gdn_projected_conv_record_launch(
            conv_record, parameters.convolution, conv_states, valid_columns, initial_slots,
            query, key, value, stream, conv_slot_stride);
        return;
    }
    auto scope = workspace.scope();
    WorkspaceArena scratch(workspace.alloc_bytes(
        gdn_record_workspace_bytes(parameters, config, hidden.ne[2], hidden.ne[1], hidden.ne[1])));
    if (const auto* separate = std::get_if<ops::SeparateProjectionWeights>(&parameters.projection)) {
        // Separate parents carry no fused row order, so the record-producing form runs as the
        // composition the fused routes fall back to on their non-fused widths: project the whole
        // [C, T*B] rectangle into conv_record itself - which is exactly the packed record plane the
        // contract defines, oldest tap first, one column per physical token - then run the same
        // width-four convolution that the state-writing form runs, with the publish arm that leaves
        // the history alone. Z is projected for every physical column, like the fused forms.
        //
        // Numerically this is not a second implementation: the projection is the four-parent
        // gdn_input_proj the prefill and snapshot routes already call, and the convolution is
        // gdn_projected_conv_kernel with NoHistoryPublish - the template instance
        // gdn_projection_snapshot reaches through the snapshot form. Record and snapshot therefore
        // agree bit-for-bit from the same initial history, which is the record Op's contract.
        const std::int32_t width   = hidden.ne[1];
        const std::int32_t batch   = hidden.ne[2];
        const std::int32_t columns = width * batch;
        const std::int32_t channels = separate->rows[0].weight.n + separate->rows[1].weight.n +
                                      separate->rows[2].weight.n;
        if (conv_record.ne[0] != channels || conv_record.ne[1] != width ||
            conv_record.ne[2] != batch) {
            throw std::invalid_argument(
                "GDN projection record: the record plane must be [query+key+value, T, B]");
        }
        Tensor hidden_flat(hidden.data, hidden.dtype, {hidden.ne[0], columns});
        Tensor record_flat(conv_record.data, conv_record.dtype, {channels, columns});
        Tensor gate_flat(z.data, z.dtype, {separate->rows[3].weight.n, columns});
        ops::gdn_input_proj(hidden_flat, separate->rows[0].weight, separate->rows[1].weight,
                            separate->rows[2].weight, separate->rows[3].weight, record_flat,
                            gate_flat, separate->rows[0].policy, scratch, stream);
        ops::detail::gdn_projected_conv_record_launch(conv_record, parameters.convolution,
                                                      conv_states, valid_columns, initial_slots,
                                                      query, key, value, stream, conv_slot_stride);
        return;
    }
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_record(hidden, pair->first, pair->second, parameters.convolution,
                                        conv_states, valid_columns, initial_slots, conv_record,
                                        query, key, value, z, scratch, stream, conv_slot_stride);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj_conv_record(hidden, single.weight, parameters.convolution, conv_states,
                                        valid_columns, initial_slots, conv_record, query, key,
                                        value, z, single.policy, scratch, stream, conv_slot_stride);
    }
}

} // namespace ninfer::models::text_arch::execution
