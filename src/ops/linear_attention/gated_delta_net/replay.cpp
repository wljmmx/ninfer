#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"

#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/linear_attention/gated_delta_net/tree16_gdn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kStateDim    = detail::gated_delta_net::kStateDim;
constexpr std::int32_t kMaximumRows = 8;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    std::uintptr_t alignment, const char* op, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
    }
}

struct MemoryRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryRange make_range(const void* pointer, std::size_t bytes, const char* label) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument(std::string(label) + " has an empty memory range");
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error(std::string(label) + " address range overflows");
    }
    return {begin, begin + bytes};
}

MemoryRange tensor_range(const Tensor& tensor, const char* label) {
    return make_range(tensor.data, tensor.bytes(), label);
}

MemoryRange layer_range(const Tensor& layer0, std::int64_t stride_bytes, std::int32_t layer,
                        const char* label) {
    const auto base    = reinterpret_cast<std::uintptr_t>(layer0.data);
    const auto stride  = static_cast<std::uint64_t>(stride_bytes);
    const auto layer_u = static_cast<std::uint64_t>(layer);
    if (layer_u != 0 && stride > std::numeric_limits<std::uintptr_t>::max() / layer_u) {
        throw std::overflow_error(std::string(label) + " layer offset overflows");
    }
    const auto offset = static_cast<std::uintptr_t>(stride * layer_u);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
        throw std::overflow_error(std::string(label) + " layer address overflows");
    }
    return make_range(reinterpret_cast<const void*>(base + offset), layer0.bytes(), label);
}

MemoryRange layer_slot_range(const Tensor& layer0, std::int64_t layer_stride_bytes,
                             std::int64_t slot_stride_bytes, std::int32_t layer,
                             std::int32_t slot, std::size_t slot_bytes, const char* label) {
    const auto base = reinterpret_cast<std::uintptr_t>(layer0.data);
    if (layer < 0 || slot < 0 || layer_stride_bytes <= 0 || slot_stride_bytes <= 0) {
        throw std::invalid_argument(std::string(label) + " invalid slot-major offset");
    }
    const auto layer_offset = static_cast<std::uint64_t>(layer_stride_bytes) *
                              static_cast<std::uint64_t>(layer);
    const auto slot_offset = static_cast<std::uint64_t>(slot_stride_bytes) *
                             static_cast<std::uint64_t>(slot);
    if (layer_offset > std::numeric_limits<std::uintptr_t>::max() - base ||
        slot_offset > std::numeric_limits<std::uintptr_t>::max() - base - layer_offset) {
        throw std::overflow_error(std::string(label) + " slot-major address overflows");
    }
    return make_range(reinterpret_cast<const void*>(base + layer_offset + slot_offset), slot_bytes,
                      label);
}

bool overlaps(MemoryRange lhs, MemoryRange rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

template <class Ranges>
void require_pairwise_disjoint(const Ranges& ranges, const char* message) {
    for (std::size_t lhs = 0; lhs < ranges.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < ranges.size(); ++rhs) {
            if (overlaps(ranges[lhs], ranges[rhs])) { throw std::invalid_argument(message); }
        }
    }
}

void require_scale(float scale, const char* op) {
    const float expected = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(128)");
    }
}

void validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& states,
                            const Tensor& valid_columns, const Tensor& initial_slots,
                            const Tensor& key_record, const Tensor& value_record,
                            const Tensor& gate_record, const Tensor& out) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    const bool registered_heads =
        (qk_heads == 16 && (value_heads == 48 || value_heads == 32)) ||
        (qk_heads == 8 && value_heads == 24);
    if (!registered_heads || width < 2 || width > 16 || rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    if (states.ne[3] <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": state slot count must be positive");
    }

    require_tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q");
    require_tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k");
    require_tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v");
    require_tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g");
    require_tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta");
    require_tensor(states, DType::FP32, {kStateDim, kStateDim, value_heads, states.ne[3]}, 16, kOp,
                   "states");
    require_tensor(initial_slots, DType::I32, {rows}, 4, kOp, "initial state slots");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns");
    }
    require_tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp,
                   "key record");
    require_tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp,
                   "value record");
    require_tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 8, kOp, "gate record");
    require_tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out");
    require_scale(scale, kOp);

    const std::array<const Tensor*, 12> tensors{&q,
                                                &k,
                                                &v,
                                                &g,
                                                &beta,
                                                &states,
                                                &valid_columns,
                                                &initial_slots,
                                                &key_record,
                                                &value_record,
                                                &gate_record,
                                                &out};
    std::vector<MemoryRange> ranges;
    ranges.reserve(tensors.size());
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr) { ranges.push_back(tensor_range(*tensor, kOp)); }
    }
    require_pairwise_disjoint(ranges, "gated_delta_net_replay_record: tensors must not overlap");
}

bool is_registered_fold_geometry(const GdnReplayRecordSpec& spec) {
    const bool geometry_48 = spec.layers == 48 && spec.qk_heads == 16 && spec.value_heads == 48 &&
                             spec.conv_channels == 10240;
    const bool geometry_30 = spec.layers == 30 && spec.qk_heads == 16 && spec.value_heads == 32 &&
                             spec.conv_channels == 8192;
    const bool geometry_local = spec.layers == 36 && spec.qk_heads == 8 && spec.value_heads == 24 &&
                                spec.conv_channels == 5120;
    const bool geometry_36x48 = spec.layers == 36 && spec.qk_heads == 16 &&
                                spec.value_heads == 48 && spec.conv_channels == 10240;
    return geometry_48 || geometry_30 || geometry_local || geometry_36x48;
}

void validate_fold_records(const GdnReplayRecords& records) {
    constexpr const char* kOp       = "gdn_replay_fold";
    const GdnReplayRecordSpec& spec = records.spec;
    validate_gdn_replay_record_spec(spec);
    if (!is_registered_fold_geometry(spec) || spec.record_capacity <= 0 ||
        spec.record_capacity > kMaximumRows || spec.width < 2 || spec.width > 16 ||
        spec.key_dim != kStateDim || spec.value_dim != kStateDim) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported record geometry");
    }
    const std::int32_t outer = gdn_replay_outer_columns(spec);
    require_tensor(records.conv, DType::BF16, {spec.conv_channels, spec.width, outer}, 256, kOp,
                   "conv records");
    require_tensor(records.key, DType::BF16, {kStateDim, spec.qk_heads, spec.width, outer}, 256,
                   kOp, "key records");
    require_tensor(records.value, DType::BF16, {kStateDim, spec.value_heads, spec.width, outer},
                   256, kOp, "value records");
    require_tensor(records.gate, DType::FP32, {2, spec.value_heads, spec.width, outer}, 256, kOp,
                   "gate records");

    const std::array<MemoryRange, 4> record_ranges{
        tensor_range(records.conv, kOp), tensor_range(records.key, kOp),
        tensor_range(records.value, kOp), tensor_range(records.gate, kOp)};
    require_pairwise_disjoint(record_ranges, "gdn_replay_fold: record planes overlap");
}

void validate_fold_states(const GdnReplayRecords& records,
                          LinearAttentionStateAllLayersView states) {
    constexpr const char* kOp = "gdn_replay_fold";
    const auto& record        = records.spec;
    const auto& state         = states.spec;
    if (state.layers != static_cast<std::uint32_t>(record.layers) ||
        state.conv_channels != record.conv_channels || state.conv_width != 3 ||
        state.value_heads != record.value_heads || state.value_head_dim != kStateDim ||
        state.key_head_dim != kStateDim || state.slot_count <= 0 ||
        state.conv_dtype != DType::BF16) {
        throw std::invalid_argument(std::string(kOp) + ": state geometry does not match records");
    }
    require_tensor(states.conv_layer0, DType::BF16, {record.conv_channels, 3, state.slot_count},
                   256, kOp, "conv state layer 0");
    require_tensor(states.recurrent_layer0, DType::FP32,
                   {kStateDim, kStateDim, record.value_heads, state.slot_count}, 256, kOp,
                   "recurrent state layer 0");
    const bool slot_major = states.conv_slot_stride_bytes != 0 ||
                            states.recurrent_slot_stride_bytes != 0;
    if (slot_major) {
        const std::size_t conv_slot = static_cast<std::size_t>(record.conv_channels) * 3U *
                                      sizeof(std::uint16_t);
        const std::size_t recurrent_slot =
            static_cast<std::size_t>(kStateDim) * kStateDim *
            static_cast<std::size_t>(record.value_heads) * sizeof(float);
        if (states.conv_slot_stride_bytes <= 0 || states.recurrent_slot_stride_bytes <= 0 ||
            states.conv_slot_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
            states.recurrent_slot_stride_bytes % static_cast<std::int64_t>(sizeof(float)) != 0 ||
            states.conv_layer_stride_bytes <
                static_cast<std::int64_t>(conv_slot) ||
            states.recurrent_layer_stride_bytes <
                static_cast<std::int64_t>(recurrent_slot) ||
            static_cast<std::uint64_t>(states.conv_slot_stride_bytes) < conv_slot ||
            static_cast<std::uint64_t>(states.recurrent_slot_stride_bytes) < recurrent_slot) {
            throw std::invalid_argument(std::string(kOp) + ": invalid slot-major state stride");
        }
        for (std::int32_t layer = 0; layer < record.layers; ++layer) {
            for (std::int32_t slot = 0; slot < state.slot_count; ++slot) {
                const MemoryRange conv = layer_slot_range(
                    states.conv_layer0, states.conv_layer_stride_bytes,
                    states.conv_slot_stride_bytes, layer, slot, conv_slot,
                    "gdn_replay_fold conv state");
                const MemoryRange recurrent = layer_slot_range(
                    states.recurrent_layer0, states.recurrent_layer_stride_bytes,
                    states.recurrent_slot_stride_bytes, layer, slot, recurrent_slot,
                    "gdn_replay_fold recurrent state");
                if (overlaps(conv, recurrent)) {
                    throw std::invalid_argument("gdn_replay_fold: state slot regions overlap");
                }
            }
        }
        return;
    }
    if (states.conv_layer_stride_bytes <= 0 || states.recurrent_layer_stride_bytes <= 0 ||
        states.conv_layer_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
        states.recurrent_layer_stride_bytes % static_cast<std::int64_t>(sizeof(float)) != 0 ||
        static_cast<std::uint64_t>(states.conv_layer_stride_bytes) < states.conv_layer0.bytes() ||
        static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes) <
            states.recurrent_layer0.bytes()) {
        throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
    }

    for (std::int32_t layer = 0; layer < record.layers; ++layer) {
        (void)layer_range(states.conv_layer0, states.conv_layer_stride_bytes, layer,
                          "gdn_replay_fold conv state");
        (void)layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                          "gdn_replay_fold recurrent state");
    }
    std::int32_t conv_layer      = 0;
    std::int32_t recurrent_layer = 0;
    while (conv_layer < record.layers && recurrent_layer < record.layers) {
        const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                             conv_layer, "gdn_replay_fold conv state");
        const MemoryRange recurrent =
            layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes,
                        recurrent_layer, "gdn_replay_fold recurrent state");
        if (overlaps(conv, recurrent)) {
            throw std::invalid_argument("gdn_replay_fold: state layer regions overlap");
        }
        if (conv.end <= recurrent.begin) {
            ++conv_layer;
        } else {
            ++recurrent_layer;
        }
    }
}

void require_records_disjoint_from_states(const GdnReplayRecords& records,
                                          LinearAttentionStateAllLayersView states) {
    const std::array<MemoryRange, 4> record_ranges{
        tensor_range(records.conv, "gdn_replay_fold conv records"),
        tensor_range(records.key, "gdn_replay_fold key records"),
        tensor_range(records.value, "gdn_replay_fold value records"),
        tensor_range(records.gate, "gdn_replay_fold gate records")};
    const bool slot_major = states.conv_slot_stride_bytes != 0 ||
                            states.recurrent_slot_stride_bytes != 0;
    const std::size_t conv_slot = static_cast<std::size_t>(records.spec.conv_channels) * 3U *
                                  sizeof(std::uint16_t);
    const std::size_t recurrent_slot =
        static_cast<std::size_t>(kStateDim) * kStateDim *
        static_cast<std::size_t>(records.spec.value_heads) * sizeof(float);
    for (const MemoryRange record : record_ranges) {
        for (std::int32_t layer = 0; layer < records.spec.layers; ++layer) {
            if (slot_major) {
                for (std::int32_t slot = 0; slot < states.spec.slot_count; ++slot) {
                    const MemoryRange conv = layer_slot_range(
                        states.conv_layer0, states.conv_layer_stride_bytes,
                        states.conv_slot_stride_bytes, layer, slot, conv_slot,
                        "gdn_replay_fold conv state");
                    const MemoryRange recurrent = layer_slot_range(
                        states.recurrent_layer0, states.recurrent_layer_stride_bytes,
                        states.recurrent_slot_stride_bytes, layer, slot, recurrent_slot,
                        "gdn_replay_fold recurrent state");
                    if (overlaps(record, conv) || overlaps(record, recurrent)) {
                        throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
                    }
                }
                continue;
            }
            const MemoryRange conv = layer_range(states.conv_layer0, states.conv_layer_stride_bytes,
                                                 layer, "gdn_replay_fold conv state");
            const MemoryRange recurrent =
                layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer,
                            "gdn_replay_fold recurrent state");
            if (overlaps(record, conv) || overlaps(record, recurrent)) {
                throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
            }
        }
    }
}

detail::gated_delta_net::GdnReplayFoldKernelRows
validate_fold_rows(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                   std::span<const GdnReplayFoldRow> rows, std::int32_t active_batch,
                   std::int32_t active_passes) {
    if (active_batch <= 0 || active_batch > records.spec.record_capacity ||
        active_passes <= 0 || active_passes > kMaximumGdnReplayPasses) {
        throw std::invalid_argument("gdn_replay_fold: active batch or pass count is out of range");
    }
    if (active_passes > 1 &&
        (records.spec.extra_capacity /
             records.spec.record_capacity + 1 < active_passes)) {
        throw std::invalid_argument("gdn_replay_fold: active passes exceed extra capacity");
    }
    if (rows.size() != static_cast<std::size_t>(active_batch) *
                           static_cast<std::size_t>(active_passes)) {
        throw std::invalid_argument("gdn_replay_fold: rows must be active_batch * active_passes");
    }
    if (rows.size() > kMaximumRows * kMaximumGdnReplayPasses) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].source_state_slot < 0 ||
            rows[row].source_state_slot >= states.spec.slot_count ||
            rows[row].destination_state_slot < 0 ||
            rows[row].destination_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument("gdn_replay_fold: linear state slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.spec.width) {
            throw std::invalid_argument("gdn_replay_fold: commit extent is out of range");
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].destination_state_slot == rows[row].destination_state_slot ||
                rows[previous].destination_state_slot == rows[row].source_state_slot ||
                rows[row].destination_state_slot == rows[previous].source_state_slot) {
                throw std::invalid_argument(
                    "gdn_replay_fold: active state source/destination bindings overlap");
            }
        }
        packed.row[row] = {rows[row].source_state_slot, rows[row].destination_state_slot,
                           rows[row].commit_columns,
                           static_cast<std::int32_t>(row / static_cast<std::size_t>(active_batch))};
    }
    return packed;
}

detail::gated_delta_net::GdnReplayPathFoldKernelRows
validate_path_fold_rows(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        std::span<const GdnReplayPathFoldRow> rows) {
    constexpr const char* kOp = "gdn_replay_fold_path";
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records.spec.record_capacity) ||
        rows.size() > static_cast<std::size_t>(kMaximumRows)) {
        throw std::invalid_argument(std::string(kOp) + ": active row count is out of range");
    }
    detail::gated_delta_net::GdnReplayPathFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].source_state_slot < 0 ||
            rows[row].source_state_slot >= states.spec.slot_count ||
            rows[row].destination_state_slot < 0 ||
            rows[row].destination_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument(std::string(kOp) + ": linear state slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.spec.width) {
            throw std::invalid_argument(std::string(kOp) + ": commit extent is out of range");
        }
        if (rows[row].commit_columns > 0 && rows[row].path == nullptr) {
            throw std::invalid_argument(std::string(kOp) +
                                        ": a positive commit needs a device path array");
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].destination_state_slot == rows[row].destination_state_slot ||
                rows[previous].destination_state_slot == rows[row].source_state_slot ||
                rows[row].destination_state_slot == rows[previous].source_state_slot) {
                throw std::invalid_argument(
                    std::string(kOp) + ": active state source/destination bindings overlap");
            }
        }
        packed.row[row] = {rows[row].source_state_slot, rows[row].destination_state_slot,
                           rows[row].commit_columns, 0, rows[row].path};
    }
    return packed;
}

} // namespace

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream, std::int64_t state_slot_stride) {
    validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns, initial_state_slots,
                           key_record, value_record, gate_record, out);
    const std::int64_t natural =
        static_cast<std::int64_t>(detail::gated_delta_net::kStateDim) *
        detail::gated_delta_net::kStateDim * v.ne[1];
    if (state_slot_stride < 0 || (state_slot_stride != 0 && state_slot_stride < natural)) {
        throw std::invalid_argument(
            "gated_delta_net_replay_record: state_slot_stride must be 0 or at least one natural FP32 state record");
    }
    detail::gated_delta_net::launch_recurrent_record(q, k, v, g, beta, scale, ssm_states,
                                                     valid_columns, initial_state_slots, key_record,
                                                     value_record, gate_record, out, stream,
                                                     state_slot_stride);
}

GdnReplayFoldPlan::GdnReplayFoldPlan(const GdnReplayRecords& records,
                                     LinearAttentionStateAllLayersView states)
    : records_(records), states_(states) {
    validate_fold_records(records_);
    validate_fold_states(records_, states_);
    require_records_disjoint_from_states(records_, states_);
}

void GdnReplayFoldPlan::execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records_.spec.record_capacity)) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    execute(rows, static_cast<std::int32_t>(rows.size()), 1, stream);
}

void GdnReplayFoldPlan::execute(std::span<const GdnReplayFoldRow> rows, std::int32_t active_batch,
                                std::int32_t active_passes, cudaStream_t stream) const {
    const detail::gated_delta_net::GdnReplayFoldKernelRows packed =
        validate_fold_rows(records_, states_, rows, active_batch, active_passes);
    // Row descriptors are host values, including under Graph capture. Preserve full validation
    // above; an all-zero commit has no device work and reads no record or state bytes.
    if (std::none_of(rows.begin(), rows.end(),
                     [](const GdnReplayFoldRow& row) { return row.commit_columns != 0; }))
        return;
    detail::gated_delta_net::launch_replay_fold(records_, states_, packed,
                                                active_batch, active_passes, stream);
}

void gated_delta_net_replay_fold_path(const GdnReplayRecords& records,
                                      LinearAttentionStateAllLayersView states,
                                      std::span<const GdnReplayPathFoldRow> rows,
                                      cudaStream_t stream) {
    validate_fold_records(records);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states);
    const detail::gated_delta_net::GdnReplayPathFoldKernelRows packed =
        validate_path_fold_rows(records, states, rows);
    if (std::none_of(rows.begin(), rows.end(), [](const GdnReplayPathFoldRow& row) {
            return row.commit_columns != 0;
        })) {
        return;
    }
    detail::gated_delta_net::launch_replay_fold_path(
        records, states, packed, static_cast<std::int32_t>(rows.size()), stream);
}

void gated_delta_net_tree_capture_records(const Tensor& qkv, const Tensor& key, const Tensor& value,
                                          const Tensor& g, const Tensor& beta,
                                          const GdnReplayRecordLayer& records,
                                          std::int32_t width, std::int32_t batch,
                                          const std::int32_t* live, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_tree_capture_records";
    if (live == nullptr || width < 2 || width > 16 || batch < 1 || batch > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": invalid rectangle");
    }
    const std::int32_t columns = width * batch;
    if (qkv.ne[0] <= 0 || qkv.ne[1] != columns || qkv.dtype != DType::BF16 ||
        key.ne[0] <= 0 || key.ne[1] != columns || key.dtype != DType::BF16 ||
        value.ne[0] <= 0 || value.ne[1] != columns || value.dtype != DType::BF16 ||
        g.ne[0] <= 0 || g.ne[1] != columns || g.dtype != DType::FP32 ||
        beta.ne[0] != g.ne[0] || beta.ne[1] != columns || beta.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(kOp) + ": verify rectangle shapes do not match");
    }
    const std::int32_t conv_channels = qkv.ne[0];
    const std::int32_t key_width     = key.ne[0];
    const std::int32_t value_width   = value.ne[0];
    const std::int32_t value_heads   = g.ne[0];
    if (records.conv.ne[0] != conv_channels || records.conv.ne[1] != width ||
        records.conv.ne[2] != batch || records.conv.dtype != DType::BF16 ||
        records.key.ne[2] != width || records.key.ne[3] != batch ||
        records.key.dtype != DType::BF16 || records.value.ne[2] != width ||
        records.value.ne[3] != batch || records.value.dtype != DType::BF16 ||
        records.gate.ne[1] != value_heads || records.gate.ne[2] != width ||
        records.gate.ne[3] != batch || records.gate.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(kOp) + ": record plane shapes do not match");
    }
    const std::int32_t key_dim  = records.key.ne[0];
    const std::int32_t qk_heads = records.key.ne[1];
    const std::int32_t value_dim = records.value.ne[0];
    if (key_dim * qk_heads != key_width ||
        records.value.ne[1] != value_heads || value_dim * value_heads != value_width) {
        throw std::invalid_argument(std::string(kOp) + ": record head geometry does not match");
    }
    // The capture kernel addresses every record plane densely (flat column = row * width + col).
    // A trimmed plane (width < GdnReplayRecordSpec.width) keeps the full-width row stride and is
    // only valid with batch == 1, where row 0 starts at the plane base; reject it for batch > 1
    // instead of writing rows at the wrong stride. Full-width batch > 1 planes are unchanged.
    if (batch > 1) {
        const bool dense =
            records.conv.nb[2] ==
                static_cast<std::int64_t>(conv_channels) * width * sizeof(std::uint16_t) &&
            records.key.nb[3] ==
                static_cast<std::int64_t>(key_dim) * qk_heads * width * sizeof(std::uint16_t) &&
            records.value.nb[3] ==
                static_cast<std::int64_t>(value_dim) * value_heads * width *
                    sizeof(std::uint16_t) &&
            records.gate.nb[3] ==
                static_cast<std::int64_t>(2) * value_heads * width * sizeof(float);
        if (!dense) {
            throw std::invalid_argument(std::string(kOp) +
                                        ": a narrowed record plane requires batch == 1");
        }
    }
    detail::gated_delta_net::GdnTreeRecordColumnsArgs args{};
    args.qkv            = static_cast<const __nv_bfloat16*>(qkv.data);
    args.key            = static_cast<const __nv_bfloat16*>(key.data);
    args.value          = static_cast<const __nv_bfloat16*>(value.data);
    args.g              = static_cast<const float*>(g.data);
    args.beta           = static_cast<const float*>(beta.data);
    args.conv_record    = static_cast<__nv_bfloat16*>(records.conv.data);
    args.key_record     = static_cast<__nv_bfloat16*>(records.key.data);
    args.value_record   = static_cast<__nv_bfloat16*>(records.value.data);
    args.gate_record    = static_cast<float*>(records.gate.data);
    args.conv_channels  = conv_channels;
    args.key_dim        = key_dim;
    args.qk_heads       = qk_heads;
    args.value_dim      = value_dim;
    args.value_heads    = value_heads;
    args.width          = width;
    args.rows           = batch;
    args.total_columns  = columns;
    for (std::int32_t row = 0; row < batch; ++row) {
        if (live[row] < 1 || live[row] > width) {
            throw std::invalid_argument(std::string(kOp) + ": live node count is out of range");
        }
        args.live[row] = live[row];
    }
    detail::gated_delta_net::launch_tree_record_columns(args, stream);
}

} // namespace ninfer::ops
