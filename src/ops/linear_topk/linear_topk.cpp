#include "core/weight.h"
#include "ninfer/ops/linear_topk.h"

#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear_topk/linear_topk_launch.h"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

enum class HeadProfile : std::uint8_t {
    Q8Full,
    Fp8Full,
    Q4Optimized,
    Q5Full,
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const void* lhs, std::size_t lhs_bytes, const void* rhs, std::size_t rhs_bytes) {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
    return lhs_begin < rhs_begin + rhs_bytes && rhs_begin < lhs_begin + lhs_bytes;
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    return overlaps(lhs.data, lhs.bytes(), rhs.data, rhs.bytes());
}

std::string profile_text(QType qtype, std::int32_t head_rows, std::int32_t input_rows) {
    return std::string(" (qtype=") + std::to_string(static_cast<int>(qtype)) +
           " head_rows=" + std::to_string(head_rows) +
           " input_rows=" + std::to_string(input_rows) + ")";
}

HeadProfile resolve_profile(QType qtype, std::int32_t head_rows, std::int32_t input_rows) {
    // The Q5 full head is K-parametric: the draft head runs at the draft width (2560 on the
    // Qwen3.8-Flash-Next draft), while the 35B target runs at 5120.
    if (qtype == QType::Q5_G64_FP16 && head_rows == detail::kLinearTopKFullRows &&
        detail::linear_topk_input_rows_supported(input_rows)) {
        return HeadProfile::Q5Full;
    }
    if (input_rows != detail::kLinearTopKHidden) {
        throw std::invalid_argument("linear_topk: unsupported head profile" +
                                    profile_text(qtype, head_rows, input_rows));
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::Q8_G32_FP16) {
        return HeadProfile::Q8Full;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::FP8_E4M3FN_ROW_BF16) {
        return HeadProfile::Fp8Full;
    }
    if (head_rows == detail::kLinearTopKOptimizedRows && qtype == QType::Q4_G64_FP16) {
        return HeadProfile::Q4Optimized;
    }
    throw std::invalid_argument("linear_topk: unsupported head profile" +
                                profile_text(qtype, head_rows, input_rows));
}

struct Plan {
    int rows; // Vocabulary rows reduced by each producer CTA.
    int tile; // Zero selects K-split; otherwise this is the MMA column tile.
    int block_k = 128;
};

Plan plan_for(HeadProfile profile, int columns) {
    if (profile == HeadProfile::Q5Full) {
        // One 64-row producer per step, MMA column tiles on 8-column granularity, 128-wide K
        // stages; the column count is the proposal width, so small tiles are the decode case.
        static const int tile_override = [] {
            const char* text = std::getenv("NINFER_LINEAR_TOPK_Q5_TILE");
            if (text == nullptr || *text == '\0') { return 0; }
            const long value = std::strtol(text, nullptr, 10);
            if (value < 8 || value > 128 || (value % 8) != 0) { return 0; }
            return static_cast<int>(value);
        }();
        if (tile_override != 0) { return {64, tile_override}; }
        if (columns <= 8) return {64, 8};
        if (columns <= 24) return {64, 24};
        if (columns <= 32) return {64, 32};
        if (columns <= 40) return {64, 40};
        if (columns <= 48) return {64, 48};
        if (columns <= 64) return {64, 64};
        if (columns <= 80) return {64, 80};
        if (columns <= 96) return {64, 96};
        if (columns <= 112) return {64, 112};
        return {64, 128};
    }
    if (profile == HeadProfile::Q4Optimized) {
        if (columns <= 16) return {16, 0};
        if (columns <= 32) return {64, 32};
        if (columns <= 48) return {64, 48};
    } else {
        if (columns <= 24) return {128, 0};
        if (columns <= 32) return {profile == HeadProfile::Q8Full ? 128 : 64, 32};
        if (columns <= 40) return {64, 40};
        if (columns <= 48) return {64, 48};
    }
    if (columns <= 64) return {64, 64};
    if (columns <= 80) return {64, 80};
    if (columns <= 96) return {64, 96, profile == HeadProfile::Fp8Full && columns > 88 ? 64 : 128};
    if (columns <= 112) return {64, 112, 64};
    if (columns <= 120) return {64, 120, 64};
    return {64, 128, 64};
}

void require_matrix(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns,
                    const char* label, std::uintptr_t alignment = 16) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != columns ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
    }
}

void validate_io(const Tensor& hidden, const Tensor& candidate_ids,
                 const Tensor& candidate_scores, const Tensor* log_z_tail) {
    if (hidden.dtype != DType::BF16 || !detail::linear_topk_input_rows_supported(hidden.ne[0]) ||
        hidden.ne[1] <= 0 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16)) {
        throw std::invalid_argument("linear_topk: invalid hidden");
    }
    const std::int32_t columns = hidden.ne[1];
    const auto require_output  = [&](const Tensor& tensor, DType dtype, const char* label) {
        if (tensor.dtype != dtype || tensor.ne[0] != detail::kLinearTopK ||
            tensor.ne[1] != columns || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
            !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
            throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
        }
    };
    require_output(candidate_ids, DType::I32, "candidate_ids");
    require_output(candidate_scores, DType::FP32, "candidate_scores");
    if (overlaps(hidden, candidate_ids) || overlaps(hidden, candidate_scores) ||
        overlaps(candidate_ids, candidate_scores)) {
        throw std::invalid_argument("linear_topk: input and outputs must not overlap");
    }
    if (log_z_tail != nullptr) {
        if (log_z_tail->dtype != DType::FP32 || log_z_tail->ne[0] != columns ||
            log_z_tail->ne[1] != 1 || log_z_tail->ne[2] != 1 || log_z_tail->ne[3] != 1 ||
            !log_z_tail->is_contiguous() || !aligned_to(log_z_tail->data, 16)) {
            throw std::invalid_argument("linear_topk: invalid log_z_tail");
        }
        if (overlaps(hidden, *log_z_tail) || overlaps(candidate_ids, *log_z_tail) ||
            overlaps(candidate_scores, *log_z_tail)) {
            throw std::invalid_argument(
                "linear_topk: log_z_tail must not overlap the input or outputs");
        }
    }
}

void require_q8(const Weight& head) {
    const bool common =
        head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 32 && head.group == 32 &&
        head.ndim == 2 && head.n == detail::kLinearTopKFullRows &&
        head.k == detail::kLinearTopKHidden && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q8 full head"); }
}

void require_q4(const Weight& head) {
    const bool common =
        head.qtype == QType::Q4_G64_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 64 && head.group == 64 &&
        head.ndim == 2 && head.n == detail::kLinearTopKOptimizedRows &&
        head.k == detail::kLinearTopKHidden && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q4 optimized head"); }
}

void require_q5(const Weight& head, std::int32_t input_rows) {
    const std::uint64_t code_bytes = static_cast<std::uint64_t>(head.n) *
                                     static_cast<std::uint64_t>(head.k) / 2;
    const std::uint64_t high_bytes = static_cast<std::uint64_t>(head.n) *
                                     static_cast<std::uint64_t>(head.k) / 8;
    const bool common =
        head.qtype == QType::Q5_G64_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 64 && head.group == 64 &&
        head.ndim == 2 && head.n == detail::kLinearTopKFullRows && head.k == input_rows &&
        head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k &&
        head.qhigh != nullptr && head.payload_bytes >= code_bytes &&
        head.high_plane_bytes >= high_bytes && aligned_to(head.qdata, 16) &&
        aligned_to(head.qhigh, 16) && aligned_to(head.scales, 4);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q5 full head"); }
}

void require_no_weight_overlap(const Weight& head, const Tensor& hidden,
                               const Tensor& candidate_ids, const Tensor& candidate_scores,
                               const Tensor* id_map, const Tensor* log_z_tail,
                               const detail::LinearTopKWorkspace& scratch) {
    const std::size_t code_bytes = head.qtype == QType::Q4_G64_FP16 ||
                                           head.qtype == QType::Q5_G64_FP16
                                       ? static_cast<std::size_t>(head.n) * head.k / 2
                                       : static_cast<std::size_t>(head.n) * head.k;
    const std::size_t scale_bytes =
        head.qtype == QType::Q8_G32_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 32) * sizeof(std::uint16_t)
        : head.qtype == QType::Q4_G64_FP16 || head.qtype == QType::Q5_G64_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 64) * sizeof(std::uint16_t)
            : static_cast<std::size_t>(head.n) * sizeof(std::uint16_t);
    const std::size_t high_bytes =
        head.qtype == QType::Q5_G64_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 8)
            : 0;
    const Tensor* tensors[]{&hidden,
                            &candidate_ids,
                            &candidate_scores,
                            &scratch.partial_keys,
                            &scratch.group_keys,
                            &scratch.secondary_keys,
                            &scratch.group_done,
                            &scratch.partial_max,
                            &scratch.partial_sum,
                            log_z_tail,
                            id_map};
    for (const Tensor* tensor : tensors) {
        if (tensor == nullptr) { continue; }
        if (overlaps(head.qdata, code_bytes, tensor->data, tensor->bytes()) ||
            overlaps(head.scales, scale_bytes, tensor->data, tensor->bytes()) ||
            (high_bytes != 0 &&
             overlaps(head.qhigh, high_bytes, tensor->data, tensor->bytes()))) {
            throw std::invalid_argument("linear_topk: weight plane overlaps a live tensor");
        }
    }
}

void require_scratch_nonoverlap(const Tensor& hidden, const Tensor& candidate_ids,
                                const Tensor& candidate_scores, const Tensor* id_map,
                                const Tensor* log_z_tail,
                                const detail::LinearTopKWorkspace& scratch) {
    const Tensor* live[]{&hidden, &candidate_ids, &candidate_scores, id_map, log_z_tail};
    const Tensor* work[]{&scratch.partial_keys, &scratch.group_keys, &scratch.secondary_keys,
                         &scratch.group_done, &scratch.partial_max, &scratch.partial_sum};
    for (const Tensor* lhs : live) {
        if (lhs == nullptr) { continue; }
        for (const Tensor* rhs : work) {
            if (overlaps(*lhs, *rhs)) {
                throw std::invalid_argument("linear_topk: workspace overlaps a live tensor");
            }
        }
    }
}

Tensor column_slice(const Tensor& tensor, int first, int columns) {
    return Tensor(static_cast<std::uint8_t*>(tensor.data) +
                      static_cast<std::int64_t>(first) * tensor.nb[1],
                  tensor.dtype, {tensor.ne[0], columns});
}

void execute(const Tensor& hidden, const Weight& head, const Tensor* id_map, Tensor& ids,
             Tensor& scores, WorkspaceArena& workspace, cudaStream_t stream,
             Tensor* log_z_tail) {
    const auto profile = resolve_profile(head.qtype, head.n, head.k);
    for (int first = 0; first < hidden.ne[1];) {
        const int columns  = std::min(detail::kLinearTopKMaxChunkColumns, hidden.ne[1] - first);
        auto x             = column_slice(hidden, first, columns);
        auto out_ids       = column_slice(ids, first, columns);
        auto out_scores    = column_slice(scores, first, columns);
        Tensor out_lse;
        if (log_z_tail != nullptr) {
            out_lse = Tensor(static_cast<std::uint8_t*>(log_z_tail->data) +
                                 static_cast<std::int64_t>(first) * sizeof(float),
                             DType::FP32, {columns});
        }
        const auto plan    = plan_for(profile, columns);
        auto scope         = workspace.scope();
        const auto scratch = detail::allocate_linear_topk_workspace(
            workspace, head.n, columns, plan.rows, plan.tile, plan.block_k, log_z_tail != nullptr);
        require_scratch_nonoverlap(hidden, ids, scores, id_map, log_z_tail, scratch);
        require_no_weight_overlap(head, hidden, ids, scores, id_map, log_z_tail, scratch);
        if (profile == HeadProfile::Q8Full)
            detail::linear_topk_q8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                          stream);
        else if (profile == HeadProfile::Fp8Full)
            detail::linear_topk_fp8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                           stream);
        else if (profile == HeadProfile::Q5Full)
            detail::linear_topk_q5_m64_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                              stream);
        else
            detail::linear_topk_q4_launch(x, head, *id_map, scratch, stream);
        detail::linear_topk_merge_launch(scratch, out_ids, out_scores, stream);
        if (log_z_tail != nullptr) {
            if (profile == HeadProfile::Q4Optimized &&
                scratch.rows_per_producer == detail::kLinearTopKDirectRows) {
                detail::linear_topk_log_z_tail_from_keys_launch(scratch, out_scores, out_lse,
                                                                columns, stream);
            } else {
                detail::linear_topk_log_z_tail_launch(scratch, out_scores, out_lse, columns,
                                                      stream);
            }
        }
        first += columns;
    }
}
} // namespace

std::size_t linear_topk_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                 std::int32_t input_rows, std::int32_t min_columns,
                                                 std::int32_t max_columns,
                                                 bool with_log_z_tail) {
    const auto profile = resolve_profile(qtype, head_rows, input_rows);
    if (min_columns < 1 || max_columns < min_columns)
        throw std::invalid_argument("linear_topk workspace: invalid column interval");
    WorkspaceLayoutBuilder layout;
    for (int columns = 1; columns <= detail::kLinearTopKMaxChunkColumns; ++columns) {
        bool reachable = columns >= min_columns && columns <= max_columns;
        if (max_columns > detail::kLinearTopKMaxChunkColumns) {
            if (columns == detail::kLinearTopKMaxChunkColumns)
                reachable = true;
            else {
                const auto first = static_cast<std::int64_t>(min_columns) +
                                   (columns - min_columns % detail::kLinearTopKMaxChunkColumns +
                                    detail::kLinearTopKMaxChunkColumns) %
                                       detail::kLinearTopKMaxChunkColumns;
                reachable |= first <= max_columns;
            }
        }
        if (!reachable) continue;
        const auto plan = plan_for(profile, columns);
        auto scope      = layout.scope();
        (void)detail::allocate_linear_topk_workspace(layout, head_rows, columns, plan.rows,
                                                     plan.tile, plan.block_k, with_log_z_tail);
    }
    return layout.peak_bytes();
}

void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail) {
    validate_io(hidden, candidate_ids, candidate_scores, log_z_tail);
    const HeadProfile profile = resolve_profile(head.qtype, head.n, head.k);
    if (profile == HeadProfile::Q4Optimized || valid_rows != detail::kLinearTopKFullValidRows) {
        throw std::invalid_argument("linear_topk: invalid full-head profile or valid_rows");
    }
    if (profile == HeadProfile::Q8Full) {
        require_q8(head);
    } else if (profile == HeadProfile::Q5Full) {
        require_q5(head, hidden.ne[0]);
    } else {
        (void)detail::validate_fp8_weight(head, "linear_topk FP8 full head");
    }

    execute(hidden, head, nullptr, candidate_ids, candidate_scores, workspace, stream,
            log_z_tail);
}

void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail) {
    validate_io(hidden, candidate_ids, candidate_scores, log_z_tail);
    if (resolve_profile(head.qtype, head.n, head.k) != HeadProfile::Q4Optimized) {
        throw std::invalid_argument("linear_topk: invalid optimized-head profile");
    }
    require_q4(head);
    require_matrix(row_to_global_ids, DType::I32, detail::kLinearTopKOptimizedRows, 1,
                   "row_to_global_ids", 4);
    if (overlaps(hidden, row_to_global_ids) || overlaps(candidate_ids, row_to_global_ids) ||
        overlaps(candidate_scores, row_to_global_ids)) {
        throw std::invalid_argument("linear_topk: id map overlaps input or output");
    }

    execute(hidden, head, &row_to_global_ids, candidate_ids, candidate_scores, workspace, stream,
            log_z_tail);
}

} // namespace ninfer::ops
