#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the caller-owned transient capacity required by linear_topk for every column count in the
 * inclusive `[min_columns,max_columns]` interval. The registered profile is identified by
 * its weight format and exact `[head_rows,input_rows]` geometry. Column counts are positive.
 * `with_log_z_tail` reserves the per-producer log-sum-exp partials needed when the optional
 * `log_z_tail` output is requested; it defaults to false so an existing caller's capacity is
 * unchanged.
 */
[[nodiscard]] std::size_t linear_topk_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                               std::int32_t input_rows,
                                                               std::int32_t min_columns,
                                                               std::int32_t max_columns,
                                                               bool with_log_z_tail = false);

/**
 * @brief Projects independent matrix columns through a full vocabulary head and returns
 * the stable top sixteen scores and global token ids per column.
 *
 * @details For any positive column count `U`, `hidden` is contiguous BF16 `[5120,U]`, `head` is
 * either Q8_G32_FP16 or FP8_E4M3FN_ROW_BF16 `[248320,5120]`, and `valid_rows` is 248077. For every
 * `t in [0,U)` and valid vocabulary row `v`, the ideal score is
 *
 * @f[
 *   s_{v,t}=\sum_{k=0}^{5119}\mathrm{FP32Dequant}(head)_{v,k}
 *                              \mathrm{FP32}(hidden_{k,t}).
 * @f]
 *
 * `candidate_scores` is contiguous FP32 `[16,U]` and `candidate_ids` is contiguous I32
 * `[16,U]`. Rank is stored fastest; a caller may view the output as `[16,K,B]` when `U=K*B`.
 * Candidates are ordered by descending computed score, with exact score ties resolved by lower
 * global token id. Physical rows `[valid_rows,248320)` never participate. Projection uses the
 * registered A16 arithmetic profile; candidate scores are returned directly in FP32 and no dense
 * vocabulary-logit tensor is an observable intermediate.
 *
 * All tensors and every weight plane are preserved except that both output tensors are completely
 * overwritten. Inputs, outputs, weight planes, and workspace must not overlap. The Op has no
 * persistent state and performs no internal device allocation.
 *
 * `log_z_tail` (optional, FP32 `[U]`, same column order as `candidate_scores`) receives, per
 * column, the exact excluded-tail log partition over the same raw logits and valid row set as the
 * top sixteen:
 *
 * @f[
 *   m = \max_v \mathrm{logit}_v,\quad
 *   s_{\mathrm{all}} = \sum_v e^{\mathrm{logit}_v - m},\quad
 *   s_{\mathrm{top}} = \sum_{j<16} e^{\mathrm{score}_j - m},
 * @f]
 * @f[
 *   \mathrm{tail} = \max(s_{\mathrm{all}} - s_{\mathrm{top}}, 10^{-7} s_{\mathrm{all}}),\quad
 *   \mathrm{log\_z\_tail} = m + \ln(\mathrm{tail}).
 * @f]
 * It is accumulated online over the full-vocabulary scan of the existing head kernels; no dense
 * vocabulary logits tensor is materialized. Passing nullptr (the default) skips the extra
 * reductions and output entirely and leaves `candidate_ids`/`candidate_scores` bit-identical.
 */
void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);

/**
 * @brief Projects through the optimized 131072-row proposal head and returns stable top sixteen
 * scores with shortlist rows mapped to global token ids.
 *
 * @details The tensor contract is the same as the full-head overload except that `head` is
 * Q4_G64_FP16 `[131072,5120]` and every head row participates. `row_to_global_ids` is contiguous
 * I32 `[131072]`; it contains distinct ids in `[0,248077)` and maps each local head row to the id
 * used for output and tie-breaking. Artifact binding establishes the map's range and uniqueness.
 * The optional `log_z_tail` output follows the same definition as the full-head overload, over
 * all 131072 head rows.
 */
void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream, Tensor* log_z_tail = nullptr);

} // namespace ninfer::ops
