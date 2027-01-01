#pragma once

#include "core/weight.h"
#include "core/tensor.h"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void linear_topk_q8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                           const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_fp8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                            const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_fp8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                                const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q4_launch(const Tensor& hidden, const Weight& head,
                           const Tensor& row_to_global_ids, const LinearTopKWorkspace& workspace,
                           cudaStream_t stream);
void linear_topk_q4_m64_launch(const Tensor& hidden, const Weight& head,
                               const Tensor& row_to_global_ids,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q5_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& candidate_ids,
                              Tensor& candidate_scores, cudaStream_t stream);
// T16 task-79: finalize the optional per-column log_z_tail from the workspace's per-producer
// (max, sumexp) partials and the merged top-16 scores. `candidate_scores`/`log_z_tail` are the
// per-chunk views (FP32 [16, columns] column-major rank-fastest / FP32 [columns]).
void linear_topk_log_z_tail_launch(const LinearTopKWorkspace& workspace,
                                   const Tensor& candidate_scores, Tensor& log_z_tail,
                                   std::int32_t columns, cudaStream_t stream);
// Specialized path for the Q4 optimised sliced-K head with rows_per_producer == 16: there every
// partial group holds exactly all 16 rows of its group, so `partial_keys` already encodes every
// vocabulary score and the tail partition is computed from it directly.
void linear_topk_log_z_tail_from_keys_launch(const LinearTopKWorkspace& workspace,
                                             const Tensor& candidate_scores, Tensor& log_z_tail,
                                             std::int32_t columns, cudaStream_t stream);

} // namespace ninfer::ops::detail
