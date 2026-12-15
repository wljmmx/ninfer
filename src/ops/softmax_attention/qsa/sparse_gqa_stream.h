#pragma once

#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/sparse_gqa_plan.h"
#include "ops/softmax_attention/qsa/stream_layout.h"

#include <cstdint>

namespace ninfer::ops::detail::qsa {

SparseGqaStreamLayout sparse_gqa_stream_layout(KvCacheStorage storage, std::int32_t kv_heads);

void launch_sparse_gqa_streamed(const Tensor& query, const Tensor& gate,
                                const QsaSparseGqaStreamCache& cache, const QsaBatchView& batch,
                                const QsaBlockSelection& selected, SparseGqaPlan plan,
                                const SparseGqaWorkspace& scratch, Tensor& out,
                                DeviceExecutionView execution);

} // namespace ninfer::ops::detail::qsa
