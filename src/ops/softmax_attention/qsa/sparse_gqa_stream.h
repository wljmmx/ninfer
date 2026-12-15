#pragma once

#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/sparse_gqa_plan.h"

#include <cstdint>

namespace ninfer::ops::detail::qsa {

// Byte layout of one per-layer 4-token K/V/scales slot. Each plane is [kv_heads][4 tokens][row]
// inside the slot; its page stride is the complete slot block so all planes of a slot stay in one
// allocation. `row`/`head`/`page` are byte strides for SparseGqaPage. For the target rk4v4
// geometry (2 KV heads, 128-byte codes, 8-byte scales) this is the measured 2,176-byte block:
// K codes [0,1024), V codes [1024,2048), K scales [2048,2112), V scales [2112,2176).
struct SparseGqaStreamLayout {
    std::uint64_t block_bytes = 0;
    std::int64_t key_offset = 0, value_offset = 0;
    std::int64_t key_scale_offset = 0, value_scale_offset = 0;
    std::int64_t key_row = 0, key_head = 0, key_page = 0;
    std::int64_t value_row = 0, value_head = 0, value_page = 0;
    std::int64_t key_scale_row = 0, key_scale_head = 0, key_scale_page = 0;
    std::int64_t value_scale_row = 0, value_scale_head = 0, value_scale_page = 0;
};

SparseGqaStreamLayout sparse_gqa_stream_layout(KvCacheStorage storage, std::int32_t kv_heads);

void launch_sparse_gqa_streamed(const Tensor& query, const Tensor& gate,
                                const QsaSparseGqaStreamCache& cache, const QsaBatchView& batch,
                                const QsaBlockSelection& selected, SparseGqaPlan plan,
                                const SparseGqaWorkspace& scratch, Tensor& out,
                                DeviceExecutionView execution);

} // namespace ninfer::ops::detail::qsa
