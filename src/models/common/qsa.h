#pragma once

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/common/text_arch/config.h"
#include "ninfer/ops/qsa.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qsa {

// P2.5: the planning contract moved out of the qwen4exp family so the shared program can size
// the QSA planes without depending on that family. The config argument is still the shared
// text config; P2.7 replaces it with the neutral one that lives beside this header.


// This family's QSA layer geometry, in the units the ops take: 24 query heads over 2 KV heads of
// 256, four index heads of 128, and one compressed index key per four tokens. The index cache is
// addressed in the main cache's page space - sixteen four-token blocks to one 64-token page - so a
// QSA layer needs no table of its own.
struct QsaGeometry {
    std::int32_t head_dim       = 0;  // 256, main cache feature extent
    std::int32_t kv_heads       = 0;  // 2
    std::int32_t index_head_dim = 0;  // 128
    std::int32_t block_tokens   = 0;  // 4
    std::int32_t page_tokens    = 0;  // 64, kPagedKVPageSize
    std::int32_t tail_columns   = 0;  // 3, the incomplete block's visible prefix
    std::int32_t layers         = 0;  // indexed layer count
};

// The artifact's declared geometry, or a zero `layers` when this model line has no indexed mixer.
// Every number comes from the config, so a plan can never outlive the geometry it was sized for.
[[nodiscard]] QsaGeometry qsa_geometry(const text_arch::TextConfig& config);

// What this family's QSA Ops will accept as the main KV cache in THIS build: the set the Op family
// implements (ops/softmax_attention/qsa/storage.h) minus the low-bit routes the port still keeps
// behind NINFER_QSA_SPARSE_GQA_QUANT_KV (sparse_gqa.cpp refuses anything but BF16 until then), so
// today the answer is BF16 alone unless that variable is set.
//
// Exported so the controller can pick a storage the Op will accept instead of starting a run whose
// first qsa_sparse_gqa call throws "invalid cache storage" - the gate itself stays where it is
// enforced, and this predicate is only its read side. The knob is the way to ask for a low-bit run.
[[nodiscard]] bool qsa_kv_storage_admitted(KvCacheStorage storage) noexcept;

// The name the Op family reports for a storage, so a substitution can name what it replaced.
[[nodiscard]] const char* qsa_kv_storage_name(KvCacheStorage storage) noexcept;

// Everything the transient side depends on, taken from the controller's resolved dial values rather
// than compiled-in caps: `min_tokens`/`max_tokens` are the prefill chunk interval the plan resolved
// (or a decode width) and `batch_size` is its concurrency.
struct QsaPlanInputs {
    std::int32_t min_tokens  = 0;
    std::int32_t max_tokens  = 0;
    std::int32_t batch_size  = 0;
    std::int32_t query_heads = 0;  // 24
    std::int32_t kv_heads    = 0;  // 2
    KvCacheStorage storage      = KvCacheStorage::BFloat16;
    ops::QsaIndexerExecutionEnvelope indexer{};
    ops::QsaSparseGqaExecutionEnvelope gqa{};
    DeviceExecutionView execution{};
};

// Four-token blocks that share one 64-token main-cache page.
[[nodiscard]] std::int32_t qsa_index_blocks_per_page(const QsaGeometry& geometry);

// Persistent index plane: BF16 [index_head_dim, blocks_per_page, 1, pages] for every indexed layer,
// page-major, exactly the layout `QsaIndexCacheView.keys` names.
[[nodiscard]] std::size_t qsa_index_page_group_bytes(const QsaGeometry& geometry);
[[nodiscard]] std::size_t qsa_index_pool_bytes(const QsaGeometry& geometry,
                                               std::uint32_t physical_pages);

// Persistent tail state: per layer the three raw index-key columns and the block's first RoPE
// coordinates, over `state_slots` independently selectable slots (QsaTailStateView).
[[nodiscard]] std::size_t qsa_tail_state_bytes(const QsaGeometry& geometry, std::int32_t state_slots);

// Transient scratch of the two stateful ops, delegated to their own capacity queries so a plan can
// never drift from what execution asks for.
[[nodiscard]] std::size_t qsa_indexer_workspace_bytes(const QsaPlanInputs& inputs);
[[nodiscard]] std::size_t qsa_sparse_gqa_workspace_bytes(const QsaPlanInputs& inputs);

// The inputs both scratch queries take, from the artifact and the resolved dial values. `first`/`last`
// are the layer's column interval (a prefill chunk, or a decode width) and `batch` its concurrency;
// `visible_tokens` is the host-side upper bound on any live p+1, which both Ops use as their
// envelope and which therefore has to be the same number at plan time and at execution time.
[[nodiscard]] QsaPlanInputs qsa_plan_inputs(const text_arch::TextConfig& config, std::int32_t first,
                                            std::int32_t last, std::int32_t batch,
                                            KvCacheStorage storage, std::uint32_t visible_tokens,
                                            DeviceExecutionView execution);

} // namespace ninfer::models::qsa
