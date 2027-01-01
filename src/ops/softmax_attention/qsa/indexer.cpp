#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/indexer_plan.h"
#include "ops/softmax_attention/qsa/validation.h"

#include <cstdlib>

namespace ninfer::ops {
namespace detail::qsa {
void launch_indexer_streamed(const Tensor& query, const QsaIndexerStreamCache& cache,
                             const QsaBatchView& batch, IndexerPlan plan,
                             const IndexerWorkspace& scratch, QsaBlockSelection& out,
                             DeviceExecutionView execution);
void launch_indexer_refine(const Tensor& query, const QsaIndexerStreamCache& cache,
                           const QsaBatchView& batch, int selected, QsaBlockSelection& out,
                           DeviceExecutionView execution);
void launch_indexer_refine_split(const Tensor& query, const QsaIndexerStreamCache& cache,
                                 const QsaBatchView& batch, int selected, QsaBlockSelection& out,
                                 float* scores, int split, DeviceExecutionView execution);
}
namespace {
constexpr detail::qsa::ViewValidation v{"qsa_indexer"};
constexpr detail::qsa::ViewValidation stream_v{"qsa_indexer_streamed"};

void profile(const detail::qsa::ViewValidation& check, int lo, int hi, int batch,
             QsaIndexerExecutionEnvelope envelope, DeviceExecutionView execution) {
    check.require(lo > 0 && hi >= lo && batch >= 1 && batch <= 8, "T/B interval");
    check.require(envelope.max_visible_tokens <= detail::qsa::kIndexerMaxVisibleTokens,
                  "visible-token capacity");
    check.require(envelope.selected_blocks > 0 &&
                      envelope.selected_blocks <= detail::qsa::kIndexerSelectedMax,
                  "selected blocks must lie in (0, kIndexerSelectedMax]");
    check.require(execution.multiprocessor_count > 0, "SM count");
}

} // namespace

std::size_t qsa_indexer_workspace_capacity_bytes(std::int32_t min_tokens, std::int32_t max_tokens,
                                                 std::int32_t batch_size,
                                                 QsaIndexerExecutionEnvelope envelope,
                                                 DeviceExecutionView execution) {
    profile(v, min_tokens, max_tokens, batch_size, envelope, execution);
    // The allocation grows monotonically with T until the bounded window is full.
    WorkspaceLayoutBuilder layout;
    detail::qsa::allocate_indexer_workspace(
        layout,
        detail::qsa::indexer_plan(max_tokens, batch_size, envelope.max_visible_tokens,
                                  static_cast<int>(envelope.selected_blocks)),
        batch_size);
    return layout.peak_bytes(1);
}

void qsa_indexer(const Tensor& query, const QsaIndexCacheView& cache, const QsaBatchView& batch,
                 QsaIndexerExecutionEnvelope envelope, WorkspaceArena& workspace,
                 QsaBlockSelection& out, DeviceExecutionView execution) {
    const int tokens = query.ne[2], rows = query.ne[3];
    profile(v, tokens, tokens, rows, envelope, execution);
    v.dense(query, DType::BF16, {128, 4, tokens, rows}, 16, "query");
    v.dense(batch.positions, DType::I32, {tokens, rows, 1, 1}, 4, "positions");
    v.metadata(batch.valid_columns, rows, "valid columns");
    v.metadata(batch.table_rows, rows, "table rows");
    v.plane(cache.keys, DType::BF16, {128, 16, 1, cache.keys.ne[3]}, "index pages");
    v.plane(cache.block_tables, DType::I32,
            {cache.block_tables.ne[0], cache.block_tables.ne[1], 1, 1}, "block tables");
    v.require(std::uint64_t(cache.block_tables.ne[0]) * 64 >= envelope.max_visible_tokens,
              "table capacity");
    const int selected = static_cast<int>(out.block_ids.ne[0]);
    v.dense(out.block_ids, DType::I32, {selected, tokens, rows, 1}, 4, "block ids");
    v.dense(out.block_counts, DType::I32, {tokens, rows, 1, 1}, 4, "block counts");
    const Tensor* inputs[]{&query,           &cache.keys,          &cache.block_tables,
                           &batch.positions, &batch.valid_columns, &batch.table_rows};
    v.require(!v.overlap(out.block_ids, out.block_counts), "output overlap");
    for (const auto* dst : {&out.block_ids, &out.block_counts})
        for (const auto* src : inputs) v.require(!v.overlap(*dst, *src), "output/input overlap");
    v.require(selected == static_cast<int>(envelope.selected_blocks),
              "block-id width agrees with the envelope's selected blocks");
    const auto plan    = detail::qsa::indexer_plan(tokens, rows, envelope.max_visible_tokens,
                                                   selected);
    auto scope         = workspace.scope();
    const auto scratch = detail::qsa::allocate_indexer_workspace(workspace, plan, rows);
    for (const auto* work : {&scratch.scores, &scratch.candidates}) {
        if (!work->data) continue;
        for (const auto* src : inputs)
            v.require(!v.overlap(*work, *src), "workspace/input overlap");
        for (const auto* dst : {&out.block_ids, &out.block_counts})
            v.require(!v.overlap(*work, *dst), "workspace/output overlap");
    }
    detail::qsa::launch_indexer(query, cache, batch, plan, scratch, out, execution);
}

void qsa_indexer_streamed(const Tensor& query, const QsaIndexerStreamCache& cache,
                          const QsaBatchView& batch, QsaIndexerExecutionEnvelope envelope,
                          WorkspaceArena& workspace, QsaBlockSelection& out,
                          DeviceExecutionView execution) {
    const int tokens = query.ne[2], rows = query.ne[3];
    profile(stream_v, tokens, tokens, rows, envelope, execution);
    stream_v.dense(query, DType::BF16, {128, 4, tokens, rows}, 16, "query");
    stream_v.dense(batch.positions, DType::I32, {tokens, rows, 1, 1}, 4, "positions");
    stream_v.metadata(batch.valid_columns, rows, "valid columns");
    stream_v.metadata(batch.table_rows, rows, "table rows");
    stream_v.require(cache.keys != nullptr &&
                         detail::qsa::ViewValidation::aligned(cache.keys, 16),
                     "stream keys");
    if (cache.key_scales != nullptr)
        stream_v.require(cache.key_bits == 4 || cache.key_bits == 8 || cache.key_bits == 1,
                         "stream key bits");
    if (cache.key_scales != nullptr)
        stream_v.require(detail::qsa::ViewValidation::aligned(cache.key_scales, 4),
                         "stream key scales");
    stream_v.require(cache.blocks_per_row > 0 &&
                         cache.blocks_per_row >=
                             (std::int64_t(envelope.max_visible_tokens) + 3) / 4,
                     "stream key row capacity");
    const int selected = static_cast<int>(out.block_ids.ne[0]);
    stream_v.dense(out.block_ids, DType::I32, {selected, tokens, rows, 1}, 4, "block ids");
    stream_v.dense(out.block_counts, DType::I32, {tokens, rows, 1, 1}, 4, "block counts");
    const Tensor* inputs[]{&query, &batch.positions, &batch.valid_columns, &batch.table_rows};
    stream_v.require(!stream_v.overlap(out.block_ids, out.block_counts), "output overlap");
    for (const auto* dst : {&out.block_ids, &out.block_counts})
        for (const auto* src : inputs)
            stream_v.require(!stream_v.overlap(*dst, *src), "output/input overlap");
    stream_v.require(selected == static_cast<int>(envelope.selected_blocks),
                     "block-id width agrees with the envelope's selected blocks");
    const std::uint32_t coarse_visible_max = (envelope.max_visible_tokens + 15) / 16;
    if ((cache.coarse_keys != nullptr || cache.coarse_scales != nullptr) &&
        coarse_visible_max > static_cast<std::uint32_t>(selected)) {
        stream_v.require(cache.coarse_keys != nullptr && cache.coarse_scales != nullptr &&
                             cache.key_scales != nullptr && cache.key_bits == 8 &&
                             cache.visible_shift == 0 && (cache.blocks_per_row & 3) == 0,
                         "hierarchical index cache");
        QsaIndexerStreamCache coarse{};
        coarse.keys           = cache.coarse_keys;
        coarse.blocks_per_row = cache.blocks_per_row / 4;
        coarse.key_scales     = cache.coarse_scales;
        coarse.key_bits       = 8;
        coarse.visible_shift  = 2;
        coarse.index_max_concurrency = cache.index_max_concurrency;
        coarse.index_active_lanes = cache.index_active_lanes;
        const QsaIndexerExecutionEnvelope coarse_envelope{
            static_cast<std::uint32_t>(envelope.max_visible_tokens / 4),
            envelope.selected_blocks};
        qsa_indexer_streamed(query, coarse, batch, coarse_envelope, workspace, out, execution);
        // NINFER_QSA_REFINE_SPLIT: score the refine candidates from `split` CTAs per column
        // instead of one (the single CTA is the whole decode cost at long context). The score
        // buffer is the flat indexer's own workspace shape, allocated only for this call and
        // only when the arena has room; otherwise the single-CTA form runs as before.
        static const int refine_split = [] {
            const char* value = std::getenv("NINFER_QSA_REFINE_SPLIT");
            if (value == nullptr) { return 0; }
            const int parsed = std::atoi(value);
            return parsed == 2 || parsed == 4 || parsed == 8 || parsed == 16 ? parsed : 0;
        }();
        if (refine_split >= 2) {
            const int columns = tokens * rows;
            const std::size_t need = std::size_t(4 * selected) * columns * sizeof(float) + 256;
            if (workspace.capacity() >= workspace.used() &&
                workspace.capacity() - workspace.used() >= need) {
                auto scope = workspace.scope();
                const Tensor scores = workspace.alloc(DType::FP32, {4 * selected, columns}, 256);
                detail::qsa::launch_indexer_refine_split(
                    query, cache, batch, selected, out, static_cast<float*>(scores.data),
                    refine_split, execution);
                return;
            }
        }
        detail::qsa::launch_indexer_refine(query, cache, batch, selected, out, execution);
        return;
    }
    const auto plan    = detail::qsa::indexer_plan(tokens, rows, envelope.max_visible_tokens,
                                                   selected);
    auto scope         = workspace.scope();
    const auto scratch = detail::qsa::allocate_indexer_workspace(workspace, plan, rows);
    for (const auto* work : {&scratch.scores, &scratch.candidates}) {
        if (!work->data) continue;
        for (const auto* src : inputs)
            stream_v.require(!stream_v.overlap(*work, *src), "workspace/input overlap");
        for (const auto* dst : {&out.block_ids, &out.block_counts})
            stream_v.require(!stream_v.overlap(*work, *dst), "workspace/output overlap");
    }
    detail::qsa::launch_indexer_streamed(query, cache, batch, plan, scratch, out, execution);
}
} // namespace ninfer::ops
