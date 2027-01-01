#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/indexer_score.cuh"
#include "ops/softmax_attention/qsa/indexer_select.cuh"
#include "ops/softmax_attention/qsa/indexer_refine.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ninfer::ops::detail::qsa {
namespace {
template <int QueryTile, bool VectorCache, bool Streamed, bool Quantized = false,
          bool Quantized4 = false, bool QuantizedFp8 = false>
void launch_score_tile(IndexerArguments a, DeviceExecutionView execution) {
    constexpr int threads = QueryTile > 16 ? QueryTile * 8 : 128;
    constexpr int bytes   = (QueryTile * 4 + kIndexerKeyTile) * 128 * sizeof(__nv_bfloat16);
    constexpr auto kernel =
        indexer_score_mma_kernel<QueryTile, VectorCache, Streamed, Quantized, Quantized4,
                                 QuantizedFp8>;
    if constexpr (bytes >= 48 * 1024) {
        static const auto status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        CUDA_CHECK(status);
    }
    const int tasks =
        a.batch * ((a.width + QueryTile - 1) / QueryTile) * (a.columns / kIndexerKeyTile);
    const int waves   = a.width <= 2 || a.width > 32 ? 8 : 2;
    const int workers = std::max(1, std::min(waves * execution.multiprocessor_count, tasks));
    kernel<<<workers, threads, bytes, execution.stream>>>(a);
}

// Keep the original 262k register footprint for the default path; only the opt-in >262k ceiling
// pays the larger per-thread candidate array needed by the 1M compile-time bound.
template <int Partition>
void launch_finish(IndexerArguments a, int grid, DeviceExecutionView execution) {
    if (a.columns <= kIndexerLegacyMaxBlocks)
        indexer_finish_kernel<Partition, kIndexerLegacyMaxBlocks>
            <<<grid, 256, 0, execution.stream>>>(a);
    else
        indexer_finish_kernel<Partition, kIndexerMaxBlocks>
            <<<grid, 256, 0, execution.stream>>>(a);
}

template <bool VectorCache, bool Streamed = false, bool Quantized = false, bool Quantized4 = false,
          bool QuantizedFp8 = false>
void launch_score(IndexerArguments a, DeviceExecutionView execution) {
    if (a.width <= 4)
        launch_score_tile<4, VectorCache, Streamed, Quantized, Quantized4, QuantizedFp8>(
            a, execution);
    else if (a.width <= 8)
        launch_score_tile<8, VectorCache, Streamed, Quantized, Quantized4, QuantizedFp8>(
            a, execution);
    else if (a.width <= 16)
        launch_score_tile<16, VectorCache, Streamed, Quantized, Quantized4, QuantizedFp8>(
            a, execution);
    else
        launch_score_tile<32, VectorCache, Streamed, Quantized, Quantized4, QuantizedFp8>(
            a, execution);
}

// NINFER_QSA_SCORE_KTILE=1: key-tile-major indexer score (see indexer_score_ktile_int8_kernel).
// Returns false when the geometry does not fit this prototype so the caller keeps the old kernel.
inline bool launch_score_ktile(IndexerArguments a, DeviceExecutionView execution) {
    if (a.batch != 1 || a.width <= 16) return false;
    const int groups   = (a.width + 31) / 32;
    const int keytiles = a.columns / kIndexerKeyTile;
    const int pairs    = (keytiles + 1) / 2;
    const int sms      = execution.multiprocessor_count;
    int group_span = 0;
    for (int cand = 8; cand >= 1; cand /= 2) {
        if (cand > groups) continue;
        const int ctas = pairs * ((groups + cand - 1) / cand);
        if (ctas >= (sms * 3) / 4) { group_span = cand; break; }
    }
    if (group_span == 0) return false;
    const int gchunks = (groups + group_span - 1) / group_span;
    const auto kernel = indexer_score_ktile_int8_kernel;
    static bool attr_set = false;
    if (!attr_set) {
        const auto status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        CUDA_CHECK(status);
        attr_set = true;
    }
    kernel<<<pairs * gchunks, 256, 65536, execution.stream>>>(a, gchunks, group_span);
    return true;
}
} // namespace

void launch_indexer(const Tensor& query, const QsaIndexCacheView& cache, const QsaBatchView& batch,
                    IndexerPlan plan, const IndexerWorkspace& scratch, QsaBlockSelection& out,
                    DeviceExecutionView execution) {
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    IndexerArguments a{static_cast<const __nv_bfloat16*>(query.data),
                       static_cast<const __nv_bfloat16*>(cache.keys.data),
                       i32(batch.positions),
                       i32(batch.valid_columns),
                       i32(batch.table_rows),
                       i32(cache.block_tables),
                       cache.keys.nb[1] / 2,
                       cache.keys.nb[3] / 2,
                       cache.block_tables.nb[1] / 4,
                       static_cast<float*>(scratch.scores.data),
                       static_cast<std::uint64_t*>(scratch.candidates.data),
                       static_cast<std::int32_t*>(out.block_ids.data),
                       static_cast<std::int32_t*>(out.block_counts.data),
                       query.ne[2],
                       query.ne[3],
                       0,
                       plan.window_tokens,
                       plan.columns,
                       plan.partitions,
                       plan.selected};
    const bool vector_cache = reinterpret_cast<std::uintptr_t>(cache.keys.data) % 16 == 0 &&
                              cache.keys.nb[1] % 16 == 0 && cache.keys.nb[3] % 16 == 0;
    for (std::int64_t begin = 0; begin < a.tokens; begin += plan.window_tokens) {
        a.begin                  = int(begin);
        a.width                  = std::min(plan.window_tokens, a.tokens - a.begin);
        const int waves          = a.width > 32 ? 4 : 2;
        const int select_workers = std::max(
            1, std::min(waves * execution.multiprocessor_count, a.width * a.batch * a.partitions));
        // Every capture has the same three stages per window, including all-select and inert
        // replays. Actual per-row context affects only Device work maps and masked reads.
        if (vector_cache)
            launch_score<true>(a, execution);
        else
            launch_score<false>(a, execution);
        indexer_partition_kernel<kIndexerPartition>
            <<<select_workers, 256, 0, execution.stream>>>(a);
        launch_finish<kIndexerPartition>(a, a.width * a.batch, execution);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_streamed(const Tensor& query, const QsaIndexerStreamCache& cache,
                             const QsaBatchView& batch, IndexerPlan plan,
                             const IndexerWorkspace& scratch, QsaBlockSelection& out,
                             DeviceExecutionView execution) {
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    IndexerArguments a{};
    a.query          = static_cast<const __nv_bfloat16*>(query.data);
    a.keys           = reinterpret_cast<const __nv_bfloat16*>(cache.keys);
    a.positions      = i32(batch.positions);
    a.valid          = i32(batch.valid_columns);
    a.table_rows     = i32(batch.table_rows);
    a.scores         = static_cast<float*>(scratch.scores.data);
    a.candidates     = static_cast<std::uint64_t*>(scratch.candidates.data);
    a.ids            = static_cast<std::int32_t*>(out.block_ids.data);
    a.counts         = static_cast<std::int32_t*>(out.block_counts.data);
    a.tokens         = query.ne[2];
    a.batch          = query.ne[3];
    a.begin          = 0;
    a.width          = plan.window_tokens;
    a.columns        = plan.columns;
    a.partitions     = plan.partitions;
    a.selected       = plan.selected;
    a.blocks_per_row = cache.blocks_per_row;
    a.key_scales     = cache.key_scales;
    a.key_bits       = cache.key_bits;
    a.visible_shift  = cache.visible_shift;
    a.index_max_concurrency = cache.index_max_concurrency;
    a.index_active_lanes = cache.index_active_lanes;
    const bool quantized = cache.key_scales != nullptr;
    // NINFER_QSA_INDEX_TIMING: per-stage device spans of the windowed indexer (diagnostic only;
    // the arm syncs at the end of the call).
    static const bool index_timing = [] {
        const char* value = std::getenv("NINFER_QSA_INDEX_TIMING");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    const int n_windows =
        plan.window_tokens > 0 ? (a.tokens + plan.window_tokens - 1) / plan.window_tokens : 0;
    std::vector<cudaEvent_t> tev;
    if (index_timing && n_windows > 0) {
        tev.resize(static_cast<std::size_t>(n_windows) * 4, nullptr);
        for (auto& event : tev) (void)cudaEventCreate(&event);
    }
    int window_index = 0;
    // Public validation requires a 16-byte-aligned Device pointer and the direct layout has a
    // 256-byte block stride, so every key row is a valid 16-byte cp.async source.
    for (std::int64_t begin = 0; begin < a.tokens; begin += plan.window_tokens) {
        a.begin                  = int(begin);
        a.width                  = std::min(plan.window_tokens, a.tokens - a.begin);
        const int waves          = a.width > 32 ? 4 : 2;
        const int select_workers = std::max(
            1, std::min(waves * execution.multiprocessor_count, a.width * a.batch * a.partitions));
        if (index_timing) (void)cudaEventRecord(tev[window_index * 4 + 0], execution.stream);
        static const bool score_ktile = [] {
            const char* value = std::getenv("NINFER_QSA_SCORE_KTILE");
            return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
        }();
        if (quantized && cache.key_bits == 4)
            launch_score<true, true, true, true, false>(a, execution);
        else if (quantized && cache.key_bits == 1)
            launch_score<true, true, false, false, true>(a, execution);
        else if (quantized && score_ktile && launch_score_ktile(a, execution))
            ; // new key-tile-major prototype launched
        else if (quantized)
            launch_score<true, true, true, false, false>(a, execution);
        else
            launch_score<true, true, false, false, false>(a, execution);
        if (index_timing) (void)cudaEventRecord(tev[window_index * 4 + 1], execution.stream);
        indexer_partition_kernel<kIndexerPartition>
            <<<select_workers, 256, 0, execution.stream>>>(a);
        if (index_timing) (void)cudaEventRecord(tev[window_index * 4 + 2], execution.stream);
        launch_finish<kIndexerPartition>(a, a.width * a.batch, execution);
        if (index_timing) (void)cudaEventRecord(tev[window_index * 4 + 3], execution.stream);
        ++window_index;
    }
    if (index_timing && !tev.empty()) {
        (void)cudaStreamSynchronize(execution.stream);
        double stage_ms[3] = {0.0, 0.0, 0.0};
        for (int w = 0; w < n_windows; ++w)
            for (int stage = 0; stage < 3; ++stage) {
                float ms = 0.0F;
                if (cudaEventElapsedTime(&ms, tev[w * 4 + stage], tev[w * 4 + stage + 1]) ==
                    cudaSuccess)
                    stage_ms[stage] += static_cast<double>(ms);
            }
        std::fprintf(stderr,
                     "[qsa-idx-t] tokens=%d batch=%d window=%d windows=%d quantized=%d key_bits=%d "
                     "score=%.2f partition=%.2f finish=%.2f ms\n",
                     a.tokens, a.batch, plan.window_tokens, n_windows, quantized ? 1 : 0,
                     a.key_bits, stage_ms[0], stage_ms[1], stage_ms[2]);
        std::fflush(stderr);
        for (auto event : tev) (void)cudaEventDestroy(event);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_refine(const Tensor& query, const QsaIndexerStreamCache& cache,
                           const QsaBatchView& batch, int selected, QsaBlockSelection& out,
                           DeviceExecutionView execution) {
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    IndexerRefineArguments a{};
    a.query          = static_cast<const __nv_bfloat16*>(query.data);
    a.keys           = cache.keys;
    a.key_scales     = cache.key_scales;
    a.positions      = i32(batch.positions);
    a.valid          = i32(batch.valid_columns);
    a.table_rows     = i32(batch.table_rows);
    a.coarse_ids     = static_cast<const std::int32_t*>(out.block_ids.data);
    a.out_ids        = static_cast<std::int32_t*>(out.block_ids.data);
    a.counts         = static_cast<std::int32_t*>(out.block_counts.data);
    a.tokens         = query.ne[2];
    a.batch          = query.ne[3];
    a.selected       = selected;
    a.blocks_per_row = cache.blocks_per_row;
    a.index_max_concurrency = cache.index_max_concurrency;
    a.index_active_lanes = cache.index_active_lanes;
    const int columns = a.tokens * a.batch;
    indexer_refine_kernel<256><<<columns, 256, 0, execution.stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_refine_split(const Tensor& query, const QsaIndexerStreamCache& cache,
                                 const QsaBatchView& batch, int selected, QsaBlockSelection& out,
                                 float* scores, int split, DeviceExecutionView execution) {
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    IndexerRefineArguments a{};
    a.query          = static_cast<const __nv_bfloat16*>(query.data);
    a.keys           = cache.keys;
    a.key_scales     = cache.key_scales;
    a.positions      = i32(batch.positions);
    a.valid          = i32(batch.valid_columns);
    a.table_rows     = i32(batch.table_rows);
    a.coarse_ids     = static_cast<const std::int32_t*>(out.block_ids.data);
    a.out_ids        = static_cast<std::int32_t*>(out.block_ids.data);
    a.counts         = static_cast<std::int32_t*>(out.block_counts.data);
    a.tokens         = query.ne[2];
    a.batch          = query.ne[3];
    a.selected       = selected;
    a.blocks_per_row = cache.blocks_per_row;
    a.index_max_concurrency = cache.index_max_concurrency;
    a.index_active_lanes = cache.index_active_lanes;
    const int columns = a.tokens * a.batch;
    static const bool refine_timing = [] {
        const char* value = std::getenv("NINFER_QSA_INDEX_TIMING");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (refine_timing) {
        (void)cudaEventCreate(&e0);
        (void)cudaEventCreate(&e1);
        (void)cudaEventCreate(&e2);
        (void)cudaEventRecord(e0, execution.stream);
    }
    // NINFER_QSA_REFINE_FAST=1: decode each candidate key row once for all four query heads.
    // Bit-exact (same per-head arithmetic and order); default keeps the original kernel.
    static const bool refine_fast = [] {
        const char* value = std::getenv("NINFER_QSA_REFINE_FAST");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    if (refine_fast)
        indexer_refine_split_score_kernel<256, true>
            <<<dim3(columns, static_cast<unsigned>(split)), 256, 0, execution.stream>>>(a,
                                                                                       scores);
    else
        indexer_refine_split_score_kernel<256>
            <<<dim3(columns, static_cast<unsigned>(split)), 256, 0, execution.stream>>>(a,
                                                                                       scores);
    if (refine_timing) (void)cudaEventRecord(e1, execution.stream);
    indexer_refine_split_select_kernel<256>
        <<<columns, 256, 0, execution.stream>>>(a, scores);
    if (refine_timing) {
        (void)cudaEventRecord(e2, execution.stream);
        (void)cudaStreamSynchronize(execution.stream);
        float score_ms = 0.0F, select_ms = 0.0F;
        (void)cudaEventElapsedTime(&score_ms, e0, e1);
        (void)cudaEventElapsedTime(&select_ms, e1, e2);
        std::fprintf(stderr,
                     "[qsa-refine-t] columns=%d selected=%d split=%d score=%.2f select=%.2f ms\n",
                     columns, selected, split, static_cast<double>(score_ms),
                     static_cast<double>(select_ms));
        std::fflush(stderr);
        (void)cudaEventDestroy(e0);
        (void)cudaEventDestroy(e1);
        (void)cudaEventDestroy(e2);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::qsa
