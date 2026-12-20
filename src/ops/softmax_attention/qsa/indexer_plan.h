#pragma once

#include "core/layout.h"
#include "ninfer/ops/qsa.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace ninfer::ops::detail::qsa {

inline constexpr int kIndexerLegacyVisibleTokens = 262144;
inline constexpr int kIndexerLegacyMaxBlocks     = kIndexerLegacyVisibleTokens / 4;
inline constexpr int kIndexerMaxVisibleTokens = static_cast<int>(kQsaMaxVisibleTokens);
inline constexpr int kIndexerMaxBlocks        = kIndexerMaxVisibleTokens / 4;
// Maximum query rows one indexer window may cover. The arrays in IndexerJobs are sized from this;
// the effective window is selected by indexer_window_queries() below (default 64 for the historical
// schedule, NINFER_QSA_INDEX_WINDOW up to this cap for larger launches).
inline constexpr int kIndexerWindowQueries    = 256;
inline constexpr int kIndexerPartition        = 4096;
// The selection kernel keeps one candidate per partition in a fixed per-thread array, so the
// selected count has a compile-time bound. The count actually used is `IndexerPlan::selected`,
// which the caller derives from the model's indexer budget and block size; a request above this
// bound is rejected in `qsa_indexer` instead of being silently truncated.
inline constexpr int kIndexerSelectedMax      = 512;
inline constexpr int kIndexerKeyTile          = 64;

// NINFER_QSA_INDEX_WINDOW: query rows per indexer window (default 64). A window only schedules
// independent per-query work: raising it cuts the number of score/partition/finish launches and
// gives each launch more CTAs. Per-query scores and top-k keys are unchanged.
inline int indexer_window_queries() {
    static const int value = [] {
        const char* text = std::getenv("NINFER_QSA_INDEX_WINDOW");
        if (text == nullptr || *text == '\0') return 64;
        char* end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        if (end == text || *end != '\0' || parsed < 1 || parsed > kIndexerWindowQueries) {
            std::fprintf(stderr,
                         "[qsa] NINFER_QSA_INDEX_WINDOW=%s outside [1,%d]; using 64\n", text,
                         kIndexerWindowQueries);
            return 64;
        }
        return static_cast<int>(parsed);
    }();
    return value;
}

struct IndexerPlan {
    int window_tokens, columns, partitions, selected;
};

inline IndexerPlan indexer_plan(int tokens, int batch, std::uint32_t visible_tokens,
                               int selected) {
    const int blocks = visible_tokens / 4;
    return {std::min(tokens, std::max(1, indexer_window_queries() / batch)),
            (blocks + kIndexerKeyTile - 1) / kIndexerKeyTile * kIndexerKeyTile,
            (blocks + kIndexerPartition - 1) / kIndexerPartition, selected};
}

struct IndexerWorkspace {
    Tensor scores, candidates;
};

template <class Allocator>
IndexerWorkspace allocate_indexer_workspace(Allocator& allocator, IndexerPlan plan, int batch) {
    IndexerWorkspace out;
    if (plan.columns <= plan.selected) return out;
    const int rows = plan.window_tokens * batch;
    out.scores     = allocator.alloc(DType::FP32, {plan.columns, rows}, 256);
    out.candidates = allocator.alloc(DType::I64, {plan.selected, plan.partitions, rows}, 256);
    return out;
}

void launch_indexer(const Tensor& query, const QsaIndexCacheView& cache, const QsaBatchView& batch,
                    IndexerPlan plan, const IndexerWorkspace& scratch, QsaBlockSelection& out,
                    DeviceExecutionView execution);

} // namespace ninfer::ops::detail::qsa
