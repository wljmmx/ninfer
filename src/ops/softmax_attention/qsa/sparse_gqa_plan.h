#pragma once

#include "core/layout.h"
#include "ninfer/ops/qsa.h"

#include <algorithm>
#include <cstdlib>

namespace ninfer::ops::detail::qsa {

inline constexpr int kSparseGqaDirectQueries = 256;
enum class SparseGqaInstance { Mma, Simt, FullPrefix };

struct SparseGqaPlan {
    int key_rows, splits;
    SparseGqaInstance instance;
    bool partial;
};

// One KV group carries half the CTA work of a two-group query, so a single-group geometry needs
// twice the query count to reach the same occupancy before direct output is worthwhile.
inline int sparse_gqa_direct_queries(int kv_heads) {
    return kSparseGqaDirectQueries * (kv_heads == 1 ? 2 : 1);
}

inline SparseGqaPlan sparse_gqa_plan(int tokens, int batch, int kv_heads,
                                     QsaSparseGqaExecutionEnvelope envelope, int sms) {
    const auto queries = std::int64_t(tokens) * batch;
    // The capacity is a promise; visible_tokens is what this pass actually reads. The dense
    // full-prefix kernel is safe whenever the indexer's budget (2048 keys) covers the prefix, and
    // the all_select kernel re-checks completion per four-query group anyway.
    const auto visible = envelope.visible_tokens == 0
                             ? envelope.max_visible_tokens
                             : std::min(envelope.max_visible_tokens, envelope.visible_tokens);
    // A sparse prefill query's selected support is walked by one CTA today, and the resulting chain
    // is the chunk-2 cost the dense reference arm exposed. Splitting the support over two CTAs (and
    // merging their online-softmax partials) measured +10% on the 4K prompt against that chain and
    // leaves the short-context gates intact: the standard PPL window never reaches the sparse path,
    // and the long-context PPL over the 4K text reads 22.264098 both ways. The merge order does move
    // below the printed precision, so NINFER_QSA_PREFILL_SPLITS=N overrides it (1 disables).
    static const int prefill_splits = [] {
        const char* value = std::getenv("NINFER_QSA_PREFILL_SPLITS");
        if (value == nullptr || *value == '\0') { return 1; }
        const long parsed = std::strtol(value, nullptr, 10);
        return parsed > 0 ? static_cast<int>(parsed) : 1;
    }();
    if (queries >= sparse_gqa_direct_queries(kv_heads)) {
        if (visible <= 2051) {
            return SparseGqaPlan{64, 1, SparseGqaInstance::FullPrefix, false};
        }
        if (prefill_splits > 1) {
            const int tiles = std::max(1, (int(std::min(visible, 2051u)) + 31) / 32);
            return {32, std::max(1, std::min(prefill_splits, tiles)), SparseGqaInstance::Mma, true};
        }
        return SparseGqaPlan{32, 1, SparseGqaInstance::Mma, false};
    }
    // Budget parallel partitions independently of history. The envelope only bounds the
    // selected support and admits a short-context arithmetic schedule.
    const auto target =
        std::max<std::int64_t>(1, (std::int64_t(sms) * 3 / (2 * kv_heads) + queries - 1) / queries);
    int splits = 1;
    while (splits < target && splits < 32) splits *= 2;
    const bool simt = visible <= 64;
    if (simt) splits = std::max(1, splits / 12);
    const int tiles = std::max(1, (int(std::min(visible, 2051u)) + 31) / 32);
    // NINFER_QSA_DECODE_SPLITS forces the split count of the short (decode) path. The split count
    // changes the online-softmax merge order, so this is a numeric-contract arm (allowed since the
    // 2026-12-11 decision), used to measure how much parallelism the 1-query geometry is missing.
    static const int split_override = [] {
        const char* v = std::getenv("NINFER_QSA_DECODE_SPLITS");
        if (v == nullptr || *v == '\0') { return 0; }
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    if (split_override > 0) {
        return {32, std::max(1, std::min(split_override, tiles)),
                simt ? SparseGqaInstance::Simt : SparseGqaInstance::Mma, true};
    }
    return {32, std::min(splits, tiles), simt ? SparseGqaInstance::Simt : SparseGqaInstance::Mma,
            true};
}

struct SparseGqaWorkspace {
    Tensor numerator, maximum, sum;
};

template <class Allocator>
SparseGqaWorkspace allocate_sparse_gqa_workspace(Allocator& allocator, int tokens, int batch,
                                                 int query_heads, SparseGqaPlan plan) {
    if (!plan.partial) return {};
    return {allocator.alloc(DType::FP32, {256, query_heads, tokens, batch * plan.splits}, 256),
            allocator.alloc(DType::FP32, {query_heads, tokens, batch * plan.splits}, 256),
            allocator.alloc(DType::FP32, {query_heads, tokens, batch * plan.splits}, 256)};
}

void launch_sparse_gqa(const Tensor& query, const Tensor& gate, const PagedKVBatchLayerView& cache,
                       const QsaBatchView& batch, const QsaBlockSelection& selected,
                       SparseGqaPlan plan, const SparseGqaWorkspace& scratch, Tensor& out,
                       DeviceExecutionView execution);

} // namespace ninfer::ops::detail::qsa
