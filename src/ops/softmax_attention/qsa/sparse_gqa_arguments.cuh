#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::qsa {

struct SparseGqaPage {
    const std::uint8_t* data = nullptr;
    std::int64_t row = 0, head = 0, page = 0; // Byte strides for both data and scale planes.
};

struct SparseGqaWork {
    int count, complete, size, tiles, splits;
};

struct SparseGqaArguments {
    const __nv_bfloat16 *query, *gate;
    __nv_bfloat16* out;
    SparseGqaPage key, value, key_scale, value_scale;
    const int *positions, *valid, *table_rows, *tables, *ids, *counts;
    std::int64_t table_stride;
    float *numerator, *maximum, *sum;
    int tokens, batch, splits, key_rows;
    std::int64_t begin;
    // Head geometry is (24,2) or (12,1): twelve query heads share one KV head.
    int query_heads, kv_heads;
    int selected;  // blocks kept per query; also the row stride of `ids`
    // Streamed QSA fork only: per-layer residency map from a collision-free logical block id
    // (table_row * stream_block_stride + g) to a device slot. The plane strides then describe one
    // 4-token slot block and `row` is zero at the block base; sparse_gqa_stage adds the token row
    // inside that block. Null on the original 64-token paged route.
    const int* stream_slots = nullptr;
    std::int64_t stream_block_stride = 0;
    // Same plane strides as key/value/key_scale/value_scale, but pointing at the authoritative
    // host block pool. Used only by the Streamed fork when a block's slot is -1 (host fallback).
    SparseGqaPage host_key, host_value, host_key_scale, host_value_scale;
    // Diagnostic (NINFER_QSA_FALLBACK_PROBE): counts streamed-fork block addresses that took the
    // slot < 0 host fallback instead of a resident device slot. Null in normal runs.
    unsigned long long* debug_fallback_reads = nullptr;
    // NINFER_QSA_SAFE_HOST_FALLBACK: pinned-window slot map for the slot<0 host fallback, indexed
    // by the collision-free logical block id. Null keeps the legacy block-id-as-window-offset
    // addressing. The mapped -1 entry (block not pinned) is clamped to window slot 0.
    const int* stream_host_slots = nullptr;

    __device__ int heads_per_kv() const { return query_heads / kv_heads; }

    __device__ SparseGqaWork work(std::int64_t query_id) const {
        const int b = int(query_id / tokens), t = int(query_id % tokens);
        if (t >= valid[b]) return {};
        const int p = positions[query_id], c = counts[query_id];
        const int n     = c * 4 + (p + 1) % 4;
        const int tiles = (n + key_rows - 1) / key_rows;
        return {c, (p + 1) / 4, n, tiles, min(tiles, splits)};
    }

    __device__ std::int64_t partial_row(std::int64_t q, int split, int h) const {
        return ((std::int64_t(split) * batch * tokens + q) * query_heads + h);
    }
};
} // namespace ninfer::ops::detail::qsa
