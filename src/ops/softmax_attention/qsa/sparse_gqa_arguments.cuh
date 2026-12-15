#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::qsa {

struct SparseGqaPage {
    const std::uint8_t* data;
    std::int64_t row, head, page; // Byte strides for both data and scale planes.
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
