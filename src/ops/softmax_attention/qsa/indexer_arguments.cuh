#pragma once

#include "ops/softmax_attention/qsa/indexer_plan.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::qsa {

struct IndexerArguments {
    const __nv_bfloat16 *query, *keys;
    const std::int32_t *positions, *valid, *table_rows, *tables;
    std::int64_t key_row_stride, key_page_stride, table_stride;
    float* scores;
    std::uint64_t* candidates;
    std::int32_t *ids, *counts;
    int tokens, batch, begin, width, columns, partitions, selected;
    // Streamed index cache only: number of 4-token key blocks in one table row. The legacy paged
    // route resolves its physical page through `tables` and leaves this field unused.
    std::int64_t blocks_per_row = 0;
    // Streamed int8 index-key mode only (non-null): one float dequant scale per 4-token block;
    // `keys` is then a byte plane of 128 signed values per block instead of 128 BF16 values.
    const float* key_scales = nullptr;
    // Quantized key format used with key_scales: 8 (int8), 4 (packed int4), or 1 (float8 E4M3).
    int key_bits = 8;
    // 0 = leaf blocks (4 tokens); 2 = superblocks (ceil(leaf blocks / 4)) used by the coarse pass.
    int visible_shift = 0;

    __device__ std::int64_t column(int slot) const {
        return begin + slot % width + std::int64_t(slot / width) * tokens;
    }

    __device__ int visible(int slot) const {
        const int t = begin + slot % width, b = slot / width;
        if (t >= valid[b]) return 0;
        int blocks = (positions[t + std::int64_t(b) * tokens] + 1) / 4;
        if (visible_shift > 0) {
            const int round = (1 << visible_shift) - 1;
            blocks           = (blocks + round) >> visible_shift;
        }
        return blocks;
    }

    __device__ const __nv_bfloat16* key(int b, int g) const {
        const int page = tables[g / 16 + std::int64_t(table_rows[b]) * table_stride];
        return keys + (g % 16) * key_row_stride + std::int64_t(page) * key_page_stride;
    }

    // One block is a feature-contiguous BF16 row of 128 values. Streamed keys have no page table:
    // table rows are independent address spaces and block g is already the 4-token block ordinal.
    template <bool Streamed>
    __device__ const __nv_bfloat16* key_at(int b, int g) const {
        if constexpr (Streamed) {
            const std::int64_t block =
                std::int64_t(table_rows[b]) * blocks_per_row + std::int64_t(g);
            return keys + block * 128;
        } else {
            return key(b, g);
        }
    }
};

struct IndexerJobs {
    int visible[kIndexerWindowQueries];
    int prefix[kIndexerWindowQueries + 1];
    int groups;

    __device__ int tile_visible(const IndexerArguments& a, int b, int first, int tile) const {
        // Live queries are a prefix with consecutive positions, so its last query has the
        // largest causal history. No position from an inert suffix is inspected.
        const int end = min(min(a.width, a.valid[b] - a.begin), first + tile);
        return end > first ? visible[b * a.width + end - 1] : 0;
    }

    // A query tile never crosses batch rows. Every CTA rebuilds this small immutable map,
    // so actual context lengths distribute work without a Host read or a global queue.
    template <int QueryTile, int KeyTile>
    __device__ bool build(const IndexerArguments& a) {
        const int tid    = threadIdx.x;
        const int length = tid < a.width * a.batch ? a.visible(tid) : 0;
        if (tid < a.width * a.batch) visible[tid] = length;
        if (!__syncthreads_or(length > a.selected)) return false;
        if (tid < 32) {
            const int per_row = (a.width + QueryTile - 1) / QueryTile;
            const int count   = per_row * a.batch;
            int carry         = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int g = tid + half * 32;
                const int n =
                    g < count ? tile_visible(a, g / per_row, (g % per_row) * QueryTile, QueryTile)
                              : 0;
                int sum = n > a.selected ? (n + KeyTile - 1) / KeyTile : 0;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const int previous = __shfl_up_sync(0xffffffffu, sum, offset);
                    if (tid >= offset) sum += previous;
                }
                prefix[g + 1] = carry + sum;
                carry += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) {
                groups    = count;
                prefix[0] = 0;
            }
        }
        __syncthreads();
        return true;
    }

    __device__ int group_for(int job) const {
        int lo = 0, hi = groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (prefix[mid] <= job)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }
};
} // namespace ninfer::ops::detail::qsa
