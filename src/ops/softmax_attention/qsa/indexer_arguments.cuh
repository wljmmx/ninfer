#pragma once

#include "ops/softmax_attention/qsa/indexer_plan.h"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"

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
    // R4b: compact active-row mapping for the streamed leaf/coarse index planes (0 = identity).
    int index_max_concurrency = 0;
    int index_active_lanes = 0;

    // Physical index row base (block ordinal 0) for a logical table row. Hoist this out of the
    // per-key loops: the compact row map is constant for the whole job/column.
    __device__ std::int64_t index_row_base(int table_row) const {
        return qsa_index_block_id(table_row, 0, blocks_per_row, index_max_concurrency,
                                  index_active_lanes);
    }

    // Physical index block for a logical table row and block ordinal g. Used by every streamed
    // score/refine address; paged `key()` keeps its table lookup untouched.
    __device__ std::int64_t index_block(int table_row, std::int64_t g) const {
        return index_row_base(table_row) + g;
    }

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
            const std::int64_t block = index_block(table_rows[b], g);
            return keys + block * 128;
        } else {
            return key(b, g);
        }
    }
};

template <int MaxQueries>
struct IndexerJobsT {
    int visible[MaxQueries];
    int prefix[MaxQueries + 1];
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
        // More query rows than threads is possible for a wide window, so both the fill and the
        // early-out scan stride over the whole window.
        bool any = false;
        for (int i = tid; i < a.width * a.batch; i += blockDim.x) {
            const int length = a.visible(i);
            visible[i] = length;
            any = any || length > a.selected;
        }
        if (!__syncthreads_or(any)) return false;
        if (tid < 32) {
            const int per_row = (a.width + QueryTile - 1) / QueryTile;
            const int count   = per_row * a.batch;
            int carry         = 0;
#pragma unroll
            for (int half = 0; half < (MaxQueries + 31) / 32; ++half) {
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

// Score kernel's job map: only the per-tile job prefix is needed, and the per-query visibility is
// read from the (tiny, L1-resident) positions vector instead of being cached in shared memory.
// Keeping this struct small preserves the 2-CTA/SM shared-memory residency of the 48 KB score
// kernel when the window grows past 64 query rows (a group is one QueryTile x batch slice; with
// the window capped at kIndexerWindowQueries this count stays <= 14 for batch <= 8).
struct IndexerScoreJobs {
    static constexpr int kMaxGroups = 32;
    int prefix[kMaxGroups + 1];
    int groups;

    __device__ int tile_visible(const IndexerArguments& a, int b, int first, int tile) const {
        const int end = min(min(a.width, a.valid[b] - a.begin), first + tile);
        return end > first ? a.visible(b * a.width + end - 1) : 0;
    }

    template <int QueryTile, int KeyTile>
    __device__ bool build(const IndexerArguments& a) {
        const int tid    = threadIdx.x;
        bool any = false;
        for (int i = tid; i < a.width * a.batch; i += blockDim.x)
            any = any || a.visible(i) > a.selected;
        if (!__syncthreads_or(any)) return false;
        if (tid < 32) {
            const int per_row = (a.width + QueryTile - 1) / QueryTile;
            const int count   = per_row * a.batch;
            const int n =
                tid < count ? tile_visible(a, tid / per_row, (tid % per_row) * QueryTile, QueryTile)
                            : 0;
            int sum = n > a.selected ? (n + KeyTile - 1) / KeyTile : 0;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const int previous = __shfl_up_sync(0xffffffffu, sum, offset);
                if (tid >= offset) sum += previous;
            }
            prefix[tid + 1] = sum;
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
