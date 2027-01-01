#pragma once

#include "ops/softmax_attention/qsa/indexer_select.cuh"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::qsa {

// Leaf refinement for the two-level index. The coarse pass left at most kIndexerSelectedMax
// superblock ids per query in out.block_ids. Each superblock expands to four leaf blocks, so at
// most 2048 candidates are scored with the original int8 leaf keys; the exact ReLU score picks the
// final leaf ids.
inline constexpr int kRefineMaxCandidates = 4 * kIndexerSelectedMax;
inline constexpr int kRefineItems         = kRefineMaxCandidates / 256;

struct IndexerRefineArguments {
    const __nv_bfloat16* query;
    const std::uint8_t* keys;
    const float* key_scales;
    const std::int32_t *positions, *valid, *table_rows;
    const std::int32_t* coarse_ids;
    std::int32_t* out_ids;
    std::int32_t* counts;
    int tokens, batch, selected;
    std::int64_t blocks_per_row;
    // R4b: compact active-row mapping for the leaf index plane (0 = identity/full rows).
    int index_max_concurrency = 0;
    int index_active_lanes = 0;

    __device__ std::int64_t index_row_base(int table_row) const {
        return qsa_index_block_id(table_row, 0, blocks_per_row, index_max_concurrency,
                                  index_active_lanes);
    }

    __device__ std::int64_t index_block(int table_row, int leaf) const {
        return index_row_base(table_row) + leaf;
    }
};

template <int Threads>
__global__ __launch_bounds__(256) void indexer_refine_kernel(
    const __grid_constant__ IndexerRefineArguments a) {
    static_assert(Threads == 256);
    constexpr int Warps = Threads / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int column = blockIdx.x;
    const int b = column / a.tokens, t = column % a.tokens;
    const std::int64_t index_row_base = a.index_row_base(a.table_rows[b]);
    auto* out = a.out_ids + std::int64_t(column) * a.selected;
    const int leaf_visible =
        t < a.valid[b] ? (a.positions[column] + 1) / 4 : 0;
    const int coarse_count = a.counts[column];
    __syncthreads();
    if (leaf_visible <= a.selected) {
        for (int i = tid; i < leaf_visible; i += Threads) out[i] = i;
        if (tid == 0) a.counts[column] = leaf_visible;
        return;
    }
    __shared__ int candidates[kRefineMaxCandidates];
    __shared__ float scores[kRefineMaxCandidates];
    __shared__ IndexerRadixStorage radix;
    const auto* coarse = a.coarse_ids + std::int64_t(column) * a.selected;
    // Deterministic candidate order: i = coarse rank * 4 + child. Leaves past the visible prefix
    // keep INT_MAX and get a zero selection key, so they can never outrank a real candidate.
    const int count = coarse_count * 4;
    for (int i = tid; i < count; i += Threads) {
        const int leaf = coarse[i >> 2] * 4 + (i & 3);
        candidates[i] = leaf < leaf_visible ? leaf : INT_MAX;
    }
    __syncthreads();
    const __nv_bfloat16* q = a.query + std::int64_t(column) * 512;
    for (int index = warp; index < count; index += Warps) {
        const int leaf = candidates[index];
        if (leaf == INT_MAX) {
            if (lane == 0) scores[index] = 0.0F;
            continue;
        }
        const std::int64_t block = index_row_base + leaf;
        const float scale = a.key_scales[block];
        const std::int8_t* key =
            reinterpret_cast<const std::int8_t*>(a.keys) + block * 128;
        float score = 0.0F;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane * 4 + j;
                // Match indexer_score's tile load: the dequantized key is rounded to BF16 before
                // the dot product, then both operands are multiplied exactly in FP32 accumulate.
                const float kv = __bfloat162float(
                    __float2bfloat16_rn(static_cast<float>(key[d]) * scale));
                dot += __bfloat162float(q[h * 128 + d]) * kv;
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            score += fmaxf(dot, 0.0F);
        }
        if (lane == 0) scores[index] = score;
    }
    __syncthreads();
    std::uint64_t keys[kRefineItems];
#pragma unroll
    for (int j = 0; j < kRefineItems; ++j) {
        const int i = j * 256 + tid;
        keys[j] = i < count ? score_id_order_key(scores[i], candidates[i]) : 0;
    }
    indexer_select_topk<kRefineItems>(keys, count, a.selected, radix, IndexerStoreIds{out});
    if (tid == 0) a.counts[column] = min(leaf_visible, a.selected);
}

// NINFER_QSA_REFINE_SPLIT: the single-CTA form leaves one block scoring all candidates on one
// SM. `Split` blocks per query column score disjoint candidate ranges into a global score buffer
// and a second 256-thread block per column runs the exact same top-k over them. The per-candidate
// arithmetic is the original scalar sequence (the same score bits the single-CTA kernel writes),
// only which CTA computes them changes.
template <int Threads, bool HoistKey = false>
__global__ __launch_bounds__(256) void indexer_refine_split_score_kernel(
    const __grid_constant__ IndexerRefineArguments a, float* __restrict__ scores_out) {
    constexpr int Warps = Threads / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int column = blockIdx.x;
    const int b = column / a.tokens, t = column % a.tokens;
    const std::int64_t index_row_base = a.index_row_base(a.table_rows[b]);
    const int leaf_visible = t < a.valid[b] ? (a.positions[column] + 1) / 4 : 0;
    const int coarse_count = a.counts[column];
    const int count = coarse_count * 4;
    float* out = scores_out + std::int64_t(column) * (4 * a.selected);
    __shared__ int candidates[kRefineMaxCandidates];
    const auto* coarse = a.coarse_ids + std::int64_t(column) * a.selected;
    for (int i = tid; i < count; i += Threads) {
        const int leaf = coarse[i >> 2] * 4 + (i & 3);
        candidates[i] = leaf < leaf_visible ? leaf : INT_MAX;
    }
    __syncthreads();
    const int per = (count + gridDim.y - 1) / gridDim.y;
    const int begin = blockIdx.y * per;
    const int end = min(count, begin + per);
    const __nv_bfloat16* q = a.query + std::int64_t(column) * 512;
    for (int index = begin + warp; index < end; index += Warps) {
        const int leaf = candidates[index];
        float score = 0.0F;
        if (leaf != INT_MAX) {
            const std::int64_t block = index_row_base + leaf;
            const float scale = a.key_scales[block];
            const std::int8_t* key =
                reinterpret_cast<const std::int8_t*>(a.keys) + block * 128;
            if constexpr (HoistKey) {
                // The decoded key row is shared by all four query heads. Decoding it once keeps
                // the exact same float sequence for every head (int8 * scale, round to bf16,
                // multiply by the bf16 query, accumulate in lane order).
                float kv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = lane * 4 + j;
                    kv[j] = __bfloat162float(
                        __float2bfloat16_rn(static_cast<float>(key[d]) * scale));
                }
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float dot = 0.0F;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = lane * 4 + j;
                        dot += __bfloat162float(q[h * 128 + d]) * kv[j];
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    score += fmaxf(dot, 0.0F);
                }
            } else {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = lane * 4 + j;
                    const float kv = __bfloat162float(
                        __float2bfloat16_rn(static_cast<float>(key[d]) * scale));
                    dot += __bfloat162float(q[h * 128 + d]) * kv;
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                score += fmaxf(dot, 0.0F);
            }
            }
        }
        if (lane == 0) out[index] = score;
    }
}

template <int Threads>
__global__ __launch_bounds__(256) void indexer_refine_split_select_kernel(
    const __grid_constant__ IndexerRefineArguments a, const float* __restrict__ scores_in) {
    const int tid = threadIdx.x;
    const int column = blockIdx.x;
    const int b = column / a.tokens, t = column % a.tokens;
    auto* out = a.out_ids + std::int64_t(column) * a.selected;
    const int leaf_visible = t < a.valid[b] ? (a.positions[column] + 1) / 4 : 0;
    const int coarse_count = a.counts[column];
    __syncthreads();
    if (leaf_visible <= a.selected) {
        for (int i = tid; i < leaf_visible; i += Threads) out[i] = i;
        if (tid == 0) a.counts[column] = leaf_visible;
        return;
    }
    __shared__ int candidates[kRefineMaxCandidates];
    __shared__ IndexerRadixStorage radix;
    const auto* coarse = a.coarse_ids + std::int64_t(column) * a.selected;
    const int count = coarse_count * 4;
    for (int i = tid; i < count; i += Threads) {
        const int leaf = coarse[i >> 2] * 4 + (i & 3);
        candidates[i] = leaf < leaf_visible ? leaf : INT_MAX;
    }
    __syncthreads();
    const float* scores = scores_in + std::int64_t(column) * (4 * a.selected);
    std::uint64_t keys[kRefineItems];
#pragma unroll
    for (int j = 0; j < kRefineItems; ++j) {
        const int i = j * 256 + tid;
        keys[j] = i < count ? score_id_order_key(scores[i], candidates[i]) : 0;
    }
    indexer_select_topk<kRefineItems>(keys, count, a.selected, radix, IndexerStoreIds{out});
    if (tid == 0) a.counts[column] = min(leaf_visible, a.selected);
}
} // namespace ninfer::ops::detail::qsa
