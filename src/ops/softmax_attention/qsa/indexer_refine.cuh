#pragma once

#include "ops/softmax_attention/qsa/indexer_select.cuh"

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
};

template <int Threads>
__global__ __launch_bounds__(256) void indexer_refine_kernel(
    const __grid_constant__ IndexerRefineArguments a) {
    static_assert(Threads == 256);
    constexpr int Warps = Threads / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int column = blockIdx.x;
    const int b = column / a.tokens, t = column % a.tokens;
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
    __shared__ int candidate_count;
    __shared__ IndexerRadixStorage radix;
    if (tid == 0) candidate_count = 0;
    __syncthreads();
    const auto* coarse = a.coarse_ids + std::int64_t(column) * a.selected;
    for (int i = tid; i < coarse_count; i += Threads) {
        const int superblock = coarse[i];
        for (int child = 0; child < 4; ++child) {
            const int leaf = superblock * 4 + child;
            if (leaf >= leaf_visible) continue;
            const int at = atomicAdd(&candidate_count, 1);
            if (at < kRefineMaxCandidates) candidates[at] = leaf;
        }
    }
    __syncthreads();
    const int count = candidate_count;
    const __nv_bfloat16* q = a.query + std::int64_t(column) * 512;
    for (int index = warp; index < count; index += Warps) {
        const int leaf = candidates[index];
        const std::int64_t block =
            std::int64_t(a.table_rows[b]) * a.blocks_per_row + leaf;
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
} // namespace ninfer::ops::detail::qsa
