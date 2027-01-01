#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/linear_topk/linear_topk_lse.cuh"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cub/warp/warp_merge_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {

using LinearTopKPairSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

template <int Capacity, int Warps>
struct GroupedKSplitTopKStorage {
    std::uint64_t top_keys[Capacity][kLinearTopK];
    // T16 task-79: running per-column (max, sumexp) over this producer group's rows.
    float lse_max[Capacity];
    float lse_sum[Capacity];
    typename LinearTopKPairSort::TempStorage sort[Warps];
};

template <int Capacity, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_initialize(GroupedKSplitTopKStorage<Capacity, Warps>& storage) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int p = tid; p < Capacity * kLinearTopK; p += blockDim.x) {
        storage.top_keys[p / kLinearTopK][p % kLinearTopK] = 0;
    }
    for (int p = tid; p < Capacity; p += blockDim.x) {
        storage.lse_max[p] = -CUDART_INF_F;
        storage.lse_sum[p] = 0.0f;
    }
    __syncthreads();
}

template <int Capacity, int TileColumns, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_consume(const float* scores,
                            GroupedKSplitTopKStorage<Capacity, Warps>& storage,
                            std::int32_t row_begin, std::int32_t valid_rows, int columns,
                            bool with_lse) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int column = warp; column < columns; column += Warps) {
        std::uint64_t key[1] = {0};
        if (lane < kLinearTopK) {
            const int row = row_begin + lane;
            if (row < valid_rows) {
                key[0] = score_id_order_key(scores[lane * TileColumns + column], row);
            }
        } else {
            key[0] = storage.top_keys[column][lane - kLinearTopK];
        }
        LinearTopKPairSort(storage.sort[warp]).Sort(key, ScoreIdOrderGreater{});
        if (lane < kLinearTopK) { storage.top_keys[column][lane] = key[0]; }
        if (with_lse) {
            const int row = row_begin + lane;
            const float v = (lane < kLinearTopK && row < valid_rows)
                                ? scores[lane * TileColumns + column]
                                : -CUDART_INF_F;
            float cm = 0.0f;
            float cs = 0.0f;
            linear_topk_lse_warp_rows1(v, cm, cs);
            if (lane == 0) { linear_topk_lse_online(storage.lse_max[column], storage.lse_sum[column], cm, cs); }
        }
    }
    __syncthreads();
}

template <int Capacity, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_publish(const GroupedKSplitTopKStorage<Capacity, Warps>& storage,
                            std::uint64_t* partial_keys, std::int32_t producer_groups, int columns,
                            float* partial_max, float* partial_sum) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int group = static_cast<int>(blockIdx.x);
    for (int p = tid; p < columns * kLinearTopK; p += blockDim.x) {
        const int column = p / kLinearTopK;
        const int rank   = p - column * kLinearTopK;
        const std::int64_t destination =
            (static_cast<std::int64_t>(column) * producer_groups + group) * kLinearTopK + rank;
        partial_keys[destination] = storage.top_keys[column][rank];
    }
    if (partial_max != nullptr) {
        const int group = static_cast<int>(blockIdx.x);
        for (int column = tid; column < columns; column += blockDim.x) {
            const std::int64_t destination =
                static_cast<std::int64_t>(column) * producer_groups + group;
            partial_max[destination] = storage.lse_max[column];
            partial_sum[destination] = storage.lse_sum[column];
        }
    }
}

} // namespace ninfer::ops::detail
