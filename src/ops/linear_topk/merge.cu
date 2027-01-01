#include "ops/linear_topk/linear_topk_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear_topk/linear_topk_lse.h"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cub/block/block_merge_sort.cuh>

#include <cstdint>
#include <math_constants.h>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

inline constexpr int kMergeThreads        = 256;
inline constexpr int kMergeItemsPerThread = 2;

using MergeSort = cub::BlockMergeSort<std::uint64_t, kMergeThreads, kMergeItemsPerThread>;

__device__ __forceinline__ std::int64_t partial_offset(std::int32_t column, std::int32_t group,
                                                       std::int32_t rank,
                                                       std::int32_t group_stride) {
    return (static_cast<std::int64_t>(column) * group_stride + group) * kLinearTopK + rank;
}

template <bool Finalize>
__global__ __launch_bounds__(kMergeThreads, 2) void linear_topk_merge_kernel(
    const std::uint64_t* __restrict__ input_keys, std::uint64_t* __restrict__ output_keys,
    std::int32_t* __restrict__ group_done, std::int32_t* __restrict__ candidate_ids,
    float* __restrict__ candidate_scores, std::int32_t input_groups, std::int32_t output_groups) {
    const std::int32_t output_group = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t column       = static_cast<std::int32_t>(blockIdx.y);
    const int tid                   = static_cast<int>(threadIdx.x);

    __shared__ typename MergeSort::TempStorage sort_storage;
    __shared__ std::int32_t is_last;
    std::uint64_t keys[kMergeItemsPerThread];

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int p             = tid * kMergeItemsPerThread + item;
        const int local_partial = p / kLinearTopK;
        const int rank          = p - local_partial * kLinearTopK;
        const int input_group   = output_group * kLinearTopKMergeFanIn + local_partial;
        keys[item]              = input_group < input_groups
                                      ? input_keys[partial_offset(column, input_group, rank, input_groups)]
                                      : 0;
    }

    MergeSort(sort_storage).Sort(keys, ScoreIdOrderGreater{});
#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = tid * kMergeItemsPerThread + item;
        if (rank < kLinearTopK) {
            output_keys[partial_offset(column, output_group, rank, output_groups)] = keys[item];
        }
    }
    if constexpr (!Finalize) { return; }
    if (tid < kLinearTopK / kMergeItemsPerThread) { __threadfence(); }
    __syncthreads();

    if (tid == 0) { is_last = atomicAdd(group_done + column, 1) + 1 == output_groups; }
    __syncthreads();
    if (is_last == 0) { return; }

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int p     = tid * kMergeItemsPerThread + item;
        const int group = p / kLinearTopK;
        const int rank  = p - group * kLinearTopK;
        keys[item]      = group < output_groups
                              ? output_keys[partial_offset(column, group, rank, output_groups)]
                              : 0;
    }
    __syncthreads();
    MergeSort(sort_storage).Sort(keys, ScoreIdOrderGreater{});

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = tid * kMergeItemsPerThread + item;
        if (rank < kLinearTopK) {
            const std::uint64_t key = keys[item];
            const std::int64_t out  = static_cast<std::int64_t>(column) * kLinearTopK + rank;
            candidate_ids[out]      = id_from_order_key(key);
            candidate_scores[out]   = score_from_order_key(key);
        }
    }
    if (tid == 0) { group_done[column] = 0; }
}

} // namespace

namespace {

// T16 task-79: optional log_z_tail finalize kernels. One block per column combines the
// per-producer (max, sumexp) partials in double precision, adds the merged top-16 scores (so
// s_top is removed from s_all) and writes the scalar through the shared reference helper.
inline constexpr int kLseThreads = 256;
inline constexpr int kLseWarps   = kLseThreads / 32;

__device__ __forceinline__ void linear_topk_lse_warp_pair(double& m, double& s) {
    constexpr unsigned kMask = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double om = __shfl_xor_sync(kMask, m, offset);
        const double os = __shfl_xor_sync(kMask, s, offset);
        double tm = m;
        double ts = s;
        linear_topk_lse_merge(tm, ts, om, os);
        m = tm;
        s = ts;
    }
}

__device__ __forceinline__ void linear_topk_lse_block_pair(double& m, double& s,
                                                           double* warp_m, double* warp_s) {
    linear_topk_lse_warp_pair(m, s);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        warp_m[warp] = m;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        m = (lane < kLseWarps) ? warp_m[lane] : -INFINITY;
        s = (lane < kLseWarps) ? warp_s[lane] : 0.0;
        linear_topk_lse_warp_pair(m, s);
        if (lane == 0) {
            warp_m[0] = m;
            warp_s[0] = s;
        }
    }
    __syncthreads();
    m = warp_m[0];
    s = warp_s[0];
}

__global__ __launch_bounds__(kLseThreads) void linear_topk_log_z_tail_partials_kernel(
    const float* __restrict__ partial_max, const float* __restrict__ partial_sum,
    const float* __restrict__ candidate_scores, float* __restrict__ log_z_tail,
    std::int32_t producer_groups, std::int32_t columns) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    if (column >= columns) return;
    __shared__ double warp_m[kLseWarps];
    __shared__ double warp_s[kLseWarps];
    const float* pmax = partial_max + static_cast<std::int64_t>(column) * producer_groups;
    const float* psum = partial_sum + static_cast<std::int64_t>(column) * producer_groups;
    double m          = -INFINITY;
    double s          = 0.0;
    for (int group = tid; group < producer_groups; group += kLseThreads) {
        const float mg = pmax[group];
        if (mg > -CUDART_INF_F)
            linear_topk_lse_merge(m, s, static_cast<double>(mg),
                                  static_cast<double>(psum[group]));
    }
    linear_topk_lse_block_pair(m, s, warp_m, warp_s);
    if (tid == 0) {
        log_z_tail[column] = linear_topk_log_z_tail_finish(
            m, s, candidate_scores + static_cast<std::int64_t>(column) * kLinearTopK,
            kLinearTopK);
    }
}

// Q4 optimised sliced-K head (rows_per_producer == 16): each partial group holds all 16 rows of
// its group, so partial_keys encodes every one of the 131072 vocabulary scores.
__global__ __launch_bounds__(kLseThreads) void linear_topk_log_z_tail_keys_kernel(
    const std::uint64_t* __restrict__ partial_keys, const float* __restrict__ candidate_scores,
    float* __restrict__ log_z_tail, std::int32_t producer_groups, std::int32_t columns) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    if (column >= columns) return;
    __shared__ double warp_m[kLseWarps];
    __shared__ double warp_s[kLseWarps];
    const std::uint64_t* keys =
        partial_keys + static_cast<std::int64_t>(column) * producer_groups * kLinearTopK;
    const std::int64_t total = static_cast<std::int64_t>(producer_groups) * kLinearTopK;
    double m                 = -INFINITY;
    double s                 = 0.0;
    for (std::int64_t k = tid; k < total; k += kLseThreads) {
        const std::uint64_t key = keys[k];
        if (key == 0ull) continue;
        const float value = score_from_order_key(key);
        if (value > -CUDART_INF_F) {
            linear_topk_lse_merge(m, s, static_cast<double>(value), 1.0);
        }
    }
    linear_topk_lse_block_pair(m, s, warp_m, warp_s);
    if (tid == 0) {
        log_z_tail[column] = linear_topk_log_z_tail_finish(
            m, s, candidate_scores + static_cast<std::int64_t>(column) * kLinearTopK,
            kLinearTopK);
    }
}

} // namespace

void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& candidate_ids,
                              Tensor& candidate_scores, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(workspace.group_done.data, 0, workspace.group_done.bytes(), stream));
    if (workspace.secondary_groups != 0) {
        const dim3 first_grid(static_cast<unsigned>(workspace.merge_groups),
                              static_cast<unsigned>(workspace.columns), 1U);
        linear_topk_merge_kernel<false><<<first_grid, kMergeThreads, 0, stream>>>(
            static_cast<const std::uint64_t*>(workspace.partial_keys.data),
            static_cast<std::uint64_t*>(workspace.group_keys.data), nullptr, nullptr, nullptr,
            workspace.producer_groups, workspace.merge_groups);
        CUDA_CHECK(cudaGetLastError());

        const dim3 final_grid(static_cast<unsigned>(workspace.secondary_groups),
                              static_cast<unsigned>(workspace.columns), 1U);
        linear_topk_merge_kernel<true><<<final_grid, kMergeThreads, 0, stream>>>(
            static_cast<const std::uint64_t*>(workspace.group_keys.data),
            static_cast<std::uint64_t*>(workspace.secondary_keys.data),
            static_cast<std::int32_t*>(workspace.group_done.data),
            static_cast<std::int32_t*>(candidate_ids.data),
            static_cast<float*>(candidate_scores.data), workspace.merge_groups,
            workspace.secondary_groups);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(workspace.merge_groups),
                    static_cast<unsigned>(workspace.columns), 1U);
    linear_topk_merge_kernel<true><<<grid, kMergeThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(workspace.partial_keys.data),
        static_cast<std::uint64_t*>(workspace.group_keys.data),
        static_cast<std::int32_t*>(workspace.group_done.data),
        static_cast<std::int32_t*>(candidate_ids.data), static_cast<float*>(candidate_scores.data),
        workspace.producer_groups, workspace.merge_groups);
    CUDA_CHECK(cudaGetLastError());
}

void linear_topk_log_z_tail_launch(const LinearTopKWorkspace& workspace,
                                   const Tensor& candidate_scores, Tensor& log_z_tail,
                                   std::int32_t columns, cudaStream_t stream) {
    if (columns <= 0 || workspace.producer_groups <= 0 || workspace.partial_max.data == nullptr ||
        workspace.partial_sum.data == nullptr) {
        throw std::invalid_argument("linear_topk: log_z_tail workspace partials are missing");
    }
    const dim3 grid(static_cast<unsigned>(columns), 1U, 1U);
    linear_topk_log_z_tail_partials_kernel<<<grid, kLseThreads, 0, stream>>>(
        static_cast<const float*>(workspace.partial_max.data),
        static_cast<const float*>(workspace.partial_sum.data),
        static_cast<const float*>(candidate_scores.data),
        static_cast<float*>(log_z_tail.data), workspace.producer_groups, columns);
    CUDA_CHECK(cudaGetLastError());
}

void linear_topk_log_z_tail_from_keys_launch(const LinearTopKWorkspace& workspace,
                                             const Tensor& candidate_scores, Tensor& log_z_tail,
                                             std::int32_t columns, cudaStream_t stream) {
    if (columns <= 0 || workspace.producer_groups <= 0 ||
        workspace.partial_keys.data == nullptr) {
        throw std::invalid_argument("linear_topk: invalid log_z_tail key geometry");
    }
    const dim3 grid(static_cast<unsigned>(columns), 1U, 1U);
    linear_topk_log_z_tail_keys_kernel<<<grid, kLseThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(workspace.partial_keys.data),
        static_cast<const float*>(candidate_scores.data),
        static_cast<float*>(log_z_tail.data), workspace.producer_groups, columns);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
