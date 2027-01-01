#include "core/weight.h"
#include "ops/linear_topk/linear_topk_launch.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "ops/linear_topk/linear_topk_lse.cuh"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cub/warp/warp_merge_sort.cuh>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using Q5M64WarpSort            = cub::WarpMergeSort<std::uint64_t, 2, 32>;
constexpr int kRowsPerProducer = 64;

template <int TileColumns, int K, int kBlockK = 128>
struct Q5M64Schedule {
    static constexpr int kColumnWarps  = TileColumns == 120  ? 3
                                         : TileColumns <= 48 ? TileColumns / 8
                                                             : 2;
    static constexpr int kWarps        = 4 * kColumnWarps;
    static constexpr int kThreads      = kWarps * 32;
    static constexpr int kBlockColumns = TileColumns;
};

template <int TileColumns, int K, int kBlockK = 128>
struct alignas(16) Q5M64MainloopStorage {
    static constexpr int kBlockRows    = 64;
    static constexpr int kBlockColumns = Q5M64Schedule<TileColumns, K, kBlockK>::kBlockColumns;
    __nv_bfloat16 weights[kBlockRows][kBlockK];
    __nv_bfloat16 activations[kBlockColumns][kBlockK];
    std::uint8_t codes[kBlockRows][kBlockK / 2];
    std::uint8_t high[kBlockRows][kBlockK / 8];
    std::uint16_t scales[kBlockRows][kBlockK / 64];
};

template <int TileColumns, int K, int kBlockK = 128>
struct Q5M64ReductionStorage {
    static constexpr int kBlockRows = 64;
    float scores[TileColumns][kBlockRows];
    typename Q5M64WarpSort::TempStorage sort[Q5M64Schedule<TileColumns, K, kBlockK>::kWarps];
};

template <int TileColumns, int K, int kBlockK = 128>
union alignas(16) Q5M64ReusableStorage {
    Q5M64MainloopStorage<TileColumns, K, kBlockK> mainloop;
    Q5M64ReductionStorage<TileColumns, K, kBlockK> reduction;
};

__device__ __forceinline__ int swizzle_128(int row, int column) {
    return (((column >> 3) ^ (row & 7)) << 3) | (column & 7);
}

// Q5 row-split head: codes (16 values per 8 bytes), a one-bit-per-value high plane and a fp16 scale
// per 64 values, exactly the planes Q5RowSplitStorage stages in the dense Q4/Q5 GEMMs. K is a
// template parameter because the draft head runs at the draft width, not the 35B width.
template <int TileColumns, int K, int kBlockK = 128>
__global__
__launch_bounds__(Q5M64Schedule<TileColumns, K, kBlockK>::kThreads, 2) void q5_m64_linear_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const std::uint8_t* __restrict__ weight_high, const std::uint8_t* __restrict__ weight_scales,
    std::int32_t valid_rows, std::uint64_t* __restrict__ partial_keys,
    std::int32_t producer_groups, std::int32_t columns, float* __restrict__ partial_max,
    float* __restrict__ partial_sum) {
    constexpr int kKTiles       = K / kBlockK;
    constexpr int kBlockRows    = 64;
    constexpr int kSortItems    = 2;
    constexpr int kWarps        = Q5M64Schedule<TileColumns, K, kBlockK>::kWarps;
    constexpr int kThreads      = Q5M64Schedule<TileColumns, K, kBlockK>::kThreads;
    constexpr int kColumnWarps  = Q5M64Schedule<TileColumns, K, kBlockK>::kColumnWarps;
    constexpr int kBlockColumns = Q5M64MainloopStorage<TileColumns, K, kBlockK>::kBlockColumns;
    constexpr int kWarpColumns  = kBlockColumns / kColumnWarps;
    constexpr int kTokenMmas    = kWarpColumns / 8;
    constexpr int kScaleGroups  = K / 64;
    static_assert(K % kBlockK == 0);
    static_assert(kBlockK % 128 == 0, "the Q5 head stages its planes in 128-wide K tiles");
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<Q5M64ReusableStorage<TileColumns, K, kBlockK>*>(shared_bytes);
    const int column_begin = static_cast<int>(blockIdx.y) * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    hidden += static_cast<std::int64_t>(column_begin) * K;

    auto& mainloop = reusable.mainloop;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3;
    const int b_row    = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    __syncthreads();

    const int row_begin = static_cast<int>(blockIdx.x) * kRowsPerProducer;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination, hidden +
                                                             static_cast<std::int64_t>(column) * K +
                                                             k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_weight = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 2 / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 2 / 16);
                const int chunk     = item - local_row * (kBlockK / 2 / 16);
                cp_async<16, Cache::cg>(&mainloop.codes[local_row][chunk * 16],
                                        weight_codes +
                                            static_cast<std::int64_t>(row_begin + local_row) * (K / 2) +
                                            k_begin / 2 + chunk * 16);
            }
            constexpr int kHighBytes = kBlockK / 8;
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const auto* source = weight_high +
                                     static_cast<std::int64_t>(row_begin + local_row) * (K / 8) +
                                     k_begin / 8;
#pragma unroll
                for (int offset = 0; offset < kHighBytes; offset += 16) {
                    cp_async<16, Cache::cg>(&mainloop.high[local_row][offset], source + offset);
                }
            }
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const std::int64_t group =
                    static_cast<std::int64_t>(row_begin + local_row) * kScaleGroups + k_begin / 64;
                cp_async<kBlockK / 64 * sizeof(std::uint16_t)>(
                    &mainloop.scales[local_row][0],
                    weight_scales + group * sizeof(std::uint16_t));
            }
        };

        const auto decode_weight = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row    = item / kChunksPerRow;
                const int chunk  = item - row * kChunksPerRow;
                const int col    = chunk * 8;
                const float scale =
                    __half2float(__ushort_as_half(mainloop.scales[row][col / 64]));
                const unsigned packed =
                    *reinterpret_cast<const unsigned*>(&mainloop.codes[row][col / 2]);
                unsigned decoded[4];
                Q5MmaDecodeAtom::decode_eight(packed, &mainloop.high[row][chunk], scale, decoded);
                store_vec(&mainloop.weights[row][swizzle_128(row, col)],
                          make_uint4(decoded[0], decoded[1], decoded[2], decoded[3]));
            }
        };

        stage_activation(0);
        stage_weight(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            decode_weight();
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_weight(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4],
                                            unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(
                    a[0], a[1], a[2], a[3],
                    smem_addr(&mainloop.weights[weight_row][swizzle_128(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) {
                    load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
                }
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                             accumulators[token_mma][2], accumulators[token_mma][3],
                             a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0],
                             b_fragments[slot][token_mma][1]);
                }
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores         = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < TileColumns) {
                scores[column0][local_row0] = accumulators[token_mma][0];
                scores[column0][local_row1] = accumulators[token_mma][2];
            }
            if (column0 + 1 < TileColumns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1];
                scores[column0 + 1][local_row1] = accumulators[token_mma][3];
            }
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    // T16 task-79: publish this producer group's online (max, sumexp) for the optional
    // log_z_tail output. Guarded by partial_max == nullptr so the default call is untouched.
    if (partial_max != nullptr) {
        for (int column = reducer_warp; column < live_columns; column += kWarps) {
            const int local_row = reducer_lane * 2;
            const int row       = row_begin + local_row;
            const float v0      = (row < valid_rows)
                                      ? reusable.reduction.scores[column][local_row]
                                      : -CUDART_INF_F;
            const float v1      = (row + 1 < valid_rows)
                                      ? reusable.reduction.scores[column][local_row + 1]
                                      : -CUDART_INF_F;
            float m = 0.0f;
            float s = 0.0f;
            linear_topk_lse_warp_rows2(v0, v1, m, s);
            if (reducer_lane == 0) {
                const std::int64_t dst =
                    static_cast<std::int64_t>(column_begin + column) * producer_groups +
                    blockIdx.x;
                partial_max[dst] = m;
                partial_sum[dst] = s;
            }
        }
    }
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        std::uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row       = row_begin + local_row;
            if (row < valid_rows)
                keys[item] = score_id_order_key(reusable.reduction.scores[column][local_row], row);
        }
        Q5M64WarpSort(reusable.reduction.sort[reducer_warp]).Sort(keys, ScoreIdOrderGreater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kLinearTopK) {
                if (column < live_columns) {
                    const auto dst =
                        (static_cast<std::int64_t>(column_begin + column) * producer_groups +
                         blockIdx.x) *
                            kLinearTopK +
                        rank;
                    partial_keys[dst] = keys[item];
                }
            }
        }
    }
    __syncthreads();
}

template <int TileColumns, int K, int kBlockK = 128>
void launch_tile(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(Q5M64ReusableStorage<TileColumns, K, kBlockK>);
    if constexpr (shared_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(q5_m64_linear_topk_kernel<TileColumns, K, kBlockK>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    }
    q5_m64_linear_topk_kernel<TileColumns, K, kBlockK>
        <<<dim3(workspace.producer_groups, div_up(hidden.ne[1], TileColumns)),
           Q5M64Schedule<TileColumns, K, kBlockK>::kThreads, shared_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const std::uint8_t*>(head.qhigh),
            static_cast<const std::uint8_t*>(head.scales), valid_rows,
            static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups,
            hidden.ne[1], static_cast<float*>(workspace.partial_max.data),
            static_cast<float*>(workspace.partial_sum.data));
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_shape(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                  const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    switch (workspace.tile_columns) {
    case 8:
        return launch_tile<8, K>(hidden, head, valid_rows, workspace, stream);
    case 16:
        return launch_tile<16, K>(hidden, head, valid_rows, workspace, stream);
    case 24:
        return launch_tile<24, K>(hidden, head, valid_rows, workspace, stream);
    case 32:
        return launch_tile<32, K>(hidden, head, valid_rows, workspace, stream);
    case 40:
        return launch_tile<40, K>(hidden, head, valid_rows, workspace, stream);
    case 48:
        return launch_tile<48, K>(hidden, head, valid_rows, workspace, stream);
    case 64:
        return launch_tile<64, K>(hidden, head, valid_rows, workspace, stream);
    case 80:
        return launch_tile<80, K>(hidden, head, valid_rows, workspace, stream);
    case 96:
        return launch_tile<96, K>(hidden, head, valid_rows, workspace, stream);
    case 112:
        return launch_tile<112, K>(hidden, head, valid_rows, workspace, stream);
    case 128:
        return launch_tile<128, K>(hidden, head, valid_rows, workspace, stream);
    }
    throw std::invalid_argument("invalid linear_topk MMA tile");
}

} // namespace

void linear_topk_q5_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    switch (hidden.ne[0]) {
    // The Qwen4-35B-A3B draft head shares the target's 248320-row Q5 vocabulary head at hidden 2048;
    // the K template is all that differs from the 35B width.
    case 2048:
        return launch_shape<2048>(hidden, head, valid_rows, workspace, stream);
    case 2560:
        return launch_shape<2560>(hidden, head, valid_rows, workspace, stream);
    case 5120:
        return launch_shape<5120>(hidden, head, valid_rows, workspace, stream);
    }
    throw std::invalid_argument("linear_topk: no Q5 head instance for " +
                                std::to_string(hidden.ne[0]) + " input rows");
}
} // namespace ninfer::ops::detail
