#include "ops/moe/kernels/cuda/routing/launch.h"
#include "core/pdl.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/moe/kernels/cuda/routing/router_mma.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::routing {
namespace {
using namespace common;

__device__ __forceinline__ float dot_eight(const __nv_bfloat16* a, const __nv_bfloat16* b) {
    const uint4 av = load_vec<uint4>(a), bv = load_vec<uint4>(b);
    const float2 a0 = bf16x2_bits_to_float2(av.x), a1 = bf16x2_bits_to_float2(av.y);
    const float2 a2 = bf16x2_bits_to_float2(av.z), a3 = bf16x2_bits_to_float2(av.w);
    const float2 b0 = bf16x2_bits_to_float2(bv.x), b1 = bf16x2_bits_to_float2(bv.y);
    const float2 b2 = bf16x2_bits_to_float2(bv.z), b3 = bf16x2_bits_to_float2(bv.w);
    float sum = fmaf(a0.x, b0.x, 0.0F);
    sum       = fmaf(a0.y, b0.y, sum);
    sum       = fmaf(a1.x, b1.x, sum);
    sum       = fmaf(a1.y, b1.y, sum);
    sum       = fmaf(a2.x, b2.x, sum);
    sum       = fmaf(a2.y, b2.y, sum);
    sum       = fmaf(a3.x, b3.x, sum);
    return fmaf(a3.y, b3.y, sum);
}

// The TokenTile router's four-element product order. Shared by router_token_tile and its
// single-token two-phase form so both build the same per-thread sums; the weight is preloaded so
// the multi-token tile still reads each weight once and reuses it over its tokens.
__device__ __forceinline__ float dot_four(float2 w0, float2 w1, const __nv_bfloat16* input) {
    const auto v    = load_vec<uint2>(input);
    const float2 x0 = bf16x2_bits_to_float2(v.x), x1 = bf16x2_bits_to_float2(v.y);
    float sum       = fmaf(w0.x, x0.x, 0.0F);
    sum             = fmaf(w0.y, x0.y, sum);
    sum             = fmaf(w1.x, x1.x, sum);
    return fmaf(w1.y, x1.y, sum);
}

template <class Shape>
__global__ void router_vector(const __nv_bfloat16* x, const __nv_bfloat16* weights, float* scores,
                              MoeExecutionHints hints) {
    __shared__ float partial[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto* row = weights + std::int64_t(blockIdx.x) * Shape::hidden;
    float sum       = 0;
#pragma unroll
    for (int k = threadIdx.x * 8; k < Shape::hidden; k += 256 * 8) {
        sum += dot_eight(row + k, x + k);
    }
    sum = warp_reduce_sum(sum);
    if (!lane) { partial[warp] = sum; }
    __syncthreads();
    if (!warp) {
        const float value = warp_reduce_sum<8>(lane < 8 ? partial[lane] : 0);
        if (!lane) { scores[blockIdx.x] = value; }
    }
    common::prefetch_l2(hints.read_ahead, hints.read_ahead_bytes,
                        (std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 128);
}

// The Vector router and its top-k selection as one launch. The row reductions are `router_vector`'s,
// and the select is `select_experts` unchanged over the same scores, so the ids, the logits, the
// coefficients and the shared gate are the same values in the same order as the two-launch form.
//
// The select needs every row, so the last block to finish runs it: the standard threadfence +
// retirement-counter pattern, reset by the block that retires the grid, which keeps it ready for the
// next launch without a host-side clear. Vector is the tokens == 1 algorithm, so the selection below
// is one token's, at index 0 of the score rows.
__device__ unsigned int vector_route_retirement = 0;

template <class Shape>
__global__ void fused_vector_route(const __nv_bfloat16* x, const __nv_bfloat16* weights,
                                   float* scores, int* ids, float* alpha, float* beta,
                                   MoeExecutionHints hints) {
    __shared__ float partial[8];
    __shared__ bool retirement;
    __shared__ float selected[Shape::top_k];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto* row = weights + std::int64_t(blockIdx.x) * Shape::hidden;
    float sum       = 0;
#pragma unroll
    for (int k = threadIdx.x * 8; k < Shape::hidden; k += 256 * 8) {
        sum += dot_eight(row + k, x + k);
    }
    sum = warp_reduce_sum(sum);
    if (!lane) { partial[warp] = sum; }
    __syncthreads();
    if (!warp) {
        const float value = warp_reduce_sum<8>(lane < 8 ? partial[lane] : 0);
        if (!lane) { scores[blockIdx.x] = value; }
    }
    common::prefetch_l2(hints.read_ahead, hints.read_ahead_bytes,
                        (std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 128);
    if (!threadIdx.x) {
        // Thread 0 stored this row, so the fence orders that store before the retirement handoff.
        __threadfence();
        retirement = atomicInc(&vector_route_retirement, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!retirement) { return; }
    __threadfence();
    if (threadIdx.x < 32) {
        select_experts<Shape>(scores, ids, alpha, beta, selected);
    }
}

template <class Shape, int Tokens>
__global__ void router_token_tile(const __nv_bfloat16* x, const __nv_bfloat16* weights,
                                  float* scores, bool programmatic) {
    constexpr int Partitions = 4, Warps = 4;
    __shared__ float partial[Warps][Tokens];
    if (!threadIdx.x && programmatic) { pdl::trigger_dependents(); }
    const int row = blockIdx.x / Partitions, partition = blockIdx.x % Partitions;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = partition * (Shape::hidden / Partitions) + threadIdx.x * 4;
    const auto weight = load_vec<uint2>(weights + std::int64_t(row) * Shape::hidden + k);
    const float2 w0 = bf16x2_bits_to_float2(weight.x), w1 = bf16x2_bits_to_float2(weight.y);
    float accumulator[Tokens];
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        accumulator[token] =
            dot_four(w0, w1, x + std::int64_t(token) * Shape::hidden + k);
    }
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float sum = warp_reduce_sum(accumulator[token]);
        if (!lane) { partial[warp][token] = sum; }
    }
    __syncthreads();
    if (!warp) {
        for (int token = lane; token < Tokens; token += 32) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { sum += partial[w][token]; }
            scores[(std::int64_t(token) * Shape::control_rows + row) * Partitions + partition] =
                sum;
        }
    }
}

// Single-token form of router_token_tile for H=2048. It reproduces the four-block kernel's
// four-element dot order, four warp partials per partition, and sequential partition sum bit for
// bit, but packs the 16 warp groups of 32 lane sums into 8 warps: warp w reduces TokenTile group w
// and group w+8. This keeps the Vector path's 256 threads and 257 blocks (the four-block TokenTile
// launch was ~4 us slower at T=1) without changing a single FP32 operation of its score order.
// It is used by the two-phase logits path and by the fused route at T=1.
template <class Shape>
__global__ __launch_bounds__(256)
void router_token_tile_single(const __nv_bfloat16* x, const __nv_bfloat16* weights,
                              float* scores) {
    static_assert(Shape::hidden == 2048, "single-token TokenTile is the H=2048 layout");
    constexpr int Partitions = 4;
    constexpr int kWarps     = 8;
    constexpr int kGroups    = 16; // Partitions * 4 warp groups of 32 lane sums
    __shared__ float partial[kGroups];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x);
    const auto* weight_row = weights + std::int64_t(row) * Shape::hidden;
    const int k0           = warp * 128 + lane * 4;
    const int k1           = (warp + kWarps) * 128 + lane * 4;
    const auto weight0     = load_vec<uint2>(weight_row + k0);
    const auto weight1     = load_vec<uint2>(weight_row + k1);
    const float2 w00       = bf16x2_bits_to_float2(weight0.x);
    const float2 w01       = bf16x2_bits_to_float2(weight0.y);
    const float2 w10       = bf16x2_bits_to_float2(weight1.x);
    const float2 w11       = bf16x2_bits_to_float2(weight1.y);
    float sum0             = warp_reduce_sum(dot_four(w00, w01, x + k0));
    float sum1             = warp_reduce_sum(dot_four(w10, w11, x + k1));
    if (lane == 0) {
        partial[warp] = sum0;
        partial[warp + kWarps] = sum1;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int partition = 0; partition < Partitions; ++partition) {
            float partition_sum = 0.0F;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                partition_sum += partial[partition * 4 + w];
            }
            total += partition_sum;
        }
        scores[row] = total;
    }
}

template <class Shape, bool Partial>
__global__ void select_routes(const float* scores, int* ids, float* alpha, float* beta,
                              bool programmatic) {
    __shared__ float reduced[Shape::control_rows], selected[Shape::top_k];
    const int token = blockIdx.x, tid = threadIdx.x;
    if (!tid && programmatic) { pdl::trigger_dependents(); }
    if constexpr (Partial) {
        if (programmatic) { pdl::wait_for_dependencies(); }
        for (int row = tid; row < Shape::control_rows; row += blockDim.x) {
            float sum = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                sum += scores[(std::int64_t(token) * Shape::control_rows + row) * 4 + p];
            }
            reduced[row] = sum;
        }
        __syncthreads();
    }
    if (tid < 32) {
        select_experts<Shape>(Partial ? reduced : scores + std::int64_t(token) * Shape::score_rows,
                              ids + token * Shape::top_k, alpha + token * Shape::top_k,
                              beta + token, selected);
    }
}

template <class Shape>
__global__ void select_count_routes(const float* scores, int* ids, float* alpha, float* beta,
                                    int* local, int* tile_counts, int tokens) {
    constexpr int TileTokens = 8;
    __shared__ int counts[Shape::experts];
    __shared__ float selected[TileTokens][Shape::top_k];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int e = tid; e < Shape::experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    const int token = blockIdx.x * TileTokens + warp;
    if (token < tokens) {
        select_experts<Shape>(scores + std::int64_t(token) * Shape::score_rows,
                              ids + token * Shape::top_k, alpha + token * Shape::top_k,
                              beta + token, selected[warp]);
        __syncwarp();
        if (!lane) {
#pragma unroll
            for (int j = 0; j < Shape::top_k; ++j) {
                const int a = token * Shape::top_k + j;
                local[a]    = atomicAdd(counts + ids[a], 1);
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < Shape::experts; e += blockDim.x) {
        tile_counts[std::int64_t(blockIdx.x) * Shape::experts + e] = counts[e];
    }
}

template <int Token = 1, class Function>
void token_extent(int tokens, Function&& launch) {
    if (tokens == Token) {
        launch.template operator()<Token>();
        return;
    }
    if constexpr (Token < 64) {
        token_extent<Token + 1>(tokens, launch);
    } else {
        throw std::logic_error("router token tile exceeds its selected extent");
    }
}
} // namespace

template <class S>
void launch_route_shape(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                        const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                        const MoeExecutionHints& hints, CudaExecutionView execution) {
    // port (sm_89): a latched error is not this kernel's. cudaGetLastError reports the first failure
    // since the last check, so a launch that never ran can be blamed for an allocation that failed a
    // thousand calls earlier - which is how a 19.4 GiB pool reported "route.cu:182 invalid argument"
    // on its very first layer. Asking here (and only here) separates "the router launch is invalid"
    // from "something before it left an error behind". Off by default: draining the error has to be
    // a decision, not a side effect of asking.
    if (std::getenv("NINFER_DEBUG_LATCH") != nullptr) {
        static std::uint64_t reported = 0;
        const cudaError_t latched = cudaGetLastError();
        if (latched != cudaSuccess && reported++ < 4) {
            std::fprintf(stderr, "[route] latched before this layer's router launch: %s\n",
                         cudaGetErrorString(latched));
            std::fflush(stderr);
        }
    }
    const auto* input   = static_cast<const __nv_bfloat16*>(x.data);
    const auto* weights = static_cast<const __nv_bfloat16*>(control.qdata);
    const auto stream   = execution.stream;
    const int tokens    = x.ne[1];
    if (plan.algorithm == RouterAlgorithm::Vector) {
        // One launch for the router and the selection. Vector is only chosen for a single token, so
        // the fused kernel's selection is the same one `select_routes<S, false>` performs for token
        // 0; the PDL and count-assignment forms keep the two-launch path.
        if (tokens == 1 && !plan.programmatic && !plan.count_assignments &&
            std::getenv("NINFER_FUSED_ROUTE") != nullptr) {
            fused_vector_route<S><<<S::control_rows, 256, 0, stream>>>(
                input, weights, storage.scores, static_cast<int*>(routes.ids.data),
                static_cast<float*>(routes.coefficients.data), static_cast<float*>(shared.data),
                hints);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        router_vector<S>
            <<<S::control_rows, 256, 0, stream>>>(input, weights, storage.scores, hints);
    } else if (plan.algorithm == RouterAlgorithm::TokenTile) {
        if constexpr (S::hidden == 2048) {
            token_extent(tokens, [&]<int T>() {
                router_token_tile<S, T><<<S::control_rows * 4, 128, 0, stream>>>(
                    input, weights, storage.scores, plan.programmatic);
            });
        } else {
            throw std::logic_error("router token tile is unsupported for this shape");
        }
    } else {
        router_mma_kernel<S>
            <<<dim3((S::control_rows + 15) / 16, (tokens + 63) / 64), 256, 0, stream>>>(
                input, weights, storage.scores, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    auto* ids   = static_cast<int*>(routes.ids.data);
    auto* alpha = static_cast<float*>(routes.coefficients.data);
    auto* beta  = static_cast<float*>(shared.data);
    if (plan.count_assignments) {
        select_count_routes<S><<<(tokens + 7) / 8, 256, 0, stream>>>(
            storage.scores, ids, alpha, beta, storage.local_ranks, storage.tile_counts, tokens);
        CUDA_CHECK(cudaGetLastError());
    } else if (plan.algorithm == RouterAlgorithm::TokenTile) {
        if (plan.programmatic) {
            CUDA_CHECK(pdl::launch_dependent({dim3(tokens), dim3(128), 0, stream},
                                             select_routes<S, true>, storage.scores, ids, alpha,
                                             beta, true));
        } else {
            select_routes<S, true>
                <<<tokens, 128, 0, stream>>>(storage.scores, ids, alpha, beta, false);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        select_routes<S, false>
            <<<tokens, 32, 0, stream>>>(storage.scores, ids, alpha, beta, plan.programmatic);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_route(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                  const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                  const MoeExecutionHints& hints, CudaExecutionView execution) {
    if (control.k == 2560) {
        launch_route_shape<SwiGLUH2560I640E512K10>(x, control, routes, shared, plan, storage, hints,
                                                   execution);
    } else {
        launch_route_shape<SwiGLUH2048I512E256K8>(x, control, routes, shared, plan, storage, hints,
                                                  execution);
    }
}

namespace {

template <class S>
void launch_router_projection_shape(const Tensor& x, const Weight& control, float* scores,
                                    const RouterPlan& plan, CudaExecutionView execution) {
    const auto* input   = static_cast<const __nv_bfloat16*>(x.data);
    const auto* weights = static_cast<const __nv_bfloat16*>(control.qdata);
    const auto stream   = execution.stream;
    const int tokens    = x.ne[1];
    if (plan.algorithm == RouterAlgorithm::Vector) {
        router_vector<S><<<S::control_rows, 256, 0, stream>>>(input, weights, scores,
                                                               MoeExecutionHints{});
    } else if (plan.algorithm == RouterAlgorithm::TokenTile) {
        if constexpr (S::hidden == 2048) {
            if (tokens != 1) {
                throw std::logic_error(
                    "router logits: the token-tile two-phase form is single-token only");
            }
            router_token_tile_single<S>
                <<<S::control_rows, 256, 0, stream>>>(input, weights, scores);
        } else {
            throw std::logic_error("router token tile is unsupported for this shape");
        }
    } else if (plan.algorithm == RouterAlgorithm::Mma) {
        router_mma_kernel<S>
            <<<dim3((S::control_rows + 15) / 16, (tokens + 63) / 64), 256, 0, stream>>>(
                input, weights, scores, tokens);
    } else {
        throw std::logic_error("router logits: the token-tile router layout has no two-phase form");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class S>
void launch_select_from_scores_shape(const float* scores, const ExpertRoutes& routes,
                                     const Tensor& shared, const RouterPlan& plan, int tokens,
                                     CudaExecutionView execution) {
    if (plan.count_assignments ||
        (plan.algorithm == RouterAlgorithm::TokenTile && tokens != 1)) {
        throw std::logic_error("route select: a token-tile or count-assignment plan needs the fused route");
    }
    auto* ids   = static_cast<int*>(routes.ids.data);
    auto* alpha = static_cast<float*>(routes.coefficients.data);
    auto* beta  = static_cast<float*>(shared.data);
    select_routes<S, false><<<tokens, 32, 0, execution.stream>>>(scores, ids, alpha, beta,
                                                                plan.programmatic);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_router_logits(const Tensor& x, const Weight& control, float* scores,
                          const RouterPlan& plan, CudaExecutionView execution) {
    if (control.k == 2560) {
        launch_router_projection_shape<SwiGLUH2560I640E512K10>(x, control, scores, plan, execution);
    } else {
        launch_router_projection_shape<SwiGLUH2048I512E256K8>(x, control, scores, plan, execution);
    }
}

void launch_route_select_from_scores(const float* scores, int experts, const ExpertRoutes& routes,
                                     const Tensor& shared, const RouterPlan& plan, int tokens,
                                     CudaExecutionView execution) {
    if (experts == 512) {
        launch_select_from_scores_shape<SwiGLUH2560I640E512K10>(scores, routes, shared, plan, tokens,
                                                               execution);
    } else {
        launch_select_from_scores_shape<SwiGLUH2048I512E256K8>(scores, routes, shared, plan, tokens,
                                                              execution);
    }
}
} // namespace ninfer::ops::detail::moe_cuda::routing
