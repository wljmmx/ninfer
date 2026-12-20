#include "ops/moe/kernels/cuda/groupwise_int/expert.cuh"
#include "ops/moe/kernels/cuda/groupwise_int/simt.cuh"

#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::groupwise_int {
namespace {
enum class TokenTraversal { Single, Token, Adaptive };

// Decode-batch token kernels: opt-in experiments, default off. `NINFER_MOE_TOKEN_FAST` selects the
// software-pipelined/unrolled dot body (same per-lane ownership, same fmaf order, same warp
// reduction: bit-identical). `NINFER_MOE_TOKEN_PATHS` overrides the paths-per-block split for the
// Token traversal (e.g. 8 puts one token's whole route set in one 256-thread block so the shared x
// is loaded once instead of twice).
inline int token_fast_level() {
    static const int level = [] {
        const char* text = std::getenv("NINFER_MOE_TOKEN_FAST");
        if (text == nullptr || text[0] == '\0' || text[0] == '0') { return 0; }
        const int v = std::atoi(text);
        return v >= 2 ? 2 : 1; // "true"/other non-numeric values fall back to level 1
    }();
    return level;
}
inline bool token_fast_enabled() {
    return token_fast_level() != 0;
}
inline int token_paths_override() {
    static const int value = [] {
        const char* text = std::getenv("NINFER_MOE_TOKEN_PATHS");
        return text != nullptr ? std::atoi(text) : 0;
    }();
    return value;
}
inline int token_down_rows_override() {
    static const int value = [] {
        const char* text = std::getenv("NINFER_MOE_DOWN_ROWS");
        return text != nullptr ? std::atoi(text) : 0;
    }();
    return value;
}
// Occupancy experiment: cap gate_up's registers so 6 blocks (48 warps) fit per SM instead of the
// 5 blocks (40 warps) the default 44-register allocation allows at 256 threads.
inline bool token_tight_enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("NINFER_MOE_TOKEN_TIGHT");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

template <class Shape, class Codec, class GateUp, bool Routed, bool Shared, bool Masked, int Paths,
          TokenTraversal Traversal, int Fast, int MinBlocks = 1>
__global__ void __launch_bounds__(Paths * 32, MinBlocks)
token_gate_up(const __nv_bfloat16* __restrict__ input, const int* __restrict__ ids,
                              GateUp weights, PackedExpertMatrix shared,
                              const int* __restrict__ mask, int member,
                              float* __restrict__ activation, int tokens,
                              const GroupedInfo* __restrict__ info, bool programmatic_input,
                              std::uint32_t* __restrict__ missed) {
    constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
    constexpr int Contributions = int(Routed) * K + int(Shared);
    constexpr int PathBlocks    = (Contributions + Paths - 1) / Paths;
    constexpr bool Adaptive     = Traversal == TokenTraversal::Adaptive;
    constexpr bool Single       = Traversal == TokenTraversal::Single;
    __shared__ __align__(16) __nv_bfloat16 x[H];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (Adaptive) {
        if (!info->direct) { return; }
    }
    if constexpr (Single) {
        if (!tid) { pdl::trigger_dependents(); }
    }
    const int total = tokens * PathBlocks * I;
    const int begin = Adaptive ? int(blockIdx.x) : int(blockIdx.y) * I + int(blockIdx.x);
    const int step  = Adaptive ? int(gridDim.x) : total;
    for (int work = begin; work < total; work += step) {
        const int token_path = work / I, row = work % I;
        const int token    = Single ? 0 : token_path / PathBlocks;
        const int path     = Single ? warp : (token_path % PathBlocks) * Paths + warp;
        const auto* source = input + std::int64_t(token) * H;
        for (int v = tid; v < H / 8; v += Paths * 32) {
            common::store_vec(x + v * 8, common::load_vec<uint4>(source + v * 8));
        }
        __syncthreads();
        if constexpr (Routed && !Adaptive) {
            if (programmatic_input && path < K) { pdl::wait_for_dependencies(); }
        }
        float gate = 0, up = 0;
        if (path < Contributions) {
            // One shape of code for both layouts: `gate_up_row` yields the plane and row of a
            // logical row, and a split bank answers with the up object for rows past I.
            const auto accumulate = [&]<class Matrix>(const Matrix& matrix, auto codec) {
                const auto g = gate_up_row(matrix, row);
                const auto u = gate_up_row(matrix, I + row);
                dot_two_rows<decltype(codec), H, Fast>(g.codes, g.high, g.scales, g.row, u.codes,
                                                       u.high, u.scales, u.row, x, 0, H, gate,
                                                       up);
            };
            if constexpr (Routed) {
                if (path < K) {
                    const int expert = ids[token * K + path];
                    bool selected    = true;
                    if constexpr (Masked) {
                        selected = mask[expert] == member;
                        // One thread per (token, path): the row loop visits every route I times
                        // and only the row-0 visit counts it. In the adaptive traversal row 0
                        // is a different work index, not a different block, so the same guard
                        // holds for both.
                        if (!selected && missed != nullptr && !lane && row == 0) {
                            atomicAdd(missed, 1u);
                        }
                    }
                    if (selected) {
                        accumulate(weights.template resolve<2 * I>(expert), Codec{});
                    }
                } else if constexpr (Shared) {
                    accumulate(ExpertPlanes{shared.codes, nullptr, shared.scales, 0}, Q8Codec{});
                }
            } else {
                accumulate(ExpertPlanes{shared.codes, nullptr, shared.scales, 0}, Q8Codec{});
            }
            if (!lane) {
                activation[(std::int64_t(token) * Contributions + path) * I + row] =
                    common::silu(gate) * up;
            }
        }
        if constexpr (Adaptive) {
            __syncthreads();
        } else {
            break;
        }
    }
}


// --- decode-batch expert-dedup schedule (NINFER_MOE_TOKEN_DEDUP=1, default off) ---------------
// Sort the batch's (token, path) routes by expert in one tiny block (routes = tokens*K <= 17*16 for
// the batches this is enabled for; the O(routes^2) rank loop is a few thousand shared reads). The
// permutation is only a work schedule: every route still runs the same dot on the same lanes with
// the same fmaf order, it just reads its expert image while the images of the same expert are hot.
__global__ void token_route_sort(const int* __restrict__ ids, int* __restrict__ perm, int routes) {
    extern __shared__ int experts[];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < routes; i += int(blockDim.x)) { experts[i] = ids[i]; }
    __syncthreads();
    for (int i = tid; i < routes; i += int(blockDim.x)) {
        const int e = experts[i];
        int rank = 0;
        for (int j = 0; j < routes; ++j) {
            const int ej = experts[j];
            if (ej < e || (ej == e && j < i)) { ++rank; }
        }
        perm[rank] = i;
    }
}

// gate/up over the sorted route list. Grid = (intermediate rows, ceil(routes / Paths)); each warp
// owns one sorted route and reads its token's x straight from global (the batch's x is a few tens
// of KiB, so it stays in L1). No shared x: adjacent warps are usually the same expert, so their
// gate/up row reads hit the same lines.
template <class Shape, class Codec, class GateUp, int Paths, int Fast>
__global__ void token_gate_up_sorted(const __nv_bfloat16* __restrict__ input,
                                     const int* __restrict__ ids, const int* __restrict__ perm,
                                     GateUp weights, float* __restrict__ activation, int routes) {
    constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
    const int row = int(blockIdx.x);
    const int r   = int(blockIdx.y) * Paths + int(threadIdx.x >> 5);
    if (r >= routes) { return; }
    const int route  = perm[r];
    const int token  = route / K;
    const int path   = route - token * K;
    const int expert = ids[route];
    float gate = 0.0f, up = 0.0f;
    const auto g = gate_up_row(weights.template resolve<2 * I>(expert), row);
    const auto u = gate_up_row(weights.template resolve<2 * I>(expert), I + row);
    dot_two_rows<Codec, H, Fast>(g.codes, g.high, g.scales, g.row, u.codes, u.high, u.scales,
                                 u.row, input + static_cast<std::int64_t>(token) * H, 0, H, gate,
                                 up);
    if ((threadIdx.x & 31) == 0) {
        activation[(static_cast<std::int64_t>(token) * K + path) * I + row] =
            common::silu(gate) * up;
    }
}

// Expert weight sharing over the sorted route list (NINFER_MOE_TOKEN_SHARE=1, default off). One
// block per (row, expert group): the expert's gate/up Q4 row (2*(H/2) code bytes + 2*(H/64)*2
// scale bytes) is staged in shared memory once, and every route of that expert runs the same
// per-lane dot against the staged words. A group is a run of equal experts in the sorted `perm`
// array; blocks at non-start ranks (and past the last group) exit after two cached loads. Per-lane
// ownership, decode_eight, the 8-fmaf order and warp_reduce_sum are the token kernel's own.
template <class Shape, class GateUp>
__global__ void token_gate_up_shared(const __nv_bfloat16* __restrict__ input,
                                     const int* __restrict__ ids, const int* __restrict__ perm,
                                     GateUp weights, float* __restrict__ activation, int routes) {
    constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
    constexpr int Groups = H / 64;
    const int g0 = int(blockIdx.y);
    const int e0 = ids[perm[g0]];
    if (g0 > 0 && ids[perm[g0 - 1]] == e0) { return; }
    int m = 0;
    for (int r = g0; r < routes && ids[perm[r]] == e0; ++r) { ++m; }
    __shared__ __align__(16) std::uint32_t s_codes[2][H / 8];
    __shared__ std::uint16_t s_scales[2][H / 64];
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const auto g = gate_up_row(weights.template resolve<2 * I>(e0), row);
    const auto u = gate_up_row(weights.template resolve<2 * I>(e0), I + row);
    const auto* c0  = reinterpret_cast<const std::uint32_t*>(g.codes);
    const auto* c1  = reinterpret_cast<const std::uint32_t*>(u.codes);
    const auto* sc0 = reinterpret_cast<const std::uint16_t*>(g.scales);
    const auto* sc1 = reinterpret_cast<const std::uint16_t*>(u.scales);
    for (int i = tid; i < H / 8; i += int(blockDim.x)) {
        s_codes[0][i] = c0[g.row * (H / 8) + i];
        s_codes[1][i] = c1[u.row * (H / 8) + i];
    }
    for (int i = tid; i < Groups; i += int(blockDim.x)) {
        s_scales[0][i] = sc0[g.row * Groups + i];
        s_scales[1][i] = sc1[u.row * Groups + i];
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int lane_group = lane >> 3, lane_in_group = lane & 7;
    for (int r = g0 + warp; r < g0 + m; r += int(blockDim.x) >> 5) {
        const int route = perm[r];
        const int token = route / K;
        const int path  = route - token * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int group_base = 0; group_base < Groups; group_base += 4) {
            const int group = group_base + lane_group;
            const std::uint32_t packed0 = s_codes[0][group * 8 + lane_in_group];
            const std::uint32_t packed1 = s_codes[1][group * 8 + lane_in_group];
            const std::uint16_t scale0 = s_scales[0][group];
            const std::uint16_t scale1 = s_scales[1][group];
            float w0[8], w1[8];
            common::Q4SimtDecodeAtom::decode_eight(packed0, scale0, w0);
            common::Q4SimtDecodeAtom::decode_eight(packed1, scale1, w1);
            const uint4 in = load_vec<uint4>(input + static_cast<std::int64_t>(token) * H +
                                             group * 64 + lane_in_group * 8);
            const float2 x0 = bf16x2_bits_to_float2(in.x);
            const float2 x1 = bf16x2_bits_to_float2(in.y);
            const float2 x2 = bf16x2_bits_to_float2(in.z);
            const float2 x3 = bf16x2_bits_to_float2(in.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0 = fmaf(w0[item], values[item], acc0);
                acc1 = fmaf(w1[item], values[item], acc1);
            }
        }
        const float gate = warp_reduce_sum(acc0);
        const float up   = warp_reduce_sum(acc1);
        if (lane == 0) {
            activation[(static_cast<std::int64_t>(token) * K + path) * I + row] =
                common::silu(gate) * up;
        }
    }
}

template <class Shape, class Codec, class Down, class Output, bool Routed, bool Shared,
          bool Masked, int Rows, TokenTraversal Traversal, int Fast>
__global__ void token_down(const int* __restrict__ ids, const float* __restrict__ coefficients,
                           Down weights, PackedExpertMatrix shared, const int* __restrict__ mask,
                           int member, const float* __restrict__ beta,
                           const float* __restrict__ activation, Output output, int tokens,
                           const GroupedInfo* __restrict__ info, MoeExecutionHints hints) {
    constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
    constexpr int Contributions = int(Routed) * K + int(Shared);
    constexpr bool Adaptive     = Traversal == TokenTraversal::Adaptive;
    constexpr bool Single       = Traversal == TokenTraversal::Single;
    __shared__ float values[Contributions][Rows];
    if constexpr (Adaptive) {
        if (!info->direct) { return; }
    }
    if constexpr (Single) { pdl::wait_for_dependencies(); }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total = tokens * (H / Rows);
    const int begin = Adaptive ? int(blockIdx.x) : int(blockIdx.y) * (H / Rows) + int(blockIdx.x);
    const int step  = Adaptive ? int(gridDim.x) : total;
    for (int work = begin; work < total; work += step) {
        const int token = Single ? 0 : work / (H / Rows), row = (work % (H / Rows)) * Rows;
        const float* act  = activation + (std::int64_t(token) * Contributions + warp) * I;
        float dot[Rows]   = {};
        float coefficient = 0;
        if constexpr (std::is_same_v<Codec, Q8Codec>) {
            ExpertPlanes matrix{shared.codes, nullptr, shared.scales, 0};
            bool selected = true;
            if constexpr (Routed) {
                if (warp < K) {
                    const int expert = ids[token * K + warp];
                    if constexpr (Masked) { selected = mask[expert] == member; }
                    if (selected) {
                        matrix      = weights.template resolve<H>(expert);
                        coefficient = coefficients[token * K + warp];
                    }
                } else if constexpr (Shared) {
                    coefficient = beta[token];
                }
            } else {
                coefficient = beta[token];
            }
            if (selected) {
                dot_fp32_rows<Q8Codec, Rows, I, Fast>(matrix.codes, matrix.high, matrix.scales,
                                                      matrix.row + row, act, 0, I / Q8Codec::kGroupK,
                                                      dot);
            }
        } else {
            if (warp < K) {
                const int expert = ids[token * K + warp];
                bool selected    = true;
                if constexpr (Masked) { selected = mask[expert] == member; }
                if (selected) {
                    const auto matrix = weights.template resolve<H>(expert);
                    dot_fp32_rows<Codec, Rows, I, Fast>(matrix.codes, matrix.high, matrix.scales,
                                                        matrix.row + row, act, 0, I / Codec::kGroupK,
                                                        dot);
                    coefficient = coefficients[token * K + warp];
                }
            } else if constexpr (Shared) {
                dot_fp32_rows<Q8Codec, Rows, I, Fast>(shared.codes, nullptr, shared.scales, row, act,
                                                      0, I / Q8Codec::kGroupK, dot);
                coefficient = beta[token];
            }
        }
        if (!lane) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) { values[warp][r] = coefficient * dot[r]; }
        }
        if constexpr (Single) {
            common::prefetch_l2(hints.read_ahead, hints.read_ahead_bytes,
                                (std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 128);
        }
        __syncthreads();
        if (!warp && lane < Rows) {
            const auto index = std::int64_t(token) * H + row + lane;
            float sum        = output.initial(index);
#pragma unroll
            for (int p = 0; p < Contributions; ++p) { sum += values[p][lane]; }
            output.store(index, sum);
        }
        if constexpr (Adaptive) {
            __syncthreads();
        } else {
            break;
        }
    }
}

template <class Shape, class GateUp, class Down, bool Routed, bool Shared, bool Masked,
          TokenTraversal Traversal>
void token_launch(const Tensor& x, const RoutedSwiGLUProfile& profile, GateUp gate_up, Down down,
                  const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
                  MoeEpilogue epilogue, Tensor& destination, const TokenPlan& plan,
                  const ExpertStorage& storage, const MoeExecutionHints& hints,
                  CudaExecutionView execution, std::uint32_t* missed) {
    constexpr bool adaptive     = Traversal == TokenTraversal::Adaptive;
    constexpr bool single       = Traversal == TokenTraversal::Single;
    using S                     = Shape;
    constexpr int Contributions = int(Routed) * S::top_k + int(Shared);
    const auto* ids             = static_cast<const int*>(routes.ids.data);
    const auto* alpha           = static_cast<const float*>(routes.coefficients.data);
    const auto* input           = static_cast<const __nv_bfloat16*>(x.data);
    const auto* mask            = static_cast<const int*>(subset.mask.data);
    const int member            = subset.kind == ExpertSubsetKind::MaskOnes ? 1 : 0;
    const auto shared_gu   = Shared ? matrix(shared->weights.gate_up.weight) : PackedExpertMatrix{};
    const auto shared_down = Shared ? matrix(shared->weights.down.weight) : PackedExpertMatrix{};
    const auto* beta  = Shared ? static_cast<const float*>(shared->coefficients.data) : nullptr;
    const auto* info  = adaptive ? storage.groups.info : nullptr;
    const auto stream = execution.stream;
    // Expert-dedup gate/up schedule for the decode batch (default off): routed-only, no shared
    // expert, unmasked subset (the resident host-leg decode form), and only for small token counts
    // where the one-block sort is cheap. Sorts routes by expert before the gate kernel.
    const bool dedup_gate = token_dedup_enabled() && Routed && !Shared && !Masked && !adaptive &&
                            !single && !plan.programmatic_input && x.ne[1] <= 17 &&
                            storage.route_perm != nullptr;
    // Expert weight-sharing gate/up (default off): same preconditions as dedup_gate; the sorted
    // route list lets one block stage an expert's gate/up row once for all its routes.
    const bool share_gate = token_share_enabled() && Routed && !Shared && !Masked && !adaptive &&
                            !single && !plan.programmatic_input && x.ne[1] <= 17 &&
                            storage.route_perm != nullptr;
    if constexpr (Routed && !Shared && !Masked) {
        if (dedup_gate || share_gate) {
            const int routes = x.ne[1] * S::top_k;
            token_route_sort<<<1, 128, routes * sizeof(int), stream>>>(ids, storage.route_perm,
                                                                        routes);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    const auto gate   = [&]<class Codec, int Paths, int Fast, int MinBlocks>() {
        const dim3 grid =
            adaptive ? dim3(5 * S::intermediate)
                       : dim3(S::intermediate, x.ne[1] * ((Contributions + Paths - 1) / Paths));
        const auto kernel =
            token_gate_up<S, Codec, GateUp, Routed, Shared, Masked, Paths, Traversal, Fast,
                          MinBlocks>;
        if (plan.programmatic_input) {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(Paths * 32), 0, stream}, kernel, input,
                                               ids, gate_up, shared_gu, mask, member,
                                               storage.token_activation, x.ne[1], info, true,
                                               missed));
        } else {
            kernel<<<grid, Paths * 32, 0, stream>>>(input, ids, gate_up, shared_gu, mask, member,
                                                      storage.token_activation, x.ne[1], info, false,
                                                      missed);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto gate_sorted = [&]<class Codec, int Paths, int Fast>() {
        const int routes = x.ne[1] * S::top_k;
        const dim3 grid(S::intermediate, (routes + Paths - 1) / Paths);
        token_gate_up_sorted<S, Codec, GateUp, Paths, Fast><<<grid, Paths * 32, 0, stream>>>(
            input, ids, storage.route_perm, gate_up, storage.token_activation, routes);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto gate_codec = [&]<class Codec>() {
        if constexpr (!Routed) {
            gate.template operator()<Codec, 1, false, 1>();
        } else if constexpr (single) {
            gate.template operator()<Codec, Contributions, false, 1>();
        } else if constexpr (adaptive) {
            gate.template operator()<Codec, Shared ? 3 : 4, false, 1>();
        } else if (share_gate) {
            if constexpr (std::is_same_v<Codec, Q4Codec>) {
                const int routes = x.ne[1] * S::top_k;
                token_gate_up_shared<S, GateUp>
                    <<<dim3(S::intermediate, routes), 64, 0, stream>>>(
                        input, ids, storage.route_perm, gate_up, storage.token_activation, routes);
                CUDA_CHECK(cudaGetLastError());
            } else if (token_fast_enabled()) {
                gate.template operator()<Codec, Contributions, true, 1>();
            } else {
                gate.template operator()<Codec, Contributions, false, 1>();
            }
        } else if (dedup_gate) {
            if (token_fast_enabled()) {
                gate_sorted.template operator()<Codec, 4, true>();
            } else {
                gate_sorted.template operator()<Codec, 4, false>();
            }
        } else if (token_fast_enabled()) {
            // FAST defaults to Paths = Contributions (the whole route set of a token per block, as
            // in §162: 262k C8 measured 44-48 tok/s, while Paths=4 with the same prefetch body
            // only gave 36-39). NINFER_MOE_TOKEN_PATHS may still select another tiling (4 is the
            // only other instantiated one); everything else falls back to Contributions.
            const int fast_paths = token_paths_override() > 0 ? token_paths_override()
                                                               : Contributions;
            if (fast_paths == 4 && Contributions != 4) {
                gate.template operator()<Codec, 4, true, 1>();
            } else if (token_tight_enabled()) {
                // NINFER_MOE_TOKEN_TIGHT=1: __launch_bounds__(Paths*32, 6) -> 48 warps/SM.
                gate.template operator()<Codec, Contributions, true, 6>();
            } else if (token_fast_level() >= 2) {
                // NINFER_MOE_TOKEN_FAST=2: depth-2 software pipeline (two quads in flight).
                gate.template operator()<Codec, Contributions, 2, 1>();
            } else {
                gate.template operator()<Codec, Contributions, true, 1>();
            }
        } else {
            const int paths = token_paths_override() > 0 ? token_paths_override()
                                                         : plan.paths_per_block;
            switch (paths) {
            case 1:
                gate.template operator()<Codec, 1, false, 1>();
                break;
            case 3:
                gate.template operator()<Codec, 3, false, 1>();
                break;
            case 4:
                gate.template operator()<Codec, 4, false, 1>();
                break;
            default:
                gate.template operator()<Codec, Contributions, false, 1>();
                break;
            }
        }
    };
    if constexpr (!Routed) {
        gate_codec.template operator()<Q8Codec>();
    } else if constexpr (adaptive) {
        gate_codec.template operator()<Q4Codec>();
    } else if (profile.ffn.gate_up_type == QType::Q4_G64_FP16) {
        gate_codec.template operator()<Q4Codec>();
    } else {
        gate_codec.template operator()<Q8Codec>();
    }

    with_output(destination, epilogue, [&](auto output) {
        const auto finish = [&]<class Codec, int Rows, int Fast>() {
            const dim3 grid =
                adaptive ? dim3(5 * (S::hidden / 4)) : dim3(S::hidden / Rows, x.ne[1]);
            const auto kernel = token_down<S, Codec, Down, decltype(output), Routed, Shared,
                                           Masked, Rows, Traversal, Fast>;
            if constexpr (single) {
                CUDA_CHECK(pdl::launch_dependent({grid, dim3(Contributions * 32), 0, stream},
                                                 kernel, ids, alpha, down, shared_down, mask,
                                                 member, beta, storage.token_activation, output,
                                                 x.ne[1], info, hints));
            } else {
                kernel<<<grid, Contributions * 32, 0, stream>>>(
                    ids, alpha, down, shared_down, mask, member, beta, storage.token_activation,
                    output, x.ne[1], info, hints);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto codec = [&]<class Codec>() {
            if constexpr (single) {
                finish.template operator()<Codec, 1, false>();
            } else if constexpr (adaptive) {
                finish.template operator()<Codec, 4, false>();
            } else if (plan.output_rows == 2 && token_down_rows_override() == 4) {
                // Experiment: 4 output rows per block (same 8 route warps): halves the block count
                // and the FP32 activation re-reads; same per-row dot / reduce order.
                finish.template operator()<Codec, 4, false>();
            } else if (token_fast_enabled() && plan.output_rows == 2) {
                finish.template operator()<Codec, 2, true>();
            } else if (plan.output_rows == 1) {
                finish.template operator()<Codec, 1, false>();
            } else if (plan.output_rows == 2) {
                finish.template operator()<Codec, 2, false>();
            } else {
                finish.template operator()<Codec, 4, false>();
            }
        };
        if constexpr (!Routed) {
            codec.template operator()<Q8Codec>();
        } else if constexpr (adaptive) {
            if (profile.ffn.down_type == QType::Q5_G64_FP16) {
                codec.template operator()<Q5Codec>();
            } else {
                codec.template operator()<Q6Codec>();
            }
        } else {
            switch (profile.ffn.down_type) {
            case QType::Q5_G64_FP16:
                codec.template operator()<Q5Codec>();
                break;
            case QType::Q6_G64_FP16:
                codec.template operator()<Q6Codec>();
                break;
            default:
                codec.template operator()<Q8Codec>();
                break;
            }
        }
    });
}

} // namespace

void launch_token_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                         const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                         ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue epilogue,
                         Tensor& destination, const TokenPlan& plan, const ExpertStorage& storage,
                         const MoeExecutionHints& hints, CudaExecutionView execution,
                         std::uint32_t* missed, bool adaptive) {
    const auto run_shape = [&]<class Shape>() {
        const auto run = [&]<TokenTraversal Traversal>() {
            if (subset.kind == ExpertSubsetKind::None) {
                token_launch<Shape, PackedExpertMatrix, PackedExpertMatrix, false, true, false,
                             Traversal>(x, profile, {}, {}, {}, subset, shared, epilogue,
                                        destination, plan, storage, hints, execution, nullptr);
                return;
            }
            with_expert_addresses(experts, profile, [&](auto gu, auto down) {
                const auto invoke = [&]<bool Shared, bool Masked>() {
                    token_launch<Shape, decltype(gu), decltype(down), true, Shared, Masked,
                                 Traversal>(x, profile, gu, down, routes, subset, shared, epilogue,
                                            destination, plan, storage, hints, execution, missed);
                };
                if (shared) {
                    if (subset.kind == ExpertSubsetKind::All) {
                        invoke.template operator()<true, false>();
                    } else {
                        invoke.template operator()<true, true>();
                    }
                } else {
                    if (subset.kind == ExpertSubsetKind::All) {
                        invoke.template operator()<false, false>();
                    } else {
                        invoke.template operator()<false, true>();
                    }
                }
            });
        };
        if (adaptive) {
            run.template operator()<TokenTraversal::Adaptive>();
        } else if (plan.single_token) {
            run.template operator()<TokenTraversal::Single>();
        } else {
            run.template operator()<TokenTraversal::Token>();
        }
    };
    with_shape(shape_kind(profile), run_shape);
}

} // namespace ninfer::ops::detail::moe_cuda::groupwise_int
