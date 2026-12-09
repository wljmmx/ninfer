// The Q5/Q6 folded gate/up SwiGLU's decode shape (T=1): a fused row GEMV.
//
// The folded MMA route is a prefill-shaped kernel (one column means a [64 x 8] tile whose whole
// point is reuse across columns). At T=1 the only reuse is the *single* activation row, so the
// route reads the same 500 MB of gate/up rows through a tensor-core pipeline that has no work to
// amortise its (dequant -> shared -> MMA) stages; on the 27B q56 artifact it is 47% of decode time.
//
// This kernel is the q4 route's decode shape for the high-bit codecs: each warp owns one output
// row's gate and up dots (the two rows are kIntermediate apart in the packed parent), stages the
// activation row once per CTA, and streams each row's codes+high+scales plane through a cp.async
// pipeline. Per (row, group) the decode is the same five/six-bit sign-extended value the MMA atom
// materialises, and the accumulation order is lane -> group -> warp reduce, so the product is the
// folded kernel's bf16 result for T=1 (verified by the token ids of the 27B q56 gate).
#include "core/weight.h"
#include "ops/linear_swiglu/q5/q5_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/q6/q6_linear_swiglu_kernels.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kK           = 5120;
constexpr int kIntermediate = 17408;
constexpr int kGroupK      = 64;
constexpr int kGroups      = kK / kGroupK;            // 80
constexpr int kCodeBytes   = 32;                      // packed 4-bit codes per group
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads  = kWarpsPerBlock * 32;
constexpr int kPairsPerBlock = kWarpsPerBlock;
constexpr int kGroupsPerTile = 8;
constexpr int kTiles         = kGroups / kGroupsPerTile;   // 10
constexpr int kStages        = 2;
constexpr int kPrefetch      = kStages - 1;
constexpr int kXVecs         = kK / 8;                // x as uint4 (8 bf16 each)

template <int HB> struct Codec;
template <> struct Codec<8> {  // Q5: one high bit per value, five-bit magnitude
    static constexpr int kHighBytes = 8;
    static constexpr int kBits      = 5;
};
template <> struct Codec<16> { // Q6: two high bits per value, six-bit magnitude
    static constexpr int kHighBytes = 16;
    static constexpr int kBits      = 6;
};

// Stage one tile (kGroupsPerTile groups) of one row's codes/high/scales. The three destination
// arrays are flat [bank][vec] blocks; lane < 32 covers the code plane (one 16-byte chunk each), the
// high plane takes its own lanes and the 16-byte scale chunk one. Bank 0 is gate, bank 1 is up.
template <int HB>
__device__ __forceinline__ void issue_tile(uint4* __restrict__ s_code, uint4* __restrict__ s_high,
                                           uint4* __restrict__ s_scale,
                                           const std::uint8_t* __restrict__ gate_code,
                                           const std::uint8_t* __restrict__ gate_high,
                                           const std::uint8_t* __restrict__ gate_scale,
                                           const std::uint8_t* __restrict__ up_code,
                                           const std::uint8_t* __restrict__ up_high,
                                           const std::uint8_t* __restrict__ up_scale, int tile,
                                           int lane) {
    constexpr int kCodeVecs = kGroupsPerTile * kCodeBytes / 16;   // 16
    constexpr int kHighVecs = Codec<HB>::kHighBytes;              // 8 or 16
    const int g0 = tile * kGroupsPerTile;
    // A tile of 8 groups is only 16 code vectors, so lanes past that own nothing: copying from all
    // 32 lanes would write past the tile (into the next plane's shared rows) and read past the row.
    if (lane < kCodeVecs) {
        pipe_copy<16>(&s_code[lane],
                      reinterpret_cast<const uint4*>(gate_code + g0 * kCodeBytes) + lane);
        pipe_copy<16>(&s_code[kCodeVecs + lane],
                      reinterpret_cast<const uint4*>(up_code + g0 * kCodeBytes) + lane);
    }
    if (lane < kHighVecs) {
        pipe_copy<16>(&s_high[lane],
                      reinterpret_cast<const uint4*>(gate_high + g0 * kHighVecs) + lane);
        pipe_copy<16>(&s_high[kHighVecs + lane],
                      reinterpret_cast<const uint4*>(up_high + g0 * kHighVecs) + lane);
    }
    if (lane < 1) {
        pipe_copy<16>(&s_scale[lane],
                      reinterpret_cast<const uint4*>(gate_scale + g0 * 2) + lane);
        pipe_copy<16>(&s_scale[2 + lane],
                      reinterpret_cast<const uint4*>(up_scale + g0 * 2) + lane);
    }
    pipe_commit();
}

// One (row, group) decode: the lane's two consecutive values, sign-extended exactly as the MMA atom
// does it (five-bit: (v ^ 0x10) - 0x10; six-bit: (v ^ 0x20) - 0x20), scaled by the group's fp16 scale.
template <int HB>
__device__ __forceinline__ void decode_pair(const std::uint8_t* __restrict__ code_tile,
                                            const std::uint8_t* __restrict__ high_tile,
                                            const std::uint16_t* __restrict__ scale_tile,
                                            int tile_group, int lane, float& w0, float& w1) {
    const std::uint8_t packed = code_tile[tile_group * kCodeBytes + lane];
    const float scale = __half2float(__ushort_as_half(scale_tile[tile_group]));
    if constexpr (HB == 8) {
        const std::uint8_t high = high_tile[tile_group * 8 + (lane >> 2)];
        const int shift        = (lane & 3) * 2;
        const int q0 = ((static_cast<int>(packed & 0x0fu) | (((high >> shift) & 1) << 4)) ^ 0x10) - 0x10;
        const int q1 = ((static_cast<int>(packed >> 4) | (((high >> (shift + 1)) & 1) << 4)) ^ 0x10) - 0x10;
        w0 = static_cast<float>(q0) * scale;
        w1 = static_cast<float>(q1) * scale;
    } else {
        const std::uint8_t high = high_tile[tile_group * 16 + (lane >> 1)];
        const int shift        = (lane & 1) * 4;
        const int q0 = ((static_cast<int>(packed & 0x0fu) | (((high >> shift) & 3) << 4)) ^ 0x20) - 0x20;
        const int q1 = ((static_cast<int>(packed >> 4) | (((high >> (shift + 2)) & 3) << 4)) ^ 0x20) - 0x20;
        w0 = static_cast<float>(q0) * scale;
        w1 = static_cast<float>(q1) * scale;
    }
}

template <int HB>
__global__ void q56_gemv_pair_kernel(const __nv_bfloat16* __restrict__ x,
                                     const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ high,
                                     const std::uint8_t* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out) {
    constexpr int kCodeVecs = kGroupsPerTile * kCodeBytes / 16;
    constexpr int kHighVecs = Codec<HB>::kHighBytes;
    __shared__ __align__(16) __nv_bfloat16 x_sh[kK];
    __shared__ uint4 code_tile[kWarpsPerBlock][kStages][2][kCodeVecs];
    __shared__ uint4 high_tile[kWarpsPerBlock][kStages][2][kHighVecs];
    __shared__ uint4 scale_tile[kWarpsPerBlock][kStages][2][2];

    auto* x_sh_v    = reinterpret_cast<uint4*>(x_sh);
    const auto* x_g = reinterpret_cast<const uint4*>(x);
    for (int i = static_cast<int>(threadIdx.x); i < kXVecs; i += static_cast<int>(blockDim.x)) {
        x_sh_v[i] = x_g[i];
    }
    __syncthreads();

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int row    = static_cast<int>(blockIdx.x) * kPairsPerBlock + warp;
    const int kg_row = kGroups;

    const std::uint8_t* gate_code  = codes + static_cast<std::int64_t>(row) * kg_row * kCodeBytes;
    const std::uint8_t* gate_high  = high + static_cast<std::int64_t>(row) * kg_row * kHighVecs;
    const std::uint8_t* gate_scale = scales + static_cast<std::int64_t>(row) * kg_row * 2;
    const std::int64_t up_row      = row + kIntermediate;
    const std::uint8_t* up_code  = codes + up_row * kg_row * kCodeBytes;
    const std::uint8_t* up_high  = high + up_row * kg_row * kHighVecs;
    const std::uint8_t* up_scale = scales + up_row * kg_row * 2;
    const auto* x2                = reinterpret_cast<const __nv_bfloat162*>(x_sh);

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        issue_tile<HB>(&code_tile[warp][p][0][0], &high_tile[warp][p][0][0],
                       &scale_tile[warp][p][0][0], gate_code, gate_high, gate_scale, up_code,
                       up_high, up_scale, p, lane);
    }
#pragma unroll 1
    for (int tile = 0; tile < kTiles; ++tile) {
        const int fetch = tile + kPrefetch;
        if (fetch < kTiles) {
            const int buf = fetch % kStages;
            issue_tile<HB>(&code_tile[warp][buf][0][0], &high_tile[warp][buf][0][0],
                           &scale_tile[warp][buf][0][0], gate_code, gate_high, gate_scale,
                           up_code, up_high, up_scale, fetch, lane);
        } else {
            pipe_commit();
        }
        pipe_wait<kPrefetch>();
        __syncwarp();

        const int buf                    = tile % kStages;
        const auto* gate_code_tile       = reinterpret_cast<const std::uint8_t*>(code_tile[warp][buf][0]);
        const auto* up_code_tile         = reinterpret_cast<const std::uint8_t*>(code_tile[warp][buf][1]);
        const auto* gate_high_tile       = reinterpret_cast<const std::uint8_t*>(high_tile[warp][buf][0]);
        const auto* up_high_tile         = reinterpret_cast<const std::uint8_t*>(high_tile[warp][buf][1]);
        const auto* gate_scale_tile      = reinterpret_cast<const std::uint16_t*>(scale_tile[warp][buf][0]);
        const auto* up_scale_tile        = reinterpret_cast<const std::uint16_t*>(scale_tile[warp][buf][1]);
#pragma unroll
        for (int tile_group = 0; tile_group < kGroupsPerTile; ++tile_group) {
            float gw0 = 0.0f, gw1 = 0.0f, uw0 = 0.0f, uw1 = 0.0f;
            decode_pair<HB>(gate_code_tile, gate_high_tile, gate_scale_tile, tile_group, lane, gw0,
                            gw1);
            decode_pair<HB>(up_code_tile, up_high_tile, up_scale_tile, tile_group, lane, uw0, uw1);
            const int k0    = (tile * kGroupsPerTile + tile_group) * kGroupK + lane * 2;
            const float2 xv = __bfloat1622float2(x2[k0 >> 1]);
            gate_acc = fmaf(gw0, xv.x, gate_acc);
            gate_acc = fmaf(gw1, xv.y, gate_acc);
            up_acc   = fmaf(uw0, xv.x, up_acc);
            up_acc   = fmaf(uw1, xv.y, up_acc);
        }
        __syncwarp();
    }

    gate_acc = warp_reduce_sum(gate_acc);
    up_acc   = warp_reduce_sum(up_acc);
    if (lane == 0) { out[row] = __float2bfloat16_rn(silu(gate_acc) * up_acc); }
}

template <int HB>
void launch_checked(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                    const char* name) {
    if (w.n != 2 * kIntermediate || w.k != kK || w.padded_shape[1] != kK || out.ne[0] != kIntermediate ||
        x.ne[1] != 1 || x.ne[0] != kK) {
        throw std::invalid_argument(std::string(name) + ": shape is not the 27B MLP decode shape");
    }
    const int grid = kIntermediate / kPairsPerBlock;
    q56_gemv_pair_kernel<HB><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.qhigh),
        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void q56_linear_swiglu_gemv_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    if (w.qtype == QType::Q5_G64_FP16) {
        launch_checked<8>(x, w, out, stream, "q5 linear_swiglu GEMV");
    } else if (w.qtype == QType::Q6_G64_FP16) {
        launch_checked<16>(x, w, out, stream, "q6 linear_swiglu GEMV");
    } else {
        throw std::invalid_argument("q56 linear_swiglu GEMV: weight is neither Q5_K nor Q6_K");
    }
}

} // namespace ninfer::ops::detail
