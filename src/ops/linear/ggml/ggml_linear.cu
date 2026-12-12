// The GGML-encoded Linear: warp-per-row over the stored blocks, no dequantised copy of the weight.
//
// See ggml_gemv.cuh for the per-group decode and the invariants. This file is the launch: one warp
// per output row, `kWarpsPerBlock` rows per CTA, every column of the activation walked inside the same
// warp so the weight row is read once per launch rather than once per column.

#include "ops/linear/ggml/ggml_linear.h"

#include "core/device.h"
#include "core/ggml_types.h"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/host/kernel_census.h"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/ggml/ggml_gemv.cuh"

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail::ggml {
namespace {

constexpr int kWarpsPerBlock = 4;

// `type` is the dispatch index of the encoding (the same numbering the decode test uses).
__device__ __forceinline__ float row_of(int type, const std::uint8_t* row, const __nv_bfloat16* x,
                                        int k, int groups_per_block, int type_bytes) {
    switch (type) {
    case 0: return gemv_row<0>(row, x, k, groups_per_block, type_bytes);
    case 1: return gemv_row<1>(row, x, k, groups_per_block, type_bytes);
    case 2: return gemv_row<2>(row, x, k, groups_per_block, type_bytes);
    case 3: return gemv_row<3>(row, x, k, groups_per_block, type_bytes);
    case 4: return gemv_row<4>(row, x, k, groups_per_block, type_bytes);
    case 5: return gemv_row<5>(row, x, k, groups_per_block, type_bytes);
    case 6: return gemv_row<6>(row, x, k, groups_per_block, type_bytes);
    case 7: return gemv_row<7>(row, x, k, groups_per_block, type_bytes);
    case 8: return gemv_row<8>(row, x, k, groups_per_block, type_bytes);
    case 9: return gemv_row<9>(row, x, k, groups_per_block, type_bytes);
    case 10: return gemv_row<10>(row, x, k, groups_per_block, type_bytes);
    case 11: return gemv_row<11>(row, x, k, groups_per_block, type_bytes);
    }
    return 0.0f;
}

template <bool Accumulate>
__global__ void ggml_linear_kernel(const std::uint8_t* weights, const __nv_bfloat16* x,
                                   __nv_bfloat16* y, int k, int n, int columns, int row_bytes,
                                   int groups_per_block, int type_bytes, int type) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= n) { return; }
    const std::uint8_t* row = weights + std::size_t(warp) * std::size_t(row_bytes);
    const int lane          = threadIdx.x & 31;
    for (int column = 0; column < columns; ++column) {
        const float acc =
            row_of(type, row, x + std::size_t(column) * k, k, groups_per_block, type_bytes);
        if (lane == 0) {
            __nv_bfloat16* slot = y + std::size_t(warp) + std::size_t(column) * n;
            if constexpr (Accumulate) {
                *slot = __float2bfloat16(__bfloat162float(*slot) + acc);
            } else {
                *slot = __float2bfloat16(acc);
            }
        }
    }
}

// The dispatch index of each encoding. The order is this port's own; the tests name it too, so a
// mismatch shows up as a wrong number rather than as a silent success.
bool type_index_of(QType format, int& index) {
    switch (format) {
    case QType::GGML_Q4_K: index = 0; return true;
    case QType::GGML_Q5_K: index = 1; return true;
    case QType::GGML_Q6_K: index = 2; return true;
    case QType::GGML_Q2_0: index = 3; return true;
    case QType::GGML_IQ4_NL: index = 4; return true;
    case QType::GGML_IQ4_XS: index = 5; return true;
    case QType::GGML_IQ2_XXS: index = 6; return true;
    case QType::GGML_IQ2_XS: index = 7; return true;
    case QType::GGML_IQ2_S: index = 8; return true;
    case QType::GGML_IQ3_XXS: index = 9; return true;
    case QType::GGML_IQ3_S: index = 10; return true;
    case QType::GGML_Q8_0: index = 11; return true;
    default: return false;
    }
}

int type_index(QType format) {
    int index = -1;
    if (!type_index_of(format, index)) {
        throw std::invalid_argument("ggml linear: not a GGML block encoding");
    }
    return index;
}

struct Launch {
    const std::uint8_t* weight;
    const __nv_bfloat16* x;
    __nv_bfloat16* y;
    int k, n, columns, row_bytes, groups_per_block, type_bytes, type, grid;
};

// The geometry checks and launch shape both entries share; only the write differs.
Launch prepare(const Tensor& x, const Weight& w, Tensor& out) {
    const auto geometry = core::ggml_block_geometry(w.qtype);
    if (w.k <= 0 || w.n <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("ggml linear: empty geometry");
    }
    if (std::int64_t(w.k) % std::int64_t(geometry.block) != 0) {
        throw std::invalid_argument("ggml linear: K is not a whole number of encoded blocks");
    }
    if (w.qdata == nullptr) { throw std::invalid_argument("ggml linear: weight has no payload"); }
    // A group-wide lane assignment needs whole 32-value groups in every block.
    if (geometry.block % 32 != 0) {
        throw std::invalid_argument("ggml linear: block is not a multiple of 32 values");
    }
    Launch launch{};
    launch.weight           = static_cast<const std::uint8_t*>(w.qdata);
    launch.x                = static_cast<const __nv_bfloat16*>(x.data);
    launch.y                = static_cast<__nv_bfloat16*>(out.data);
    launch.k                = w.k;
    launch.n                = w.n;
    launch.columns          = x.ne[1];
    launch.groups_per_block = int(geometry.block) / 32;
    launch.row_bytes        = w.k / int(geometry.block) * int(geometry.type_bytes);
    launch.type_bytes       = int(geometry.type_bytes);
    launch.type             = type_index(w.qtype);
    launch.grid             = (w.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (std::getenv("NINFER_LINEAR_BYTES") != nullptr) {
        static std::atomic<unsigned long long> calls{0};
        static std::atomic<unsigned long long> bytes{0};
        static std::atomic<unsigned long long> bucket_calls[8];
        static std::atomic<unsigned long long> bucket_bytes[8];
        // P5.3: the n1536 bucket had zero calls in every census (no artifact linear has that
        // output width), so it is gone rather than kept as a dead diagnostic row.
        const int slot = launch.n == 512    ? 0
                         : launch.n == 640  ? 1
                         : launch.n == 2048 ? 2
                         : launch.n == 2560 ? 3
                         : launch.n == 6144 ? 4
                                            : 5;
        const unsigned long long call = ++calls;
        const unsigned long long one  = static_cast<unsigned long long>(launch.n) *
                                       static_cast<unsigned long long>(launch.row_bytes);
        const unsigned long long total = (bytes += one);
        ++bucket_calls[slot];
        bucket_bytes[slot] += one;
        if (call % 2000 == 0) {
            static const char* const names[8] = {"n512", "n640", "n2048", "n2560",
                                                 "n6144", "other", "-", "-"};
            std::fprintf(stderr, "[lin-bytes] calls=%llu bytes=%llu\n", call, total);
            for (int i = 0; i < 8; ++i) {
                if (bucket_calls[i].load() == 0) { continue; }
                std::fprintf(stderr, "  %-6s calls=%llu bytes=%llu\n", names[i],
                             bucket_calls[i].load(), bucket_bytes[i].load());
            }
        }
    }
    return launch;
}

// ---------------------------------------------------------------------------------------------
// ledger 115: the batched form of the same linears.
//
// The warp-per-row form above re-reads a row's whole encoded block sequence once per column: at 3493
// columns one 6144x2560 projection reads 7.9 MB of blocks 3493 times (27 GB) and lands at 244 GB/s.
// The price tag is per launch and per column, not per FLOP, which is why it did not move between the
// 4096 and the 1024 chunk widths (ledger 108 E).
//
// This path decodes each 32-value group exactly once into an int8 shadow (one scale per group, so an
// affine block's min/offset is already folded into the stored value) and then runs an ordinary
// int8 x int8 GEMM on `mma.sync m16n8k32` - the shape the expert kernels moved to in 107 and 114.
// A work item covers 64 output rows x 64 columns, so a staged weight tile is reused for 64 columns
// and the weight traffic per layer drops by 64x. Decode is untouched: the caller only comes here for
// prefill widths (>= 64 columns).
constexpr int kMmaRows    = 64;
constexpr int kMmaCols    = 64;
constexpr int kMmaThreads = 128;
constexpr int kMmaStage   = 128;                  // k values staged per step (4 groups of 32)
constexpr int kMmaPitch   = kMmaStage + 16;       // bytes per staged row; 16-aligned for ldmatrix
constexpr int kMmaGroups  = kMmaStage / 32;
constexpr int kStPitch    = kMmaCols + 8;         // bf16 columns per transposed tile row

// ledger 115: the shape cut between the two forms of the same linear.
//
// The same pattern the dense path already uses one directory over: a shape file with a finite
// ladder of column counts (ops/linear/fp8/shapes/n14336_k5120.cu:13-32 picks gemv / sliced-k / three
// mma tiles by `x.ne[1] <= ...`) and the MoE's named grouped-entry constant
// (ops/moe/ggml/ggml_experts.cu:49 `kGroupedFirstTokens = 47`, with the measurement in its comment).
// This is that constant for the batched ggml linear.
//
// The value is the smallest column count the sweep measured in favour of the batched form
// (ledger 115 C): 128 / 180 / 284 / 497 / 1582 / 3039 columns all prefer it (22.6 vs 20.9,
// 28.9 vs 25.6, 39.9 vs 34.5, 63.3 vs 48.1, 128.6 vs 79.7, 200.5 vs 103.0 tok/s). Two lower bounds
// stay on the streamed kernel: below one 64-column tile there is nothing to stage, and 64-127 was
// not measured, so it keeps the path it has today. Decode (1 column) never comes here.
constexpr int kMmaWideColumns = 128;

// The block decoders write float values for a whole block; this is the one place that names them.
template <int TYPE>
__device__ __forceinline__ void decode_block(const std::uint8_t* block, float* out) {
    if constexpr (TYPE == 0) {
        decode_q4_k(block, out);
    } else if constexpr (TYPE == 1) {
        decode_q5_k(block, out);
    } else if constexpr (TYPE == 2) {
        decode_q6_k(block, out);
    } else if constexpr (TYPE == 3) {
        decode_q2_0(block, out);
    } else if constexpr (TYPE == 4) {
        decode_iq4_nl(block, out);
    } else if constexpr (TYPE == 5) {
        decode_iq4_xs(block, out);
    } else if constexpr (TYPE == 6) {
        decode_iq2_xxs(block, out);
    } else if constexpr (TYPE == 7) {
        decode_iq2_xs(block, out);
    } else if constexpr (TYPE == 8) {
        decode_iq2_s(block, out);
    } else if constexpr (TYPE == 9) {
        decode_iq3_xxs(block, out);
    } else if constexpr (TYPE == 10) {
        decode_iq3_s(block, out);
    }
}

// One encoded block per thread: decode to float once, then round to int8 against the group's own
// largest magnitude (q8_0's rule, one scale per 32 values). Exact for the 4-bit families and a
// sub-0.5%-of-group-max rounding for the rest, which is the same order the expert path accepted.
template <int TYPE>
__global__ void requant_kernel(const std::uint8_t* weights, std::int8_t* q, float* scales, int n,
                               int k, int row_bytes, int type_bytes, int block_values,
                               int blocks_per_row, int groups_per_row) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n * blocks_per_row) { return; }
    const int row = index / blocks_per_row;
    const int blk = index - row * blocks_per_row;
    float values[kMaxBlockElements];
    decode_block<TYPE>(weights + std::size_t(row) * std::size_t(row_bytes) +
                           std::size_t(blk) * std::size_t(type_bytes),
                       values);
    const int groups = block_values / 32;
    for (int gi = 0; gi < groups; ++gi) {
        const float* src = values + 32 * gi;
        float amax       = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(src[j])); }
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        std::int8_t* dst = q + std::size_t(row) * std::size_t(k) + std::size_t(blk) * block_values +
                           std::size_t(gi) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = __float2int_rn(src[j] * inv);
            dst[j]      = static_cast<std::int8_t>(max(-127, min(127, v)));
        }
        scales[std::size_t(row) * std::size_t(groups_per_row) + std::size_t(blk) * groups + gi] =
            amax > 0.0f ? amax / 127.0f : 0.0f;
    }
}
// Ledger 285: same arithmetic as requant_kernel, staged through SHARED instead of a per-thread
// `float values[256]`. That array is 1 KiB a thread and cannot live in registers, so every call wrote
// it to local memory and read it back once a 32-value group - measured as the whole cost of the leg
// (requant_kernel: L2 72-88%, SM 2.5%, 56.9 ms a 4K prefill). Eight threads now own one encoded
// block: lane 0 decodes it into the cluster's shared slot, all eight quantise their own group from
// there. Total decode work is unchanged and the rounding is the same expression on the same values,
// so the 24-id gate must stay bit-exact.
constexpr int kRequantCluster     = 8;   // threads a block: one 32-value group each
constexpr int kRequantClusters    = 32;  // blocks a CTA (8 clusters x 32 = 256 threads)
constexpr int kRequantSmemThreads = kRequantCluster * kRequantClusters;

template <int TYPE>
__global__ void requant_kernel_smem(const std::uint8_t* weights, std::int8_t* q, float* scales,
                                    int n, int k, int row_bytes, int type_bytes, int block_values,
                                    int blocks_per_row, int groups_per_row) {
    __shared__ float sv[kRequantClusters][kMaxBlockElements];
    const int cluster = threadIdx.x / kRequantCluster;
    const int slot    = threadIdx.x % kRequantCluster;
    const int gb      = blockIdx.x * kRequantClusters + cluster;
    const int groups  = block_values / 32;
    const bool valid  = gb < n * blocks_per_row;
    const int row     = valid ? gb / blocks_per_row : 0;
    const int blk     = valid ? gb - row * blocks_per_row : 0;
    if (valid && slot == 0) {
        decode_block<TYPE>(weights + std::size_t(row) * std::size_t(row_bytes) +
                               std::size_t(blk) * std::size_t(type_bytes),
                           sv[cluster]);
    }
    __syncthreads();
    if (!valid || slot >= groups) { return; }
    const float* src = sv[cluster] + 32 * slot;
    float amax       = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(src[j])); }
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    std::int8_t* dst = q + std::size_t(row) * std::size_t(k) +
                       std::size_t(blk) * block_values + std::size_t(slot) * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int v = __float2int_rn(src[j] * inv);
        dst[j]      = static_cast<std::int8_t>(max(-127, min(127, v)));
    }
    scales[std::size_t(row) * std::size_t(groups_per_row) + std::size_t(blk) * groups + slot] =
        amax > 0.0f ? amax / 127.0f : 0.0f;
}

// Host side: pick the shared-staging form (NINFER_REQUANT_SMEM=1) or the historical per-thread one.
template <int TYPE>
void launch_requant(const std::uint8_t* weights, std::int8_t* q, float* scales, int n, int k,
                    int row_bytes, int type_bytes, int block_values, int blocks_per_row,
                    int groups_per_row, cudaStream_t stream) {
    // Default ON (ledger 285): bit-exact on the byte gates, 33.6% off the kernel. =0 keeps the old
    // per-thread form for an A/B on one binary.
    static const bool smem = [] {
        const char* v = std::getenv("NINFER_REQUANT_SMEM");
        return v == nullptr || v[0] != '0';
    }();
    if (smem && block_values == kMaxBlockElements) {
        const int blocks = n * blocks_per_row;
        const int grid   = (blocks + kRequantClusters - 1) / kRequantClusters;
        requant_kernel_smem<TYPE><<<grid, kRequantSmemThreads, 0, stream>>>(
            weights, q, scales, n, k, row_bytes, type_bytes, block_values, blocks_per_row,
            groups_per_row);
        return;
    }
    const int threads = 128;
    const int grid    = (n * blocks_per_row + threads - 1) / threads;
    requant_kernel<TYPE><<<grid, threads, 0, stream>>>(weights, q, scales, n, k, row_bytes,
                                                       type_bytes, block_values, blocks_per_row,
                                                       groups_per_row);
}

// ---------------------------------------------------------------------------------------------
// Ledger 289, single-point validation: dequantise the weight to bf16 once and let cuBLAS run the
// GEMM, which is what Strata does (prefill/gemm.cu: dequant_f16 -> Gemm::f16 -> cublasGemmEx with
// FP16 operands and COMPUTE_32F). `NINFER_LINEAR_CUBLAS=1` swaps the (requant -> int8 mma) leg for
// (dequant_bf16 -> cublasGemmEx); both are re-encoded per call, so the two arms read the weight the
// same number of times.
//
// The dequant keeps `requant_kernel_smem`'s shape - eight threads own one encoded block, lane 0
// decodes it into the cluster's shared slot, every lane converts its own 32 values - because the
// per-thread `float values[256]` form spills to local memory (ledger 285). The only change is the
// destination type: 32 bf16 = 64 B, flushed as four 16-byte stores (Strata's dequant_kernel measured
// the element-at-a-time store form at 18% of the row's bandwidth).
template <int TYPE>
__global__ void dequant_bf16_kernel(const std::uint8_t* weights, __nv_bfloat16* wbf, int n, int k,
                                    int row_bytes, int type_bytes, int block_values,
                                    int blocks_per_row) {
    __shared__ float sv[kRequantClusters][kMaxBlockElements];
    const int cluster = threadIdx.x / kRequantCluster;
    const int slot    = threadIdx.x % kRequantCluster;
    const int gb      = blockIdx.x * kRequantClusters + cluster;
    const int groups  = block_values / 32;
    const bool valid  = gb < n * blocks_per_row;
    const int row     = valid ? gb / blocks_per_row : 0;
    const int blk     = valid ? gb - row * blocks_per_row : 0;
    if (valid && slot == 0) {
        decode_block<TYPE>(weights + std::size_t(row) * std::size_t(row_bytes) +
                               std::size_t(blk) * std::size_t(type_bytes),
                           sv[cluster]);
    }
    __syncthreads();
    if (!valid || slot >= groups) { return; }
    const float* src = sv[cluster] + 32 * slot;
    __nv_bfloat16* dst = wbf + std::size_t(row) * std::size_t(k) +
                         std::size_t(blk) * block_values + std::size_t(slot) * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __align__(16) __nv_bfloat16 hv[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) { hv[t] = __float2bfloat16(src[8 * q + t]); }
        *reinterpret_cast<uint4*>(dst + 8 * q) = *reinterpret_cast<const uint4*>(hv);
    }
}

// The bf16 shadow of the weight: 2 bytes an element (the largest dense projection is 17.7 MiB of
// int8 codes, so 35.4 MiB here). One buffer for the process, same contract as `mma_shadow`.
__nv_bfloat16* bf16_shadow(std::size_t bytes, std::size_t* capacity) {
    static void* buffer = nullptr;
    static std::size_t cap = 0;
    static std::mutex guard;
    if (buffer != nullptr && bytes <= cap) {
        *capacity = cap;
        return reinterpret_cast<__nv_bfloat16*>(buffer);
    }
    std::lock_guard<std::mutex> lock(guard);
    if (buffer != nullptr && bytes <= cap) {
        *capacity = cap;
        return reinterpret_cast<__nv_bfloat16*>(buffer);
    }
    if (buffer != nullptr) {
        if (cudaFree(buffer) != cudaSuccess) {
            buffer = nullptr;
            cap    = 0;
            *capacity = 0;
            return nullptr;
        }
        buffer = nullptr;
        cap    = 0;
    }
    if (cudaMalloc(&buffer, bytes) != cudaSuccess) {
        buffer    = nullptr;
        cap       = 0;
        *capacity = 0;
        return nullptr;
    }
    cap       = bytes;
    *capacity = cap;
    return reinterpret_cast<__nv_bfloat16*>(buffer);
}

// One handle for the process: creating it inside the launch would serialise every call.
cublasHandle_t cublas_handle() {
    static cublasHandle_t handle = nullptr;
    static std::mutex guard;
    if (handle != nullptr) { return handle; }
    std::lock_guard<std::mutex> lock(guard);
    if (handle == nullptr) {
        cublasHandle_t made = nullptr;
        if (cublasCreate(&made) == CUBLAS_STATUS_SUCCESS) { handle = made; }
    }
    return handle;
}

// Ledger 288: dequant-bf16 + cuBLAS replaces (requant -> int8 mma) for the batched dense path.
// Default ON: the dense workload scores +24.7% with the PPL unchanged to six decimals (7.411904 on
// both arms); =0 keeps the int8 leg for an A/B on one binary.
bool linear_cublas_on() {
    static const bool on = [] {
        const char* env = std::getenv("NINFER_LINEAR_CUBLAS");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    return on;
}

// C[64 rows][64 columns] per item, one warp = 16 rows. A column tile of 64 is what makes the weight
// tile worth staging: the same 32-byte decode feeds 64 columns instead of one.
template <bool Accumulate>
__global__ void ggml_linear_mma_kernel(const std::int8_t* wq, const float* ws,
                                       const __nv_bfloat16* x, __nv_bfloat16* y, int k, int n,
                                       int columns) {
    // 16-byte alignment is not optional: ldmatrix and the int4 stage copies both address these
    // arrays, and a shared array of int8 defaults to byte alignment.
    __shared__ __align__(16) std::int8_t sa[kMmaRows * kMmaPitch];
    __shared__ __align__(16) std::int8_t sb[kMmaCols * kMmaPitch];
    __shared__ __align__(16) float sw[kMmaGroups * kMmaRows];
    __shared__ __align__(16) float sx[kMmaGroups * kMmaCols];
    __shared__ __align__(16) __nv_bfloat16 st[kMmaRows * kStPitch];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int row0   = blockIdx.y * kMmaRows;
    const int col0   = blockIdx.x * kMmaCols;
    const int groups_per_row = k / 32;

    const int g     = lane >> 2;
    const int c     = lane & 3;
    const int lm    = lane >> 3;
    const int l8    = lane & 7;
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);
    const int b_col = (lane & 7) + 8 * (lane >> 4);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) { acc[j][t] = 0.0f; }
    }

    for (int k0 = 0; k0 < k; k0 += kMmaStage) {
        const int kk      = min(kMmaStage, k - k0);
        const int chunks  = kk / 16;
        const int kgroups = kk / 32;

        // weights: int8 shadow, 16 bytes a thread
        for (int t = tid; t < kMmaRows * chunks; t += kMmaThreads) {
            const int r   = t / chunks;
            const int off = (t - r * chunks) * 16;
            int4 v        = make_int4(0, 0, 0, 0);
            if (row0 + r < n) {
                v = *reinterpret_cast<const int4*>(wq + std::size_t(row0 + r) * std::size_t(k) +
                                                   std::size_t(k0 + off));
            }
            *reinterpret_cast<int4*>(&sa[r * kMmaPitch + off]) = v;
        }
        for (int t = tid; t < kMmaRows * kgroups; t += kMmaThreads) {
            const int r = t / kgroups;
            const int gs = t - r * kgroups;
            sw[gs * kMmaRows + r] =
                (row0 + r < n)
                    ? ws[std::size_t(row0 + r) * std::size_t(groups_per_row) +
                         std::size_t(k0 / 32 + gs)]
                    : 0.0f;
        }
        // activation: quantise per (column, 32-value group) into the staged rows of B
        for (int t = tid; t < kMmaCols * kgroups; t += kMmaThreads) {
            const int col = t / kgroups;
            const int gs  = t - col * kgroups;
            float v[32];
            float window_scale = 0.0f;
            if (col0 + col < columns) {
                const __nv_bfloat16* p = x + std::size_t(col0 + col) * std::size_t(k) +
                                         std::size_t(k0) + std::size_t(32 * gs);
                const uint4* src = reinterpret_cast<const uint4*>(p);
                const uint4 a = src[0], b = src[1], cc = src[2], d = src[3];
                const unsigned words[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                                            cc.x, cc.y, cc.z, cc.w, d.x, d.y, d.z, d.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 pair =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
                    v[2 * j]     = pair.x;
                    v[2 * j + 1] = pair.y;
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
                window_scale = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                std::int8_t* dst = &sb[col * kMmaPitch + 32 * gs];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    dst[j] = static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(v[j] * inv))));
                }
            } else {
                *reinterpret_cast<int4*>(&sb[col * kMmaPitch + 32 * gs]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sb[col * kMmaPitch + 32 * gs + 16]) = make_int4(0, 0, 0, 0);
            }
            sx[gs * kMmaCols + col] = window_scale;
        }
        __syncthreads();

        for (int gs = 0; gs < kgroups; ++gs) {
            unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            common::ldmatrix_x4(
                a0, a1, a2, a3,
                static_cast<unsigned>(__cvta_generic_to_shared(
                    &sa[(16 * warp + a_row) * kMmaPitch + 32 * gs + a_kt])));
            const float wlo = sw[gs * kMmaRows + 16 * warp + g];
            const float whi = sw[gs * kMmaRows + 16 * warp + g + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned bf0 = 0, bf1 = 0;
                common::ldmatrix_x2(
                    bf0, bf1,
                    static_cast<unsigned>(__cvta_generic_to_shared(
                        &sb[(8 * j + l8) * kMmaPitch + 32 * gs + b_kt])));
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                common::mma_s8(d0, d1, d2, d3, a0, a1, a2, a3, bf0, bf1);
                const float s0 = sx[gs * kMmaCols + 8 * j + 2 * c];
                const float s1 = sx[gs * kMmaCols + 8 * j + 2 * c + 1];
                acc[j][0]      = fmaf(wlo * s0, float(d0), acc[j][0]);
                acc[j][1]      = fmaf(wlo * s1, float(d1), acc[j][1]);
                acc[j][2]      = fmaf(whi * s0, float(d2), acc[j][2]);
                acc[j][3]      = fmaf(whi * s1, float(d3), acc[j][3]);
            }
        }
        __syncthreads();
    }

    // The public output is [N,T] with N contiguous (include/ninfer/ops/linear.h:66), so the store is
    // y[row + column*n] - the transposed of the fragment tile. Writing the fragments straight out
    // would be 128 scattered 2-byte stores a warp per tile (column stride n), so the tile goes
    // through shared memory and leaves one column at a time: the 128 threads cover two 64-row
    // columns and each half-warp writes 128 contiguous bytes.
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int rt = 16 * warp + g + ((t < 2) ? 0 : 8);
            const int ct = 8 * j + 2 * c + (t & 1);
            st[rt * kStPitch + ct] = __float2bfloat16(acc[j][t]);
        }
    }
    __syncthreads();

    for (int index = tid; index < kMmaRows * kMmaCols; index += kMmaThreads) {
        const int rt  = index % kMmaRows;
        const int ct  = index / kMmaRows;
        const int row = row0 + rt;
        const int col = col0 + ct;
        if (row >= n || col >= columns) { continue; }
        __nv_bfloat16* slot = y + std::size_t(col) * std::size_t(n) + std::size_t(row);
        const __nv_bfloat16 value = st[rt * kStPitch + ct];
        if constexpr (Accumulate) {
            *slot = __float2bfloat16(__bfloat162float(*slot) + __bfloat162float(value));
        } else {
            *slot = value;
        }
    }
}

// V13 fusion: the weight is decoded into the A tile instead of into a global int8 shadow
// (ledger 256: that shadow round trip is 72-88% of L2). Stage=256 is one encoded block, so each
// block is decoded once per row per stage and the per-group amax quantiser is exactly the one
// requant_kernel applies - the 24-id gate has to stay bit-exact.
constexpr int kFuseStage  = 256;
constexpr int kFusePitch  = kFuseStage + 16;
constexpr int kFuseGroups = kFuseStage / 32;

template <bool Accumulate, int TYPE>
__global__ void ggml_linear_mma_fused_kernel(
    const std::uint8_t* wcode, int k, int n, int columns, int row_bytes, int type_bytes,
    int group_values, const __nv_bfloat16* x, __nv_bfloat16* y) {
    __shared__ __align__(16) std::int8_t sa[kMmaRows * kFusePitch];
    __shared__ __align__(16) std::int8_t sb[kMmaCols * kFusePitch];
    __shared__ __align__(16) float sw[kFuseGroups * kMmaRows];
    __shared__ __align__(16) float sx[kFuseGroups * kMmaCols];
    __shared__ __align__(16) __nv_bfloat16 st[kMmaRows * kStPitch];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * kMmaRows;
    const int col0 = blockIdx.x * kMmaCols;

    const int gm    = lane >> 2;
    const int cm    = lane & 3;
    const int lm    = lane >> 3;
    const int l8    = lane & 7;
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) { acc[j][t] = 0.0f; }
    }

    for (int k0 = 0; k0 < k; k0 += kFuseStage) {
        const int kk      = min(kFuseStage, k - k0);
        const int kgroups = kk / 32;

        // weights: one decode per (row, block), quantised per 32-value group - the same arithmetic
        // requant_kernel applies, without the global shadow. 64 threads own one row each; tid>=64
        // spends the same span on the activation tile below.
        for (int t = tid; t < kMmaRows; t += kMmaThreads) {
            const int r     = t;
            const int gbase = k0 / 32;
            if (row0 + r < n) {
                for (int g = 0; g < kgroups; g += group_values) {
                    const int blk = (gbase + g) / group_values;
                    const int gib = (gbase + g) - blk * group_values;
                    const std::uint8_t* bp =
                        wcode + std::size_t(row0 + r) * std::size_t(row_bytes) +
                        std::size_t(blk) * std::size_t(type_bytes);
                    float v[kMaxBlockElements];
                    decode_block<TYPE>(bp, v);
                    for (int u = 0; u < group_values; ++u) {
                        float amax = 0.0f;
#pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            amax = fmaxf(amax, fabsf(v[32 * (gib + u) + j]));
                        }
                        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                        std::int8_t* dst = &sa[r * kFusePitch + 32 * (g + u)];
#pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            dst[j] = static_cast<std::int8_t>(
                                max(-127, min(127, __float2int_rn(v[32 * (gib + u) + j] * inv))));
                        }
                        sw[(g + u) * kMmaRows + r] = amax > 0.0f ? amax / 127.0f : 0.0f;
                    }
                }
            } else {
                for (int g = 0; g < kgroups; ++g) {
                    *reinterpret_cast<int4*>(&sa[r * kFusePitch + 32 * g]) = make_int4(0, 0, 0, 0);
                    *reinterpret_cast<int4*>(&sa[r * kFusePitch + 32 * g + 16]) =
                        make_int4(0, 0, 0, 0);
                    sw[g * kMmaRows + r] = 0.0f;
                }
            }
        }

        for (int t = tid; t < kMmaCols * kgroups; t += kMmaThreads) {
            const int col = t / kgroups;
            const int gs  = t - col * kgroups;
            float v[32];
            float window_scale = 0.0f;
            if (col0 + col < columns) {
                const __nv_bfloat16* p = x + std::size_t(col0 + col) * std::size_t(k) +
                                         std::size_t(k0) + std::size_t(32 * gs);
                const uint4* src = reinterpret_cast<const uint4*>(p);
                const uint4 a = src[0], b = src[1], cc = src[2], d = src[3];
                const unsigned words[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                                            cc.x, cc.y, cc.z, cc.w, d.x, d.y, d.z, d.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 pair =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
                    v[2 * j]     = pair.x;
                    v[2 * j + 1] = pair.y;
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
                window_scale = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                std::int8_t* dst = &sb[col * kFusePitch + 32 * gs];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    dst[j] = static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(v[j] * inv))));
                }
            } else {
                *reinterpret_cast<int4*>(&sb[col * kFusePitch + 32 * gs]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sb[col * kFusePitch + 32 * gs + 16]) = make_int4(0, 0, 0, 0);
            }
            sx[gs * kMmaCols + col] = window_scale;
        }
        __syncthreads();

        for (int gs = 0; gs < kgroups; ++gs) {
            unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            common::ldmatrix_x4(
                a0, a1, a2, a3,
                static_cast<unsigned>(__cvta_generic_to_shared(
                    &sa[(16 * warp + a_row) * kFusePitch + 32 * gs + a_kt])));
            const float wlo = sw[gs * kMmaRows + 16 * warp + gm];
            const float whi = sw[gs * kMmaRows + 16 * warp + gm + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned bf0 = 0, bf1 = 0;
                common::ldmatrix_x2(
                    bf0, bf1,
                    static_cast<unsigned>(__cvta_generic_to_shared(
                        &sb[(8 * j + l8) * kFusePitch + 32 * gs + b_kt])));
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                common::mma_s8(d0, d1, d2, d3, a0, a1, a2, a3, bf0, bf1);
                const float s0 = sx[gs * kMmaCols + 8 * j + 2 * cm];
                const float s1 = sx[gs * kMmaCols + 8 * j + 2 * cm + 1];
                acc[j][0]      = fmaf(wlo * s0, float(d0), acc[j][0]);
                acc[j][1]      = fmaf(wlo * s1, float(d1), acc[j][1]);
                acc[j][2]      = fmaf(whi * s0, float(d2), acc[j][2]);
                acc[j][3]      = fmaf(whi * s1, float(d3), acc[j][3]);
            }
        }
        __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int rt = 16 * warp + gm + ((t < 2) ? 0 : 8);
            const int ct = 8 * j + 2 * cm + (t & 1);
            st[rt * kStPitch + ct] = __float2bfloat16(acc[j][t]);
        }
    }
    __syncthreads();

    for (int index = tid; index < kMmaRows * kMmaCols; index += kMmaThreads) {
        const int rt  = index % kMmaRows;
        const int ct  = index / kMmaRows;
        const int row = row0 + rt;
        const int col = col0 + ct;
        if (row >= n || col >= columns) { continue; }
        __nv_bfloat16* slot = y + std::size_t(col) * std::size_t(n) + std::size_t(row);
        const __nv_bfloat16 value = st[rt * kStPitch + ct];
        if constexpr (Accumulate) {
            *slot = __float2bfloat16(__bfloat162float(*slot) + __bfloat162float(value));
        } else {
            *slot = value;
        }
    }
}

// V13 (ledger 259): the symmetric families decoded as their own int8 codes with their own per-group
// scales. stage stays 128, so shared is the same 29.7 KB and occupancy stays at 25% - this is the
// shape that drops the requant shadow without the 48 KB / 2-CTA cost of the amax variant.
// Q4_K/Q5_K are excluded by construction (d*code - min cannot be expressed by an int8 mma).
constexpr int kCodeStage  = 128;
constexpr int kCodePitch  = kCodeStage + 16;
constexpr int kCodeGroups = kCodeStage / 32;

template <bool Accumulate, int TYPE>
__global__ void ggml_linear_mma_code_kernel(
    const std::uint8_t* wcode, int k, int n, int columns, int row_bytes, int type_bytes,
    int group_values, const __nv_bfloat16* x, __nv_bfloat16* y) {
    __shared__ __align__(16) std::int8_t sa[kMmaRows * kCodePitch];
    __shared__ __align__(16) std::int8_t sb[kMmaCols * kCodePitch];
    __shared__ __align__(16) float sw[kCodeGroups * kMmaRows];
    __shared__ __align__(16) float sx[kCodeGroups * kMmaCols];
    __shared__ __align__(16) __nv_bfloat16 st[kMmaRows * kStPitch];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * kMmaRows;
    const int col0 = blockIdx.x * kMmaCols;

    const int gm    = lane >> 2;
    const int cm    = lane & 3;
    const int lm    = lane >> 3;
    const int l8    = lane & 7;
    const int a_row = 8 * (lm & 1) + l8;
    const int a_kt  = 16 * (lm >> 1);
    const int b_kt  = 16 * ((lane >> 3) & 1);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) { acc[j][t] = 0.0f; }
    }

    for (int k0 = 0; k0 < k; k0 += kCodeStage) {
        const int kk      = min(kCodeStage, k - k0);
        const int kgroups = kk / 32;

        for (int t = tid; t < kMmaRows * kgroups; t += kMmaThreads) {
            const int r    = t / kgroups;
            const int gs   = t - r * kgroups;
            const int gidx = k0 / 32 + gs;
            std::int8_t q[32];
            float sc = 0.0f;
            if (row0 + r < n) {
                const int blk = gidx / group_values;
                const int gib = gidx - blk * group_values;
                const std::uint8_t* bp =
                    wcode + std::size_t(row0 + r) * std::size_t(row_bytes) +
                    std::size_t(blk) * std::size_t(type_bytes);
                decode_group_int8<TYPE>(bp, gib, q, sc);
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) { q[j] = 0; }
            }
            std::int8_t* dst = &sa[r * kCodePitch + 32 * gs];
            *reinterpret_cast<int4*>(dst)      = *reinterpret_cast<const int4*>(q);
            *reinterpret_cast<int4*>(dst + 16) = *reinterpret_cast<const int4*>(q + 16);
            sw[gs * kMmaRows + r] = sc;
        }

        for (int t = tid; t < kMmaCols * kgroups; t += kMmaThreads) {
            const int col = t / kgroups;
            const int gs  = t - col * kgroups;
            float v[32];
            float window_scale = 0.0f;
            if (col0 + col < columns) {
                const __nv_bfloat16* p = x + std::size_t(col0 + col) * std::size_t(k) +
                                         std::size_t(k0) + std::size_t(32 * gs);
                const uint4* src = reinterpret_cast<const uint4*>(p);
                const uint4 a = src[0], b = src[1], cc = src[2], d = src[3];
                const unsigned words[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                                            cc.x, cc.y, cc.z, cc.w, d.x, d.y, d.z, d.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 pair =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
                    v[2 * j]     = pair.x;
                    v[2 * j + 1] = pair.y;
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
                window_scale = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                std::int8_t* dst = &sb[col * kCodePitch + 32 * gs];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    dst[j] = static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(v[j] * inv))));
                }
            } else {
                *reinterpret_cast<int4*>(&sb[col * kCodePitch + 32 * gs]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sb[col * kCodePitch + 32 * gs + 16]) =
                    make_int4(0, 0, 0, 0);
            }
            sx[gs * kMmaCols + col] = window_scale;
        }
        __syncthreads();

        for (int gs = 0; gs < kgroups; ++gs) {
            unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            common::ldmatrix_x4(
                a0, a1, a2, a3,
                static_cast<unsigned>(__cvta_generic_to_shared(
                    &sa[(16 * warp + a_row) * kCodePitch + 32 * gs + a_kt])));
            const float wlo = sw[gs * kMmaRows + 16 * warp + gm];
            const float whi = sw[gs * kMmaRows + 16 * warp + gm + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned bf0 = 0, bf1 = 0;
                common::ldmatrix_x2(
                    bf0, bf1,
                    static_cast<unsigned>(__cvta_generic_to_shared(
                        &sb[(8 * j + l8) * kCodePitch + 32 * gs + b_kt])));
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                common::mma_s8(d0, d1, d2, d3, a0, a1, a2, a3, bf0, bf1);
                const float s0 = sx[gs * kMmaCols + 8 * j + 2 * cm];
                const float s1 = sx[gs * kMmaCols + 8 * j + 2 * cm + 1];
                acc[j][0]      = fmaf(wlo * s0, float(d0), acc[j][0]);
                acc[j][1]      = fmaf(wlo * s1, float(d1), acc[j][1]);
                acc[j][2]      = fmaf(whi * s0, float(d2), acc[j][2]);
                acc[j][3]      = fmaf(whi * s1, float(d3), acc[j][3]);
            }
        }
        __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int rt = 16 * warp + gm + ((t < 2) ? 0 : 8);
            const int ct = 8 * j + 2 * cm + (t & 1);
            st[rt * kStPitch + ct] = __float2bfloat16(acc[j][t]);
        }
    }
    __syncthreads();

    for (int index = tid; index < kMmaRows * kMmaCols; index += kMmaThreads) {
        const int rt  = index % kMmaRows;
        const int ct  = index / kMmaRows;
        const int row = row0 + rt;
        const int col = col0 + ct;
        if (row >= n || col >= columns) { continue; }
        __nv_bfloat16* slot = y + std::size_t(col) * std::size_t(n) + std::size_t(row);
        const __nv_bfloat16 value = st[rt * kStPitch + ct];
        if constexpr (Accumulate) {
            *slot = __float2bfloat16(__bfloat162float(*slot) + __bfloat162float(value));
        } else {
            *slot = value;
        }
    }
}

// Element-wise check hook (NINFER_LINEAR_MMA_CHECK): the same job through the streamed scalar kernel,
// then the max/mean error. Kept because the batched path rounds the activation to int8.
__global__ void compare_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, long long total,
                               float* out) {
    float local_max = 0.0f, local_abs = 0.0f, local_ref = 0.0f;
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(blockDim.x) * gridDim.x) {
        const float va = __bfloat162float(a[i]);
        const float vb = __bfloat162float(b[i]);
        local_max = fmaxf(local_max, fabsf(va - vb));
        local_abs += fabsf(va - vb);
        local_ref += fabsf(vb);
    }
    __shared__ float smax[256], sabs[256], sref[256];
    const int t = threadIdx.x;
    smax[t] = local_max;
    sabs[t] = local_abs;
    sref[t] = local_ref;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            smax[t] = fmaxf(smax[t], smax[t + s]);
            sabs[t] += sabs[t + s];
            sref[t] += sref[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicMax(reinterpret_cast<unsigned*>(&out[0]), __float_as_uint(smax[0]));
        atomicAdd(&out[1], sabs[0]);
        atomicAdd(&out[2], sref[0]);
    }
}

// Synthetic self-test of the batched core with no GGML encoding in the loop: the int8 shadow, the
// activation quantiser and the fragment mapping are all checked against a host dot. NINFER_LINEAR_MMA_CHECK=2
bool mma_selftest() {
    constexpr int n = 128, k = 128, cols = 128;
    constexpr int gpr = k / 32;
    std::vector<std::int8_t> hq(std::size_t(n) * k);
    std::vector<float> hs(std::size_t(n) * gpr);
    std::vector<std::uint16_t> hx(std::size_t(cols) * k);
    for (int r = 0; r < n; ++r) {
        for (int i = 0; i < k; ++i) { hq[std::size_t(r) * k + i] = std::int8_t((r * 7 + i * 13) % 31 - 15); }
        for (int g = 0; g < gpr; ++g) { hs[std::size_t(r) * gpr + g] = 0.011f * float(1 + (r + g) % 5); }
    }
    for (int t = 0; t < cols; ++t) {
        for (int i = 0; i < k; ++i) {
            const float v = 0.5f * std::sin(0.031f * float(i + 1) + 0.43f * float(t));
            const __nv_bfloat16 b = __float2bfloat16(v);
            hx[std::size_t(t) * k + i] = *reinterpret_cast<const std::uint16_t*>(&b);
        }
    }
    std::vector<float> want(std::size_t(n) * cols, 0.0f);
    for (int t = 0; t < cols; ++t) {
        for (int g = 0; g < gpr; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(__bfloat162float(
                                          *reinterpret_cast<const __nv_bfloat16*>(
                                              &hx[std::size_t(t) * k + 32 * g + j]))));
            }
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            const float sc  = amax > 0.0f ? amax / 127.0f : 0.0f;
            int qx[32];
            for (int j = 0; j < 32; ++j) {
                const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                    &hx[std::size_t(t) * k + 32 * g + j]));
                qx[j] = std::max(-127, std::min(127, int(std::lround(v * inv))));
            }
            for (int r = 0; r < n; ++r) {
                int acc = 0;
                for (int j = 0; j < 32; ++j) {
                    acc += int(hq[std::size_t(r) * k + 32 * g + j]) * qx[j];
                }
                want[std::size_t(t) * n + r] +=
                    float(acc) * hs[std::size_t(r) * gpr + g] * sc;
            }
        }
    }
    std::int8_t* dq = nullptr; float* ds = nullptr; __nv_bfloat16* dx = nullptr; __nv_bfloat16* dy = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dq), hq.size()));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ds), hs.size() * 4));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), hx.size() * 2));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), std::size_t(n) * cols * 2));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dy, 0, std::size_t(n) * cols * 2));
    const dim3 grid((cols + kMmaCols - 1) / kMmaCols, (n + kMmaRows - 1) / kMmaRows);
    ggml_linear_mma_kernel<false><<<grid, kMmaThreads>>>(dq, ds, dx, dy, k, n, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(std::size_t(n) * cols);
    CUDA_CHECK(cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost));
    // The kernel stores the public [N,T] layout: y[row + column*n].
    double worst = 0.0;
    int worst_at = -1;
    for (int t = 0; t < cols; ++t) {
        for (int r = 0; r < n; ++r) {
            const std::size_t i = std::size_t(t) * n + r;
            const double gv = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&got[i]));
            const double dv =
                std::fabs(gv - double(want[i])) / std::max(1e-6, std::fabs(double(want[i])));
            if (dv > worst) { worst = dv; worst_at = int(i); }
        }
    }
    std::fprintf(stderr, "[lin-selftest] worst_rel=%.6f at=%d (row %d col %d) got=%.6f want=%.6f\n",
                 worst, worst_at, worst_at % n, worst_at / n,
                 double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&got[worst_at]))),
                 want[worst_at]);
    for (int r = 0; r < 4; ++r) {
        const int rr = (r < 2) ? r : 8 + (r - 2);
        std::fprintf(stderr, "[lin-selftest] row%2d", rr);
        for (int t = 0; t < 4; ++t) {
            const int tt = (t < 2) ? t : 8 + (t - 2);
            const std::size_t at = std::size_t(tt) * n + rr;
            std::fprintf(stderr, "  c%d got %.5f want %.5f", tt,
                         double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&got[at]))),
                         double(want[at]));
        }
        std::fprintf(stderr, "\n");
    }
    std::fflush(stderr);
    cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
    return worst < 2e-2;
}

// The int8 shadow of the weight, grown on demand. One buffer for the process: the encoder is
// serialized on a stream, and the largest dense projection in this artifact needs 17.7 MiB.
std::int8_t* mma_shadow(std::size_t bytes, std::size_t* capacity) {
    static std::int8_t* buffer = nullptr;
    static std::size_t cap     = 0;
    static std::mutex guard;
    if (bytes <= cap) {
        *capacity = cap;
        return buffer;
    }
    std::lock_guard<std::mutex> lock(guard);
    if (bytes > cap) {
        if (buffer != nullptr) {
            if (cudaFree(buffer) != cudaSuccess) {
                buffer = nullptr;
                cap    = 0;
                *capacity = 0;
                return nullptr;
            }
        }
        buffer = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&buffer), bytes) != cudaSuccess) {
            buffer    = nullptr;
            cap       = 0;
            *capacity = 0;
            return nullptr;
        }
        cap = bytes;
    }
    *capacity = cap;
    return buffer;
}

bool linear_mma_on() {
    static const bool on = [] {
        const char* env = std::getenv("NINFER_LINEAR_MMA");
        return !(env != nullptr && env[0] == '0');
    }();
    return on;
}

// The cut is env-overridable so the sweep runs on one binary: NINFER_LINEAR_MMA_MIN_COLS=<columns>.
int mma_min_columns() {
    static const int value = [] {
        const char* env = std::getenv("NINFER_LINEAR_MMA_MIN_COLS");
        if (env != nullptr) {
            const int parsed = std::atoi(env);
            if (parsed > 0) { return parsed; }
        }
        return kMmaWideColumns;
    }();
    return value;
}

// Host side of the batched path: requantise, then one GEMM launch. Returns false when the shape or
// the environment asks for the streamed scalar kernel instead.
template <bool Accumulate>
bool launch_linear_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!linear_mma_on()) { return false; }
    const int columns = x.ne[1];
    const int cut     = mma_min_columns();
    if (columns < kMmaCols || columns < cut || w.n < 16 || w.k < 64) { return false; }
    // F16 is not one of the decoders this path names, and it has no block geometry either.
    if (!core::is_ggml_block(w.qtype) || w.qtype == QType::GGML_F16) { return false; }
    const auto geometry = core::ggml_block_geometry(w.qtype);
    const int block_values  = int(geometry.block);
    const int type_bytes    = int(geometry.type_bytes);
    const int blocks_per_row = w.k / block_values;
    if (blocks_per_row * block_values != w.k || block_values % 32 != 0) { return false; }
    const int groups_per_row = w.k / 32;

    std::size_t capacity = 0;
    static bool selftested = false;
    if (!selftested) {
        selftested = true;
        const char* mode = std::getenv("NINFER_LINEAR_MMA_CHECK");
        if (mode != nullptr && mode[0] == '2') { mma_selftest(); }
    }
    const bool check      = std::getenv("NINFER_LINEAR_MMA_CHECK") != nullptr;
    std::size_t need =
        std::size_t(w.n) * std::size_t(w.k) + std::size_t(w.n) * std::size_t(groups_per_row) * 4;
    if (check) { need += std::size_t(w.n) * std::size_t(columns) * 2; }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) { return false; }
    std::int8_t* base = mma_shadow(need, &capacity);
    if (base == nullptr || capacity < need) { return false; }
    std::int8_t* wq = base;
    float* ws       = reinterpret_cast<float*>(base + std::size_t(w.n) * std::size_t(w.k));

    const int type = type_index(w.qtype);
    const std::uint8_t* weight = static_cast<const std::uint8_t*>(w.qdata);
    const int blocks = w.n * blocks_per_row;

    // Ledger 289: the dequant-to-bf16 + cuBLAS leg, one point of validation (default off). The GEMM
    // is column-major and both operands are already k-major in memory, so it needs no transpose pass:
    // C(w.n x columns, ldc = w.n) = A(w.k x w.n, op T, lda = w.k) * B(w.k x columns, op N, ldb = w.k),
    // which is exactly W[n][k] x x[columns][k] written out as y[column][n].
    if (linear_cublas_on()) {
        cublasHandle_t handle = cublas_handle();
        if (handle == nullptr) { return false; }
        std::size_t bf_cap  = 0;
        const std::size_t bf_need = std::size_t(w.n) * std::size_t(w.k) * sizeof(__nv_bfloat16);
        __nv_bfloat16* wbf = bf16_shadow(bf_need, &bf_cap);
        if (wbf == nullptr || bf_cap < bf_need) { return false; }
        static const bool bf_note = [&] {
            std::fprintf(stderr, "[lin-cublas] n=%d k=%d columns=%d bf16 scratch=%.2f MiB\n", w.n,
                         w.k, columns, double(bf_need) / 1048576.0);
            std::fflush(stderr);
            return true;
        }();
        (void)bf_note;
        const int row_bytes = w.k / block_values * type_bytes;
        const int dgrid     = (blocks + kRequantClusters - 1) / kRequantClusters;
        kernel_census_note("ggml::dequant_bf16", 1, blocks);
#define NINFER_DEQUANT_BF16(T)                                                                      \
    case T:                                                                                         \
        dequant_bf16_kernel<T><<<dgrid, kRequantSmemThreads, 0, stream>>>(                           \
            weight, wbf, w.n, w.k, row_bytes, type_bytes, block_values, blocks_per_row);             \
        break
        switch (type) {
        NINFER_DEQUANT_BF16(0);
        NINFER_DEQUANT_BF16(1);
        NINFER_DEQUANT_BF16(2);
        NINFER_DEQUANT_BF16(3);
        NINFER_DEQUANT_BF16(4);
        NINFER_DEQUANT_BF16(5);
        NINFER_DEQUANT_BF16(6);
        NINFER_DEQUANT_BF16(7);
        NINFER_DEQUANT_BF16(8);
        NINFER_DEQUANT_BF16(9);
        NINFER_DEQUANT_BF16(10);
        default: return false;
        }
#undef NINFER_DEQUANT_BF16
        CUDA_CHECK(cudaGetLastError());
        if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) { return false; }
        const float alpha = 1.0f;
        const float beta  = Accumulate ? 1.0f : 0.0f;
        const cublasStatus_t gemm =
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, w.n, columns, w.k, &alpha, wbf,
                         CUDA_R_16BF, w.k, static_cast<const __nv_bfloat16*>(x.data), CUDA_R_16BF,
                         w.k, &beta, static_cast<__nv_bfloat16*>(out.data), CUDA_R_16BF, w.n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (gemm != CUBLAS_STATUS_SUCCESS) { return false; }
        return true;
    }

    // Ledger 259: which encodings the dense weights actually use, and how many bytes each carries.
    // Q4_K/Q5_K are the asymmetric ones (dequant is d*code - min), so they cannot feed an int8 mma
    // as "code + scale" without an epilogue correction; the other nine are symmetric. This line says
    // how much of the 96 ms requant is in each group before any of that is rewritten.
    if (std::getenv("NINFER_LINEAR_TYPES") != nullptr) {
        static std::uint64_t calls = 0, seen_bytes[11] = {}, seen_calls[11] = {};
        ++seen_calls[type];
        seen_bytes[type] += std::uint64_t(w.n) * std::uint64_t(w.k);
        if (++calls % 128 == 0) {
            std::fprintf(stderr, "[lin-types]");
            for (int i = 0; i < 11; ++i) {
                if (seen_calls[i] != 0) {
                    std::fprintf(stderr, " t%d=%llu/%lluMB", i,
                                 static_cast<unsigned long long>(seen_calls[i]),
                                 static_cast<unsigned long long>(seen_bytes[i] >> 20));
                }
            }
            std::fprintf(stderr, "\n");
        }
    }

    // V13 fusion (NINFER_LINEAR_FUSE=1): decode the weight straight into the GEMM's A tile instead
    // of writing a global int8 shadow and reading it back. Same per-group amax quantiser as
    // requant_kernel, so the 24-id gate stays bit-exact; default off until the A/B is recorded.
    static const bool fuse_weights = [] {
        const char* v = std::getenv("NINFER_LINEAR_FUSE");
        return v != nullptr && v[0] != '0';
    }();
    if (fuse_weights) {
        const int row_bytes    = w.k / block_values * type_bytes;
        const int group_values = block_values / 32;
        const dim3 grid((columns + kMmaCols - 1) / kMmaCols, (w.n + kMmaRows - 1) / kMmaRows);
#define NINFER_FUSE(T)                                                                     \
    do {                                                                                  \
        if constexpr (Accumulate) {                                                       \
            ggml_linear_mma_fused_kernel<true, T><<<grid, kMmaThreads, 0, stream>>>(       \
                weight, w.k, w.n, columns, row_bytes, type_bytes, group_values,            \
                static_cast<const __nv_bfloat16*>(x.data),                                \
                static_cast<__nv_bfloat16*>(out.data));                                    \
        } else {                                                                          \
            ggml_linear_mma_fused_kernel<false, T><<<grid, kMmaThreads, 0, stream>>>(      \
                weight, w.k, w.n, columns, row_bytes, type_bytes, group_values,            \
                static_cast<const __nv_bfloat16*>(x.data),                                \
                static_cast<__nv_bfloat16*>(out.data));                                    \
        }                                                                                 \
        CUDA_CHECK(cudaGetLastError());                                                   \
        return true;                                                                      \
    } while (0)
        switch (type) {
        case 0: NINFER_FUSE(0);
        case 1: NINFER_FUSE(1);
        case 2: NINFER_FUSE(2);
        case 3: NINFER_FUSE(3);
        case 4: NINFER_FUSE(4);
        case 5: NINFER_FUSE(5);
        case 6: NINFER_FUSE(6);
        case 7: NINFER_FUSE(7);
        case 8: NINFER_FUSE(8);
        case 9: NINFER_FUSE(9);
        case 10: NINFER_FUSE(10);
        default: break;
        }
#undef NINFER_FUSE
    }

    // V13 (ledger 259): the symmetric families feed the mma their own int8 codes + per-group scale.
    // Q4_K/Q5_K (asymmetric) and any other type stay on requant.
    static const bool code_weights = [] {
        const char* v = std::getenv("NINFER_LINEAR_CODE");
        return v != nullptr && v[0] != '0';
    }();
    if (code_weights && (type == 3 || type == 4 || type == 5 || type == 10)) {
        const int row_bytes    = w.k / block_values * type_bytes;
        const int group_values = block_values / 32;
        const dim3 grid((columns + kMmaCols - 1) / kMmaCols, (w.n + kMmaRows - 1) / kMmaRows);
#define NINFER_CODE(T)                                                                     \
    do {                                                                                  \
        if constexpr (Accumulate) {                                                       \
            ggml_linear_mma_code_kernel<true, T><<<grid, kMmaThreads, 0, stream>>>(         \
                weight, w.k, w.n, columns, row_bytes, type_bytes, group_values,            \
                static_cast<const __nv_bfloat16*>(x.data),                                \
                static_cast<__nv_bfloat16*>(out.data));                                    \
        } else {                                                                          \
            ggml_linear_mma_code_kernel<false, T><<<grid, kMmaThreads, 0, stream>>>(        \
                weight, w.k, w.n, columns, row_bytes, type_bytes, group_values,            \
                static_cast<const __nv_bfloat16*>(x.data),                                \
                static_cast<__nv_bfloat16*>(out.data));                                    \
        }                                                                                 \
        CUDA_CHECK(cudaGetLastError());                                                   \
        return true;                                                                      \
    } while (0)
        switch (type) {
        case 3: NINFER_CODE(3);
        case 4: NINFER_CODE(4);
        case 5: NINFER_CODE(5);
        case 10: NINFER_CODE(10);
        default: break;
        }
#undef NINFER_CODE
    }

#define NINFER_REQUANT(T)                                                                          \
    launch_requant<T>(weight, wq, ws, w.n, w.k, w.k / block_values * type_bytes, type_bytes,        \
                      block_values, blocks_per_row, groups_per_row, stream)
    switch (type) {
    case 0: NINFER_REQUANT(0); break;
    case 1: NINFER_REQUANT(1); break;
    case 2: NINFER_REQUANT(2); break;
    case 3: NINFER_REQUANT(3); break;
    case 4: NINFER_REQUANT(4); break;
    case 5: NINFER_REQUANT(5); break;
    case 6: NINFER_REQUANT(6); break;
    case 7: NINFER_REQUANT(7); break;
    case 8: NINFER_REQUANT(8); break;
    case 9: NINFER_REQUANT(9); break;
    case 10: NINFER_REQUANT(10); break;
    default: return false;
    }
#undef NINFER_REQUANT
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid((columns + kMmaCols - 1) / kMmaCols, (w.n + kMmaRows - 1) / kMmaRows);
    if (check) {
        CUDA_CHECK(cudaMemsetAsync(out.data, 0, std::size_t(w.n) * std::size_t(columns) * 2, stream));
    }
    ggml_linear_mma_kernel<Accumulate><<<grid, kMmaThreads, 0, stream>>>(
        wq, ws, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<__nv_bfloat16*>(out.data), w.k, w.n, columns);
    CUDA_CHECK(cudaGetLastError());
    if (check) {
        __nv_bfloat16* ref = reinterpret_cast<__nv_bfloat16*>(
            ws + std::size_t(w.n) * std::size_t(groups_per_row));
        Launch launch   = prepare(x, w, out);
        launch.y        = ref;
        ggml_linear_kernel<false><<<launch.grid, kWarpsPerBlock * 32, 0, stream>>>(
            launch.weight, launch.x, launch.y, launch.k, launch.n, launch.columns, launch.row_bytes,
            launch.groups_per_block, launch.type_bytes, launch.type);
        CUDA_CHECK(cudaGetLastError());
        float* stats = nullptr;
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stats), 4 * sizeof(float)));
        stats[0] = stats[1] = stats[2] = 0.0f;
        float* device_stats = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_stats), 4 * sizeof(float)));
        CUDA_CHECK(cudaMemsetAsync(device_stats, 0, 4 * sizeof(float), stream));
        const long long total = static_cast<long long>(w.n) * columns;
        compare_kernel<<<64, 256, 0, stream>>>(ref, static_cast<const __nv_bfloat16*>(out.data),
                                               total, device_stats);
        CUDA_CHECK(cudaMemcpyAsync(stats, device_stats, 4 * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        static std::uint64_t prints = 0;
        if (prints < 6) {
            ++prints;
            std::fprintf(stderr,
                         "[lin-check] n=%d k=%d T=%d type=%d max_abs_err=%.6f mean_abs_err=%.6f "
                         "mean|ref|=%.6f\n",
                         w.n, w.k, columns, type, double(stats[0]),
                         double(stats[1]) / double(total), double(stats[2]) / double(total));
            std::fflush(stderr);
        }
        if (prints == 1) {
            // [N,T]: row r, the first four columns, i.e. r + col*w.n.
            for (int r = 0; r < 16; ++r) {
                std::uint16_t hr[4], ho[4];
                for (int t = 0; t < 4; ++t) {
                    const std::size_t at = std::size_t(t) * std::size_t(w.n) + std::size_t(r);
                    CUDA_CHECK(cudaMemcpy(&hr[t], ref + at, 2, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&ho[t], static_cast<const __nv_bfloat16*>(out.data) + at,
                                          2, cudaMemcpyDeviceToHost));
                }
                std::fprintf(stderr,
                             "[lin-check] r=%2d ref %.5f %.5f %.5f %.5f | got %.5f %.5f %.5f %.5f\n",
                             r, double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&hr[0]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&hr[1]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&hr[2]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&hr[3]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&ho[0]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&ho[1]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&ho[2]))),
                             double(__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&ho[3]))));
            }
            std::fflush(stderr);
        }
        CUDA_CHECK(cudaFree(device_stats));
        CUDA_CHECK(cudaFreeHost(stats));
    }
    return true;
}

} // namespace

void launch_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    // port (sm_89): what one of these costs on the host. The per-token budget is 648 submissions and
    // the sum has to come out at the measured 75 ms, so the split between this call and everything
    // around it is the number that decides where the next change goes.
    static const bool timed = std::getenv("NINFER_LINEAR_TIMING") != nullptr;
    const auto t0          = std::chrono::steady_clock::now();
    if (launch_linear_mma<false>(x, w, out, stream)) {
        kernel_census_note("ggml::linear_mma", x.ne[1],
                           static_cast<unsigned>((w.n + kMmaRows - 1) / kMmaRows));
        return;
    }
    const auto launch = prepare(x, w, out);
    const auto t1     = std::chrono::steady_clock::now();
    kernel_census_note("ggml::linear", launch.columns, static_cast<unsigned>(launch.grid));
    ggml_linear_kernel<false><<<launch.grid, kWarpsPerBlock * 32, 0, stream>>>(
        launch.weight, launch.x, launch.y, launch.k, launch.n, launch.columns, launch.row_bytes,
        launch.groups_per_block, launch.type_bytes, launch.type);
    CUDA_CHECK(cudaGetLastError());
    if (timed) {
        const auto t2 = std::chrono::steady_clock::now();
        static double sum_prepare = 0.0, sum_launch = 0.0;
        static std::uint64_t calls = 0;
        sum_prepare += std::chrono::duration<double, std::micro>(t1 - t0).count();
        sum_launch += std::chrono::duration<double, std::micro>(t2 - t1).count();
        if (++calls % 512 == 0) {
            std::fprintf(stderr, "[lin] prepare=%.1fus launch=%.1fus per call (n=%d)\n",
                         sum_prepare / 512.0, sum_launch / 512.0, launch.n);
            std::fflush(stderr);
            sum_prepare = 0.0;
            sum_launch  = 0.0;
        }
    }
}

void launch_linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream) {
    if (launch_linear_mma<true>(x, w, residual_out, stream)) {
        kernel_census_note("ggml::linear_add_mma", x.ne[1],
                           static_cast<unsigned>((w.n + kMmaRows - 1) / kMmaRows));
        return;
    }
    const auto launch = prepare(x, w, residual_out);
    kernel_census_note("ggml::linear_add", launch.columns, static_cast<unsigned>(launch.grid));
    ggml_linear_kernel<true><<<launch.grid, kWarpsPerBlock * 32, 0, stream>>>(
        launch.weight, launch.x, launch.y, launch.k, launch.n, launch.columns, launch.row_bytes,
        launch.groups_per_block, launch.type_bytes, launch.type);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// A group of projections that read the same decode row in one launch: q/k/v/o of a mixer layer, or
// GDN's q/k/v/z. The concatenated output rows are dealt out to warps exactly as the single-matrix
// kernel deals its own rows out, and each warp finds its matrix by subtracting the row counts in
// order, so every output element sees the same `row_of` reduction and the same lane-0 bf16 store.
// The entries travel in the launch parameter block: a group costs one submission and no staging.
namespace {

constexpr int kMaxLinearGroup = 4;

struct LinearGroupEntry {
    const std::uint8_t* weight;
    __nv_bfloat16* y;
    int n;
    int row_bytes;
    int groups_per_block;
    int type_bytes;
    int type;
};

struct LinearGroupArgs {
    const __nv_bfloat16* x;
    int k;
    int count;
    int total_rows;
    LinearGroupEntry entries[kMaxLinearGroup];
};

__global__ void ggml_linear_group_kernel(LinearGroupArgs args) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= args.total_rows) { return; }
    int index = 0;
    int row   = warp;
    while (index + 1 < args.count && row >= args.entries[index].n) {
        row -= args.entries[index].n;
        ++index;
    }
    const LinearGroupEntry& entry = args.entries[index];
    const std::uint8_t* weight_row =
        entry.weight + std::size_t(row) * std::size_t(entry.row_bytes);
    const float acc =
        row_of(entry.type, weight_row, args.x, args.k, entry.groups_per_block, entry.type_bytes);
    if ((threadIdx.x & 31) == 0) { entry.y[std::size_t(row)] = __float2bfloat16(acc); }
}

} // namespace

bool launch_linear_group(const Tensor& x, const Weight* const* weights, Tensor* const* outs,
                         int count, cudaStream_t stream) {
    if (count <= 0 || count > kMaxLinearGroup || weights == nullptr || outs == nullptr) {
        return false;
    }
    // Decode only: one column means the store is y[row] and no column stride is involved.
    if (x.ne[1] != 1 || x.dtype != DType::BF16 || x.data == nullptr) { return false; }
    if (x.nb[0] != std::int64_t(sizeof(__nv_bfloat16))) { return false; }
    LinearGroupArgs args{};
    args.x     = static_cast<const __nv_bfloat16*>(x.data);
    args.count = count;
    int total_rows = 0;
    for (int i = 0; i < count; ++i) {
        const Weight& weight = *weights[i];
        const Tensor& out    = *outs[i];
        int type             = -1;
        if (!type_index_of(weight.qtype, type)) { return false; }
        if (weight.k <= 0 || weight.n <= 0 || weight.qdata == nullptr) { return false; }
        if (i == 0) {
            args.k = weight.k;
        } else if (weight.k != args.k) {
            return false;
        }
        const auto geometry = core::ggml_block_geometry(weight.qtype);
        if (args.k % int(geometry.block) != 0 || geometry.block % 32 != 0) { return false; }
        if (out.dtype != DType::BF16 || out.data == nullptr || out.ne[0] != weight.n ||
            out.ne[1] != 1 || out.nb[0] != std::int64_t(sizeof(__nv_bfloat16))) {
            return false;
        }
        LinearGroupEntry& entry = args.entries[i];
        entry.weight           = static_cast<const std::uint8_t*>(weight.qdata);
        entry.y                = static_cast<__nv_bfloat16*>(out.data);
        entry.n                = weight.n;
        entry.row_bytes        = weight.k / int(geometry.block) * int(geometry.type_bytes);
        entry.groups_per_block = int(geometry.block) / 32;
        entry.type_bytes       = int(geometry.type_bytes);
        entry.type             = type;
        total_rows += weight.n;
    }
    args.total_rows = total_rows;
    if (total_rows <= 0) { return false; }
    const int grid = (total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_census_note("ggml::linear_group", x.ne[1], static_cast<unsigned>(total_rows));
    ggml_linear_group_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------
// The shared-expert tail: SiLU(gate * x) * (up * x) and (down * act) folded onto the residual.
//
// Both entries are the warp-per-row launch above with one more thing in the lane-0 epilogue, so the
// arithmetic each output row sees - the `row_of` reduction over the stored blocks, the bf16 rounding
// of the projection, the fp32 SiLU and the fp32 scaled add - is the same arithmetic the separate
// kernels perform. That is what makes the pair a drop-in rather than a tolerance: the only thing
// removed is the trip through global memory between them.
namespace {

// One warp owns output row `warp` of both the gate and the up projection, so the activation row is
// read once and SiLU(gate)*up is written straight out. Every lane runs both reductions before lane 0
// stores, exactly as the two separate GEMVs do.
__global__ void ggml_swiglu_pair_kernel(const std::uint8_t* gate_weights,
                                        const std::uint8_t* up_weights,
                                        const __nv_bfloat16* x, __nv_bfloat16* act, int k, int n,
                                        int columns, int gate_row_bytes, int gate_groups,
                                        int gate_type_bytes, int gate_type, int up_row_bytes,
                                        int up_groups, int up_type_bytes, int up_type) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= n) { return; }
    const std::uint8_t* gate_row = gate_weights + std::size_t(warp) * std::size_t(gate_row_bytes);
    const std::uint8_t* up_row   = up_weights + std::size_t(warp) * std::size_t(up_row_bytes);
    const int lane               = threadIdx.x & 31;
    for (int column = 0; column < columns; ++column) {
        const __nv_bfloat16* input = x + std::size_t(column) * k;
        const float gate = row_of(gate_type, gate_row, input, k, gate_groups, gate_type_bytes);
        const float up   = row_of(up_type, up_row, input, k, up_groups, up_type_bytes);
        if (lane == 0) {
            // The stored form of each projection is its bf16 rounding; SiLU multiplies those, so the
            // rounding is applied here rather than skipped.
            const float gate_bf16 = __bfloat162float(__float2bfloat16(gate));
            const float up_bf16   = __bfloat162float(__float2bfloat16(up));
            act[std::size_t(warp) + std::size_t(column) * n] = __float2bfloat16(silu(gate_bf16) * up_bf16);
        }
    }
}

// The down projection with the residual fold in the same lane-0 epilogue. The separate path writes
// bf16(term), then adds `coefficient[column] * float(term)` to the residual; both roundings are kept
// so the stored residual is bit-identical.
__global__ void ggml_linear_scaled_add_kernel(const std::uint8_t* weights, const __nv_bfloat16* x,
                                              __nv_bfloat16* residual, int k, int n, int columns,
                                              int row_bytes, int groups_per_block, int type_bytes,
                                              int type, const float* coefficient) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= n) { return; }
    const std::uint8_t* row = weights + std::size_t(warp) * std::size_t(row_bytes);
    const int lane          = threadIdx.x & 31;
    for (int column = 0; column < columns; ++column) {
        const float acc = row_of(type, row, x + std::size_t(column) * k, k, groups_per_block, type_bytes);
        if (lane == 0) {
            __nv_bfloat16* slot = residual + std::size_t(warp) + std::size_t(column) * n;
            const float term    = __bfloat162float(__float2bfloat16(acc));
            *slot = __float2bfloat16(__bfloat162float(*slot) + coefficient[column] * term);
        }
    }
}

// The whole shared-expert tail as one cooperative launch: the gate/up/SiLU phase for every
// intermediate row, a grid-wide barrier, then the down projection folded onto the residual. Both
// phases are the device code of the two kernels above, so the per-row reductions, the bf16 rounding
// of each projection and the fp32 epilogues are unchanged; the barrier replaces the trip through
// global memory between the phases, and one submission replaces two.
//
// Both phases walk their rows with a grid stride, so the launch size is a cost decision rather than a
// correctness one: fewer blocks means a cheaper grid barrier, at the price of more rows per warp.
__global__ void ggml_swiglu_pair_tail_kernel(
    const std::uint8_t* gate_weights, const std::uint8_t* up_weights,
    const std::uint8_t* down_weights, const __nv_bfloat16* x, __nv_bfloat16* act,
    __nv_bfloat16* residual, int hidden, int intermediate, int out_rows, int columns,
    int gate_row_bytes, int gate_groups, int gate_type_bytes, int gate_type, int up_row_bytes,
    int up_groups, int up_type_bytes, int up_type, int down_row_bytes, int down_groups,
    int down_type_bytes, int down_type, const float* coefficient, int write) {
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * (blockDim.x >> 5);
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    for (int row = warp; row < intermediate; row += warps) {
        const std::uint8_t* gate_row = gate_weights + std::size_t(row) * std::size_t(gate_row_bytes);
        const std::uint8_t* up_row   = up_weights + std::size_t(row) * std::size_t(up_row_bytes);
        for (int column = 0; column < columns; ++column) {
            const __nv_bfloat16* input = x + std::size_t(column) * hidden;
            const float gate = row_of(gate_type, gate_row, input, hidden, gate_groups, gate_type_bytes);
            const float up   = row_of(up_type, up_row, input, hidden, up_groups, up_type_bytes);
            if (lane == 0) {
                const float gate_bf16 = __bfloat162float(__float2bfloat16(gate));
                const float up_bf16   = __bfloat162float(__float2bfloat16(up));
                act[std::size_t(row) + std::size_t(column) * intermediate] =
                    __float2bfloat16(silu(gate_bf16) * up_bf16);
            }
        }
    }
    cooperative_groups::this_grid().sync();
    for (int row = warp; row < out_rows; row += warps) {
        const std::uint8_t* down_row = down_weights + std::size_t(row) * std::size_t(down_row_bytes);
        for (int column = 0; column < columns; ++column) {
            const float acc = row_of(down_type, down_row, act + std::size_t(column) * intermediate,
                                     intermediate, down_groups, down_type_bytes);
            if (lane == 0) {
                __nv_bfloat16* slot = residual + std::size_t(row) + std::size_t(column) * out_rows;
                const float term    = __bfloat162float(__float2bfloat16(acc));
                // write form: the caller guarantees the slot starts at zero, so this is the same
                // value as the accumulate form while letting a caller that skipped the fill run.
                *slot = write ? __float2bfloat16(coefficient[column] * term)
                              : __float2bfloat16(__bfloat162float(*slot) + coefficient[column] * term);
            }
        }
    }
}

// The geometry checks `prepare` performs, for a projection whose output is not the one being written.
int row_bytes_of(const Weight& w, const core::GgmlBlockGeometry& geometry) noexcept {
    return w.k / int(geometry.block) * int(geometry.type_bytes);
}

} // namespace

bool launch_swiglu_pair(const Tensor& x, const Weight& gate, const Weight& up, Tensor& act,
                        cudaStream_t stream) {
    // Decode widths only: a prefill launch would walk the columns one at a time in this form, and the
    // batched path owns those widths.
    if (x.ne[1] != 1 || x.data == nullptr) { return false; }
    if (gate.k <= 0 || gate.n <= 0 || up.n != gate.n || up.k != gate.k) { return false; }
    if (gate.qdata == nullptr || up.qdata == nullptr) { return false; }
    if (!core::is_ggml_block(gate.qtype) || !core::is_ggml_block(up.qtype)) { return false; }
    if (act.dtype != DType::BF16 || act.data == nullptr || act.ne[0] != gate.n) { return false; }
    const auto gate_geometry = core::ggml_block_geometry(gate.qtype);
    const auto up_geometry   = core::ggml_block_geometry(up.qtype);
    if (std::int64_t(gate.k) % std::int64_t(gate_geometry.block) != 0 ||
        std::int64_t(up.k) % std::int64_t(up_geometry.block) != 0) {
        return false;
    }
    if (gate_geometry.block % 32 != 0 || up_geometry.block % 32 != 0) { return false; }
    const int grid = (gate.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_census_note("ggml::swiglu_pair", x.ne[1], static_cast<unsigned>(grid));
    ggml_swiglu_pair_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(gate.qdata),
        static_cast<const std::uint8_t*>(up.qdata), static_cast<const __nv_bfloat16*>(x.data),
        static_cast<__nv_bfloat16*>(act.data), gate.k, gate.n, x.ne[1],
        row_bytes_of(gate, gate_geometry), int(gate_geometry.block) / 32,
        int(gate_geometry.type_bytes), type_index(gate.qtype), row_bytes_of(up, up_geometry),
        int(up_geometry.block) / 32, int(up_geometry.type_bytes), type_index(up.qtype));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool launch_linear_scaled_add(const Tensor& x, const Weight& w, const Tensor& coefficient,
                              Tensor& residual_out, cudaStream_t stream) {
    if (x.ne[1] != 1 || x.data == nullptr || residual_out.data == nullptr) { return false; }
    if (w.qdata == nullptr || w.k <= 0 || w.n <= 0) { return false; }
    if (!core::is_ggml_block(w.qtype)) { return false; }
    if (residual_out.dtype != DType::BF16 || residual_out.ne[0] != w.n) { return false; }
    if (coefficient.dtype != DType::FP32 || coefficient.data == nullptr) { return false; }
    if (coefficient.ne[0] < x.ne[1]) { return false; }
    const auto geometry = core::ggml_block_geometry(w.qtype);
    if (std::int64_t(w.k) % std::int64_t(geometry.block) != 0) { return false; }
    if (geometry.block % 32 != 0) { return false; }
    const int grid = (w.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_census_note("ggml::linear_scaled_add", x.ne[1], static_cast<unsigned>(grid));
    ggml_linear_scaled_add_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const __nv_bfloat16*>(x.data),
        static_cast<__nv_bfloat16*>(residual_out.data), w.k, w.n, x.ne[1],
        row_bytes_of(w, geometry), int(geometry.block) / 32, int(geometry.type_bytes),
        type_index(w.qtype), static_cast<const float*>(coefficient.data));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool launch_swiglu_pair_tail(const Tensor& x, const Weight& gate, const Weight& up,
                             const Weight& down, const Tensor& coefficient, Tensor& act,
                             Tensor& residual_out, cudaStream_t stream, bool write) {
    if (x.ne[1] != 1 || x.data == nullptr || residual_out.data == nullptr) { return false; }
    if (gate.k <= 0 || gate.n <= 0 || up.n != gate.n || up.k != gate.k) { return false; }
    if (down.k != gate.n || down.n <= 0) { return false; }
    if (gate.qdata == nullptr || up.qdata == nullptr || down.qdata == nullptr) { return false; }
    if (!core::is_ggml_block(gate.qtype) || !core::is_ggml_block(up.qtype) ||
        !core::is_ggml_block(down.qtype)) {
        return false;
    }
    if (act.dtype != DType::BF16 || act.data == nullptr || act.ne[0] != gate.n) { return false; }
    if (residual_out.dtype != DType::BF16 || residual_out.ne[0] != down.n) { return false; }
    if (coefficient.dtype != DType::FP32 || coefficient.data == nullptr) { return false; }
    if (coefficient.ne[0] < x.ne[1]) { return false; }
    const auto gate_geometry = core::ggml_block_geometry(gate.qtype);
    const auto up_geometry   = core::ggml_block_geometry(up.qtype);
    const auto down_geometry = core::ggml_block_geometry(down.qtype);
    if (std::int64_t(gate.k) % std::int64_t(gate_geometry.block) != 0 ||
        std::int64_t(up.k) % std::int64_t(up_geometry.block) != 0 ||
        std::int64_t(down.k) % std::int64_t(down_geometry.block) != 0) {
        return false;
    }
    if (gate_geometry.block % 32 != 0 || up_geometry.block % 32 != 0 ||
        down_geometry.block % 32 != 0) {
        return false;
    }
    // The grid barrier needs every block of this launch co-resident. The occupancy is asked once and
    // the launch is refused (the caller keeps the two-launch pair) rather than left to hang.
    const int gate_blocks = (gate.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int down_blocks = (down.n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    static const int resident_blocks = [] {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        int multiprocessors = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
        int per_multiprocessor = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_multiprocessor, ggml_swiglu_pair_tail_kernel, kWarpsPerBlock * 32, 0));
        return multiprocessors * per_multiprocessor;
    }();
    // Smallest grid that still lets both phases cover their rows without a huge co-resident footprint:
    // the barrier is the whole extra cost of this form, so it is paid on the narrower phase.
    int grid = std::min(gate_blocks, down_blocks);
    grid = std::min(grid, resident_blocks);
    if (grid <= 0) { return false; }
    kernel_census_note("ggml::swiglu_pair_tail", x.ne[1], static_cast<unsigned>(grid));
    cudaLaunchAttribute cooperative{};
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(static_cast<unsigned>(grid));
    config.blockDim         = dim3(kWarpsPerBlock * 32);
    config.dynamicSmemBytes = 0;
    config.stream           = stream;
    config.attrs            = &cooperative;
    config.numAttrs         = 1;
    CUDA_CHECK(cudaLaunchKernelEx(
        &config, ggml_swiglu_pair_tail_kernel, static_cast<const std::uint8_t*>(gate.qdata),
        static_cast<const std::uint8_t*>(up.qdata), static_cast<const std::uint8_t*>(down.qdata),
        static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(act.data),
        static_cast<__nv_bfloat16*>(residual_out.data), gate.k, gate.n, down.n, x.ne[1],
        row_bytes_of(gate, gate_geometry), int(gate_geometry.block) / 32,
        int(gate_geometry.type_bytes), type_index(gate.qtype), row_bytes_of(up, up_geometry),
        int(up_geometry.block) / 32, int(up_geometry.type_bytes), type_index(up.qtype),
        row_bytes_of(down, down_geometry), int(down_geometry.block) / 32,
        int(down_geometry.type_bytes), type_index(down.qtype),
        static_cast<const float*>(coefficient.data), write ? 1 : 0));
    return true;
}

} // namespace ninfer::ops::detail::ggml
