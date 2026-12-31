// Tree-16 PLE per-node convolution + next-block norm (task-51).
//
// Correctness-first device route for the eager tree verify rectangle: each CTA owns one
// (column, stream, batch row); the nine-column convolution source is resolved through the node's
// ancestor chain rather than the contiguous column prefix, so sibling nodes never read each
// other's records and no intermediate node writes the persistent history pool. The host reference
// and the source-mapping contract live in models/common/text_arch/ple/tree.h.
#include "tree16_ple.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int kPleTreeStreams = 4;
constexpr int kPleTreeHistory = 9;
constexpr int kPleTreeMaxColumns = 16;
constexpr int kPleTreeBlock = 256;

void check(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "tree16 ple kernel %s: %s\n", what, cudaGetErrorString(error));
        throw std::runtime_error(std::string("tree16 ple kernel ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

__device__ __forceinline__ float tree16_ple_silu(float x) { return x / (1.0f + expf(-x)); }

template <int Block>
__device__ float tree16_ple_block_sum(float value, float* shared) {
    constexpr int kWarps = Block / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    if (lane == 0) shared[warp] = value;
    __syncthreads();
    if (warp == 0) {
        float total = lane < kWarps ? shared[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, offset);
        if (lane == 0) shared[0] = total;
    }
    __syncthreads();
    const float result = shared[0];
    __syncthreads();
    return result;
}

__global__ void df2_tree16_ple_conv_norm_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ kernel, const __nv_bfloat16* __restrict__ history,
    const __nv_bfloat16* __restrict__ records, const __nv_bfloat16* __restrict__ norm,
    const std::int32_t* __restrict__ parents, const std::int32_t* __restrict__ valid_nodes,
    const std::int32_t* __restrict__ slots, __nv_bfloat16* __restrict__ updated,
    __nv_bfloat16* __restrict__ normalized, int features, int channels, int columns, int batch,
    int slots_count, float epsilon) {
    __shared__ float shared[kPleTreeBlock / 32];
    const int job = blockIdx.x;
    const int stream = job % kPleTreeStreams;
    const int column = (job / kPleTreeStreams) % columns;
    const int row = job / (kPleTreeStreams * columns);
    if (row >= batch) { return; }
    const std::int64_t out_base =
        std::int64_t(stream) * features +
        std::int64_t(channels) * (std::int64_t(column) + std::int64_t(columns) * row);
    const int live = valid_nodes[row];
    const int slot = slots[row];
    const bool active = column < live && slot >= 0 && slot < slots_count;

    // Resolve the node's ancestor chain (depth 0 = root column 0 .. depth = column's depth).
    int chain[kPleTreeMaxColumns];
    int count = 0;
    if (active) {
        int current = column;
        while (current >= 0) {
            if (count >= kPleTreeMaxColumns) {
                count = -1;
                break;
            }
            chain[count++] = current;
            const std::int32_t parent = parents[std::int64_t(row) * columns + current];
            if (parent < 0) {
                if (current != 0) { count = -1; }
                break;
            }
            if (parent >= current) {
                count = -1;
                break;
            }
            current = parent;
        }
        if (count < 1 || chain[count - 1] != 0) { count = -1; }
    }
    if (!active || count < 1) {
        for (int d = threadIdx.x; d < features; d += kPleTreeBlock) {
            const std::int64_t off = out_base + d;
            updated[off] = __float2bfloat16_rn(0.0f);
            normalized[off] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    // Collected node-first; reverse so chain[depth] is the column at that depth.
    for (int i = 0; i < count / 2; ++i) {
        const int swap = chain[i];
        chain[i] = chain[count - 1 - i];
        chain[count - 1 - i] = swap;
    }
    const int depth = count - 1;
    std::int64_t source[kPleTreeStreams];
    bool from_history[kPleTreeStreams];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int k = depth - 9 + tap * 3;
        if (k < 0) {
            from_history[tap] = true;
            source[tap] = k + 9;
        } else {
            from_history[tap] = false;
            source[tap] = chain[k];
        }
    }
    const int channel_base = stream * features;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < features; d += kPleTreeBlock) {
        const int c = channel_base + d;
        const std::int64_t off = out_base + d;
        float conv = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            float n = 0.0f;
            if (from_history[tap]) {
                const std::int64_t at =
                    std::int64_t(c) +
                    std::int64_t(channels) *
                        (source[tap] + std::int64_t(kPleTreeHistory) * slot);
                n = __bfloat162float(history[at]);
            } else {
                const std::int64_t at =
                    std::int64_t(c) +
                    std::int64_t(channels) * (source[tap] + std::int64_t(columns) * row);
                n = __bfloat162float(records[at]);
            }
            const float weight =
                __bfloat162float(kernel[std::int64_t(c) + std::int64_t(channels) * tap]);
            conv = fmaf(weight, n, conv);
        }
        const float r = __bfloat162float(residual[off]);
        const float g = __bfloat162float(gated[off]);
        const __nv_bfloat16 y = __float2bfloat16_rn(r + g + tree16_ple_silu(conv));
        updated[off] = y;
        const float yf = __bfloat162float(y);
        sum = fmaf(yf, yf, sum);
    }
    const float total = tree16_ple_block_sum<kPleTreeBlock>(sum, shared);
    const float inverse = rsqrtf(total / static_cast<float>(features) + epsilon);
    for (int d = threadIdx.x; d < features; d += kPleTreeBlock) {
        const int c = channel_base + d;
        const std::int64_t off = out_base + d;
        const float y = __bfloat162float(updated[off]);
        const float gain = __bfloat162float(norm[c]);
        normalized[off] = __float2bfloat16_rn(y * inverse * (1.0f + gain));
    }
}

} // namespace

void df2_tree16_ple_conv_add_norm(const void* residual, const void* gated, const void* kernel,
                                  const void* history, const void* records, const void* norm,
                                  const std::int32_t* parents, const std::int32_t* valid_nodes,
                                  const std::int32_t* slots, void* updated, void* normalized,
                                  int features, int channels, int columns, int batch,
                                  int slots_count, float epsilon, void* stream) {
    if (features < 1 || channels != features * kPleTreeStreams || columns < 1 ||
        columns > kPleTreeMaxColumns || batch < 1 || batch > 8 || slots_count < 1) {
        throw std::invalid_argument("df2_tree16_ple_conv_add_norm: shape out of range");
    }
    if (!(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("df2_tree16_ple_conv_add_norm: invalid epsilon");
    }
    if (residual == nullptr || gated == nullptr || kernel == nullptr || history == nullptr ||
        records == nullptr || norm == nullptr || parents == nullptr || valid_nodes == nullptr ||
        slots == nullptr || updated == nullptr || normalized == nullptr) {
        throw std::invalid_argument("df2_tree16_ple_conv_add_norm: null argument");
    }
    const int jobs = columns * batch * kPleTreeStreams;
    df2_tree16_ple_conv_norm_kernel<<<jobs, kPleTreeBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(residual), static_cast<const __nv_bfloat16*>(gated),
        static_cast<const __nv_bfloat16*>(kernel), static_cast<const __nv_bfloat16*>(history),
        static_cast<const __nv_bfloat16*>(records), static_cast<const __nv_bfloat16*>(norm),
        parents, valid_nodes, slots, static_cast<__nv_bfloat16*>(updated),
        static_cast<__nv_bfloat16*>(normalized), features, channels, columns, batch, slots_count,
        epsilon);
    check("df2_tree16_ple_conv_add_norm");
}

} // namespace strata::kernels
