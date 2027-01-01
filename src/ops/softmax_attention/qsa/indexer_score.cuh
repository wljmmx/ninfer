#pragma once

#include "ops/softmax_attention/qsa/indexer_arguments.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::qsa {

__device__ __forceinline__ int indexer_swizzle(int row, int d) { return d ^ ((row & 7) << 3); }

template <int QueryTile, bool VectorCache, bool Streamed = false, bool Quantized = false,
          bool Quantized4 = false, bool QuantizedFp8 = false>
__global__ __launch_bounds__((QueryTile > 16 ? QueryTile * 8 : 128)) void indexer_score_mma_kernel(
    const __grid_constant__ IndexerArguments a) {
    static_assert(QueryTile == 4 || QueryTile == 8 || QueryTile == 16 || QueryTile == 32);
    static_assert(!Quantized || Streamed);
    static_assert(!Quantized4 || Streamed);
    static_assert(!QuantizedFp8 || Streamed);
    constexpr int Threads   = QueryTile > 16 ? QueryTile * 8 : 128;
    constexpr int KeyGroups = QueryTile > 16 ? 1 : 16 / QueryTile;
    constexpr int WarpKeys  = kIndexerKeyTile / KeyGroups;
    constexpr int NTiles    = WarpKeys / 8;
    __shared__ IndexerScoreJobs jobs;
    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    auto* qs = shared;
    auto* ks = qs + QueryTile * 4 * 128;
    if (!jobs.build<QueryTile, kIndexerKeyTile>(a)) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int per_row  = (a.width + QueryTile - 1) / QueryTile;
    int previous_group = -1;
    for (int job = blockIdx.x; job < jobs.prefix[jobs.groups]; job += gridDim.x) {
        const int group = jobs.group_for(job), b = group / per_row;
        const int q0     = (group % per_row) * QueryTile;
        const int g0     = (job - jobs.prefix[group]) * kIndexerKeyTile;
        const int length = jobs.tile_visible(a, b, q0, QueryTile);
        // The compact index row is constant for every key block of this batch row; hoist the
        // mapping (and its multiply) out of the key-tile loop.
        const std::int64_t index_row_base = a.index_row_base(a.table_rows[b]);
        for (int chunk = tid; group != previous_group && chunk < QueryTile * 4 * 16;
             chunk += Threads) {
            const int row = chunk / 16, d = (chunk % 16) * 8;
            const int t = q0 + row / 4, slot = b * a.width + t;
            auto* dst = qs + row * 128 + indexer_swizzle(row, d);
            if (t < a.width && a.visible(slot) > a.selected) {
                const auto* src = a.query + a.column(slot) * 512 + (row % 4) * 128 + d;
                cp_async<16, Cache::cg>(dst, src);
            } else
                store_vec(dst, make_int4(0, 0, 0, 0));
        }
        previous_group = group;
        for (int chunk = tid; chunk < kIndexerKeyTile * 16; chunk += Threads) {
            const int row = chunk / 16, d = (chunk % 16) * 8;
            auto* dst = ks + row * 128 + indexer_swizzle(row, d);
            if (g0 + row < length) {
                if constexpr (Quantized4) {
                    const std::int64_t block = index_row_base + (g0 + row);
                    const float scale = a.key_scales[block * 4 + (d >> 5)];
                    const auto* src = a.keys + block * 64 + d / 2;
                    const std::uint32_t packed =
                        *reinterpret_cast<const std::uint32_t*>(src);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int nibble = int((packed >> (4 * j)) & 0xFu);
                        const int q      = (nibble & 8) ? nibble - 16 : nibble;
                        dst[j]           = __float2bfloat16_rn(static_cast<float>(q) * scale);
                    }
                } else if constexpr (Quantized) {
                    const std::int64_t block = index_row_base + (g0 + row);
                    const float scale = a.key_scales[block];
                    const auto* src = reinterpret_cast<const std::int8_t*>(a.keys) + block * 128 + d;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        dst[j] = __float2bfloat16_rn(static_cast<float>(src[j]) * scale);
                } else if constexpr (QuantizedFp8) {
                    const std::int64_t block = index_row_base + (g0 + row);
                    const float scale = a.key_scales[block];
                    const auto* src = a.keys + block * 128 + d;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        dst[j] = __float2bfloat16_rn(common::decode_e4m3(src[j]) * scale);
                } else {
                    const __nv_bfloat16* src = nullptr;
                    if constexpr (Streamed)
                        src = a.keys + (index_row_base + (g0 + row)) * 128 + d;
                    else
                        src = a.key_at<false>(b, g0 + row) + d;
                    if constexpr (VectorCache)
                        cp_async<16, Cache::cg>(dst, src);
                    else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) dst[j] = src[j];
                    }
                }
            } else
                store_vec(dst, make_int4(0, 0, 0, 0));
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        float acc[NTiles][4]{};
        const int qr = (warp / KeyGroups) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int qc = (lane >> 4) * 8;
        const int kr = (warp % KeyGroups) * WarpKeys + (lane & 7), kc = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(qs + qr * 128 + indexer_swizzle(qr, step * 16 + qc)));
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                unsigned bf[2];
                const int row = kr + nt * 8;
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(ks + row * 128 + indexer_swizzle(row, step * 16 + kc)));
                mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], af[0], af[1], af[2], af[3],
                         bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float value = fmaxf(acc[nt][j], 0.0F);
                value += __shfl_xor_sync(0xffffffffu, value, 4);
                value += __shfl_xor_sync(0xffffffffu, value, 8);
                const int row = (warp / KeyGroups) * 16 + lane / 4 + (j / 2) * 8;
                const int t = q0 + row / 4, slot = b * a.width + t;
                const int g = g0 + (warp % KeyGroups) * WarpKeys + nt * 8 + (lane % 4) * 2 + j % 2;
                if (row % 4 == 0 && t < a.width && a.visible(slot) > a.selected &&
                    g < a.visible(slot))
                    a.scores[std::int64_t(slot) * a.columns + g] = value;
            }
        __syncthreads();
    }
}

// NINFER_QSA_SCORE_KTILE=1 (Quantized int8, Streamed, batch == 1, QueryTile == 32):
// key-tile-major prototype. A CTA owns a pair of 64-key tiles; it dequantizes those two
// K tiles once into shared (2 x 16 KB) and loops over a span of query-tile groups,
// reloading Q for each group (Q is reused across both K tiles). Old kernel: one CTA per
// (group, key tile), so the same K tile was loaded/dequantized 8x (once per group) and Q
// was loaded once per key tile. Shared: Q 32 KB + K 2x16 KB = 64 KB. Every per-query
// dot/MMA step order, ReLU and score write condition is identical to the old kernel;
// only which CTA computes a score changes. K rows beyond a group's own visible length
// may be loaded (max over the window), but score writes are still gated by
// visible(slot), so no written score changes.
__global__ __launch_bounds__(256) void indexer_score_ktile_int8_kernel(
    const __grid_constant__ IndexerArguments a, int gchunks, int group_span) {
    constexpr int QueryTile = 32;
    constexpr int KeyTile   = kIndexerKeyTile;
    constexpr int Threads   = 256;
    constexpr int NTiles    = KeyTile / 8;
    __shared__ IndexerScoreJobs jobs;
    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    auto* qs = shared;
    auto* ks = qs + QueryTile * 4 * 128; // two KeyTile buffers follow
    if (!jobs.build<QueryTile, KeyTile>(a)) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int per_row = (a.width + QueryTile - 1) / QueryTile;
    const int groups  = per_row; // batch == 1 on this path
    const int pair    = blockIdx.x / gchunks;
    const int gchunk  = blockIdx.x % gchunks;
    const int g_begin = gchunk * group_span;
    const int g_end   = min(groups, g_begin + group_span);
    if (g_begin >= groups) return;
    const int max_length = jobs.tile_visible(a, 0, (per_row - 1) * QueryTile, QueryTile);
    const int max_tiles  = (max_length + KeyTile - 1) / KeyTile;
    const int kt0        = pair * 2;
    if (kt0 >= max_tiles) return;
    const std::int64_t index_row_base = a.index_row_base(a.table_rows[0]);
    for (int i = tid; i < 2 * KeyTile * 16; i += Threads) {
        const int tt  = i / (KeyTile * 16);
        const int rem = i % (KeyTile * 16);
        const int row = rem / 16, d = (rem % 16) * 8;
        const int kt  = kt0 + tt;
        auto* dst = ks + tt * (KeyTile * 128) + row * 128 + indexer_swizzle(row, d);
        if (kt < max_tiles && kt * KeyTile + row < max_length) {
            const std::int64_t block = index_row_base + kt * KeyTile + row;
            const float scale = a.key_scales[block];
            const auto* src = reinterpret_cast<const std::int8_t*>(a.keys) + block * 128 + d;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[j] = __float2bfloat16_rn(static_cast<float>(src[j]) * scale);
        } else
            store_vec(dst, make_int4(0, 0, 0, 0));
    }
    __syncthreads();
    const int qr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int qc = (lane >> 4) * 8;
    const int kr = (lane & 7), kc = ((lane >> 3) & 1) * 8;
    for (int group = g_begin; group < g_end; ++group) {
        const int q0 = group * QueryTile;
        const int length = jobs.tile_visible(a, 0, q0, QueryTile);
        for (int chunk = tid; chunk < QueryTile * 4 * 16; chunk += Threads) {
            const int row = chunk / 16, d = (chunk % 16) * 8;
            const int t = q0 + row / 4, slot = t;
            auto* dst = qs + row * 128 + indexer_swizzle(row, d);
            if (t < a.width && a.visible(slot) > a.selected) {
                const auto* src = a.query + a.column(slot) * 512 + (row % 4) * 128 + d;
                cp_async<16, Cache::cg>(dst, src);
            } else
                store_vec(dst, make_int4(0, 0, 0, 0));
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        for (int tt = 0; tt < 2; ++tt) {
            const int kt = kt0 + tt;
            if (kt >= max_tiles) continue;
            const int g0 = kt * KeyTile;
            if (g0 >= length) continue;
            const auto* kbase = ks + tt * (KeyTile * 128);
            float acc[NTiles][4]{};
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                unsigned af[4];
                ldmatrix_x4(af[0], af[1], af[2], af[3],
                            smem_addr(qs + qr * 128 + indexer_swizzle(qr, step * 16 + qc)));
#pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    unsigned bf[2];
                    const int row = kr + nt * 8;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(kbase + row * 128 + indexer_swizzle(row, step * 16 + kc)));
                    mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], af[0], af[1], af[2],
                             af[3], bf[0], bf[1]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float value = fmaxf(acc[nt][j], 0.0F);
                    value += __shfl_xor_sync(0xffffffffu, value, 4);
                    value += __shfl_xor_sync(0xffffffffu, value, 8);
                    const int row = warp * 16 + lane / 4 + (j / 2) * 8;
                    const int t = q0 + row / 4, slot = t;
                    const int g = g0 + nt * 8 + (lane % 4) * 2 + j % 2;
                    if (row % 4 == 0 && t < a.width && a.visible(slot) > a.selected &&
                        g < a.visible(slot))
                        a.scores[std::int64_t(slot) * a.columns + g] = value;
                }
        }
        __syncthreads();
    }
}
} // namespace ninfer::ops::detail::qsa
