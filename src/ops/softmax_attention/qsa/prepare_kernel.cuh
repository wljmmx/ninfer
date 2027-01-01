#pragma once

#include "ops/softmax_attention/qsa/norm_rope.cuh"
#include "ops/softmax_attention/qsa/prepare_arguments.cuh"
#include "ops/softmax_attention/qsa/prepare_cache.cuh"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::qsa {

__device__ __forceinline__ int coordinate(const PrepareArguments& a, int t, int b, int axis) {
    return a.rope[t + std::int64_t(a.tokens) * ((a.axes == 1 ? 0 : axis) + a.axes * b)];
}

template <bool BoundedPhase, bool Streamed = false>
__device__ __forceinline__ void prepare_raw(const PrepareArguments& a, int t, int b, int lane,
                                            std::int64_t m) {
    const int record = a.offsets[b] + t;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        *a.raw_records.at(lane + 32 * j, record, b) = a.ik[m * 128 + lane + 32 * j];
    if (lane < 3) *a.rope_records.at(lane, record, b) = coordinate(a, t, b, lane);
    const int p = a.positions[m];
    if (p % 4 != 3) return;
    const int base = a.positions[std::int64_t(b) * a.tokens], first = p - 3;
    const int slot = first < base ? a.slots[b] : 0;
    float pooled[4]{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int token = first + j;
        const auto* raw = token < base ? a.tail.at(0, token - (base - base % 4), slot)
                                       : a.ik + (std::int64_t(b) * a.tokens + token - base) * 128;
#pragma unroll
        for (int c = 0; c < 4; ++c) pooled[c] += 0.25F * __bfloat162float(raw[lane + 32 * c]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) pooled[c] = __bfloat162float(__float2bfloat16_rn(pooled[c]));
    const int axis = lane % 3;
    const int rho =
        first < base ? *a.first_rope.at(axis, slot) : coordinate(a, first - base, b, axis);
    const float2 sc = prepare_sincos<BoundedPhase>(a.frequency[lane], rho);
    norm_rotate<128>(pooled, a.wik, a.epsilon, sc, lane, a.norm_unit_offset);
    if constexpr (Streamed) {
        // R4b: the leaf/coarse index planes use the compact active-row block id. The main KV
        // stream write (prepare_kv_streamed) deliberately keeps the logical table row.
        const std::int64_t block = qsa_index_block_id(
            a.table_rows[b], p / 4, a.stream_blocks_per_row, a.index_max_concurrency,
            a.index_active_lanes);
        if (a.stream_index_scales != nullptr && a.stream_index_bits == 4) {
            // One scale per 32-value group (pooled[j] is group j; its 32 values are the lanes).
            float amax[4];
#pragma unroll
#pragma unroll
            for (int j = 0; j < 4; ++j) amax[j] = fabsf(pooled[j]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    amax[j] = fmaxf(amax[j], __shfl_xor_sync(0xffffffffu, amax[j], off));
            auto* q4 = reinterpret_cast<std::uint8_t*>(a.stream_index_keys_q8) + block * 64;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float scale = amax[j] > 0.0F ? amax[j] / 7.0F : 0.0F;
                const float inv   = amax[j] > 0.0F ? 7.0F / amax[j] : 0.0F;
                const int q       = max(-7, min(7, __float2int_rn(pooled[j] * inv)));
                const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                if ((lane & 1) == 0) {
                    q4[(lane >> 1) + 16 * j] =
                        static_cast<std::uint8_t>((q & 0xF) | ((other & 0xF) << 4));
                }
                if (lane == 0) a.stream_index_scales[block * 4 + j] = scale;
            }
        } else if (a.stream_index_scales != nullptr && a.stream_index_bits == 1) {
            // vLLM's Qwen4 QSA path stores plain e4m3 without scales: both index queries and
            // compressed keys are RMSNormed before the direct cast. The model's norm_rotate
            // output is already normalized, so keep the scale at one.
            auto* q8 = reinterpret_cast<std::uint8_t*>(a.stream_index_keys_q8) + block * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                q8[lane + 32 * j] = common::fp8_quant_code(pooled[j], 1.0F);
            if (lane == 0) a.stream_index_scales[block] = 1.0F;
        } else if (a.stream_index_scales != nullptr) {
            float amax = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(pooled[j]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float scale = amax > 0.0F ? amax / 127.0F : 0.0F;
            const float inv   = amax > 0.0F ? 127.0F / amax : 0.0F;
            auto* q8 = a.stream_index_keys_q8 + block * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = __float2int_rn(pooled[j] * inv);
                q8[lane + 32 * j] =
                    static_cast<std::int8_t>(max(-127, min(127, q)));
            }
            if (lane == 0) a.stream_index_scales[block] = scale;
            if (a.stream_coarse_index_scales != nullptr &&
                a.stream_coarse_index_keys_q8 != nullptr && (block & 3) == 3) {
                // Every fourth leaf completes a 16-token superblock. Recompute the pooled
                // representation directly from the 16 raw index projections: the other leaf keys
                // belong to different CTAs of this same launch and may not be written yet.
                const int coarse_first = p - 15;
                const int coarse_slot = coarse_first < base ? a.slots[b] : 0;
                float coarse_pooled[4]{};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int token = coarse_first + j;
                    const auto* raw =
                        token < base
                            ? a.tail.at(0, token - (base - base % 4), coarse_slot)
                            : a.ik + (std::int64_t(b) * a.tokens + token - base) * 128;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        coarse_pooled[c] +=
                            (1.0F / 16.0F) * __bfloat162float(raw[lane + 32 * c]);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    coarse_pooled[c] =
                        __bfloat162float(__float2bfloat16_rn(coarse_pooled[c]));
                const float coarse_rho =
                    coarse_first < base
                        ? *a.first_rope.at(lane % 3, coarse_slot)
                        : coordinate(a, coarse_first - base, b, lane % 3);
                const float2 coarse_trig =
                    prepare_sincos<BoundedPhase>(a.frequency[lane], coarse_rho);
                norm_rotate<128>(coarse_pooled, a.wik, a.epsilon, coarse_trig, lane,
                                 a.norm_unit_offset);
                float coarse_amax = 0.0F;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    coarse_amax = fmaxf(coarse_amax, fabsf(coarse_pooled[c]));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    coarse_amax = fmaxf(coarse_amax,
                                        __shfl_xor_sync(0xffffffffu, coarse_amax, off));
                const float coarse_scale =
                    coarse_amax > 0.0F ? coarse_amax / 127.0F : 0.0F;
                const float coarse_inv = coarse_amax > 0.0F ? 127.0F / coarse_amax : 0.0F;
                auto* coarse = a.stream_coarse_index_keys_q8 + (block >> 2) * 128;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q = __float2int_rn(coarse_pooled[j] * coarse_inv);
                    coarse[lane + 32 * j] =
                        static_cast<std::int8_t>(max(-127, min(127, q)));
                }
                if (lane == 0) a.stream_coarse_index_scales[block >> 2] = coarse_scale;
            }
        } else {
            __nv_bfloat16* out = a.stream_index_keys + block * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) out[lane + 32 * j] = __float2bfloat16_rn(pooled[j]);
        }
    } else {
        const int page = a.tables[p / 64 + std::int64_t(a.table_rows[b]) * a.table_stride];
        __nv_bfloat16* out = a.index_keys.at((p / 4) % 16, 0, page);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[lane + 32 * j] = __float2bfloat16_rn(pooled[j]);
    }
}

// The per-warp task map covers one query head (256 values), four index heads (128 values each),
// one KV encode per KV head, and the raw-record pass: query_heads + 4 + KvHeads + 1 tasks, grouped
// four to a CTA's warps. QueryHeads is a template parameter rather than 12 * KvHeads because the
// two-group geometries on offer are 12:1 (24 query heads over 2 KV heads) and 8:1 (16 over 2): the
// per-head math is identical, only the derived task count (31 vs 23) and CTA count change.
template <int QueryHeads, int KvHeads>
struct PrepareGeometry {
    static constexpr int warps       = 4;
    static constexpr int query_heads = QueryHeads;
    static constexpr int key_task    = query_heads + 4;
    static constexpr int raw_task    = key_task + KvHeads;
    static constexpr int groups      = (raw_task + 1 + warps - 1) / warps;
};

// Each warp owns one head/role; CTAs share the token's rotary coefficients. Small calls
// interleave groups per token; larger calls visit one head group across tokens for memory
// throughput. Both use direct batch indexing and constant head-group arithmetic. Compression
// reads immutable projections/tail, never records.
// A carried block retains its first token's three axes even when current coordinates use A=1.
template <KvCacheStorage Storage, bool BoundedPhase, bool VectorWeights, bool TokenMajor,
          int QueryHeads, int KvHeads, bool Streamed = false>
__global__ __launch_bounds__(128) void prepare_kernel(const __grid_constant__ PrepareArguments a) {
    using Geometry = PrepareGeometry<QueryHeads, KvHeads>;
    const int t = TokenMajor ? blockIdx.x / Geometry::groups : blockIdx.x;
    const int b = blockIdx.y, lane = threadIdx.x % 32;
    const int group = TokenMajor ? blockIdx.x % Geometry::groups : blockIdx.z;
    const int task  = group * Geometry::warps + threadIdx.x / 32;
    const auto m    = t + std::int64_t(b) * a.tokens;
    const bool live = t < a.valid[b];
    __shared__ float2 coefficients[32];
    if (live && threadIdx.x < 32)
        coefficients[lane] =
            prepare_sincos<BoundedPhase>(a.frequency[lane], coordinate(a, t, b, lane % 3));
    __syncthreads();
    if (task < Geometry::query_heads) {
        const auto offset = (m * Geometry::query_heads + task) * 256;
        vector_head<256, VectorWeights>(a.q + offset, a.wq, a.out_q + offset, a.epsilon,
                                        coefficients, lane, live, a.norm_unit_offset);
    } else if (task < Geometry::key_task) {
        const auto offset = (m * 4 + task - Geometry::query_heads) * 128;
        vector_head<128, VectorWeights>(a.iq + offset, a.wiq, a.out_iq + offset, a.epsilon,
                                        coefficients, lane, live, a.norm_unit_offset);
    } else if (live && task < Geometry::raw_task) {
        if constexpr (Streamed) {
            if constexpr (Storage == KvCacheStorage::Nvfp4Group16 ||
                          Storage == KvCacheStorage::Fp8KeyNvfp4Value) {
                __shared__ float scratch[KvHeads][256];
                prepare_kv_streamed<Storage, KvHeads>(
                    a, task - Geometry::key_task, t, b, lane, coefficients[lane],
                    scratch[task - Geometry::key_task]);
            } else {
                prepare_kv_streamed<Storage, KvHeads>(a, task - Geometry::key_task, t, b, lane,
                                                      coefficients[lane]);
            }
        } else if constexpr (Storage == KvCacheStorage::Nvfp4Group16 ||
                             Storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            __shared__ float scratch[KvHeads][256];
            prepare_kv<Storage, KvHeads>(a, task - Geometry::key_task, t, b, lane,
                                         coefficients[lane], scratch[task - Geometry::key_task]);
        } else {
            prepare_kv<Storage, KvHeads>(a, task - Geometry::key_task, t, b, lane,
                                         coefficients[lane]);
        }
    } else if (live && task == Geometry::raw_task) {
        prepare_raw<BoundedPhase, Streamed>(a, t, b, lane, m);
    }
}

} // namespace ninfer::ops::detail::qsa
