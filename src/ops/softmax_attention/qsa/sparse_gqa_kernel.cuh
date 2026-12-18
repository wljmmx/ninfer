#pragma once

#include "ops/softmax_attention/common/bf16_softmax.cuh"
#include "ops/softmax_attention/common/causal_tile_io.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa_epilogue.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa_tile.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, int N, int Warps, bool VectorCache,
          SparseGqaLoad Load = SparseGqaLoad::Direct, bool Direct = false, int Slices = 1,
          bool Streamed = false, bool SingleKV = false>
__device__ __forceinline__ void sparse_gqa_mma(SparseGqaArguments a,
                                               SparseGqaStorage<Storage, N, Warps, Load, SingleKV>& s,
                                               std::int64_t q, int head, int split, int d_base) {
    constexpr int NK = N / Warps, QKNt = NK / 8, PVKs = NK / 16;
    static_assert(NK >= 16 && NK % 16 == 0);
    auto* ks      = s.kv;
    auto* vs      = SingleKV ? s.kv : s.kv + N * 256;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int rpk = a.heads_per_kv();
    const auto work = a.work(q);
    if (work.size == 0) {
        // Only the direct route owns its output rows; the split route leaves the zero fill to the
        // merge, which already sees an empty work item.
        if constexpr (Direct)
            for (int i = tid; i < rpk * 128; i += Warps * 32)
                *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + head * rpk + i / 128) *
                                                         256 + (i % 128) * 2) = 0;
        return;
    }
    if (split >= work.splits) return;
    const int start = (split * work.tiles / work.splits) * N;
    const int end   = min(work.size, ((split + 1) * work.tiles / work.splits) * N);
    // The Q prologue reuses K's shared storage, then keeps Q in registers. Q is the largest live
    // block (64 of the 255 registers), so keeping it in its own 8 KB shared region and taking one d
    // slice per pass was measured - sixteen ldmatrix calls either way, but 255 -> 144 registers and
    // local spill traffic -> 0. It bought 1.9% fewer instructions and cost 3% of the kernel
    // (6.78 -> 6.98 us): nothing end to end. Unrolling the staging loop on top of that, with the
    // freed registers available, is neutral too (7.04 us). The arm is chain-bound, not
    // register-bound, and the chain is the QK pass, the staging and the prologue.
    sparse_gqa_prepare_query<Storage, Warps, 1>(a, q, q + 1, head, ks);
    unsigned qf[16][4];
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;

#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = k * 16 + (lane >> 4) * 8;
        ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                    smem_addr(ks + ar * 256 + causal_swizzle(ar, d)));
    }

    __syncthreads();
    // V11-07: the accumulator covers half of the 256-value head row per block (d_base is 0 or
    // 128). The mma shape fixes two head rows and two d values per thread, so cutting the head dim
    // is not available; cutting the OUTPUT dim is, and it is bit-identical because the softmax
    // statistics (maximum / sum) are key-side and do not depend on d. The rotated-value families
    // cannot be cut (kSparseSlicedValue): they own all 32 columns.
    constexpr int Cols = kSparseSgqaColumnsPerSlice<Slices>;
    float acc[Cols][4] = {};
    Bf16KvSoftmaxRow state[2];
    constexpr float scale = kLog2E / 16.0f;
    const int gid = lane >> 2, lid = lane & 3;
    sparse_gqa_addresses<Storage, N, Warps, Load, Streamed, SingleKV>(a, s, work, q, head, start,
                                                                       end);
    sparse_gqa_stage<Storage, N, Warps, VectorCache, true, Load, SingleKV>(a, s, start, end);

    cp_commit();
    for (int k0 = start; k0 < end; k0 += N) {
        cp_wait<0>();
        __syncthreads();
        sparse_gqa_expand_stage<Storage, true>(s);
        if constexpr (!SingleKV) {
            sparse_gqa_stage<Storage, N, Warps, VectorCache, false, Load, SingleKV>(
                a, s, k0, end, d_base * 8, Cols * 8);
            cp_commit();
        }
        float score[QKNt][4] = {};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned bf[2];
                const int row = warp * NK + n * 8 + (lane & 7);
                const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_addr(ks + row * 256 + causal_swizzle(row, d)));
                sparse_gqa_qk<Storage>(score[n], qf[k], bf);
            }
        }
        if constexpr (SingleKV) {
            // K is still live in kv during the QK loop; finish every ldmatrix read before the
            // V tile reuses the same 8 KB. This is the deliberate cost of the single-buffer
            // layout: it halves shared memory (5 -> 8 blocks/SM) and loses the K/V overlap.
            __syncthreads();
            sparse_gqa_stage<Storage, N, Warps, VectorCache, false, Load, SingleKV>(
                a, s, k0, end, d_base * 8, Cols * 8);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            sparse_gqa_expand_stage<Storage, false>(s);
        } else {
            cp_wait<0>();
            __syncthreads();
            sparse_gqa_expand_stage<Storage, false>(s);
            if (k0 + N < end) {
                sparse_gqa_addresses<Storage, N, Warps, Load, Streamed, SingleKV>(
                    a, s, work, q, head, k0 + N, end);
                sparse_gqa_stage<Storage, N, Warps, VectorCache, true, Load, SingleKV>(
                    a, s, k0 + N, end);
                cp_commit();
            }
        }
        float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ordinal = k0 + warp * NK + n * 8 + 2 * lid + (j & 1);
                if (ordinal >= end) score[n][j] = -CUDART_INF_F;
                maximum[j / 2] = fmaxf(maximum[j / 2], score[n][j]);
            }
        }
        const float alpha[2] = {state[0].update(warp_max<4>(maximum[0], 0xffffffffu), scale),
                                state[1].update(warp_max<4>(maximum[1], 0xffffffffu), scale)};
        unsigned pf[PVKs][4];
        float tile_sum[2] = {};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
            const float p0 = state[0].probability(score[n][0], scale);
            const float p1 = state[0].probability(score[n][1], scale);
            const float p2 = state[1].probability(score[n][2], scale);
            const float p3 = state[1].probability(score[n][3], scale);
            tile_sum[0] += p0 + p1;
            tile_sum[1] += p2 + p3;
            pf[n / 2][(n % 2) * 2]     = pack_f16x2(p0, p1);
            pf[n / 2][(n % 2) * 2 + 1] = pack_f16x2(p2, p3);
        }
        state[0].accumulate(alpha[0], tile_sum[0]);
        state[1].accumulate(alpha[1], tile_sum[1]);
#pragma unroll
        for (int n = d_base; n < d_base + Cols; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n - d_base][j] *= alpha[j / 2];
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned vf[2];
                const int row = warp * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int d   = n * 8;
                ldmatrix_x2_t(vf[0], vf[1], smem_addr(vs + row * 256 + causal_swizzle(row, d)));
                mma_f16(acc[n - d_base][0], acc[n - d_base][1], acc[n - d_base][2],
                        acc[n - d_base][3], pf[k][0], pf[k][1], pf[k][2], pf[k][3], vf[0], vf[1]);
            }
        }
        __syncthreads();
        if constexpr (SingleKV) {
            if (k0 + N < end) {
                sparse_gqa_addresses<Storage, N, Warps, Load, Streamed, SingleKV>(
                    a, s, work, q, head, k0 + N, end);
                sparse_gqa_stage<Storage, N, Warps, VectorCache, true, Load, SingleKV>(
                    a, s, k0 + N, end);
                cp_commit();
            }
        }
    }
    state[0].finish();
    state[1].finish();
    float maximum[2] = {state[0].maximum * scale, state[1].maximum * scale};
    float sum[2]     = {state[0].sum, state[1].sum};
    if constexpr (Warps > 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp * 16 + gid + j * 8;
            if (lid == 0) {
                s.statistics.maximum[row] = maximum[j];
                s.statistics.sum[row]     = sum[j];
            }
#pragma unroll
            for (int n = d_base; n < d_base + Cols; ++n)
                *reinterpret_cast<float2*>(s.partial + row * 256 + n * 8 + lid * 2) =
                    make_float2(acc[n - d_base][2 * j], acc[n - d_base][2 * j + 1]);
        }
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = gid + j * 8;
            maximum[j]    = -CUDART_INF_F;
            sum[j]        = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w)
                maximum[j] = fmaxf(maximum[j], s.statistics.maximum[w * 16 + row]);
            float weights[Warps];
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                weights[w] = bf16_kv_state_weight(s.statistics.maximum[w * 16 + row],
                                                  s.statistics.sum[w * 16 + row], maximum[j]);
                sum[j] += weights[w] * s.statistics.sum[w * 16 + row];
            }
#pragma unroll
            for (int n = d_base; n < d_base + Cols; ++n) {
                float x = 0, y = 0;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    const auto a = *reinterpret_cast<const float2*>(
                        s.partial + (w * 16 + row) * 256 + n * 8 + lid * 2);
                    x += weights[w] * a.x;
                    y += weights[w] * a.y;
                }
                acc[n - d_base][2 * j]     = x;
                acc[n - d_base][2 * j + 1] = y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h = gid + j * 8;
        if (h >= rpk) continue;
        const auto row    = a.partial_row(q, split, head * rpk + h);
        const float inv   = Direct ? __frcp_rn(sum[j]) : 1.0f;
#pragma unroll
        for (int n = d_base; n < d_base + Cols; ++n) {
            const int d = n * 8 + lid * 2;
            if constexpr (Direct) {
                if constexpr (kSparseRotatedValue<Storage>)
                    *reinterpret_cast<float2*>(s.partial + h * 256 + d) =
                        make_float2(acc[n - d_base][2 * j] * inv, acc[n - d_base][2 * j + 1] * inv);
                else
                    sparse_gqa_store(a, q, head * rpk + h, d, acc[n - d_base][2 * j] * inv,
                                     acc[n - d_base][2 * j + 1] * inv);
            } else
                *reinterpret_cast<float2*>(a.numerator + row * 256 + d) =
                    make_float2(acc[n - d_base][2 * j], acc[n - d_base][2 * j + 1]);
        }
        if constexpr (!Direct)
            if (lid == 0) {
                a.maximum[row] = maximum[j];
                a.sum[row]     = sum[j];
            }
    }
}

template <KvCacheStorage Storage, int N, int Warps, bool VectorCache, SparseGqaLoad Load,
          bool Direct, int Slices, bool Streamed = false, bool SingleKV = false>
__device__ __forceinline__ void sparse_gqa_compute(SparseGqaArguments a,
                                                   SparseGqaStorage<Storage, N, Warps, Load, SingleKV>& s,
                                                   std::int64_t q, int head, int split, int d_base) {
    sparse_gqa_mma<Storage, N, Warps, VectorCache, Load, Direct, Slices, Streamed, SingleKV>(
        a, s, q, head, split, d_base);
    if constexpr (kSparseRotatedValue<Storage>) {
        if constexpr (Direct) {
            // MMA's reduction leaves only warp zero writing s.partial. Every warp returns
            // here before the complete FP32 rows are redistributed for basis inversion.
            __syncthreads();
            if (a.work(q).size) sparse_gqa_inverse_rows<Warps, 1>(a, q, q + 1, head, s.partial);
        }
    }
}

template <int Queries>
__device__ __forceinline__ bool sparse_gqa_all_selected(const SparseGqaArguments& a,
                                                        std::int64_t first) {
    const auto total = std::int64_t(a.tokens) * a.batch;
    const auto last  = min(first + Queries, total);
    if (first / a.tokens != (last - 1) / a.tokens) return false;
    for (auto q = first; q < last; ++q) {
        const auto work = a.work(q);
        if (work.count != work.complete) return false;
    }
    return true;
}

template <KvCacheStorage Storage, int N, int Warps, bool VectorCache,
          SparseGqaLoad Load = SparseGqaLoad::Direct, bool Direct = false, int Slices = 1,
          bool Streamed = false, bool SingleKV = false>
// With the single-KV storage (R0) 8.32 KB/CTA allows 10 blocks/SM, but the 255-register
// allocation caps it at 8. Ask the compiler for 10 blocks/SM (<=204 registers/thread) so the
// shared-memory gain is not left on the table; ncu must confirm spill requests stay zero.
__launch_bounds__(Warps * 32, SingleKV ? 10 : 1) __global__ void
sparse_gqa_mma_kernel(SparseGqaArguments a) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<SparseGqaStorage<Storage, N, Warps, Load, SingleKV>*>(smem);
    sparse_gqa_compute<Storage, N, Warps, VectorCache, Load, Direct, Slices, Streamed, SingleKV>(
        a, s, a.begin + blockIdx.x / a.kv_heads, blockIdx.x % a.kv_heads, blockIdx.y,
        static_cast<int>(blockIdx.z) * kSparseSgqaColumnsPerSlice<Slices>);
}

template <KvCacheStorage Storage>
__global__ void sparse_gqa_merge_kernel(SparseGqaArguments a) {
    const auto q    = a.begin + blockIdx.x / a.query_heads;
    const int h     = blockIdx.x % a.query_heads, d = threadIdx.x * 2;
    const auto work = a.work(q);
    if (!work.size) {
        *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + h) * 256 + d) = 0;
        return;
    }
    // One split per lane (the plan caps splits at 32) and the weights are folded inside each warp,
    // so the split rows below are not separated from their loads by a block barrier: the merge is a
    // chain of dependent global reads and at decode geometry that chain is its entire cost.
    const int lane        = threadIdx.x & 31;
    // The gate address is known before anything else here, and the value is not needed until the
    // store, so issuing it with the statistics takes a dependent read off the chain.
    const unsigned gate_words =
        kSparseRotatedValue<Storage>
            ? 0u
            : *reinterpret_cast<const unsigned*>(a.gate + (q * a.query_heads + h) * 256 + d);
    const int mine        = lane < work.splits ? lane : 0;
    const auto own        = a.partial_row(q, mine, h);
    const float local_max = lane < work.splits ? a.maximum[own] : -CUDART_INF_F;
    const float local_sum = lane < work.splits ? a.sum[own] : 0.0f;
    const float weight    = bf16_kv_state_weight(local_max, local_sum, warp_max(local_max));
    const float inv       = __frcp_rn(warp_sum(weight * local_sum, 0xffffffffu));
    // Up to four split rows in flight. Decode selects two to five splits, so a runtime trip count
    // leaves that many dependent global reads in series, and at this geometry the merge is nothing
    // but that chain. The sums stay in split order, so the rounding is unchanged.
    float x = 0, y = 0;
    for (int s = 0; s < work.splits; s += 4) {
        const int live = min(4, work.splits - s);
        float2 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (i < live)
                v[i] = *reinterpret_cast<const float2*>(
                    a.numerator + a.partial_row(q, s + i, h) * 256 + d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= live) continue;
            const float w = __shfl_sync(0xffffffffu, weight, s + i);
            x += w * v[i].x;
            y += w * v[i].y;
        }
    }
    if constexpr (kSparseRotatedValue<Storage>) {
        __shared__ float row[256];
        row[d]     = x * inv;
        row[d + 1] = y * inv;
        __syncthreads();
        if (threadIdx.x < 32) {
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] = row[threadIdx.x + 32 * i];
            sparse_gqa_inverse_gate(a, q, h, values);
        }
    } else
        sparse_gqa_store_gated(a, q, h, d, x * inv, y * inv, gate_words);
}

} // namespace ninfer::ops::detail::qsa
