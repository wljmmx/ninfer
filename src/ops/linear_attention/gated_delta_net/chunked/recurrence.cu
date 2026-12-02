#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/mma.cuh"

#include <cstdio>
#include <cstdlib>

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {

template <int DV>
inline constexpr int kThreads = DV >= 32 ? 256 : 128;

template <int Width>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) return row * Width + (col ^ (((row >> 1) & 1) * 8));
    return row * Width + (col ^ ((row & 3) * 8));
}

// Ledger 216: the A operand of every recurrence MMA is a 16-row token tile. `row_base` is that
// tile's first row; dropping it made the second tile of a 32-row chunk re-read tokens 0..15 instead
// of 16..31, which is invisible at CH=16 where MT is 1.
__device__ __forceinline__ void load_vector_tf32_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4], int row_base = 0) {
    unsigned low, high;
    ldmatrix_x2(low, high,
                smem_addr(p + vector_index(row_base + (lane & 7) + ((lane >> 3) & 1) * 8, k)));
    unpack_bf16x2_to_fp32_bits(low, a[0], a[2]);
    unpack_bf16x2_to_fp32_bits(high, a[1], a[3]);
}

// Q/K retain their native BF16 coordinates. TF32 A expands adjacent pairs;
// its FP32 B loads follow the corresponding even/odd inner-coordinate order.
__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4], int row_base = 0) {
    ldmatrix_x4(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index(row_base + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int key, int lane,
                                                       unsigned (&a)[4], int row_base = 0) {
    ldmatrix_x4_t(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index(row_base + (lane & 7) + (lane >> 4) * 8,
                                   key + ((lane >> 3) & 1) * 8)));
}

template <int DV>
__device__ __forceinline__ void load_bf16_b(const float* p, int k, int n, int lane, unsigned& b0,
                                            unsigned& b1) {
    const int t = lane & 3, col = n * 8 + lane / 4;
    b0 = pack_bf16x2(p[value_index<DV>(k + 2 * t, col)], p[value_index<DV>(k + 2 * t + 1, col)]);
    b1 =
        pack_bf16x2(p[value_index<DV>(k + 2 * t + 8, col)], p[value_index<DV>(k + 2 * t + 9, col)]);
}

template <int CH, int DV>
struct RecurrenceShared {
    // Ledger 220: a 64-token stage is 60 KB (qk 32 KB + control 19 KB + value 8 KB at DV=64), so it
    // cannot be double buffered inside sm_89's 101376 B. CH=64 loads one stage in place and waits for
    // it; the chunk is large enough that the loss of overlap is a small share of its own compute.
    static constexpr int kStages = CH >= 64 ? 1 : 2;
    struct alignas(256) Stage {
        QkChunk<CH> qk;
        ControlChunk<CH> control;
        __nv_bfloat16 value[CH * DV];
    } stage[kStages];

    float snapshot[kStateDim * DV];
    // Ledger 220: the solve is block-triangular and in place for every width - block i is read and
    // then overwritten, and the blocks it needs are already final - so there is no second Delta plane.
    float delta[CH * DV];
};

template <int CH, int DV>
__device__ __forceinline__ void load_stage(typename RecurrenceShared<CH, DV>::Stage& stage,
                                           const Arguments& args, const QkChunk<CH>* qk_workspace,
                                           const ControlChunk<CH>* control_workspace, int head,
                                           int value_start, int chunk, int chunks, int tid) {
    const int qh       = head / (args.value_heads / args.qk_heads);
    const auto* qk_src = reinterpret_cast<const uint4*>(
        qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
    auto* qk_dst = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = tid; i < sizeof(QkChunk<CH>) / 16; i += kThreads<DV>)
        cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(
        control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
    auto* ctrl_dst = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk<CH>) / 16; i += kThreads<DV>)
        cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = CH * DV / 8;
#pragma unroll
    for (int i = tid; i < vectors; i += kThreads<DV>) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * CH + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                      token < args.tokens ? 16 : 0);
    }
    cp_commit();
}

template <int CH, int DV>
__device__ __forceinline__ void store_residual(float* delta, const __nv_bfloat16* value,
                                               const float (&prediction)[4], const float* prefix,
                                               int n, int mt, int lane) {
    const int row = mt * 16 + lane / 4, col = n * 8 + (lane & 3) * 2;
    const float2 v0 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + row * DV + col));
    const float2 v1 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + (row + 8) * DV + col));
    store_vec(delta + value_index<DV>(row, col),
              make_float2(v0.x - prefix[row] * prediction[0], v0.y - prefix[row] * prediction[1]));
    store_vec(delta + value_index<DV>(row + 8, col),
              make_float2(v1.x - prefix[row + 8] * prediction[2],
                          v1.y - prefix[row + 8] * prediction[3]));
}

// Ledger 218: one 16-row block of a chunk solve, as an MMA: acc += M(16x16) * src[row0..row0+15, tile].
// Same fragment shapes as matrix_delta, but with the 16-row source offset that lets the 32-token arm
// reuse the 16-token machinery for both of its blocks.
template <int DV>
__device__ __forceinline__ void solve_block(float (&acc)[4], const float* matrix16, const float* src,
                                            int row0, int n, int lane) {
    const int g = lane / 4, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(matrix16 + square_index<16>((lane & 7) + ((lane >> 3) & 1) * 8,
                                                          k + (lane >> 4) * 4)));
        mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                      __float_as_uint(src[value_index<DV>(row0 + k + t, n * 8 + g)]),
                      __float_as_uint(src[value_index<DV>(row0 + k + t + 4, n * 8 + g)]));
    }
}

// The 16-row result lands in `dst[row0..row0+15]`; acc[0..1] are rows row0+g, acc[2..3] row0+g+8.
template <int DV>
__device__ __forceinline__ void store_solved(float* dst, const float (&acc)[4], int row0, int n,
                                             int lane) {
    const int g = lane / 4, t = lane & 3;
    const int col = n * 8 + t * 2;
    store_vec(dst + value_index<DV>(row0 + g, col), make_float2(acc[0], acc[1]));
    store_vec(dst + value_index<DV>(row0 + g + 8, col), make_float2(acc[2], acc[3]));
}

// Ledger 220: `rows` bounds the inner dimension. mqk is lower triangular, so a 16-row output tile
// only ever multiplies the Delta rows that are already solved; reading the rest would pick up the
// previous chunk's values and, where those happen to be non-finite, 0 * inf turns the tile to nan.
template <int CH, int DV>
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* matrix,
                                             const float* delta, int n, int mt, int lane,
                                             int rows = CH) {
    const int g = lane / 4, t = lane & 3;
#pragma unroll
    for (int k = 0; k < rows; k += 8) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(matrix + square_index<CH>(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                    k + (lane >> 4) * 4)));
        mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                      __float_as_uint(delta[value_index<DV>(k + t, n * 8 + g)]),
                      __float_as_uint(delta[value_index<DV>(k + t + 4, n * 8 + g)]));
    }
}

template <int CH>
__device__ __forceinline__ void store_output(const Arguments& args, float (&acc)[4], int chunk,
                                              int head, int value_start, int n, int mt, int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * CH + mt * 16 + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        store_vec(args.out + o0, __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        store_vec(args.out + o0 + static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                  __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int CH, int DV>
__global__ __launch_bounds__(kThreads<DV>, (CH == 32 ? 1 : (DV >= 32 ? 2 : 4)))
void chunk_recurrence_kernel(
    Arguments args, const QkChunk<CH>* __restrict__ qk_workspace,
    const ControlChunk<CH>* __restrict__ control_workspace) {
    constexpr int kWarps = kThreads<DV> / 32;
    constexpr int NT     = DV / 8;
    // Ledger 183: 16-row token tiles per chunk. The mma grid is key x value, so a second tile is
    // walked in order rather than given its own warps.
    constexpr int MT     = CH / 16;
    constexpr int MW     = NT < kWarps ? kWarps / NT : 1;
    constexpr int MPW    = (kStateDim / 16) / MW;
    constexpr int NPW    = NT > kWarps ? NT / kWarps : 1;
    constexpr int kStages = RecurrenceShared<CH, DV>::kStages;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<CH, DV>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    // One block per (head, value tile, row). The row's resolved view carries its live token count
    // and its source/destination state slots; a row shorter than the chunked route's minimum never
    // runs this kernel at all in the single-lane form, and the batched entry skips it here the
    // same way (the sequential kernel owns those rows).
    const int batch_row = static_cast<int>(blockIdx.z);
    const Arguments local = resolve_row_arguments(args, batch_row);
    if (local.tokens < kMinTokens) { return; }
    const int chunks_ws    = chunk_count<CH>(args.width);
    const QkChunk<CH>* qk_row  = qk_workspace +
                            static_cast<std::int64_t>(batch_row) * args.qk_heads * chunks_ws;
    const ControlChunk<CH>* ctrl_row = control_workspace +
                                  static_cast<std::int64_t>(batch_row) * args.value_heads * chunks_ws;
    const int head        = blockIdx.x / (kStateDim / DV);
    const int value_start = blockIdx.x % (kStateDim / DV) * DV;
    const int n_start     = warp % NT;
    const int m_start     = NT < kWarps ? warp / NT : 0;
    const int chunks      = chunk_count<CH>(local.tokens);
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;

    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[NPW][MPW][4];
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key    = (m_start + mi * MW) * 16 + g;
            const int value  = value_start + n * 8 + t * 2;
            state[ni][mi][0] = local.state_in[state_base + value * kStateDim + key];
            state[ni][mi][1] = local.state_in[state_base + (value + 1) * kStateDim + key];
            state[ni][mi][2] = local.state_in[state_base + value * kStateDim + key + 8];
            state[ni][mi][3] = local.state_in[state_base + (value + 1) * kStateDim + key + 8];
        }
    }
    load_stage<CH, DV>(sm.stage[0], local, qk_row, ctrl_row, head, value_start, 0, chunks_ws, tid);
    if constexpr (kStages == 2) {
        if (chunks > 1)
            load_stage<CH, DV>(sm.stage[1], local, qk_row, ctrl_row, head, value_start, 1, chunks_ws,
                               tid);
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if constexpr (kStages == 2) {
            if (chunk + 1 < chunks)
                cp_wait<1>();
            else
                cp_wait<0>();
        } else {
            cp_wait<0>();
        }
#pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            const int n = n_start + ni * kWarps;
#pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                const int key = (m_start + mi * MW) * 16 + g;
                const int col = n * 8 + t * 2;
                store_vec(sm.snapshot + value_index<DV>(key, col),
                          make_float2(state[ni][mi][0], state[ni][mi][1]));
                store_vec(sm.snapshot + value_index<DV>(key + 8, col),
                          make_float2(state[ni][mi][2], state[ni][mi][3]));
            }
        }
        __syncthreads();
        const auto& stage     = sm.stage[chunk & (kStages - 1)];
        const ControlChunk<CH>& p = stage.control;
        const QkChunk<CH>& qk     = stage.qk;
        // Ledger 194: trace hook, compiled only with -DNINFER_GDN_TRACE. Placed in the kernel body
        // (not in a forceinline helper) because that is where the earlier probe build tripped nvcc.
#if defined(NINFER_GDN_TRACE)
        if (blockIdx.x == 0 && tid == 0 && chunk == 0) {
            printf("[gdn-trace] ch=%d snap0=%.8f snap1=%.8f qkq0=%.8f qkq1=%.8f\n", CH,
                   double(sm.snapshot[0]), double(sm.snapshot[1]), __bfloat162float(qk.q[0]),
                   __bfloat162float(qk.q[1]));
        }
#endif
        float history[NPW][MT][4]{};
        // Ledger 220: the solve leaves Delta in place, so the row and state consumers read the same
        // buffer the block solve wrote.
        const float* const solved = sm.delta;
        // Ledger 183: Q@S, K@S, the residual, Delta and the output are per-token, so they run once
        // per 16-row token tile. The state update below stays outside and accumulates over the
        // tiles, so the recurrence order is unchanged. MT==1 is the original shape.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

        if constexpr (NT >= kWarps) {
            float prediction[NPW][MT][4]{};
#pragma unroll
            for (int k = 0; k < kStateDim; k += 16) {
                unsigned ka0[4], ka1[4], qa[4];
                load_vector_tf32_a(qk.k, k, lane, ka0, mt * 16);
                load_vector_tf32_a(qk.k, k + 8, lane, ka1, mt * 16);
                load_vector_bf16_a(qk.q, k, lane, qa, mt * 16);
#pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    const int n    = warp + ni * kWarps;
                    const float b0 = sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)];
                    const float b1 = sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)];
                    const float b2 = sm.snapshot[value_index<DV>(k + 2 * t + 8, n * 8 + g)];
                    const float b3 = sm.snapshot[value_index<DV>(k + 2 * t + 9, n * 8 + g)];
                    mma_tf32_bits(prediction[ni][mt][0], prediction[ni][mt][1], prediction[ni][mt][2],
                                  prediction[ni][mt][3], ka0[0], ka0[1], ka0[2], ka0[3],
                                  __float_as_uint(b0), __float_as_uint(b1));
                    mma_tf32_bits(prediction[ni][mt][0], prediction[ni][mt][1], prediction[ni][mt][2],
                                  prediction[ni][mt][3], ka1[0], ka1[1], ka1[2], ka1[3],
                                  __float_as_uint(b2), __float_as_uint(b3));
                    mma_bf16(history[ni][mt][0], history[ni][mt][1], history[ni][mt][2], history[ni][mt][3], qa[0],
                             qa[1], qa[2], qa[3], pack_bf16x2(b0, b1), pack_bf16x2(b2, b3));
                }
            }
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                store_residual<CH, DV>(sm.delta, stage.value, prediction[ni][mt], p.prefix,
                                   warp + ni * kWarps, mt, lane);
            }
        } else {
            if (warp < 2 * NT) {
                const bool query = warp >= NT;
                const int n      = warp % NT;
                if (query) {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 16) {
                        unsigned af[4], b0, b1;
                        load_vector_bf16_a(qk.q, k, lane, af, mt * 16);
                        load_bf16_b<DV>(sm.snapshot, k, n, lane, b0, b1);
                        mma_bf16(history[0][mt][0], history[0][mt][1], history[0][mt][2], history[0][mt][3], af[0],
                                 af[1], af[2], af[3], b0, b1);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 8) {
                        unsigned af[4];
                        load_vector_tf32_a(qk.k, k, lane, af, mt * 16);
                        mma_tf32_bits(
                            history[0][mt][0], history[0][mt][1], history[0][mt][2], history[0][mt][3], af[0],
                            af[1], af[2], af[3],
                            __float_as_uint(sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)]),
                            __float_as_uint(
                                sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)]));
                    }
                    store_residual<CH, DV>(sm.delta, stage.value, history[0][mt], p.prefix, n, mt, lane);
                }
            }
        }
        __syncthreads();

        // Each value tile reads only its own R columns, so R becomes Delta in place.
        // Ledger 220: one block-triangular solve for every width. Block mt reads its own residual rows
        // (not yet overwritten) and the already-final lower blocks, so the whole solve stays in R with
        // only the per-tile barrier. CH=16 is a single block with no cross term, CH=64 four blocks.
#pragma unroll
        for (int n = warp; n < NT; n += kWarps) {
            float acc[4]{};
            solve_block<DV>(acc, p.solve.diag[mt], sm.delta, mt * 16, n, lane);
#pragma unroll
            for (int j = 0; j < mt; ++j) {
                solve_block<DV>(acc, p.solve.cross[SolvePlanes<CH>::kPairIndex(mt, j)], sm.delta,
                                j * 16, n, lane);
            }
            __syncwarp();
            store_solved<DV>(sm.delta, acc, mt * 16, n, lane);
        }
        __syncthreads();

        if constexpr (NT >= kWarps) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = warp + ni * kWarps;
                history[ni][mt][0] *= p.prefix[mt * 16 + g];
                history[ni][mt][1] *= p.prefix[mt * 16 + g];
                history[ni][mt][2] *= p.prefix[mt * 16 + g + 8];
                history[ni][mt][3] *= p.prefix[mt * 16 + g + 8];
                matrix_delta<CH, DV>(history[ni][mt], p.mqk, solved, n, mt, lane, (mt + 1) * 16);
                store_output<CH>(local, history[ni][mt], chunk, head, value_start, n, mt, lane);
            }
        } else if (warp >= NT && warp < 2 * NT) {
            const int n = warp - NT;
            history[0][mt][0] *= p.prefix[mt * 16 + g];
            history[0][mt][1] *= p.prefix[mt * 16 + g];
            history[0][mt][2] *= p.prefix[mt * 16 + g + 8];
            history[0][mt][3] *= p.prefix[mt * 16 + g + 8];
            matrix_delta<CH, DV>(history[0][mt], p.mqk, solved, n, mt, lane, (mt + 1) * 16);
            store_output<CH>(local, history[0][mt], chunk, head, value_start, n, mt, lane);
        }
        } // for (mt)

        // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32.
        // Convert Delta only for this MMA and reuse its fragment across all key tiles.
        // The output branch above consumes the original FP32 Delta through TF32 MMA.
        unsigned delta_b[NPW][MT][2];
#pragma unroll
        for (int ni = 0; ni < NPW; ++ni)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int col = (n_start + ni * kWarps) * 8 + g;
                const int rb  = mt * 16;
                delta_b[ni][mt][0] =
                    pack_bf16x2(p.suffix[rb + 2 * t] * solved[value_index<DV>(rb + 2 * t, col)],
                                p.suffix[rb + 2 * t + 1] *
                                    solved[value_index<DV>(rb + 2 * t + 1, col)]);
                delta_b[ni][mt][1] =
                    pack_bf16x2(p.suffix[rb + 2 * t + 8] *
                                    solved[value_index<DV>(rb + 2 * t + 8, col)],
                                p.suffix[rb + 2 * t + 9] *
                                    solved[value_index<DV>(rb + 2 * t + 9, col)]);
            }
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key     = (m_start + mi * MW) * 16 + g;
            const float decay = p.prefix[CH - 1];
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                state[ni][mi][0] *= decay;
                state[ni][mi][1] *= decay;
                state[ni][mi][2] *= decay;
                state[ni][mi][3] *= decay;
            }
            // Ledger 183: the state update accumulates over the chunk's token tiles; the decay is
            // applied once per chunk, then each tile contributes K_mt^T diag(suffix) Delta_mt.
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                unsigned af[4];
                load_transposed_bf16_a(qk.k, key - g, lane, af, mt * 16);
#pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    mma_bf16(state[ni][mi][0], state[ni][mi][1], state[ni][mi][2], state[ni][mi][3],
                             af[0], af[1], af[2], af[3], delta_b[ni][mt][0], delta_b[ni][mt][1]);
                }
            }
        }
        __syncthreads();
        if constexpr (kStages == 2) {
            if (chunk + 2 < chunks) {
                load_stage<CH, DV>(sm.stage[chunk & 1], local, qk_row, ctrl_row, head, value_start,
                               chunk + 2, chunks_ws, tid);
            }
        } else {
            if (chunk + 1 < chunks) {
                load_stage<CH, DV>(sm.stage[0], local, qk_row, ctrl_row, head, value_start,
                               chunk + 1, chunks_ws, tid);
            }
        }
    }
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key                                        = (m_start + mi * MW) * 16 + g;
            const int value                                      = value_start + n * 8 + t * 2;
            local.state_out[state_base + value * kStateDim + key] = state[ni][mi][0];
            local.state_out[state_base + (value + 1) * kStateDim + key]     = state[ni][mi][1];
            local.state_out[state_base + value * kStateDim + key + 8]       = state[ni][mi][2];
            local.state_out[state_base + (value + 1) * kStateDim + key + 8] = state[ni][mi][3];
        }
    }

    // A batched rectangle's invalid tail is exact BF16 zero across the whole row, like every
    // other Op in the pass. The chunk scan only visits ceil(tokens/16) chunks, so the tail this
    // block's value tile owns is zeroed here in one sweep - including the part past the last
    // visited chunk. The single-lane form runs width == tokens and the loop never executes.
    if (local.tokens < args.width) {
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
        for (int token = local.tokens; token < args.width; ++token) {
            const auto o =
                (static_cast<std::int64_t>(token) * local.value_heads + head) * kStateDim +
                value_start;
            for (int d = tid; d < DV; d += kThreads<DV>) { local.out[o + d] = zero; }
        }
    }
}

template <int CH, int DV>
void launch(const Arguments& args, const QkChunk<CH>* qk, const ControlChunk<CH>* control,
            cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<CH, DV>);
    // sm_89 exposes 101376 B of opt-in dynamic shared memory per block. Every arm this launcher can
    // select must stay inside it; the assertion keeps a future layout change from silently turning
    // into a launch failure at runtime.
    static_assert(shared_bytes <= 101376, "guided-delta recurrence stage exceeds sm_89 shared memory");
    // Opt-in one-liner: which stripe the heuristic picked and how much of the budget it takes.
    if (std::getenv("NINFER_GDN_STAGE_INFO") != nullptr) {
        static bool once = false;
        if (!once) {
            once = true;
            std::fprintf(stderr, "[gdn-stage] ch=%d dv=%d smem=%d ceiling=101376\n", CH, DV,
                         shared_bytes);
        }
    }
    // Ledger 219: what the wider chunks would cost, so the budget question is answered by the type
    // system instead of by hand arithmetic. Pure sizeof, no kernels are instantiated.
    if (std::getenv("NINFER_GDN_SIZES") != nullptr) {
        static bool once = false;
        if (!once) {
            once = true;
            std::fprintf(stderr,
                         "[gdn-sizes] shared 16/64=%zu 32/64=%zu 64/64=%zu 64/32=%zu 128/64=%zu | "
                         "qk 16=%zu 32=%zu 64=%zu 128=%zu | ctrl 16=%zu 32=%zu 64=%zu 128=%zu\n",
                         sizeof(RecurrenceShared<16, 64>), sizeof(RecurrenceShared<32, 64>),
                         sizeof(RecurrenceShared<64, 64>), sizeof(RecurrenceShared<64, 32>),
                         sizeof(RecurrenceShared<128, 64>), sizeof(QkChunk<16>), sizeof(QkChunk<32>),
                         sizeof(QkChunk<64>), sizeof(QkChunk<128>), sizeof(ControlChunk<16>),
                         sizeof(ControlChunk<32>), sizeof(ControlChunk<64>),
                         sizeof(ControlChunk<128>));
        }
    }
    CUDA_CHECK(cudaFuncSetAttribute(chunk_recurrence_kernel<CH, DV>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    const dim3 grid(args.value_heads * (kStateDim / DV), 1, static_cast<unsigned>(args.batch));
    chunk_recurrence_kernel<CH, DV>
        <<<grid, kThreads<DV>, shared_bytes, stream>>>(args, qk, control);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

int value_tile(int value_heads, int multiprocessor_count) {
    // Ledger 179 (A/B arm): at DV=16 this kernel launches value_heads * (kStateDim/16) CTAs, which
    // on a 128-SM card is one CTA per SM for a 16-head layer - 128 threads of a 2048-thread SM, and
    // the recurrence is a chain of `chunks` serial steps inside each of them. The narrowest stripe
    // doubles the CTA count and puts two chains per SM. Default off until the A/B says otherwise.
    if (std::getenv("NINFER_GDN_TILE8") != nullptr) { return 8; }
    // Small grids need the narrowest stripe. Otherwise use fixed relative tile costs
    // to weight the SM-wave count. These are launch-heuristic weights, not measured latency.
    // Wider stripes reduce replicated packet reads but retain more state per CTA.
    if (static_cast<std::int64_t>(value_heads) * 16 <= multiprocessor_count) return 8;
    int best               = 64;
    std::int64_t best_work = INT64_MAX;

    struct Choice {
        int tile, cost;
    };

    for (const auto [tile, cost] : {Choice{64, 34}, Choice{32, 20}, Choice{16, 13}}) {
        const auto blocks = static_cast<std::int64_t>(value_heads) * (kStateDim / tile);
        const auto waves  = (blocks + multiprocessor_count - 1) / multiprocessor_count;
        const auto work   = waves * cost;
        if (work < best_work) {
            best      = tile;
            best_work = work;
        }
    }
    return best;
}

void launch_recurrence(int ch, const Arguments& args, const char* qk, const char* control,
                       DeviceExecutionView execution) {
    // Ledger 190: the width is dispatched here too. Until this arm existed the token-tile loop was
    // wired but the launcher still instantiated CH=16, so NINFER_GDN_CHUNK=32 sized the workspace for
    // 32-token chunks and then had the kernel read it as 16-token ones - every offset was wrong and
    // the output was all zeros. The width now selects the same template the workspace was built for.
    int dv = value_tile(args.value_heads, execution.multiprocessor_count);
    if (ch == 32) {
        // Ledger 191 clamped this to 32 because a 32-token chunk doubled QkChunk/ControlChunk and
        // DV=64 reached 107520 B against sm_89's 101376. Ledger 217 removed the inverse plane (4 KiB
        // per stage) and the second Delta plane (8 KiB), so DV=64 now fits and the wide stripe is
        // back; the static_assert in launch() proves the budget at compile time.
        if (dv > 64) { dv = 64; }
        auto* q = reinterpret_cast<const QkChunk<32>*>(qk);
        auto* c = reinterpret_cast<const ControlChunk<32>*>(control);
        switch (dv) {
        case 64:
            return launch<32, 64>(args, q, c, execution.stream);
        case 32:
            return launch<32, 32>(args, q, c, execution.stream);
        case 16:
            return launch<32, 16>(args, q, c, execution.stream);
        default:
            return launch<32, 8>(args, q, c, execution.stream);
        }
    }
    if (ch == 64) {
        // Ledger 220: the 64-token stage cannot be double buffered, and at DV=64 the stage plus the
        // snapshot and Delta planes do not fit either (107.5 KB), so the wide stripe is only available
        // down to DV=32 here (88.8 KB). The arm exists to be measured, not as a default.
        if (dv > 32) { dv = 32; }
        auto* q = reinterpret_cast<const QkChunk<64>*>(qk);
        auto* c = reinterpret_cast<const ControlChunk<64>*>(control);
        switch (dv) {
        case 32:
            return launch<64, 32>(args, q, c, execution.stream);
        case 16:
            return launch<64, 16>(args, q, c, execution.stream);
        default:
            return launch<64, 8>(args, q, c, execution.stream);
        }
    }
    auto* q = reinterpret_cast<const QkChunk<16>*>(qk);
    auto* c = reinterpret_cast<const ControlChunk<16>*>(control);
    switch (dv) {
    case 64:
        return launch<16, 64>(args, q, c, execution.stream);
    case 32:
        return launch<16, 32>(args, q, c, execution.stream);
    case 16:
        return launch<16, 16>(args, q, c, execution.stream);
    default:
        return launch<16, 8>(args, q, c, execution.stream);
    }
}

} // namespace ninfer::ops::detail::gated_delta_net::chunked
