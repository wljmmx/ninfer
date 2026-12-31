// DFlash2 calibrated Tree-16 selector kernels (port of Strata v0.2.47
// `engine/src/kernels/cuda/dflash2.cu`, the `#if STRATA_Q4_LITE && STRATA_RTX30_CUDA` block added
// by b2f155e9c / #12062).
//
// Kept in its own translation unit instead of editing the vendored `dflash2_kernels.cu`
// (engine 0.1.79): the vendored file stays verbatim and is still what produces the chain drafts.
// Nothing calls `df2_select_tree16_calibrated` yet: a Tree-16 selector result is only useful once a
// tree verification pass consumes it, and ninfer's verify/accept path is chain/rectangle-shaped
// (`speculative_prepare_verify_inputs`). See docs/maintainer/dflash2-tree16-v0247-port.md for the
// integration split; this file is the production selector half of that port.
//
// Contract (identical to upstream):
//   * rank must be 256, rows in [1, 14], prob_lattice is device scratch of rows * 256 floats.
//   * `df2_build_prob_lattice_kernel` builds, per row, the ancestor-conditioned candidate
//     probabilities: tanh-free softmax((unary[c] + beta * <pred[prev], hp[row]> * succ[tok]),
//     scaled by 1/tau). Row 0 takes prev = anchor_tok and beta = beta0; deeper rows take each of
//     the 16 predecessor candidates of the previous row and beta = beta_deep. When log_z_tail is
//     supplied, each row's mass is scaled by P(top-16) = Z_top / (Z_top + exp(log_z_tail)).
//   * `df2_select_tree16_from_lattice_kernel` runs the exact best-first expansion over that lattice
//     (same tie-break as `strata::spec::select_tree16_calibrated_host`).
#include "strata/kernels/dflash2.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

// The calibrated selector works on the 256-wide selector codebooks only.
constexpr int kTree16Rank = 256;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float tree16_bf16(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

// One value of a ggml Q4_0 row: (q - 8) * d, block = 16-byte fp16 scale + 16 packed nibbles
// (value j in the low nibble of byte j, value j+16 in the high nibble).
__device__ __forceinline__ float tree16_q4_at(const uint8_t* row, int i) {
    const int b = i >> 5;
    const int j = i & 31;
    const uint8_t* blk = row + (size_t) b * 18;
    const uint16_t d16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(d16));
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (int) (byte & 0x0f) : (int) (byte >> 4);
    return (float) (q - 8) * d;
}

__device__ __forceinline__ float tree16_wsum32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

// Dot product of one 8-value lane slice of the fused predecessor*hp vector with a successor row.
template <bool Q4>
__device__ __forceinline__ float tree16_cal_dot8(const float* vp_reg, const void* succ_row, int lane) {
    float acc = 0.0f;
    if constexpr (Q4) {
        const float* sf = static_cast<const float*>(succ_row) + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc = fmaf(sf[e], vp_reg[e], acc); }
    } else {
        const uint16_t* sb = static_cast<const uint16_t*>(succ_row) + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(sb);
        const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc = fmaf(__uint_as_float(u4[e] << 16), vp_reg[e * 2], acc);
            acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp_reg[e * 2 + 1], acc);
        }
    }
    return tree16_wsum32(acc);
}

// Multi-CTA calibrated probability lattice builder for Tree-16 selection (rank == 256, rows in
// [1, 14]). Grid: dim3(rows), Block: 512 threads (16 warps).
// Output layout: row 0 -> prob_lattice[0..15]; row r >= 1 -> prob_lattice[(r * 16 + p) * 16 + c].
template <bool Q4>
__global__ void __launch_bounds__(512, 1) df2_build_prob_lattice_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank,
    const int32_t* __restrict__ anchor_tok, float tau, float beta0, float beta_deep,
    float* __restrict__ prob_lattice, const float* __restrict__ log_z_tail) {
    __shared__ float s_hp[256];
    __shared__ float s_vp[256];
    __shared__ float s_unary[16];
    __shared__ int32_t s_tok_cur[16];
    __shared__ int32_t s_tok_prev[16];
    __shared__ uint8_t s_real_cur[16];
    __shared__ uint8_t s_real_prev[16];
    __shared__ float s_sc[16][16];
    __shared__ float s_p_in_top;
    // Storage sized exactly for the specialization: 8 KiB for BF16, 16 KiB for Q4_0.
    __align__(16) __shared__ typename std::conditional<Q4, float, uint16_t>::type s_succ[16][256];

    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_tau = 1.0f / fmaxf(0.1f, fminf(10.0f, tau));
    const float beta = (r == 0) ? beta0 : beta_deep;

    if (tid < rank) { s_hp[tid] = hp[(size_t) r * rank + tid]; }
    if (tid < 16) {
        const int32_t id = tok[(size_t) r * kDf2TopK + tid];
        const float u = unary[(size_t) r * kDf2TopK + tid];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_cur[tid] = ok ? id : 0;
        s_unary[tid] = ok ? u : -INFINITY;
        s_real_cur[tid] = ok ? 1u : 0u;
    } else if (r >= 1 && tid < 32) {
        const int p = tid - 16;
        const int32_t id = tok[(size_t) (r - 1) * kDf2TopK + p];
        const float u = unary[(size_t) (r - 1) * kDf2TopK + p];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_prev[p] = ok ? id : 0;
        s_real_prev[p] = ok ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        float pit = 1.0f;
        if (log_z_tail != nullptr) {
            bool any_v = false;
            float umax = -INFINITY;
            for (int j = 0; j < 16; ++j) {
                if (s_real_cur[j] != 0u) {
                    if (!any_v || s_unary[j] > umax) { umax = s_unary[j]; }
                    any_v = true;
                }
            }
            if (any_v) {
                const float lzt = log_z_tail[r];
                const float um = (lzt > umax) ? lzt : umax;
                float z_top = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    if (s_real_cur[j] != 0u) { z_top += expf(s_unary[j] - um); }
                }
                const float denom = z_top + expf(lzt - um);
                pit = (denom > 0.0f) ? (z_top / denom) : 0.0f;
            } else {
                pit = 0.0f;
            }
        }
        s_p_in_top = pit;
    }

    // Only the BF16 specialization reads this; [[maybe_unused]] keeps the Q4_0 instantiation quiet.
    [[maybe_unused]] const bool bf16_aligned =
        !Q4 && ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);

    // Cooperatively stage all 16 successor rows into shared memory once per CTA.
    if constexpr (Q4) {
        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) +
                             (size_t) s_tok_cur[warp] * (rank / 32 * 18);
        if (s_real_cur[warp] != 0u) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_succ[warp][lane * 8 + e] = tree16_q4_at(row, lane * 8 + e);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) { s_succ[warp][lane * 8 + e] = 0.0f; }
        }
    } else {
        if (s_real_cur[warp] != 0u) {
            const uint16_t* row = succ_cb + (size_t) s_tok_cur[warp] * rank + lane * 8;
            if (bf16_aligned) {
                *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) =
                    *reinterpret_cast<const uint4*>(row);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) { s_succ[warp][lane * 8 + e] = row[e]; }
            }
        } else {
            *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (r == 0) {
        int32_t anc = *anchor_tok;
        if (anc < 0) { anc = 0; }
        if (tid < rank) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) +
                                      (size_t) anc * (rank / 32 * 18);
                s_vp[tid] = tree16_q4_at(prow, tid) * s_hp[tid];
            } else {
                s_vp[tid] = tree16_bf16(pred_cb[(size_t) anc * rank + tid]) * s_hp[tid];
            }
        }
        __syncthreads();
        float vp_reg[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { vp_reg[e] = s_vp[lane * 8 + e]; }
        const float dot = tree16_cal_dot8<Q4>(vp_reg, &s_succ[warp][0], lane);
        if (lane == 0) {
            s_sc[0][warp] = (s_real_cur[warp] != 0u) ? fmaf(beta, dot, s_unary[warp]) : -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            const bool ok_l = (lane < 16) && (s_real_cur[lane] != 0u);
            const float sc_l = ok_l ? s_sc[0][lane] : -INFINITY;
            int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
            float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
                const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
                if (ovalid && (!valid || ov > mx)) {
                    mx = ov;
                    valid = 1;
                }
            }
            const int any_v = __shfl_sync(0xffffffffu, valid, 0);
            const float rmx = __shfl_sync(0xffffffffu, mx, 0);
            const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
            float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, off); }
            const float rsum = __shfl_sync(0xffffffffu, sum, 0);
            if (lane < 16) {
                prob_lattice[lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
            }
        }
    } else {
        __syncthreads();
        const int p = warp;
        const bool ok_p = (s_real_prev[p] != 0u);
        float vp_reg[8];
        if (ok_p) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) +
                                      (size_t) s_tok_prev[p] * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    vp_reg[e] = tree16_q4_at(prow, lane * 8 + e) * s_hp[lane * 8 + e];
                }
            } else {
                const uint16_t* prow = pred_cb + (size_t) s_tok_prev[p] * rank + lane * 8;
                if (bf16_aligned) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(prow);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        vp_reg[e * 2] = __uint_as_float(u4[e] << 16) * s_hp[lane * 8 + e * 2];
                        vp_reg[e * 2 + 1] =
                            __uint_as_float(u4[e] & 0xffff0000u) * s_hp[lane * 8 + e * 2 + 1];
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        vp_reg[e] = tree16_bf16(prow[e]) * s_hp[lane * 8 + e];
                    }
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) { vp_reg[e] = 0.0f; }
        }
        for (int c = 0; c < 16; ++c) {
            const float dot = (ok_p && s_real_cur[c] != 0u)
                                  ? tree16_cal_dot8<Q4>(vp_reg, &s_succ[c][0], lane)
                                  : 0.0f;
            if (lane == 0) {
                s_sc[p][c] =
                    (ok_p && s_real_cur[c] != 0u) ? fmaf(beta, dot, s_unary[c]) : -INFINITY;
            }
        }
        __syncwarp();
        const bool ok_l = (lane < 16) && ok_p && (s_real_cur[lane] != 0u);
        const float sc_l = ok_l ? s_sc[p][lane] : -INFINITY;
        int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
        float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
            const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
            if (ovalid && (!valid || ov > mx)) {
                mx = ov;
                valid = 1;
            }
        }
        const int any_v = __shfl_sync(0xffffffffu, valid, 0);
        const float rmx = __shfl_sync(0xffffffffu, mx, 0);
        const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
        float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, off); }
        const float rsum = __shfl_sync(0xffffffffu, sum, 0);
        if (lane < 16) {
            prob_lattice[(size_t) (r * 16 + p) * 16u + lane] =
                ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
        }
    }
}

// Single-CTA exact best-first Tree-16 selector consuming the precomputed probability lattice.
__global__ void __launch_bounds__(512, 1) df2_select_tree16_from_lattice_kernel(
    const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const float* __restrict__ prob_lattice, int rows, int max_nodes,
    const int32_t* __restrict__ anchor_tok, float gamma, int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_parent, int32_t* __restrict__ out_depth,
    uint32_t* __restrict__ out_anc, float* __restrict__ out_reach) {
    __shared__ int32_t s_tok[14][16];
    __shared__ uint8_t s_real[14][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[13][16][16];

    __shared__ int32_t t_tok[16];
    __shared__ int32_t t_par[16];
    __shared__ int32_t t_dep[16];
    __shared__ uint32_t t_anc[16];
    __shared__ float t_reach[16];
    __shared__ int8_t t_cidx[16];
    __shared__ uint16_t t_exp[16];

    __shared__ uint8_t s_best_ok[16];
    __shared__ float s_best_sc[16];
    __shared__ int8_t s_best_c[16];
    __shared__ int32_t s_best_id[16];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int budget = (max_nodes < 2) ? 2 : (max_nodes > 16 ? 16 : max_nodes);
    const float g_clamped = fmaxf(0.1f, fminf(1.0f, gamma));

    const int total_cands = rows * 16;
    for (int idx = tid; idx < total_cands; idx += 512) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int32_t id = tok[idx];
        const float u = unary[idx];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok[r][c] = ok ? id : 0;
        s_real[r][c] = ok ? 1u : 0u;
    }
    if (tid < 16) { s_p0[tid] = prob_lattice[tid]; }
    const int pair_elems = (rows > 1) ? ((rows - 1) * 256) : 0;
    for (int idx = tid; idx < pair_elems; idx += 512) {
        const int r = idx >> 8;
        const int rem = idx & 255;
        s_prob[r][rem >> 4][rem & 15] = prob_lattice[256 + idx];
    }
    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        t_cidx[0] = -1;
        t_exp[0] = 0u;
    }
    if (warp == 0 && lane >= 1 && lane < 16) {
        t_tok[lane] = 0;
        t_par[lane] = 0;
        t_dep[lane] = rows;
        t_anc[lane] = 1u;
        t_reach[lane] = 0.0f;
        t_cidx[lane] = -1;
        t_exp[lane] = 0u;
    }
    __syncthreads();

    for (int step = 1; step < budget; ++step) {
        if (warp < step) {
            const int u = warp;
            const int d = t_dep[u];
            const int pc = (int) t_cidx[u];
            const bool parent_ok =
                (d < rows) && (d == 0 || (pc >= 0 && s_real[d - 1][pc] != 0u));
            int my_ok = 0;
            float my_sc = -1.0f;
            int my_c = 16;
            int32_t my_id = 0x7fffffff;
            if (parent_ok && lane < 16) {
                const int c = lane;
                if ((((t_exp[u] >> c) & 1u) == 0u) && (s_real[d][c] != 0u)) {
                    const int32_t cid = s_tok[d][c];
                    bool dup = false;
                    for (int v = u + 1; v < step; ++v) {
                        if (t_par[v] == u && t_tok[v] == cid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        const float tr =
                            ((d == 0) ? s_p0[c] : s_prob[d - 1][pc][c]) * g_clamped;
                        my_ok = 1;
                        my_sc = t_reach[u] * tr;
                        my_c = c;
                        my_id = cid;
                    }
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, my_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, my_sc, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, my_c, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, my_id, off);
                if (o_ok && (!my_ok || o_sc > my_sc ||
                             (o_sc == my_sc && (o_id < my_id || (o_id == my_id && o_c < my_c))))) {
                    my_ok = 1;
                    my_sc = o_sc;
                    my_c = o_c;
                    my_id = o_id;
                }
            }
            if (lane == 0) {
                s_best_ok[u] = (uint8_t) my_ok;
                s_best_sc[u] = my_sc;
                s_best_c[u] = (int8_t) (my_ok ? my_c : -1);
                s_best_id[u] = my_id;
            }
        }
        __syncthreads();
        if (warp == 0) {
            int u_ok = (lane < step) ? (int) s_best_ok[lane] : 0;
            float u_sc = u_ok ? s_best_sc[lane] : -1.0f;
            int u_idx = lane;
            int32_t u_id = u_ok ? s_best_id[lane] : 0x7fffffff;
            int u_c = u_ok ? (int) s_best_c[lane] : -1;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, u_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, u_sc, off);
                const int o_idx = __shfl_xor_sync(0xffffffffu, u_idx, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, u_id, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, u_c, off);
                if (o_ok && (!u_ok || o_sc > u_sc ||
                             (o_sc == u_sc && (o_idx < u_idx || (o_idx == u_idx && o_id < u_id))))) {
                    u_ok = 1;
                    u_sc = o_sc;
                    u_idx = o_idx;
                    u_id = o_id;
                    u_c = o_c;
                }
            }
            if (lane == 0) {
                if (!u_ok) {
                    t_tok[step] = t_tok[0];
                    t_par[step] = 0;
                    t_dep[step] = rows;
                    t_anc[step] = 1u;
                    t_reach[step] = 0.0f;
                    t_cidx[step] = -1;
                    t_exp[step] = 0u;
                } else {
                    t_tok[step] = u_id;
                    t_par[step] = u_idx;
                    t_dep[step] = t_dep[u_idx] + 1;
                    t_anc[step] = t_anc[u_idx] | (1u << u_idx);
                    t_reach[step] = u_sc;
                    t_cidx[step] = (int8_t) u_c;
                    t_exp[u_idx] = (uint16_t) (t_exp[u_idx] | (uint16_t(1u) << u_c));
                    t_exp[step] = 0u;
                }
            }
        }
        __syncthreads();
    }

    if (tid < budget) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
}

// ---- Tree-16 verify frame (T16-C) -------------------------------------------------------------
// Materialises the Tree-16 verify-frame contract (execution/tree16_verify.h) for one row from the
// selector's plan slots: one column per tree node in best-first order, positions base + depth (which
// are not monotone in column order), and the per-column visibility band (strict ancestors | self).
// Tail columns repeat the last live position and carry visible = 0 (inert; the causal attention op
// contract requires tail columns to repeat the last live position and produce exact zero).
__global__ void df2_tree16_build_verify_frame_kernel(
    const int32_t* __restrict__ tok, const int32_t* __restrict__ parent,
    const int32_t* __restrict__ depth, const uint32_t* __restrict__ anc_mask,
    const float* __restrict__ reach, int rows, int slots, int columns,
    const int32_t* __restrict__ base_position, const int32_t* __restrict__ base_rope_position,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ out_cache_positions,
    int32_t* __restrict__ out_rope_positions, uint32_t* __restrict__ out_visible,
    int32_t* __restrict__ out_parent, int32_t* __restrict__ out_valid_nodes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    const int base = *base_position;
    const int rope_base = base_rope_position != nullptr ? *base_rope_position : base;
    // Same admitted-node prefix the host normalizer (tree16_plan_from_selector_slots) uses.
    int T = 1;
    for (int u = 1; u < slots; ++u) {
        const bool admitted = parent[u] >= 0 && parent[u] < u && depth[u] >= 1 &&
                              depth[u] <= rows && reach[u] > 0.0f;
        if (!admitted) { break; }
        T = u + 1;
    }
    const uint32_t live_mask = (T >= 32) ? 0xffffffffu : ((1u << T) - 1u);
    const int tail_pos = base + depth[T - 1];
    const int tail_rope = rope_base + depth[T - 1];
    for (int u = 0; u < columns; ++u) {
        if (u < T) {
            out_ids[u] = tok[u];
            out_cache_positions[u] = base + depth[u];
            out_rope_positions[u] = rope_base + depth[u];
            const uint32_t ancestors = (u == 0) ? 0u : anc_mask[u];
            out_visible[u] = (ancestors | (1u << u)) & live_mask;
            out_parent[u] = (u == 0) ? -1 : parent[u];
        } else {
            out_ids[u] = tok[0];
            out_cache_positions[u] = tail_pos;
            out_rope_positions[u] = tail_rope;
            out_visible[u] = 0u;
            out_parent[u] = -1;
        }
    }
    *out_valid_nodes = T;
}

// Greedy tree accept: one thread walks the tree from the anchor (column 0) following the target's
// per-node token and emits the accepted path/metadata. Tail columns (parent = -1 from the frame
// builder) can never be entered, so `active_T` may be the verify width without a device readback of
// the live node count. Host reference: strata::spec::walk_tree16_greedy.
__global__ void df2_tree16_accept_greedy_kernel(
    const int32_t* __restrict__ tree_tok, const int32_t* __restrict__ tree_parent,
    const int32_t* __restrict__ target_tokens, int active_T, int columns,
    int32_t* __restrict__ out_path, int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_accepted, int32_t* __restrict__ out_licensed_count,
    int32_t* __restrict__ out_licensed_tokens) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    if (active_T < 1 || active_T > 16 || columns < active_T || columns > 16) {
        *out_accepted = -1;
        *out_licensed_count = 0;
        return;
    }
    int u = 0;
    int a = 0;
    out_path[0] = 0;
    out_emitted[0] = target_tokens[0];
    while (true) {
        const int32_t target = target_tokens[u];
        int match = -1;
        for (int v = u + 1; v < active_T; ++v) {
            if (tree_parent[v] == u && tree_tok[v] == target) {
                match = v;
                break;
            }
        }
        if (match < 0) { break; }
        ++a;
        out_path[a] = match;
        out_emitted[a] = target_tokens[match];
        u = match;
    }
    *out_accepted = a;
    *out_licensed_count = a + 1;
    for (int c = 0; c < columns; ++c) {
        out_licensed_tokens[c] = (c <= a) ? out_emitted[c] : 0;
    }
}

// ---------------------------------------------------------------------------------------------------
// T16-D/E dense tree verify kernels.
//
// These are the acceptance and dense-attention half of the tree verifier. They are VRAM-only and
// default-off: the policy gate (execution/tree16_verify.h) refuses indexed (QSA) layers and
// non-BF16 dense KV, and the verifier wiring into TextContext is still gated until the GDN/PLE
// per-node path lands (see docs/maintainer/dflash2-tree16-t16e-dense-ops.md).
//
// All tensors are batch-major in the same column layout the verify rectangle uses: column index
// (u, batch) is stored at flat `u + columns * b` for [columns, batch] tensors and at
// `d + D * (head + Hheads * (u + columns * b))` for [D, heads, columns, batch] tensors.

// Greedy tree accept correction/bonus hidden: out[d, b] = hidden[d, path[b, accepted[b]], b] where
// accepted[b] is the number of accepted draft tokens (0..columns-1) and path[b, a] is the last
// accepted node column (the node whose target token is the bonus/correction token). Chain verifies
// this with speculative_select_accepted_hidden using selector = accepted column index = a.
__global__ void df2_tree16_gather_hidden_kernel(const uint16_t* __restrict__ hidden,
                                                const int32_t* __restrict__ path,
                                                const int32_t* __restrict__ accepted,
                                                uint16_t* __restrict__ out, int rows, int columns,
                                                int batch) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * batch;
    if (idx >= total) { return; }
    const int d = static_cast<int>(idx % rows);
    const int b = static_cast<int>(idx / rows);
    uint16_t value = 0;
    const int a = accepted[b];
    if (a >= 0 && a < columns) {
        const int col = path[static_cast<int64_t>(b) * columns + a];
        if (col >= 0 && col < columns) {
            value = hidden[(static_cast<int64_t>(b) * columns + col) * rows + d];
        }
    }
    out[idx] = value;
}

// PLE nine-column history commit along an accepted tree path. Mirrors ops::ple_state_extract,
// which advances by the prefix count: here the accepted tokens are records at the path columns
// path[b, 0..count-1] (count = licensed_count = a + 1). `before`/`after` address the same history
// pool [channels, 9, slots] (<= 2-byte strides in elements), `records` is [channels, columns,
// batch] from the verify window. The complete result is loaded before any write, so before and
// after may be the same tensor.
__global__ void df2_tree16_ple_commit_path_kernel(const uint16_t* __restrict__ before,
                                                  const uint16_t* __restrict__ records,
                                                  const int32_t* __restrict__ path,
                                                  const int32_t* __restrict__ counts,
                                                  const int32_t* __restrict__ slots,
                                                  uint16_t* __restrict__ after, int channels,
                                                  int columns) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    const int b = blockIdx.y;
    const int count = counts[b];
    if (count < 1 || count > columns) { return; }
    uint16_t values[9];
    for (int j = 0; j < 9; ++j) {
        const int k = count - 9 + j;
        if (k < 0) {
            const int slot = slots[b];
            values[j] = before[static_cast<int64_t>(c) + static_cast<int64_t>(channels) *
                                                              ((k + 9) + 9 * static_cast<int64_t>(slot))];
        } else {
            const int col = path[static_cast<int64_t>(b) * columns + k];
            if (col < 0 || col >= columns) { return; }
            values[j] = records[static_cast<int64_t>(c) +
                                static_cast<int64_t>(channels) *
                                    (col + static_cast<int64_t>(columns) * b)];
        }
    }
    const int slot = slots[b];
    for (int j = 0; j < 9; ++j) {
        after[static_cast<int64_t>(c) +
              static_cast<int64_t>(channels) * (j + 9 * static_cast<int64_t>(slot))] = values[j];
    }
}

// Column-addressed KV scratch staging for the dense masked verifier: K stays BF16 and V is the
// cache profile's FP16_RNE(BF16 input). Layout matches the per-column K/V operands [D, Hkv,
// columns, batch]; no persistent cache byte is touched here.
__global__ void df2_tree16_stage_kv_kernel(const uint16_t* __restrict__ k,
                                           const uint16_t* __restrict__ v,
                                           uint16_t* __restrict__ k_scratch,
                                           uint16_t* __restrict__ v_scratch, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        k_scratch[i] = k[i];
        const float value = tree16_bf16(v[i]);
        v_scratch[i] = __half_as_ushort(__float2half_rn(value));
    }
}

// Accepted-path KV commit into a BF16 paged cache: for each row b and each accepted path step k in
// [0, count), copies column path[b, k] from the layer scratch into the persistent cache row at the
// contiguous position base_position[b] + k (page = pos >> 6, entry = pos & 63). Absent pages
// (negative block-table entries) are skipped. K is BF16 and V is FP16, matching the cache profile.
__global__ void df2_tree16_commit_kv_kernel(const uint16_t* __restrict__ k_scratch,
                                            const uint16_t* __restrict__ v_scratch,
                                            uint16_t* __restrict__ k_pages,
                                            uint16_t* __restrict__ v_pages,
                                            const int32_t* __restrict__ block_tables,
                                            const int32_t* __restrict__ kv_table_rows,
                                            const int32_t* __restrict__ path,
                                            const int32_t* __restrict__ counts,
                                            const int32_t* __restrict__ base_positions,
                                            int head_dim, int kv_heads, int columns,
                                            int logical_pages) {
    const int k = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int count = counts[b];
    if (k >= count) { return; }
    const int col = path[static_cast<int64_t>(b) * columns + k];
    if (col < 0 || col >= columns) { return; }
    const int pos = base_positions[b] + k;
    const int table_row = kv_table_rows != nullptr ? kv_table_rows[b] : 0;
    const int page = block_tables[static_cast<int64_t>(table_row) * logical_pages + (pos >> 6)];
    if (page < 0) { return; }
    const int off = pos & 63;
    const int64_t cache_base = static_cast<int64_t>(head_dim) * 64 *
                               (h + static_cast<int64_t>(kv_heads) * page);
    const int64_t scratch_base =
        static_cast<int64_t>(head_dim) *
        (h + static_cast<int64_t>(kv_heads) * (col + static_cast<int64_t>(columns) * b));
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_pages[cache_base + static_cast<int64_t>(head_dim) * off + d] =
            k_scratch[scratch_base + d];
        v_pages[cache_base + static_cast<int64_t>(head_dim) * off + d] =
            v_scratch[scratch_base + d];
    }
}

// Masked dense tree attention (BF16 paged KV). One block per (query column, batch row, query
// head), 256 threads arranged as 8 warps: warp w computes the score of key tile slot w (one key
// per warp, eight keys per tile), then every thread updates its own online-softmax partial and
// its share of the output row. Query column u attends the persistent cache positions [0, base)
// (base = cache_positions[0, b]) plus the scratch columns c whose bit is set in visible[u, b]
// (strict ancestors | self); absent pages (negative table entry) are masked out. Tail columns
// (u >= T or visible == 0) write exact BF16 zero. This reference route is O(base) per query and
// is a correctness-first building block, not the tiled production attention.
__global__ void df2_tree16_attention_masked_bf16_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_scratch,
    const uint16_t* __restrict__ v_scratch, const int32_t* __restrict__ cache_positions,
    const uint32_t* __restrict__ visible, const int32_t* __restrict__ valid_nodes,
    const uint16_t* __restrict__ k_pages, const uint16_t* __restrict__ v_pages,
    const int32_t* __restrict__ block_tables, const int32_t* __restrict__ kv_table_rows,
    int head_dim, int query_heads, int kv_heads, int columns, int logical_pages, float scale,
    uint16_t* __restrict__ out) {
    constexpr int kWarps = 8;
    constexpr int kLanes = 32;
    const int u = blockIdx.x;
    const int b = blockIdx.y;
    const int hq = blockIdx.z;
    const int D = head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & (kLanes - 1);
    const int warp = tid >> 5;
    const int dims_per_lane = D / kLanes;
    const int64_t out_base =
        static_cast<int64_t>(D) *
        (hq + static_cast<int64_t>(query_heads) * (u + static_cast<int64_t>(columns) * b));
    int T = valid_nodes[b];
    if (T > columns) { T = columns; }
    const uint32_t band =
        T > 0 ? (visible[u + columns * b] & ((1u << T) - 1u)) : 0u;
    if (u >= T || band == 0u || dims_per_lane < 1 || dims_per_lane > 16) {
        for (int d = tid; d < D; d += blockDim.x) { out[out_base + d] = 0; }
        return;
    }

    float qreg[16];
    float oreg[16];
    const int64_t q_base =
        static_cast<int64_t>(D) *
        (hq + static_cast<int64_t>(query_heads) * (u + static_cast<int64_t>(columns) * b));
    for (int i = 0; i < dims_per_lane; ++i) {
        qreg[i] = tree16_bf16(q[q_base + lane + 32 * i]);
        oreg[i] = 0.0f;
    }
    const int group = query_heads / kv_heads;
    const int hkv = hq / group;
    const int base = cache_positions[columns * b];
    const int table_row = kv_table_rows != nullptr ? kv_table_rows[b] : 0;
    const int32_t* table =
        block_tables + static_cast<int64_t>(table_row) * logical_pages;

    __shared__ float s_scores[kWarps];
    __shared__ int s_scratch_cols[16];
    __shared__ int s_scratch_count;
    float m = -INFINITY;
    float l = 0.0f;
    const auto read_key_k = [&](int key, int warp_index) {
        const int page = table[key >> 6];
        if (page < 0) {
            if (lane == 0) { s_scores[warp_index] = -INFINITY; }
            return;
        }
        const int off = key & 63;
        const int64_t kb =
            static_cast<int64_t>(D) * 64 * (hkv + static_cast<int64_t>(kv_heads) * page) +
            static_cast<int64_t>(D) * off;
        float dot = 0.0f;
        for (int i = 0; i < dims_per_lane; ++i) {
            dot += qreg[i] * tree16_bf16(k_pages[kb + lane + 32 * i]);
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) { dot += __shfl_xor_sync(0xffffffffu, dot, sh); }
        if (lane == 0) { s_scores[warp_index] = dot * scale; }
    };
    int k0 = 0;
    while (k0 < base) {
        const int key = k0 + warp;
        if (key < base) {
            read_key_k(key, warp);
        } else if (lane == 0) {
            s_scores[warp] = -INFINITY;
        }
        __syncthreads();
        const int tile_n = (base - k0) < kWarps ? (base - k0) : kWarps;
        float tile_max = -INFINITY;
        for (int j = 0; j < tile_n; ++j) { tile_max = fmaxf(tile_max, s_scores[j]); }
        if (tile_max > -INFINITY) {
            const float m_new = fmaxf(m, tile_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            l *= alpha;
            for (int i = 0; i < dims_per_lane; ++i) { oreg[i] *= alpha; }
            m = m_new;
            for (int j = 0; j < tile_n; ++j) {
                const float score = s_scores[j];
                if (score == -INFINITY) { continue; }
                const int key_j = k0 + j;
                const int page = table[key_j >> 6];
                if (page < 0) { continue; }
                const int off = key_j & 63;
                const int64_t vb =
                    static_cast<int64_t>(D) * 64 *
                        (hkv + static_cast<int64_t>(kv_heads) * page) +
                    static_cast<int64_t>(D) * off;
                const float p = __expf(score - m);
                l += p;
                for (int i = 0; i < dims_per_lane; ++i) {
                    oreg[i] += p * __half2float(__ushort_as_half(v_pages[vb + lane + 32 * i]));
                }
            }
        }
        k0 += kWarps;
        __syncthreads();
    }
    if (tid == 0) {
        int n = 0;
        for (int c = 0; c < T && c < columns; ++c) {
            if ((band >> c) & 1u) { s_scratch_cols[n++] = c; }
        }
        s_scratch_count = n;
    }
    __syncthreads();
    const int n_scratch = s_scratch_count;
    int k0s = 0;
    while (k0s < n_scratch) {
        const int idx = k0s + warp;
        if (idx < n_scratch) {
            const int col = s_scratch_cols[idx];
            const int64_t kb =
                static_cast<int64_t>(D) *
                (hkv + static_cast<int64_t>(kv_heads) * (col + static_cast<int64_t>(columns) * b));
            float dot = 0.0f;
            for (int i = 0; i < dims_per_lane; ++i) {
                dot += qreg[i] * tree16_bf16(k_scratch[kb + lane + 32 * i]);
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) { dot += __shfl_xor_sync(0xffffffffu, dot, sh); }
            if (lane == 0) { s_scores[warp] = dot * scale; }
        } else if (lane == 0) {
            s_scores[warp] = -INFINITY;
        }
        __syncthreads();
        const int tile_n = (n_scratch - k0s) < kWarps ? (n_scratch - k0s) : kWarps;
        float tile_max = -INFINITY;
        for (int j = 0; j < tile_n; ++j) { tile_max = fmaxf(tile_max, s_scores[j]); }
        if (tile_max > -INFINITY) {
            const float m_new = fmaxf(m, tile_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            l *= alpha;
            for (int i = 0; i < dims_per_lane; ++i) { oreg[i] *= alpha; }
            m = m_new;
            for (int j = 0; j < tile_n; ++j) {
                const float score = s_scores[j];
                if (score == -INFINITY) { continue; }
                const int col = s_scratch_cols[k0s + j];
                const int64_t vb =
                    static_cast<int64_t>(D) *
                    (hkv + static_cast<int64_t>(kv_heads) *
                               (col + static_cast<int64_t>(columns) * b));
                const float p = __expf(score - m);
                l += p;
                for (int i = 0; i < dims_per_lane; ++i) {
                    oreg[i] += p * __half2float(__ushort_as_half(v_scratch[vb + lane + 32 * i]));
                }
            }
        }
        k0s += kWarps;
        __syncthreads();
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int i = 0; i < dims_per_lane; ++i) {
        const __nv_bfloat16 value = __float2bfloat16(oreg[i] * inv_l);
        out[out_base + lane + 32 * i] = *reinterpret_cast<const uint16_t*>(&value);
    }
}

} // namespace

void df2_select_tree16_calibrated(const float* hp, const float* unary, const int32_t* tok,
                                  const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                                  int rows, int max_nodes, const int32_t* anchor_tok, float tau,
                                  float beta0, float beta_deep, float gamma, float* prob_lattice,
                                  int32_t* out_tok, int32_t* out_parent, int32_t* out_depth,
                                  uint32_t* out_anc, float* out_reach, void* stream, bool q4_cb,
                                  const float* log_z_tail) {
    if (rank != kTree16Rank) {
        throw std::invalid_argument("df2_select_tree16_calibrated: selector rank must be 256");
    }
    if (rows < 1 || rows > 14) {
        throw std::invalid_argument("df2_select_tree16_calibrated: rows must be in [1, 14]");
    }
    if (prob_lattice == nullptr) {
        throw std::invalid_argument("df2_select_tree16_calibrated: prob_lattice is null");
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (q4_cb) {
        df2_build_prob_lattice_kernel<true><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice,
            log_z_tail);
    } else {
        df2_build_prob_lattice_kernel<false><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice,
            log_z_tail);
    }
    df2_select_tree16_from_lattice_kernel<<<1, 512, 0, st>>>(
        unary, tok, prob_lattice, rows, max_nodes, anchor_tok, gamma, out_tok, out_parent,
        out_depth, out_anc, out_reach);
    check("df2_select_tree16_calibrated");
}

void df2_tree16_build_verify_frame(const int32_t* tok, const int32_t* parent, const int32_t* depth,
                                   const uint32_t* anc_mask, const float* reach, int rows, int slots,
                                   int columns, const int32_t* base_position,
                                   const int32_t* base_rope_position, int32_t* out_ids,
                                   int32_t* out_cache_positions, int32_t* out_rope_positions,
                                   uint32_t* out_visible, int32_t* out_parent,
                                   int32_t* out_valid_nodes, void* stream) {
    if (rows < 1 || rows > 14) {
        throw std::invalid_argument("df2_tree16_build_verify_frame: rows must be in [1, 14]");
    }
    if (slots < 1 || slots > 16 || columns < slots || columns > 16) {
        throw std::invalid_argument("df2_tree16_build_verify_frame: slots/columns out of range");
    }
    if (tok == nullptr || parent == nullptr || depth == nullptr || anc_mask == nullptr ||
        reach == nullptr || base_position == nullptr || out_ids == nullptr ||
        out_cache_positions == nullptr || out_rope_positions == nullptr || out_visible == nullptr ||
        out_parent == nullptr || out_valid_nodes == nullptr) {
        throw std::invalid_argument("df2_tree16_build_verify_frame: null argument");
    }
    const cudaStream_t st = (cudaStream_t) stream;
    df2_tree16_build_verify_frame_kernel<<<1, 32, 0, st>>>(
        tok, parent, depth, anc_mask, reach, rows, slots, columns, base_position, base_rope_position,
        out_ids, out_cache_positions, out_rope_positions, out_visible, out_parent, out_valid_nodes);
    check("df2_tree16_build_verify_frame");
}

void df2_tree16_accept_greedy(const int32_t* tree_tok, const int32_t* tree_parent,
                              const int32_t* target_tokens, int active_T, int columns,
                              int32_t* out_path, int32_t* out_emitted, int32_t* out_accepted,
                              int32_t* out_licensed_count, int32_t* out_licensed_tokens,
                              void* stream) {
    if (active_T < 1 || active_T > 16 || columns < active_T || columns > 16) {
        throw std::invalid_argument("df2_tree16_accept_greedy: active_T/columns out of range");
    }
    if (tree_tok == nullptr || tree_parent == nullptr || target_tokens == nullptr ||
        out_path == nullptr || out_emitted == nullptr || out_accepted == nullptr ||
        out_licensed_count == nullptr || out_licensed_tokens == nullptr) {
        throw std::invalid_argument("df2_tree16_accept_greedy: null argument");
    }
    const cudaStream_t st = (cudaStream_t) stream;
    df2_tree16_accept_greedy_kernel<<<1, 32, 0, st>>>(
        tree_tok, tree_parent, target_tokens, active_T, columns, out_path, out_emitted,
        out_accepted, out_licensed_count, out_licensed_tokens);
    check("df2_tree16_accept_greedy");
}

void df2_tree16_gather_hidden_bf16(const void* hidden, const int32_t* path,
                                   const int32_t* accepted, void* out, int rows, int columns,
                                   int batch, void* stream) {
    if (rows < 1 || columns < 1 || columns > 16 || batch < 1) {
        throw std::invalid_argument("df2_tree16_gather_hidden_bf16: shape out of range");
    }
    if (hidden == nullptr || path == nullptr || accepted == nullptr || out == nullptr) {
        throw std::invalid_argument("df2_tree16_gather_hidden_bf16: null argument");
    }
    const int64_t total = static_cast<int64_t>(rows) * batch;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    df2_tree16_gather_hidden_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(hidden), path, accepted, static_cast<uint16_t*>(out), rows,
        columns, batch);
    check("df2_tree16_gather_hidden_bf16");
}

void df2_tree16_ple_commit_path(const void* history, const void* records, const int32_t* path,
                                const int32_t* counts, const int32_t* slots, void* history_out,
                                int channels, int columns, int batch, void* stream) {
    if (channels < 1 || columns < 1 || columns > 16 || batch < 1) {
        throw std::invalid_argument("df2_tree16_ple_commit_path: shape out of range");
    }
    if (history == nullptr || records == nullptr || path == nullptr || counts == nullptr ||
        slots == nullptr || history_out == nullptr) {
        throw std::invalid_argument("df2_tree16_ple_commit_path: null argument");
    }
    constexpr int threads = 256;
    const int blocks = (channels + threads - 1) / threads;
    df2_tree16_ple_commit_path_kernel<<<dim3(blocks, batch), threads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(history), static_cast<const uint16_t*>(records), path, counts,
        slots, static_cast<uint16_t*>(history_out), channels, columns);
    check("df2_tree16_ple_commit_path");
}

void df2_tree16_stage_kv_bf16(const void* k, const void* v, void* k_scratch, void* v_scratch,
                              int head_dim, int kv_heads, int columns, int batch, void* stream) {
    if (head_dim < 1 || kv_heads < 1 || columns < 1 || columns > 16 || batch < 1) {
        throw std::invalid_argument("df2_tree16_stage_kv_bf16: shape out of range");
    }
    if (k == nullptr || v == nullptr || k_scratch == nullptr || v_scratch == nullptr) {
        throw std::invalid_argument("df2_tree16_stage_kv_bf16: null argument");
    }
    const int64_t n = static_cast<int64_t>(head_dim) * kv_heads * columns * batch;
    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>((n + threads - 1) / threads, static_cast<int64_t>(65535)));
    df2_tree16_stage_kv_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(k), static_cast<const uint16_t*>(v),
        static_cast<uint16_t*>(k_scratch), static_cast<uint16_t*>(v_scratch), n);
    check("df2_tree16_stage_kv_bf16");
}

void df2_tree16_commit_kv_bf16(const void* k_scratch, const void* v_scratch, void* k_pages,
                               void* v_pages, const int32_t* block_tables,
                               const int32_t* kv_table_rows, const int32_t* path,
                               const int32_t* counts, const int32_t* base_positions, int head_dim,
                               int kv_heads, int columns, int batch, int logical_pages,
                               void* stream) {
    if (head_dim < 1 || kv_heads < 1 || columns < 1 || columns > 16 || batch < 1 ||
        logical_pages < 1) {
        throw std::invalid_argument("df2_tree16_commit_kv_bf16: shape out of range");
    }
    if (k_scratch == nullptr || v_scratch == nullptr || k_pages == nullptr || v_pages == nullptr ||
        block_tables == nullptr || path == nullptr || counts == nullptr ||
        base_positions == nullptr) {
        throw std::invalid_argument("df2_tree16_commit_kv_bf16: null argument");
    }
    df2_tree16_commit_kv_kernel<<<dim3(columns, batch, kv_heads), 256, 0,
                                  (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(k_scratch), static_cast<const uint16_t*>(v_scratch),
        static_cast<uint16_t*>(k_pages), static_cast<uint16_t*>(v_pages), block_tables,
        kv_table_rows, path, counts, base_positions, head_dim, kv_heads, columns, logical_pages);
    check("df2_tree16_commit_kv_bf16");
}

void df2_tree16_attention_masked_bf16(
    const void* q, const void* k_scratch, const void* v_scratch, const int32_t* cache_positions,
    const uint32_t* visible, const int32_t* valid_nodes, const void* k_pages, const void* v_pages,
    const int32_t* block_tables, const int32_t* kv_table_rows, int head_dim, int query_heads,
    int kv_heads, int columns, int batch, int logical_pages, float scale, void* out, void* stream) {
    if (head_dim < 32 || head_dim % 32 != 0 || head_dim / 32 > 16 || query_heads < 1 ||
        kv_heads < 1 || query_heads % kv_heads != 0 || columns < 1 || columns > 16 || batch < 1 ||
        logical_pages < 1) {
        throw std::invalid_argument("df2_tree16_attention_masked_bf16: shape out of range");
    }
    if (q == nullptr || k_scratch == nullptr || v_scratch == nullptr ||
        cache_positions == nullptr || visible == nullptr || valid_nodes == nullptr ||
        k_pages == nullptr || v_pages == nullptr || block_tables == nullptr || out == nullptr) {
        throw std::invalid_argument("df2_tree16_attention_masked_bf16: null argument");
    }
    df2_tree16_attention_masked_bf16_kernel<<<dim3(columns, batch, query_heads), 256, 0,
                                              (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k_scratch),
        static_cast<const uint16_t*>(v_scratch), cache_positions, visible, valid_nodes,
        static_cast<const uint16_t*>(k_pages), static_cast<const uint16_t*>(v_pages), block_tables,
        kv_table_rows, head_dim, query_heads, kv_heads, columns, logical_pages, scale,
        static_cast<uint16_t*>(out));
    check("df2_tree16_attention_masked_bf16");
}

} // namespace strata::kernels
