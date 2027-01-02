// Strata-style fused int8-IQ prompt experts for the Flash-Next geometry (P1, audit 235).
//
// Port of the reduced Strata native_kernel / native_kernel down (engine/src/prefill/moe_fused_iq.cu
// + moe_fused_iq_body.inc, MIT, see .temp/iq3_grouped/STRATA_FUSED_IQ_AUDIT.md) for:
//   gate/up: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S   (H=2560, I=640, 128 weight rows x 128 routes)
//   down   : Q2_0, IQ4_NL                             (K=640, hidden 2560, sliced 512 columns)
//
// Arithmetic (same as the default token path's class, and bit-identical to Strata's decode):
//   activation per 32 values: x = d_x a, a = round(x*127/amax) int8 (AB=80 bytes per 64 values,
//     perm32 order; see iq8::quantize_act_64_values);
//   weights: codebook/sign -> int8 code q, float scale(s) s0/s1 (iq8::load_unit_words +
//     convert_subblock; per-16 for IQ2_XS / IQ2_S, else per-32);
//   mma.sync.m16n8k32 (or 2x m16n8k16 for per-16 formats) with the 0x4B400000 "MAGIC" bias in C:
//     dotf(d) = as_float(d) - 1.5*2^23 is the exact int32 dot, then FMA with d_w*d_x;
//   gate/up fuses SwiGLU and writes H as int8 per 32 features (amax/127), H rows = 800 B;
//   down reads H and writes FP32 per-route contributions (512-column slice), combined by the
//     existing down_reduce_kernel (route order, coefficients, residual, bf16 rounding).
//
// Geometry (Strata's choice for an sm_89 card at ~79 rows/expert, ww=2): 512 threads, 16 warps,
// work item = 128 routed rows x 128 weight rows, 64-value K stages, 2 weight buffers (WLD=80 B),
// 4-stage cp.async activation ring (AB=80), codebook in shared memory, 1 CTA/SM.
// No weight staging, no K-quant / F16 / TQ / NVFP4 / HIP paths (out of scope for Flash-Next's IQ).
//
// Enabled only by NINFER_GGML_GROUPED_IQINT8=1 (checked in ggml_experts.cu launch_routed_swiglu and
// the workspace pricer); default and every other family are unchanged.

#include "ops/moe/ggml/ggml_grouped_prefill.h"
#include "ops/moe/ggml/ggml_iq_int8.cuh"

#include "core/ggml_dequant.h"

#include <cuda_runtime.h>
#include <cuda_pipeline.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail::ggml {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kQ8Threads = 512;
constexpr int kQ8Wr = 128;      // weight rows per work item
constexpr int kQ8Tr = 128;      // routed rows per work item (ww=2)
constexpr int kQ8Wld = 80;      // decoded weight row bytes: 64 int8 + 16 pad
constexpr int kQ8Ab = 80;       // activation bytes per 64 values
constexpr int kQ8Ast = 4;       // cp.async activation stages
constexpr int kQ8WtBytes = kQ8Wr * kQ8Wld;
constexpr int kQ8WsFloats = kQ8Wr * 4;
constexpr int kQ8ActStage = kQ8Tr * kQ8Ab;
constexpr int kQ8Hidden = 2560;
constexpr int kQ8Inter = 640;
constexpr int kQ8XaRow = (kQ8Hidden / 64) * kQ8Ab;   // 3200
constexpr int kQ8HRow = (kQ8Inter / 64) * kQ8Ab;     // 800
constexpr int kQ8GuNfb = 1280 / kQ8Wr;               // 10
constexpr int kQ8DownNfb = kQ8Hidden / kQ8Wr;        // 20
constexpr int kQ8Slice = 512;
constexpr int kQ8SliceFb = kQ8Slice / kQ8Wr;         // 4
constexpr int kQ8Slices = kQ8Hidden / kQ8Slice;      // 5

__device__ __forceinline__ void cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    // cp.async is sm_80+; Turing runs the same copy through the __pipeline_ intrinsics.
    __pipeline_memcpy_async(dst, src, 16);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    __pipeline_commit();
#else
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    __pipeline_wait_prior(N);
#else
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// Four 8 x 16-byte matrices: lane (g, t) gets bytes 4t..4t+3 of row g of each - an mma fragment.
__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

// Same addressing as ggml_grouped_prefill.cu's expert_row: host tier per expert when flagged.
__device__ __forceinline__ const std::uint8_t* iq8_expert_row(const ExpertBank& bank, int expert,
                                                              int row) {
    const bool host = bank.host_flags != nullptr && bank.host_flags[expert] != 0;
    const std::uint8_t* base;
    std::uint64_t off;
    if (host) {
        base = bank.host_codes;
        off  = bank.host_offsets[expert];
    } else {
        base = bank.codes;
        off  = bank.offsets != nullptr ? bank.offsets[expert]
                                       : std::uint64_t(expert) * bank.expert_stride;
    }
    return base + off + std::size_t(row) * std::size_t(bank.row_bytes);
}

// Counting sort of the token-major assignment list by expert (copied from ggml_grouped_prefill.cu:
// same order[]/offsets[] layout the grouped paths use; order[a] = assignment index t*top_k + r).
__global__ void iq8_group_routes_kernel(const std::int32_t* ids, int assignments, int experts,
                                        int* offsets, int* cursor, int* order) {
    extern __shared__ unsigned char smem[];
    int* counts = reinterpret_cast<int*>(smem);
    for (int i = threadIdx.x; i <= experts; i += blockDim.x) { counts[i] = 0; }
    __syncthreads();
    for (int a = threadIdx.x; a < assignments; a += blockDim.x) {
        atomicAdd(&counts[ids[a]], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e <= experts; ++e) {
            const int c = e < experts ? counts[e] : 0;
            offsets[e] = acc;
            acc += c;
        }
        for (int e = 0; e < experts; ++e) { cursor[e] = offsets[e]; }
    }
    __syncthreads();
    for (int a = threadIdx.x; a < assignments; a += blockDim.x) {
        const int pos = atomicAdd(&cursor[ids[a]], 1);
        order[pos] = a;
    }
}

// Strata's Tables: ts[e] = first tile of expert e; tiles[t] = {expert, first routed row} every 128
// rows (built directly at the kernel's TR granularity, no 64-row skip needed). Single thread - the
// table is 512 experts and a few hundred tiles.
__global__ void iq8_tables_kernel(const int* __restrict__ offsets, int experts,
                                  int* __restrict__ ts, int2* __restrict__ tiles) {
    if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
    int acc = 0;
    for (int e = 0; e < experts; ++e) {
        const int n = offsets[e + 1] - offsets[e];
        ts[e] = acc;
        const int nt = (n + kQ8Tr - 1) / kQ8Tr;
        for (int i = 0; i < nt; ++i) {
            tiles[acc + i] = make_int2(e, offsets[e] + i * kQ8Tr);
        }
        acc += nt;
    }
    ts[experts] = acc;
}

// Layer input x [hidden, tokens] bf16 -> xa [tokens][3200]: one warp per (token, 64-value block).
// The AB=80 layout (perm32 order + float scales) is iq8::quantize_act_64_values.
__global__ void iq8_quant_x_kernel(const bf16* __restrict__ x, std::size_t x_col_elems,
                                   std::uint8_t* __restrict__ xa, int tokens) {
    const int lane = int(threadIdx.x) & 31;
    const int w = int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5);
    const int nblk = tokens * (kQ8Hidden / 64);
    if (w >= nblk) { return; }
    const int t = w / (kQ8Hidden / 64);
    const int blk = w - t * (kQ8Hidden / 64);
    const bf16* row = x + std::size_t(t) * x_col_elems + blk * 64;
    iq8::quantize_act_64_values(__bfloat162float(row[lane]), __bfloat162float(row[32 + lane]),
                                xa + std::size_t(t) * kQ8XaRow + blk * kQ8Ab, lane);
}

// Epilogue: sum the route contributions in route order and add (or write) into the residual.
// Identical to ggml_grouped_prefill.cu's down_reduce_kernel (same arithmetic/rounding).
__global__ void iq8_down_reduce_kernel(const float* contrib, const float* coef, bf16* residual,
                                       int slice_cols, int top_k, int slice_base, int hidden,
                                       std::size_t residual_col_elems, int add) {
    const int token = blockIdx.x;
    for (int d = threadIdx.x; d < slice_cols; d += blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            sum = fmaf(coef[std::size_t(token) * top_k + r],
                       contrib[(std::size_t(token) * top_k + r) * slice_cols + d], sum);
        }
        const int dg = slice_base + d;
        bf16* dst    = residual + std::size_t(token) * residual_col_elems + dg;
        if (add != 0) { sum += __bfloat162float(*dst); }
        *dst = __float2bfloat16(sum);
    }
}

// ------------------------------------------------------------------------------------------------
// gate/up (Strata native_kernel, GU=true, ww=2, NT=512, F16=false, unstaged):
// work item = 128 routed rows x 128 weight rows = 64 features (gate rows 0-7 / up rows 8-15 of
// each m16 tile); 40 K stages of 64 values; SwiGLU in registers; H int8 per 32 features.
template <int WT>
__global__ void __launch_bounds__(kQ8Threads, 1)
iq8_gate_up_kernel(ExpertBank bank_g, ExpertBank bank_u, const int* __restrict__ off,
                   const int* __restrict__ order, const int* __restrict__ ts,
                   const int2* __restrict__ tiles, const std::uint8_t* __restrict__ xa,
                   std::uint8_t* __restrict__ ha, int experts, int top_k) {
    using namespace iq8;
    constexpr int NT = kQ8Threads, WR = kQ8Wr, TR = kQ8Tr, WLD = kQ8Wld, AB = kQ8Ab, AST = kQ8Ast;
    constexpr int NS = kQ8Hidden / 64;                  // 40 stages
    constexpr int NFB = kQ8GuNfb;                       // 10
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB;
    constexpr bool K16 = per16(WT);
    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* wt = smem;                                              // [2][WR][WLD]
    float* ws = reinterpret_cast<float*>(smem + 2 * WT_BYTES);             // [2][WR][4]
    std::uint8_t* stages = reinterpret_cast<std::uint8_t*>(ws + 2 * WS_FLOATS);  // [AST][TR][AB]
    int* srow = reinterpret_cast<int*>(stages + AST * ACT_STAGE);          // [TR]
    std::uint8_t* sgrid = reinterpret_cast<std::uint8_t*>(srow + TR);      // codebook

    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % 2, nb0 = 16 * (warp / 2);
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    if constexpr (grid_bytes(WT) > 0) {
        const std::uint32_t* gs = reinterpret_cast<const std::uint32_t*>(grid_src<WT>());
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) {
            reinterpret_cast<std::uint32_t*>(sgrid)[i] = gs[i];
        }
    }
    const std::uint32_t kv[4] = {0, 0, 0, 0};  // unused by the GU formats
    const int t0 = ts[0];
    const int nwork = (ts[experts] - t0) * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, off[e + 1] - row0);
        // local weight row ur: feature fb*64 + 8*(ur>>4) + (ur&7), its up row when bit 3 is set
        const int feat = fb * 64 + 8 * (ur >> 4) + (ur & 7);
        const std::uint8_t* wrow = (ur & 8) ? iq8_expert_row(bank_u, e, feat)
                                            : iq8_expert_row(bank_g, e, feat);
        __syncthreads();  // the previous item is done with the buffers
        if (tid < TR) {
            srow[tid] = tid < nrows ? order[row0 + tid] / top_k : -1;
        }
        __syncthreads();

        auto load_act = [&](int s) {
            std::uint8_t* st = stages + (s % AST) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += NT) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) {
                    cp16(st + r * AB + q * 16, xa + std::size_t(srow[r]) * kQ8XaRow + s * AB + q * 16);
                }
            }
        };
        auto load_raw = [&](int s, std::uint32_t (&rw)[5]) {
            if (!dec) { return; }
            // GU256: one 256-value block per four stages, sub-block 2*(s&3)+uj
            load_unit_words<WT>(wrow + std::size_t(s >> 2) * block_bytes(WT), 2 * (s & 3) + uj, rw);
        };
        auto put = [&](const std::uint32_t (&rw)[5], int buf) {
            if (!dec) { return; }
            std::uint32_t q[8];
            float s0 = 0.0f, s1 = 0.0f;
            convert_subblock<WT>(rw, sgrid, kv, q, s0, s1);
            uint4* d = reinterpret_cast<uint4*>(wt + buf * WT_BYTES + std::size_t(ur) * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *reinterpret_cast<float2*>(ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };

#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
            if (s < NS) { load_act(s); }
            cp_commit();
        }
        std::uint32_t raw[5] = {};
        if (dec) { load_raw(0, raw); }
        put(raw, 0);
        if (dec) { load_raw(1, raw); }
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) { load_act(s + AST - 1); }
            cp_commit();
            if (on0) {
                const std::uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const std::uint8_t* sa = stages + (s % AST) * ACT_STAGE;
                float2 dx[2][2];
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc)
                        dx[n][cc] = *reinterpret_cast<const float2*>(
                            sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    std::uint32_t bq[4];
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        std::uint32_t a[4];
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *reinterpret_cast<const float2*>(
                            S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *reinterpret_cast<const float2*>(
                            S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) { break; }
                            if constexpr (K16) {
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]),
                                                         (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v,
                                                        acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) *
                                                    (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) { load_raw(s + 2, raw); }
            }
        }

        if (on0) {
            // SwiGLU of feature (WR/2)*fb + 32*wf + 8*i + g, H to int8 per row over the warp's 32
            // features (one 32-value half-block of the down product's K).
            const int blk = 2 * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) { break; }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        const float hv = gt / (1.0f + __expf(-gt)) * up;
                        h[i] = isfinite(hv) ? hv : 0.0f;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) {
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    }
                    const float inv = (am > 0.0f && isfinite(am)) ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        std::uint8_t* o = ha + std::size_t(row0 + r) * kQ8HRow + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            o[32 * hh + 8 * i + g] = std::uint8_t(std::int8_t(__float2int_rn(h[i] * inv)));
                        }
                        if (g == 0) { *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f; }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// down (Strata native_kernel, GU=false, ww=2, NT=512): work item = 128 routed rows x 128 hidden
// rows in a 512-column slice (4 fb blocks of the 20); 10 K stages of 64 values over H (800 B/row);
// writes FP32 contrib[route][slice_cols] for the existing route-order reduce.
template <int WT>
__global__ void __launch_bounds__(kQ8Threads, 1)
iq8_down_kernel(ExpertBank bank_d, const int* __restrict__ off, const int* __restrict__ order,
                const int* __restrict__ ts, const int2* __restrict__ tiles,
                const std::uint8_t* __restrict__ ha, float* __restrict__ contrib, int experts,
                int fb0, int nfb_slice, int slice_base, int slice_cols) {
    using namespace iq8;
    constexpr int NT = kQ8Threads, WR = kQ8Wr, TR = kQ8Tr, WLD = kQ8Wld, AB = kQ8Ab, AST = kQ8Ast;
    constexpr int NS = kQ8Inter / 64;                   // 10 stages
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB;
    constexpr bool K16 = per16(WT);                     // false for Q2_0 / IQ4_NL
    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* wt = smem;
    float* ws = reinterpret_cast<float*>(smem + 2 * WT_BYTES);
    std::uint8_t* stages = reinterpret_cast<std::uint8_t*>(ws + 2 * WS_FLOATS);
    int* srow = reinterpret_cast<int*>(stages + AST * ACT_STAGE);

    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % 2, nb0 = 16 * (warp / 2);
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    std::uint32_t kv[4] = {};
    if constexpr (WT == kIQ4_NL) { iq4nl_kv(kv); }
    const int t0 = ts[0];
    const int nwork = (ts[experts] - t0) * nfb_slice;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tiles[t0 + w / nfb_slice];
        const int fb = fb0 + w % nfb_slice, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, off[e + 1] - row0);
        const int rbase = fb * WR;
        const std::uint8_t* wrow = iq8_expert_row(bank_d, e, rbase + ur);
        __syncthreads();
        if (tid < TR) { srow[tid] = tid < nrows ? row0 + tid : -1; }
        __syncthreads();

        auto load_act = [&](int s) {
            std::uint8_t* st = stages + (s % AST) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += NT) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) {
                    cp16(st + r * AB + q * 16, ha + std::size_t(srow[r]) * kQ8HRow + s * AB + q * 16);
                }
            }
        };
        auto load_raw = [&](int s, std::uint32_t (&rw)[5]) {
            if (!dec) { return; }
            if constexpr (WT == kQ2_0) {
                // 64-value blocks: one block per stage, sub-block uj
                load_unit_words<WT>(wrow + std::size_t(s) * 18, uj, rw);
            } else {
                // IQ4_NL: 32-value blocks, two per stage (thread uj takes its block)
                load_unit_words<WT>(wrow + std::size_t(2 * s + uj) * 18, 0, rw);
            }
        };
        auto put = [&](const std::uint32_t (&rw)[5], int buf) {
            if (!dec) { return; }
            std::uint32_t q[8];
            float s0 = 0.0f, s1 = 0.0f;
            convert_subblock<WT>(rw, nullptr, kv, q, s0, s1);  // no codebook for Q2_0 / IQ4_NL
            uint4* d = reinterpret_cast<uint4*>(wt + buf * WT_BYTES + std::size_t(ur) * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *reinterpret_cast<float2*>(ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };

#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
            if (s < NS) { load_act(s); }
            cp_commit();
        }
        std::uint32_t raw[5] = {};
        if (dec) { load_raw(0, raw); }
        put(raw, 0);
        if (dec) { load_raw(1, raw); }
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) { load_act(s + AST - 1); }
            cp_commit();
            if (on0) {
                const std::uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const std::uint8_t* sa = stages + (s % AST) * ACT_STAGE;
                float2 dx[2][2];
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc)
                        dx[n][cc] = *reinterpret_cast<const float2*>(
                            sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    std::uint32_t bq[4];
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        std::uint32_t a[4];
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *reinterpret_cast<const float2*>(
                            S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *reinterpret_cast<const float2*>(
                            S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) { break; }
                            if constexpr (K16) {
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]),
                                                         (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v,
                                                        acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) *
                                                    (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) { load_raw(s + 2, raw); }
            }
        }

        if (on0) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) { break; }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) {
                            const int col = rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g;
                            // contrib rows are the token-major assignment index (t*top_k + r), what
                            // down_reduce_kernel reads; the tile row is a position in order[].
                            contrib[std::size_t(order[row0 + r]) * slice_cols + (col - slice_base)] =
                                acc[i][n][q];
                        }
                    }
                }
        }
    }
}


// ------------------------------------------------------------------------------------------------
// Host: workspace, dispatch, launch.
struct IQ8Workspace {
    int* offsets;
    int* cursor;
    int* ts;
    int* order;
    int2* tiles;
    std::uint8_t* xa;
    std::uint8_t* ha;
    float* contrib;
};

// DEBUG ONLY (env NINFER_IQ8_VERIFY=1): compare one routed row of H (after the gate/up kernel)
// against a host reference built from the same quantised x row and the same decoded weights.
static void iq8_verify_gate_up(const Tensor& x, const ExpertBanks& banks, const IQ8Workspace& ws,
                               int experts, int top_k, const Tensor& ids, int tokens) {
    (void)x;
    const int type = banks.gate.type;
    const int rb = banks.gate.row_bytes;
    std::vector<int> off(experts + 1), ts(experts + 1);
    (void)cudaMemcpy(off.data(), ws.offsets, std::size_t(experts + 1) * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(ts.data(), ws.ts, std::size_t(experts + 1) * 4, cudaMemcpyDeviceToHost);
    const int assignments = tokens * top_k;
    std::vector<int> order(assignments), idh(assignments);
    (void)cudaMemcpy(order.data(), ws.order, std::size_t(assignments) * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(idh.data(), ids.data, std::size_t(assignments) * 4, cudaMemcpyDeviceToHost);
    int e = -1;
    for (int i = 0; i < experts; ++i) { if (off[i + 1] > off[i]) { e = i; break; } }
    if (e < 0) { return; }
    const int row0 = off[e];
    const int a = order[row0];
    const int token = a / top_k;
    std::vector<int> hf(experts, 0);
    if (banks.gate.host_flags != nullptr) {
        (void)cudaMemcpy(hf.data(), banks.gate.host_flags, std::size_t(experts) * 4, cudaMemcpyDeviceToHost);
    }
    const bool host = banks.gate.host_flags != nullptr && hf[e] != 0;
    unsigned long long eo = static_cast<unsigned long long>(e) * banks.gate.expert_stride;
    if (banks.gate.offsets != nullptr) { (void)cudaMemcpy(&eo, banks.gate.offsets + e, 8, cudaMemcpyDeviceToHost); }
    unsigned long long ou = eo;
    if (banks.up.offsets != nullptr) { (void)cudaMemcpy(&ou, banks.up.offsets + e, 8, cudaMemcpyDeviceToHost); }
    std::vector<unsigned char> wg(std::size_t(640) * rb), wu(std::size_t(640) * rb);
    const unsigned char* bg = host ? banks.gate.host_codes : banks.gate.codes;
    const unsigned char* bu = host ? banks.up.host_codes : banks.up.codes;
    (void)cudaMemcpy(wg.data(), bg + eo, wg.size(), cudaMemcpyDefault);
    (void)cudaMemcpy(wu.data(), bu + ou, wu.size(), cudaMemcpyDefault);
    std::vector<unsigned char> xb(3200), hb(800);
    (void)cudaMemcpy(xb.data(), ws.xa + std::size_t(token) * 3200, 3200, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hb.data(), ws.ha + std::size_t(row0) * 800, 800, cudaMemcpyDeviceToHost);
    std::vector<float> xh(2560);
    for (int k = 0; k < 2560; ++k) {
        const int blk = k / 64, kk = k % 64;
        const float d = *reinterpret_cast<const float*>(xb.data() + blk * 80 + 64 + 4 * (kk >= 32 ? 1 : 0));
        const std::int8_t q = static_cast<std::int8_t>(xb[blk * 80 + kk]);
        xh[k] = d * float(q);
    }
    std::vector<float> wgf(std::size_t(640) * 2560), wuf(wgf.size());
    for (int f = 0; f < 640; ++f) {
        float* dst = wgf.data() + std::size_t(f) * 2560;
        float* du = wuf.data() + std::size_t(f) * 2560;
        for (int b = 0; b < 10; ++b) {
            const std::uint8_t* bp = wg.data() + std::size_t(f) * rb + std::size_t(b) * (rb / 10);
            const std::uint8_t* bq = wu.data() + std::size_t(f) * rb + std::size_t(b) * (rb / 10);
            if (type == 6) { ninfer::core::decode_ggml_iq2_xxs(bp, std::span<float>(dst + b * 256, 256)); ninfer::core::decode_ggml_iq2_xxs(bq, std::span<float>(du + b * 256, 256)); }
            else if (type == 7) { ninfer::core::decode_ggml_iq2_xs(bp, std::span<float>(dst + b * 256, 256)); ninfer::core::decode_ggml_iq2_xs(bq, std::span<float>(du + b * 256, 256)); }
            else if (type == 8) { ninfer::core::decode_ggml_iq2_s(bp, std::span<float>(dst + b * 256, 256)); ninfer::core::decode_ggml_iq2_s(bq, std::span<float>(du + b * 256, 256)); }
            else if (type == 9) { ninfer::core::decode_ggml_iq3_xxs(bp, std::span<float>(dst + b * 256, 256)); ninfer::core::decode_ggml_iq2_s(bq, std::span<float>(du + b * 256, 256)); }
            else { ninfer::core::decode_ggml_iq3_s(bp, std::span<float>(dst + b * 256, 256)); ninfer::core::decode_ggml_iq3_s(bq, std::span<float>(du + b * 256, 256)); }
        }
    }
    std::vector<float> h(640);
    for (int f = 0; f < 640; ++f) {
        double g = 0, u = 0;
        for (int k = 0; k < 2560; ++k) { g += double(wgf[std::size_t(f) * 2560 + k]) * xh[k]; u += double(wuf[std::size_t(f) * 2560 + k]) * xh[k]; }
        const float gf = float(g), uf = float(u);
        h[f] = (gf / (1.0f + std::exp(-gf))) * uf;
    }
    int bad = 0, first = -1;
    for (int g32 = 0; g32 < 20; ++g32) {
        float am = 0;
        for (int i = 0; i < 32; ++i) { am = std::fmax(am, std::fabs(h[g32 * 32 + i])); }
        const float inv = am > 0 ? 127.0f / am : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int f = g32 * 32 + i;
            const int blk = f / 64, hh = (f % 64) >= 32 ? 1 : 0;
            const int code = static_cast<std::int8_t>(hb[blk * 80 + 32 * hh + (f % 32)]);
            const int want = int(std::nearbyintf(h[f] * inv));
            if (code != want) { if (first < 0) first = f; ++bad; }
        }
    }
    std::fprintf(stderr, "[iq8-verify] e=%d row0=%d token=%d row_code_bad=%d first=%d h0=%.4g\n", e, row0, token, bad, first, h[0]);
    std::fflush(stderr);
}


// DEBUG ONLY (env NINFER_IQ8_VERIFY=1): compare slice 0's contrib for one routed row against a
// host reference built from the H row the gate/up kernel wrote and the decoded down weights.
static void iq8_verify_down(const ExpertBanks& banks, const IQ8Workspace& ws, int experts, int top_k,
                            const Tensor& ids, int tokens) {
    const int type = banks.down.type;
    const int rb = banks.down.row_bytes;
    std::vector<int> off(experts + 1);
    (void)cudaMemcpy(off.data(), ws.offsets, std::size_t(experts + 1) * 4, cudaMemcpyDeviceToHost);
    const int assignments = tokens * top_k;
    std::vector<int> order(assignments);
    (void)cudaMemcpy(order.data(), ws.order, std::size_t(assignments) * 4, cudaMemcpyDeviceToHost);
    int e = -1;
    for (int i = 0; i < experts; ++i) { if (off[i + 1] > off[i]) { e = i; break; } }
    if (e < 0) { return; }
    const int row0 = off[e];
    (void)order;
    std::vector<int> hf(experts, 0);
    if (banks.down.host_flags != nullptr) {
        (void)cudaMemcpy(hf.data(), banks.down.host_flags, std::size_t(experts) * 4, cudaMemcpyDeviceToHost);
    }
    const bool host = banks.down.host_flags != nullptr && hf[e] != 0;
    unsigned long long eo = static_cast<unsigned long long>(e) * banks.down.expert_stride;
    if (banks.down.offsets != nullptr) { (void)cudaMemcpy(&eo, banks.down.offsets + e, 8, cudaMemcpyDeviceToHost); }
    const unsigned char* bd = host ? banks.down.host_codes : banks.down.codes;
    std::vector<unsigned char> wd(std::size_t(2560) * rb);
    (void)cudaMemcpy(wd.data(), bd + eo, wd.size(), cudaMemcpyDefault);
    std::vector<unsigned char> hb(800), cb(512 * 4);
    (void)cudaMemcpy(hb.data(), ws.ha + std::size_t(row0) * 800, 800, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(cb.data(), ws.contrib + std::size_t(order[row0]) * 512, 512 * 4, cudaMemcpyDeviceToHost);
    std::vector<float> xh(640);
    for (int k = 0; k < 640; ++k) {
        const int blk = k / 64, kk = k % 64;
        const float d = *reinterpret_cast<const float*>(hb.data() + blk * 80 + 64 + 4 * (kk >= 32 ? 1 : 0));
        xh[k] = d * float(static_cast<std::int8_t>(hb[blk * 80 + kk]));
    }
    std::vector<float> wdf(std::size_t(2560) * 640);
    for (int r = 0; r < 2560; ++r) {
        float* dst = wdf.data() + std::size_t(r) * 640;
        if (type == 3) {
            for (int b = 0; b < 10; ++b) {
                ninfer::core::decode_ggml_q2_0(wd.data() + std::size_t(r) * rb + b * 18, std::span<float>(dst + b * 64, 64));
            }
        } else {
            for (int b = 0; b < 20; ++b) {
                ninfer::core::decode_ggml_iq4_nl(wd.data() + std::size_t(r) * rb + b * 18, std::span<float>(dst + b * 32, 32));
            }
        }
    }
    int bad = 0, first = -1;
    float worst = 0;
    for (int c = 0; c < 512; ++c) {
        double y = 0;
        for (int k = 0; k < 640; ++k) { y += double(wdf[std::size_t(c) * 640 + k]) * xh[k]; }
        const float got = *reinterpret_cast<const float*>(cb.data() + c * 4);
        const float want = float(y);
        const float diff = std::fabs(got - want);
        if (diff > worst) worst = diff;
        if (diff > 1e-3f * std::fmax(1.0f, std::fabs(want))) {
            if (first < 0) first = c;
            ++bad;
        }
    }
    std::fprintf(stderr, "[iq8-verify-down] e=%d row0=%d bad=%d first=%d worst=%.4g got0=%.6g\n", e, row0,
                 bad, first, worst, *reinterpret_cast<const float*>(cb.data()));
    std::fflush(stderr);
}

std::size_t iq8_tile_bound(std::size_t assignments, int experts) {
    return (assignments + kQ8Tr - 1) / kQ8Tr + std::size_t(experts) + 1;
}

IQ8Workspace carve_iq8(std::byte* base, int top_k, int intermediate, int hidden, int experts,
                       int tokens) {
    (void)intermediate;
    const std::size_t assignments = std::size_t(top_k) * std::size_t(tokens);
    std::uint8_t* p = reinterpret_cast<std::uint8_t*>(base);
    IQ8Workspace ws{};
    ws.offsets = reinterpret_cast<int*>(p); p += std::size_t(experts + 1) * sizeof(int);
    ws.cursor = reinterpret_cast<int*>(p); p += std::size_t(experts + 1) * sizeof(int);
    ws.ts = reinterpret_cast<int*>(p); p += std::size_t(experts + 1) * sizeof(int);
    ws.order = reinterpret_cast<int*>(p); p += assignments * sizeof(int);
    // int2 tiles need 8-byte alignment (the 4-byte ints before them leave p 4-mod-8 at 4K).
    p = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + 15u) & ~std::uintptr_t(15u));
    ws.tiles = reinterpret_cast<int2*>(p); p += iq8_tile_bound(assignments, experts) * sizeof(int2);
    p = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + 255u) & ~std::uintptr_t(255u));
    ws.xa = p; p += std::size_t(tokens) * kQ8XaRow;
    p = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + 255u) & ~std::uintptr_t(255u));
    ws.ha = p; p += assignments * kQ8HRow;
    p = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(p) + 255u) & ~std::uintptr_t(255u));
    ws.contrib = reinterpret_cast<float*>(p);
    (void)hidden;
    return ws;
}

template <int WT>
void iq8_launch_gu(const ExpertBanks& banks, const IQ8Workspace& ws, const std::uint8_t* xa,
                   std::uint8_t* ha, int experts, int top_k, int grid, cudaStream_t stream) {
    constexpr int smem = 2 * kQ8WtBytes + 2 * kQ8WsFloats * 4 + kQ8Ast * kQ8ActStage +
                         kQ8Tr * 4 + iq8::grid_bytes(WT);
    static const bool once = [] {
        (void)cudaFuncSetAttribute(iq8_gate_up_kernel<WT>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return true;
    }();
    (void)once;
    iq8_gate_up_kernel<WT><<<grid, kQ8Threads, smem, stream>>>(
        banks.gate, banks.up, ws.offsets, ws.order, ws.ts, ws.tiles, xa, ha, experts, top_k);
}

template <int WT>
void iq8_launch_down(const ExpertBanks& banks, const IQ8Workspace& ws, const std::uint8_t* ha,
                     int experts, int fb0, int nfb_slice, int slice_base, int grid,
                     cudaStream_t stream) {
    constexpr int smem = 2 * kQ8WtBytes + 2 * kQ8WsFloats * 4 + kQ8Ast * kQ8ActStage + kQ8Tr * 4;
    static const bool once = [] {
        (void)cudaFuncSetAttribute(iq8_down_kernel<WT>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return true;
    }();
    (void)once;
    iq8_down_kernel<WT><<<grid, kQ8Threads, smem, stream>>>(
        banks.down, ws.offsets, ws.order, ws.ts, ws.tiles, ha, ws.contrib, experts, fb0,
        nfb_slice, slice_base, kQ8Slice);
}

int iq8_sm_count() {
    static const int sms = [] {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) { v = 0; }
        return v > 0 ? v : 132;
    }();
    return sms;
}

} // namespace

bool grouped_iq_int8_supported(const ExpertBanks& banks, int hidden, int intermediate, int experts,
                               int top_k) {
    if (hidden != kQ8Hidden || intermediate != kQ8Inter) { return false; }
    const int gt = banks.gate.type;
    if (gt < 6 || gt > 10) { return false; }
    if (banks.up.type != gt) { return false; }
    const int dt = banks.down.type;
    if (dt != 3 && dt != 4) { return false; }
    (void)experts;
    (void)top_k;
    return true;
}

std::size_t grouped_iq_int8_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                            int tokens) {
    if (top_k <= 0 || tokens <= 0 || experts <= 0) { return 0; }
    (void)intermediate;
    (void)hidden;
    const std::size_t assignments = std::size_t(top_k) * std::size_t(tokens);
    std::size_t off = 0;
    off += std::size_t(experts + 1) * sizeof(int) * 3;
    off += assignments * sizeof(int);
    off = (off + 15) & ~std::size_t(15);
    off += iq8_tile_bound(assignments, experts) * sizeof(int2);
    off = (off + 255) & ~std::size_t(255);
    off += std::size_t(tokens) * kQ8XaRow;
    off = (off + 255) & ~std::size_t(255);
    off += assignments * kQ8HRow;
    off = (off + 255) & ~std::size_t(255);
    off += assignments * kQ8Slice * sizeof(float);
    return (off + 255) & ~std::size_t(255);
}

void launch_grouped_iq_int8(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                            int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                            const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                            cudaStream_t stream) {
    const int tokens = static_cast<int>(x.ne[1]);
    const int assignments = tokens * top_k;
    const std::size_t total =
        grouped_iq_int8_workspace_bytes(top_k, intermediate, hidden, experts, tokens);
    auto span = workspace.alloc_bytes(total, 256);
    IQ8Workspace ws = carve_iq8(reinterpret_cast<std::byte*>(span.data), top_k, intermediate,
                                hidden, experts, tokens);
    (void)hidden;
    (void)intermediate;

    static const bool moe_time = [] {
        const char* value = std::getenv("NINFER_MOE_PREFILL_TIME");
        return value != nullptr && *value != '\0';
    }();
    cudaEvent_t ev[3] = {nullptr, nullptr, nullptr};
    if (moe_time) {
        for (auto& e : ev) { (void)cudaEventCreate(&e); }
        (void)cudaEventRecord(ev[0], stream);
    }

    // 1. group the token-major assignment list by expert (order/offsets).
    iq8_group_routes_kernel<<<1, 256, std::size_t(experts + 1) * sizeof(int), stream>>>(
        static_cast<const std::int32_t*>(ids.data), assignments, experts, ws.offsets, ws.cursor,
        ws.order);
    // 2. tile tables (128-row tiles).
    iq8_tables_kernel<<<1, 1, 0, stream>>>(ws.offsets, experts, ws.ts, ws.tiles);
    // 3. quantise the layer input: x [hidden, tokens] bf16 -> xa [tokens][3200] AB=80.
    {
        const int nblk = tokens * (kQ8Hidden / 64);
        const int threads = 256;
        const int blocks = (nblk + (threads / 32) - 1) / (threads / 32);
        iq8_quant_x_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const bf16*>(x.data), x.nb[1] / sizeof(bf16), ws.xa, tokens);
    }
    CUDA_CHECK(cudaGetLastError());

    // 4. gate/up -> ha (H int8 per 32 features).
    const int tiles_hi = int((std::size_t(assignments) + kQ8Tr - 1) / kQ8Tr) + experts;
    const int gu_grid = std::max(1, std::min(iq8_sm_count(), tiles_hi * kQ8GuNfb));
    switch (banks.gate.type) {
    case 6: iq8_launch_gu<6>(banks, ws, ws.xa, ws.ha, experts, top_k, gu_grid, stream); break;
    case 7: iq8_launch_gu<7>(banks, ws, ws.xa, ws.ha, experts, top_k, gu_grid, stream); break;
    case 8: iq8_launch_gu<8>(banks, ws, ws.xa, ws.ha, experts, top_k, gu_grid, stream); break;
    case 9: iq8_launch_gu<9>(banks, ws, ws.xa, ws.ha, experts, top_k, gu_grid, stream); break;
    default: iq8_launch_gu<10>(banks, ws, ws.xa, ws.ha, experts, top_k, gu_grid, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("NINFER_IQ8_VERIFY") != nullptr) {
        (void)cudaStreamSynchronize(stream);
        iq8_verify_gate_up(x, banks, ws, experts, top_k, ids, tokens);
    }
    if (moe_time) { (void)cudaEventRecord(ev[1], stream); }

    // 5. down, one 512-column slice at a time; existing route-order reduce per slice.
    const float* coef = static_cast<const float*>(coefficients.data);
    auto* residual = static_cast<bf16*>(out.data);
    const std::size_t residual_col_elems = out.nb[1] / sizeof(bf16);
    const int down_grid = std::max(1, std::min(iq8_sm_count(), tiles_hi * kQ8SliceFb));
    for (int s = 0; s < kQ8Slices; ++s) {
        const int slice_base = s * kQ8Slice;
        const int fb0 = slice_base / kQ8Wr;
        switch (banks.down.type) {
        case 3:
            iq8_launch_down<3>(banks, ws, ws.ha, experts, fb0, kQ8SliceFb, slice_base, down_grid,
                               stream);
            break;
        default:
            iq8_launch_down<4>(banks, ws, ws.ha, experts, fb0, kQ8SliceFb, slice_base, down_grid,
                               stream);
            break;
        }
        iq8_down_reduce_kernel<<<tokens, 256, 0, stream>>>(
            ws.contrib, coef, residual, kQ8Slice, top_k, slice_base, hidden, residual_col_elems,
            mode == MoeEpilogue::AddResidual ? 1 : 0);
        if (s == 0 && std::getenv("NINFER_IQ8_VERIFY") != nullptr) {
            (void)cudaStreamSynchronize(stream);
            iq8_verify_down(banks, ws, experts, top_k, ids, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (moe_time) {
        (void)cudaEventRecord(ev[2], stream);
        (void)cudaEventSynchronize(ev[2]);
        float gate_up_ms = 0.0f, down_ms = 0.0f;
        (void)cudaEventElapsedTime(&gate_up_ms, ev[0], ev[1]);
        (void)cudaEventElapsedTime(&down_ms, ev[1], ev[2]);
        static int moe_calls = 0;
        if (++moe_calls <= 96) {
            std::fprintf(stderr, "[moe-time] call=%d tokens=%d gate_up=%.3f ms down=%.3f ms\n",
                         moe_calls - 1, tokens, static_cast<double>(gate_up_ms),
                         static_cast<double>(down_ms));
            std::fflush(stderr);
        }
        for (auto& e : ev) { (void)cudaEventDestroy(e); }
    }
}

} // namespace ninfer::ops::detail::ggml
