#include "ops/moe/ggml/ggml_grouped_prefill.h"

#include "core/device.h"
#include "core/ggml_dequant.h"
#include "ops/linear/ggml/ggml_block_decode.cuh"
#include "ops/moe/ggml/ggml_iq_span.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <vector>
#include <cstring>
#include <span>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::ggml {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kNtile    = 32;  // output rows per CTA tile (one expert, one bank)
constexpr int kMchunk   = 16;  // routed assignments per chunk
constexpr int kBlock    = 256; // GGML K-quant block width
constexpr int kTileStride = kBlock + 4;  // padded row stride: conflict-free float4 tiles
constexpr int kDownSlice = 512;
// Route-inner gate/up: one weight decode serves kRtMaxPass route passes of kRtRoutes routes. The
// ratio is the decode amortisation: 64 routes at 2 (the original), 128 at 4. A prefill chunk of
// 2048 tokens gives 2048*8/256 = 64 routes per expert, so 2 is enough there and nothing changes;
// 3072 gives 96 and 4096 gives ~126, where the larger ratio removes a whole re-decode of the
// expert weights per layer. The per-route K accumulation order is unchanged, so this only moves
// scheduling: the 24-token gate and PPL stay bit-identical.
constexpr int kRtRoutes  = 2 * kMchunk;
constexpr int kRtMaxPass = 8;

// Decode one GGML block (TYPE: 0=Q4_K, 1=Q5_K, 2=Q6_K) into BF16.
template <int TYPE>
__device__ __forceinline__ void decode_block_bf16(const std::uint8_t* block, bf16* dst) {
    float v[kBlock];
    if constexpr (TYPE == 0) {
        decode_q4_k(block, v);
    } else if constexpr (TYPE == 1) {
        decode_q5_k(block, v);
    } else {
        decode_q6_k(block, v);
    }
#pragma unroll
    for (int i = 0; i < kBlock; ++i) { dst[i] = __float2bfloat16(v[i]); }
}

template <int TYPE>
__device__ __forceinline__ void decode_block_f32(const std::uint8_t* block, float* dst) {
    if constexpr (TYPE == 0) {
        decode_q4_k(block, dst);
    } else if constexpr (TYPE == 1) {
        decode_q5_k(block, dst);
    } else {
        decode_q6_k(block, dst);
    }
}

// Vector-load forms of the span decoder. The scalar form compiles to one byte load per value (882
// LDG.E.U8 in this object), which is what made the prefill weight decode latency-bound: the same
// 144/176 bytes are touched one byte at a time in a dependent chain. The header, the Q5_K high-bit
// plane and the two code words are instead loaded as 16-byte vectors and the values are extracted
// with shifts, keeping the exact expressions (`d1 * float(q) - m1`, same group scales) so the
// weights are bit-identical. Q6_K rows are 420 B in the down bank (not 16-byte aligned), so that
// type keeps the scalar path; the caller re-checks the alignment before taking the vector form.
__device__ __forceinline__ int header_byte(const uint4& h, int i) {
    const std::uint32_t w = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
    return int((w >> (8 * (i & 3))) & 0xFFu);
}

__device__ __forceinline__ void scale_min_k4_reg(int j, const uint4& h, int& sc, int& mn) {
    // `scales` start at block byte 4; this is scale_min_k4(block + 4) with the bytes read from the
    // header vector instead of memory.
    if (j < 4) {
        sc = header_byte(h, 4 + j) & 63;
        mn = header_byte(h, 8 + j) & 63;
    } else {
        sc = (header_byte(h, 8 + j) & 0x0f) | ((header_byte(h, j) >> 6) << 4);
        mn = (header_byte(h, 8 + j) >> 4) | ((header_byte(h, 4 + j) >> 6) << 4);
    }
}

__device__ __forceinline__ void decode_span_vec4k(const std::uint8_t* block, int span, float* out) {
    const uint4 h  = *reinterpret_cast<const uint4*>(block);
    const float d  = half_to_float(std::uint16_t(h.x & 0xffffu));
    const float mn = half_to_float(std::uint16_t(h.x >> 16));
    int sc = 0, m = 0;
    scale_min_k4_reg(span * 2, h, sc, m);
    const float d1 = d * float(sc), m1 = mn * float(m);
    scale_min_k4_reg(span * 2 + 1, h, sc, m);
    const float d2 = d * float(sc), m2 = mn * float(m);
    const uint4* qp = reinterpret_cast<const uint4*>(block + 16 + std::size_t(span) * 32);
    const std::uint32_t qw[8] = {qp[0].x, qp[0].y, qp[0].z, qp[0].w,
                                 qp[1].x, qp[1].y, qp[1].z, qp[1].w};
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const std::uint32_t byte = (qw[l / 4] >> (8 * (l & 3))) & 0xFFu;
        out[l]      = d1 * float(byte & 0x0f) - m1;
        out[32 + l] = d2 * float(byte >> 4) - m2;
    }
}

__device__ __forceinline__ void decode_span_vec5k(const std::uint8_t* block, int span, float* out) {
    const uint4 h  = *reinterpret_cast<const uint4*>(block);
    const float d  = half_to_float(std::uint16_t(h.x & 0xffffu));
    const float mn = half_to_float(std::uint16_t(h.x >> 16));
    int sc = 0, m = 0;
    scale_min_k4_reg(span * 2, h, sc, m);
    const float d1 = d * float(sc), m1 = mn * float(m);
    scale_min_k4_reg(span * 2 + 1, h, sc, m);
    const float d2 = d * float(sc), m2 = mn * float(m);
    const uint4* hp = reinterpret_cast<const uint4*>(block + 16);
    const std::uint32_t hw[8] = {hp[0].x, hp[0].y, hp[0].z, hp[0].w,
                                 hp[1].x, hp[1].y, hp[1].z, hp[1].w};
    const uint4* qp = reinterpret_cast<const uint4*>(block + 48 + std::size_t(span) * 32);
    const std::uint32_t qw[8] = {qp[0].x, qp[0].y, qp[0].z, qp[0].w,
                                 qp[1].x, qp[1].y, qp[1].z, qp[1].w};
    const std::uint32_t u1 = 1u << (2 * span);
    const std::uint32_t u2 = 2u << (2 * span);
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const std::uint32_t byte = (qw[l / 4] >> (8 * (l & 3))) & 0xFFu;
        const std::uint32_t high = (hw[l / 4] >> (8 * (l & 3))) & 0xFFu;
        out[l]      = d1 * float((byte & 0x0f) + ((high & u1) ? 16 : 0)) - m1;
        out[32 + l] = d2 * float((byte >> 4) + ((high & u2) ? 16 : 0)) - m2;
    }
}

// Q6_K down rows are 420 B (2 x 210 B blocks), so the 16-byte-vector form above cannot load them;
// they are only 2-byte aligned. A 16-bit-word form still halves the load count of the scalar path
// (53 words against ~106 byte loads per span) and keeps the same expressions.
__device__ __forceinline__ int s8_from_word(std::uint16_t w, int half) {
    const int b = (half == 0 ? (w & 0xFF) : (w >> 8));
    return (b ^ 0x80) - 0x80;
}

__device__ __forceinline__ void decode_span_vec6k(const std::uint8_t* block, int span, float* out) {
    const int half    = span / 2;
    const int quarter = span - half * 2;
    const auto* qlp   = reinterpret_cast<const std::uint16_t*>(block + std::size_t(half) * 64);
    const auto* qhp   = reinterpret_cast<const std::uint16_t*>(block + 128 + std::size_t(half) * 32);
    const auto* scp   = reinterpret_cast<const std::uint16_t*>(block + 192 + std::size_t(half) * 8);
    const auto* dp    = reinterpret_cast<const std::uint16_t*>(block + 208);
    const float d     = half_to_float(*dp);
    std::uint16_t ql[32], qh[16], sc8[4];
#pragma unroll
    for (int i = 0; i < 32; ++i) { ql[i] = qlp[i]; }
#pragma unroll
    for (int i = 0; i < 16; ++i) { qh[i] = qhp[i]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc8[i] = scp[i]; }
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int low  = (l & 1) == 0 ? (ql[l / 2] & 0xFF) : (ql[l / 2] >> 8);
        const int low2 = (l & 1) == 0 ? (ql[(l + 32) / 2] & 0xFF) : (ql[(l + 32) / 2] >> 8);
        const int high = (l & 1) == 0 ? (qh[l / 2] & 0xFF) : (qh[l / 2] >> 8);
        const int is   = l / 16;
        if (quarter == 0) {
            const int q1 = int((low & 0x0f) | (((high >> 0) & 3) << 4)) - 32;
            const int q2 = int((low2 & 0x0f) | (((high >> 2) & 3) << 4)) - 32;
            out[l]      = d * float(s8_from_word(sc8[is / 2], is & 1)) * float(q1);
            out[l + 32] = d * float(s8_from_word(sc8[(is + 2) / 2], (is + 2) & 1)) * float(q2);
        } else {
            const int q3 = int((low >> 4) | (((high >> 4) & 3) << 4)) - 32;
            const int q4 = int((low2 >> 4) | (((high >> 6) & 3) << 4)) - 32;
            out[l]      = d * float(s8_from_word(sc8[(is + 4) / 2], (is + 4) & 1)) * float(q3);
            out[l + 32] = d * float(s8_from_word(sc8[(is + 6) / 2], (is + 6) & 1)) * float(q4);
        }
    }
}

// Decode 64 of a 256-value block's values: span s covers out[64s .. 64s+63]. Same expressions and
// order as decode_block_f32, so the values are bit-identical; four threads share the row's work.
template <int TYPE>
__device__ __forceinline__ void decode_block_span(const std::uint8_t* block, int span, float* out) {
    if constexpr (TYPE >= 6 && TYPE <= 10) {
        decode_span_iq<TYPE>(block, span, out);
    } else {
    if constexpr (TYPE == 0 || TYPE == 1) {
        if ((reinterpret_cast<std::uintptr_t>(block) & 15u) == 0) {
            if constexpr (TYPE == 0) {
                decode_span_vec4k(block, span, out);
            } else {
                decode_span_vec5k(block, span, out);
            }
            return;
        }
    }
    if constexpr (TYPE == 2) {
        if ((reinterpret_cast<std::uintptr_t>(block) & 1u) == 0) {
            decode_span_vec6k(block, span, out);
            return;
        }
    }
    if constexpr (TYPE == 0) {
        const float d     = half_at(block);
        const float mn    = half_at(block + 2);
        const auto* scales = block + 4;
        const auto* q      = block + 16 + std::size_t(span) * 32;
        int sc = 0, m = 0;
        scale_min_k4(span * 2, scales, sc, m);
        const float d1 = d * float(sc), m1 = mn * float(m);
        scale_min_k4(span * 2 + 1, scales, sc, m);
        const float d2 = d * float(sc), m2 = mn * float(m);
#pragma unroll
        for (int l = 0; l < 32; ++l) { out[l] = d1 * float(q[l] & 0x0f) - m1; }
#pragma unroll
        for (int l = 0; l < 32; ++l) { out[32 + l] = d2 * float(q[l] >> 4) - m2; }
    } else if constexpr (TYPE == 1) {
        const float d      = half_at(block);
        const float mn     = half_at(block + 2);
        const auto* scales = block + 4;
        const auto* qh     = block + 16;
        const auto* ql     = block + 48 + std::size_t(span) * 32;
        int sc = 0, m = 0;
        scale_min_k4(span * 2, scales, sc, m);
        const float d1 = d * float(sc), m1 = mn * float(m);
        scale_min_k4(span * 2 + 1, scales, sc, m);
        const float d2 = d * float(sc), m2 = mn * float(m);
        const int u1 = 1 << (2 * span);
        const int u2 = 2 << (2 * span);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            out[l] = d1 * float((ql[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0)) - m1;
        }
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            out[32 + l] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
    } else {
        const float d    = half_at(block + 208);
        const int half    = span / 2;
        const int quarter = span - half * 2;
        const auto* ql = block + std::size_t(half) * 64;
        const auto* qh = block + 128 + std::size_t(half) * 32;
        const auto* sc = block + 192 + std::size_t(half) * 8;
        if (quarter == 0) {
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 =
                    int((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 =
                    int((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                out[l]      = d * float(std::int8_t(sc[is + 0])) * float(q1);
                out[l + 32] = d * float(std::int8_t(sc[is + 2])) * float(q2);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q3 =
                    int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 =
                    int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l]      = d * float(std::int8_t(sc[is + 4])) * float(q3);
                out[l + 32] = d * float(std::int8_t(sc[is + 6])) * float(q4);
            }
        }
    }
    }
}

__device__ __forceinline__ const std::uint8_t* expert_row(const ExpertBank& bank, int expert,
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

// ------------------------------------------------------------------------------------------------
// Route grouping: counting sort of the token-major assignment list by expert. One CTA does the whole
// sort: 256 counters, a prefix sum, then an atomic scatter. The order inside an expert does not
// matter (every route writes its own output), so the scatter needs no determinism.
__global__ void group_routes_kernel(const std::int32_t* ids, int assignments, int experts,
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

// ------------------------------------------------------------------------------------------------
// gate/up grouped: CTA = (expert, intermediate row tile). The tile's gate and up rows are decoded
// once per K block and reused across two route chunks at a time; the SiLU product is written to
// `gated`. A thread owns one n (its lane) and two m (its warp value and that +8) per chunk, so its
// eight outputs share the two weight rows of the current kt and cost 3 B/FMA of shared-memory
// traffic instead of 4 (probe round 90: staging 26% / decode 20% / dot 50%).
__device__ __forceinline__ float fma4(float4 a, float4 b, float acc) noexcept {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

template <int GT>
__global__ void gate_up_grouped_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g,
                                       ExpertBank bank_u, const std::int32_t* order,
                                       const std::int32_t* offsets, bf16* gated, int hidden,
                                       int intermediate, int top_k, int debug_expert, int debug, int call_id) {
    extern __shared__ unsigned char smem[];
    float* wg = reinterpret_cast<float*>(smem);
    float* wu = wg + kNtile * kTileStride;
    float* xs0 = wu + kNtile * kTileStride;
    float* xs1 = xs0 + kMchunk * kTileStride;
    int* tok_sm = reinterpret_cast<int*>(xs1 + kMchunk * kTileStride);
    int* tok0 = tok_sm;
    int* tok1 = tok_sm + kMchunk;

    const int expert = blockIdx.x;
    const int n0     = blockIdx.y * kNtile;
    const int begin  = offsets[expert];
    const int end    = offsets[expert + 1];

    // thread -> (n, m, m+8); every kt the thread keeps eight accumulators: two route chunks x
    // (two m) x (gate, up) at one n, so the two decoded weight rows serve all eight dots.
    const int lane_n   = threadIdx.x & (kNtile - 1);
    const int m_lo     = threadIdx.x >> 5;
    const int gt_bytes = bank_g.type_bytes;
    const int ut_bytes = bank_u.type_bytes;
    const float4* wgp  = reinterpret_cast<const float4*>(wg + lane_n * kTileStride);
    const float4* wup  = reinterpret_cast<const float4*>(wu + lane_n * kTileStride);
    const float4* x0a  = reinterpret_cast<const float4*>(xs0 + m_lo * kTileStride);
    const float4* x0b  = reinterpret_cast<const float4*>(xs0 + (m_lo + 8) * kTileStride);
    const float4* x1a  = reinterpret_cast<const float4*>(xs1 + m_lo * kTileStride);
    const float4* x1b  = reinterpret_cast<const float4*>(xs1 + (m_lo + 8) * kTileStride);

    for (int m0 = begin; m0 < end; m0 += 2 * kMchunk) {
        const int mc0   = min(kMchunk, end - m0);
        const int mc1   = min(kMchunk, max(0, end - m0 - kMchunk));
        const bool has1 = mc1 > 0;
        for (int i = threadIdx.x; i < mc0; i += blockDim.x) { tok0[i] = order[m0 + i] / top_k; }
        if (has1) {
            for (int i = threadIdx.x; i < mc1; i += blockDim.x) {
                tok1[i] = order[m0 + kMchunk + i] / top_k;
            }
        }
        __syncthreads();

        float a0g0 = 0.0f, a0g1 = 0.0f, a0u0 = 0.0f, a0u1 = 0.0f;
        float a1g0 = 0.0f, a1g1 = 0.0f, a1u0 = 0.0f, a1u1 = 0.0f;
        for (int kt = 0; kt < hidden / kBlock; ++kt) {
            {
                constexpr int kVec = kBlock / 4;  // float4 groups in one K block
                const int groups0 = mc0 * kVec;
                const int groups  = groups0 + mc1 * kVec;
                for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                    const bool c1 = g >= groups0;
                    const int  r  = c1 ? g - groups0 : g;
                    const int  m  = r / kVec;
                    const int  q  = r - m * kVec;
                    const bf16* src = c1
                                          ? x + std::size_t(tok1[m]) * x_col_elems +
                                                std::size_t(kt) * kBlock + q * 4
                                          : x + std::size_t(tok0[m]) * x_col_elems +
                                                std::size_t(kt) * kBlock + q * 4;
                    float* dst = (c1 ? xs1 : xs0) + std::size_t(m) * kTileStride + q * 4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(src);
                    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    *reinterpret_cast<float4*>(dst) = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            for (int idx = threadIdx.x; idx < 2 * kNtile * 4; idx += blockDim.x) {
                const int part = idx / (kNtile * 4);
                const int rem  = idx - part * (kNtile * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kt) * gt_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kt) * ut_bytes;
                decode_block_span<GT>(
                    src, span,
                    (part == 0 ? wg : wu) + std::size_t(r) * kTileStride + span * 64);
            }
            __syncthreads();

            const bool m0a_ok = m_lo < mc0;
            const bool m0b_ok = m_lo + 8 < mc0;
            const bool m1a_ok = has1 && m_lo < mc1;
            const bool m1b_ok = has1 && m_lo + 8 < mc1;
            if (mc0 == kMchunk && mc1 == kMchunk) {
                float d0g0 = 0.0f, d0g1 = 0.0f, d0u0 = 0.0f, d0u1 = 0.0f;
                float d1g0 = 0.0f, d1g1 = 0.0f, d1u0 = 0.0f, d1u1 = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 gv = wgp[kk];
                    const float4 uv = wup[kk];
                    d0g0 = fma4(x0a[kk], gv, d0g0);
                    d0u0 = fma4(x0a[kk], uv, d0u0);
                    d0g1 = fma4(x0b[kk], gv, d0g1);
                    d0u1 = fma4(x0b[kk], uv, d0u1);
                    d1g0 = fma4(x1a[kk], gv, d1g0);
                    d1u0 = fma4(x1a[kk], uv, d1u0);
                    d1g1 = fma4(x1b[kk], gv, d1g1);
                    d1u1 = fma4(x1b[kk], uv, d1u1);
                }
                // one rounding per kt, exactly what the per-chunk accumulator did before
                a0g0 += d0g0; a0g1 += d0g1; a0u0 += d0u0; a0u1 += d0u1;
                a1g0 += d1g0; a1g1 += d1g1; a1u0 += d1u0; a1u1 += d1u1;
            } else if (m0a_ok || m0b_ok || m1a_ok || m1b_ok) {
                float d0g0 = 0.0f, d0g1 = 0.0f, d0u0 = 0.0f, d0u1 = 0.0f;
                float d1g0 = 0.0f, d1g1 = 0.0f, d1u0 = 0.0f, d1u1 = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 gv = wgp[kk];
                    const float4 uv = wup[kk];
                    if (m0a_ok) {
                        const float4 xv = x0a[kk];
                        d0g0 = fma4(xv, gv, d0g0);
                        d0u0 = fma4(xv, uv, d0u0);
                    }
                    if (m0b_ok) {
                        const float4 xv = x0b[kk];
                        d0g1 = fma4(xv, gv, d0g1);
                        d0u1 = fma4(xv, uv, d0u1);
                    }
                    if (m1a_ok) {
                        const float4 xv = x1a[kk];
                        d1g0 = fma4(xv, gv, d1g0);
                        d1u0 = fma4(xv, uv, d1u0);
                    }
                    if (m1b_ok) {
                        const float4 xv = x1b[kk];
                        d1g1 = fma4(xv, gv, d1g1);
                        d1u1 = fma4(xv, uv, d1u1);
                    }
                }
                a0g0 += d0g0; a0g1 += d0g1; a0u0 += d0u0; a0u1 += d0u1;
                a1g0 += d1g0; a1g1 += d1g1; a1u0 += d1u0; a1u1 += d1u1;
            }
            __syncthreads();
        }

        const int out_n = n0 + lane_n;
        const int steps = 1 + int(has1);
        for (int c = 0; c < steps; ++c) {
            const int base  = m0 + c * kMchunk;
            const int mc    = c == 0 ? mc0 : mc1;
            const float g_a = c == 0 ? a0g0 : a1g0;
            const float u_a = c == 0 ? a0u0 : a1u0;
            const float g_b = c == 0 ? a0g1 : a1g1;
            const float u_b = c == 0 ? a0u1 : a1u1;
            if (m_lo < mc) {
                const int route = order[base + m_lo];
                const float silu = g_a / (1.0f + __expf(-g_a));
                gated[std::size_t(route) * intermediate + out_n] = __float2bfloat16(silu * u_a);
                if (debug != 0 && route == 0 && lane_n == 0) {
                    printf("[grp-k0] call=%d e=%d tok=%d n0=%d g=%.6g u=%.6g out=%.6g\n", call_id,
                           expert, order[base + m_lo] / top_k, n0, double(g_a), double(u_a),
                           double(silu * u_a));
                }
            }
            if (m_lo + 8 < mc) {
                const int route = order[base + m_lo + 8];
                const float silu = g_b / (1.0f + __expf(-g_b));
                gated[std::size_t(route) * intermediate + out_n] = __float2bfloat16(silu * u_b);
                if (debug != 0 && route == 0 && lane_n == 0) {
                    printf("[grp-k0] call=%d e=%d tok=%d n0=%d g=%.6g u=%.6g out=%.6g\n", call_id,
                           expert, order[base + m_lo + 8] / top_k, n0, double(g_b), double(u_b),
                           double(silu * u_b));
                }
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// f16 tensor-core gate/up (opt-in, NINFER_GGML_GROUPED_MMA16=1). CTA = (expert, 64-column tile):
// the route rows are staged as f16, the gate/up K-block tiles are decoded to f16, and eight warps
// (2 route blocks x 4 column blocks) run 16x16x16 wmma with f32 accumulators. The epilogue folds
// SiLU(gate)*up and writes the same bf16 `gated` rows the f32 path writes.
template <int GT>
__global__ void gate_up_mma16_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g,
                                     ExpertBank bank_u, const std::int32_t* order,
                                     const std::int32_t* offsets, bf16* gated, int hidden,
                                     int intermediate, int top_k) {
    using namespace nvcuda;
    constexpr int kRoutes = 2 * kMchunk;  // up to 32 routed rows per pass
    constexpr int kCols   = 64;           // intermediate columns per CTA
    constexpr int kStride = kBlock + 8;   // padded f16 row stride: rows 4 banks apart

    extern __shared__ unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wg16 = xs + kRoutes * kStride;
    half* wu16 = wg16 + kCols * kStride;
    int* meta  = reinterpret_cast<int*>(wu16 + kCols * kStride);
    int* rt    = meta;
    int* tk    = meta + kRoutes;

    const int expert  = blockIdx.x;
    const int n0      = blockIdx.y * kCols;
    const int begin   = offsets[expert];
    const int end     = offsets[expert + 1];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rb      = warp >> 2;  // route block 0..1
    const int cb      = warp & 3;   // column block 0..3
    const int gt_bytes = bank_g.type_bytes;
    const int ut_bytes = bank_u.type_bytes;

    for (int m0 = begin; m0 < end; m0 += kRoutes) {
        const int mc = min(kRoutes, end - m0);
        for (int i = threadIdx.x; i < kRoutes; i += blockDim.x) {
            rt[i] = i < mc ? order[m0 + i] : 0;
            tk[i] = i < mc ? order[m0 + i] / top_k : 0;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cu;
        wmma::fill_fragment(cg, 0.0f);
        wmma::fill_fragment(cu, 0.0f);

        for (int kb = 0; kb < hidden / kBlock; ++kb) {
            // route rows as f16 (bf16 -> f16 is exact for normal values)
            {
                constexpr int kVec = kBlock / 4;
                const int groups = mc * kVec;
                for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                    const int r = g / kVec;
                    const int q = g - r * kVec;
                    const bf16* src = x + std::size_t(tk[r]) * x_col_elems +
                                      std::size_t(kb) * kBlock + q * 4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(src);
                    const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                    const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                    *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                        make_uint2(lo, hi);
                }
            }
            // gate/up K-block tiles as f16, one 64-value span per task
            for (int idx = threadIdx.x; idx < 2 * kCols * 4; idx += blockDim.x) {
                const int part = idx / (kCols * 4);
                const int rem  = idx - part * (kCols * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kb) * gt_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kb) * ut_bytes;
                float v[64];
                decode_block_span<GT>(src, span, v);
                half* dst = (part == 0 ? wg16 : wu16) + std::size_t(r) * kStride + span * 64;
#pragma unroll
                for (int i = 0; i < 64; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bg;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bu;
            for (int kt = 0; kt < kBlock / 16; ++kt) {
                wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16, kStride);
                wmma::load_matrix_sync(bg, wg16 + std::size_t(cb) * 16 * kStride + kt * 16, kStride);
                wmma::load_matrix_sync(bu, wu16 + std::size_t(cb) * 16 * kStride + kt * 16, kStride);
                wmma::mma_sync(cg, af, bg, cg);
                wmma::mma_sync(cu, af, bu, cu);
            }
            __syncthreads();
        }

        // epilogue: SiLU(gate)*up element-wise (the two fragments share a layout), round to bf16
        for (int i = 0; i < cg.num_elements; ++i) {
            const float g = cg.x[i];
            cg.x[i] = (g / (1.0f + __expf(-g))) * cu.x[i];
        }
        float* tile = reinterpret_cast<float*>(xs) + std::size_t(warp) * 256;
        wmma::store_matrix_sync(tile, cg, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int r = rb * 16 + i / 16;
            const int c = cb * 16 + i % 16;
            if (r >= mc) { continue; }
            const int route = rt[r];
            gated[std::size_t(route) * intermediate + n0 + c] = __float2bfloat16(tile[i]);
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// Route-inner gate/up (NINFER_GGML_GROUPED_MMA16_RT=1): the outer loop is the K block, the weight
// tile is decoded once, and the route passes run inside with one accumulator pair per pass kept in
// registers. At most kMaxPass passes per weight decode; a larger route count loops super-passes.
// The per-route accumulation order is unchanged (ascending K blocks, same f16 values), so this is
// bit-identical to gate_up_mma16_kernel.
template <int GT>
__global__ void gate_up_mma16_rt_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g,
                                        ExpertBank bank_u, const std::int32_t* order,
                                        const std::int32_t* offsets, bf16* gated, int hidden,
                                        int intermediate, int top_k, int skip_decode) {
    using namespace nvcuda;
    constexpr int kRoutes  = kRtRoutes;  // routed rows per pass
    constexpr int kCols    = 64;           // intermediate columns per CTA
    constexpr int kMaxPass = kRtMaxPass; // route passes served by one weight decode
    constexpr int kStride  = kBlock + 8;   // padded f16 row stride

    extern __shared__ unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wg16 = xs + kRoutes * kStride;
    half* wu16 = wg16 + kCols * kStride;
    int* meta  = reinterpret_cast<int*>(wu16 + kCols * kStride);
    int* rt    = meta;
    int* tk    = meta + kMaxPass * kRoutes;

    const int expert  = blockIdx.x;
    const int n0      = blockIdx.y * kCols;
    const int begin   = offsets[expert];
    const int end     = offsets[expert + 1];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rb      = warp >> 2;
    const int cb      = warp & 3;
    const int gt_bytes = bank_g.type_bytes;
    const int ut_bytes = bank_u.type_bytes;

    for (int m0 = begin; m0 < end; m0 += kMaxPass * kRoutes) {
        const int passes = min(kMaxPass, (end - m0 + kRoutes - 1) / kRoutes);
        for (int i = threadIdx.x; i < kMaxPass * kRoutes; i += blockDim.x) {
            const int p     = i / kRoutes;
            const int r     = i - p * kRoutes;
            const int index = m0 + p * kRoutes + r;
            rt[i] = index < end ? order[index] : 0;
            tk[i] = index < end ? order[index] / top_k : 0;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[kMaxPass];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cu[kMaxPass];
#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            wmma::fill_fragment(cg[p], 0.0f);
            wmma::fill_fragment(cu[p], 0.0f);
        }

        for (int kb = 0; kb < hidden / kBlock; ++kb) {
            // one weight decode for all passes of this super-pass
            for (int idx = threadIdx.x; idx < 2 * kCols * 4; idx += blockDim.x) {
                const int part = idx / (kCols * 4);
                const int rem  = idx - part * (kCols * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kb) * gt_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kb) * ut_bytes;
                float v[64];
                if (skip_decode != 0) {
                    // NINFER_GGML_SKIP_DECODE=1 (diagnostic): keep the loops and the mma exactly as
                    // they are and only skip the K-quant unpack, so the share of the layer the unpack
                    // costs shows up as the time difference. Output is garbage by construction.
#pragma unroll
                    for (int i = 0; i < 64; ++i) { v[i] = 0.0f; }
                } else {
                    decode_block_span<GT>(src, span, v);
                }
                half* dst = (part == 0 ? wg16 : wu16) + std::size_t(r) * kStride + span * 64;
#pragma unroll
                for (int i = 0; i < 64; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();

#pragma unroll
            for (int p = 0; p < kMaxPass; ++p) {
                if (p >= passes) { continue; }
                const int base = m0 + p * kRoutes;
                const int mc   = min(kRoutes, end - base);
                {
                    constexpr int kVec = kBlock / 4;
                    const int groups = mc * kVec;
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        const int r = g / kVec;
                        const int q = g - r * kVec;
                        const bf16* src = x + std::size_t(tk[p * kRoutes + r]) * x_col_elems +
                                          std::size_t(kb) * kBlock + q * 4;
                        const uint2 raw = *reinterpret_cast<const uint2*>(src);
                        const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                        const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                        *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                            make_uint2(lo, hi);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bg;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bu;
                for (int kt = 0; kt < kBlock / 16; ++kt) {
                    wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bg, wg16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bu, wu16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::mma_sync(cg[p], af, bg, cg[p]);
                    wmma::mma_sync(cu[p], af, bu, cu[p]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            if (p >= passes) { continue; }
            const int base = m0 + p * kRoutes;
            const int mc   = min(kRoutes, end - base);
            for (int i = 0; i < cg[p].num_elements; ++i) {
                const float g = cg[p].x[i];
                cg[p].x[i] = (g / (1.0f + __expf(-g))) * cu[p].x[i];
            }
            float* tile = reinterpret_cast<float*>(xs) + std::size_t(warp) * 256;
            wmma::store_matrix_sync(tile, cg[p], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r = rb * 16 + i / 16;
                const int c = cb * 16 + i % 16;
                if (r >= mc) { continue; }
                const int route = rt[p * kRoutes + r];
                gated[std::size_t(route) * intermediate + n0 + c] = __float2bfloat16(tile[i]);
            }
            __syncthreads();
        }
    }
}

// Wider route tile, narrower column tile: 64 routes per pass and 32 columns, eight warps as four
// route blocks by two column blocks. The weight tile halves (32 gate + 32 up rows), so a super-pass
// of four passes keeps the same 256 routed rows in shared memory while the K loop now pays one
// staging + mma barrier pair per TWO passes' worth of route rows instead of per 32 rows: five
// barriers per K block against nine. The per-route accumulation order is unchanged (ascending K,
// same f16 values), so this is bit-identical to gate_up_mma16_rt_kernel. Opt-in:
// NINFER_GGML_GROUPED_MMA16_RT64=1.
template <int GT>
__global__ void gate_up_mma16_rt64_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g,
                                          ExpertBank bank_u, const std::int32_t* order,
                                          const std::int32_t* offsets, bf16* gated, int hidden,
                                          int intermediate, int top_k) {
    using namespace nvcuda;
    constexpr int kRoutes  = 64;         // routed rows per pass (four 16-row warp blocks)
    constexpr int kCols    = 32;         // intermediate columns per CTA (two 16-column blocks)
    constexpr int kMaxPass = 4;          // passes served by one weight decode
    constexpr int kStride  = kBlock + 8; // padded f16 row stride

    extern __shared__ __align__(16) unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wg16 = xs + kRoutes * kStride;
    half* wu16 = wg16 + kCols * kStride;
    int* meta  = reinterpret_cast<int*>(wu16 + kCols * kStride);
    int* rt    = meta;
    int* tk    = meta + kMaxPass * kRoutes;

    const int expert   = blockIdx.x;
    const int n0       = blockIdx.y * kCols;
    const int begin    = offsets[expert];
    const int end      = offsets[expert + 1];
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int rb       = warp >> 1;   // route block
    const int cb       = warp & 1;    // column block
    const int gt_bytes = bank_g.type_bytes;
    const int ut_bytes = bank_u.type_bytes;

    for (int m0 = begin; m0 < end; m0 += kMaxPass * kRoutes) {
        const int passes = min(kMaxPass, (end - m0 + kRoutes - 1) / kRoutes);
        for (int i = threadIdx.x; i < kMaxPass * kRoutes; i += blockDim.x) {
            const int p     = i / kRoutes;
            const int r     = i - p * kRoutes;
            const int index = m0 + p * kRoutes + r;
            rt[i]           = index < end ? order[index] : 0;
            tk[i]           = index < end ? order[index] / top_k : 0;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[kMaxPass];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cu[kMaxPass];
#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            wmma::fill_fragment(cg[p], 0.0f);
            wmma::fill_fragment(cu[p], 0.0f);
        }

        for (int kb = 0; kb < hidden / kBlock; ++kb) {
            // one weight decode for all passes of this super-pass
            for (int idx = threadIdx.x; idx < 2 * kCols * 4; idx += blockDim.x) {
                const int part = idx / (kCols * 4);
                const int rem  = idx - part * (kCols * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kb) * gt_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kb) * ut_bytes;
                float v[64];
                decode_block_span<GT>(src, span, v);
                half* dst = (part == 0 ? wg16 : wu16) + std::size_t(r) * kStride + span * 64;
#pragma unroll
                for (int i = 0; i < 64; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();

#pragma unroll
            for (int p = 0; p < kMaxPass; ++p) {
                if (p >= passes) { continue; }
                const int base = m0 + p * kRoutes;
                const int mc   = min(kRoutes, end - base);
                {
                    constexpr int kVec = kBlock / 4;
                    const int groups   = mc * kVec;
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        const int r = g / kVec;
                        const int q = g - r * kVec;
                        const int index = base + r;
                        if (index >= end) { continue; }
                        const bf16* src = x + std::size_t(order[index] / top_k) * x_col_elems +
                                          std::size_t(kb) * kBlock + q * 4;
                        const uint2 raw = *reinterpret_cast<const uint2*>(src);
                        const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                        const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                        *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                            make_uint2(lo, hi);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bg;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bu;
                for (int kt = 0; kt < kBlock / 16; ++kt) {
                    wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bg, wg16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bu, wu16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::mma_sync(cg[p], af, bg, cg[p]);
                    wmma::mma_sync(cu[p], af, bu, cu[p]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            if (p >= passes) { continue; }
            const int base = m0 + p * kRoutes;
            const int mc   = min(kRoutes, end - base);
            for (int i = 0; i < cg[p].num_elements; ++i) {
                const float g = cg[p].x[i];
                cg[p].x[i] = (g / (1.0f + __expf(-g))) * cu[p].x[i];
            }
            float* tile = reinterpret_cast<float*>(xs) + std::size_t(warp) * 256;
            wmma::store_matrix_sync(tile, cg[p], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r = rb * 16 + i / 16;
                const int c = cb * 16 + i % 16;
                if (r >= mc) { continue; }
                gated[std::size_t(rt[p * kRoutes + r]) * intermediate + n0 + c] =
                    __float2bfloat16(tile[i]);
            }
            __syncthreads();
        }
    }
}

template <int GT>
constexpr int kq_gate_up_rt64_smem_bytes() {
    constexpr int kRoutes  = 64;
    constexpr int kCols    = 32;
    constexpr int kMaxPass = 4;
    constexpr int kStride  = kBlock + 8;
    return static_cast<int>((kRoutes + 2 * kCols) * kStride * sizeof(half) +
                            2 * kMaxPass * kRoutes * int(sizeof(int)));
}

// Half-column-tile sibling of gate_up_mma16_rt_kernel: 32 gate/up columns, four warps and no meta
// staging. Shared memory drops from ~87 KiB to ~49.5 KiB per CTA, so two CTAs are resident per SM
// instead of one; the per-route accumulation order (ascending K blocks, same f16 values) is
// unchanged, so this is bit-identical to gate_up_mma16_rt_kernel. Opt-in:
// NINFER_GGML_GROUPED_MMA16_RT32=1 (selected by the dispatcher below).
template <int GT>
__global__ void __launch_bounds__(128, 2)
gate_up_mma16_rt32_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g, ExpertBank bank_u,
                          const std::int32_t* order, const std::int32_t* offsets, bf16* gated,
                          int hidden, int intermediate, int top_k) {
    using namespace nvcuda;
    constexpr int kRoutes  = 32;           // routed rows per pass (two 16-row warp blocks)
    constexpr int kCols    = 32;           // intermediate columns per CTA (two 16-column blocks)
    constexpr int kMaxPass = kRtMaxPass;   // route passes served by one weight decode
    constexpr int kStride  = kBlock + 8;   // padded f16 row stride

    extern __shared__ unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wg16 = xs + kRoutes * kStride;
    half* wu16 = wg16 + kCols * kStride;

    const int expert   = blockIdx.x;
    const int n0       = blockIdx.y * kCols;
    const int begin    = offsets[expert];
    const int end      = offsets[expert + 1];
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int rb       = warp >> 1;   // route block
    const int cb       = warp & 1;    // column block
    const int gt_bytes = bank_g.type_bytes;
    const int ut_bytes = bank_u.type_bytes;

    for (int m0 = begin; m0 < end; m0 += kMaxPass * kRoutes) {
        const int passes = min(kMaxPass, (end - m0 + kRoutes - 1) / kRoutes);

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[kMaxPass];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cu[kMaxPass];
#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            wmma::fill_fragment(cg[p], 0.0f);
            wmma::fill_fragment(cu[p], 0.0f);
        }

        for (int kb = 0; kb < hidden / kBlock; ++kb) {
            // one weight decode for all passes of this super-pass
            for (int idx = threadIdx.x; idx < 2 * kCols * 4; idx += blockDim.x) {
                const int part = idx / (kCols * 4);
                const int rem  = idx - part * (kCols * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kb) * gt_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kb) * ut_bytes;
                float v[64];
                decode_block_span<GT>(src, span, v);
                half* dst = (part == 0 ? wg16 : wu16) + std::size_t(r) * kStride + span * 64;
#pragma unroll
                for (int i = 0; i < 64; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();

#pragma unroll
            for (int p = 0; p < kMaxPass; ++p) {
                if (p >= passes) { continue; }
                const int base = m0 + p * kRoutes;
                const int mc   = min(kRoutes, end - base);
                {
                    constexpr int kVec = kBlock / 4;
                    const int groups   = mc * kVec;
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        const int r = g / kVec;
                        const int q = g - r * kVec;
                        const bf16* src = x + std::size_t(order[base + r] / top_k) * x_col_elems +
                                          std::size_t(kb) * kBlock + q * 4;
                        const uint2 raw = *reinterpret_cast<const uint2*>(src);
                        const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                        const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                        *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                            make_uint2(lo, hi);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bg;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bu;
                for (int kt = 0; kt < kBlock / 16; ++kt) {
                    wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bg, wg16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bu, wu16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::mma_sync(cg[p], af, bg, cg[p]);
                    wmma::mma_sync(cu[p], af, bu, cu[p]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            if (p >= passes) { continue; }
            const int base = m0 + p * kRoutes;
            const int mc   = min(kRoutes, end - base);
            for (int i = 0; i < cg[p].num_elements; ++i) {
                const float g = cg[p].x[i];
                cg[p].x[i] = (g / (1.0f + __expf(-g))) * cu[p].x[i];
            }
            // xs is free here (the K loop is done); four warps x 256 floats = 4 KiB of its 16 KiB.
            float* tile = reinterpret_cast<float*>(xs) + std::size_t(warp) * 256;
            wmma::store_matrix_sync(tile, cg[p], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r = rb * 16 + i / 16;
                const int c = cb * 16 + i % 16;
                if (r >= mc) { continue; }
                gated[std::size_t(order[base + r]) * intermediate + n0 + c] =
                    __float2bfloat16(tile[i]);
            }
            __syncthreads();
        }
    }
}

template <int GT>
constexpr int kq_gate_up_rt32_smem_bytes() {
    constexpr int kRoutes = 32;
    constexpr int kCols   = 32;
    constexpr int kStride = kBlock + 8;
    return static_cast<int>((kRoutes + 2 * kCols) * kStride * sizeof(half));
}

// ------------------------------------------------------------------------------------------------
// K-quant packed-code tensor-core gate/up (opt-in, NINFER_GGML_GROUPED_KQ_MMA=1). CTA = (expert,
// 64-column tile) of the mma16 path, but the original GGML K-quant codes stay packed in shared
// memory: the 256-value block of every weight row is staged with cp.async into a double buffer, and
// each warp decodes only the eight values per row its `mma.m16n8k16` A fragment needs, straight
// into registers, immediately before the MMA. Nothing is materialised as an f16 weight tile, which
// is what the mma16 path spends 67 KB of shared memory and ~64% of its cycles on (audit 117).
// Activations are bf16->f16 staged once per 64-value K stage in the m16n8k16 B-fragment layout.
// Warp w owns 16 of the 128 combined weight rows (w < 4 gate, w >= 4 the matching up rows) and all
// live 8-token sub-tiles, so the SiLU(gate)*up pairing crosses warps through one f32 shared plane
// at the end of the pass.
//
// Numerics (must stay bit-identical to gate_up_mma16_rt_kernel): the weight operand is
// __float2half(d*float(sc)*float(q) - float(mn*m)) - the exact f32 affine expression of
// decode_block_span, same shape, same rounding - the activation bf16->f16 conversion is the same
// helper, and the f32 accumulation is over ascending K in the same 16-value steps.
constexpr int kKqRoutes   = 64;   // routed rows per pass: eight n8 sub-tiles
constexpr int kKqCols     = 64;   // gate columns (and matching up columns) per CTA
constexpr int kKqRows     = 128;  // combined weight rows: 64 gate + matching 64 up
constexpr int kKqScalePad = 9;    // float2 per row: eight 32-value groups + one pad slot
constexpr int kKqEpiPad   = 65;   // f32 epilogue plane row stride (64 rows x 64 tokens)

template <int GT>
constexpr int kq_gate_up_smem_bytes() {
    constexpr int block_bytes = GT == 0 ? 144 : 176;  // Q4_K / Q5_K bytes per 256-value block
    constexpr int act_bytes   = 2 * 8 * (kKqRoutes + 1) * 16;
    constexpr int w_bytes     = 2 * kKqRows * block_bytes;
    constexpr int scale_bytes = kKqRows * kKqScalePad * int(sizeof(float2));
    constexpr int meta_bytes  = 2 * kKqRoutes * int(sizeof(int));
    return act_bytes + w_bytes + scale_bytes + meta_bytes;
}

template <int GT>
__global__ void __launch_bounds__(256, 2)
gate_up_kq_mma_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g, ExpertBank bank_u,
                      const std::int32_t* order, const std::int32_t* offsets, bf16* gated,
                      int hidden, int intermediate, int top_k) {
    constexpr int kBlockBytes = GT == 0 ? 144 : 176;
    constexpr int kChunks     = kBlockBytes / 16;
    constexpr int kCodeOff    = GT == 0 ? 16 : 48;  // qs offset inside a Q4_K / Q5_K block
    constexpr int kStride     = kKqRoutes + 1;      // uint4 per 8-value activation sub
    constexpr int kActWords   = 8 * kStride * 4;    // 32-bit words per activation stage buffer

    extern __shared__ unsigned char smem[];
    std::uint32_t* actw = reinterpret_cast<std::uint32_t*>(smem);  // [2][8][65] uint4
    std::uint8_t* wbuf  = smem + std::size_t(2 * kActWords) * sizeof(std::uint32_t);
    float2* wscale      = reinterpret_cast<float2*>(wbuf + std::size_t(2 * kKqRows) * kBlockBytes);
    int* meta           = reinterpret_cast<int*>(wscale + kKqRows * kKqScalePad);
    int* rt             = meta;
    int* tk             = meta + kKqRoutes;
    float* epi          = reinterpret_cast<float*>(smem);  // [2][64][65] f32, overlays the buffers

    const int expert    = blockIdx.x;
    const int n0        = blockIdx.y * kKqCols;
    const int begin     = offsets[expert];
    const int end       = offsets[expert + 1];
    const int warp      = int(threadIdx.x) >> 5;
    const int lane      = int(threadIdx.x) & 31;
    const int g         = lane >> 2;   // row inside the warp's 16-row fragment (and B column)
    const int b         = lane & 3;    // K pair / C column pair
    const int gt_bytes  = bank_g.type_bytes;
    const int ut_bytes  = bank_u.type_bytes;
    const int num_kb    = hidden / kBlock;
    const int num_stage = hidden / 64;
    const int row0      = warp * 16;

    const auto act_src = [&](int st, int entry) {
        const int token = entry >> 3;
        const int sub   = entry & 7;
        return reinterpret_cast<const uint4*>(x + std::size_t(tk[token]) * x_col_elems +
                                              std::size_t(st) * 64 + sub * 8);
    };
    const auto act_store = [&](const uint4& raw, int buf, int entry) {
        uint4 v;
        v.x = common::bf16x2_bits_to_f16x2_bits(raw.x);
        v.y = common::bf16x2_bits_to_f16x2_bits(raw.y);
        v.z = common::bf16x2_bits_to_f16x2_bits(raw.z);
        v.w = common::bf16x2_bits_to_f16x2_bits(raw.w);
        // entry = token*8 + sub, stored sub-major so a B fragment load is one 4-byte word.
        const int token = entry >> 3;
        const int sub   = entry & 7;
        *reinterpret_cast<uint4*>(actw + std::size_t(buf) * kActWords +
                                  (std::size_t(sub) * kStride + token) * 4) = v;
    };

    for (int m0 = begin; m0 < end; m0 += kKqRoutes) {
        const int mc = min(kKqRoutes, end - m0);
        for (int i = int(threadIdx.x); i < kKqRoutes; i += int(blockDim.x)) {
            rt[i] = i < mc ? order[m0 + i] : 0;
            tk[i] = i < mc ? order[m0 + i] / top_k : 0;
        }
        __syncthreads();

        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f;
            acc[n][1] = 0.0f;
            acc[n][2] = 0.0f;
            acc[n][3] = 0.0f;
        }

        // K-block 0 into buffer 0 and activation stage 0 into buffer 0.
        for (int idx = int(threadIdx.x); idx < kKqRows * kChunks; idx += int(blockDim.x)) {
            const int row   = idx / kChunks;
            const int chunk = idx - row * kChunks;
            const std::uint8_t* src =
                row < kKqCols
                    ? expert_row(bank_g, expert, n0 + row) + std::size_t(chunk) * 16
                    : expert_row(bank_u, expert, n0 + row - kKqCols) + std::size_t(chunk) * 16;
            common::cp_async<16, Cache::cg>(
                wbuf + std::size_t(row) * kBlockBytes + std::size_t(chunk) * 16, src);
        }
        common::cp_commit();
        for (int i = 0; i < 2; ++i) {
            act_store(*act_src(0, int(threadIdx.x) + i * 256), 0, int(threadIdx.x) + i * 256);
        }
        __syncthreads();

        for (int st = 0; st < num_stage; ++st) {
            const int sib = st & 3;  // 64-value stage inside the 256-value block
            const int kb  = st >> 2; // K block
            if (sib == 0) {
                if (kb + 1 < num_kb) {
                    for (int idx = int(threadIdx.x); idx < kKqRows * kChunks;
                         idx += int(blockDim.x)) {
                        const int row   = idx / kChunks;
                        const int chunk = idx - row * kChunks;
                        const std::uint8_t* src =
                            row < kKqCols
                                ? expert_row(bank_g, expert, n0 + row) +
                                      std::size_t(kb + 1) * std::size_t(gt_bytes) +
                                      std::size_t(chunk) * 16
                                : expert_row(bank_u, expert, n0 + row - kKqCols) +
                                      std::size_t(kb + 1) * std::size_t(ut_bytes) +
                                      std::size_t(chunk) * 16;
                        common::cp_async<16, Cache::cg>(
                            wbuf + (std::size_t(((kb + 1) & 1) * kKqRows + row)) * kBlockBytes +
                                std::size_t(chunk) * 16,
                            src);
                    }
                    common::cp_commit();
                    common::cp_wait<1>();
                } else {
                    common::cp_wait<0>();
                }
                __syncthreads();
                const int wb = kb & 1;
                for (int idx = int(threadIdx.x); idx < kKqRows * 8; idx += int(blockDim.x)) {
                    const int row = idx >> 3;
                    const int gi  = idx & 7;
                    const std::uint8_t* blk =
                        wbuf + (std::size_t(wb) * kKqRows + row) * kBlockBytes;
                    int sc = 0, m = 0;
                    scale_min_k4(gi, blk + 4, sc, m);
                    const float d1 = half_at(blk) * float(sc);
                    const float m1 = half_at(blk + 2) * float(m);
                    wscale[row * kKqScalePad + gi] = make_float2(d1, m1);
                }
                __syncthreads();
            }

            const int cur = st & 1;
            const int wb  = kb & 1;
            const std::uint32_t* acw = actw + std::size_t(cur) * kActWords;

            // Prefetch the next stage's activations while this stage's MMA runs; the conversion and
            // the shared-memory store happen after the compute, so the global latency is covered.
            uint4 nar0, nar1;
            const bool has_next = (st + 1 < num_stage);
            if (has_next) {
                nar0 = *act_src(st + 1, int(threadIdx.x));
                nar1 = *act_src(st + 1, int(threadIdx.x) + 256);
            }

            const std::uint8_t* wr0 =
                wbuf + std::size_t(wb * kKqRows + row0 + g) * kBlockBytes;
            const std::uint8_t* wr8 = wr0 + std::size_t(8) * kBlockBytes;
            const std::uint8_t* qp0 = wr0 + kCodeOff + sib * 32;
            const std::uint8_t* qp8 = wr8 + kCodeOff + sib * 32;
            const std::uint8_t* hp0 = wr0 + 16;
            const std::uint8_t* hp8 = wr8 + 16;
            const int gi_base       = 2 * sib;

            // Decode the 8 values (2 K pairs x 2 rows) this lane's A fragment needs.
            const auto dec = [&](const std::uint8_t* qp, const std::uint8_t* hp, float2 s, int t,
                                 unsigned& lo, unsigned& hi) {
                const int off = 16 * (t & 1) + 2 * b;
                const int sht = (t >> 1) * 4;
                const int gi  = gi_base + (t >> 1);
                const std::uint16_t c0 = load_u16(qp + off);
                const std::uint16_t c1 = load_u16(qp + off + 8);
                int v0 = (c0 >> sht) & 0x0f;
                int v1 = (c0 >> (sht + 8)) & 0x0f;
                int v2 = (c1 >> sht) & 0x0f;
                int v3 = (c1 >> (sht + 8)) & 0x0f;
                if constexpr (GT == 1) {
                    const std::uint16_t h0 = load_u16(hp + off);
                    const std::uint16_t h1 = load_u16(hp + off + 8);
                    v0 += int((h0 >> gi) & 1) << 4;
                    v1 += int((h0 >> (gi + 8)) & 1) << 4;
                    v2 += int((h1 >> gi) & 1) << 4;
                    v3 += int((h1 >> (gi + 8)) & 1) << 4;
                } else {
                    (void)hp;
                }
                lo = common::pack_f16x2(s.x * float(v0) - s.y, s.x * float(v1) - s.y);
                hi = common::pack_f16x2(s.x * float(v2) - s.y, s.x * float(v3) - s.y);
            };

#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gi    = gi_base + (t >> 1);
                const float2 s0 = wscale[(row0 + g) * kKqScalePad + gi];
                const float2 s1 = wscale[(row0 + g + 8) * kKqScalePad + gi];
                unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                dec(qp0, hp0, s0, t, a0, a2);
                dec(qp8, hp8, s1, t, a1, a3);
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if (8 * n < mc) {
                        const std::uint32_t* pb =
                            acw + (2 * t) * (kStride * 4) + (8 * n + g) * 4 + b;
                        common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3,
                                        pb[0], pb[kStride * 4]);
                    }
                }
            }

            if (has_next) {
                act_store(nar0, cur ^ 1, int(threadIdx.x));
                act_store(nar1, cur ^ 1, int(threadIdx.x) + 256);
            }
            __syncthreads();
        }

        // Epilogue: publish this warp's f32 accumulator tiles to the two shared planes, then pair
        // gate with up and write the bf16 SiLU product the down pass consumes.
        {
            float* gpl       = epi;
            float* upl       = epi + 64 * kKqEpiPad;
            float* pl        = warp < 4 ? gpl : upl;
            const int pr0    = warp < 4 ? row0 + g : row0 - 64 + g;
            const int pr1    = pr0 + 8;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (8 * n < mc) {
                    const int tcol = 8 * n + 2 * b;
                    pl[pr0 * kKqEpiPad + tcol]         = acc[n][0];
                    pl[pr0 * kKqEpiPad + tcol + 1]     = acc[n][1];
                    pl[pr1 * kKqEpiPad + tcol]         = acc[n][2];
                    pl[pr1 * kKqEpiPad + tcol + 1]     = acc[n][3];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e     = i * 256 + int(threadIdx.x);
            const int token = e >> 5;
            const int col   = (e & 31) * 2;
            if (token < mc) {
                const float g0 = epi[col * kKqEpiPad + token];
                const float u0 = epi[64 * kKqEpiPad + col * kKqEpiPad + token];
                const float g1 = epi[(col + 1) * kKqEpiPad + token];
                const float u1 = epi[64 * kKqEpiPad + (col + 1) * kKqEpiPad + token];
                const bf16 v0  = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * u0);
                const bf16 v1  = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * u1);
                *reinterpret_cast<__nv_bfloat162*>(
                    gated + std::size_t(rt[token]) * intermediate + n0 + col) =
                    __halves2bfloat162(v0, v1);
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// down grouped: CTA = (expert, H row tile) for one 512-column slice. The tile's down rows are
// decoded once per K block and reused across two route chunks at a time; contributions are written
// route-major so the reduce below can sum them in route order, exactly. A thread owns one n and
// two m per chunk, so its four outputs share the single decoded w row of the kt (5 B/FMA).
template <int DT>
__global__ void down_grouped_kernel(const bf16* gated, ExpertBank bank_d, const std::int32_t* order,
                                    const std::int32_t* offsets, float* contrib, int hidden,
                                    int intermediate, int top_k, int slice_base, int slice_cols,
                                    int slice_tiles) {
    extern __shared__ unsigned char smem[];
    float* wd   = reinterpret_cast<float*>(smem);
    float* gs0  = wd + kNtile * kTileStride;
    float* gs1  = gs0 + kMchunk * kTileStride;
    int* route_sm = reinterpret_cast<int*>(gs1 + kMchunk * kTileStride);
    int* rt0    = route_sm;
    int* rt1    = route_sm + kMchunk;

    const int expert   = blockIdx.x;
    const int n0       = blockIdx.y * kNtile;
    const int begin    = offsets[expert];
    const int end      = offsets[expert + 1];
    const int lane_n   = threadIdx.x & (kNtile - 1);
    const int m_lo     = threadIdx.x >> 5;
    const int dn_bytes = bank_d.type_bytes;
    const float4* wdp = reinterpret_cast<const float4*>(wd + lane_n * kTileStride);
    const float4* g0a = reinterpret_cast<const float4*>(gs0 + m_lo * kTileStride);
    const float4* g0b = reinterpret_cast<const float4*>(gs0 + (m_lo + 8) * kTileStride);
    const float4* g1a = reinterpret_cast<const float4*>(gs1 + m_lo * kTileStride);
    const float4* g1b = reinterpret_cast<const float4*>(gs1 + (m_lo + 8) * kTileStride);

    for (int m0 = begin; m0 < end; m0 += 2 * kMchunk) {
        const int mc0   = min(kMchunk, end - m0);
        const int mc1   = min(kMchunk, max(0, end - m0 - kMchunk));
        const bool has1 = mc1 > 0;
        for (int i = threadIdx.x; i < mc0; i += blockDim.x) { rt0[i] = order[m0 + i]; }
        if (has1) {
            for (int i = threadIdx.x; i < mc1; i += blockDim.x) {
                rt1[i] = order[m0 + kMchunk + i];
            }
        }
        __syncthreads();

        float a0g = 0.0f, a0h = 0.0f, a1g = 0.0f, a1h = 0.0f;
        for (int kt = 0; kt < intermediate / kBlock; ++kt) {
            {
                constexpr int kVec = kBlock / 4;
                const int groups0 = mc0 * kVec;
                const int groups  = groups0 + mc1 * kVec;
                for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                    const bool c1 = g >= groups0;
                    const int  r  = c1 ? g - groups0 : g;
                    const int  m  = r / kVec;
                    const int  q  = r - m * kVec;
                    const bf16* src = c1
                                          ? gated + std::size_t(rt1[m]) * intermediate +
                                                std::size_t(kt) * kBlock + q * 4
                                          : gated + std::size_t(rt0[m]) * intermediate +
                                                std::size_t(kt) * kBlock + q * 4;
                    float* dst = (c1 ? gs1 : gs0) + std::size_t(m) * kTileStride + q * 4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(src);
                    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    *reinterpret_cast<float4*>(dst) = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            for (int idx = threadIdx.x; idx < kNtile * 4; idx += blockDim.x) {
                const int r    = idx / 4;
                const int span = idx - r * 4;
                const auto* d  = expert_row(bank_d, expert, slice_base + n0 + r) +
                                std::size_t(kt) * dn_bytes;
                decode_block_span<DT>(d, span, wd + r * kTileStride + span * 64);
            }
            __syncthreads();

            const bool ok0a = m_lo < mc0;
            const bool ok0b = m_lo + 8 < mc0;
            const bool ok1a = has1 && m_lo < mc1;
            const bool ok1b = has1 && m_lo + 8 < mc1;
            if (mc0 == kMchunk && mc1 == kMchunk) {
                float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 wv = wdp[kk];
                    d0a = fma4(g0a[kk], wv, d0a);
                    d0b = fma4(g0b[kk], wv, d0b);
                    d1a = fma4(g1a[kk], wv, d1a);
                    d1b = fma4(g1b[kk], wv, d1b);
                }
                a0g += d0a; a0h += d0b; a1g += d1a; a1h += d1b;
            } else if (ok0a || ok0b || ok1a || ok1b) {
                float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 wv = wdp[kk];
                    if (ok0a) { d0a = fma4(g0a[kk], wv, d0a); }
                    if (ok0b) { d0b = fma4(g0b[kk], wv, d0b); }
                    if (ok1a) { d1a = fma4(g1a[kk], wv, d1a); }
                    if (ok1b) { d1b = fma4(g1b[kk], wv, d1b); }
                }
                a0g += d0a; a0h += d0b; a1g += d1a; a1h += d1b;
            }
            __syncthreads();
        }

        const int steps = 1 + int(has1);
        for (int c = 0; c < steps; ++c) {
            const int mc   = c == 0 ? mc0 : mc1;
            const int* rt  = c == 0 ? rt0 : rt1;
            const float va = c == 0 ? a0g : a1g;
            const float vb = c == 0 ? a0h : a1h;
            if (m_lo < mc) {
                contrib[std::size_t(rt[m_lo]) * slice_cols + n0 + lane_n] = va;
            }
            if (m_lo + 8 < mc) {
                contrib[std::size_t(rt[m_lo + 8]) * slice_cols + n0 + lane_n] = vb;
            }
        }
        __syncthreads();
    }
    (void)hidden;
    (void)slice_tiles;
}

// ------------------------------------------------------------------------------------------------
// f16 tensor-core down (same opt-in as gate/up). CTA = (expert, 64 hidden columns of one slice):
// the gated rows and the down weight K-block are staged as f16, eight warps run 16x16x16 wmma
// with f32 accumulators, and the fragment tile is written straight to the f32 contributions the
// reduce consumes.
template <int DT>
__global__ void down_mma16_kernel(const bf16* gated, ExpertBank bank_d, const std::int32_t* order,
                                  const std::int32_t* offsets, float* contrib, int intermediate,
                                  int top_k, int slice_base, int slice_cols) {
    using namespace nvcuda;
    constexpr int kMaxPass = kRtMaxPass; // route passes served by one weight decode
    constexpr int kRoutes = 2 * kMchunk;  // up to 32 routed rows per pass
    constexpr int kCols   = 64;           // hidden columns per CTA
    constexpr int kStride = kBlock + 8;   // padded f16 row stride (same bank padding as gate/up)

    extern __shared__ unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wd16 = xs + kRoutes * kStride;
    int* meta  = reinterpret_cast<int*>(wd16 + kCols * kStride);
    int* rt    = meta;

    const int expert  = blockIdx.x;
    const int n0      = blockIdx.y * kCols;
    const int begin   = offsets[expert];
    const int end     = offsets[expert + 1];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rb      = warp >> 2;
    const int cb      = warp & 3;
    const int dn_bytes = bank_d.type_bytes;

    for (int m0 = begin; m0 < end; m0 += kMaxPass * kRoutes) {
        const int passes = min(kMaxPass, (end - m0 + kRoutes - 1) / kRoutes);
        for (int i = threadIdx.x; i < kMaxPass * kRoutes; i += blockDim.x) {
            const int p     = i / kRoutes;
            const int r     = i - p * kRoutes;
            const int index = m0 + p * kRoutes + r;
            rt[i]           = index < end ? order[index] : 0;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[kMaxPass];
#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) { wmma::fill_fragment(c[p], 0.0f); }

        for (int kb = 0; kb < intermediate / kBlock; ++kb) {
            // One weight decode for every route pass of this super-pass: the down rows are the
            // same bytes for all of them, so folding the passes inside the K loop amortises the
            // decode exactly like the gate/up route-inner kernel does.
            for (int idx = threadIdx.x; idx < kCols * 4; idx += blockDim.x) {
                const int r    = idx / 4;
                const int span = idx - r * 4;
                const auto* src = expert_row(bank_d, expert, slice_base + n0 + r) +
                                  std::size_t(kb) * dn_bytes;
                float v[64];
                decode_block_span<DT>(src, span, v);
                half* dst = wd16 + std::size_t(r) * kStride + span * 64;
#pragma unroll
                for (int i = 0; i < 64; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < kMaxPass; ++p) {
                if (p >= passes) { continue; }
                const int base = m0 + p * kRoutes;
                const int mc   = min(kRoutes, end - base);
                {
                    constexpr int kVec = kBlock / 4;
                    const int groups = mc * kVec;
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        const int r = g / kVec;
                        const int q = g - r * kVec;
                        const bf16* src = gated + std::size_t(rt[p * kRoutes + r]) * intermediate +
                                          std::size_t(kb) * kBlock + q * 4;
                        const uint2 raw = *reinterpret_cast<const uint2*>(src);
                        const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                        const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                        *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                            make_uint2(lo, hi);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                for (int kt = 0; kt < kBlock / 16; ++kt) {
                    wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bf, wd16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::mma_sync(c[p], af, bf, c[p]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            if (p >= passes) { continue; }
            const int base = m0 + p * kRoutes;
            const int mc   = min(kRoutes, end - base);
            float* tile = reinterpret_cast<float*>(xs) + std::size_t(warp) * 256;
            wmma::store_matrix_sync(tile, c[p], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r   = rb * 16 + i / 16;
                const int col = cb * 16 + i % 16;
                if (r >= mc) { continue; }
                contrib[std::size_t(rt[p * kRoutes + r]) * slice_cols + n0 + col] = tile[i];
            }
            __syncthreads();
        }
    }
    (void)top_k;
}

// ------------------------------------------------------------------------------------------------
// IQ down (audit 232): Flash-Next's down banks are Q2_0 (64-value blocks) or IQ4_NL (32-value blocks)
// over the 640-value intermediate, a K that is not a multiple of the 256-value K-quant block the
// generic down kernels step in (640 / 256 = 2.5). This kernel keeps the mma16 recipe but steps K in
// 64-value stages (10 stages at I=640): one Q2_0 block, or two IQ4_NL blocks, per stage. CTA =
// (expert, 64 hidden columns of one slice); eight warps = two route blocks x four column blocks and
// up to kRtMaxPass passes of 32 route rows per weight decode, the down analogue of
// gate_up_mma16_rt_kernel. The per-route K order is ascending stages, f32 accumulation, so the
// numeric contract is the same f16 one the gate/up mma16 kernels use.
template <int DT>
__global__ void down_mma16_iq_kernel(const bf16* gated, ExpertBank bank_d,
                                     const std::int32_t* order, const std::int32_t* offsets,
                                     float* contrib, int intermediate, int top_k,
                                     int slice_base, int slice_cols) {
    using namespace nvcuda;
    constexpr int kMaxPass = kRtMaxPass;
    constexpr int kRoutes  = 2 * kMchunk;
    constexpr int kCols    = 64;
    constexpr int kStage   = 64;
    constexpr int kStride  = kStage + 8;

    extern __shared__ unsigned char smem[];
    half* xs   = reinterpret_cast<half*>(smem);
    half* wd16 = xs + kRoutes * kStride;
    int* meta  = reinterpret_cast<int*>(wd16 + kCols * kStride);
    int* rt    = meta;

    const int expert  = blockIdx.x;
    const int n0      = blockIdx.y * kCols;
    const int begin   = offsets[expert];
    const int end     = offsets[expert + 1];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rb      = warp >> 2;
    const int cb      = warp & 3;
    const int dn_bytes = bank_d.type_bytes;
    const int stages  = intermediate / kStage;

    for (int m0 = begin; m0 < end; m0 += kMaxPass * kRoutes) {
        const int passes = min(kMaxPass, (end - m0 + kRoutes - 1) / kRoutes);
        for (int i = threadIdx.x; i < kMaxPass * kRoutes; i += blockDim.x) {
            const int p     = i / kRoutes;
            const int r     = i - p * kRoutes;
            const int index = m0 + p * kRoutes + r;
            rt[i]           = index < end ? order[index] : 0;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[kMaxPass];
#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) { wmma::fill_fragment(c[p], 0.0f); }

        for (int st = 0; st < stages; ++st) {
            // One weight decode for every route pass of this super-pass: each thread takes one row
            // of the 64-column tile and decodes its 64-value stage (DT==3: one Q2_0 block;
            // DT==4: two IQ4_NL blocks, 36 B).
            for (int idx = threadIdx.x; idx < kCols; idx += blockDim.x) {
                const auto* src = expert_row(bank_d, expert, slice_base + n0 + idx) +
                                  std::size_t(st) * std::size_t(dn_bytes) *
                                      std::size_t(DT == 4 ? 2 : 1);
                float v[kStage];
                if constexpr (DT == 3) {
                    decode_q2_0(src, v);
                } else {
                    decode_iq4_nl(src, v);
                    decode_iq4_nl(src + 18, v + 32);
                }
                half* dst = wd16 + std::size_t(idx) * kStride;
#pragma unroll
                for (int i = 0; i < kStage; ++i) { dst[i] = __float2half(v[i]); }
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < kMaxPass; ++p) {
                if (p >= passes) { continue; }
                const int base = m0 + p * kRoutes;
                const int mc   = min(kRoutes, end - base);
                {
                    constexpr int kVec = kStage / 4;
                    const int groups   = mc * kVec;
                    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                        const int r = g / kVec;
                        const int q = g - r * kVec;
                        const bf16* src =
                            gated + std::size_t(rt[p * kRoutes + r]) * intermediate +
                            std::size_t(st) * kStage + q * 4;
                        const uint2 raw = *reinterpret_cast<const uint2*>(src);
                        const std::uint32_t lo = common::bf16x2_bits_to_f16x2_bits(raw.x);
                        const std::uint32_t hi = common::bf16x2_bits_to_f16x2_bits(raw.y);
                        *reinterpret_cast<uint2*>(xs + std::size_t(r) * kStride + q * 4) =
                            make_uint2(lo, hi);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                for (int kt = 0; kt < kStage / 16; ++kt) {
                    wmma::load_matrix_sync(af, xs + std::size_t(rb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::load_matrix_sync(bf, wd16 + std::size_t(cb) * 16 * kStride + kt * 16,
                                           kStride);
                    wmma::mma_sync(c[p], af, bf, c[p]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int p = 0; p < kMaxPass; ++p) {
            if (p >= passes) { continue; }
            const int base = m0 + p * kRoutes;
            const int mc   = min(kRoutes, end - base);
            float* tile    = reinterpret_cast<float*>(smem) + std::size_t(warp) * 256;
            wmma::store_matrix_sync(tile, c[p], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int r   = rb * 16 + i / 16;
                const int col = cb * 16 + i % 16;
                if (r >= mc) { continue; }
                contrib[std::size_t(rt[p * kRoutes + r]) * slice_cols + n0 + col] = tile[i];
            }
            __syncthreads();
        }
    }
    (void)top_k;
}

// ------------------------------------------------------------------------------------------------
// Epilogue: sum the route contributions in route order and add (or write) into the residual.
__global__ void down_reduce_kernel(const float* contrib, const float* coef, bf16* residual,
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

int g_grp_call_counter = 0;

template <int GT, int DT>
void launch_typed(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                  int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                  const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                  cudaStream_t stream) {
    const int tokens      = static_cast<int>(x.ne[1]);
    const int assignments = tokens * top_k;
    const int this_call = g_grp_call_counter++;
    const std::size_t total = grouped_prefill_workspace_bytes(top_k, intermediate, hidden, experts,
                                                             tokens);
    auto span = workspace.alloc_bytes(total, 256);
    auto* base = static_cast<std::byte*>(span.data);

    auto* offsets = reinterpret_cast<int*>(base);
    auto* cursor  = offsets + (experts + 1);
    auto* order   = cursor + (experts + 1);
    auto* gated   = reinterpret_cast<bf16*>(order + assignments);
    auto* contrib = reinterpret_cast<float*>(gated + std::size_t(assignments) * intermediate);

    const int slot_ints = 2 * (experts + 1) + assignments;
    (void)slot_ints;

    group_routes_kernel<<<1, 256, std::size_t(experts + 1) * sizeof(int), stream>>>(
        static_cast<const std::int32_t*>(ids.data), assignments, experts, offsets, cursor, order);
    // NINFER_MOE_ROUTESTATS=1: how many weight-decode super-passes the routing implies at a few
    // route caps. This decides whether a bigger chunk really halves the decode work: the count is
    // sum over experts of ceil(routes / cap), not one decode per expert, and the routing tail is
    // what made the single-chunk case cost more than its token count suggests (audit 188.1).
    static const bool route_stats = [] {
        const char* value = std::getenv("NINFER_MOE_ROUTESTATS");
        return value != nullptr && *value != '\0';
    }();
    if (route_stats) {
        static int stats_calls = 0;
        if (++stats_calls <= 4) {
            std::vector<int> off(experts + 1);
            (void)cudaStreamSynchronize(stream);
            (void)cudaMemcpy(off.data(), offsets, std::size_t(experts + 1) * sizeof(int),
                             cudaMemcpyDeviceToHost);
            int max_routes = 0, total_routes = 0;
            for (int e = 0; e < experts; ++e) {
                const int r = off[e + 1] - off[e];
                total_routes += r;
                if (r > max_routes) { max_routes = r; }
            }
            const auto decodes = [&](int cap) {
                int sum = 0;
                for (int e = 0; e < experts; ++e) {
                    const int r = off[e + 1] - off[e];
                    sum += (r + cap - 1) / cap;
                }
                return sum;
            };
            std::fprintf(stderr,
                         "[moe-routes] call=%d tokens=%d total=%d max=%d decodes@64=%d @128=%d "
                         "@256=%d @512=%d\n",
                         stats_calls - 1, tokens, total_routes, max_routes, decodes(64),
                         decodes(128), decodes(256), decodes(512));
            std::fflush(stderr);
        }
    }

    const auto* xb = static_cast<const bf16*>(x.data);
    const std::size_t x_col_elems = x.nb[1] / sizeof(bf16);
    static const bool mma16 = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_MMA16");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    static const bool mma16_rt = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_MMA16_RT");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    // Packed-code K-quant tensor-core gate/up (Q4_K/Q5_K), default off until the delivery gate
    // passes. Only the gate/up pass is new; the down pass stays on the mma16 path.
    static const bool kq_mma = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_KQ_MMA");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    static const bool mma16_rt64 = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_MMA16_RT64");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    static const bool mma16_rt32 = [] {
        const char* v = std::getenv("NINFER_GGML_GROUPED_MMA16_RT32");
        return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
    }();
    // Audit 232: the IQ expert banks (GT 6..10) are admitted only by grouped_prefill_supported with
    // NINFER_GGML_GROUPED_IQ=1; they always use the mma16 gate/up family (f16 weight/activation
    // operands, f32 accumulation) so the schedule switch stays as it is for the K-quant families.
    constexpr bool iq_gate = GT >= 6;
    const bool mma16_chain = mma16 || iq_gate;
    const int gate_smem = mma16_chain
                              ? (2 * kMchunk * (kBlock + 8) + 2 * 64 * (kBlock + 8)) *
                                        int(sizeof(half)) +
                                    (mma16_rt ? 2 * kRtMaxPass * kRtRoutes : 2 * kRtRoutes) *
                                        int(sizeof(int))
                              : (2 * kNtile * kTileStride + 2 * kMchunk * kTileStride) *
                                        int(sizeof(float)) +
                                    2 * kMchunk * int(sizeof(int));
    const int gate_optin = 101376;  // sm_89 maximum dynamic shared memory per block
    // NINFER_MOE_PREFILL_TIME=1: the grouped prefill layer's device time, split into gate/up and
    // down, read from launch-adjacent events. nsys distorts this run's sparse attention (audit
    // 185.2), and the MoE kernels are the budget that matters here, so the split is taken without
    // the profiler. Diagnostic only: no allocation, addressing or arithmetic changes.
    static const bool moe_time = [] {
        const char* value = std::getenv("NINFER_MOE_PREFILL_TIME");
        return value != nullptr && *value != '\0';
    }();
    cudaEvent_t moe_ev[3] = {nullptr, nullptr, nullptr};
    if (moe_time) {
        for (auto& ev : moe_ev) { (void)cudaEventCreate(&ev); }
        (void)cudaEventRecord(moe_ev[0], stream);
    }
    if (mma16_rt64 && intermediate % 32 == 0 && hidden % kBlock == 0) {
        static bool rt64_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_mma16_rt64_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, kq_gate_up_rt64_smem_bytes<GT>());
            return true;
        }();
        (void)rt64_attr;
        const dim3 grid(experts, intermediate / 32);
        gate_up_mma16_rt64_kernel<GT><<<grid, 256, kq_gate_up_rt64_smem_bytes<GT>(), stream>>>(
            xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden, intermediate,
            top_k);
    } else if (mma16_rt32 && intermediate % 32 == 0 && hidden % kBlock == 0) {
        static bool rt32_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_mma16_rt32_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, kq_gate_up_rt32_smem_bytes<GT>());
            return true;
        }();
        (void)rt32_attr;
        const dim3 grid(experts, intermediate / 32);
        gate_up_mma16_rt32_kernel<GT><<<grid, 128, kq_gate_up_rt32_smem_bytes<GT>(), stream>>>(
            xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden, intermediate,
            top_k);
    } else if (!iq_gate && kq_mma && intermediate % kKqCols == 0 && hidden % kBlock == 0) {
        static bool kq_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_kq_mma_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            return true;
        }();
        (void)kq_attr;
        const dim3 grid(experts, intermediate / kKqCols);
        gate_up_kq_mma_kernel<GT><<<grid, 256, kq_gate_up_smem_bytes<GT>(), stream>>>(
            xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden, intermediate,
            top_k);
    } else if (mma16_chain && intermediate % 64 == 0 && hidden % kBlock == 0) {
        static bool mma16_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_mma16_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            return true;
        }();
        (void)mma16_attr;
        if (mma16_rt) {
            static bool mma16_rt_attr = [] {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(&gate_up_mma16_rt_kernel<GT>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                return true;
            }();
            (void)mma16_rt_attr;
        }
        const dim3 grid(experts, intermediate / 64);
        if (mma16_rt) {
            static const int skip_decode_rt = [] {
                const char* v = std::getenv("NINFER_GGML_SKIP_DECODE");
                return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0 ? 1 : 0;
            }();
            gate_up_mma16_rt_kernel<GT><<<grid, 256, gate_smem, stream>>>(
                xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden,
                intermediate, top_k, skip_decode_rt);
        } else {
            gate_up_mma16_kernel<GT><<<grid, 256, gate_smem, stream>>>(
                xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden,
                intermediate, top_k);
        }
    } else if (intermediate % kNtile == 0 && hidden % kBlock == 0) {
        const dim3 grid(experts, intermediate / kNtile);
        const int debug_on = std::getenv("NINFER_GGML_GROUPED_VERIFY") != nullptr ? 1 : 0;
        int debug_expert = -1;
        if (debug_on != 0) {
            cudaMemcpy(&debug_expert, ids.data, sizeof(debug_expert), cudaMemcpyDeviceToHost);
        }
        static bool gate_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_grouped_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, gate_optin);
            return true;
        }();
        (void)gate_attr;
        gate_up_grouped_kernel<GT><<<grid, 256, gate_smem, stream>>>(
            xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden, intermediate,
            top_k, debug_expert, debug_on, this_call);
    } else {
        throw std::runtime_error("grouped prefill: unsupported hidden/intermediate width");
    }
    if (moe_time) { (void)cudaEventRecord(moe_ev[1], stream); }

    // NINFER_GGML_GROUPED_VERIFY=1: host reference for the first route's gate/up before the down
    // pass consumes them. Copies the encoded rows of the first route's expert and the first x
    // column back, recomputes swiglu(g)*u on the hos with the same block decoders, and prints the
    // first values side by side with `gated`.
    if (std::getenv("NINFER_GGML_GROUPED_VERIFY") != nullptr) {
        cudaStreamSynchronize(stream);
        std::int32_t route0_id = -1;
        cudaMemcpy(&route0_id, ids.data, sizeof(route0_id), cudaMemcpyDeviceToHost);
        std::vector<std::uint8_t> gbuf(std::size_t(intermediate) *
                                       std::size_t(banks.gate.row_bytes));
        std::vector<std::uint8_t> ubuf(std::size_t(intermediate) *
                                       std::size_t(banks.up.row_bytes));
        std::uint64_t gate_off = 0, up_off = 0;
        cudaMemcpy(&gate_off, banks.gate.offsets + route0_id, sizeof(gate_off),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(&up_off, banks.up.offsets + route0_id, sizeof(up_off),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(gbuf.data(), banks.gate.codes + gate_off, gbuf.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(ubuf.data(), banks.up.codes + up_off, ubuf.size(), cudaMemcpyDeviceToHost);
        std::vector<std::uint16_t> xcol(static_cast<std::size_t>(hidden), 0);
        cudaMemcpy(xcol.data(), x.data, xcol.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost);
        std::vector<std::uint16_t> gated0(static_cast<std::size_t>(intermediate), 0);
        cudaMemcpy(gated0.data(), gated, gated0.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost);
        const auto bf = [](std::uint16_t b) {
            std::uint32_t v = std::uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &v, sizeof(f));
            return f;
        };
        for (int n = 0; n < 4; ++n) {
            float g = 0.0f, u = 0.0f;
            for (int kb = 0; kb < hidden / 256; ++kb) {
                float gv[256], uv[256];
                core::decode_ggml_q4_k(
                    gbuf.data() + std::size_t(n) * banks.gate.row_bytes + kb * 144,
                    std::span<float>(gv, 256));
                core::decode_ggml_q4_k(
                    ubuf.data() + std::size_t(n) * banks.up.row_bytes + kb * 144,
                    std::span<float>(uv, 256));
                for (int i = 0; i < 256; ++i) {
                    const float xv = bf(xcol[std::size_t(kb) * 256 + i]);
                    g += gv[i] * xv;
                    u += uv[i] * xv;
                }
            }
            float wg0 = 0.0f, wg1 = 0.0f, wu0 = 0.0f;
            {
                float v[256];
                core::decode_ggml_q4_k(gbuf.data() + std::size_t(n) * banks.gate.row_bytes,
                                       std::span<float>(v, 256));
                wg0 = v[0];
                wg1 = v[1];
                core::decode_ggml_q4_k(ubuf.data() + std::size_t(n) * banks.up.row_bytes,
                                       std::span<float>(v, 256));
                wu0 = v[0];
            }
            float g_block0 = 0.0f;
            {
                float gv[256];
                core::decode_ggml_q4_k(gbuf.data() + std::size_t(n) * banks.gate.row_bytes,
                                       std::span<float>(gv, 256));
                for (int i = 0; i < 256; ++i) {
                    g_block0 += gv[i] * bf(xcol[std::size_t(i)]);
                }
            }
            const float ref = (g / (1.0f + std::exp(-g))) * u;
            std::fprintf(stderr,
                         "[grp-verify] call=%d e=%d n=%d ref=%.6g got=%.6g (g=%.6g u=%.6g wg0=%.6g wg1=%.6g "
                         "wu0=%.6g x0=%.6g)\n",
                         this_call, route0_id, n, double(ref), double(bf(gated0[std::size_t(n)])), double(g),
                         double(u), double(wg0), double(wg1), double(wu0), double(bf(xcol[0])));
            std::fprintf(stderr, "[grp-hostpart] call=%d n=%d g_block0=%.6g g_full=%.6g\n",
                         this_call, n, double(g_block0), double(g));
        }
        std::fflush(stderr);
    }

    const int slice_tiles = kDownSlice / kNtile;
    const int down_smem   = (kNtile * kTileStride + 2 * kMchunk * kTileStride) *
                                int(sizeof(float)) +
                        2 * kMchunk * int(sizeof(int));
    const int* coef_i = static_cast<const int*>(nullptr);
    (void)coef_i;
    const float* coef = static_cast<const float*>(coefficients.data);
    auto* residual    = static_cast<bf16*>(out.data);
    const std::size_t residual_col_elems = out.nb[1] / sizeof(bf16);
    for (int s = 0; s * kDownSlice < hidden; ++s) {
        const int slice_base = s * kDownSlice;
        const int slice_cols = std::min(kDownSlice, hidden - slice_base);
        const int tiles      = (slice_cols + kNtile - 1) / kNtile;
        (void)slice_tiles;
        if constexpr (DT >= 3) {
            // IQ down banks (audit 232): 64-value stages, one Q2_0 block or two IQ4_NL blocks.
            const int mma_tiles = (slice_cols + 63) / 64;
            const dim3 grid(experts, mma_tiles);
            const int iq_smem = (2 * kMchunk + 64) * (64 + 8) * int(sizeof(half)) +
                                kRtMaxPass * 2 * kMchunk * int(sizeof(int));
            down_mma16_iq_kernel<DT><<<grid, 256, iq_smem, stream>>>(
                gated, banks.down, order, offsets, contrib, intermediate, top_k, slice_base,
                slice_cols);
        } else if (mma16 && slice_cols % 64 == 0) {
            const int mma_tiles = slice_cols / 64;
            const dim3 grid(experts, mma_tiles);
            const int mma_smem = (2 * kMchunk * (kBlock + 8) + 64 * (kBlock + 8)) *
                                     int(sizeof(half)) +
                                 kRtMaxPass * 2 * kMchunk * int(sizeof(int));
            static bool down_mma_attr = [] {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(&down_mma16_kernel<DT>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                return true;
            }();
            (void)down_mma_attr;
            down_mma16_kernel<DT><<<grid, 256, mma_smem, stream>>>(
                gated, banks.down, order, offsets, contrib, intermediate, top_k, slice_base,
                slice_cols);
        } else {
            const dim3 grid(experts, tiles);
            static bool down_attr = [] {
                (void)cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(&down_grouped_kernel<DT>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                return true;
            }();
            (void)down_attr;
            down_grouped_kernel<DT><<<grid, 256, down_smem, stream>>>(
                gated, banks.down, order, offsets, contrib, hidden, intermediate, top_k,
                slice_base, slice_cols, tiles);
        }
        down_reduce_kernel<<<tokens, 256, 0, stream>>>(
            contrib, coef, residual, slice_cols, top_k, slice_base, hidden, residual_col_elems,
            mode == MoeEpilogue::AddResidual ? 1 : 0);
    }
    if (moe_time) {
        (void)cudaEventRecord(moe_ev[2], stream);
        (void)cudaEventSynchronize(moe_ev[2]);
        float gate_up_ms = 0.0f, down_ms = 0.0f;
        (void)cudaEventElapsedTime(&gate_up_ms, moe_ev[0], moe_ev[1]);
        (void)cudaEventElapsedTime(&down_ms, moe_ev[1], moe_ev[2]);
        static int moe_calls = 0;
        if (++moe_calls <= 96) {
            std::fprintf(stderr, "[moe-time] call=%d tokens=%d gate_up=%.3f ms down=%.3f ms\n",
                         moe_calls - 1, tokens, static_cast<double>(gate_up_ms),
                         static_cast<double>(down_ms));
            std::fflush(stderr);
        }
        for (auto& ev : moe_ev) { (void)cudaEventDestroy(ev); }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t grouped_prefill_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                            int tokens) {
    (void)hidden;
    const std::size_t assignments = std::size_t(top_k) * std::size_t(tokens);
    const std::size_t ints = 2 * (std::size_t(experts) + 1) + assignments;
    std::size_t bytes = ints * sizeof(int);
    bytes += assignments * std::size_t(intermediate) * sizeof(bf16);
    bytes += assignments * std::size_t(std::min(kDownSlice, hidden)) * sizeof(float);
    return (bytes + 255) & ~std::size_t(255);
}

bool grouped_prefill_supported(const ExpertBanks& banks, int hidden, int intermediate, int experts,
                               int top_k) {
    if (hidden % kBlock != 0 || intermediate % kNtile != 0) { return false; }
    const int gt = banks.gate.type;
    if (banks.up.type != gt) { return false; }
    const int dt = banks.down.type;
    // Audit 232: the Flash-Next IQ experts (gate/up IQ2_XXS..IQ3_S = 6..10, down Q2_0/IQ4_NL = 3/4)
    // are a separate, env-gated admission: NINFER_GGML_GROUPED_IQ=1, still behind
    // NINFER_GGML_GROUPED at the caller. Gate/up stage 256-value blocks (mma16 family) and the
    // dedicated down kernel steps 64-value stages, so the geometry is checked here. The K-quant
    // admission below is unchanged.
    if (gt >= 6 && gt <= 10 && (dt == 3 || dt == 4)) {
        static const bool iq_on = [] {
            const char* v = std::getenv("NINFER_GGML_GROUPED_IQ");
            return v != nullptr && *v != '\0' && std::strtol(v, nullptr, 10) != 0;
        }();
        return iq_on && intermediate % 64 == 0;
    }
    if (gt != 0 && gt != 1) { return false; }
    if (dt != 1 && dt != 2) { return false; }
    (void)experts;
    (void)top_k;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Prototype (audit 232): stage this layer's host-resident experts into a Device scratch arena before
// the grouped prefill kernels run. The kernels read `host_codes + host_offsets[e]` for those routes,
// and on this box that mapped alias measures ~8.6 GB/s while pinned host->Device DMA is closer to
// 20 GB/s, so 10.9% of the expert bytes (2.2 GiB per 4K chunk) dominate the prefill. Staging keeps
// the arithmetic identical (same bytes, same order) and only changes where the kernel reads them.
//   NINFER_GGML_PREFILL_STAGE=1 enables it; the scratch arena is allocated lazily and reused.
// ------------------------------------------------------------------------------------------------
namespace {

bool prefill_stage_on() {
    static const bool on = [] {
        const char* value = std::getenv("NINFER_GGML_PREFILL_STAGE");
        return value != nullptr && *value != '\0' && value[0] != '0';
    }();
    return on;
}

struct PrefillStageArena {
    void* base           = nullptr;
    std::size_t capacity = 0;
    std::uint64_t used   = 0;
    std::uint64_t* table = nullptr;   // scratch host_offsets table, one entry per expert
    std::uint64_t* mirror = nullptr;  // pinned host mirror of that table
    bool ready           = false;
    bool refused         = false;
};

PrefillStageArena& prefill_stage_arena() {
    static PrefillStageArena arena;
    return arena;
}

bool prefill_stage_ensure(PrefillStageArena& arena) {
    if (arena.ready) { return true; }
    if (arena.refused) { return false; }
    constexpr std::size_t kCapacity = std::size_t{160} << 20;
    constexpr std::size_t kTableBytes = std::size_t{1024} * sizeof(std::uint64_t) * 3;
    if (cudaMalloc(&arena.base, kCapacity) != cudaSuccess) {
        (void)cudaGetLastError();
        arena.refused = true;
        std::fprintf(stderr, "[stage] scratch arena refused (%.0f MiB) - staging off\n",
                     double(kCapacity) / 1048576.0);
        std::fflush(stderr);
        return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&arena.table), kTableBytes) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(arena.base);
        arena.base     = nullptr;
        arena.refused  = true;
        return false;
    }
    if (cudaMallocHost(reinterpret_cast<void**>(&arena.mirror), kTableBytes) != cudaSuccess) {
        (void)cudaGetLastError();
        arena.mirror = nullptr;
    }
    arena.capacity = kCapacity;
    arena.ready    = true;
    std::fprintf(stderr, "[stage] prefill expert staging on: %.0f MiB scratch\n",
                 double(kCapacity) / 1048576.0);
    std::fflush(stderr);
    return true;
}

// Stages one bank. Returns false when there is nothing to stage (no host leg, empty set, no room).
bool prefill_stage_bank(ExpertBank& bank, int experts, std::uint64_t& used, cudaStream_t stream) {
    if (!prefill_stage_on() || bank.host_flags == nullptr || bank.host_codes == nullptr ||
        bank.host_offsets == nullptr || bank.rows_per_expert <= 0 || bank.row_bytes <= 0) {
        return false;
    }
    auto& arena = prefill_stage_arena();
    if (!prefill_stage_ensure(arena)) { return false; }
    if (experts <= 0 || experts > 1024) { return false; }
    const std::size_t entry_bytes =
        std::size_t(bank.rows_per_expert) * std::size_t(bank.row_bytes);
    const std::uint64_t stride =
        bank.expert_stride != 0 ? bank.expert_stride : std::uint64_t(entry_bytes);
    // Read this layer's placement tables back once. Two small copies; the request already issued the
    // previous layer's kernels, so the only cost is the serialisation this prototype accepts.
    static thread_local std::vector<std::int32_t> flags;
    static thread_local std::vector<std::uint64_t> offsets;
    flags.resize(std::size_t(experts));
    offsets.resize(std::size_t(experts));
    if (cudaMemcpyAsync(flags.data(), bank.host_flags, std::size_t(experts) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaMemcpyAsync(offsets.data(), bank.host_offsets,
                        std::size_t(experts) * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return false; }
    std::uint32_t host_count = 0;
    for (int e = 0; e < experts; ++e) {
        if (flags[std::size_t(e)] != 0) { ++host_count; }
    }
    if (host_count == 0) { return false; }
    const std::uint64_t need = std::uint64_t(host_count) * stride;
    if (used + need > arena.capacity) { return false; }
    const std::uint8_t* scratch = static_cast<const std::uint8_t*>(arena.base) + used;
    const std::uint64_t base = used;
    used += need;
    std::vector<std::uint64_t> table(std::size_t(experts), 0);
    std::uint32_t k = 0;
    for (int e = 0; e < experts; ++e) {
        if (flags[std::size_t(e)] == 0) { continue; }
        table[std::size_t(e)] = std::uint64_t(k) * stride;
        const std::uint8_t* src = bank.host_codes + offsets[std::size_t(e)];
        if (cudaMemcpyAsync(const_cast<std::uint8_t*>(scratch) + std::uint64_t(k) * stride, src,
                            entry_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        ++k;
    }
    // The scratch table is a slice of the arena's table allocation; one per bank.
    static thread_local std::uint32_t table_slot = 0;
    std::uint64_t* table_device = arena.table + std::size_t(table_slot % 3) * std::size_t(experts);
    table_slot++;
    if (arena.mirror != nullptr) {
        std::memcpy(arena.mirror + (std::size_t(table_slot - 1) % 3) * std::size_t(experts),
                    table.data(), std::size_t(experts) * sizeof(std::uint64_t));
        if (cudaMemcpyAsync(table_device,
                            arena.mirror + (std::size_t(table_slot - 1) % 3) * std::size_t(experts),
                            std::size_t(experts) * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        if (cudaMemcpyAsync(table_device, table.data(),
                            std::size_t(experts) * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    (void)base;
    bank.host_codes   = scratch;
    bank.host_offsets = table_device;
    return true;
}

void prefill_stage_banks(ExpertBanks& banks, int experts, cudaStream_t stream) {
    if (!prefill_stage_on()) { return; }
    auto& arena = prefill_stage_arena();
    if (!prefill_stage_ensure(arena)) { return; }
    arena.used = 0;
    (void)prefill_stage_bank(banks.gate, experts, arena.used, stream);
    (void)prefill_stage_bank(banks.up, experts, arena.used, stream);
    (void)prefill_stage_bank(banks.down, experts, arena.used, stream);
}

} // namespace
    void launch_grouped_prefill(const Tensor& x, const ExpertBanks& banks_in, int hidden,
                              int intermediate, int experts, int top_k, MoeEpilogue mode,
                              const Tensor& ids, const Tensor& coefficients, Tensor& out,
                              MemoryArena& workspace, cudaStream_t stream) {
      // Host-resident routes read a Device staging copy when NINFER_GGML_PREFILL_STAGE is on; the
      // copy keeps the bytes and their order, so the arithmetic below is unchanged.
      ExpertBanks banks = banks_in;
      prefill_stage_banks(banks, experts, stream);
    if (std::getenv("NINFER_GGML_GROUPED_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[grp] hidden=%d tokens=%d x_ne=%lld x_nb1=%lld ids_nb1=%lld coef_nb1=%lld "
                     "out_nb1=%lld\n",
                     hidden, static_cast<int>(x.ne[1]), static_cast<long long>(x.ne[0]),
                     static_cast<long long>(x.nb[1]), static_cast<long long>(ids.nb[1]),
                     static_cast<long long>(coefficients.nb[1]),
                     static_cast<long long>(out.nb[1]));
        std::fprintf(stderr,
                     "[grp] gate type=%d rb=%d es=%llu off=%d host_off=%d hf=%d | up type=%d rb=%d | "
                     "down type=%d rb=%d es=%llu off=%d host_off=%d hf=%d mode=%d\n",
                     banks.gate.type, banks.gate.row_bytes,
                     static_cast<unsigned long long>(banks.gate.expert_stride),
                     banks.gate.offsets != nullptr, banks.gate.host_offsets != nullptr,
                     banks.gate.host_flags != nullptr, banks.up.type, banks.up.row_bytes,
                     banks.down.type, banks.down.row_bytes,
                     static_cast<unsigned long long>(banks.down.expert_stride),
                     banks.down.offsets != nullptr, banks.down.host_offsets != nullptr,
                     banks.down.host_flags != nullptr, static_cast<int>(mode));
        std::fflush(stderr);
    }
    if (!grouped_prefill_supported(banks, hidden, intermediate, experts, top_k)) {
        throw std::runtime_error("grouped prefill: unsupported expert encodings");
    }
    const int gt = banks.gate.type;
    const int dt = banks.down.type;
    // Audit 232: Flash-Next IQ expert banks. Both down types pair with every gate type in the v6
    // artifact, so the ten (gate, down) combinations are instantiated.
#define NINFER_GROUPED_IQ_LAUNCH(G, D)                                                           \
    launch_typed<G, D>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients, \
                       out, workspace, stream)
    if (gt >= 6 && gt <= 10 && (dt == 3 || dt == 4)) {
        if (dt == 3) {
            switch (gt) {
            case 6: NINFER_GROUPED_IQ_LAUNCH(6, 3); break;
            case 7: NINFER_GROUPED_IQ_LAUNCH(7, 3); break;
            case 8: NINFER_GROUPED_IQ_LAUNCH(8, 3); break;
            case 9: NINFER_GROUPED_IQ_LAUNCH(9, 3); break;
            default: NINFER_GROUPED_IQ_LAUNCH(10, 3); break;
            }
        } else {
            switch (gt) {
            case 6: NINFER_GROUPED_IQ_LAUNCH(6, 4); break;
            case 7: NINFER_GROUPED_IQ_LAUNCH(7, 4); break;
            case 8: NINFER_GROUPED_IQ_LAUNCH(8, 4); break;
            case 9: NINFER_GROUPED_IQ_LAUNCH(9, 4); break;
            default: NINFER_GROUPED_IQ_LAUNCH(10, 4); break;
            }
        }
        return;
    }
#undef NINFER_GROUPED_IQ_LAUNCH
    if (gt == 0 && dt == 1) {
        launch_typed<0, 1>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else if (gt == 0 && dt == 2) {
        launch_typed<0, 2>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else if (gt == 1 && dt == 1) {
        launch_typed<1, 1>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else {
        launch_typed<1, 2>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    }
}

} // namespace ninfer::ops::detail::ggml
