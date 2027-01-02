#pragma once

// Strata-style int8 decode of the Flash-Next IQ expert banks (P0, audit 233/234), and the pieces
// of its arithmetic contract: AB=80 activation layout, MAGIC-biased m16n8k32 / m16n8k16 int8 mma.
//
// The default token path already quantises activations per 32 values and decodes IQ codebooks to
// int8 weight codes (ledger 114/224/230). Strata's fused prompt-expert kernels do the same class
// of arithmetic with a 128x128/512-thread tile. This header is the one numerically-new primitive
// needed to port them: a 32-value sub-block's GGML bytes into its int8 codes q and its float
// scale(s), with the same bit-exact float values the host decode produces:
//
//     w = d_w * q        q = codebook entry with the sign applied (signed int8)
//     s0: scale for values 0..15, s1 for 16..31 (per16 types IQ2_XS / IQ2_S);
//         one scale per 32 for IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_NL, Q2_0.
//
// The scale values are llama.cpp's own: IQ2_XXS / IQ2_XS / IQ2_S d(2s+1)/8, IQ3_XXS d(2s+1)/4,
// IQ3_S d(1+2s), IQ4_NL / Q2_0 d (as written in Strata's moe_fused_iq.cu convert<WT>). The test
// `tests/ops/test_ggml_block_decode.cu` checks s0 * float(q) bitwise against the host reference
// decode_ggml_iq* on the real artifact fixtures, and `.temp/iq3_grouped/test_iq8_decode.cu` does
// the same on random blocks plus the AB=80 layout / MAGIC bias.
//
// Type ids are the same ggml indices the rest of the code uses (ggml_experts.cu type_index).

#include "ops/linear/ggml/ggml_block_decode.cuh"

#include <cstdint>

namespace ninfer::ops::detail::ggml::iq8 {

inline constexpr int kQ2_0    = 3;   // down
inline constexpr int kIQ4_NL  = 4;   // down
inline constexpr int kIQ2_XXS = 6;   // gate/up
inline constexpr int kIQ2_XS  = 7;
inline constexpr int kIQ2_S   = 8;
inline constexpr int kIQ3_XXS = 9;
inline constexpr int kIQ3_S   = 10;

inline constexpr int kAB      = 80;  // activation bytes per 64 values: 64 codes + 2 float scales + 8 spare
inline constexpr int kWLD     = 80;  // decoded weight row bytes per 64-value stage: 64 int8 + 16 pad
inline constexpr int kThreads = 512;
inline constexpr int kTileRows = 128;   // Strata ww=2: 16 warps -> 128 routed rows x 128 weight rows
inline constexpr int kWeightRows = 128;
inline constexpr int kRawWords = 5;     // uint32 raw words a 32-value sub-block's load holds

inline constexpr std::uint32_t kMagic = 0x4B400000u;  // bits of 1.5 * 2^23
inline constexpr float kMagicF = 12582912.0f;

__host__ __device__ constexpr bool per16(int t) { return t == kIQ2_XS || t == kIQ2_S; }

__host__ __device__ constexpr int block_bytes(int t) {
    return t == kIQ2_XXS ? 66 : t == kIQ2_XS ? 74 : t == kIQ2_S ? 82 : t == kIQ3_XXS ? 98
         : t == kIQ3_S ? 110 : 18;  // IQ4_NL and Q2_0 are both 18-byte blocks
}

// The codebook copy a kernel puts in shared memory (Strata grid_bytes).
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == kIQ2_XXS ? 256 * 8 : t == kIQ2_XS ? 512 * 8 : t == kIQ2_S ? 1024 * 8
         : t == kIQ3_XXS ? 256 * 4 : t == kIQ3_S ? 512 * 4 : 0;
}

// Strata's Q2_0-path permutation (unused by the native IQ layout below; kept because the Q2_0
// quantizer in moe_fused.cu uses it). The native IQ path stores its codes in natural order.
__host__ __device__ constexpr int perm32(int k) { return 8 * (k & 3) + 4 * (k >> 4) + ((k & 15) >> 2); }

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint16_t*>(p);
}
__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) {
    return ld16(p) | (ld16(p + 2) << 16);
}
__device__ __forceinline__ std::uint32_t ld32a(const std::uint8_t* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 3) == 0 ? *reinterpret_cast<const std::uint32_t*>(p)
                                                           : ld32(p);
}
__device__ __forceinline__ float half_at(std::uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
}

// llama.cpp's sign unpacking: 7 bits of signs; the 8th is their parity. The input may carry an
// unrelated bit 7 (the caller shifts a packed field): XORing the 8-bit parity into bit 7 makes
// the result the 7-bit field's own parity, independent of that bit.
__device__ __forceinline__ std::uint32_t unpack_ksigns(std::uint32_t v) {
    v &= 0xFF;
    const std::uint32_t p = __popc(v) & 1;
    return (v ^ (p << 7)) * 0x01010101u;
}

// Eight codebook bytes with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y.
__device__ __forceinline__ void signed8(std::uint32_t gx, std::uint32_t gy, std::uint32_t s,
                                        std::uint32_t& qx, std::uint32_t& qy) {
    const std::uint32_t m0 = __vcmpne4(s & 0x08040201u, 0);
    const std::uint32_t m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}

// Eight nibbles of q4 through the 16-entry int8 IQ4_NL table (4 words): low nibbles' values in
// .x, high nibbles' in .y.
__device__ __forceinline__ void table16(std::uint32_t q4, const std::uint32_t (&t)[4],
                                        std::uint32_t& lo, std::uint32_t& hi) {
    std::uint32_t tmp[2];
    const std::uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::uint32_t sh = 16 * i;
        const std::uint32_t l = __byte_perm(t[0], t[1], q4 >> sh);
        const std::uint32_t h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// The shared-memory int8 codebook for a type (nullptr for the table-based formats).
template <int T>
__device__ __forceinline__ const void* grid_src() {
    if constexpr (T == kIQ2_XXS) return kIq2xxsGrid;
    else if constexpr (T == kIQ2_XS) return kIq2xsGrid;
    else if constexpr (T == kIQ2_S) return kIq2sGrid;
    else if constexpr (T == kIQ3_XXS) return kIq3xxsGrid;
    else if constexpr (T == kIQ3_S) return kIq3sGrid;
    else return nullptr;
}

// IQ4_NL's 16-value table as 4 words (the natural order of kIq4nlValues).
__device__ __forceinline__ void iq4nl_kv(std::uint32_t (&kv)[4]) {
    kv[0] = kv[1] = kv[2] = kv[3] = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        kv[k >> 2] |= std::uint32_t(std::uint8_t(kIq4nlValues[k])) << (8 * (k & 3));
    }
}

// The raw words a 32-value sub-block's load stage holds. `bp` is the block base: the 256-value
// super-block for the IQ types (ib 0..7), the 64-value block for Q2_0 (ib 0..1), the 32-value
// block for IQ4_NL (ib ignored).
template <int T>
__device__ __forceinline__ void load_unit_words(const std::uint8_t* bp, int ib,
                                                std::uint32_t (&w)[kRawWords]) {
    if constexpr (T == kIQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == kIQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld16(bp) | (std::uint32_t(bp[66 + ib]) << 16);
    } else if constexpr (T == kIQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | (std::uint32_t(bp[66 + ib]) << 16) |
               (std::uint32_t(bp[74 + ib]) << 24);
    } else if constexpr (T == kIQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == kIQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | (std::uint32_t(bp[66 + ib]) << 16) |
               (std::uint32_t((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == kIQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else {  // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// The sub-block as 32 int8 (q[0..7] natural order: q[k] holds values 4k..4k+3, low byte first)
// and its scales s0 (values 0..15) / s1 (16..31). `grid` is grid_src<T>(); `kv` is iq4nl_kv().
template <int T>
__device__ __forceinline__ void convert_subblock(const std::uint32_t (&w)[kRawWords],
                                                 const void* grid, const std::uint32_t (&kv)[4],
                                                 std::uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (T == kIQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[2]) * float((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == kIQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const std::uint32_t sc = w[2] >> 16;
        s0 = d * float(2 * (sc & 15) + 1) * 0.125f;
        s1 = d * float(2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == kIQ2_S) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const std::uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e =
                g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const std::uint32_t sc = w[2] >> 24;
        s0 = d * float(2 * (sc & 15) + 1) * 0.125f;
        s1 = d * float(2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == kIQ3_XXS) {
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255;
            const std::uint32_t i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * float(2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == kIQ3_S) {
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(grid);
        const std::uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255;
            const std::uint32_t i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)],
                    g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * float(1 + 2 * (w[3] >> 24));
    } else if constexpr (T == kIQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = half_at(w[4]);
    } else {  // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const std::uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const std::uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const std::uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

// MAGIC-biased int8 mma: d already carries the C operand 0x4B400000, so
// dotf(d) = as_float(d) - 1.5*2^23 is the int32 dot as a float exactly (|dot| < 2^22).
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - kMagicF; }

// Turing (sm_75) has no INT8 tensor core: both int8 mma forms require sm_80 or higher.
// These IQ fused routes are sm_80+ performance paths; on the rtx2080ti target the dispatch
// must keep them off. The sm_75 form produces deterministic zeros rather than trapping: a
// volatile trap inside the unrolled inner loop blocks dead-code elimination and makes ptxas
// spend very long on these large MoE kernels, while zeroing the accumulator lets the compiler
// collapse the dead route. A route that is never dispatched is unaffected either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
__device__ __forceinline__ void mma32(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                      std::uint32_t b1) {
    (void)a; (void)b0; (void)b1;
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
}
__device__ __forceinline__ void mma16(int (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                      std::uint32_t b0) {
    (void)a0; (void)a1; (void)b0;
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
}
#else
__device__ __forceinline__ void mma32(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                      std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagic));
}
__device__ __forceinline__ void mma16(int (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                      std::uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(kMagic));
}
#endif

// One warp quantises 64 floats into one AB=80 block - Strata's native IQ quantizer
// (quant_act_nat_kernel, used by quantize_act_native), NOT the Q2_0 path's permuted one:
//   codes: out[lane] = q(values lane), out[32 + lane] = q(values 32+lane) in natural order,
//          q = clamp(round(x * 127 / amax), -127, 127), amax over the 32 values of each half,
//          non-finite inputs treated as 0;
//   scales: float4 at out+64 = {d0, d1, sum0, sum1}, d = amax/127, sum = the int32 code sums
//          (the code sums are read only by formats with a minimum - not the IQ types).
// The kernel reads the scales as float2 at out+64: .x = d0 (first 32 values), .y = d1 (second 32).
__device__ __forceinline__ void quantize_act_64_values(float v0, float v1, std::uint8_t* out,
                                                      int lane) {
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    const int q0 = (a0 > 0.0f && isfinite(a0))
                       ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0))))
                       : 0;
    const int q1 = (a1 > 0.0f && isfinite(a1))
                       ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1))))
                       : 0;
    int s0 = q0, s1 = q1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    out[lane]                       = std::uint8_t(std::int8_t(q0));
    out[32 + lane]                  = std::uint8_t(std::int8_t(q1));
    if (lane == 0) {
        *reinterpret_cast<float4*>(out + 64) =
            make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f,
                        isfinite(a1) ? a1 / 127.0f : 0.0f, float(s0), float(s1));
    }
}

__device__ __forceinline__ void quantize_act_64_warp(const float* x64, std::uint8_t* out,
                                                     int lane) {
    quantize_act_64_values(x64[lane], x64[32 + lane], out, lane);
}

} // namespace ninfer::ops::detail::ggml::iq8
