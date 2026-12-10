#pragma once

// The GGML encodings' quantised matvec: one warp per output row, one lane per 32-value group.
//
// A weight row is a run of encoded blocks; a lane owns whole 32-value groups, so the decode never
// materialises a block or an element array - it accumulates `dot(decode(group), x)` in registers and
// the warp reduces at the end. That is the decomposition strata uses for the same encodings
// (src/kernels/cuda/dequant_bf16.cu's `group32`, and llama.cpp's `vec_dot_*` in vecdotq.cuh), which
// keeps this kernel on a path the reference implementations already validated at scale.
//
// Invariants this file relies on:
//   * K is a multiple of 32, and every block's element count is a multiple of 32 (true for all the
//     types carried: 256-value super-blocks, Q2_0's 64, IQ4_NL's 32);
//   * a row's blocks are contiguous in GGUF order (n_in contiguous), which is how the container
//     stores them;
//   * the activation is BF16 [K, T] with x[k + t*D] the value for column t. Every activation value is
//     converted exactly once per row it takes part in - a lane's 32 values are its own group, not a
//     copy of another lane's.
//
// Numerics: the accumulation is binary32 in group order, like src/core/ggml_dequant.h followed by a
// float dot, so tests/ops/test_ggml_linear.cpp bounds it against that reference.

#include "core/ggml_types.h"
#include "ops/linear/ggml/ggml_block_decode.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::ggml {

__device__ __forceinline__ float bf(const __nv_bfloat16* x, int i) noexcept {
    return __bfloat162float(x[i]);
}

// The 32 activation values of one group, taken as 64 contiguous bytes rather than 32 two-byte reads.
//
// port (sm_89): the per-value load was this kernel family's largest stall. A lane owns a whole group,
// so adjacent lanes are 64 bytes apart; a two-byte load then asks for 32 separate sectors per
// instruction and delivers two bytes of each. Measured on the expert matvec: `short scoreboard` was
// 49% of stall cycles and the issue rate was 0.15 warps per scheduler. Four 16-byte loads cover the
// group in four instructions whose addresses are contiguous across the warp. Values and their order
// are unchanged, so every dot keeps the arithmetic and rounding it had - only the load is reshaped.
struct X32 {
    std::uint32_t w[16];
};

// The accuracy model for an int8 activation, i.e. the operand a DP4A dot would consume. A group's 32
// values are quantised to int8 against their largest magnitude (one scale per 32-value group, the way
// q8_1/q8_K do) and immediately dequantised back, so the dot arithmetic stays the shipped one and only
// the operand is rounded the way int8 rounds it. Flipping this to true and re-running the perplexity
// binary is how the cost of that rounding was measured before deciding whether to build the int8 path.
// It is false in every shipped build: a build that turns it on is slower and less accurate by design.
inline constexpr bool kActQ8Sim = false;

// Value `i` of a packed group: a BF16 is the top half of the float with the same bits.
__device__ __forceinline__ float bfw(const X32& x, int i) noexcept {
    const std::uint32_t word = x.w[i >> 1];
    return __uint_as_float((i & 1) != 0 ? (word & 0xffff0000u) : (word << 16));
}

__device__ __forceinline__ X32 load_x32_raw(const __nv_bfloat16* x) noexcept {
    const uint4* p = reinterpret_cast<const uint4*>(x);
    const uint4 a  = p[0];
    const uint4 b  = p[1];
    const uint4 c  = p[2];
    const uint4 d  = p[3];
    X32 xv{};
    xv.w[0]  = a.x; xv.w[1]  = a.y; xv.w[2]  = a.z; xv.w[3]  = a.w;
    xv.w[4]  = b.x; xv.w[5]  = b.y; xv.w[6]  = b.z; xv.w[7]  = b.w;
    xv.w[8]  = c.x; xv.w[9]  = c.y; xv.w[10] = c.z; xv.w[11] = c.w;
    xv.w[12] = d.x; xv.w[13] = d.y; xv.w[14] = d.z; xv.w[15] = d.w;
    return xv;
}

__device__ __forceinline__ X32 load_x32(const __nv_bfloat16* x) noexcept {
    X32 xv = load_x32_raw(x);
    if constexpr (kActQ8Sim) {
        float values[32];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            values[j] = bfw(xv, j);
            amax      = fmaxf(amax, fabsf(values[j]));
        }
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
        __nv_bfloat16 rounded[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float q = float(__float2int_rn(values[j] * inv)) * scale;
            rounded[j]    = __float2bfloat16(q);
        }
        return load_x32_raw(rounded);
    }
    return xv;
}

// One 32-value group of one encoded block, dotted against the group's 32 activation values.
template <int TYPE>
__device__ __forceinline__ float dot32(const std::uint8_t* block, int group_in_block,
                                       const X32& xw) {
    float acc = 0.0f;
    if constexpr (TYPE == 0) { // Q4_K
        const float d              = half_at(block);
        const float mn             = half_at(block + 2);
        const std::uint8_t* scales = block + 4;
        const int chunk            = group_in_block / 2;
        const bool high            = group_in_block % 2 != 0;
        int sc = 0, m = 0;
        scale_min_k4(2 * chunk + (high ? 1 : 0), scales, sc, m);
        const float dg        = d * float(sc), mg = mn * float(m);
        const std::uint8_t* q = block + 16 + 32 * chunk;
        // port (sm_89): the per-value affine transform is hoisted out of the loop. Summing
        // `code*x` and `x` separately and applying `dg` and `mg` once at the end is the same
        // arithmetic with two fewer operations a value: the loop body used to be
        // extract, int->float, multiply by dg, subtract mg, fma (six instructions), and is now
        // extract, int->float, fma, add (four).
        float acc_code = 0.0f;
        float acc_x    = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int code = high ? (q[l] >> 4) : (q[l] & 0x0f);
            const float xv = bfw(xw, l);
            acc_code       = fmaf(float(code), xv, acc_code);
            acc_x += xv;
        }
        acc = fmaf(dg, acc_code, -mg * acc_x);
    } else if constexpr (TYPE == 1) { // Q5_K
        const float d              = half_at(block);
        const float mn             = half_at(block + 2);
        const std::uint8_t* scales = block + 4;
        const std::uint8_t* qh     = block + 16;
        const int chunk            = group_in_block / 2;
        const bool high            = group_in_block % 2 != 0;
        int sc = 0, m = 0;
        scale_min_k4(2 * chunk + (high ? 1 : 0), scales, sc, m);
        const float dg         = d * float(sc), mg = mn * float(m);
        const std::uint8_t* ql = block + 48 + 32 * chunk;
        const int bit          = (1 << (2 * chunk)) << (high ? 1 : 0);
        // Same hoist as Q4_K: `(dg*code - mg) * x` becomes `dg*sum(code*x) - mg*sum(x)`.
        float acc_code = 0.0f;
        float acc_x    = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int code = (high ? (ql[l] >> 4) : (ql[l] & 0x0f)) + ((qh[l] & bit) ? 16 : 0);
            const float xv = bfw(xw, l);
            acc_code       = fmaf(float(code), xv, acc_code);
            acc_x += xv;
        }
        acc = fmaf(dg, acc_code, -mg * acc_x);
    } else if constexpr (TYPE == 2) { // Q6_K
        // The four sub-cases of a 32-value group differ only in where the low nibble and the
        // 2-bit high plane sit, and which of the two scale bytes applies. They used to be four
        // branches per element; the lanes of a warp hold different groups, so a warp with two
        // sub-cases present ran both bodies serially (measured: Q6_K rows ~311 GB/s against 905
        // GB/s for the K-quant mixes). The selectors below are the same cases as arithmetic, so
        // every element sees the same code, scale and fma as before.
        const float d          = half_at(block + 208);
        const int half_index   = group_in_block / 4;
        const int sub          = group_in_block % 4;
        const int ql_shift     = (sub >> 1) * 4;
        const int qh_shift     = 2 * sub;
        const std::uint8_t* ql = block + 64 * half_index + 32 * (sub & 1);
        const std::uint8_t* qh = block + 128 + 32 * half_index;
        const std::uint8_t* sc = block + 192 + 8 * half_index + 2 * sub;
        const float s0         = d * float(std::int8_t(sc[0]));
        const float s1         = d * float(std::int8_t(sc[1]));
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int code = int((ql[l] >> ql_shift) & 0x0f) | (((qh[l] >> qh_shift) & 3) << 4);
            acc = fmaf(s0 * float(code - 32), bfw(xw, l), acc);
        }
#pragma unroll
        for (int l = 16; l < 32; ++l) {
            const int code = int((ql[l] >> ql_shift) & 0x0f) | (((qh[l] >> qh_shift) & 3) << 4);
            acc = fmaf(s1 * float(code - 32), bfw(xw, l), acc);
        }
    } else if constexpr (TYPE == 3) { // Q2_0
        const float d = half_at(block);
        const int e0  = (group_in_block % 2) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e    = e0 + j;
            const int code = (block[2 + e / 4] >> ((e % 4) * 2)) & 3;
            acc            = fmaf((float(code) - 1.0f) * d, bfw(xw, j), acc);
        }
    } else if constexpr (TYPE == 4) { // IQ4_NL - one 32-value group per block
        const float d = half_at(block);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc = fmaf(d * float(kIq4nlValues[block[2 + j] & 0x0f]), bfw(xw, j), acc);
            acc = fmaf(d * float(kIq4nlValues[block[2 + j] >> 4]), bfw(xw, j + 16), acc);
        }
    } else if constexpr (TYPE == 5) { // IQ4_XS
        const float d            = half_at(block);
        const std::uint32_t high = load_u16(block + 2);
        const std::uint8_t* low  = block + 4;
        const int ls = int((low[group_in_block / 2] >> (4 * (group_in_block % 2))) & 0x0f) |
                       int(((high >> (2 * group_in_block)) & 3u) << 4);
        const float dl         = d * float(ls - 32);
        const std::uint8_t* qs = block + 8 + 16 * group_in_block;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc = fmaf(dl * float(kIq4nlValues[qs[j] & 0x0f]), bfw(xw, j), acc);
            acc = fmaf(dl * float(kIq4nlValues[qs[j] >> 4]), bfw(xw, j + 16), acc);
        }
    } else if constexpr (TYPE == 6) { // IQ2_XXS
        const float d            = half_at(block);
        const std::uint8_t* aux8 = block + 2 + 8 * group_in_block;
        const std::uint32_t aux1 = load_u32(aux8 + 4);
        const float db           = d * (0.5f + float(aux1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t entry = kIq2xxsGrid[aux8[l]];
            const std::uint8_t signs  = kIq2xsSigns[(aux1 >> (7 * l)) & 127u];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(signed_by(db * grid8(entry, j), signs, j), bfw(xw, 8 * l + j), acc);
        }
    } else if constexpr (TYPE == 7) { // IQ2_XS
        const float d              = half_at(block);
        const std::uint8_t* qs     = block + 2 + 8 * group_in_block;
        const std::uint8_t* scales = block + 66 + group_in_block;
        const float db[2] = {d * (0.5f + float(scales[0] & 0x0f)) * 0.25f,
                             d * (0.5f + float(scales[0] >> 4)) * 0.25f};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t w    = load_u16(qs + 2 * l);
            const std::uint64_t e    = kIq2xsGrid[w & 511u];
            const std::uint8_t signs = kIq2xsSigns[w >> 9];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(signed_by(db[l / 2] * grid8(e, j), signs, j), bfw(xw, 8 * l + j), acc);
        }
    } else if constexpr (TYPE == 8) { // IQ2_S
        const float d              = half_at(block);
        const std::uint8_t* qs     = block + 2 + 4 * group_in_block;
        const std::uint8_t* qh     = block + 66 + group_in_block;
        const std::uint8_t* signs0 = block + 34 + 4 * group_in_block;
        const std::uint8_t* scales = block + 74 + group_in_block;
        const float db[2] = {d * (0.5f + float(scales[0] & 0x0f)) * 0.25f,
                             d * (0.5f + float(scales[0] >> 4)) * 0.25f};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t index =
                std::uint32_t(qs[l]) | (std::uint32_t(qh[0] << (8 - 2 * l)) & 0x300u);
            const std::uint64_t e = kIq2sGrid[index];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(signed_by(db[l / 2] * grid8(e, j), signs0[l], j), bfw(xw, 8 * l + j),
                           acc);
        }
    } else if constexpr (TYPE == 9) { // IQ3_XXS
        const float d                        = half_at(block);
        const std::uint8_t* q                = block + 2 + 8 * group_in_block;
        const std::uint8_t* scales_and_signs = block + 66 + 4 * group_in_block;
        const std::uint32_t aux              = load_u32(scales_and_signs);
        const float db                       = d * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = kIq2xsSigns[(aux >> (7 * l)) & 127u];
            const std::uint32_t g1   = kIq3xxsGrid[q[2 * l + 0]];
            const std::uint32_t g2   = kIq3xxsGrid[q[2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(signed_by(db * grid4(g1, j), signs, j), bfw(xw, 8 * l + j), acc);
                acc = fmaf(signed_by(db * grid4(g2, j), signs, j + 4), bfw(xw, 8 * l + j + 4), acc);
            }
        }
    } else if constexpr (TYPE == 10) { // IQ3_S
        const float d              = half_at(block);
        const int pair             = group_in_block / 2;
        const int half             = group_in_block % 2;
        const std::uint8_t* q      = block + 2 + 8 * group_in_block;
        const std::uint8_t* signs  = block + 74 + 4 * group_in_block;
        const std::uint8_t* h      = block + 66 + group_in_block;
        const std::uint8_t* scales = block + 106 + pair;
        const float db =
            d * float(1 + 2 * int(half == 0 ? (scales[0] & 0x0f) : (scales[0] >> 4)));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t i1 =
                std::uint32_t(q[2 * l + 0]) | (std::uint32_t(h[0] << (8 - 2 * l)) & 256u);
            const std::uint32_t i2 =
                std::uint32_t(q[2 * l + 1]) | (std::uint32_t(h[0] << (7 - 2 * l)) & 256u);
            const std::uint32_t g1 = kIq3sGrid[i1];
            const std::uint32_t g2 = kIq3sGrid[i2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(signed_by(db * grid4(g1, j), signs[l], j), bfw(xw, 8 * l + j), acc);
                acc = fmaf(signed_by(db * grid4(g2, j), signs[l], j + 4), bfw(xw, 8 * l + j + 4),
                           acc);
            }
        }
    } else if constexpr (TYPE == 11) { // Q8_0: one fp16 scale a 32-value group
        const float d  = half_at(block);
        float acc_code = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            acc_code = fmaf(float(static_cast<std::int8_t>(block[2 + l])), bfw(xw, l), acc_code);
        }
        acc = d * acc_code;
    }
    return acc;
}

// One row's dot, computed by a single lane over every group. Used where a lane owns a whole row (the
// expert matvecs: 32 lanes then cover 32 different experts' rows at once).
template <int TYPE>
__device__ __forceinline__ float lane_dot(const std::uint8_t* row, const __nv_bfloat16* x, int k,
                                          int groups_per_block, int type_bytes) {
    const int groups = k / 32;
    float acc        = 0.0f;
    for (int group = 0; group < groups; ++group) {
        const std::uint8_t* block =
            row + std::size_t(group / groups_per_block) * std::size_t(type_bytes);
        acc += dot32<TYPE>(block, group % groups_per_block, load_x32(x + std::size_t(group) * 32));
    }
    return acc;
}

// One output row of one column, reduced across the warp. `weight` is the row's first encoded block.
template <int TYPE>
__device__ __forceinline__ float gemv_row(const std::uint8_t* weight, const __nv_bfloat16* x, int k,
                                          int groups_per_block, int type_bytes) {
    const int lane           = threadIdx.x & 31;
    const int groups_per_row = k / 32;
    float acc                = 0.0f;
    for (int group = lane; group < groups_per_row; group += 32) {
        const std::uint8_t* block_ptr =
            weight + std::size_t(group / groups_per_block) * std::size_t(type_bytes);
        acc += dot32<TYPE>(block_ptr, group % groups_per_block,
                           load_x32(x + std::size_t(group) * 32));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

} // namespace ninfer::ops::detail::ggml
