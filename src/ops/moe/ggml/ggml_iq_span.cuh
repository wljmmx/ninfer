#pragma once

// IQ block spans for the grouped-prefill mma16 kernels (audit 232).
//
// Flash-Next's routed experts are GGML i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), all
// 256-value blocks. The mma16 weight staging asks for one 64-value span of a block (two 32-value
// groups), four threads per row. These helpers decode exactly those two groups, in the same
// expression order as the host decode_ggml_iq* (core/ggml_dequant.h) and the device decode_iq*
// (ops/linear/ggml/ggml_block_decode.cuh): every float value is bit-identical to the whole-block
// decode, so the only rounding is the __float2half the tensor-core path applies afterwards.
//
// Kept in its own header so the decoder can be compared against the host reference without the
// grouped kernel TU (tests in .temp/iq3_grouped/test_iq_span.cu; host reference is the arbiter).

#include "ops/linear/ggml/ggml_block_decode.cuh"

#include <cstdint>

namespace ninfer::ops::detail::ggml {

__device__ __forceinline__ void iq2_xxs_group(const std::uint8_t* block, int group, float* out) {
    const float d = half_at(block);
    const std::uint8_t* aux8 = block + 2 + 8 * group;
    const std::uint32_t aux1 = load_u32(aux8 + 4);
    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    int o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t entry = kIq2xxsGrid[aux8[l]];
        const std::uint8_t signs = kIq2xsSigns[(aux1 >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 8; ++j) out[o + j] = db * grid8(entry, j) * sign_of(signs, j);
        o += 8;
    }
}

__device__ __forceinline__ void iq2_xs_group(const std::uint8_t* block, int group, float* out) {
    const float d = half_at(block);
    const std::uint8_t* qs = block + 2;
    const std::uint8_t* scales = block + 66;
    const float db[2] = {d * (0.5f + float(scales[group] & 0x0f)) * 0.25f,
                         d * (0.5f + float(scales[group] >> 4)) * 0.25f};
    int o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t w = load_u16(qs + 2 * (4 * group + l));
        const std::uint64_t e = kIq2xsGrid[w & 511u];
        const std::uint8_t signs = kIq2xsSigns[w >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) out[o + j] = db[l / 2] * grid8(e, j) * sign_of(signs, j);
        o += 8;
    }
}

__device__ __forceinline__ void iq2_s_group(const std::uint8_t* block, int group, float* out) {
    const float d = half_at(block);
    const std::uint8_t* qs = block + 2;
    const std::uint8_t* qh = block + 66;
    const std::uint8_t* scales = block + 74;
    const std::uint8_t* signs0 = qs + 32;
    const float db[2] = {d * (0.5f + float(scales[group] & 0x0f)) * 0.25f,
                         d * (0.5f + float(scales[group] >> 4)) * 0.25f};
    const std::uint8_t* q = qs + 4 * group;
    const std::uint8_t* s = signs0 + 4 * group;
    int o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t index =
            std::uint32_t(q[l]) | (std::uint32_t(qh[group] << (8 - 2 * l)) & 0x300u);
        const std::uint64_t e = kIq2sGrid[index];
#pragma unroll
        for (int j = 0; j < 8; ++j) out[o + j] = db[l / 2] * grid8(e, j) * sign_of(s[l], j);
        o += 8;
    }
}

__device__ __forceinline__ void iq3_xxs_group(const std::uint8_t* block, int group, float* out) {
    const float d = half_at(block);
    const std::uint8_t* qs = block + 2;
    const std::uint8_t* scales_and_signs = qs + 64;
    const std::uint32_t aux = load_u32(scales_and_signs + 4 * group);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const std::uint8_t* q = qs + 8 * group;
    int o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint8_t signs = kIq2xsSigns[(aux >> (7 * l)) & 127u];
        const std::uint32_t g1 = kIq3xxsGrid[q[2 * l + 0]];
        const std::uint32_t g2 = kIq3xxsGrid[q[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[o + j]     = db * grid4(g1, j) * sign_of(signs, j);
            out[o + j + 4] = db * grid4(g2, j) * sign_of(signs, j + 4);
        }
        o += 8;
    }
}

__device__ __forceinline__ void iq3_s_group(const std::uint8_t* block, int group, float* out) {
    const float d = half_at(block);
    const std::uint8_t* qs = block + 2;
    const std::uint8_t* qh = block + 66;
    const std::uint8_t* signs = block + 74;
    const std::uint8_t* scales = block + 106;
    const int pair = group & ~1;
    const int half = group & 1;
    const float db =
        d * float(1 + 2 * int(half == 0 ? (scales[pair / 2] & 0x0f) : (scales[pair / 2] >> 4)));
    const std::uint8_t* q = qs + 8 * pair + 8 * half;
    const std::uint8_t* s = signs + 4 * pair + 4 * half;
    const std::uint8_t h = qh[pair + half];
    int o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t i1 =
            std::uint32_t(q[2 * l + 0]) | (std::uint32_t(h << (8 - 2 * l)) & 256u);
        const std::uint32_t i2 =
            std::uint32_t(q[2 * l + 1]) | (std::uint32_t(h << (7 - 2 * l)) & 256u);
        const std::uint32_t g1 = kIq3sGrid[i1];
        const std::uint32_t g2 = kIq3sGrid[i2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[o + j]     = db * grid4(g1, j) * sign_of(s[l], j);
            out[o + j + 4] = db * grid4(g2, j) * sign_of(s[l], j + 4);
        }
        o += 8;
    }
}

// Decode span (0..3) of a 256-value block: values [64*span, 64*span+64) = groups 2*span, 2*span+1.
template <int TYPE>
__device__ __forceinline__ void decode_span_iq(const std::uint8_t* block, int span, float* out) {
    if constexpr (TYPE == 6) {
        iq2_xxs_group(block, 2 * span, out);
        iq2_xxs_group(block, 2 * span + 1, out + 32);
    } else if constexpr (TYPE == 7) {
        iq2_xs_group(block, 2 * span, out);
        iq2_xs_group(block, 2 * span + 1, out + 32);
    } else if constexpr (TYPE == 8) {
        iq2_s_group(block, 2 * span, out);
        iq2_s_group(block, 2 * span + 1, out + 32);
    } else if constexpr (TYPE == 9) {
        iq3_xxs_group(block, 2 * span, out);
        iq3_xxs_group(block, 2 * span + 1, out + 32);
    } else {
        iq3_s_group(block, 2 * span, out);
        iq3_s_group(block, 2 * span + 1, out + 32);
    }
}

} // namespace ninfer::ops::detail::ggml
