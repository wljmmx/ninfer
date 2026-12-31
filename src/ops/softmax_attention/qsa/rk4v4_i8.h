#pragma once

// Opt-in rk4v4 INT8 IMMA prompt-attention path: shared arithmetic core and environment policy.
//
// Status (2026-12-31): the arithmetic core below is implemented and host-tested; the CUDA kernel
// that consumes it is designed, not wired, in
//   docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md
// `NINFER_QSA_RK4V4_I8` is reserved: setting it makes the streamed launcher print one notice and
// keep the FP16 R0 path. Default is off; nothing in this header changes a launch.
//
// The header is deliberately CUDA-free so the host test
// (tests/ops/softmax_attention/qsa/test_qsa_rk4v4_i8.cpp) compiles the same formulas the kernel
// will run. Under nvcc the helpers are __host__ __device__; under a host compiler they are inline.
//
// The rk4v4 data face this mirrors (source of truth in parentheses):
//  * K and V codes are two's-complement int4, two per byte, dim 2k in the low nibble and dim
//    2k+1 in the high nibble (ops/kv_cache/rk4_codec.cuh rk4_pack / rk4_unpack).
//  * One IEEE FP16 scale per 64-dim group and token row; four scales per 256-dim row, in
//    scales[group] (prepare_cache.cuh store_rk_int4; the scale plane is 8 bytes per row).
//  * K is stored in the normalized Hadamard frame (prepare_cache.cuh rotates before quantizing;
//    attention rotates Q with normalized_hadamard_d256_inplace); V stays in the original frame.
//  * The attention scale 1/sqrt(256) = 1/16 is applied by the softmax state, so the arithmetic
//    below is the raw dot product, exactly like the FP16 kernel's `score`.
//
// Mapping to Strata 43a8c2095 (q4_0, INT8 m16n8k32): split2 quantization of Q and P, the exact
// int4->int8 widening, applying the group scales after the integer dot and the per-row PV
// normalization are the same ideas. The group width (64, not 32), the separate code/scale planes,
// the rotated K frame and the streamed slot addressing are rk4v4-specific and are described in
// the plan document.

#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#define NINFER_QSA_RK4V4_I8_HD __host__ __device__ __forceinline__
#else
#define NINFER_QSA_RK4V4_I8_HD inline
#endif

namespace ninfer::ops::detail::qsa::rk4v4_i8 {

inline constexpr int kHeadDim     = 256;
inline constexpr int kGroupDim    = 64;
inline constexpr int kGroups      = kHeadDim / kGroupDim;  // 4
inline constexpr int kKeyChunk    = 32;                    // keys per INT8 IMMA chunk (design)
inline constexpr int kQueryRows   = 16;   // m16 rows: the 12 query heads of a KV group padded to 16
inline constexpr float kSplit2Unit = 256.0f;
inline constexpr float kSplit2MaxCode = 127.0f;

// ---------------------------------------------------------------------------------------------
// Environment policy (host). NINFER_QSA_RK4V4_I8 follows Strata's flag_on() spelling: present,
// non-empty, and first character not one of 0/f/F/n/N enables the request. Reserved: see the
// file header - the request is reported once and the FP16 R0 path stays in use.
// ---------------------------------------------------------------------------------------------
inline bool rk4v4_i8_requested() noexcept {
    const char* value = std::getenv("NINFER_QSA_RK4V4_I8");
    if (value == nullptr || *value == '\0') { return false; }
    return value[0] != '0' && value[0] != 'f' && value[0] != 'F' && value[0] != 'n' &&
           value[0] != 'N';
}

// ---------------------------------------------------------------------------------------------
// Codec helpers
// ---------------------------------------------------------------------------------------------

// Four signed bytes (each in [-128,127]) into one 32-bit word, byte 0 = first value.
NINFER_QSA_RK4V4_I8_HD std::uint32_t pack4(int a, int b, int c, int d) {
    return (static_cast<std::uint32_t>(a) & 0xffu) |
           ((static_cast<std::uint32_t>(b) & 0xffu) << 8) |
           ((static_cast<std::uint32_t>(c) & 0xffu) << 16) |
           ((static_cast<std::uint32_t>(d) & 0xffu) << 24);
}

// One packed 32-bit word = 8 rk4v4 dims (byte k: low nibble = dim 2k, high nibble = dim 2k+1),
// decoded to signed int. The int4 -> int8 widening is exact, so the INT8 IMMA sees the stored
// code without any scale applied yet. -8 is representable but rk4_quant_code clamps to [-7, 7].
NINFER_QSA_RK4V4_I8_HD void unpack_int4x8(std::uint32_t packed, int out[8]) {
    for (int k = 0; k < 4; ++k) {
        const int byte = static_cast<int>((packed >> (8 * k)) & 0xffu);
        int low        = byte & 0x0f;
        int high       = (byte >> 4) & 0x0f;
        if (low >= 8) { low -= 16; }
        if (high >= 8) { high -= 16; }
        out[2 * k]     = low;
        out[2 * k + 1] = high;
    }
}

// One 64-dim K/V group is 32 stored bytes = 8 words in dim order (word w = dims 8w..8w+7).
NINFER_QSA_RK4V4_I8_HD void unpack_group(const std::uint32_t words[8], int codes[kGroupDim]) {
    for (int w = 0; w < 8; ++w) {
        int chunk[8];
        unpack_int4x8(words[w], chunk);
        for (int e = 0; e < 8; ++e) { codes[8 * w + e] = chunk[e]; }
    }
}

// ---------------------------------------------------------------------------------------------
// split2: the exact 16-bit signed split of Strata 43a8c2095 (qsa_prompt_attn.cu split2/join2).
// For |x| <= 127: X = rint(x * 256) lies in [-32512, 32512]; hi = round(X / 256) and
// lo = X - 256*hi both fit [-128, 127], and join2(hi, lo) reconstructs X / 256.
// ---------------------------------------------------------------------------------------------
NINFER_QSA_RK4V4_I8_HD float round_to_nearest(float x) {
#if defined(__CUDACC__)
    return rintf(x);
#else
    return std::rint(x);
#endif
}

NINFER_QSA_RK4V4_I8_HD void split2(float x, int& hi, int& lo) {
    int scaled = static_cast<int>(round_to_nearest(x * kSplit2Unit));
    if (scaled > 32512) { scaled = 32512; }
    if (scaled < -32512) { scaled = -32512; }
    hi = (scaled + 128) >> 8;
    lo = scaled - (hi << 8);
}

NINFER_QSA_RK4V4_I8_HD float join2(int hi, int lo) {
    return static_cast<float>(hi) + static_cast<float>(lo) * (1.0f / 256.0f);
}

// ---------------------------------------------------------------------------------------------
// QK: Q is quantized per (query row, 64-dim group). hi_words/lo_words hold 16 words of four
// logically ordered dims each; `inv = group_max / 127` is the dequantization factor.
// ---------------------------------------------------------------------------------------------
NINFER_QSA_RK4V4_I8_HD void quantize_q_group(const float q[kGroupDim], std::uint32_t hi_words[16],
                                              std::uint32_t lo_words[16], float& inv) {
    float mx = 0.0f;
    for (int d = 0; d < kGroupDim; ++d) {
        const float a = q[d] < 0.0f ? -q[d] : q[d];
        if (a > mx) { mx = a; }
    }
    const float up = mx > 0.0f ? kSplit2MaxCode / mx : 0.0f;
    inv            = mx > 0.0f ? mx / kSplit2MaxCode : 0.0f;
    for (int w = 0; w < 16; ++w) {
        int h[4], l[4];
        for (int e = 0; e < 4; ++e) { split2(q[4 * w + e] * up, h[e], l[e]); }
        hi_words[w] = pack4(h[0], h[1], h[2], h[3]);
        lo_words[w] = pack4(l[0], l[1], l[2], l[3]);
    }
}

// Exact int32 dot of the two split2 Q words against one K group (the int8 codes produced by
// unpack_group): what the hi and lo m16n8k32 IMMA instructions accumulate for one
// (query row, key row, group). int32 addition is associative, so this scalar sum is
// bit-identical to the tensor core's result for the same operands.
NINFER_QSA_RK4V4_I8_HD void qk_group_dot(const std::uint32_t hi_words[16],
                                          const std::uint32_t lo_words[16],
                                          const std::uint32_t k_words[8], std::int32_t& hi_dot,
                                          std::int32_t& lo_dot) {
    int codes[kGroupDim];
    unpack_group(k_words, codes);
    std::int32_t hi_sum = 0, lo_sum = 0;
    for (int d = 0; d < kGroupDim; ++d) {
        const int word  = d >> 2;
        const int shift = 8 * (d & 3);
        const int h =
            static_cast<int>(static_cast<std::int8_t>((hi_words[word] >> shift) & 0xffu));
        const int l =
            static_cast<int>(static_cast<std::int8_t>((lo_words[word] >> shift) & 0xffu));
        hi_sum += h * codes[d];
        lo_sum += l * codes[d];
    }
    hi_dot = hi_sum;
    lo_dot = lo_sum;
}

// One 64-dim group's contribution to the raw QK score: the IMMA integer sums are joined back to
// the 16-bit value, then dequantized by the Q group factor and the key row's group scale.
NINFER_QSA_RK4V4_I8_HD float qk_group_score(const std::uint32_t hi_words[16],
                                             const std::uint32_t lo_words[16],
                                             const std::uint32_t k_words[8], float inv,
                                             float k_scale) {
    std::int32_t hi_dot = 0, lo_dot = 0;
    qk_group_dot(hi_words, lo_words, k_words, hi_dot, lo_dot);
    return join2(hi_dot, lo_dot) * inv * k_scale;
}

// ---------------------------------------------------------------------------------------------
// PV: per query row, per 32-key chunk, per 64-dim output group.
//   p[j]       : the online-softmax weight of key j (unnormalized, already relative to the
//                running maximum);
//   v_scale[j] : the V group scale (FP16 value) of key row j for THIS 64-dim group;
//   v_codes    : keys x 64 int8 V codes of this group, row-major.
// The A operand is a_j = p[j] * v_scale[j]; the row's split2 normalization uses the chunk's
// max|a_j| (the kernel shuffles it across the 4 lanes that hold one row's 32 k values), so this
// reference uses the same max over j. out[d] is the dequantized integer sum, still unnormalized
// by the softmax sum and before the alpha rescale of the earlier chunks' accumulators.
// ---------------------------------------------------------------------------------------------
NINFER_QSA_RK4V4_I8_HD void pv_group(const float* p, const float* v_scale, const int* v_codes,
                                      int keys, float out[kGroupDim]) {
    float mx = 0.0f;
    for (int j = 0; j < keys; ++j) {
        const float a = p[j] * v_scale[j];
        const float m = a < 0.0f ? -a : a;
        if (m > mx) { mx = m; }
    }
    const float up  = mx > 0.0f ? kSplit2MaxCode / mx : 0.0f;
    const float inv = mx > 0.0f ? mx / kSplit2MaxCode : 0.0f;
    int a_hi[32], a_lo[32];
    for (int j = 0; j < keys; ++j) { split2(p[j] * v_scale[j] * up, a_hi[j], a_lo[j]); }
    for (int d = 0; d < kGroupDim; ++d) {
        std::int32_t hi_sum = 0, lo_sum = 0;
        for (int j = 0; j < keys; ++j) {
            const int code = v_codes[j * kGroupDim + d];
            hi_sum += a_hi[j] * code;
            lo_sum += a_lo[j] * code;
        }
        out[d] = join2(hi_sum, lo_sum) * inv;
    }
}

} // namespace ninfer::ops::detail::qsa::rk4v4_i8
