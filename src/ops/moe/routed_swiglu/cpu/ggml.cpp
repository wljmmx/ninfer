// The GGML expert banks on the CPU half of a split layer.
//
// The split path gives one share of a layer's routes to the Device and the rest to the Host. The
// Device half now reads the stored blocks directly (ops/moe/ggml/ggml_experts.cu); this is the same
// arithmetic on the Host, written against core/ggml_dequant.h so both halves decode one specification.
//
// It is deliberately plain C++: the share is a fraction of one layer's routes, and the point here is
// that the layer runs at all and agrees with the Device half. A vectorised version belongs beside the
// existing AVX kernels, not in place of correctness.

#include "ops/moe/kernels/cpu/invocation.h"
#include "ops/moe/routed_swiglu/cpu/dispatch.h"

#include "core/ggml_dequant.h"
#include "core/ggml_types.h"

#include <cuda_bf16.h>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail::moe_routed_cpu {
namespace {

using core::decode_ggml;

// port (sm_89): one decoded block dotted with one activation slice. AVX2 is used when the translation
// unit is built with it (the tree's AVX kernels are), and the scalar form is kept so the file still
// compiles and runs where it is not. BF16 is widened by the shift the format defines, which is what
// `__bfloat162float` does for the finite values an activation carries.
using DecodeFn = void (*)(const std::uint8_t*, std::span<float>);

// The one place the format-to-decoder table lives, so the fused helpers cannot drift from each other.
inline DecodeFn decoder(QType format) {
    switch (format) {
    case QType::GGML_Q4_K: return core::decode_ggml_q4_k;
    case QType::GGML_Q5_K: return core::decode_ggml_q5_k;
    case QType::GGML_Q6_K: return core::decode_ggml_q6_k;
    case QType::GGML_Q2_0: return core::decode_ggml_q2_0;
    case QType::GGML_IQ4_NL: return core::decode_ggml_iq4_nl;
    case QType::GGML_IQ4_XS: return core::decode_ggml_iq4_xs;
    case QType::GGML_IQ2_XXS: return core::decode_ggml_iq2_xxs;
    case QType::GGML_IQ2_XS: return core::decode_ggml_iq2_xs;
    case QType::GGML_IQ2_S: return core::decode_ggml_iq2_s;
    case QType::GGML_IQ3_XXS: return core::decode_ggml_iq3_xxs;
    case QType::GGML_IQ3_S: return core::decode_ggml_iq3_s;
    default: throw std::invalid_argument("routed_swiglu CPU: not a GGML block bank");
    }
}

inline float block_dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__) || defined(_M_AVX2)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    alignas(32) float lane[8];
    _mm256_store_ps(lane, acc);
    float sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; i < n; ++i) { sum += a[i] * b[i]; }
    return sum;
#else
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) { acc += a[i] * b[i]; }
    return acc;
#endif
}

// ---------------------------------------------------------------------------------------------------
// A8 (int8 activation) — the form Strata uses, and the reason its CPU half is a class faster than the
// float reference here. `iq_avx2_rows.inl` in strata-official: the weight grids stay UNSIGNED and the
// ±1 sign is applied to the ACTIVATION, so `maddubs` takes a u8 grid side and an s8 activation side and
// thirty-two weights leave in one instruction. That is only available when both halves work in int8:
// ours takes BF16 activations on the device (`ggml_experts.cu: warp_row_dot(const __nv_bfloat16* x)`),
// so this path is gated behind NINFER_MOE_A8 and is off by default — turning it on makes the two halves
// agree only once the device side is flipped too, and it costs precision (int8 activations have 127
// levels; the tree measured that on the CPU half at 9.08e-3 against an FP64 oracle).

inline const std::int8_t* sign_table() {
    static const auto table = [] {
        static std::int8_t bytes[128][8];
        for (int mask = 0; mask < 128; ++mask) {
            for (int j = 0; j < 8; ++j) { bytes[mask][j] = ((mask >> j) & 1) ? -1 : 1; }
        }
        return &bytes[0][0];
    }();
    return table;
}

// One q8 scale per 256 values, laid out exactly like ggml's block_q8_K: the block scale is the
// quantisation step of its own 256 values, so a weight block's float scale and this one multiply.
inline void quantise_q8(const std::uint16_t* x, int n, float* scale, std::int8_t* qs) {
    for (int b = 0; b * 256 < n; ++b) {
        const int begin = b * 256;
        const int end   = std::min(n, begin + 256);
        float amax      = 0.0f;
        for (int i = begin; i < end; ++i) {
            const auto bits = x[i];
            amax = std::max(amax, std::fabs(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits))));
        }
        const float d   = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = begin; i < end; ++i) {
            const auto bits = x[i];
            const float v   = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
            qs[i] = static_cast<std::int8_t>(std::lrint(v * inv));
        }
        for (int i = end; i < begin + 256; ++i) { qs[i] = 0; }
        scale[b] = d;
    }
}

// IQ2_XXS (66 B) and IQ2_XS (74 B) against a quantised activation. Both are 8 sub-blocks of 32 values;
// each sub-block is four 8-value grids. The whole expert path on this artifact is these two formats
// (entry sizes divide to 2.07 and 2.32 bits per weight), so the down matrix's IQ4_NL stays on the
// float leg for now.
inline float a8_row_dot(const WeightBankView& bank, std::uint32_t expert, std::uint64_t row_bytes,
                        std::size_t row, const float* act_scale, const std::int8_t* act_q) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
    const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
    const auto format = bank.layout.format;
    const bool xxs    = format == QType::GGML_IQ2_XXS;
    const int blocks  = static_cast<int>(bank.layout.columns) / 256;
    const auto* signs = sign_table();
    float acc         = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * (xxs ? 66u : 74u);
        const float dw          = core::detail::half_at(blk);
        const std::uint8_t* qs  = blk + 2;
        const std::int8_t* act  = act_q + 256 * b;
        float block_sum         = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            // IQ2_XXS: four 7-bit sign indices and a 4-bit scale live in one u32 after each four grids.
            // IQ2_XS: each grid carries its own u16 (9-bit index + 7-bit sign) and the sub-block's two
            // scales are the nibbles of one byte.
            std::uint8_t masks[4];
            float db[2] = {0.0f, 0.0f};
            if (xxs) {
                const std::uint32_t aux = core::detail::load_u32(qs + 8 * ib + 4);
                for (int l = 0; l < 4; ++l) { masks[l] = core::kIq2xsSigns[(aux >> (7 * l)) & 127u]; }
                db[0] = db[1] = dw * (0.5f + float(aux >> 28)) * 0.25f;
            } else {
                for (int l = 0; l < 4; ++l) {
                    const std::uint16_t w = core::detail::load_u16(qs + 2 * (4 * ib + l));
                    masks[l]              = core::kIq2xsSigns[w >> 9];
                }
                const std::uint8_t sc = qs[64 + ib];
                db[0] = dw * (0.5f + float(sc & 0x0f)) * 0.25f;
                db[1] = dw * (0.5f + float(sc >> 4)) * 0.25f;
            }
            std::int32_t half_sum[2] = {0, 0};
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t grid = xxs ? core::kIq2xxsGrid[qs[8 * ib + l]]
                                               : core::kIq2xsGrid[core::detail::load_u16(qs + 2 * (4 * ib + l)) & 511u];
                const __m128i g8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&grid));
                const __m128i sgn = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(signs + masks[l] * 8));
                const __m128i av  = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(act + 32 * ib + 8 * l));
                const __m128i prod = _mm_maddubs_epi16(g8, _mm_sign_epi8(av, sgn));
                const __m128i sum32 = _mm_madd_epi16(prod, _mm_set1_epi16(1));
                half_sum[l / 2] += _mm_cvtsi128_si32(sum32) + _mm_extract_epi32(sum32, 1) +
                                   _mm_extract_epi32(sum32, 2) + _mm_extract_epi32(sum32, 3);
            }
            block_sum += float(half_sum[0]) * db[0] + float(half_sum[1]) * db[1];
        }
        acc += block_sum * act_scale[b];
    }
    return acc;
#else
    (void)bank; (void)expert; (void)row_bytes; (void)row; (void)act_scale; (void)act_q;
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
#endif
}

// IQ4_NL against a quantised activation, following strata's `iq4nl_rows` (iq_avx1.cpp:312-345) exactly:
// the activation here is block_q8_0 - ONE SCALE PER 32 VALUES, not the q8_K per-256 form the gate/up
// formats take. That granularity is the point: the down projection's operand is the SwiGLU product,
// whose range moves between neighbouring 32-value groups, and a single 256-value scale quantises it
// far too coarsely. Getting this wrong is what moved the golden at token twelve.
//
// The codebook is a 16-entry LUT and a nibble is its index, so `pshufb` reads all sixteen in one
// instruction; |w| goes in as maddubs' unsigned side and the weight's sign rides on the activation.
inline float a8_down_dot(const WeightBankView& bank, std::uint32_t expert, std::uint64_t row_bytes,
                         std::size_t row, const float* act_scale, const std::int8_t* act_q) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
    const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
    const int columns = static_cast<int>(bank.layout.columns);
    const int blocks  = columns / 32;
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(core::kIq4nlValues));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    const __m128i ones16 = _mm_set1_epi16(1);
    __m128 acc           = _mm_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * 18u;
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i v0   = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4b));
        const __m128i v1   = _mm_shuffle_epi8(values,
                                             _mm_and_si128(_mm_srli_epi16(bits, 4), m4b));
        const __m128i mag0 = _mm_sign_epi8(v0, v0);   // |w|: maddubs' unsigned operand
        const __m128i mag1 = _mm_sign_epi8(v1, v1);
        const __m128i a0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act_q + 32 * b));
        const __m128i a1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act_q + 32 * b + 16));
        const __m128i p0 =
            _mm_madd_epi16(_mm_maddubs_epi16(mag0, _mm_sign_epi8(a0, v0)), ones16);
        const __m128i p1 =
            _mm_madd_epi16(_mm_maddubs_epi16(mag1, _mm_sign_epi8(a1, v1)), ones16);
        const __m128 f =
            _mm_add_ps(_mm_cvtepi32_ps(p0), _mm_cvtepi32_ps(p1));
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(core::detail::half_at(blk) * act_scale[b]), f));
    }
    alignas(16) float lane[4];
    _mm_store_ps(lane, acc);
    return (lane[0] + lane[1]) + (lane[2] + lane[3]);
#else
    (void)bank; (void)expert; (void)row_bytes; (void)row; (void)act_scale; (void)act_q;
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
#endif
}

// block_q8_0's quantiser: one scale per 32 values. The down formats take this; the gate/up formats
// take `quantise_q8` below (one per 256).
inline void quantise_q8_0(const float* x, int n, float* scale, std::int8_t* qs) {
    for (int b = 0; b * 32 < n; ++b) {
        const int begin = b * 32;
        const int end   = std::min(n, begin + 32);
        float amax      = 0.0f;
        for (int i = begin; i < end; ++i) { amax = std::max(amax, std::fabs(x[i])); }
        const float d   = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = begin; i < end; ++i) {
            qs[i] = static_cast<std::int8_t>(std::lrint(x[i] * inv));
        }
        scale[b] = d;
    }
}

// The down projection's operand is FP32 (`product`), so it needs its own quantiser. Same layout as
// `quantise_q8`: one scale per 256 values. The padding stops at `n`: 640 columns is two and a half
// 256-value blocks, and zeroing the last block out to 768 wrote 128 bytes past a 640-byte buffer -
// which is exactly the STATUS_HEAP_CORRUPTION the down leg died with. Nothing reads past `n` (the
// IQ4_NL leg walks 32-value blocks up to `columns`), so the tail is left as it is.
inline void quantise_q8_f32(const float* x, int n, float* scale, std::int8_t* qs) {
    for (int b = 0; b * 256 < n; ++b) {
        const int begin = b * 256;
        const int end   = std::min(n, begin + 256);
        float amax      = 0.0f;
        for (int i = begin; i < end; ++i) { amax = std::max(amax, std::fabs(x[i])); }
        const float d   = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = begin; i < end; ++i) {
            qs[i] = static_cast<std::int8_t>(std::lrint(x[i] * inv));
        }
        scale[b] = d;
    }
}

inline float block_dot(const float* a, const std::uint16_t* b, int n) {
#if defined(__AVX2__) || defined(_M_AVX2)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256 as_float =
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), as_float, acc);
    }
    alignas(32) float lane[8];
    _mm256_store_ps(lane, acc);
    float sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; i < n; ++i) {
        const auto bits = b[i];
        sum += a[i] * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
    }
    return sum;
#else
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        const auto bits = b[i];
        acc += a[i] * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
    }
    return acc;
#endif
}

// The profile is fixed by the policy, so its numbers are template parameters and the ShapePolicy
// stays the two free functions the dispatch table expects.
template <int TopK, int Intermediate, int Hidden>
struct GgmlLayer {
    static std::size_t capacity(int /*tokens*/) {
        // Two decoded rows of the reduction width plus one row of products. Allocated once per call
        // and reused across tokens and routes.
        return (std::size_t(2) * std::size_t(Hidden) + std::size_t(Intermediate)) * sizeof(float) +
               256;
    }

    static float dot(const float* a, const std::uint16_t* b, int n) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            const auto bits = b[i];
            const float value =
                __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
            acc += a[i] * value;
        }
        return acc;
    }

    // port (sm_89): the fused row dot. The reference decoded a whole row into FP32 and then walked it
    // again - 2560 floats of scratch per row, 3840 rows an expert, so about 39 MB of traffic to
    // multiply 0.55 MB of weights, and every element went through a scalar BF16 convert. Decoding one
    // 256-value block into a 1 KB stack buffer and multiplying it there keeps the buffer in L1 and
    // lets AVX2 do eight lanes at a time, which is the difference between 4.5 ms and tens of
    // microseconds an expert.
    //
    // The block chain is still accumulated in order, so only the reduction INSIDE a block is
    // reassociated. That is a rounding difference, not a specification one: this path is off by
    // default (the CPU half is never armed), and the golden gate is what decides whether it stands.
    static float fused_dot(const WeightBankView& bank, std::uint32_t expert,
                           std::uint64_t row_bytes, std::size_t row,
                           const std::uint16_t* x) {
        const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
        const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
        const auto geometry = core::ggml_block_geometry(bank.layout.format);
        const auto decode   = decoder(bank.layout.format);
        const auto block      = geometry.block;
        const auto type_bytes = geometry.type_bytes;
        const auto blocks     = static_cast<std::uint64_t>(bank.layout.columns) / block;
        alignas(32) float decoded[256];
        float acc = 0.0f;
        for (std::uint64_t b = 0; b < blocks; ++b) {
            decode(base + b * type_bytes, std::span<float>(decoded, static_cast<std::size_t>(block)));
            acc += block_dot(decoded, x + b * block, static_cast<int>(block));
        }
        return acc;
    }

    // The down projection's activation is `product`, an FP32 row the gate/up pass produced, so this
    // mirrors `fused_dot` with a float plane on the other side.
    static float scaled_dot(const WeightBankView& bank, std::uint32_t expert,
                            std::uint64_t row_bytes, std::size_t row, const float* y) {
        const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
        const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
        const auto geometry = core::ggml_block_geometry(bank.layout.format);
        const auto decode   = decoder(bank.layout.format);
        const auto block      = geometry.block;
        const auto type_bytes = geometry.type_bytes;
        const auto blocks     = static_cast<std::uint64_t>(bank.layout.columns) / block;
        alignas(32) float decoded_buffer[256];
        float acc = 0.0f;
        for (std::uint64_t b = 0; b < blocks; ++b) {
            decode(base + b * type_bytes,
                   std::span<float>(decoded_buffer, static_cast<std::size_t>(block)));
            acc += block_dot_f32(decoded_buffer, y + b * block, static_cast<int>(block));
        }
        return acc;
    }

    // Decode `count` values of one encoded row into `out`.
    static void decode_row(const WeightBankView& bank, std::uint32_t expert, std::uint64_t row_bytes,
                           std::size_t row, int width, float* out) {
        const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
        const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
        const auto geometry = core::ggml_block_geometry(bank.layout.format);
        using Decode = void (*)(const std::uint8_t*, std::span<float>);
        Decode decode = nullptr;
        switch (bank.layout.format) {
        case QType::GGML_Q4_K: decode = core::decode_ggml_q4_k; break;
        case QType::GGML_Q5_K: decode = core::decode_ggml_q5_k; break;
        case QType::GGML_Q6_K: decode = core::decode_ggml_q6_k; break;
        case QType::GGML_Q2_0: decode = core::decode_ggml_q2_0; break;
        case QType::GGML_IQ4_NL: decode = core::decode_ggml_iq4_nl; break;
        case QType::GGML_IQ4_XS: decode = core::decode_ggml_iq4_xs; break;
        case QType::GGML_IQ2_XXS: decode = core::decode_ggml_iq2_xxs; break;
        case QType::GGML_IQ2_XS: decode = core::decode_ggml_iq2_xs; break;
        case QType::GGML_IQ2_S: decode = core::decode_ggml_iq2_s; break;
        case QType::GGML_IQ3_XXS: decode = core::decode_ggml_iq3_xxs; break;
        case QType::GGML_IQ3_S: decode = core::decode_ggml_iq3_s; break;
        default:
            throw std::invalid_argument("routed_swiglu CPU: not a GGML block bank");
        }
        decode_ggml(base, std::uint64_t(width), geometry.block, geometry.type_bytes, decode,
                    std::span<float>(out, std::size_t(width)));
    }

    static void launch(const moe_cpu::Invocation& invocation, MemoryArena& workspace,
                       CpuExecutionView /*execution*/) {
        const auto& gate = invocation.experts.gate;
        const auto& up   = invocation.experts.up;
        const auto& down = invocation.experts.down;
        if (gate.parent == nullptr || up.parent == nullptr || down.parent == nullptr) {
            throw std::invalid_argument(
                "routed_swiglu CPU: the GGML path needs the split gate/up/down banks");
        }
        const std::int32_t experts =
            static_cast<std::int32_t>(gate.layout.region.count);
        const auto geometry_gate = core::ggml_block_geometry(gate.layout.format);
        const auto geometry_down = core::ggml_block_geometry(down.layout.format);
        if (std::int64_t(Hidden) % std::int64_t(geometry_gate.block) != 0 ||
            std::int64_t(Intermediate) % std::int64_t(geometry_down.block) != 0) {
            throw std::invalid_argument("routed_swiglu CPU: a GGML bank width is not whole blocks");
        }
        const std::uint64_t gate_row_bytes =
            std::uint64_t(Hidden) / geometry_gate.block * geometry_gate.type_bytes;
        const std::uint64_t down_row_bytes =
            std::uint64_t(Intermediate) / geometry_down.block * geometry_down.type_bytes;

        const auto storage = workspace.alloc_bytes(capacity(invocation.tokens), 4);
        auto* row_gate     = static_cast<float*>(storage.data);
        auto* row_up       = row_gate + Hidden;
        auto* product      = row_up + Hidden;

        const int tokens = invocation.tokens;
        // A8 (see the block above): off unless asked for, and only on the two formats whose decoded
        // grids are unsigned — that is what lets maddubs take them directly.
        static const bool a8_asked = std::getenv("NINFER_MOE_A8") != nullptr;
        const bool a8_ok =
            a8_asked && gate.layout.format == up.layout.format &&
            (gate.layout.format == QType::GGML_IQ2_XXS || gate.layout.format == QType::GGML_IQ2_XS) &&
            Hidden % 256 == 0;
        std::vector<float> act_scale;
        std::vector<std::int8_t> act_q;
        std::vector<float> down_scale;
        std::vector<std::int8_t> down_q;
        if (a8_ok) {
            act_scale.resize(static_cast<std::size_t>(Hidden) / 256);
            act_q.resize(static_cast<std::size_t>(Hidden));
        }
        // port (sm_89): the down leg is behind its own switch because it is NOT verified yet - with it
        // on, a forced-CPU run dies with STATUS_HEAP_CORRUPTION (0xC0000374), so something in
        // `a8_down_dot` writes out of bounds and that has to be found before it is enabled. The
        // gate/up leg is the one that measured 2245 -> 283 us and it stays available on its own.
        const bool a8_down = a8_ok && down.layout.format == QType::GGML_IQ4_NL &&
                             std::getenv("NINFER_MOE_A8_DOWN") != nullptr;
        if (a8_down) {
            down_scale.resize((static_cast<std::size_t>(Intermediate) + 31) / 32);
            down_q.resize(static_cast<std::size_t>(Intermediate));
        }
        for (int t = 0; t < tokens; ++t) {
            const std::uint16_t* x = invocation.input + std::size_t(t) * std::size_t(Hidden);
            float* out_row         = invocation.output + std::size_t(t) * std::size_t(Hidden);
            if (a8_ok) { quantise_q8(x, Hidden, act_scale.data(), act_q.data()); }
            for (int route = 0; route < TopK; ++route) {
                const std::int32_t expert = invocation.ids[std::size_t(t) * TopK + route];
                const float coefficient   = invocation.coefficients[std::size_t(t) * TopK + route];
                if (expert < 0 || expert >= experts) { continue; }
                if (invocation.subset != ExpertSubsetKind::All &&
                    !moe_cpu::participates(invocation.subset, invocation.mask, expert)) {
                    continue;
                }
                for (int i = 0; i < Intermediate; ++i) {
                    float g, u;
                    if (a8_ok) {
                        g = a8_row_dot(gate, std::uint32_t(expert), gate_row_bytes, std::size_t(i),
                                       act_scale.data(), act_q.data());
                        u = a8_row_dot(up, std::uint32_t(expert), gate_row_bytes, std::size_t(i),
                                       act_scale.data(), act_q.data());
                    } else {
                        g = fused_dot(gate, std::uint32_t(expert), gate_row_bytes, std::size_t(i), x);
                        u = fused_dot(up, std::uint32_t(expert), gate_row_bytes, std::size_t(i), x);
                    }
                    // The same BF16 rounding the Device half applies to the down matrix's operand.
                    const float value = (g / (1.0f + std::exp(-g))) * u;
                    const auto bits   = core::ggml_float_to_bf16(value);
                    product[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                }
                if (a8_down) {
                    quantise_q8_0(product, Intermediate, down_scale.data(), down_q.data());
                }
                for (int d = 0; d < Hidden; ++d) {
                    // The down projection's operand is `product`, which the gate/up pass already
                    // rounded to BF16 and widened, so this is a float plane against a float row.
                    const float acc =
                        a8_down ? a8_down_dot(down, std::uint32_t(expert), down_row_bytes,
                                              std::size_t(d), down_scale.data(), down_q.data())
                                : scaled_dot(down, std::uint32_t(expert), down_row_bytes,
                                             std::size_t(d), product);
                    out_row[d] += coefficient * acc;
                }
            }
        }
    }
};

} // namespace

const ShapePolicy& ggml_h2560_i640_e512_k10() {
    static const ShapePolicy policy{
        .capacity = &GgmlLayer<10, 640, 2560>::capacity,
        .launch   = &GgmlLayer<10, 640, 2560>::launch};
    return policy;
}

} // namespace ninfer::ops::detail::moe_routed_cpu


