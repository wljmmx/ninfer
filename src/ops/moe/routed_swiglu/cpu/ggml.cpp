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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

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

// Scalar A8 fallbacks for the GGML K-quant banks (Q4_K/Q5_K/Q6_K). The warm tier's CPU half is
// handed int8 activations, so the block is decoded with the same decoder the float leg uses and
// dotted against them; `scale_stride` is 256 for the gate/up activation (block_q8_K) and 32 for the
// down activation (block_q8_0). Correctness first: the CPU half owns a small share of a layer's
// routes, and a missing kernel used to abort the whole prefill.
inline float a8_k_block_dot_at(const std::uint8_t* base, QType format, int columns,
                               const float* act_scale, const std::int8_t* act_q,
                               int scale_stride) {
    const auto geometry = core::ggml_block_geometry(format);
    const int block     = static_cast<int>(geometry.block);
    const auto stride   = static_cast<std::size_t>(geometry.type_bytes);
    const auto decode   = decoder(format);
    alignas(32) float values[256];
    const int blocks = columns / block;
    const int groups = block / scale_stride;
    float acc        = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        decode(base + static_cast<std::size_t>(b) * stride,
               std::span<float>(values, static_cast<std::size_t>(block)));
        for (int g = 0; g < groups; ++g) {
            float dot = 0.0f;
            for (int i = 0; i < scale_stride; ++i) {
                const int at = g * scale_stride + i;
                dot += values[at] * static_cast<float>(act_q[b * block + at]);
            }
            acc += dot * act_scale[b * groups + g];
        }
    }
    return acc;
}

template <QType Format>
inline float a8_k_gate_row_dot_t(const std::uint8_t* base, int columns, const float* act_scale,
                                 const std::int8_t* act_q) {
    return a8_k_block_dot_at(base, Format, columns, act_scale, act_q, 256);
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
        // 256, not 128: `kIq2xsSigns` returns an EIGHT-bit mask (bit 7 is the parity of the seven-bit
        // index, which ggml's `ksigns_iq2xs` bakes in), so a 128-entry table indexed by it reads past
        // its end for every mask with the top bit set - and about half of them have it. Both widths
        // then agreed with each other while disagreeing with the decoder, which is exactly what the
        // unit differential reported before this was found (err/sum|terms| 1.6e-1 on real rows).
        static std::int8_t bytes[256][8];
        for (int mask = 0; mask < 256; ++mask) {
            for (int j = 0; j < 8; ++j) { bytes[mask][j] = ((mask >> j) & 1) ? -1 : 1; }
        }
        return &bytes[0][0];
    }();
    return table;
}

// Four 8-value sign masks as one 32-lane vector, the shape `_mm256_sign_epi8` wants for a 32-value
// sub-block. Strata precomputes exactly these 64-bit patterns as `even_signs.v[]`; this builds the
// same bytes from the 7-bit masks the header already carries. (The header's table stores the eighth
// sign as the parity of the whole 7-bit index, which is what `bit_help` derives on the fly there.)
inline __m256i sign32(std::uint8_t m0, std::uint8_t m1, std::uint8_t m2, std::uint8_t m3) {
    const auto* s   = sign_table();
    const auto word = [s](std::uint8_t m) {
        std::int64_t out = 0;
        std::memcpy(&out, s + m * 8, 8);
        return out;
    };
    return _mm256_set_epi64x(word(m3), word(m2), word(m1), word(m0));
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
//
// The kernels below take the row's first encoded byte rather than a WeightBankView: every 66- or
// 74-byte pattern is a legal block, so a differential can drive them with synthetic bytes and reach
// every branch (grid index, sign mask, scale nibble) without needing an artifact at all.
inline float a8_row_dot_at(const std::uint8_t* base, QType format, int columns,
                           const float* act_scale, const std::int8_t* act_q) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const bool xxs    = format == QType::GGML_IQ2_XXS;
    const int blocks  = columns / 256;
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
    (void)base; (void)format; (void)columns; (void)act_scale; (void)act_q;
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
#endif
}

// The bank-facing form the launch path uses; the core above takes the row's first byte.
inline float a8_row_dot(const WeightBankView& bank, std::uint32_t expert, std::uint64_t row_bytes,
                        std::size_t row, const float* act_scale, const std::int8_t* act_q) {
    const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
    const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
    return a8_row_dot_at(base, bank.layout.format, static_cast<int>(bank.layout.columns), act_scale,
                         act_q);
}

// port (sm_89): the same arithmetic thirty-two values at a time - `maddubs` over four grids, the scale
// applied with `madd_epi16` in the integer domain and the two 16-value halves meeting their own scale
// in float, which is the reference's `db[l/2]` grouping. It exists so `NINFER_MOE_A8_CHECK` can assert
// that widening the kernel is a width change and not an arithmetic one; `NINFER_MOE_A8_WIDE` selects
// it for real once that is settled.
inline float a8_row_dot_wide_at(const std::uint8_t* base, QType format, int columns,
                                const float* act_scale, const std::int8_t* act_q) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const bool xxs    = format == QType::GGML_IQ2_XXS;
    const int blocks  = columns / 256;
    float acc         = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * (xxs ? 66u : 74u);
        const float dw          = core::detail::half_at(blk);
        const std::int8_t* act  = act_q + 256 * b;
        float block_sum         = 0.0f;
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g{};
                __m256i sgn{};
                float db0 = 0.0f;
                float db1 = 0.0f;
                if (xxs) {
                    const std::uint8_t* q  = blk + 2 + 16 * j + 8 * half;
                    const std::uint32_t w0 = core::detail::load_u32(q);
                    const std::uint32_t w1 = core::detail::load_u32(q + 4);
                    g = _mm256_set_epi64x(static_cast<long long>(core::kIq2xxsGrid[w0 >> 24]),
                                          static_cast<long long>(core::kIq2xxsGrid[(w0 >> 16) & 255]),
                                          static_cast<long long>(core::kIq2xxsGrid[(w0 >> 8) & 255]),
                                          static_cast<long long>(core::kIq2xxsGrid[w0 & 255]));
                    sgn  = sign32(core::kIq2xsSigns[w1 & 127], core::kIq2xsSigns[(w1 >> 7) & 127],
                                  core::kIq2xsSigns[(w1 >> 14) & 127],
                                  core::kIq2xsSigns[(w1 >> 21) & 127]);
                    db0 = db1 = dw * (0.5f + static_cast<float>(w1 >> 28)) * 0.25f;
                } else {
                    const std::uint16_t* v = reinterpret_cast<const std::uint16_t*>(blk + 2 + 16 * j);
                    const int o            = 4 * half;
                    g = _mm256_set_epi64x(static_cast<long long>(core::kIq2xsGrid[v[o + 3] & 511]),
                                          static_cast<long long>(core::kIq2xsGrid[v[o + 2] & 511]),
                                          static_cast<long long>(core::kIq2xsGrid[v[o + 1] & 511]),
                                          static_cast<long long>(core::kIq2xsGrid[v[o] & 511]));
                    sgn = sign32(core::kIq2xsSigns[v[o] >> 9], core::kIq2xsSigns[v[o + 1] >> 9],
                                 core::kIq2xsSigns[v[o + 2] >> 9], core::kIq2xsSigns[v[o + 3] >> 9]);
                    const std::uint8_t sb = blk[66 + 2 * j + half];
                    db0 = dw * (0.5f + static_cast<float>(sb & 0x0f)) * 0.25f;
                    db1 = dw * (0.5f + static_cast<float>(sb >> 4)) * 0.25f;
                }
                const __m256i av = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(act + 64 * j + 32 * half));
                const __m256i p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(g, _mm256_sign_epi8(av, sgn)), _mm256_set1_epi16(1));
                const auto hsum4 = [](__m128i v) {
                    const __m128i s = _mm_hadd_epi32(_mm_hadd_epi32(v, v), v);
                    return static_cast<float>(_mm_cvtsi128_si32(s));
                };
                block_sum += hsum4(_mm256_castsi256_si128(p)) * db0 +
                             hsum4(_mm256_extracti128_si256(p, 1)) * db1;
            }
        }
        acc += block_sum * act_scale[b];
    }
    return acc;
#else
    (void)base; (void)format; (void)columns; (void)act_scale; (void)act_q;
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
#endif
}

inline float a8_row_dot_wide(const WeightBankView& bank, std::uint32_t expert,
                             std::uint64_t row_bytes, std::size_t row, const float* act_scale,
                             const std::int8_t* act_q) {
    const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
    const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
    return a8_row_dot_wide_at(base, bank.layout.format, static_cast<int>(bank.layout.columns),
                              act_scale, act_q);
}

// The same row, computed the slow way: `decode_ggml_*` expands the block to float and the activation
// is the q8 vector widened by its own scale - i.e. exactly what the two kernels approximate, but in
// double. The distance from this number is the int8 activation error, which both widths share; a
// kernel bug is what shows up as one width tracking the oracle and the other not.
//
// `magnitude` is the sum of the absolute terms. It is the honest denominator: a real row's dot is a
// near-cancellation, and on random bytes it cancels almost completely, so a per-result relative error
// says nothing about the kernel while the norm-relative one does.
inline double a8_oracle_at(const std::uint8_t* base, QType format, int columns,
                           const float* act_scale, const std::int8_t* act_q,
                           double* magnitude = nullptr, int act_group = 256) {
    const auto geometry = core::ggml_block_geometry(format);
    const auto block    = static_cast<int>(geometry.block);
    const auto stride   = static_cast<std::uint64_t>(geometry.type_bytes);
    const auto decode   = decoder(format);
    alignas(32) float decoded[256];
    double acc = 0.0, norm = 0.0;
    for (int b = 0; b * block < columns; ++b) {
        decode(base + static_cast<std::uint64_t>(b) * stride,
               std::span<float>(decoded, static_cast<std::size_t>(block)));
        for (int i = 0; i < block; ++i) {
            // The activation's own granularity, not the block's: a Q2_0 block holds 64 values and two
            // block_q8_0 groups, so the scale has to be looked up per value, not per block.
            const double scale = static_cast<double>(act_scale[(b * block + i) / act_group]);
            const double term = static_cast<double>(decoded[i]) *
                                (static_cast<double>(act_q[b * block + i]) * scale);
            acc += term;
            norm += std::fabs(term);
        }
    }
    if (magnitude != nullptr) { *magnitude = norm; }
    return acc;
}

// port (sm_89): the unit-level differential the width change was waiting on. Random bytes are legal
// blocks in both formats, so this drives every branch: 32 rows per format, three answers each -
// wide, narrow, oracle. Requiring bit equality between the widths (not a tolerance) is the point:
// widening must not move a single ulp, because the golden gate is a bit gate.
inline void a8_self_check() {
    struct Case {
        QType format;
        const char* name;
    };
    const Case cases[] = {{QType::GGML_IQ2_XXS, "IQ2_XXS"}, {QType::GGML_IQ2_XS, "IQ2_XS"}};
    constexpr int kColumns = 2560;
    constexpr int kRows    = 32;
    std::uint32_t state    = 0x9e3779b9u;
    const auto next        = [&state] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kColumns));
    for (auto& value : x) {
        const float f = static_cast<float>(static_cast<int>(next() % 2001)) / 1000.0f - 1.0f;
        value         = core::ggml_float_to_bf16(f);
    }
    std::vector<float> act_scale(static_cast<std::size_t>(kColumns) / 256);
    std::vector<std::int8_t> act_q(static_cast<std::size_t>(kColumns));
    quantise_q8(x.data(), kColumns, act_scale.data(), act_q.data());
    for (const auto& item : cases) {
        const auto geometry = core::ggml_block_geometry(item.format);
        const auto blocks   = static_cast<int>(static_cast<std::uint64_t>(kColumns) / geometry.block);
        const auto stride   = static_cast<std::size_t>(blocks) * geometry.type_bytes;
        std::vector<std::uint8_t> rows(static_cast<std::size_t>(kRows) * stride);
        for (auto& byte : rows) { byte = static_cast<std::uint8_t>(next() >> 24); }
        int differing = 0, first_row = -1, first_block = -1;
        float worst   = 0.0f, oracle_scale = 0.0f;
        double narrow_error = 0.0, wide_error = 0.0;
        for (int r = 0; r < kRows; ++r) {
            const std::uint8_t* row = rows.data() + static_cast<std::size_t>(r) * stride;
            const float narrow =
                a8_row_dot_at(row, item.format, kColumns, act_scale.data(), act_q.data());
            const float wide =
                a8_row_dot_wide_at(row, item.format, kColumns, act_scale.data(), act_q.data());
            double magnitude = 0.0;
            const double oracle =
                a8_oracle_at(row, item.format, kColumns, act_scale.data(), act_q.data(), &magnitude);
            worst        = std::max(worst, std::fabs(narrow - wide));
            oracle_scale = std::max(oracle_scale, static_cast<float>(std::fabs(oracle)));
            if (std::memcmp(&narrow, &wide, sizeof(float)) != 0) {
                ++differing;
                if (first_row < 0) {
                    first_row = r;
                    for (int b = 1; b <= blocks; ++b) {
                        const float n = a8_row_dot_at(row, item.format, b * 256, act_scale.data(),
                                                      act_q.data());
                        const float w = a8_row_dot_wide_at(row, item.format, b * 256,
                                                           act_scale.data(), act_q.data());
                        if (std::memcmp(&n, &w, sizeof(float)) != 0) {
                            first_block = b - 1;
                            break;
                        }
                    }
                }
            }
            const double denom = std::max(magnitude, 1e-30);
            narrow_error = std::max(narrow_error, std::fabs(static_cast<double>(narrow) - oracle) / denom);
            wide_error   = std::max(wide_error, std::fabs(static_cast<double>(wide) - oracle) / denom);
        }
        std::fprintf(stderr,
                     "[a8-check] synthetic format=%s rows=%d cols=%d | narrow-vs-wide bit_diff=%d/%d "
                     "max|diff|=%.9g | err vs decode+scalar / sum|terms|: narrow=%.3e wide=%.3e | "
                     "max|oracle|=%.6g first_row=%d first_block=%d\n",
                     item.name, kRows, kColumns, differing, kRows, static_cast<double>(worst),
                     narrow_error, wide_error, static_cast<double>(oracle_scale), first_row,
                     first_block);
        std::fflush(stderr);
        if (differing != 0) {
            throw std::runtime_error(std::string("routed_swiglu CPU: the A8 wide kernel is not a "
                                                 "width change (format ") +
                                     item.name + ")");
        }
    }
}

#if defined(__AVX2__) || defined(_M_AVX2)
// --------------------------------------------------------------------------------------------------
// The 256-bit A8 kernel for every gate/up format this artifact carries, and for both down formats.
//
// Layouts are Strata's `Fmt32<16|17|18|21|22>` (strata-official/src/kernels/cpu/iq_avx2.cpp:206-284):
// one 32-value half per iteration, grids gathered into the unsigned operand of `maddubs`, the sign on
// the ACTIVATION, the (2s+1) scale folded into the two 16-value multipliers. The algebra is our own
// decoder's (core/ggml_dequant.h:208-333), and `NINFER_MOE_A8_CHECK` pins the two together against a
// double-precision oracle built from that decoder - which is how the sign table's 128-entry bug was
// caught: both widths agreed with each other and both were 1.6e-1 of the norm away from the decoder.
inline int hsum4_i32(__m128i v) {
    const __m128i s = _mm_hadd_epi32(_mm_hadd_epi32(v, v), v);
    return _mm_cvtsi128_si32(s);
}

// Eight-lane float reduction (Strata's `hsum8`): the integer form accumulates its block sums in a
// vector, so the tree is walked once per row instead of once per 32-value half.
inline float hsum8_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s        = _mm_hadd_ps(s, s);
    s        = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// 32 sign bits as 32 bytes of -1/+1: ggml's bit_selector pattern (Strata's `sgn_vec`), four bytes in
// through one broadcast and one pshufb.
inline __m256i sign_bits(std::uint32_t mask) {
    const __m128i bytes = _mm_set1_epi32(static_cast<int>(mask));
    const __m256i bits  = _mm256_inserti128_si256(
        _mm256_castsi128_si256(
            _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1))),
        _mm_shuffle_epi8(bytes, _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)), 1);
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4,
                                         8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32,
                                         64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64,
                                         static_cast<char>(0x80));
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel),
                           _mm256_set1_epi8(1));
}

// --------------------------------------------------------------------------------------------------
// AVX2 int8 rows for the GGML K-quant banks (Q4_K/Q5_K). One 32-value group per step: the packed
// nibbles become `maddubs`' unsigned operand, the int8 activation its signed one, and the group's
// two integer sums are combined with the block's (d, sc) and (dmin, m) in float. That is the same
// algebra the scalar fallback below performs with a full float decode, without the decode.
inline int a8_hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum4_i32(s);
}

// K-quant six-bit scale/min pair (upstream's get_scale_min_k4), as raw integers.
inline void a8_scale_min_k4(int j, const std::uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = int(q[j] & 63u);
        m  = int(q[j + 4] & 63u);
    } else {
        sc = int((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        m  = int((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Two integer sums for one 32-value q4_K/q5_K group against the int8 activation.
inline void a8_k_group_sums(const std::uint8_t* q, const std::uint8_t* qh, int gb,
                            const std::int8_t* act, int& sum_cx, int& sum_x) {
    const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    const __m256i mask  = _mm256_set1_epi8(0x0f);
    __m256i codes       = (gb & 1) ? _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask)
                                   : _mm256_and_si256(bytes, mask);
    if (qh != nullptr) {
        const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
        const __m256i bits = _mm256_and_si256(_mm256_srli_epi16(high, gb),
                                              _mm256_set1_epi8(1));
        codes = _mm256_add_epi8(codes, _mm256_slli_epi16(bits, 4));
    }
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act));
    const __m256i ones = _mm256_set1_epi8(1);
    sum_cx = a8_hsum_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(codes, x),
                                           _mm256_set1_epi16(1)));
    sum_x  = a8_hsum_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(ones, x),
                                           _mm256_set1_epi16(1)));
}

// One q4_K or q5_K row. `down` selects the activation scale granularity: gate/up carries one scale
// per 256-value block, down one per 32 values.
template <bool Down>
inline float a8_k_row_avx2(const std::uint8_t* base, int columns, const float* act_scale,
                           const std::int8_t* act_q, bool q5) {
    const int block       = 256;
    const std::size_t stride = q5 ? 176u : 144u;
    const int blocks      = columns / block;
    const float* row_scale = act_scale;
    float acc              = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * stride;
        const float d           = core::detail::half_at(blk);
        const float mn          = core::detail::half_at(blk + 2);
        const std::uint8_t* qs  = blk + (q5 ? 48 : 16);
        const std::uint8_t* qh  = q5 ? blk + 16 : nullptr;
        const std::int8_t* act  = act_q + 256 * b;
        float block_sum         = 0.0f;
        for (int g = 0; g < 8; ++g) {
            int sc = 0, m = 0;
            a8_scale_min_k4(g, blk + 4, sc, m);
            int sum_cx = 0, sum_x = 0;
            a8_k_group_sums(qs + 32 * (g >> 1), qh, g, act + 32 * g, sum_cx, sum_x);
            const float group = (d * static_cast<float>(sc)) * static_cast<float>(sum_cx) -
                                (mn * static_cast<float>(m)) * static_cast<float>(sum_x);
            block_sum += Down ? group * row_scale[b * 8 + g] : group;
        }
        if constexpr (!Down) { block_sum *= row_scale[b]; }
        acc += block_sum;
    }
    return acc;
}

inline float a8_q4k_gate_row(const std::uint8_t* base, int columns, const float* act_scale,
                             const std::int8_t* act_q) {
    return a8_k_row_avx2<false>(base, columns, act_scale, act_q, false);
}
inline float a8_q5k_gate_row(const std::uint8_t* base, int columns, const float* act_scale,
                             const std::int8_t* act_q) {
    return a8_k_row_avx2<false>(base, columns, act_scale, act_q, true);
}
inline float a8_q4k_down_row(const std::uint8_t* base, int columns, const float* act_scale,
                             const std::int8_t* act_q) {
    return a8_k_row_avx2<true>(base, columns, act_scale, act_q, false);
}
inline float a8_q5k_down_row(const std::uint8_t* base, int columns, const float* act_scale,
                             const std::int8_t* act_q) {
    return a8_k_row_avx2<true>(base, columns, act_scale, act_q, true);
}

enum : int { kA8Iq2Xxs = 16, kA8Iq2Xs = 17, kA8Iq3Xxs = 18, kA8Iq3S = 21, kA8Iq2S = 22 };

inline bool a8_gate_format(QType format) {
    return format == QType::GGML_IQ2_XXS || format == QType::GGML_IQ2_XS ||
           format == QType::GGML_IQ3_XXS || format == QType::GGML_IQ3_S ||
           format == QType::GGML_IQ2_S || format == QType::GGML_Q4_K ||
           format == QType::GGML_Q5_K || format == QType::GGML_Q6_K;
}

// The eight indices of a 32-value half, spread from ONE high-bit byte so the scalar loop does not
// spend four operations an index on them (strata's `HiSpread`, iq_avx2.cpp:120-138): byte k of the
// table is index k's high bits, and `punpcklbw` next to the low bytes gives all eight 16-bit indices at
// once. IQ3_S takes one bit an index, IQ2_S two.
struct A8HiSpread {
    std::uint64_t iq3s[256];
    std::uint64_t iq2s[256];
    constexpr A8HiSpread() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            std::uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) { r3 |= static_cast<std::uint64_t>((h >> k) & 1) << (8 * k); }
            for (int k = 0; k < 4; ++k) {
                r2 |= static_cast<std::uint64_t>((h >> (2 * k)) & 3) << (8 * k);
            }
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};

inline const A8HiSpread& a8_hi_spread() {
    static constexpr A8HiSpread table{};
    return table;
}

inline std::uint64_t load_u64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

// One 32-value half: grid magnitudes, the sign vector, and both forms of the scale. `m0` covers values
// 0-15 and `m1` values 16-31, so a per-32 scale sets both and a per-16 pair (IQ2_XS, IQ2_S) sets them
// apart - the split Strata's `sc16` builds. `s0`/`s1` are the same two scales as integers (2s+1), which
// is what the integer-accumulating form multiplies in; `m0`/`m1` already carry d and the format's
// constant, which is what the float form multiplies in.
template <int TY, bool GATHER = false>
inline void a8_half_decode(const std::uint8_t* blk, int j, int half, __m256i& g, __m256i& sgn,
                           float& m0, float& m1, int& s0, int& s1) {
    const float dw = core::detail::half_at(blk);
    if constexpr (TY == kA8Iq2Xxs) {
        // 66 B: four 8-value grids and a word of four 7-bit sign indices plus the 4-bit scale.
        const std::uint8_t* q  = blk + 2 + 16 * j + 8 * half;
        const std::uint32_t w0 = core::detail::load_u32(q);
        const std::uint32_t w1 = core::detail::load_u32(q + 4);
        g = _mm256_set_epi64x(static_cast<long long>(core::kIq2xxsGrid[w0 >> 24]),
                              static_cast<long long>(core::kIq2xxsGrid[(w0 >> 16) & 255]),
                              static_cast<long long>(core::kIq2xxsGrid[(w0 >> 8) & 255]),
                              static_cast<long long>(core::kIq2xxsGrid[w0 & 255]));
        sgn = sign32(core::kIq2xsSigns[w1 & 127], core::kIq2xsSigns[(w1 >> 7) & 127],
                     core::kIq2xsSigns[(w1 >> 14) & 127], core::kIq2xsSigns[(w1 >> 21) & 127]);
        m0 = m1 = dw * (0.5f + static_cast<float>(w1 >> 28)) * 0.25f;
        s0 = s1 = 2 * static_cast<int>(w1 >> 28) + 1;
    } else if constexpr (TY == kA8Iq2Xs) {
        // 74 B: eight u16 (9-bit grid index + 7-bit sign index) and one byte holding the half's two
        // 16-value scales.
        const std::uint16_t* v = reinterpret_cast<const std::uint16_t*>(blk + 2 + 16 * j);
        const int o            = 4 * half;
        g = _mm256_set_epi64x(static_cast<long long>(core::kIq2xsGrid[v[o + 3] & 511]),
                              static_cast<long long>(core::kIq2xsGrid[v[o + 2] & 511]),
                              static_cast<long long>(core::kIq2xsGrid[v[o + 1] & 511]),
                              static_cast<long long>(core::kIq2xsGrid[v[o] & 511]));
        sgn = sign32(core::kIq2xsSigns[v[o] >> 9], core::kIq2xsSigns[v[o + 1] >> 9],
                     core::kIq2xsSigns[v[o + 2] >> 9], core::kIq2xsSigns[v[o + 3] >> 9]);
        const std::uint8_t sb = blk[66 + 2 * j + half];
        m0 = dw * (0.5f + static_cast<float>(sb & 0x0f)) * 0.25f;
        m1 = dw * (0.5f + static_cast<float>(sb >> 4)) * 0.25f;
        s0 = 2 * static_cast<int>(sb & 0x0f) + 1;
        s1 = 2 * static_cast<int>(sb >> 4) + 1;
    } else if constexpr (TY == kA8Iq3Xxs) {
        // 98 B: eight 4-value grid entries per half (byte k) and one word of four 7-bit sign indices
        // (bits j and j+4 of each cover its pair of grids) plus the 4-bit scale.
        //
        // The grid entries are four bytes each, so eight of them are eight scalar loads plus a
        // `set_epi32` - which is what strata replaced with one `vpgatherdd` in Fmt32<118>, measuring
        // 0.26 -> 0.24 ms per gate/up expert. NINFER_A8_SCALAR_GRID keeps the scalar form for the A/B.
        const std::uint8_t* q = blk + 2 + 16 * j + 8 * half;
        if constexpr (!GATHER) {
            g = _mm256_set_epi32(static_cast<int>(core::kIq3xxsGrid[q[7]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[6]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[5]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[4]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[3]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[2]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[1]]),
                                 static_cast<int>(core::kIq3xxsGrid[q[0]]));
        } else {
            g = _mm256_i32gather_epi32(reinterpret_cast<const int*>(core::kIq3xxsGrid),
                                       _mm256_cvtepu8_epi32(
                                           _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q))),
                                       4);
        }
        const std::uint32_t w = core::detail::load_u32(blk + 2 + 64 + 8 * j + 4 * half);
        sgn = sign32(core::kIq2xsSigns[w & 127], core::kIq2xsSigns[(w >> 7) & 127],
                     core::kIq2xsSigns[(w >> 14) & 127], core::kIq2xsSigns[(w >> 21) & 127]);
        m0 = m1 = dw * (0.5f + static_cast<float>(w >> 28)) * 0.5f;
        s0 = s1 = 2 * static_cast<int>(w >> 28) + 1;
    } else if constexpr (TY == kA8Iq3S) {
        // 110 B: 4-value grid entries (8 per half), the ninth index bit as bit k of the half's qh
        // byte, four explicit sign bytes per half, and one scale byte per 64 values (low nibble first).
        // Strata's Fmt32<121> builds the eight nine-bit indices in a register and reads them with one
        // `vpgatherdd` (0.40 -> 0.27 ms a gate/up expert on a 14900KF); the scalar form is kept behind
        // NINFER_A8_SCALAR_GRID for the A/B.
        const std::uint8_t* q = blk + 2 + 16 * j + 8 * half;
        const int h           = blk[66 + 2 * j + half];
        if constexpr (!GATHER) {
            // Eight independent scalar loads and cheap bit arithmetic: the ILP comes from the GROUP
            // loop issuing four halves' worth of them before any is used, not from making one index
            // cheaper. The table-plus-unpack form was measured neutral and left a 16-bit store-forward
            // dependency in the middle of exactly the chain this needs to overlap, so it is gone.
            g = _mm256_set_epi32(
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[7]) | (((h >> 7) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[6]) | (((h >> 6) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[5]) | (((h >> 5) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[4]) | (((h >> 4) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[3]) | (((h >> 3) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[2]) | (((h >> 2) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[1]) | (((h >> 1) & 1) << 8)]),
                static_cast<int>(core::kIq3sGrid[static_cast<std::uint32_t>(q[0]) | ((h & 1) << 8)]));
        } else {
            const __m256i low_index = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)));
            const __m256i high_bit = _mm256_and_si256(
                _mm256_sllv_epi32(_mm256_set1_epi32(h),
                                  _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                _mm256_set1_epi32(0x100));
            g = _mm256_i32gather_epi32(reinterpret_cast<const int*>(core::kIq3sGrid),
                                       _mm256_or_si256(low_index, high_bit), 4);
        }
        sgn = sign_bits(core::detail::load_u32(blk + 74 + 8 * j + 4 * half));
        const int sf = half == 0 ? (blk[106 + j] & 0x0f) : (blk[106 + j] >> 4);
        m0 = m1 = dw * static_cast<float>(1 + 2 * sf);
        s0 = s1 = 1 + 2 * sf;
    } else if constexpr (TY == kA8Iq2S) {
        // 82 B: 4-value grid entries (8 per half, high bits as bits 2k,2k+1 of the half's qh byte),
        // four explicit sign bytes per half, and one byte of two 16-value scales per half.
        const std::uint8_t* q = blk + 2 + 8 * j + 4 * half;
        const int h           = blk[66 + 2 * j + half];
        // The spread form pays for itself only when it has eight indices to build: IQ2_S needs four,
        // and the unpack plus the stack round trip measured 8% dearer than four shifts (IQ3_S: 4-5%
        // cheaper).
        g = _mm256_set_epi64x(
                static_cast<long long>(core::kIq2sGrid[static_cast<std::uint32_t>(q[3]) | (((h >> 6) & 3) << 8)]),
                static_cast<long long>(core::kIq2sGrid[static_cast<std::uint32_t>(q[2]) | (((h >> 4) & 3) << 8)]),
                static_cast<long long>(core::kIq2sGrid[static_cast<std::uint32_t>(q[1]) | (((h >> 2) & 3) << 8)]),
                static_cast<long long>(core::kIq2sGrid[static_cast<std::uint32_t>(q[0]) | ((h & 3) << 8)]));
        sgn = sign_bits(core::detail::load_u32(blk + 2 + 32 + 8 * j + 4 * half));
        const std::uint8_t sb = blk[74 + 2 * j + half];
        m0 = dw * (0.5f + static_cast<float>(sb & 0x0f)) * 0.25f;
        m1 = dw * (0.5f + static_cast<float>(sb >> 4)) * 0.25f;
        s0 = 2 * static_cast<int>(sb & 0x0f) + 1;
        s1 = 2 * static_cast<int>(sb >> 4) + 1;
    }
}

// port (sm_89): the row dot, in the two forms strata has. `IA == false` is the one this kernel shipped
// with: the block scale is applied in float to each 16-value integer sum, twice a half. `IA == true` is
// strata's: the (2s+1) scale goes into the integer accumulation via `madd_epi16`, the two halves add as
// int32, and ONE float multiply per 256-value block meets the activation's own scale.
//
// `GROUP` is the ILP dimension and the reason this kernel was six times off its own uop budget: at
// GROUP == 1 each half is "build eight indices, load eight grids, assemble, maddubs, accumulate" and
// the dependent load-to-use chain of the NEXT half cannot start until the slot frees, so thirty-six
// cycles pass where six would do. At GROUP == 4 the four halves' indices, sign vectors and scale
// vectors are all built first, the thirty-two grid loads issue together, and only then does the
// arithmetic run - the delays overlap instead of stacking. Everything stays int32 until the block's
// single float multiply, and int32 addition is exact and associative, so the grouping changes no bit.
template <int TY, bool IA, int GROUP = 0, bool GATHER = false>
inline float a8_gate_row_dot_t(const std::uint8_t* base, int columns, const float* act_scale,
                               const std::int8_t* act_q) {
    constexpr std::uint32_t kEntry = TY == kA8Iq2Xxs ? 66u
                                     : TY == kA8Iq2Xs ? 74u
                                     : TY == kA8Iq3Xxs ? 98u
                                     : TY == kA8Iq3S ? 110u
                                                     : 82u;
    // The format's trailing constant, folded into the block multiplier so that nothing is left to do
    // after the reduction. It is what the float form's `m` already carries.
    constexpr float kScale = TY == kA8Iq2Xxs || TY == kA8Iq2Xs || TY == kA8Iq2S ? 0.125f
                             : TY == kA8Iq3Xxs                                  ? 0.25f
                                                                                : 1.0f;
    const int blocks = columns / 256;
    if constexpr (IA) {
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* blk = base + static_cast<std::size_t>(b) * kEntry;
            const std::int8_t* act  = act_q + 256 * b;
            __m256i sums[2]         = {_mm256_setzero_si256(), _mm256_setzero_si256()};
            if constexpr (GROUP == 0) {
                // The shape this kernel had before the ILP work: nested `j` and `half`, one half live at
                // a time. Kept as GROUP == 0 so the bench can split "removed the store-forward" from
                // "changed the loop shape" - the two landed in one commit and only one of them paid.
                for (int j = 0; j < 4; ++j) {
                    for (int half = 0; half < 2; ++half) {
                        __m256i g{};
                        __m256i sgn{};
                        float m0 = 0.0f;
                        float m1 = 0.0f;
                        int s0   = 0;
                        int s1   = 0;
                        a8_half_decode<TY, GATHER>(blk, j, half, g, sgn, m0, m1, s0, s1);
                        const __m256i sc = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(s0))),
                            _mm_set1_epi16(static_cast<short>(s1)), 1);
                        const __m256i a = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(act + 64 * j + 32 * half));
                        sums[half] = _mm256_add_epi32(
                            sums[half],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(a, sgn)), sc));
                    }
                }
            } else {
                for (int start = 0; start < 8; start += GROUP) {
                // Everything for the group is decoded before any of it is used: the index arithmetic
                // and the grid loads of all `GROUP` halves are independent of each other, so they issue
                // back to back and the out-of-order engine overlaps their latencies. A block is eight
                // halves; GROUP divides eight, so a flat walk keeps every width legal (GROUP == 1 is one
                // half at a time, which is what the old loop did and what the bench compares against).
                __m256i g[GROUP];
                __m256i sgn[GROUP];
                __m256i sc[GROUP];
                const std::int8_t* av[GROUP];
                for (int u = 0; u < GROUP; ++u) {
                    const int jj = (start + u) / 2;
                    const int hh = (start + u) % 2;
                    float m0 = 0.0f;
                    float m1 = 0.0f;
                    int s0   = 0;
                    int s1   = 0;
                    a8_half_decode<TY, GATHER>(blk, jj, hh, g[u], sgn[u], m0, m1, s0, s1);
                    sc[u] = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(s0))),
                        _mm_set1_epi16(static_cast<short>(s1)), 1);
                    av[u] = act + 64 * jj + 32 * hh;
                }
                for (int u = 0; u < GROUP; ++u) {
                    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(av[u]));
                    sums[u % 2]     = _mm256_add_epi32(
                        sums[u % 2],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(g[u], _mm256_sign_epi8(a, sgn[u])),
                                          sc[u]));
                }
            }
            }
            // Four halves accumulate into each of the two, so the widest sum here is 4 x 32 values x
            // 62 (grid) x 127 (activation) x 31 (scale) = 3.1e7, well inside int32.
            const __m256 d = _mm256_set1_ps(core::detail::half_at(blk) * act_scale[b] * kScale);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(sums[0], sums[1])), acc);
        }
        return hsum8_ps(acc);
    } else {
        float acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* blk = base + static_cast<std::size_t>(b) * kEntry;
            const std::int8_t* act  = act_q + 256 * b;
            float block_sum         = 0.0f;
            for (int j = 0; j < 4; ++j) {
                for (int half = 0; half < 2; ++half) {
                    __m256i g{};
                    __m256i sgn{};
                    float m0 = 0.0f;
                    float m1 = 0.0f;
                    int s0   = 0;
                    int s1   = 0;
                    a8_half_decode<TY, GATHER>(blk, j, half, g, sgn, m0, m1, s0, s1);
                    const __m256i av = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(act + 64 * j + 32 * half));
                    const __m256i p = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(g, _mm256_sign_epi8(av, sgn)), _mm256_set1_epi16(1));
                    block_sum += static_cast<float>(hsum4_i32(_mm256_castsi256_si128(p))) * m0 +
                                 static_cast<float>(hsum4_i32(_mm256_extracti128_si256(p, 1))) * m1;
                }
            }
            acc += block_sum * act_scale[b];
        }
        return acc;
    }
}

// The format's kernel as a function pointer, resolved once per bank rather than per row: the switch
// inside `a8_gate_row_dot_at` costs about an eighth of a row's arithmetic when it is taken 640 times a
// route, and the row address is already linear in `i`. Two tables, because the bench measures both
// forms of every format in one process.
using A8RowFn = float (*)(const std::uint8_t*, int, const float*, const std::int8_t*);

// `NINFER_A8_GROUP` picks the loop shape: 0 the nested `j`/`half` walk, 1 the flat eight-half walk,
// 2/4/8 the flat walk with that many halves decoded before any is used. Default 0, measured: the flat
// walk is a wash on the IQ3 formats (IQ3_XXS 0.362 against 0.353, IQ3_S 0.366 against 0.375) and 30%
// dearer on IQ2_S (0.284 against 0.219), twice each in one process. Nothing here is register pressure -
// the assembly shows at most two stack writes at every width - the out-of-order engine already overlaps
// the eight independent halves of a block, and batching them by hand only lengthens live ranges.
inline int a8_group_default() {
    static const int value = [] {
        const char* text = std::getenv("NINFER_A8_GROUP");
        const int parsed = text != nullptr ? std::atoi(text) : 0;
        return parsed == 0 || parsed == 1 || parsed == 2 || parsed == 4 || parsed == 8 ? parsed : 0;
    }();
    return value;
}

// `NINFER_A8_FLOAT_SCALE` keeps the float-per-half form. The two differ only in where the rounding
// happens, so the switch is a measurement; the integer form measured both faster and closer to the
// decoder, so it is the default.
inline bool a8_int_accum_default() {
    static const bool value = std::getenv("NINFER_A8_FLOAT_SCALE") == nullptr;
    return value;
}

template <bool IA, int GROUP, bool GATHER = false>
inline A8RowFn a8_gate_row_fn_impl(QType format) {
    switch (format) {
    case QType::GGML_IQ2_XXS: return &a8_gate_row_dot_t<kA8Iq2Xxs, IA, GROUP, GATHER>;
    case QType::GGML_IQ2_XS: return &a8_gate_row_dot_t<kA8Iq2Xs, IA, GROUP, GATHER>;
    case QType::GGML_IQ3_XXS: return &a8_gate_row_dot_t<kA8Iq3Xxs, IA, GROUP, GATHER>;
    case QType::GGML_IQ3_S: return &a8_gate_row_dot_t<kA8Iq3S, IA, GROUP, GATHER>;
    case QType::GGML_IQ2_S: return &a8_gate_row_dot_t<kA8Iq2S, IA, GROUP, GATHER>;
    case QType::GGML_Q4_K: return &a8_q4k_gate_row;
    case QType::GGML_Q5_K: return &a8_q5k_gate_row;
    case QType::GGML_Q6_K: return &a8_k_gate_row_dot_t<QType::GGML_Q6_K>;
    default: throw std::invalid_argument("routed_swiglu CPU: no A8 kernel for this gate/up format");
    }
}

inline bool a8_gather_default() {
    static const bool value = std::getenv("NINFER_A8_GATHER") != nullptr;
    return value;
}

inline A8RowFn a8_gate_row_fn_of(QType format) {
    if (a8_gather_default()) {
        switch (a8_group_default()) {
        case 1: return a8_gate_row_fn_impl<true, 1, true>(format);
        default: return a8_gate_row_fn_impl<true, 0, true>(format);
        }
    }
    if (!a8_int_accum_default()) { return a8_gate_row_fn_impl<false, 1>(format); }
    switch (a8_group_default()) {
    case 1: return a8_gate_row_fn_impl<true, 1>(format);
    case 2: return a8_gate_row_fn_impl<true, 2>(format);
    case 4: return a8_gate_row_fn_impl<true, 4>(format);
    case 8: return a8_gate_row_fn_impl<true, 8>(format);
    default: return a8_gate_row_fn_impl<true, 0>(format);
    }
}

// The bench's "other" form: the loop shape the build is not currently using - the nested `j`/`half`
// loop (GROUP 0) against the flat eight-half walk (GROUP 1).
inline A8RowFn a8_gate_row_fn_other(QType format) {
    return a8_group_default() == 0 ? a8_gate_row_fn_impl<true, 1>(format)
                                  : a8_gate_row_fn_impl<true, 0>(format);
}

inline A8RowFn a8_gate_row_fn(QType format) { return a8_gate_row_fn_of(format); }

inline float a8_gate_row_dot_at(const std::uint8_t* base, QType format, int columns,
                                const float* act_scale, const std::int8_t* act_q) {
    return a8_gate_row_fn(format)(base, columns, act_scale, act_q);
}

// Q2_0 against block_q8_0 activations, following strata's `q2_0_rows` (iq_avx1.cpp:347-390): the two-bit
// code is (q-1), so the unsigned codes go into maddubs and the activation's pair sums come back out -
// `c*q - q`, everything at int16 level, so the per-block sum is the generic dot's exactly. This is the
// down matrix of thirty of the forty-eight layers, the widest format coverage of anything here.
// The 128-bit expansion, kept as the reference this widening is measured against: `NINFER_A8_Q2_0_128`
// selects it and `a8_format_check` would catch a difference if one appeared (same codes, same order,
// same association - the widening is the unpack, not the arithmetic).
inline float a8_q2_0_dot_at_128(const std::uint8_t* base, int columns, const float* act_scale,
                                const std::int8_t* act_q) {
    const __m128i m3    = _mm_set1_epi8(3);
    const __m128i ones  = _mm_set1_epi16(1);
    const __m128i ones8 = _mm_set1_epi8(1);
    const int blocks    = columns / 64;
    __m128 acc          = _mm_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * 18u;
        const float dw          = core::detail::half_at(blk);
        const std::uint8_t* qs  = blk + 2;
        for (int k = 0; k < 2; ++k) {
            const std::uint64_t word = static_cast<std::uint64_t>(core::detail::load_u32(qs + 8 * k)) |
                                       (static_cast<std::uint64_t>(core::detail::load_u32(qs + 8 * k + 4))
                                        << 32);
            const __m128i q  = _mm_cvtsi64_si128(static_cast<long long>(word));
            const __m128i c0 = _mm_and_si128(q, m3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(q, 2), m3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(q, 4), m3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi32(q, 6), m3);
            const __m128i t01 = _mm_unpacklo_epi8(c0, c1);
            const __m128i t23 = _mm_unpacklo_epi8(c2, c3);
            const __m128i k0  = _mm_unpacklo_epi16(t01, t23); // values 0..15
            const __m128i k1  = _mm_unpackhi_epi16(t01, t23); // values 16..31
            const __m128i y0  = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(act_q + 64 * b + 32 * k));
            const __m128i y1  = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(act_q + 64 * b + 32 * k + 16));
            const __m128i d0 = _mm_sub_epi16(_mm_maddubs_epi16(k0, y0), _mm_maddubs_epi16(ones8, y0));
            const __m128i d1 = _mm_sub_epi16(_mm_maddubs_epi16(k1, y1), _mm_maddubs_epi16(ones8, y1));
            const __m128 f   = _mm_add_ps(_mm_cvtepi32_ps(_mm_madd_epi16(d0, ones)),
                                          _mm_cvtepi32_ps(_mm_madd_epi16(d1, ones)));
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(dw * act_scale[2 * b + k]), f));
        }
    }
    alignas(16) float lane[4];
    _mm_store_ps(lane, acc);
    return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

inline float a8_q2_0_dot_at(const std::uint8_t* base, int columns, const float* act_scale,
                            const std::int8_t* act_q) {
    static const bool legacy = std::getenv("NINFER_A8_Q2_0_128") != nullptr;
    if (legacy) { return a8_q2_0_dot_at_128(base, columns, act_scale, act_q); }
    const __m256i m3    = _mm256_set1_epi8(3);
    const __m256i ones  = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const int blocks    = columns / 64;
    __m128 acc          = _mm_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = base + static_cast<std::size_t>(b) * 18u;
        const float dw          = core::detail::half_at(blk);
        // Sixteen code bytes -> sixty-four codes, expanded in 256-bit lanes: the lower lane holds the
        // block's first eight bytes and the upper lane the same block shifted by eight, so each lane's
        // `unpacklo_epi8` sees the eight bytes it owns and the two permutes at the end put the values
        // back in order (0..31, 32..63). Same codes, same order as the 128-bit form - only half the
        // unpack instructions.
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m256i q   = _mm256_set_m128i(_mm_srli_si128(raw, 8), raw);
        const __m256i c0  = _mm256_and_si256(q, m3);
        const __m256i c1  = _mm256_and_si256(_mm256_srli_epi16(q, 2), m3);
        const __m256i c2  = _mm256_and_si256(_mm256_srli_epi16(q, 4), m3);
        const __m256i c3  = _mm256_and_si256(_mm256_srli_epi32(q, 6), m3);
        const __m256i t01 = _mm256_unpacklo_epi8(c0, c1);
        const __m256i t23 = _mm256_unpacklo_epi8(c2, c3);
        const __m256i low = _mm256_unpacklo_epi16(t01, t23); // values 0..15 | 32..47
        const __m256i high = _mm256_unpackhi_epi16(t01, t23); // values 16..31 | 48..63
        const __m256i k0 = _mm256_permute2x128_si256(low, high, 0x20); // values 0..31
        const __m256i k1 = _mm256_permute2x128_si256(low, high, 0x31); // values 32..63
        for (int chunk = 0; chunk < 2; ++chunk) {
            const __m256i codes = chunk == 0 ? k0 : k1;
            const __m256i y = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(act_q + 64 * b + 32 * chunk));
            const __m256i d = _mm256_sub_epi16(_mm256_maddubs_epi16(codes, y),
                                               _mm256_maddubs_epi16(ones8, y));
            const __m256i p = _mm256_madd_epi16(d, ones);
            // Exactly the 128-bit form's association: values 0..15 fold into 16..31 lane by lane, then
            // the four lanes accumulate the block scale - so widening this changes no bit.
            const __m128 f = _mm_add_ps(_mm_cvtepi32_ps(_mm256_castsi256_si128(p)),
                                        _mm_cvtepi32_ps(_mm256_extracti128_si256(p, 1)));
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(dw * act_scale[2 * b + chunk]), f));
        }
    }
    alignas(16) float lane[4];
    _mm_store_ps(lane, acc);
    return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

#else
inline bool a8_gate_format(QType) { return false; }
inline float a8_gate_row_dot_at(const std::uint8_t*, QType, int, const float*, const std::int8_t*) {
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
}
inline float a8_q2_0_dot_at(const std::uint8_t*, int, const float*, const std::int8_t*) {
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
}
#endif

// IQ4_NL against a quantised activation, following strata's `iq4nl_rows` (iq_avx1.cpp:312-345) exactly:
// the activation here is block_q8_0 - ONE SCALE PER 32 VALUES, not the q8_K per-256 form the gate/up
// formats take. That granularity is the point: the down projection's operand is the SwiGLU product,
// whose range moves between neighbouring 32-value groups, and a single 256-value scale quantises it
// far too coarsely. Getting this wrong is what moved the golden at token twelve.
//
// The codebook is a 16-entry LUT and a nibble is its index, so `pshufb` reads all sixteen in one
// instruction; |w| goes in as maddubs' unsigned side and the weight's sign rides on the activation.
inline float a8_iq4nl_dot_at(const std::uint8_t* base, int columns, const float* act_scale,
                             const std::int8_t* act_q) {
#if defined(__AVX2__) || defined(_M_AVX2)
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
    (void)base; (void)columns; (void)act_scale; (void)act_q;
    throw std::logic_error("routed_swiglu CPU: the A8 leg needs AVX2");
#endif
}

// The down matrix's two A8 forms behind one name: both take a block_q8_0 activation (one scale per 32
// values), which is the granularity this projection needs - the SwiGLU product's range moves between
// neighbouring 32-value groups, and the per-256 scale is what moved the golden at token twelve.
inline float a8_down_row_dot_at(const std::uint8_t* base, QType format, int columns,
                                const float* act_scale, const std::int8_t* act_q) {
    if (format == QType::GGML_Q2_0) { return a8_q2_0_dot_at(base, columns, act_scale, act_q); }
    if (format == QType::GGML_IQ4_NL) { return a8_iq4nl_dot_at(base, columns, act_scale, act_q); }
    if (format == QType::GGML_Q4_K) { return a8_q4k_down_row(base, columns, act_scale, act_q); }
    if (format == QType::GGML_Q5_K) { return a8_q5k_down_row(base, columns, act_scale, act_q); }
    if (format == QType::GGML_Q6_K) {
        return a8_k_block_dot_at(base, format, columns, act_scale, act_q, 32);
    }
    throw std::invalid_argument("routed_swiglu CPU: no A8 kernel for this down format");
}

inline float a8_down_dot(const WeightBankView& bank, std::uint32_t expert, std::uint64_t row_bytes,
                         std::size_t row, const float* act_scale, const std::int8_t* act_q) {
    const auto plane = bank.plane(ExpertPlaneKind::Codes, expert);
    const auto* base = static_cast<const std::uint8_t*>(plane.data) + row * row_bytes;
    return a8_down_row_dot_at(base, bank.layout.format, static_cast<int>(bank.layout.columns),
                             act_scale, act_q);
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

// The bf16 reference: the same decoded row against the activation the Device half actually uses (BF16
// widened to float), in double. Two different questions live here and only one of them is a budget:
// the distance from THIS number is what int8 activations cost, while the distance from `a8_oracle_at`
// is what the kernel costs. A format whose kernel error is 1e-8 but whose int8 cost is 1e-1 is not a
// kernel bug - it is a format that cannot carry a 127-level activation.
inline double a8_f32_oracle_at(const std::uint8_t* base, QType format, int columns, const float* y,
                               double* magnitude = nullptr) {
    const auto geometry = core::ggml_block_geometry(format);
    const auto block    = static_cast<int>(geometry.block);
    const auto stride   = static_cast<std::uint64_t>(geometry.type_bytes);
    const auto decode   = decoder(format);
    alignas(32) float decoded[256];
    double acc = 0.0, norm = 0.0;
    for (int b = 0; b * block < columns; ++b) {
        decode(base + static_cast<std::uint64_t>(b) * stride,
               std::span<float>(decoded, static_cast<std::size_t>(block)));
        for (int i = 0; i < block; ++i) {
            const double term = static_cast<double>(decoded[i]) * static_cast<double>(y[b * block + i]);
            acc += term;
            norm += std::fabs(term);
        }
    }
    if (magnitude != nullptr) { *magnitude = norm; }
    return acc;
}

// The other five formats against the same decoder oracle: IQ3_XXS, IQ3_S and IQ2_S on the gate/up side
// (one scale per 32 values, or a pair of 16-value scales for IQ2_S), and IQ4_NL/Q2_0 on the down side
// (block_q8_0 activations, one scale per 32). Random bytes are legal blocks in all five, so this walks
// every branch of every layout - which matters here, because each of them reads a different part of
// its block for the grid, the sign and the scale.
inline void a8_format_check(CpuExecutionView execution) {
    // Pinned, because this machine schedules the benchmark thread onto an E-core about half the time
    // and an E-core runs these kernels 1.5-1.6x slower - which is the whole of the drift seen across
    // batches. Logical CPU 0 is a P-core's first thread here.
#if defined(_WIN32)
    const auto previous_affinity = SetThreadAffinityMask(GetCurrentThread(), 1);
#endif
    struct Case {
        QType format;
        const char* name;
        int columns;
        bool down;
    };
    const Case cases[] = {
        {QType::GGML_IQ3_XXS, "IQ3_XXS", 2560, false},
        {QType::GGML_IQ3_S, "IQ3_S", 2560, false},
        {QType::GGML_IQ2_S, "IQ2_S", 2560, false},
        {QType::GGML_IQ4_NL, "IQ4_NL", 640, true},
        {QType::GGML_Q2_0, "Q2_0", 640, true},
    };
    constexpr int kRows  = 32;
    constexpr int kWide  = 2560;
    static const int bench_reps = [] {
        const char* text = std::getenv("NINFER_A8_BENCH");
        return text != nullptr ? std::atoi(text) : 0;
    }();
    std::uint32_t state  = 0x2545f491u;
    const auto next      = [&state] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kWide));
    std::vector<float> xf(static_cast<std::size_t>(kWide));
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float f = static_cast<float>(static_cast<int>(next() % 2001)) / 1000.0f - 1.0f;
        x[i]          = core::ggml_float_to_bf16(f);
        xf[i]         = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x[i]));
    }
    std::vector<float> scale256(static_cast<std::size_t>(kWide) / 256);
    std::vector<std::int8_t> act256(static_cast<std::size_t>(kWide));
    quantise_q8(x.data(), kWide, scale256.data(), act256.data());
    std::vector<float> scale32(static_cast<std::size_t>(kWide) / 32);
    std::vector<std::int8_t> act32(static_cast<std::size_t>(kWide));
    quantise_q8_0(xf.data(), kWide, scale32.data(), act32.data());

    for (const auto& item : cases) {
        const auto geometry = core::ggml_block_geometry(item.format);
        const auto blocks   = static_cast<int>(static_cast<std::uint64_t>(item.columns) / geometry.block);
        const auto stride   = static_cast<std::size_t>(blocks) * geometry.type_bytes;
        std::vector<std::uint8_t> rows(static_cast<std::size_t>(kRows) * stride);
        for (auto& byte : rows) { byte = static_cast<std::uint8_t>(next() >> 24); }
        const float* scale    = item.down ? scale32.data() : scale256.data();
        const std::int8_t* q8 = item.down ? act32.data() : act256.data();
        double worst = 0.0, norm_max = 0.0, scale_max = 0.0, int8_cost = 0.0;
        double worst_other = 0.0;
        const bool gate = !item.down;
        const A8RowFn other = gate ? a8_gate_row_fn_other(item.format) : nullptr;
        for (int r = 0; r < kRows; ++r) {
            const std::uint8_t* row = rows.data() + static_cast<std::size_t>(r) * stride;
            const float value =
                item.down ? a8_down_row_dot_at(row, item.format, item.columns, scale, q8)
                          : a8_gate_row_dot_at(row, item.format, item.columns, scale, q8);
            double norm         = 0.0;
            const double oracle = a8_oracle_at(row, item.format, item.columns, scale, q8, &norm,
                                               item.down ? 32 : 256);
            double bnorm       = 0.0;
            const double bf16  = a8_f32_oracle_at(row, item.format, item.columns, xf.data(), &bnorm);
            worst     = std::max(worst, std::fabs(static_cast<double>(value) - oracle) / std::max(norm, 1e-30));
            int8_cost = std::max(int8_cost, std::fabs(static_cast<double>(value) - bf16) / std::max(bnorm, 1e-30));
            norm_max  = std::max(norm_max, norm);
            scale_max = std::max(scale_max, std::fabs(static_cast<double>(value)));
            if (other != nullptr) {
                const float alt = other(row, item.columns, scale, q8);
                worst_other = std::max(
                    worst_other, std::fabs(static_cast<double>(alt) - oracle) / std::max(norm, 1e-30));
            }
        }
        std::fprintf(stderr,
                     "[a8-check] synthetic format=%s cols=%d rows=%d | kernel vs int8 oracle "
                     "= %.3e (other scale form %.3e) | int8 cost vs bf16 the same row = %.3e | "
                     "max|value|=%.6g sum|terms| up to %.6g\n",
                     item.name, item.columns, kRows, worst, worst_other, int8_cost, scale_max,
                     norm_max);
        // The one measurement the tier cannot spoil: the kernel over these rows, best of `reps`. A
        // gate/up expert is 640 rows of each bank, a down expert 2560 rows, so the per-expert figure is
        // the per-row one multiplied out - and the same rows for every format, which is what makes the
        // formats comparable at all.
        if (bench_reps > 0) {
            double best = 1e30;
            float sink  = 0.0f;
            for (int rep = 0; rep < bench_reps; ++rep) {
                const auto begin = std::chrono::steady_clock::now();
                float acc        = 0.0f;
                for (int r = 0; r < kRows; ++r) {
                    const std::uint8_t* row = rows.data() + static_cast<std::size_t>(r) * stride;
                    acc += item.down ? a8_down_row_dot_at(row, item.format, item.columns, scale, q8)
                                     : a8_gate_row_dot_at(row, item.format, item.columns, scale, q8);
                }
                best = std::min(
                    best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                                   begin)
                              .count() /
                              static_cast<double>(kRows));
                sink += acc;
            }
            const double rows_per_expert = item.down ? 2560.0 : 1280.0;
            std::fprintf(stderr,
                         "[a8-bench] format=%s us_per_row=%.3f per_expert=%.1fus (sink=%g)\n",
                         item.name, best, best * rows_per_expert, double(sink));
            if (other != nullptr) {
                double best_other = 1e30;
                for (int rep = 0; rep < bench_reps; ++rep) {
                    const auto begin = std::chrono::steady_clock::now();
                    float acc        = 0.0f;
                    for (int r = 0; r < kRows; ++r) {
                        acc += other(rows.data() + static_cast<std::size_t>(r) * stride, item.columns,
                                     scale, q8);
                    }
                    best_other = std::min(
                        best_other,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                                 begin)
                                .count() /
                            static_cast<double>(kRows));
                    sink += acc;
                }
                std::fprintf(stderr,
                             "[a8-bench] %s other-scale-form us_per_row=%.3f (%.2fx of %.3f, "
                             "sink=%g)\n",
                             item.name, best_other, best / std::max(best_other, 1e-12), best_other,
                             double(sink));
            }
            if (item.format == QType::GGML_Q2_0) {
                double best_legacy = 1e30;
                for (int rep = 0; rep < bench_reps; ++rep) {
                    const auto begin = std::chrono::steady_clock::now();
                    float acc        = 0.0f;
                    for (int r = 0; r < kRows; ++r) {
                        acc += a8_q2_0_dot_at_128(
                            rows.data() + static_cast<std::size_t>(r) * stride, item.columns, scale, q8);
                    }
                    best_legacy = std::min(
                        best_legacy,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                                 begin)
                                .count() /
                            static_cast<double>(kRows));
                    sink += acc;
                }
                std::fprintf(stderr,
                             "[a8-bench] Q2_0 256-bit=%.3f vs 128-bit=%.3f us_per_row (%.2fx, sink=%g)\n",
                             best, best_legacy, best_legacy / std::max(best, 1e-12), double(sink));
            }
            std::fflush(stderr);
        }
        std::fflush(stderr);
        if (!(worst < 1e-5)) {
            throw std::runtime_error(std::string("routed_swiglu CPU: the A8 kernel disagrees with the "
                                                 "decoder for ") +
                                     item.name);
        }
    }
#if defined(_WIN32)
    if (previous_affinity != 0) { SetThreadAffinityMask(GetCurrentThread(), previous_affinity); }
#endif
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

    // port (sm_89): the rows of one route, split across the team. A row is a pure function of its own
    // bytes and the (shared, read-only) activation, and it writes only its own output element - the
    // gate/up pass writes product[i], the down pass adds coefficient*acc to out_row[d] - so the split
    // is bit-exact against the serial loop: nothing is re-associated, only distributed. The submitting
    // thread is not a worker, which is why the down matrix's quantiser runs between the two
    // collectives: the gate/up one returns once every worker is done, the main thread quantises the
    // assembled product, then the down one starts.
    struct RowWork {
        int rows;
        const std::uint8_t* gate_base;
        const std::uint8_t* up_base;
        std::uint64_t gate_row_bytes;
        int hidden;
        const float* act_scale;
        const std::int8_t* act_q;
        A8RowFn gate_fn;
        A8RowFn up_fn;
        float* product;
        const std::uint8_t* down_base;
        std::uint64_t down_row_bytes;
        int down_columns;
        QType down_format;
        const float* down_scale;
        const std::int8_t* down_q;
        float* out_row;
        float coefficient;
        // Ledger 120: the block-encoded (non-A8) form of the same two passes. `gate_bank` non-null
        // selects `fused_dot`/`scaled_dot` per row instead of the int8 row dots, which is what the
        // CPU half runs on an artifact whose policy does not arm A8. Bit-exact for the same reason
        // as the A8 form: a row is a pure function of its own bytes and the shared activation, and
        // the down pass touches only its own output element - nothing is re-associated, only
        // distributed. Measured need: a 15-expert window for two tokens spent 74 ms a layer
        // decoding 73 MB of rows on one core while the team sat idle.
        const WeightBankView* gate_bank = nullptr;
        const WeightBankView* up_bank   = nullptr;
        const WeightBankView* down_bank = nullptr;
        const std::uint16_t* x          = nullptr;
        const float* y                  = nullptr;
        std::uint32_t expert            = 0;
    };

    static void gate_rows(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work  = *static_cast<RowWork*>(raw);
        const auto r = ctx.range(static_cast<std::size_t>(work.rows));
        for (std::size_t i = r.begin; i < r.end; ++i) {
            float g, u;
            if (work.gate_bank != nullptr) {
                g = fused_dot(*work.gate_bank, work.expert, work.gate_row_bytes, i, work.x);
                u = fused_dot(*work.up_bank, work.expert, work.gate_row_bytes, i, work.x);
            } else {
                g = work.gate_fn(work.gate_base + i * work.gate_row_bytes, work.hidden,
                                 work.act_scale, work.act_q);
                u = work.up_fn(work.up_base + i * work.gate_row_bytes, work.hidden,
                               work.act_scale, work.act_q);
            }
            // The same BF16 rounding the Device half applies to the down matrix's operand.
            const float value = (g / (1.0f + std::exp(-g))) * u;
            const auto bits   = core::ggml_float_to_bf16(value);
            work.product[i]   = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
        }
    }

    static void down_rows(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work  = *static_cast<RowWork*>(raw);
        const auto r = ctx.range(static_cast<std::size_t>(work.rows));
        for (std::size_t d = r.begin; d < r.end; ++d) {
            const float acc =
                work.down_bank != nullptr
                    ? scaled_dot(*work.down_bank, work.expert, work.down_row_bytes, d, work.y)
                    : a8_down_row_dot_at(work.down_base + d * work.down_row_bytes, work.down_format,
                                         work.down_columns, work.down_scale, work.down_q);
            work.out_row[d] += work.coefficient * acc;
        }
    }

    // Ledger 120: the whole route set of one token in two collectives for the block-encoded form.
    // Same two properties as the A8 batch - a (route, row) of the gate/up pass is independent, and
    // the down pass writes each output element with the routes inner in route order - so both stay
    // bit-exact against the per-route loop. The reason it has to be one collective: on this shape a
    // per-route collective measured 1.3 ms of wake and barrier, which is what made the per-route
    // team lose to the serial loop (743 ms a chunk against 814).
    struct FusedBatch {
        int routes                = 0;
        int rows                  = 0;
        std::uint64_t row_bytes   = 0;
        const WeightBankView* gate_bank = nullptr;
        const WeightBankView* up_bank   = nullptr;
        const WeightBankView* down_bank = nullptr;
        const std::uint32_t* experts    = nullptr;
        const std::uint16_t* x          = nullptr;
        const float* const* products    = nullptr;
        float* out                      = nullptr;
        float* out_row                  = nullptr;
        const float* coefficients       = nullptr;
    };

    static void gate_rows_fused_batch(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work   = *static_cast<FusedBatch*>(raw);
        const auto total = static_cast<std::size_t>(work.routes) * std::size_t(work.rows);
        const auto r     = ctx.range(total);
        for (std::size_t at = r.begin; at < r.end; ++at) {
            const auto route = static_cast<std::size_t>(at / std::size_t(work.rows));
            const auto row   = static_cast<std::size_t>(at % std::size_t(work.rows));
            const auto expert = work.experts[route];
            const float g = fused_dot(*work.gate_bank, expert, work.row_bytes, row, work.x);
            const float u = fused_dot(*work.up_bank, expert, work.row_bytes, row, work.x);
            const float value = (g / (1.0f + std::exp(-g))) * u;
            const auto bits   = core::ggml_float_to_bf16(value);
            work.out[at]      = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
        }
    }

    static void down_rows_fused_batch(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work  = *static_cast<FusedBatch*>(raw);
        const auto r = ctx.range(static_cast<std::size_t>(work.rows));
        for (std::size_t d = r.begin; d < r.end; ++d) {
            for (int route = 0; route < work.routes; ++route) {
                const float acc = scaled_dot(*work.down_bank, work.experts[route], work.row_bytes, d,
                                             work.products[route]);
                work.out_row[d] += work.coefficients[route] * acc;
            }
        }
    }

    // port (sm_89): the whole route set in two collectives. `gate_rows_batch` walks (route, row)
    // flattened, so one collective covers four to ten experts instead of one per expert - the
    // granularity that decides whether a wider team pays at all. `down_rows_batch` walks d-major with
    // the routes inner, so each output element is written by one thread while the additions still
    // happen in route order, which is what keeps the batched form bit-identical to the per-route loop.
    struct BatchWork {
        int routes                = 0;
        int rows                  = 0;
        int hidden                = 0;
        std::uint64_t gate_row_bytes = 0;
        const std::uint8_t* const* gate_bases = nullptr;
        const std::uint8_t* const* up_bases   = nullptr;
        const float* act_scale    = nullptr;
        const std::int8_t* act_q  = nullptr;
        A8RowFn gate_fn           = nullptr;
        A8RowFn up_fn             = nullptr;
        float* products           = nullptr;
        int down_rows             = 0;
        int down_columns          = 0;
        QType down_format         = QType::GGML_IQ4_NL;
        std::uint64_t down_row_bytes = 0;
        const std::uint8_t* const* down_bases = nullptr;
        const std::int8_t* down_q = nullptr;
        const float* down_scale   = nullptr;
        float* out_row            = nullptr;
        const float* coefficients = nullptr;
    };

    static void gate_rows_batch(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work       = *static_cast<BatchWork*>(raw);
        const auto rows  = static_cast<std::size_t>(work.rows);
        const auto total = static_cast<std::size_t>(work.routes) * rows;
        const auto r     = ctx.range(total);
        for (std::size_t f = r.begin; f < r.end; ++f) {
            const auto route = f / rows;
            const auto row   = f % rows;
            const float g    = work.gate_fn(work.gate_bases[route] + row * work.gate_row_bytes,
                                            work.hidden, work.act_scale, work.act_q);
            const float u    = work.up_fn(work.up_bases[route] + row * work.gate_row_bytes,
                                          work.hidden, work.act_scale, work.act_q);
            const float value = (g / (1.0f + std::exp(-g))) * u;
            const auto bits   = core::ggml_float_to_bf16(value);
            work.products[route * rows + row] =
                __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
        }
    }

    static void down_rows_batch(void* raw, const CpuWorkerContext& ctx) noexcept {
        auto& work       = *static_cast<BatchWork*>(raw);
        const auto r     = ctx.range(static_cast<std::size_t>(work.down_rows));
        const int stride = (work.down_columns + 31) / 32;
        for (std::size_t d = r.begin; d < r.end; ++d) {
            float acc = work.out_row[d];
            for (int route = 0; route < work.routes; ++route) {
                const float v = a8_down_row_dot_at(
                    work.down_bases[route] + d * work.down_row_bytes, work.down_format,
                    work.down_columns, work.down_scale + std::size_t(route) * std::size_t(stride),
                    work.down_q + std::size_t(route) * std::size_t(work.down_columns));
                acc += work.coefficients[route] * v;
            }
            work.out_row[d] = acc;
        }
    }

    static void launch(const moe_cpu::Invocation& invocation, MemoryArena& workspace,
                       CpuExecutionView execution) {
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
        // A8 (see the block above): off unless asked for. The gate/up leg now covers all five formats
        // this artifact carries (IQ2_XXS 9, IQ2_XS 10, IQ2_S 10, IQ3_S 13, IQ3_XXS 6 of 48 layers);
        // the down leg covers both of its own (Q2_0 30, IQ4_NL 18).
        static const bool a8_asked = [] {
            const char* value = std::getenv("NINFER_MOE_A8");
            if (value != nullptr) {
                std::fprintf(stderr,
                             "[a8] NINFER_MOE_A8=%s (the warm CPU half enables it); "
                             "NINFER_MOE_A8_OFF=1 forces the float leg\n",
                             value);
                std::fflush(stderr);
            }
            return value != nullptr && std::getenv("NINFER_MOE_A8_OFF") == nullptr;
        }();
        static const bool a8_check = std::getenv("NINFER_MOE_A8_CHECK") != nullptr;
        if (a8_check) {
            // Independent of the artifact: synthetic blocks, every format, once per process.
            static bool self_checked = false;
            if (!self_checked) {
                self_checked = true;
                a8_self_check();
                a8_format_check(execution);
            }
        }
        const bool a8_ok =
            a8_asked && gate.layout.format == up.layout.format && a8_gate_format(gate.layout.format) &&
            Hidden % 256 == 0;
        std::vector<float> act_scale;
        std::vector<std::int8_t> act_q;
        std::vector<float> down_scale;
        std::vector<std::int8_t> down_q;
        if (a8_ok) {
            act_scale.resize(static_cast<std::size_t>(Hidden) / 256);
            act_q.resize(static_cast<std::size_t>(Hidden));
        }
        // The down leg has its own switch so the two halves can be measured apart. Both of its formats
        // are ported (IQ4_NL and Q2_0) and both take the same block_q8_0 activation.
        const bool a8_down =
            a8_asked && std::getenv("NINFER_MOE_A8_DOWN") != nullptr &&
            (down.layout.format == QType::GGML_IQ4_NL || down.layout.format == QType::GGML_Q2_0 ||
             down.layout.format == QType::GGML_Q4_K || down.layout.format == QType::GGML_Q5_K ||
             down.layout.format == QType::GGML_Q6_K);
        if (a8_down) {
            down_scale.resize((static_cast<std::size_t>(Intermediate) + 31) / 32);
            down_q.resize(static_cast<std::size_t>(Intermediate));
        }
        // port (sm_89): what the CPU half is actually asked to do. `experts` in the [cpu-half] line is
        // the number of experts the mask holds, NOT the number of (token, route) pairs executed - at
        // prefill the two differ by whether a token routes to a masked expert at all, and dividing that
        // line's per-expert figure by the token count gave a number thirty-five times below the kernel's
        // own rate. This counts the pairs, and the sharing factor k = pairs / distinct an expert-major
        // loop would amortise its decode over: k is exactly what a multi-token form buys.
        static const bool probe = std::getenv("NINFER_A8_PROBE") != nullptr;
        // Rows across the team: off unless asked for, so the serial path stays the shipped one until the
        // team's version is measured against it.
        static const bool rows_par = std::getenv("NINFER_A8_ROWS_PAR") != nullptr;
        static const int bench_reps = [] {
            const char* text = std::getenv("NINFER_A8_BENCH");
            return text != nullptr ? std::atoi(text) : 0;
        }();
        // A worker has to be worth waking: at 640 rows a twenty-four lane team gives each lane twenty-six
        // rows, thirty to sixty microseconds, which the collective's own wake and barrier match (measured
        // 0.60x at sixteen lanes, 1.05x at eight, 1.88x at two). So the team is used only when the split
        // leaves a lane at least kRowsPerLane rows; otherwise the serial loop is faster than the split.
        static constexpr int kRowsPerLane = 128;
        const std::uint32_t want_workers  = execution.worker_count();
        const bool use_team = rows_par && want_workers > 1 && (Intermediate / int(want_workers)) >= kRowsPerLane;
        // Ledger 120: the block-encoded form's own granularity. A row here is a full decode of one
        // 2560-wide block chain (~4.5 us on AVX2), not an int8 dot, so a lane only needs about four
        // rows to pay for one collective (30-60 us). On the shape the CPU half actually runs - a
        // narrow window, 12-20 experts, two tokens - the team was never entered at all and 73 MB of
        // rows were decoded one core at a time; measured 74 ms a layer, 743 ms a chunk.
        static constexpr int kFusedRowsPerLane = 4;
        std::vector<std::int32_t> executed_experts;
        std::vector<std::int32_t> all_experts;
        std::size_t executed_pairs = 0;
        for (int t = 0; t < tokens; ++t) {
            const std::uint16_t* x = invocation.input + std::size_t(t) * std::size_t(Hidden);
            float* out_row         = invocation.output + std::size_t(t) * std::size_t(Hidden);
            if (a8_ok) { quantise_q8(x, Hidden, act_scale.data(), act_q.data()); }
            // Collect this token's participating routes first: the team's work then becomes one
            // collective over every route's rows instead of one per route. Six hundred and forty rows
            // over twenty-four lanes is twenty-six rows a lane, and a collective costs that same order,
            // which is why a wider team never paid per route; four to ten routes make it thousands.
            struct RouteRef {
                std::int32_t expert;
                float coefficient;
            };
            std::vector<RouteRef> here;
            here.reserve(std::size_t(TopK));
            for (int route = 0; route < TopK; ++route) {
                const std::int32_t expert = invocation.ids[std::size_t(t) * TopK + route];
                const float coefficient   = invocation.coefficients[std::size_t(t) * TopK + route];
                if (expert < 0 || expert >= experts) { continue; }
                if (probe) { all_experts.push_back(expert); }
                if (invocation.subset != ExpertSubsetKind::All &&
                    !moe_cpu::participates(invocation.subset, invocation.mask, expert)) {
                    continue;
                }
                if (probe) {
                    ++executed_pairs;
                    executed_experts.push_back(expert);
                }
                if (a8_ok && a8_check) {
                    // The artifact's own rows, same activation: one differential per process. The
                    // synthetic run above has already covered every format and every branch; this one
                    // says the real tier's rows take the same path - and for the two IQ2 formats, whose
                    // 128-bit kernel is still here, that the production 256-bit one is bit for bit its
                    // equal.
                    // Per format PAIR, not per process: the artifact's gate format changes with the
                    // layer, and a once-only check would have said "checked" after layer zero's rows
                    // while four formats went unexercised. The synthetic run above covers the layouts;
                    // this one says each pair the tier actually holds still computes against its own
                    // decoder.
                    static std::vector<std::pair<int, int>> checked_pairs;
                    const std::pair<int, int> pair{int(gate.layout.format), int(down.layout.format)};
                    const bool already =
                        std::find(checked_pairs.begin(), checked_pairs.end(), pair) != checked_pairs.end();
                    if (!already) {
                        checked_pairs.push_back(pair);
                        const auto fmt  = gate.layout.format;
                        const bool iq2  = fmt == QType::GGML_IQ2_XXS || fmt == QType::GGML_IQ2_XS;
                        const auto plane = gate.plane(ExpertPlaneKind::Codes, std::uint32_t(expert));
                        int differing    = 0;
                        float worst      = 0.0f;
                        float scale      = 0.0f;
                        double a8_error  = 0.0, oracle_norm = 0.0, int8_cost = 0.0;
                        for (int i = 0; i < Intermediate; ++i) {
                            const auto* row_base = static_cast<const std::uint8_t*>(plane.data) +
                                                   std::size_t(i) * gate_row_bytes;
                            const float kernel =
                                a8_gate_row_dot_at(row_base, fmt, Hidden, act_scale.data(),
                                                   act_q.data());
                            if (iq2) {
                                const float narrow = a8_row_dot_at(row_base, fmt, Hidden,
                                                                   act_scale.data(), act_q.data());
                                if (std::memcmp(&narrow, &kernel, sizeof(float)) != 0) {
                                    ++differing;
                                }
                                worst = std::max(worst, std::fabs(narrow - kernel));
                            }
                            scale = std::max(scale, std::fabs(kernel));
                            if (i % 64 == 0) {
                                double norm         = 0.0;
                                const double oracle = a8_oracle_at(row_base, fmt, Hidden,
                                                                   act_scale.data(), act_q.data(),
                                                                   &norm);
                                a8_error = std::max(
                                    a8_error, std::fabs(double(kernel) - oracle) / std::max(norm, 1e-30));
                                oracle_norm = std::max(oracle_norm, norm);
                                // The same row against the bf16 activation this token carries: what
                                // the int8 activation costs on real data, as opposed to what the
                                // kernel costs.
                                std::vector<float> widened(static_cast<std::size_t>(Hidden));
                                for (int k = 0; k < Hidden; ++k) {
                                    widened[std::size_t(k)] = __bfloat162float(
                                        *reinterpret_cast<const __nv_bfloat16*>(&x[k]));
                                }
                                double bnorm       = 0.0;
                                const double bf16  = a8_f32_oracle_at(row_base, fmt, Hidden,
                                                                      widened.data(), &bnorm);
                                int8_cost = std::max(
                                    int8_cost, std::fabs(double(kernel) - bf16) / std::max(bnorm, 1e-30));
                            }
                        }
                        std::fprintf(stderr,
                                     "[a8-check] artifact expert=%d gate=%d down=%d rows=%d "
                                     "narrow-vs-kernel bit_diff=%d max|diff|=%.9g max|value|=%.9g "
                                     "kernel-vs-int8=%.3e int8-cost-vs-bf16=%.3e "
                                     "(sampled, sum|terms| up to %.6g)\n",
                                     expert, int(fmt), int(down.layout.format), Intermediate,
                                     differing, double(worst), double(scale), a8_error, int8_cost,
                                     oracle_norm);
                        std::fflush(stderr);
                    }
                }
                here.push_back(RouteRef{expert, coefficient});
            }
            // The batched path's own granularity test: every route's rows go to one collective, so a
            // lane gets routes*rows/workers instead of rows/workers.
            const bool batch_team =
                rows_par && want_workers > 1 && here.size() > 1 &&
                ((Intermediate * static_cast<int>(here.size())) / static_cast<int>(want_workers)) >=
                    kRowsPerLane;
            // Ledger 120: the block-encoded form's batch test. One collective over routes*rows, so a
            // lane gets routes*rows/workers; four rows a lane already repays the collective.
            const bool fused_batch =
                !a8_ok && want_workers > 1 && here.size() > 1 &&
                ((Intermediate * static_cast<int>(here.size())) / static_cast<int>(want_workers)) >=
                    kFusedRowsPerLane;
            if (a8_ok && a8_down && batch_team) {
                // One collective builds every route's gate/up product, the main thread quantises each
                // route between the two, and the second collective walks the down matrix d-major with
                // the routes inner.
                const int n = static_cast<int>(here.size());
                const std::size_t stride = (static_cast<std::size_t>(Intermediate) + 31) / 32;
                std::vector<const std::uint8_t*> gate_b(static_cast<std::size_t>(n));
                std::vector<const std::uint8_t*> up_b(static_cast<std::size_t>(n));
                std::vector<const std::uint8_t*> down_b(static_cast<std::size_t>(n));
                std::vector<float> coefs(static_cast<std::size_t>(n));
                std::vector<float> products(static_cast<std::size_t>(n) * static_cast<std::size_t>(Intermediate));
                std::vector<float> dscale(static_cast<std::size_t>(n) * stride);
                std::vector<std::int8_t> dq(static_cast<std::size_t>(n) * static_cast<std::size_t>(Intermediate));
                for (int r = 0; r < n; ++r) {
                    const auto e = std::uint32_t(here[std::size_t(r)].expert);
                    gate_b[std::size_t(r)] =
                        static_cast<const std::uint8_t*>(gate.plane(ExpertPlaneKind::Codes, e).data);
                    up_b[std::size_t(r)] =
                        static_cast<const std::uint8_t*>(up.plane(ExpertPlaneKind::Codes, e).data);
                    down_b[std::size_t(r)] =
                        static_cast<const std::uint8_t*>(down.plane(ExpertPlaneKind::Codes, e).data);
                    coefs[std::size_t(r)] = here[std::size_t(r)].coefficient;
                }
                BatchWork batch{};
                batch.routes         = n;
                batch.rows           = Intermediate;
                batch.hidden         = Hidden;
                batch.gate_row_bytes = gate_row_bytes;
                batch.gate_bases     = gate_b.data();
                batch.up_bases       = up_b.data();
                batch.act_scale      = act_scale.data();
                batch.act_q          = act_q.data();
                batch.gate_fn        = a8_gate_row_fn(gate.layout.format);
                batch.up_fn          = a8_gate_row_fn(up.layout.format);
                batch.products       = products.data();
                execution.run(&GgmlLayer::gate_rows_batch, &batch);
                for (int r = 0; r < n; ++r) {
                    quantise_q8_0(products.data() + std::size_t(r) * static_cast<std::size_t>(Intermediate),
                                  Intermediate, dscale.data() + std::size_t(r) * stride,
                                  dq.data() + std::size_t(r) * static_cast<std::size_t>(Intermediate));
                }
                BatchWork down_batch{};
                down_batch.routes         = n;
                down_batch.down_rows      = Hidden;
                down_batch.down_columns   = Intermediate;
                down_batch.down_format    = down.layout.format;
                down_batch.down_row_bytes = down_row_bytes;
                down_batch.down_bases     = down_b.data();
                down_batch.down_q         = dq.data();
                down_batch.down_scale     = dscale.data();
                down_batch.out_row        = out_row;
                down_batch.coefficients   = coefs.data();
                execution.run(&GgmlLayer::down_rows_batch, &down_batch);
            } else if (fused_batch) {
                // Ledger 120: every route of this token in two collectives. One collective over
                // routes*Intermediate rows gives a lane hundreds of rows instead of twenty-six, which
                // is what the per-route form could not amortise.
                const int n = static_cast<int>(here.size());
                std::vector<std::uint32_t> exps(static_cast<std::size_t>(n));
                std::vector<float> coefs(static_cast<std::size_t>(n));
                for (int r = 0; r < n; ++r) {
                    exps[std::size_t(r)]  = std::uint32_t(here[std::size_t(r)].expert);
                    coefs[std::size_t(r)] = here[std::size_t(r)].coefficient;
                }
                std::vector<float> products(static_cast<std::size_t>(n) *
                                            static_cast<std::size_t>(Intermediate));
                FusedBatch upper{};
                upper.routes    = n;
                upper.rows      = Intermediate;
                upper.row_bytes = gate_row_bytes;
                upper.gate_bank = &gate;
                upper.up_bank   = &up;
                upper.experts   = exps.data();
                upper.x         = invocation.input + std::size_t(t) * std::size_t(Hidden);
                upper.out       = products.data();
                execution.run(&GgmlLayer::gate_rows_fused_batch, &upper);
                std::vector<const float*> ys(static_cast<std::size_t>(n));
                for (int r = 0; r < n; ++r)
                    ys[std::size_t(r)] = products.data() +
                                         std::size_t(r) * static_cast<std::size_t>(Intermediate);
                FusedBatch lower{};
                lower.routes       = n;
                lower.rows         = Hidden;
                lower.row_bytes    = down_row_bytes;
                lower.down_bank    = &down;
                lower.experts      = exps.data();
                lower.products     = ys.data();
                lower.out_row      = out_row;
                lower.coefficients = coefs.data();
                execution.run(&GgmlLayer::down_rows_fused_batch, &lower);
            } else {
            for (const auto& ref : here) {
                const std::int32_t expert = ref.expert;
                const float coefficient   = ref.coefficient;
                // Resolved once per route, not per row: the plane base is linear in `i` and the
                // format is a property of the bank.
                const auto gate_plane = gate.plane(ExpertPlaneKind::Codes, std::uint32_t(expert));
                const auto up_plane   = up.plane(ExpertPlaneKind::Codes, std::uint32_t(expert));
                const auto* gate_base = static_cast<const std::uint8_t*>(gate_plane.data);
                const auto* up_base   = static_cast<const std::uint8_t*>(up_plane.data);
                const auto gate_fn    = a8_gate_row_fn(gate.layout.format);
                const auto up_fn      = a8_gate_row_fn(up.layout.format);
                // port (sm_89): the only honest way to compare worker counts. [cpu-half] samples
                // whichever layer its every-eighth call lands on - five formats two to three times
                // apart - and divides by experts without the token count, so its per-expert figure
                // cannot be compared across teams. Here the work is fixed: this route's own rows, once
                // through the serial loop and once through the team, back to back in one process.
                if (a8_ok && bench_reps > 0 && execution.worker_count() > 1) {
                    static bool team_bench_done = false;
                    if (!team_bench_done) {
                        team_bench_done    = true;
                        RowWork rows{};
                        rows.rows           = Intermediate;
                        rows.gate_base      = gate_base;
                        rows.up_base        = up_base;
                        rows.gate_row_bytes = gate_row_bytes;
                        rows.hidden         = Hidden;
                        rows.act_scale      = act_scale.data();
                        rows.act_q          = act_q.data();
                        rows.gate_fn        = gate_fn;
                        rows.up_fn          = up_fn;
                        rows.product        = product;
                        const auto timed    = [&](auto&& body) {
                            const auto begin = std::chrono::steady_clock::now();
                            for (int rep = 0; rep < bench_reps; ++rep) { body(); }
                            return std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - begin)
                                       .count() /
                                   (static_cast<double>(bench_reps) * Intermediate);
                        };
                        const double serial = timed([&] {
                            for (int i = 0; i < Intermediate; ++i) {
                                const float g = gate_fn(gate_base + std::size_t(i) * gate_row_bytes,
                                                        Hidden, act_scale.data(), act_q.data());
                                const float u = up_fn(up_base + std::size_t(i) * gate_row_bytes,
                                                      Hidden, act_scale.data(), act_q.data());
                                const float value = (g / (1.0f + std::exp(-g))) * u;
                                const auto bits   = core::ggml_float_to_bf16(value);
                                product[i] = __bfloat162float(
                                    *reinterpret_cast<const __nv_bfloat16*>(&bits));
                            }
                        });
                        const double team = timed([&] { execution.run(&GgmlLayer::gate_rows, &rows); });
                        std::fprintf(stderr,
                                     "[a8-team] workers=%u rows=%d | serial=%.4f team=%.4f us/row "
                                     "(%.2fx)\n",
                                     execution.worker_count(), Intermediate, serial, team,
                                     serial / std::max(team, 1e-12));
                        std::fflush(stderr);
                    }
                }
                // port (sm_89): with the team asked for, the six hundred and forty gate/up rows are
                // handed out by `ctx.range` and the result is bit-identical to the serial loop below -
                // each row touches only its own product element. The float leg stays serial: it is the
                // path A8 replaces, and keeping it out means the collective is only ever entered by the
                // kernel this work is about.
                if (a8_ok && use_team) {
                    RowWork rows{};
                    rows.rows           = Intermediate;
                    rows.gate_base      = gate_base;
                    rows.up_base        = up_base;
                    rows.gate_row_bytes = gate_row_bytes;
                    rows.hidden         = Hidden;
                    rows.act_scale      = act_scale.data();
                    rows.act_q          = act_q.data();
                    rows.gate_fn        = gate_fn;
                    rows.up_fn          = up_fn;
                    rows.product        = product;
                    execution.run(&GgmlLayer::gate_rows, &rows);
                } else {
                for (int i = 0; i < Intermediate; ++i) {
                    float g, u;
                    if (a8_ok) {
                        const auto* gate_row = gate_base + std::size_t(i) * gate_row_bytes;
                        const auto* up_row   = up_base + std::size_t(i) * gate_row_bytes;
                        g = gate_fn(gate_row, Hidden, act_scale.data(), act_q.data());
                        u = up_fn(up_row, Hidden, act_scale.data(), act_q.data());
                    } else {
                        g = fused_dot(gate, std::uint32_t(expert), gate_row_bytes, std::size_t(i), x);
                        u = fused_dot(up, std::uint32_t(expert), gate_row_bytes, std::size_t(i), x);
                    }
                    // The same BF16 rounding the Device half applies to the down matrix's operand.
                    const float value = (g / (1.0f + std::exp(-g))) * u;
                    const auto bits   = core::ggml_float_to_bf16(value);
                    product[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                }
                }
                if (a8_down) {
                    quantise_q8_0(product, Intermediate, down_scale.data(), down_q.data());
                }
                if (a8_down && use_team) {
                    const auto down_plane = down.plane(ExpertPlaneKind::Codes, std::uint32_t(expert));
                    RowWork rows{};
                    rows.rows           = Hidden;
                    rows.down_base      = static_cast<const std::uint8_t*>(down_plane.data);
                    rows.down_row_bytes = down_row_bytes;
                    rows.down_columns   = Intermediate;
                    rows.down_format    = down.layout.format;
                    rows.down_scale     = down_scale.data();
                    rows.down_q         = down_q.data();
                    rows.out_row        = out_row;
                    rows.coefficient    = coefficient;
                    execution.run(&GgmlLayer::down_rows, &rows);
                } else {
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
        }
        if (probe) {
            static std::uint64_t probe_calls = 0;
            if (++probe_calls % 8 == 0) {
                const auto distinct_of = [](std::vector<std::int32_t>& v) {
                    std::sort(v.begin(), v.end());
                    return static_cast<std::size_t>(std::unique(v.begin(), v.end()) - v.begin());
                };
                const auto executed_distinct = distinct_of(executed_experts);
                const auto all_distinct      = distinct_of(all_experts);
                std::fprintf(stderr,
                             "[a8-probe] tokens=%d topk=%d | cpu pairs=%zu distinct=%zu k=%.2f | all "
                             "pairs=%zu distinct=%zu k=%.2f\n",
                             tokens, TopK, executed_pairs, executed_distinct,
                             executed_distinct == 0
                                 ? 0.0
                                 : static_cast<double>(executed_pairs) /
                                       static_cast<double>(executed_distinct),
                             all_experts.size(), all_distinct,
                             all_distinct == 0 ? 0.0
                                               : static_cast<double>(all_experts.size()) /
                                                     static_cast<double>(all_distinct));
                std::fflush(stderr);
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

// The same block-stream row on the hidden-2048 expert shape (Qwen4-35B-A3B): E=256, K=8, I=512. The
// layer arithmetic is already parameterised on (TopK, Intermediate, Hidden), so this names a shape, not
// a kernel.
const ShapePolicy& ggml_h2048_i512_e256_k8() {
    static const ShapePolicy policy{
        .capacity = &GgmlLayer<8, 512, 2048>::capacity,
        .launch   = &GgmlLayer<8, 512, 2048>::launch};
    return policy;
}

} // namespace ninfer::ops::detail::moe_routed_cpu



