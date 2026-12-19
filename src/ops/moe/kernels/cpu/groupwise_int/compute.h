#pragma once

#include "ops/moe/kernels/cpu/groupwise_int/work.h"
#include "ops/common/numeric/math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace ninfer::ops::detail::moe_cpu::groupwise_int {

// Instantiated only in an ISA-specific C++ object. A decode feeds up to four columns;
// group scales are applied to vector partials, with one horizontal reduction per output.
// port (sm_89): five-bit codes through the 32-wide decoder. Same arithmetic as dot(), one pass per
// 32 weights instead of four passes of eight. NINFER_MOE_CPU_NODECODE puts the decode at 32-44% of
// this kernel, and this is the only cut available without changing the activation precision.
//
// The activation precision is NOT the wall, and the number that used to be quoted here (12.3% PPL)
// is stale: it was measured on Q6 down while down actually runs Q5, and its own note asked for a
// re-measurement that never happened. Measured 2026-11-15 on this box at the decode shape, four
// lanes, one expert, NINFER_MOE_CPU_INT8 on and off: 28.3 us/expert (347 GFLOPS) against 28.0 us
// (351) - the int8 tier buys nothing at all, because what stops this kernel is the per-thread
// load -> maddubs -> madd -> cvt dependency chain (IPC 1.3, measured 2026-10-24), not its
// instruction count. Two accumulators, prefetch and manual unrolling were all measured to make it
// worse (register pressure). So converting down to int8 activations, or reaching for a wider dot
// (vpdpbusd - which MSVC cannot emit without an AVX-VNNI target this toolchain does not have),
// changes the instruction mix without touching the stall that sets the rate.
template <class Simd, int K, int Rows, int Columns, class Input>
inline void dot_wide32(const Matrix& matrix, const int (&rows)[Rows],
                       const Input* const (&x)[Columns], float (&out)[Rows][Columns]) noexcept {
    static_assert(Simd::lanes == 8, "the 32-wide decoder feeds four 8-lane vectors");
    using V = typename Simd::Float;
    V total[Rows][Columns];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { total[r][c] = Simd::zero(); }
    }
    for (int group = 0; group < K / 64; ++group) {
        V partial[Rows][Columns];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { partial[r][c] = Simd::zero(); }
        }
        for (int k = 0; k < 64; k += 32) {
            for (int r = 0; r < Rows; ++r) {
                const auto* codes =
                    matrix.codes + std::size_t(rows[r]) * (K / 2) + group * 32 + k / 2;
                const auto* high = matrix.high + std::size_t(rows[r]) * (K / 8) + group * 8 + k / 8;
                V values[4];
                common::cpu::avx2::decode_signed_q32_q5(codes, high, values);
                for (int c = 0; c < Columns; ++c) {
                    for (int q = 0; q < 4; ++q) {
                        const int offset = group * 64 + k + q * Simd::lanes;
                        V in;
                        if constexpr (std::is_same_v<Input, float>) {
                            in = Simd::load(x[c] + offset);
                        } else {
                            in = Simd::bf16(x[c] + offset);
                        }
                        partial[r][c] = Simd::fma(values[q], in, partial[r][c]);
                    }
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            const auto scale = Simd::scale(matrix.scales[std::size_t(rows[r]) * (K / 64) + group]);
            for (int c = 0; c < Columns; ++c) {
                total[r][c] = Simd::fma(partial[r][c], scale, total[r][c]);
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { out[r][c] = Simd::sum(total[r][c]); }
    }
}

template <class Simd, int Bits, int K, int Rows, int Columns, class Input>
inline void dot(const Matrix& matrix, const int (&rows)[Rows], const Input* const (&x)[Columns],
                float (&out)[Rows][Columns]) noexcept {
    if constexpr (Bits == 8) {
        // port (sm_89, P4-B): Q8_G32_FP16 rows — one plain int8 code per dimension and ONE
        // FP16 scale per 32-value group (Q8RowSplitStorage, ops/common/quant/integer.cuh:
        // 311-316), so both the group count and the plane strides differ from the packed
        // 4..6-bit family: codes stride K bytes per row (not K/2) and scales stride K/32 FP16
        // elements (not K/64). The accumulate order keeps the family's exact shape — group
        // partials scaled once per group, one horizontal reduction per output.
        static_assert(Bits == 8 && K % 32 == 0);
        using V = typename Simd::Float;
        constexpr int kGroups32 = K / 32;
        V total[Rows][Columns];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { total[r][c] = Simd::zero(); }
        }
        for (int group = 0; group < kGroups32; ++group) {
            V partial[Rows][Columns];
            for (int r = 0; r < Rows; ++r) {
                for (int c = 0; c < Columns; ++c) { partial[r][c] = Simd::zero(); }
            }
            for (int k = 0; k < 32; k += Simd::lanes) {
                V input[Columns];
                for (int c = 0; c < Columns; ++c) {
                    if constexpr (std::is_same_v<Input, float>) {
                        input[c] = Simd::load(x[c] + group * 32 + k);
                    } else {
                        input[c] = Simd::bf16(x[c] + group * 32 + k);
                    }
                }
                for (int r = 0; r < Rows; ++r) {
                    const auto* codes = matrix.codes + std::size_t(rows[r]) * K + group * 32 + k;
                    const auto values = Simd::template decode<8>(codes, nullptr);
                    for (int c = 0; c < Columns; ++c) {
                        partial[r][c] = Simd::fma(values, input[c], partial[r][c]);
                    }
                }
            }
            for (int r = 0; r < Rows; ++r) {
                const auto scale =
                    Simd::scale(matrix.scales[std::size_t(rows[r]) * kGroups32 + group]);
                for (int c = 0; c < Columns; ++c) {
                    total[r][c] = Simd::fma(partial[r][c], scale, total[r][c]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { out[r][c] = Simd::sum(total[r][c]); }
        }
        return;
    }
    if constexpr (Bits == 5 && std::is_base_of_v<common::cpu::avx2::F32, Simd>) {
        // Read once: getenv in the dispatch would run per expert, and this is an A/B knob.
        static const bool narrow_q5 = std::getenv("NINFER_MOE_CPU_Q5_NARROW") != nullptr;
        if (!narrow_q5) {
            dot_wide32<Simd, K, Rows, Columns, Input>(matrix, rows, x, out);
            return;
        }
    }
    using V = typename Simd::Float;
    V total[Rows][Columns];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { total[r][c] = Simd::zero(); }
    }
    for (int group = 0; group < K / 64; ++group) {
        V partial[Rows][Columns];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { partial[r][c] = Simd::zero(); }
        }
        for (int k = 0; k < 64; k += Simd::lanes) {
            V input[Columns];
            for (int c = 0; c < Columns; ++c) {
                if constexpr (std::is_same_v<Input, float>) {
                    input[c] = Simd::load(x[c] + group * 64 + k);
                } else {
                    input[c] = Simd::bf16(x[c] + group * 64 + k);
                }
            }
            for (int r = 0; r < Rows; ++r) {
                const auto* codes        = matrix.codes + rows[r] * (K / 2) + group * 32 + k / 2;
                const std::uint8_t* high = nullptr;
                if constexpr (Bits > 4) {
                    high = matrix.high + (rows[r] * (K / 8) + group * 8 + k / 8) * (Bits - 4);
                }
                const auto values = Simd::template decode<Bits>(codes, high);
                for (int c = 0; c < Columns; ++c) {
                    partial[r][c] = Simd::fma(values, input[c], partial[r][c]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            const auto scale = Simd::scale(matrix.scales[rows[r] * (K / 64) + group]);
            for (int c = 0; c < Columns; ++c) {
                total[r][c] = Simd::fma(partial[r][c], scale, total[r][c]);
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { out[r][c] = Simd::sum(total[r][c]); }
    }
}

// port (sm_89): int8 dot product for 4-bit weights.
//
// The packed weights hold weight 2b in the low nibble of byte b and 2b+1 in the high nibble, and
// each nibble is two's complement - `decode_signed_q<4>` maps u to (u ^ 8) - 8. Flipping bit 3
// turns it into the offset-by-8 form b = u ^ 8, so w = b - 8 and maddubs' unsigned x signed
// product needs one correction per 64-value group: sum(b * x) = sum(w * x) + 8 * sum(x), with
// sum(x) accumulated over the quantised values while the row is quantised. The activations are
// stored even-first and odd-second, so each nibble half meets its own half of the row with no
// unpacking at all. One weight load, one xor, two masks, two maddubs, two madds and two adds
// cover 64 weights, against roughly a hundred instructions per eight weights on the float path.
// Out of line: this only runs when the path is enabled, and inlining it would let it change the
// layout of the vector loop that runs when it is not.
template <class Simd, int K, int Rows, int Columns>
[[gnu::noinline]] void dot_q4_q8(Work& work, const Matrix& matrix, const int (&rows)[Rows],
                                 const int* columns, float (&out)[Rows][Columns]) noexcept {
    static_assert(std::is_base_of_v<common::cpu::avx2::F32, Simd>,
                  "the int8 path is written against AVX2 registers");
    constexpr int kGroups = K / 64;
    const auto ones       = _mm256_set1_epi16(1);
    const auto nibble     = _mm256_set1_epi8(0x0F);
    // Bit 3 of each nibble is its sign, so flipping it in both nibbles at once turns the two's
    // complement nibble u into the offset-by-8 value u ^ 8 (0x88 is bit 3 of the low nibble and
    // bit 3 of the high one).
    const auto bias = _mm256_set1_epi8(static_cast<char>(0x88));
    // One vector accumulator per output and one reduction at the end: a horizontal sum per group
    // would cost more than the products it is summing.
    __m256 total[Rows][Columns];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { total[r][c] = _mm256_setzero_ps(); }
    }
    for (int group = 0; group < kGroups; ++group) {
        // The activation rows depend only on the group, so hoist them out of the row loop.
        __m256i even[Columns];
        __m256i odd[Columns];
        __m256i correction[Columns];
        float scale[Columns];
        for (int c = 0; c < Columns; ++c) {
            const auto* row = work.scratch.input_q8 + columns[c] * K + group * 64;
            even[c]       = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
            odd[c]        = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 32));
            // One lane carries the whole offset: the group's 8 * sum(x) is subtracted once, not
            // once per lane, because the lanes are summed at the end of the group.
            correction[c] = _mm256_setr_epi32(
                8 * work.scratch.input_sum[columns[c] * kGroups + group], 0, 0, 0, 0, 0, 0, 0);
            scale[c] = work.scratch.input_scale[columns[c] * kGroups + group];
        }
        for (int r = 0; r < Rows; ++r) {
            const auto* codes  = matrix.codes + std::size_t(rows[r]) * (K / 2) + group * 32;
            const auto flipped = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes)), bias);
            const auto low  = _mm256_and_si256(flipped, nibble);
            const auto high = _mm256_and_si256(_mm256_srli_epi16(flipped, 4), nibble);
            const float weight = common::cpu::avx2::fp16_to_f32(
                matrix.scales[std::size_t(rows[r]) * kGroups + group]);
            const auto weight_vector = _mm256_set1_ps(weight);
            for (int c = 0; c < Columns; ++c) {
                const auto pairs = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(low, even[c]), ones),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(high, odd[c]), ones)),
                    correction[c]);
                // Scale chain in the device order - gate[0] += (float)acc_g[0] * sg_lo * a0
                // (grouped_gate_up_i8_tile.cuh): weight scale first, activation scale second,
                // one add at the end. Two roundings where a fused scale[c] * weight had one.
                const auto scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(pairs), weight_vector);
                total[r][c] =
                    _mm256_add_ps(_mm256_mul_ps(scaled, _mm256_set1_ps(scale[c])), total[r][c]);
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { out[r][c] = common::cpu::avx2::reduce_sum(total[r][c]); }
    }
}

// port (sm_89): int16 dot product for 4-bit weights - the same tier as dot_q4_q8 with 258x
// finer activation codes. The activation plane stores natural-order int16 (two bytes a value),
// so the dot pays twice the bytes maddubs paid but keeps one instruction shape per 16 products.
//
// The packed weights hold weight 2b in the low nibble of byte b and 2b+1 in the high one,
// two's complement. Weight preparation runs once per 64-value group instead of once per
// 16-value half: one 32-byte load, XOR 0x88 - the same bias flip dot_q4_q8 pays, applied
// before the planes split so one instruction offsets both nibbles of every byte at once -
// then AND 0x0F / shift+AND split the even and odd nibble planes, and unpacklo/hi interleaves
// them inside each 128-bit lane. The four half-lanes come out in natural value order
// ([0..15] unpacklo low, [16..31] unpackhi low, [32..47] unpacklo high, [48..63] unpackhi
// high) - the same interleave decode_signed_q32_q5 uses for its 32-wide decoder, so the
// widening consumes the halves directly with no permute at all. vpmovsxbw widens the
// offset-by-8 nibble b = u ^ 8 signed (b stays 0..15, so widening is exact) and ONE
// word-domain subtract of 8 restores w = b - 8 - the same value the old per-half
// (x ^ 8) - 8 chain produced, at 17 instructions per row instead of 24. madd then pairs
// adjacent weights and values with no shuffles at all, where the int8 path had to interleave
// its rows. The activation rows are read through fused madd memory operands (the plane is
// L1-hot after quantise_input_i16), which leaves the vector accumulators out of the stack:
// the AVX2 build used to keep all four total registers in [rbp] slots at two columns, one
// load and one store per group each, and reload the nibble constants every iteration.
// Overflow: one group's partial sum is at most 64 * 8 * 32767 = 16777504 < 2^31, so the int32
// lanes of the four madds never wrap and the group total is exact.
// Out of line like dot_q4_q8: this only runs when the path is enabled, and inlining it would
// let it change the layout of the vector loop that runs when it is not.
template <class Simd, int K, int Rows, int Columns>
[[gnu::noinline]] void dot_q4_q16(Work& work, const Matrix& matrix, const int (&rows)[Rows],
                                  const int* columns, float (&out)[Rows][Columns]) noexcept {
    static_assert(std::is_base_of_v<common::cpu::avx2::F32, Simd>,
                  "the int16 path is written against AVX2 registers");
    constexpr int kGroups = K / 64;
    // The q8 bias trick shared with dot_q4_q8: 0x88 flips bit 3 of both nibbles at once, turning
    // each two's complement nibble u into the offset-by-8 form b = u ^ 8 before the planes
    // split, so the interleave below needs no XOR of its own. 0x0F picks each b out of its
    // byte; the word-domain 0x0008.. subtract restores w = b - 8.
    const auto bias   = _mm256_set1_epi8(static_cast<char>(0x88));
    const auto nibble = _mm256_set1_epi8(0x0F);
    const auto eight  = _mm256_set1_epi16(8);
    // One vector accumulator per output and one reduction at the end: a horizontal sum per group
    // would cost more than the products it is summing.
    __m256 total[Rows][Columns];
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { total[r][c] = _mm256_setzero_ps(); }
    }
    for (int group = 0; group < kGroups; ++group) {
        // One activation scale per column and group; the rows below reuse it.
        __m256 activation_scale[Columns];
        for (int c = 0; c < Columns; ++c) {
            activation_scale[c] =
                _mm256_set1_ps(work.scratch.input_scale[std::size_t(columns[c]) * kGroups + group]);
        }
        for (int r = 0; r < Rows; ++r) {
            const auto* codes = matrix.codes + std::size_t(rows[r]) * (K / 2) + group * 32;
            const auto flipped =
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes)), bias);
            const auto even   = _mm256_and_si256(flipped, nibble);
            const auto odd    = _mm256_and_si256(_mm256_srli_epi16(flipped, 4), nibble);
            // The 128-bit lanes of unpacklo/hi interleave their own halves of the group: the
            // half-lanes land as [0..15] (lo low), [16..31] (hi low), [32..47] (lo high),
            // [48..63] (hi high) - already in natural value order, no permute needed.
            const auto front = _mm256_unpacklo_epi8(even, odd);
            const auto back  = _mm256_unpackhi_epi8(even, odd);
            // Signed widening of b then one subtract of 8 restores the two's complement weight;
            // the four 16-value segments keep their original pairing with the activation plane.
            const auto w0 =
                _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(front)), eight);
            const auto w1 =
                _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(back)), eight);
            const auto w2 =
                _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(front, 1)), eight);
            const auto w3 =
                _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(back, 1)), eight);
            const auto weight_vector = _mm256_set1_ps(common::cpu::avx2::fp16_to_f32(
                matrix.scales[std::size_t(rows[r]) * kGroups + group]));
            for (int c = 0; c < Columns; ++c) {
                // The plane is L1-hot after quantise_input_i16, so the madd loads stay fused
                // memory operands and the activation rows never occupy vector registers.
                const auto* activation = reinterpret_cast<const __m256i*>(
                    work.scratch.input_q16 + std::size_t(columns[c]) * K + group * 64);
                const auto acc = _mm256_add_epi32(
                    _mm256_add_epi32(
                        _mm256_madd_epi16(w0, _mm256_loadu_si256(activation)),
                        _mm256_madd_epi16(w1, _mm256_loadu_si256(activation + 1))),
                    _mm256_add_epi32(
                        _mm256_madd_epi16(w2, _mm256_loadu_si256(activation + 2)),
                        _mm256_madd_epi16(w3, _mm256_loadu_si256(activation + 3))));
                // Scale chain in the device order - gate[0] += (float)acc_g[0] * sg_lo * a0
                // (grouped_gate_up_i8_tile.cuh): weight scale first, activation scale second,
                // one add at the end.
                const auto scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(acc), weight_vector);
                total[r][c] =
                    _mm256_add_ps(_mm256_mul_ps(scaled, activation_scale[c]), total[r][c]);
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) { out[r][c] = common::cpu::avx2::reduce_sum(total[r][c]); }
    }
}

// port (sm_89): the six-bit plane as 32 SIGNED codes. The split form's down pass carries this
// decoder already (routed_swiglu/cpu/split.cpp, decode_q6_signed32) and the two forms do not share
// a translation unit, so it is restated here rather than re-derived - the arithmetic is the
// device's, not this port's invention.
//
// A six-bit weight is nibble + 16 * upper, where `upper` is the two bits the row stores separately -
// and those two bits are the HIGH bits of a signed six-bit code, not an unsigned magnitude. The
// device decoder reads the assembled byte back as (v ^ 0x20) - 0x20 (ops/common/quant/integer.cuh,
// `unpack_q6_code`), so the code lands in [-32, 31]. Reading the same bits as an unsigned 0..63 and
// paying a flat 32 * sum(x) bias for it is the mistake the split form's history records: only the
// codes whose high field is 0 or 1 sit 32 below their value, so the correction leaves every weight
// with a 32-sized error whose sign follows the high field. Sign-extending bit 5 is the whole step,
// and with it the weights are exact and the group needs no bias term at all.
inline __m256i decode_q6_signed32(const std::uint8_t* codes, const std::uint8_t* high) noexcept {
    // Thirty-two nibbles out of sixteen bytes, in natural order - weight 2b from the low nibble of
    // byte b and weight 2b+1 from the high one.
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
    const __m128i nibble = _mm_set1_epi8(0x0F);
    const __m128i low    = _mm_and_si128(packed, nibble);
    const __m128i high_n = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble);
    const __m256i values =
        _mm256_set_m128i(_mm_unpackhi_epi8(low, high_n), _mm_unpacklo_epi8(low, high_n));

    // Eight bytes of two-bit planes, each byte holding four codes. Gather the byte that owns each
    // output position four times over, so the four positions become four different shifts.
    std::uint64_t bits;
    std::memcpy(&bits, high, sizeof(bits));
    alignas(32) static const std::uint8_t kGather[32] = {
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    const __m256i shuffled = _mm256_shuffle_epi8(
        _mm256_set1_epi64x(static_cast<long long>(bits)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(kGather)));

    // A byte mask decides which of the four shifts applies to which output byte, so the packed value
    // lands in natural order without an interleave step. The mask's low two bits are also the value
    // mask, which is why the shifts can use srli_epi16: any bit that crosses a byte boundary falls
    // outside those two bits and is masked away.
    alignas(32) static const std::uint8_t kPick[4][32] = {
        {3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0,
         3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0},
        {0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0,
         0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0},
        {0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0,
         0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0},
        {0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3,
         0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3}};
    __m256i upper = _mm256_setzero_si256();
    {
        // Four independent shift/mask pairs folded as a tree: the reference writes this as one
        // accumulating OR, which chains four dependent operations per decode and the decode is what
        // this dot's latency is made of. OR is associative, so the bytes are the same either way.
        const auto p0 = _mm256_and_si256(_mm256_srli_epi16(shuffled, 0),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kPick[0])));
        const auto p1 = _mm256_and_si256(_mm256_srli_epi16(shuffled, 2),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kPick[1])));
        const auto p2 = _mm256_and_si256(_mm256_srli_epi16(shuffled, 4),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kPick[2])));
        const auto p3 = _mm256_and_si256(_mm256_srli_epi16(shuffled, 6),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kPick[3])));
        upper = _mm256_or_si256(_mm256_or_si256(p0, p1), _mm256_or_si256(p2, p3));
    }
    // Two bits of upper are worth sixteen each, and the mask keeps the shift inside the byte: the
    // assembled code is nibble + upper * 16 in [0, 63], whose bit 5 is the sign of the six-bit value.
    const auto assembled = _mm256_add_epi8(
        values, _mm256_and_si256(_mm256_slli_epi16(upper, 4),
                                 _mm256_set1_epi8(static_cast<char>(0xF0))));
    // (v ^ 0x20) - 0x20 is the device decoder's own expression: it sign-extends bit 5 into the byte,
    // so 0..31 stay put and 32..63 become -32..-1.
    const auto sign = _mm256_set1_epi8(static_cast<char>(0x20));
    return _mm256_sub_epi8(_mm256_xor_si256(assembled, sign), sign);
}

// port (sm_89): int16 dot product for the six-bit down projection - the split form's
// row_dot_q6_q16 (routed_swiglu/cpu/split.cpp:512) in this form's shape. A six-bit code decoded to a
// signed byte IS the exact weight and madd_epi16 multiplies signed by signed, so this carries
// neither the bias term the four-bit nibble pays nor the sign trick the six-bit byte path pays: one
// group is sixty-four values as four sixteen-wide segments, four madds, and the group's two scales
// applied once at the end in the device order - weight scale first, activation scale second, one
// add - so the rounding order matches dot_q4_q16 and dot_q4_q8.
//
// Four independent accumulators over the group loop break the reduction chain rather than the
// decode, and - as in the split form - they narrow with the output count, because the float totals
// must not own more than eight vector registers once Rows * Columns is taken into account. The
// activation plane is L1-hot right after quantise_activation_i16, so the madds keep their loads as
// fused memory operands and the rows never occupy a vector register.
//
// Overflow: |w| <= 32 and |x| <= 32767 bound one group's partial sum at 64 * 32 * 32767 = 6.7e7,
// well inside the int32 lanes, so the accumulator is exact.
// Out of line like dot_q4_q8 / dot_q4_q16: this only runs when the path is enabled, and inlining it
// would let it change the layout of the vector loop that runs when it is not.
template <class Simd, int K, int Rows, int Columns>
[[gnu::noinline]] void dot_q6_q16(Work& work, const Matrix& matrix, const int (&rows)[Rows],
                                  const int* columns, float (&out)[Rows][Columns]) noexcept {
    static_assert(std::is_base_of_v<common::cpu::avx2::F32, Simd>,
                  "the int16 path is written against AVX2 registers");
    static_assert(K % 64 == 0, "the six-bit plane groups sixty-four values");
    constexpr int kGroups = K / 64;
    constexpr int kAccums = Rows * Columns <= 2 ? 4 : 2;
    __m256 total[kAccums][Rows][Columns];
    for (int a = 0; a < kAccums; ++a) {
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { total[a][r][c] = _mm256_setzero_ps(); }
        }
    }
    for (int group = 0; group < kGroups; ++group) {
        // One int32 accumulator per output, only inside the group: the scale application would have
        // to be a multiply per group either way, and the narrow lifetime keeps the registers free.
        __m256i acc[Rows][Columns];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) { acc[r][c] = _mm256_setzero_si256(); }
        }
        for (int r = 0; r < Rows; ++r) {
            const auto* codes = matrix.codes + std::size_t(rows[r]) * (K / 2) + group * 32;
            // The two-bit plane sits beside the nibbles: eight bytes a row per sixty-four values
            // for the four-bit weight, two bytes a value's worth more for the six-bit one - so the
            // row stride is (K / 8) * (Bits - 4) = K / 4 here, and a group takes 16 bytes.
            const auto* high = matrix.high + std::size_t(rows[r]) * (K / 4) + group * 16;
            // Half a group at a time: one 32-code decode holds two sixteen-value segments - its low
            // 128-bit lane is values [32h .. 32h+15] and its high lane the next sixteen - so the
            // decode is paid twice per group instead of four times. Integer adds are associative, so
            // folding the two segments one after the other lands on the same int32 partial the
            // reference's pairwise expression does.
            for (int half = 0; half < 2; ++half) {
                const auto decoded = decode_q6_signed32(codes + half * 16, high + half * 8);
                const auto front   = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(decoded));
                const auto back    = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(decoded, 1));
                for (int c = 0; c < Columns; ++c) {
                    const auto* activation =
                        reinterpret_cast<const __m256i*>(work.scratch.activation_q16 +
                                                         std::size_t(columns[c]) * K + group * 64 +
                                                         half * 32);
                    acc[r][c] = _mm256_add_epi32(
                        acc[r][c],
                        _mm256_add_epi32(_mm256_madd_epi16(front, _mm256_loadu_si256(activation)),
                                         _mm256_madd_epi16(back, _mm256_loadu_si256(activation + 1))));
                }
            }
        }
        const int slot = group % kAccums;
        for (int r = 0; r < Rows; ++r) {
            const auto weight_vector = _mm256_set1_ps(common::cpu::avx2::fp16_to_f32(
                matrix.scales[std::size_t(rows[r]) * kGroups + group]));
            for (int c = 0; c < Columns; ++c) {
                const auto activation_scale = _mm256_set1_ps(
                    work.scratch.activation_scale[std::size_t(columns[c]) * kGroups + group]);
                const auto scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(acc[r][c]), weight_vector);
                total[slot][r][c] =
                    _mm256_add_ps(_mm256_mul_ps(scaled, activation_scale), total[slot][r][c]);
            }
        }
    }
    for (int span = kAccums / 2; span > 0; span /= 2) {
        for (int a = 0; a < span; ++a) {
            for (int r = 0; r < Rows; ++r) {
                for (int c = 0; c < Columns; ++c) {
                    total[a][r][c] = _mm256_add_ps(total[a][r][c], total[a + span][r][c]);
                }
            }
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Columns; ++c) {
            out[r][c] = common::cpu::avx2::reduce_sum(total[0][r][c]);
        }
    }
}

// port (sm_89): quantise the SwiGLU activation plane to int16 in the same 64-value groups the
// six-bit down weights carry. This is the split form's quantise_floats_i16 (routed_swiglu/cpu/
// split.cpp:306) over this form's slot addressing: the plane is per (token, route) slot, and only
// the slots this chunk actually fills are quantised - the rest of it is uninitialised on purpose.
//
// The source is FLOAT. This form keeps the activation plane in FP32 (bf16-rounded when the device
// regime asks for it, work.plane_round), so nothing in here decodes anything: reading a BF16 plane
// as if it were FP16 is the mistake that once made a perplexity look 8.3% better, and passing the
// float plane straight through the same peak/scale rule is what keeps that class of bug out.
// Out of line so it cannot change the layout of the vector loop that runs when it is disabled.
template <class Simd>
[[gnu::noinline]] void quantise_activation_i16(Work& work, const CpuWorkerContext& worker,
                                                const int* slots, int count) noexcept {
    static_assert(std::is_base_of_v<common::cpu::avx2::F32, Simd>,
                  "the int16 plane is written against AVX2 registers");
    constexpr int kGroups = intermediate / 64;
    const auto range      = worker.range(static_cast<std::size_t>(kGroups) * count);
    for (auto g = range.begin; g < range.end; ++g) {
        const int index     = static_cast<int>(g) / kGroups;
        const int group     = static_cast<int>(g) % kGroups;
        const int slot      = slots[index];
        const float* source = work.scratch.activation + std::size_t(slot) * intermediate + group * 64;
        float peak          = 0.0F;
        for (int i = 0; i < 64; ++i) { peak = std::max(peak, std::fabs(source[i])); }
        const float scale   = peak > 0.0F ? peak / 32767.0F : 0.0F;
        const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
        work.scratch.activation_scale[std::size_t(slot) * kGroups + group] = scale;
        auto* out = work.scratch.activation_q16 + std::size_t(slot) * intermediate + group * 64;
        const auto factor = _mm256_set1_ps(inverse);
        for (int i = 0; i < 64; i += 16) {
            const auto first  = _mm256_mul_ps(_mm256_loadu_ps(source + i), factor);
            const auto second = _mm256_mul_ps(_mm256_loadu_ps(source + i + 8), factor);
            // packs_epi32 joins two epi32 vectors as [a0..a3 b0..b3 | a4..a7 b4..b7]; the
            // permute restores natural order, 16 codes to one unaligned store. Every product
            // stays within half an ulp of 32767, so the saturating pack can never clamp.
            const auto packed = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_cvtps_epi32(first), _mm256_cvtps_epi32(second)), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
        }
    }
}

// channel_block (the maximum unit width) lives in work.h.
//
// GateBits selects the gate/up plane's code width: 4 for the q4 family (q4_q5 / q4_q6), 8 for
// the Q8_G32_FP16 gate of q8_q8 (P4-B). The int8/int16 activation tiers and the bf16 gate dot
// are q4-gate-only paths (they decode packed nibbles), so GateBits == 8 always runs the float
// decode + FMA dot above.

template <class Simd, int GateBits, int Columns>
inline void gate_up(Work& work, const Group& group, int first, int channel, int begin,
                    unsigned bf16_columns) noexcept {
    constexpr int rows = Columns == 4 ? Simd::rows / 2 : Simd::rows;
    const std::conditional_t<Simd::bf16_gate, std::uint16_t, float>* input[Columns];
    for (int c = 0; c < Columns; ++c) {
        if constexpr (Simd::bf16_gate) {
            input[c] = work.args.input +
                       static_cast<std::size_t>(begin + group.tokens[first + c]) * hidden;
        } else {
            input[c] = work.scratch.input + group.tokens[first + c] * hidden;
        }
    }
    for (int i = channel; i < channel + work.block; i += rows / 2) {
        float values[rows][Columns];
        if (work.split_gate_up) {
            // q4native / e2 keep gate and up in separate banks. Compute each half with the same
            // optimized dot (int8/int16 when available) and interleave the two results exactly as
            // the fused 2I-row bank would have produced them.
            constexpr int half = rows / 2;
            int gate_indices[half];
            int up_indices[half];
            for (int r = 0; r < half; ++r) {
                gate_indices[r] = i + r;
                up_indices[r]   = i + r;
            }
            float gate_values[half][Columns];
            float up_values[half][Columns];
            const auto split_dot = [&](const Matrix& matrix, const int (&idx)[half],
                                       float (&out)[half][Columns]) {
                if constexpr (GateBits == 4) {
                    if constexpr (std::is_base_of_v<common::cpu::avx2::F32, Simd>) {
                        if (work.int8_path) {
                            dot_q4_q8<Simd, hidden, half, Columns>(
                                work, matrix, idx, group.tokens + first, out);
                            return;
                        }
                        if (work.int16_path) {
                            dot_q4_q16<Simd, hidden, half, Columns>(
                                work, matrix, idx, group.tokens + first, out);
                            return;
                        }
                    }
                }
                dot<Simd, GateBits, hidden>(matrix, idx, input, out);
            };
            bool split_done = false;
            if constexpr (Simd::bf16_gate && GateBits == 4) {
                unsigned mask = 0;
                for (int c = 0; c < Columns; ++c) {
                    mask |= 1U << group.tokens[first + c];
                }
                if ((bf16_columns & mask) == mask) {
                    int row_indices[half];
                    for (int r = 0; r < half; ++r) { row_indices[r] = i + r; }
                    Simd::gate_dot_split(group.gate, group.up, row_indices, input, values);
                    split_done = true;
                }
            }
            if (!split_done) {
                split_dot(group.gate, gate_indices, gate_values);
                split_dot(group.up, up_indices, up_values);
                for (int r = 0; r < half; ++r) {
                    for (int c = 0; c < Columns; ++c) {
                        values[2 * r][c]     = gate_values[r][c];
                        values[2 * r + 1][c] = up_values[r][c];
                    }
                }
            }
        } else {
        int indices[rows];
        for (int r = 0; r < rows / 2; ++r) {
            indices[2 * r]     = i + r;
            indices[2 * r + 1] = intermediate + i + r;
        }
        // The bf16 gate path only covers whole columns, so it is tried first and everything else
        // falls through to the bit-selected dot product.
        const auto run_default = [&]() noexcept {
            if constexpr (Simd::bf16_gate && GateBits == 4) {
                unsigned mask = 0;
                for (int c = 0; c < Columns; ++c) { mask |= 1U << group.tokens[first + c]; }
                if ((bf16_columns & mask) == mask) {
                    Simd::gate_dot(group.gate_up, indices, input, values);
                    return;
                }
            }
            dot<Simd, GateBits, hidden>(group.gate_up, indices, input, values);
        };
        if constexpr (GateBits == 4) {
            if constexpr (std::is_base_of_v<common::cpu::avx2::F32, Simd>) {
                if (work.int8_path) {
                    dot_q4_q8<Simd, hidden, rows, Columns>(work, group.gate_up, indices,
                                                           group.tokens + first, values);
                } else if (work.int16_path) {
                    dot_q4_q16<Simd, hidden, rows, Columns>(work, group.gate_up, indices,
                                                             group.tokens + first, values);
                } else {
                    run_default();
                }
            } else {
                run_default();
            }
        } else {
            run_default();
        }
        }
        for (int r = 0; r < rows / 2; ++r) {
            for (int c = 0; c < Columns; ++c) {
                const float value =
                    common::silu_stable(values[2 * r][c]) * values[2 * r + 1][c];
                // The grouped device kernel stores this plane as BF16 and feeds the down
                // projection from it, so round in that regime or the host fallback is more
                // precise than the path it is standing in for and the two diverge over the
                // layer stack; the token kernel stores FP32 below grouped_first and the plane
                // must stay unrounded there. plane_round tracks which regime the launch is in.
                work.scratch.activation[group.slots[first + c] * intermediate + i + r] =
                    work.plane_round ? common::bf16_round(value) : value;
            }
        }
    }
}

template <class Simd, int DownBits, int Columns>
inline void down(Work& work, const Group& group, int first, int channel,
                 float (&contributions)[max_token_block * top_k][channel_block]) noexcept {
    constexpr int rows = Columns == 4 ? Simd::rows / 2 : Simd::rows;
    const float* input[Columns];
    for (int c = 0; c < Columns; ++c) {
        input[c] = work.scratch.activation + group.slots[first + c] * intermediate;
    }
    for (int i = 0; i < work.block; i += rows) {
        int indices[rows];
        for (int r = 0; r < rows; ++r) { indices[r] = channel + i + r; }
        float values[rows][Columns];
        if constexpr (DownBits == 6 && std::is_base_of_v<common::cpu::avx2::F32, Simd>) {
            // port (sm_89): the down pass's int16 tier. It reads the plane quantise_activation_i16
            // filled between the two passes, and the slots its columns belong to (the same
            // `slots + first` window gate_up uses through `tokens + first`), so the dot never has to
            // re-derive which row of the plane this route owns.
            if (work.down16_path) {
                dot_q6_q16<Simd, intermediate, rows, Columns>(work, group.down, indices,
                                                              group.slots + first, values);
            } else {
                dot<Simd, DownBits, intermediate>(group.down, indices, input, values);
            }
        } else {
            dot<Simd, DownBits, intermediate>(group.down, indices, input, values);
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < Columns; ++c) {
                // port (sm_89): the grouped device kernel stores the per-expert down values as
                // a BF16 plane and folds the coefficients at the reduction
                // (grouped_swiglu.cu reduce_assignments); the token kernel keeps FP32. The
                // merge order itself is decided by the caller. plane_round picks the regime so
                // the half-layers stay aligned.
                contributions[group.slots[first + c]][i + r] =
                    work.plane_round ? common::bf16_round(values[r][c]) : values[r][c];
            }
        }
    }
}

// Where a route's time goes, per worker thread. Totals rather than averages: the caller divides once
// at print time, and because a barrier sits inside the measured region the gate/up number already
// includes the wait for the slowest lane - which is what the layer actually pays.
struct PhaseTotals {
    double gate_up_us    = 0.0;
    double down_us       = 0.0;
    std::uint64_t routes = 0;
    std::uint64_t chunks = 0;
};

inline PhaseTotals& phase_totals() {
    static thread_local PhaseTotals totals;
    return totals;
}

template <class Simd, int DownBits, int GateBits, bool FourColumns>
[[gnu::always_inline]] inline void compute_chunk(Work& work, const CpuWorkerContext& worker,
                                                 int begin, int columns,
                                                 unsigned bf16_columns) noexcept {
    // NINFER_CPU_PHASE: where a route's time actually goes. The dot itself measured 0.075 us for two
    // rows in isolation, three orders below what a route costs here, so the split below is what says
    // whether the remaining time is the weights coming out of memory, the quantisation, or the
    // arithmetic - three different fixes.
    static const bool phase_probe = std::getenv("NINFER_CPU_PHASE") != nullptr;
    const auto phase_begin = phase_probe ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
    const int blocks = intermediate / work.block;
    const auto tasks     = worker.range(work.task_count * blocks);
    for (auto index = tasks.begin; index < tasks.end; ++index) {
        const auto& task  = work.scratch.tasks[index / blocks];
        const auto& group = work.scratch.groups[task.group_index];
        const int channel = (index % blocks) * work.block;
        if constexpr (FourColumns) {
            if (task.columns == 4) {
                gate_up<Simd, GateBits, 4>(work, group, task.first_column, channel, begin,
                                          bf16_columns);
                continue;
            }
        }
        if (task.columns == 2) {
            gate_up<Simd, GateBits, 2>(work, group, task.first_column, channel, begin,
                                      bf16_columns);
        } else {
            gate_up<Simd, GateBits, 1>(work, group, task.first_column, channel, begin,
                                      bf16_columns);
        }
    }
    worker.barrier();
    const auto phase_gate = phase_probe ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
    // port (sm_89): the merge runs per token in route order, not in expert-group order: the
    // token device kernel sums values[p] for p ascending (token_swiglu.cu) and the grouped
    // reducer walks route 0..top_k (grouped_swiglu.cu reduce_assignments). slot = t * top_k + j
    // is exactly that order, so the down pass collects per-slot values and the merge replays
    // each token by ascending j. Group order differs whenever two tokens share experts in
    // swapped route positions, and fp32 addition is not associative.
    bool present[max_token_block * top_k]       = {};
    float coefficients[max_token_block * top_k] = {};
    for (int g = 0; g < work.group_count; ++g) {
        const auto& group = work.scratch.groups[g];
        for (int member = 0; member < group.count; ++member) {
            present[group.slots[member]]       = true;
            coefficients[group.slots[member]] = group.coefficients[member];
        }
    }
    if constexpr (std::is_base_of_v<common::cpu::avx2::F32, Simd>) {
        if (work.down16_path) {
            // One quantisation per chunk, not per output block: the down pass below reads the whole
            // activation plane once per block, and re-quantising it there would multiply the peak
            // scans by the number of blocks. Only the slots this chunk holds are touched - the rest
            // of the plane is uninitialised on purpose and nothing reads it.
            int quantised_slots[max_token_block * top_k];
            int quantised_count = 0;
            for (int slot = 0; slot < columns * top_k; ++slot) {
                if (present[slot]) { quantised_slots[quantised_count++] = slot; }
            }
            quantise_activation_i16<Simd>(work, worker, quantised_slots, quantised_count);
            worker.barrier();
        }
    }
    const auto outputs = worker.range(hidden / work.block);
    for (auto block = outputs.begin; block < outputs.end; ++block) {
        const int channel = block * work.block;
        float accumulated[max_token_block][channel_block]{};
        // Uninitialised on purpose: only slots marked present are written by the down pass
        // below and read by the merge, and every present slot is fully written for this block.
        float contributions[max_token_block * top_k][channel_block];
        if constexpr (FourColumns) {
            for (int index = 0; index < work.task_count; ++index) {
                const auto& task  = work.scratch.tasks[index];
                const auto& group = work.scratch.groups[task.group_index];
                if (task.columns == 4) {
                    down<Simd, DownBits, 4>(work, group, task.first_column, channel,
                                            contributions);
                    continue;
                }
                if (task.columns == 2) {
                    down<Simd, DownBits, 2>(work, group, task.first_column, channel,
                                            contributions);
                } else {
                    down<Simd, DownBits, 1>(work, group, task.first_column, channel,
                                            contributions);
                }
            }
        } else {
            for (int g = 0; g < work.group_count; ++g) {
                const auto& group = work.scratch.groups[g];
                for (int first = 0; first < group.count; first += 2) {
                    if (first + 1 < group.count) {
                        down<Simd, DownBits, 2>(work, group, first, channel, contributions);
                    } else {
                        down<Simd, DownBits, 1>(work, group, first, channel, contributions);
                    }
                }
            }
        }
        for (int t = 0; t < columns; ++t) {
            for (int j = 0; j < top_k; ++j) {
                const int slot = t * top_k + j;
                if (!present[slot]) { continue; }
                for (int i = 0; i < work.block; ++i) {
                    accumulated[t][i] += coefficients[slot] * contributions[slot][i];
                }
            }
        }
        for (int t = 0; t < columns; ++t) {
            auto* output =
                work.args.output + static_cast<std::size_t>(begin + t) * hidden + channel;
            for (int i = 0; i < work.block; ++i) { output[i] = accumulated[t][i]; }
        }
    }
    if (phase_probe) {
        const auto phase_end = std::chrono::steady_clock::now();
        auto& totals         = phase_totals();
        totals.gate_up_us +=
            std::chrono::duration<double, std::micro>(phase_gate - phase_begin).count();
        totals.down_us += std::chrono::duration<double, std::micro>(phase_end - phase_gate).count();
        totals.routes += static_cast<std::uint64_t>(work.task_count);
        ++totals.chunks;
    }
}

// Keep the wide-column specializations outside the worker's live register range.
template <class Simd, int DownBits, int GateBits, bool FourColumns>
[[gnu::noinline]] void compute_wide_chunk(Work& work, const CpuWorkerContext& worker, int begin,
                                          int columns, unsigned bf16_columns) noexcept {
    compute_chunk<Simd, DownBits, GateBits, FourColumns>(work, worker, begin, columns,
                                                         bf16_columns);
}

// port (sm_89): quantise the input row to int8 in 64-value groups - the width the weight scales
// already use - so the q4 dot product can multiply 32 weights per instruction pair instead of
// decoding eight at a time. Decode is 44% of this kernel, which is what makes the rounding error
// (~0.1-0.5%, inside the split gate's 1% tolerance) worth paying. Out of line so it cannot change
// the layout of the vector loop that runs when the path is disabled.
template <class Simd>
[[gnu::noinline]] void quantise_input(Work& work, const CpuWorkerContext& worker,
                                      int columns) noexcept {
    constexpr int kGroups = hidden / 64;
    const auto range      = worker.range(kGroups * columns);
    for (auto g = range.begin; g < range.end; ++g) {
        const int column    = static_cast<int>(g) / kGroups;
        const int group     = static_cast<int>(g) % kGroups;
        const float* source = work.scratch.input + column * hidden + group * 64;
        float peak          = 0.0F;
        for (int i = 0; i < 64; ++i) { peak = std::max(peak, std::fabs(source[i])); }
        const float scale   = peak > 0.0F ? peak / 127.0F : 0.0F;
        const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
        work.scratch.input_scale[column * kGroups + group] = scale;
        auto* out = work.scratch.input_q8 + column * hidden + group * 64;
        // The packed weights give weight 2b in the low nibble of byte b and 2b+1 in the high
        // one, so the activations are stored even-first and odd-second: the two nibble halves
        // then multiply straight against the two halves of the row, with no shuffle at all.
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int even = std::clamp(static_cast<int>(std::lrint(source[2 * i] * inverse)), -127, 127);
            const int odd  = std::clamp(static_cast<int>(std::lrint(source[2 * i + 1] * inverse)), -127, 127);
            out[i]      = static_cast<std::int8_t>(even);
            out[32 + i] = static_cast<std::int8_t>(odd);
            sum += even + odd;
        }
        work.scratch.input_sum[column * kGroups + group] = sum;
    }
}

// port (sm_89): quantise the input row to int16 in the same 64-value groups as quantise_input,
// with the same degenerate semantics (an all-zero group keeps scale zero and codes zero). The
// int16 gate tier pays this once per row to buy 258x finer codes; the peak scan stays scalar so
// NaN and degenerate inputs behave exactly like the int8 tier. cvtepi32 rounds like lrint (both
// take MXCSR), and every x * (1/scale) product stays within half an ulp of 32767, so the
// saturating pack below can never clamp. Natural value order, one store per 16 values.
// Out of line so it cannot change the layout of the vector loop that runs when it is disabled.
template <class Simd>
[[gnu::noinline]] void quantise_input_i16(Work& work, const CpuWorkerContext& worker,
                                          int columns) noexcept {
    constexpr int kGroups = hidden / 64;
    const auto range      = worker.range(kGroups * columns);
    for (auto g = range.begin; g < range.end; ++g) {
        const int column    = static_cast<int>(g) / kGroups;
        const int group     = static_cast<int>(g) % kGroups;
        const float* source = work.scratch.input + column * hidden + group * 64;
        float peak          = 0.0F;
        for (int i = 0; i < 64; ++i) { peak = std::max(peak, std::fabs(source[i])); }
        const float scale   = peak > 0.0F ? peak / 32767.0F : 0.0F;
        const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
        work.scratch.input_scale[column * kGroups + group] = scale;
        auto* out         = work.scratch.input_q16 + column * hidden + group * 64;
        const auto factor = _mm256_set1_ps(inverse);
        for (int i = 0; i < 64; i += 16) {
            const auto first  = _mm256_mul_ps(_mm256_loadu_ps(source + i), factor);
            const auto second = _mm256_mul_ps(_mm256_loadu_ps(source + i + 8), factor);
            // packs_epi32 joins two epi32 vectors as [a0..a3 b0..b3 | a4..a7 b4..b7]; the
            // permute restores natural order, 16 codes to one unaligned store.
            const auto packed = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(_mm256_cvtps_epi32(first), _mm256_cvtps_epi32(second)), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
        }
    }
}

template <class Simd, int DownBits, int GateBits>
void compute(void* argument, const CpuWorkerContext& worker) noexcept {
    auto& work = *static_cast<Work*>(argument);
    static const bool phase_probe = std::getenv("NINFER_CPU_PHASE") != nullptr;
    const auto mark = [] {
        return phase_probe ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
    };
    const auto since = [](const auto& a, const auto& b) {
        return phase_probe ? std::chrono::duration<double, std::micro>(b - a).count() : 0.0;
    };
    double prep_us = 0.0;
    double convert_us = 0.0;
    double quantise_us = 0.0;
    const auto wall_begin = mark();
    for (int begin = 0; begin < work.args.tokens;) {
        const int columns = std::min(work.plan.token_block, work.args.tokens - begin);
        const auto phase_prep = mark();
        // Caller-prepared metadata is published with run(); worker-prepared metadata
        // is published with the input barrier. Later chunks reuse joined scratch.
        if (begin != 0 || Simd::first_chunk == FirstChunkPreparation::Worker) {
            if (worker.rank() == 0) { prepare_chunk(work, begin, columns); }
        }
        const auto phase_convert = mark();
        prep_us += since(phase_prep, phase_convert);
        if constexpr (!Simd::bf16_gate) {
            const auto input_range = worker.range(hidden * columns / Simd::lanes);
            for (auto v = input_range.begin; v < input_range.end; ++v) {
                const int index = v * Simd::lanes;
                Simd::store(
                    work.scratch.input + index,
                    Simd::bf16(work.args.input + static_cast<std::size_t>(begin) * hidden + index));
            }
        }
        const auto phase_quantise = mark();
        convert_us += since(phase_convert, phase_quantise);
        if (begin != 0 || !Simd::bf16_gate) { worker.barrier(); }
        // port (sm_89, P4-B): the quantised activation tiers feed the q4 gate's nibble dot
        // only — a Q8 gate decodes float codes and never reads the plane.
        if constexpr (GateBits == 4) {
            if (work.int8_path) {
                quantise_input<Simd>(work, worker, columns);
                worker.barrier();
            } else if (work.int16_path) {
                // The int16 tier replaces the int8 quantisation pass instead of running beside it.
                quantise_input_i16<Simd>(work, worker, columns);
                worker.barrier();
            }
        }
        const auto phase_chunk = mark();
        quantise_us += since(phase_quantise, phase_chunk);
        // port (sm_89): a split layer routes to a handful of experts, so at 16 channels per unit
        // the team gets 32 units per expert - one or two each, with a barrier on both sides.
        // Halving the unit doubles the units and lets the same team work; with eight experts the
        // wider unit wins instead. Sizes measured with bench/ops/moe_cpu_bench.
        //
        // NINFER_CPU_UNIT_BIAS is a measurement switch on the threshold, not a policy: the default
        // is the measured eight. A decode route is one expert on one column, which is forty units
        // for a four-lane team - right at the boundary - so which side it lands on decides how much
        // of the team is ever busy.
        static const int unit_bias = [] {
            const char* value = std::getenv("NINFER_CPU_UNIT_BIAS");
            if (value != nullptr && *value != '\0') {
                const long bias = std::strtol(value, nullptr, 10);
                return bias > 0 ? static_cast<int>(bias) : 8;
            }
            return 8;
        }();
        const int units = work.task_count * (intermediate / channel_block);
        work.block = (work.workers > 1 && units < work.workers * unit_bias) ? channel_block / 2
                                                                          : channel_block;
        unsigned bf16_columns = 0;
        if constexpr (Simd::bf16_gate && GateBits == 4) {
            bf16_columns = Simd::safe_columns(
                work.args.input + static_cast<std::size_t>(begin) * hidden, columns);
        }
        if constexpr (Simd::max_columns == 4) {
            if (work.has_four_columns) {
                compute_wide_chunk<Simd, DownBits, GateBits, true>(work, worker, begin, columns,
                                                                    bf16_columns);
            } else {
                compute_wide_chunk<Simd, DownBits, GateBits, false>(work, worker, begin, columns,
                                                                    bf16_columns);
            }
        } else {
            compute_chunk<Simd, DownBits, GateBits, false>(work, worker, begin, columns,
                                                            bf16_columns);
        }
        begin += columns;
        // Protect shared scratch before the next chunk; the final join is provided by run().
        if (begin < work.args.tokens) { worker.barrier(); }
    }
    if (phase_probe) {
        const auto wall_end = mark();
        const auto& totals  = phase_totals();
        const double chunks = totals.chunks > 0 ? static_cast<double>(totals.chunks) : 1.0;
        const double wall   = since(wall_begin, wall_end) / chunks;
        const double prep   = prep_us / chunks;
        const double cv     = convert_us / chunks;
        const double qu     = quantise_us / chunks;
        const double gate   = totals.gate_up_us / chunks;
        const double down   = totals.down_us / chunks;
        const double known  = gate + down + prep + cv + qu;
        std::fprintf(
            stderr,
            "[cpu-phase] routes=%llu chunks=%llu | per chunk: prep=%.1f convert=%.1f "
            "quantise=%.1f gate_up=%.1f down=%.1f us | accounted=%.0f%% of %.1f us wall\n",
            static_cast<unsigned long long>(totals.routes),
            static_cast<unsigned long long>(totals.chunks), prep, cv, qu, gate, down,
            wall > 0.0 ? 100.0 * known / wall : 0.0, wall);
        std::fflush(stderr);
    }
}

template <class Simd>
constexpr Kernel make_kernel() {
    return {.run =
                [](void* argument, const CpuWorkerContext& worker) noexcept {
                    const Work& work = *static_cast<Work*>(argument);
                    // port (sm_89, P4-B): the (gate_bits, down_bits) pairs the shapes produce —
                    // (4, 5) / (4, 6) for the q4 family, (8, 8) for q8_q8.
                    if (work.plan.gate_bits == 8) {
                        compute<Simd, 8, 8>(argument, worker);
                    } else if (work.plan.down_bits == 6) {
                        compute<Simd, 6, 4>(argument, worker);
                    } else {
                        compute<Simd, 5, 4>(argument, worker);
                    }
                },
            .first_chunk = Simd::first_chunk};
}

} // namespace ninfer::ops::detail::moe_cpu::groupwise_int
