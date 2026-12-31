// Host-only numeric gate for the reserved rk4v4 INT8 IMMA prompt-attention path (task-9).
//
// The CUDA kernel that will consume src/ops/softmax_attention/qsa/rk4v4_i8.h is designed in
// docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md and not wired yet. What can
// be pinned today is the arithmetic the kernel must reproduce:
//   * NINFER_QSA_RK4V4_I8 policy parsing (default off, Strata-style truthiness, reserved knob);
//   * split2 (hi/lo int8, 16-bit precision) bounds and reconstruction;
//   * the rk4v4 nibble convention (low nibble = even dim, matching rk4_codec.cuh);
//   * the INT8 QK group (split2 Q vs exact int8 K codes, group scale after the integer dot);
//   * the INT8 PV group (per-chunk per-row max normalization of p * V group scale);
//   * a full 2-chunk (64-key) rk4v4 attention row: the simulated INT8 path and a simulation of
//     the current FP16 R0 path are both compared against an FP64 reference evaluated on the
//     decoded int4 codes. The INT8 path is expected to be at least as accurate as the FP16 path
//     (the split2 Q/P carries ~15 bits where FP16 carries ~11), not bit-identical to it.
//
// Nothing here launches a GPU kernel; the test returns 0 on success and 77 (skip) never.

#include "ops/softmax_attention/cpu/hadamard_d256.h"
#include "ops/softmax_attention/qsa/rk4v4_i8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ninfer::ops::detail::qsa::rk4v4_i8;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa rk4v4 i8 math: %s failed\n", label.c_str());
        ++failures;
    }
}

// ---------------------------------------------------------------------------------------------
// Deterministic RNG (xorshift64*) and IEEE FP16 round-trip helpers. The FP16 helpers are local
// so this test stays free of CUDA headers (it must run on a host without a device).
// ---------------------------------------------------------------------------------------------
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    std::uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 2685821657736338717ull;
    }
    // Uniform in [0,1).
    double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    // Uniform in [lo, hi).
    double uniform(double lo, double hi) { return lo + (hi - lo) * unit(); }
    double normal() {
        // Box-Muller; magnitudes are all that matter for the arithmetic gates.
        const double u1 = std::max(unit(), 1e-12);
        const double u2 = unit();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

std::uint16_t float_to_half(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const int exponent        = int((bits >> 23) & 0xffu) - 127;
    std::uint32_t mantissa    = bits & 0x7fffffu;
    if (exponent > 15) { return std::uint16_t(sign | 0x7c00u); }
    if (exponent < -24) { return std::uint16_t(sign); }
    if (exponent < -14) {
        // Subnormal: implicit 1 plus the mantissa shifted to the 10-bit subnormal grid.
        mantissa |= 0x800000u;
        const int shift = -14 - exponent + 13;
        std::uint32_t half = mantissa >> shift;
        const std::uint32_t rem = mantissa & ((1u << shift) - 1u);
        const std::uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) { ++half; }
        return std::uint16_t(sign | half);
    }
    std::uint32_t half = (std::uint32_t(exponent + 15) << 10) | (mantissa >> 13);
    const std::uint32_t rem = mantissa & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) { ++half; }
    return std::uint16_t(sign | half);
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1fu;
    const std::uint32_t mantissa = h & 0x3ffu;
    std::uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int e = -14;
            std::uint32_t m = mantissa;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float round_to_half(float x) { return half_to_float(float_to_half(x)); }

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr)
        unsetenv(name);
    else
        setenv(name, value, 1);
#endif
}

// ---------------------------------------------------------------------------------------------
// An rk4v4 row as the kernel sees it: 4 groups of (64 int4 codes, 1 FP16 scale).
// The writer is prepare_cache.cuh store_rk_int4: absmax per 64-dim group, FP16 scale
// absmax/7, code = clamp(rint(value / scale), -7, 7), low nibble = even dim.
// ---------------------------------------------------------------------------------------------
struct Rk4v4Row {
    int codes[kHeadDim];         // -8..7 as decoded
    std::uint32_t words[kHeadDim / 8];  // 32 words = 128 packed bytes
    float scales[kGroups];       // half-rounded scales widened to float
};

Rk4v4Row encode_rk4v4_row(const float values[kHeadDim]) {
    Rk4v4Row row{};
    std::uint8_t bytes[kHeadDim / 2] = {};
    for (int g = 0; g < kGroups; ++g) {
        float absmax = 0.0f;
        for (int d = 0; d < kGroupDim; ++d)
            absmax = std::max(absmax, std::fabs(values[g * kGroupDim + d]));
        const float scale = absmax > 0.0f ? round_to_half(absmax / 7.0f) : 0.0f;
        row.scales[g]     = scale;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int d = 0; d < kGroupDim; ++d) {
            const int dim = g * kGroupDim + d;
            int code = scale > 0.0f ? int(std::rint(values[dim] * inverse)) : 0;
            code     = std::max(-7, std::min(7, code));
            row.codes[dim] = code;
            const std::uint8_t nibble = std::uint8_t(code) & 0x0fu;
            if ((dim & 1) == 0)
                bytes[dim / 2] = std::uint8_t((bytes[dim / 2] & 0xf0u) | nibble);
            else
                bytes[dim / 2] = std::uint8_t((bytes[dim / 2] & 0x0fu) | (nibble << 4));
        }
    }
    for (int w = 0; w < kHeadDim / 8; ++w) {
        std::uint32_t word = 0;
        for (int b = 0; b < 4; ++b) word |= std::uint32_t(bytes[4 * w + b]) << (8 * b);
        row.words[w] = word;
    }
    return row;
}

void group_words(const Rk4v4Row& row, int group, std::uint32_t words[8]) {
    for (int w = 0; w < 8; ++w) words[w] = row.words[group * 8 + w];
}

float decoded(const Rk4v4Row& row, int d) {
    return float(row.codes[d]) * row.scales[d / kGroupDim];
}

// ---------------------------------------------------------------------------------------------
// 1. Environment policy
// ---------------------------------------------------------------------------------------------
void env_policy() {
    set_env("NINFER_QSA_RK4V4_I8", nullptr);
    check(!rk4v4_i8_requested(), "env unset is off");
    set_env("NINFER_QSA_RK4V4_I8", "");
    check(!rk4v4_i8_requested(), "env empty is off");
    for (const char* off : {"0", "00", "false", "False", "no", "No", "n", "N"}) {
        set_env("NINFER_QSA_RK4V4_I8", off);
        check(!rk4v4_i8_requested(), std::string("env off value ") + off);
    }
    for (const char* on : {"1", "2", "true", "True", "yes", "on", "y"}) {
        set_env("NINFER_QSA_RK4V4_I8", on);
        check(rk4v4_i8_requested(), std::string("env on value ") + on);
    }
    set_env("NINFER_QSA_RK4V4_I8", nullptr);
}

// ---------------------------------------------------------------------------------------------
// 2. split2 bounds and reconstruction
// ---------------------------------------------------------------------------------------------
void split2_contract() {
    Rng rng(0x51f2a);
    double worst = 0.0;
    for (int i = 0; i < 200000; ++i) {
        const float x = float(rng.uniform(-127.0, 127.0));
        int hi = 0, lo = 0;
        split2(x, hi, lo);
        if (hi < -128 || hi > 127 || lo < -128 || lo > 127) {
            check(false, "split2 code out of int8 range");
            return;
        }
        worst = std::max(worst, double(std::fabs(join2(hi, lo) - x)));
    }
    // X = rint(x*256) is within 1/2 of 256x, so the reconstruction is within 1/512.
    check(worst <= 1.0 / 512.0 + 1e-6, "split2 reconstruction within 1/512");
    for (const float x : {0.0f, 1.0f, -1.0f, 127.0f, -127.0f, 127.0f - 1.0f / 256.0f}) {
        int hi = 0, lo = 0;
        split2(x, hi, lo);
        check(std::fabs(join2(hi, lo) - x) <= 1.0 / 512.0 + 1e-5,
              "split2 endpoint " + std::to_string(x));
    }
    // Exact integers up to 127 reconstruct exactly: X = x*256 = hi*256 + lo.
    for (int x = -127; x <= 127; x += 7) {
        int hi = 0, lo = 0;
        split2(float(x), hi, lo);
        check(lo == 0 && hi == x, "split2 integer " + std::to_string(x));
    }
}

// ---------------------------------------------------------------------------------------------
// 3. rk4v4 nibble convention against rk4_codec.cuh rk4_pack / rk4_unpack
// ---------------------------------------------------------------------------------------------
void nibble_convention() {
    int codes[8] = {-8, -1, 0, 7, 7, -7, 3, -4};
    std::uint8_t bytes[4];
    for (int k = 0; k < 4; ++k) {
        const auto pack = [](int lo, int hi) -> std::uint8_t {
            return std::uint8_t((std::uint8_t(lo) & 0x0f) | ((std::uint8_t(hi) & 0x0f) << 4));
        };
        bytes[k] = pack(codes[2 * k], codes[2 * k + 1]);
    }
    for (int k = 0; k < 4; ++k) {
        const auto unpack = [](std::uint8_t packed, int high) -> int {
            int code = high ? (packed >> 4) : (packed & 0x0f);
            if (code >= 8) code -= 16;
            return code;
        };
        check(unpack(bytes[k], 0) == codes[2 * k], "rk4 low nibble is the even dim");
        check(unpack(bytes[k], 1) == codes[2 * k + 1], "rk4 high nibble is the odd dim");
    }
    std::uint32_t word = 0;
    for (int k = 0; k < 4; ++k) word |= std::uint32_t(bytes[k]) << (8 * k);
    int out[8];
    unpack_int4x8(word, out);
    for (int k = 0; k < 8; ++k) check(out[k] == codes[k], "unpack_int4x8 matches rk4_unpack");
}

// ---------------------------------------------------------------------------------------------
// 4/5. QK accuracy: INT8 split2 path vs FP64 exact and vs an FP16-inputs simulation
// ---------------------------------------------------------------------------------------------
struct ScoreErrors {
    double int8_max_abs = 0.0, int8_max_rel = 0.0;
    double fp16_max_abs = 0.0, fp16_max_rel = 0.0;
    double int8_rms = 0.0, fp16_rms = 0.0;
    int trials = 0;
    int int8_worse = 0;
};

void qk_accuracy() {
    Rng rng(0x954a11);
    ScoreErrors e;
    for (int trial = 0; trial < 4000; ++trial) {
        float q[kHeadDim];
        float magnitude = float(rng.uniform(0.05, 4.0));
        for (int d = 0; d < kHeadDim; ++d) q[d] = float(rng.normal()) * magnitude;

        // INT8 Q groups (the kernel quantizes per query row per 64-dim group).
        std::uint32_t q_hi[kGroups][16], q_lo[kGroups][16];
        float q_inv[kGroups];
        for (int g = 0; g < kGroups; ++g)
            quantize_q_group(q + g * kGroupDim, q_hi[g], q_lo[g], q_inv[g]);

        // K row: 4 independent groups, each with its own code range and FP16 scale.
        Rk4v4Row row{};
        for (int g = 0; g < kGroups; ++g) {
            const float scale = round_to_half(float(rng.uniform(0.004, 3.0)));
            row.scales[g]     = scale;
            const int limit   = 1 + int(rng.next() % 7);  // 1..7, exercises partial ranges
            std::uint8_t bytes[kGroupDim / 2];
            for (int d = 0; d < kGroupDim; ++d) {
                const int code = int(rng.next() % (2 * limit + 1)) - limit;
                row.codes[g * kGroupDim + d] = code;
                const std::uint8_t nibble = std::uint8_t(code) & 0x0fu;
                if ((d & 1) == 0)
                    bytes[d / 2] = std::uint8_t((bytes[d / 2] & 0xf0u) | nibble);
                else
                    bytes[d / 2] = std::uint8_t((bytes[d / 2] & 0x0fu) | (nibble << 4));
            }
            for (int w = 0; w < 8; ++w) {
                std::uint32_t word = 0;
                for (int b = 0; b < 4; ++b) word |= std::uint32_t(bytes[4 * w + b]) << (8 * b);
                row.words[g * 8 + w] = word;
            }
        }

        double exact = 0.0, int8_score = 0.0, fp16_score = 0.0;
        double conditioned = 0.0;
        for (int g = 0; g < kGroups; ++g) {
            std::uint32_t k_words[8];
            group_words(row, g, k_words);
            int8_score += double(qk_group_score(q_hi[g], q_lo[g], k_words, q_inv[g], row.scales[g]));
            for (int d = 0; d < kGroupDim; ++d) {
                const int dim = g * kGroupDim + d;
                const double product = double(q[dim]) * double(decoded(row, dim));
                exact += product;
                conditioned += std::fabs(product);
                fp16_score += double(round_to_half(q[dim])) *
                              double(round_to_half(decoded(row, dim)));
            }
        }
        const double int8_err = std::fabs(int8_score - exact);
        const double fp16_err = std::fabs(fp16_score - exact);
        e.int8_max_abs      = std::max(e.int8_max_abs, int8_err);
        e.fp16_max_abs      = std::max(e.fp16_max_abs, fp16_err);
        e.int8_rms += int8_err * int8_err;
        e.fp16_rms += fp16_err * fp16_err;
        if (conditioned > 0.0) {
            e.int8_max_rel = std::max(e.int8_max_rel, int8_err / conditioned);
            e.fp16_max_rel = std::max(e.fp16_max_rel, fp16_err / conditioned);
        }
        if (int8_err > fp16_err) ++e.int8_worse;
        ++e.trials;
    }
    const double int8_rms = std::sqrt(e.int8_rms / e.trials);
    const double fp16_rms = std::sqrt(e.fp16_rms / e.trials);
    std::printf("  QK(256d, 4x64 groups, %d trials): int8 max|d|=%.3e (rel %.3e, rms %.3e) | "
                "fp16 max|d|=%.3e (rel %.3e, rms %.3e) | int8 worse in %d trials\n",
                e.trials, e.int8_max_abs, e.int8_max_rel, int8_rms, e.fp16_max_abs,
                e.fp16_max_rel, fp16_rms, e.int8_worse);
    // The split2 16-bit Q carries ~1.5e-5 of the group maximum per element; the FP16 Q and the
    // FP16-decoded K carry ~4.9e-4 relative. The conditioned relative error of the INT8 score is
    // bounded well below 1e-4, and the FP16 path is expected to be the less accurate of the two.
    check(e.int8_max_rel <= 1e-4, "int8 QK conditioned relative error <= 1e-4");
    check(int8_rms < fp16_rms, "int8 QK RMS error below the FP16 path");
    check(e.int8_max_abs <= e.fp16_max_abs * 1.25 + 1e-6,
          "int8 QK worst-case error within 1.25x of the FP16 path");
}

// ---------------------------------------------------------------------------------------------
// 6. PV accuracy: INT8 split2 A operand vs FP64 exact and vs an FP16-inputs simulation
// ---------------------------------------------------------------------------------------------
void pv_accuracy() {
    Rng rng(0x77a11);
    struct PvErrors {
        double int8_max_abs = 0.0, fp16_max_abs = 0.0;
        double int8_rms = 0.0, fp16_rms = 0.0;
        double peak = 0.0;
        int trials = 0;
    } e;
    const int keys = kKeyChunk;
    std::vector<float> p(keys), v_scale(keys), out_i8(kGroupDim), out_f16(kGroupDim);
    std::vector<int> v_codes(keys * kGroupDim);
    for (int trial = 0; trial < 2000; ++trial) {
        // Unnormalized online-softmax weights with a wide dynamic range, like a real row.
        for (int j = 0; j < keys; ++j) p[j] = float(std::exp(rng.uniform(-14.0, 0.0)));
        for (int j = 0; j < keys; ++j)
            v_scale[j] = round_to_half(float(rng.uniform(0.008, 4.0)));
        for (int j = 0; j < keys; ++j)
            for (int d = 0; d < kGroupDim; ++d)
                v_codes[j * kGroupDim + d] = int(rng.next() % 15) - 7;
        pv_group(p.data(), v_scale.data(), v_codes.data(), keys, out_i8.data());
        for (int d = 0; d < kGroupDim; ++d) {
            double exact = 0.0, fp16 = 0.0;
            for (int j = 0; j < keys; ++j) {
                const double code = double(v_codes[j * kGroupDim + d]);
                exact += double(p[j]) * (code * double(v_scale[j]));
                fp16 += double(round_to_half(p[j])) *
                        double(round_to_half(float(code * double(v_scale[j]))));
            }
            e.peak = std::max(e.peak, std::fabs(exact));
            const double ei = std::fabs(double(out_i8[d]) - exact);
            const double ef = std::fabs(fp16 - exact);
            e.int8_max_abs = std::max(e.int8_max_abs, ei);
            e.fp16_max_abs = std::max(e.fp16_max_abs, ef);
            e.int8_rms += ei * ei;
            e.fp16_rms += ef * ef;
        }
        ++e.trials;
    }
    const double int8_rms = std::sqrt(e.int8_rms / (e.trials * kGroupDim));
    const double fp16_rms = std::sqrt(e.fp16_rms / (e.trials * kGroupDim));
    const double peak_relative = e.peak > 0.0 ? e.int8_max_abs / e.peak : 0.0;
    std::printf("  PV(32 keys x 64 dims, %d trials): int8 max|d|=%.3e (%.2e of peak) rms=%.3e | "
                "fp16 max|d|=%.3e rms=%.3e | worst peak=%.3e\n",
                e.trials, e.int8_max_abs, peak_relative, int8_rms, e.fp16_max_abs, fp16_rms,
                e.peak);
    // The unnormalized row's magnitude scales with the probabilities and V scales; what is bounded
    // is the error relative to the largest output magnitude the row ever reaches.
    check(peak_relative <= 1e-4, "int8 PV error <= 1e-4 of the row peak");
    check(int8_rms < fp16_rms, "int8 PV RMS error below the FP16 path");
    check(e.int8_max_abs <= e.fp16_max_abs + 1e-6,
          "int8 PV worst-case error not above the FP16 path");
}

// ---------------------------------------------------------------------------------------------
// 7. Full attention row on rk4v4 data: 64 keys in two 32-key chunks (second partial), online
//    softmax, FP16 R0 simulation vs INT8 design simulation vs FP64 reference.
// ---------------------------------------------------------------------------------------------
struct AttentionErrors {
    double int8_max_abs = 0.0, fp16_max_abs = 0.0;
    double int8_rms = 0.0, fp16_rms = 0.0;
    int trials = 0;
};

AttentionErrors attention_rows() {
    Rng rng(0xa77e);
    AttentionErrors e;
    constexpr int chunks[2] = {32, 16};  // second chunk partial: the tail of 48 keys
    constexpr int total_keys = chunks[0] + chunks[1];
    const float scale_log2 = 1.4426950408889634f / 16.0f;
    const auto exp2_approx = [](float x) { return std::exp2(x); };

    for (int trial = 0; trial < 300; ++trial) {
        float q_raw[kHeadDim];
        for (float& x : q_raw) x = round_to_half(float(rng.normal()));
        float k_raw[total_keys * kHeadDim], v_raw[total_keys * kHeadDim];
        for (float& x : k_raw) x = float(rng.normal());
        for (float& x : v_raw) x = float(rng.normal()) * float(rng.uniform(0.25, 4.0));

        // Q and K are rotated by the normalized Hadamard; V stays in the original frame.
        float q_rot[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) q_rot[d] = q_raw[d];
        ninfer::ops::detail::softmax_cpu::hadamard_d256_inplace(q_rot);

        std::vector<Rk4v4Row> k_rows(total_keys), v_rows(total_keys);
        for (int j = 0; j < total_keys; ++j) {
            float k_rot[kHeadDim], v_native[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) {
                k_rot[d]    = k_raw[j * kHeadDim + d];
                v_native[d] = v_raw[j * kHeadDim + d];
            }
            ninfer::ops::detail::softmax_cpu::hadamard_d256_inplace(k_rot);
            k_rows[j] = encode_rk4v4_row(k_rot);
            v_rows[j] = encode_rk4v4_row(v_native);
        }

        // FP64 reference on the decoded int4 values.
        double ref_scores[64];
        for (int j = 0; j < total_keys; ++j) {
            double dot = 0.0;
            for (int d = 0; d < kHeadDim; ++d) dot += double(q_rot[d]) * double(decoded(k_rows[j], d));
            ref_scores[j] = dot / 16.0;
        }
        double ref_max = *std::max_element(ref_scores, ref_scores + total_keys);
        double ref_sum = 0.0;
        double ref_probs[64];
        for (int j = 0; j < total_keys; ++j) {
            ref_probs[j] = std::exp(ref_scores[j] - ref_max);
            ref_sum += ref_probs[j];
        }
        double ref_out[kHeadDim] = {};
        for (int j = 0; j < total_keys; ++j)
            for (int d = 0; d < kHeadDim; ++d)
                ref_out[d] += (ref_probs[j] / ref_sum) * double(decoded(v_rows[j], d));

        // ---- Current FP16 R0 path simulation: FP16 Q, FP16-decoded K/V, FP32 accumulate. ----
        float q_f16[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) q_f16[d] = round_to_half(q_rot[d]);
        float acc_f16[kHeadDim] = {};
        float m_f16 = -INFINITY, l_f16 = 0.0f;
        float p_chunk[32];
        for (int c = 0; c < 2; ++c) {
            const int start = c == 0 ? 0 : chunks[0];
            const int n     = chunks[c];
            float tile_max = -INFINITY;
            float scores[32];
            for (int i = 0; i < n; ++i) {
                const int j = start + i;
                double dot  = 0.0;
                for (int d = 0; d < kHeadDim; ++d)
                    dot += double(q_f16[d]) * double(round_to_half(decoded(k_rows[j], d)));
                scores[i]  = float(dot);
                tile_max   = std::max(tile_max, scores[i]);
            }
            const float m_new       = std::max(m_f16, tile_max);
            const float scaled_max  = m_new * scale_log2;
            const float alpha       = m_f16 == -INFINITY
                                          ? 0.0f
                                          : exp2_approx(float(double(m_f16) * scale_log2 - double(scaled_max)));
            float tile_sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                p_chunk[i] = exp2_approx(float(double(scores[i]) * scale_log2 - double(scaled_max)));
                tile_sum += p_chunk[i];
            }
            for (int d = 0; d < kHeadDim; ++d) acc_f16[d] *= alpha;
            for (int i = 0; i < n; ++i) {
                const int j = start + i;
                const float p16 = round_to_half(p_chunk[i]);
                for (int d = 0; d < kHeadDim; ++d)
                    acc_f16[d] += p16 * round_to_half(decoded(v_rows[j], d));
            }
            l_f16 = l_f16 * alpha + tile_sum;
            m_f16 = m_new;
        }
        for (int d = 0; d < kHeadDim; ++d) acc_f16[d] /= l_f16;

        // ---- INT8 design: Q split2 per 64 group, QK int8 per group, PV per 64-dim group. ----
        std::uint32_t q_hi[kGroups][16], q_lo[kGroups][16];
        float q_inv[kGroups];
        for (int g = 0; g < kGroups; ++g)
            quantize_q_group(q_rot + g * kGroupDim, q_hi[g], q_lo[g], q_inv[g]);
        float acc_i8[kHeadDim] = {};
        float m_i8 = -INFINITY, l_i8 = 0.0f;
        for (int c = 0; c < 2; ++c) {
            const int start = c == 0 ? 0 : chunks[0];
            const int n     = chunks[c];
            float scores[32];
            float tile_max = -INFINITY;
            for (int i = 0; i < n; ++i) {
                const int j = start + i;
                float score = 0.0f;
                for (int g = 0; g < kGroups; ++g) {
                    std::uint32_t k_words[8];
                    group_words(k_rows[j], g, k_words);
                    score += qk_group_score(q_hi[g], q_lo[g], k_words, q_inv[g],
                                            k_rows[j].scales[g]);
                }
                scores[i] = score;
                tile_max  = std::max(tile_max, scores[i]);
            }
            const float m_new      = std::max(m_i8, tile_max);
            const float scaled_max = m_new * scale_log2;
            const float alpha      = m_i8 == -INFINITY
                                         ? 0.0f
                                         : exp2_approx(float(double(m_i8) * scale_log2 - double(scaled_max)));
            float tile_sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                p_chunk[i] = exp2_approx(float(double(scores[i]) * scale_log2 - double(scaled_max)));
                tile_sum += p_chunk[i];
            }
            for (int d = 0; d < kHeadDim; ++d) acc_i8[d] *= alpha;
            for (int g = 0; g < kGroups; ++g) {
                std::vector<float> v_scale(n);
                std::vector<int> v_codes(n * kGroupDim);
                for (int i = 0; i < n; ++i) {
                    const int j = start + i;
                    v_scale[i]  = v_rows[j].scales[g];
                    for (int d = 0; d < kGroupDim; ++d)
                        v_codes[i * kGroupDim + d] = v_rows[j].codes[g * kGroupDim + d];
                }
                float group_out[kGroupDim];
                pv_group(p_chunk, v_scale.data(), v_codes.data(), n, group_out);
                for (int d = 0; d < kGroupDim; ++d) acc_i8[g * kGroupDim + d] += group_out[d];
            }
            l_i8 = l_i8 * alpha + tile_sum;
            m_i8 = m_new;
        }
        for (int d = 0; d < kHeadDim; ++d) acc_i8[d] /= l_i8;

        for (int d = 0; d < kHeadDim; ++d) {
            const double ei = std::fabs(double(acc_i8[d]) - ref_out[d]);
            const double ef = std::fabs(double(acc_f16[d]) - ref_out[d]);
            e.int8_max_abs = std::max(e.int8_max_abs, ei);
            e.fp16_max_abs = std::max(e.fp16_max_abs, ef);
            e.int8_rms += ei * ei;
            e.fp16_rms += ef * ef;
        }
        ++e.trials;
    }
    e.int8_rms = std::sqrt(e.int8_rms / (e.trials * kHeadDim));
    e.fp16_rms = std::sqrt(e.fp16_rms / (e.trials * kHeadDim));
    return e;
}

void attention_accuracy() {
    const AttentionErrors e = attention_rows();
    std::printf("  attention(48 keys in 32+16 chunks, 256 dims, %d trials): int8 max|d|=%.3e "
                "rms=%.3e | fp16 max|d|=%.3e rms=%.3e\n",
                e.trials, e.int8_max_abs, e.int8_rms, e.fp16_max_abs, e.fp16_rms);
    // The reference includes the rk4v4 storage quantization error itself. The gates here are
    // that the INT8 path's extra error over that reference stays in the same league as the FP16
    // path's extra error (and below an absolute 2e-3 for a unit-scale row).
    check(e.int8_max_abs <= 2e-3, "int8 attention max error <= 2e-3");
    check(e.int8_rms <= e.fp16_rms * 2.0 + 1e-7, "int8 attention RMS within 2x of the FP16 path");
}

} // namespace

int main() {
    env_policy();
    split2_contract();
    nibble_convention();
    qk_accuracy();
    pv_accuracy();
    attention_accuracy();
    if (failures != 0) {
        std::fprintf(stderr, "qsa rk4v4 i8 math: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf("OK qsa_rk4v4_i8_math (env policy, split2, rk4v4 nibbles, QK/PV/attention gates)\n");
    return 0;
}
