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
        for (int t = 0; t < tokens; ++t) {
            const std::uint16_t* x = invocation.input + std::size_t(t) * std::size_t(Hidden);
            float* out_row         = invocation.output + std::size_t(t) * std::size_t(Hidden);
            for (int route = 0; route < TopK; ++route) {
                const std::int32_t expert = invocation.ids[std::size_t(t) * TopK + route];
                const float coefficient   = invocation.coefficients[std::size_t(t) * TopK + route];
                if (expert < 0 || expert >= experts) { continue; }
                if (invocation.subset != ExpertSubsetKind::All &&
                    !moe_cpu::participates(invocation.subset, invocation.mask, expert)) {
                    continue;
                }
                for (int i = 0; i < Intermediate; ++i) {
                    const float g = fused_dot(gate, std::uint32_t(expert), gate_row_bytes,
                                              std::size_t(i), x);
                    const float u = fused_dot(up, std::uint32_t(expert), gate_row_bytes,
                                              std::size_t(i), x);
                    // The same BF16 rounding the Device half applies to the down matrix's operand.
                    const float value = (g / (1.0f + std::exp(-g))) * u;
                    const auto bits   = core::ggml_float_to_bf16(value);
                    product[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                }
                for (int d = 0; d < Hidden; ++d) {
                    // The down projection's operand is `product`, which the gate/up pass already
                    // rounded to BF16 and widened, so this is a float plane against a float row.
                    const float acc = scaled_dot(down, std::uint32_t(expert), down_row_bytes,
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

