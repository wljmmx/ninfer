#include "ops/linear_add/linear_add_test_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/linear_add.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::test::linear_add::ShapeCase;
using ninfer::test::linear_add::WeightFormat;
namespace qw = ninfer::test::quantized_weight;

// Every route must fuse the FP32 projection into the BF16 residual with one final rounding:
// round_bf16(float(acc) + float(residual)). This fixture makes the projection a single bf16xbf16
// product whose FP32 value is exact (weight 15.0 at one K column, activation 0.921875), so every
// route sees the same accumulator 13.828125. With residual 0.015625 the canonical result is
// 13.875, while the old __hadd and BF16-staged epilogues returned 13.8125. Running every route
// boundary of the 2048x4096 (Q4-35B) table therefore checks the rounding seam itself, not an
// accumulation-order tolerance.
int q5_a16_residual_rounding_bits() {
    constexpr std::int32_t kN           = 2048;
    constexpr std::int32_t kK           = 4096;
    constexpr std::int32_t kColumn      = 137;
    constexpr float kWeight             = 15.0F;
    constexpr float kActivation         = 0.921875F;
    constexpr float kResidualValue      = 0.015625F;
    constexpr float kAccumulator        = 13.828125F;
    constexpr std::int32_t kMaxTokens   = 545;
    constexpr std::array<std::int32_t, 26> kTokens{
        1, 2, 13, 14, 16, 17, 24, 25, 32, 33, 48, 49, 64, 65, 96, 97, 128, 129, 160, 161, 256, 257, 512, 513, 514, 545};

    const std::uint16_t expected_bits =
        ninfer::test::f32_to_bf16(kAccumulator + kResidualValue);
    const std::uint16_t bf16_accumulator = ninfer::test::f32_to_bf16(kAccumulator);
    const std::uint16_t old_hadd_bits = ninfer::test::f32_to_bf16(
        ninfer::test::bf16_to_f32(bf16_accumulator) + kResidualValue);
    if (expected_bits == old_hadd_bits) {
        std::cerr << "Q5_A16 LinearAdd rounding probe: fixture does not separate the two roundings\n";
        return 1;
    }

    std::vector<float> source(static_cast<std::size_t>(kN) * kK, 0.0F);
    for (std::int32_t row = 0; row < kN; ++row) {
        source[static_cast<std::size_t>(row) * kK + kColumn] = kWeight;
    }
    // 15.0 is the per-group maximum, so the packed FP16 scale is exactly 1.0 and q=15 decodes to
    // the BF16-exact weight 15.0 in every decode path.
    const qw::PackedWeight packed = qw::pack_q5_row_split(source, kN, kK);

    std::vector<std::uint16_t> activation(
        static_cast<std::size_t>(kMaxTokens) * kK, std::uint16_t{0});
    for (std::int32_t token = 0; token < kMaxTokens; ++token) {
        activation[static_cast<std::size_t>(token) * kK + kColumn] =
            ninfer::test::f32_to_bf16(kActivation);
    }
    const std::vector<std::uint16_t> residual(
        static_cast<std::size_t>(kMaxTokens) * kN, ninfer::test::f32_to_bf16(kResidualValue));

    ninfer::test::GuardedDeviceBuffer device_weight(packed.payload.size());
    device_weight.copy_from_host(packed.payload.data(), packed.payload.size());
    const ninfer::Weight weight = packed.device_weight(device_weight.data());
    ninfer::test::GuardedDeviceBuffer device_activation(activation.size() * sizeof(std::uint16_t));
    device_activation.copy_from_host(activation.data(), device_activation.bytes());

    const std::size_t workspace_bytes =
        ninfer::ops::linear_add_workspace_capacity_bytes(ninfer::QType::Q5_G64_FP16, kN, kK, 1,
                                                         kMaxTokens);
    ninfer::WorkspaceArena workspace(workspace_bytes > 256 ? workspace_bytes : 256);

    int failures = 0;
    for (const std::int32_t tokens : kTokens) {
        const std::size_t output_words = static_cast<std::size_t>(kN) * tokens;
        ninfer::test::GuardedDeviceBuffer output(output_words * sizeof(std::uint16_t));
        output.copy_from_host(residual.data(), output.bytes());
        ninfer::Tensor input(device_activation.data(), ninfer::DType::BF16, {kK, tokens});
        ninfer::Tensor residual_out(output.data(), ninfer::DType::BF16, {kN, tokens});
        workspace.reset();
        ninfer::ops::linear_add(input, weight, residual_out, workspace, nullptr);
        ninfer::test::cuda_check(cudaDeviceSynchronize(), "synchronize Q5 linear_add rounding probe");

        std::vector<std::uint16_t> actual(output_words);
        output.copy_to_host(actual.data(), output.bytes());
        std::size_t mismatches = 0;
        for (const std::uint16_t value : actual) {
            if (value != expected_bits) { ++mismatches; }
        }
        if (mismatches != 0) {
            std::cerr << "Q5_A16 LinearAdd rounding probe: T=" << tokens << " mismatches="
                      << mismatches << "/" << actual.size() << " first=" << std::hex
                      << actual[0] << " expected=" << expected_bits << std::dec << '\n';
            ++failures;
        }
        failures += output.verify_guards("Q5 linear_add rounding probe");
    }
    return failures;
}

int q5_a16_conformance() {
    // Exercise the production transitions, including the same transitions in
    // a composite tail and the 192-token limit on that tail.
    constexpr std::array<std::int32_t, 13> starts{5,  9,   17,  25,  33,  49, 65,
                                                  97, 129, 161, 193, 257, 513};
    constexpr std::array<std::int32_t, 13> interiors{1,  2,   3,   7,   13,  20,  40,
                                                     80, 112, 144, 224, 768, 1024};
    constexpr std::array<std::int32_t, 9> graphs{13, 40, 80, 112, 192, 513, 545, 609, 705};
    constexpr std::array<std::int32_t, 0> no_starts{};
    constexpr std::array<std::int32_t, 7> full{8, 13, 32, 40, 80, 112, 192};
    int failures = 0;
    for (const auto k : {6144, 17408}) {
        failures += ninfer::test::linear_add::run_shape(
            "Q5_A16 LinearAdd", WeightFormat::Q5G64F16S,
            ShapeCase{5120, k, 401U, starts, interiors, graphs, false, 512});
        failures += ninfer::test::linear_add::run_shape(
            "Q5_A16 LinearAdd", WeightFormat::Q5G64F16S,
            ShapeCase{5120, k, 401U, no_starts, full, {}, true, 0});
    }

    // Qwen4Exp (H = 2560) GDN output projection [2560, 6144]. The K = 6144 rung table is reused
    // unchanged: every rung is row-tile shaped and 2560 divides by each tile (GEMV block 8,
    // CTA rows 16/32/64), so the same transitions and the same 512-wave composite tail are
    // probed here. 14 and 15 are added to the interiors: they are the first two columns of the
    // 14..16 MMA rung, which the shared T sequence otherwise only reaches at 16.
    constexpr std::array<std::int32_t, 15> interiors2560{1,  2,   3,   7,   13,  14,  15,  20,
                                                         40, 80,  112, 144, 224, 768, 1024};
    failures += ninfer::test::linear_add::run_shape(
        "Q5_A16 LinearAdd", WeightFormat::Q5G64F16S,
        ShapeCase{2560, 6144, 403U, starts, interiors2560, graphs, false, 512});
    failures += ninfer::test::linear_add::run_shape(
        "Q5_A16 LinearAdd", WeightFormat::Q5G64F16S,
        ShapeCase{2560, 6144, 403U, no_starts, full, {}, true, 0});
    // Qwen4-35B-A3B (H=2048) output projections [2048,4096] reuse the K=6144 rung table:
    // 2048 = 128 x 16 = 64 x 32 = 32 x 64 and 4096 = 8 whole 512-wide K groups. The sampled
    // sampled-row conformance run below spans the same transitions and the 512-wave tail.
    failures += ninfer::test::linear_add::run_shape(
        "Q5_A16 LinearAdd", WeightFormat::Q5G64F16S,
        ShapeCase{2048, 4096, 405U, starts, interiors, graphs, false, 512});
    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear_add::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q5_a16_conformance() + q5_a16_residual_rounding_bits();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q5_A16 LinearAdd\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q5_A16 LinearAdd: " << error.what() << '\n';
        return 1;
    }
}
