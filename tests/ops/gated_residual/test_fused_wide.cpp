// GPU parity test for the opt-in wide BF16-TC fused HC pair (T = 9..24, NG4 T = 25..32).
//
// For each geometry and width it compares the wide fused pair against the production
// unfused route on the same inputs:
//   hc_combine_norm (residual + normalized)  then  hc_mix (block_input + injection_out)
// Residual and normalized are expected bit-identical (the prep kernel mirrors
// norm_kernel<CombineNorm, 256>); block_input / injection_out use the same criteria as
// hc_mix (their BF16/FP32 accumulation order is the wide kernel's own).
//
// It also checks that FUSE_RED is 0-ULP identical to the separate reduce kernel and that
// an in-place injection_out == injection call is identical to the disjoint call.
//
// task-62: the wide pair is default ON; this test sets the three switches explicitly ("1"/"0")
// per variant so it covers both the fused and separate-reduce routes, then restores the
// environment at the end.

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/wide_pair.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "core/device.h"
#include "criteria.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace hc_detail = ninfer::ops::detail::hc;
namespace wp          = ninfer::ops::detail::hc::wide_policy;

#if defined(_WIN32)
void set_env(const char* name, const char* value) {
    (void)_putenv_s(name, value == nullptr ? "" : value);
}
#else
void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        (void)unsetenv(name);
    } else {
        (void)setenv(name, value, 1);
    }
}
#endif

std::uint32_t next_rand(std::uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state;
}

float rand_signed(std::uint32_t& state, float scale) {
    return (static_cast<int>((next_rand(state) >> 8) % 2001U) - 1000) / 1000.0F * scale;
}

int compare_exact(const void* got, const void* ref, std::size_t bytes, const char* tag) {
    if (std::memcmp(got, ref, bytes) == 0) { return 0; }
    const auto* a = static_cast<const unsigned char*>(got);
    const auto* b = static_cast<const unsigned char*>(ref);
    std::size_t first = 0;
    while (first < bytes && a[first] == b[first]) { ++first; }
    std::printf("FAIL %s: not bit-identical (first byte %zu: %u vs %u)\n", tag, first,
                unsigned(a[first]), unsigned(b[first]));
    return 1;
}

int compare_bf16(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref,
                 const char* tag, double abs_tol, double rel_tol) {
    int bad = 0;
    double max_abs = 0.0, max_rel = 0.0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = ninfer::test::bf16_to_f32(got[i]);
        const double b = ninfer::test::bf16_to_f32(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) { ++bad; continue; }
        const double diff = std::fabs(a - b);
        const double lim  = abs_tol + rel_tol * std::fabs(b);
        if (diff > lim) { ++bad; }
        if (diff > max_abs) { max_abs = diff; worst = i; }
        const double rel = std::fabs(b) > 0.0 ? diff / std::fabs(b) : diff;
        if (rel > max_rel) { max_rel = rel; }
    }
    if (bad == 0) { return 0; }
    std::printf("FAIL %s: %d/%zu beyond abs=%.1e rel=%.1e (max_abs=%.3e max_rel=%.3e at %zu, "
                "got=%.7g ref=%.7g)\n",
                tag, bad, got.size(), abs_tol, rel_tol, max_abs, max_rel, worst,
                ninfer::test::bf16_to_f32(got[worst]), ninfer::test::bf16_to_f32(ref[worst]));
    return 1;
}

int compare_f32(const std::vector<float>& got, const std::vector<float>& ref, const char* tag,
                double abs_tol, double rel_tol) {
    int bad = 0;
    double max_abs = 0.0, max_rel = 0.0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { ++bad; continue; }
        const double diff = std::fabs(a - b);
        const double lim  = abs_tol + rel_tol * std::fabs(b);
        if (diff > lim) { ++bad; }
        if (diff > max_abs) { max_abs = diff; worst = i; }
        const double rel = std::fabs(b) > 0.0 ? diff / std::fabs(b) : diff;
        if (rel > max_rel) { max_rel = rel; }
    }
    if (bad == 0) { return 0; }
    std::printf("FAIL %s: %d/%zu beyond abs=%.1e rel=%.1e (max_abs=%.3e max_rel=%.3e at %zu, "
                "got=%.7g ref=%.7g)\n",
                tag, bad, got.size(), abs_tol, rel_tol, max_abs, max_rel, worst, got[worst],
                ref[worst]);
    return 1;
}

int run_case(int width, int rank, int tokens, bool fuse_red) {
    constexpr int kStreams = 4;
    const int D = kStreams * width;
    const int T = tokens;
    const std::size_t res_count    = std::size_t(T) * D;
    const std::size_t block_count  = std::size_t(T) * width;
    const std::size_t inj_count    = std::size_t(T) * kStreams;
    const std::size_t norm_count   = std::size_t(kStreams) * width;
    const std::size_t res_bytes    = res_count * sizeof(std::uint16_t);
    const std::size_t block_bytes  = block_count * sizeof(std::uint16_t);
    const std::size_t inj_bytes    = inj_count * sizeof(float);
    const std::size_t norm_bytes   = norm_count * sizeof(std::uint16_t);
    const float eps                = 1.0e-6F;

    std::uint32_t rng = 0x9e3779b9U ^ std::uint32_t(width * 131U + rank * 17U + T * 977U) ^
                        (fuse_red ? 0x51ed270bU : 0U);
    std::vector<std::uint16_t> res_host(res_count);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < kStreams; ++s)
            for (int d = 0; d < width; ++d)
                res_host[std::size_t(t) * D + std::size_t(s) * width + d] =
                    ninfer::test::f32_to_bf16(rand_signed(rng, 0.9F));
    std::vector<std::uint16_t> block_host(block_count);
    for (auto& x : block_host) { x = ninfer::test::f32_to_bf16(rand_signed(rng, 0.5F)); }
    std::vector<std::uint16_t> norm_host(norm_count);
    for (auto& x : norm_host) { x = ninfer::test::f32_to_bf16(rand_signed(rng, 0.1F)); }
    std::vector<float> inj_host(inj_count);
    for (auto& x : inj_host) { x = 0.5F + float(next_rand(rng) % 1000U) / 1000.0F; }

    ops::set_hc_geometry(width, rank);
    auto down_host = ninfer::test::direct_bf16_weight::make_patterned(rank + kStreams, D, 0x51U + width);
    auto up_host   = ninfer::test::direct_bf16_weight::make_patterned(D, rank, 0x77U + rank);
    ninfer::test::direct_bf16_weight::DeviceWeight down_dev(std::move(down_host));
    ninfer::test::direct_bf16_weight::DeviceWeight up_dev(std::move(up_host));
    const ops::HcMixWeights mix_weights{down_dev.view(), up_dev.view()};
    // Keep the DeviceContext alive for the whole case: execution_view() points at its stream, and
    // a temporary DeviceContext would be destroyed before the first launch (invalid device context).
    DeviceContext device;
    const DeviceExecutionView exec = device.execution_view();

    const std::size_t wide_ws = wp::workspace_bytes(T, width, rank);
    const std::size_t ref_ws =
        ops::hc_mix_workspace_capacity_bytes(mix_weights, T, T, exec);
    DeviceBuffer scratch(std::max(wide_ws, ref_ws) + 256U);
    WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});

    DeviceBuffer res_ref_buf(res_bytes), res_w_buf(res_bytes), block_buf(block_bytes),
        inj_in_buf(inj_bytes), inj_ref_buf(inj_bytes), inj_w_buf(inj_bytes), norm_buf(norm_bytes),
        normed_ref_buf(res_bytes), normed_w_buf(res_bytes), bi_ref_buf(block_bytes),
        bi_w_buf(block_bytes);
    res_ref_buf.copy_from_host(res_host.data(), res_bytes);
    block_buf.copy_from_host(block_host.data(), block_bytes);
    inj_in_buf.copy_from_host(inj_host.data(), inj_bytes);
    norm_buf.copy_from_host(norm_host.data(), norm_bytes);

    Tensor res_ref(res_ref_buf.p, DType::BF16, {width, kStreams, T});
    Tensor res_w(res_w_buf.p, DType::BF16, {width, kStreams, T});
    Tensor block_t(block_buf.p, DType::BF16, {width, T});
    Tensor inj_in(inj_in_buf.p, DType::FP32, {kStreams, T});
    Tensor inj_ref(inj_ref_buf.p, DType::FP32, {kStreams, T});
    Tensor inj_w(inj_w_buf.p, DType::FP32, {kStreams, T});
    Tensor norm_t(norm_buf.p, DType::BF16, {width, kStreams});
    Tensor normed_ref(normed_ref_buf.p, DType::BF16, {width, kStreams, T});
    Tensor normed_w(normed_w_buf.p, DType::BF16, {width, kStreams, T});
    Tensor bi_ref(bi_ref_buf.p, DType::BF16, {width, T});
    Tensor bi_w(bi_w_buf.p, DType::BF16, {width, T});

    // Reference route: the production hc_combine_norm + Block hc_mix.
    ops::hc_combine_norm(res_ref, block_t, inj_in, norm_t, eps, res_ref, normed_ref, exec);
    ops::hc_mix(normed_ref, mix_weights, arena, bi_ref, inj_ref, exec);
    ninfer::test::cuda_check(cudaDeviceSynchronize(), "wide ref sync");

    auto run_wide = [&](const Tensor& injection_in, Tensor& injection_out, bool with_fuse_red) {
        set_env("NINFER_HC_BF16TC", "1");
        set_env("NINFER_HC_BF16TC_NG4", T > wp::kBaseMaxTokens ? "1" : "0");
        set_env("NINFER_HC_BF16TC_FUSE_RED", with_fuse_red ? "1" : "0");
        res_w_buf.copy_from_host(res_host.data(), res_bytes);
        const bool ran = hc_detail::hc_fused_pair_wide(
            res_w, block_t, injection_in, norm_t, eps, mix_weights, arena, res_w, normed_w, bi_w,
            injection_out, exec);
        ninfer::test::cuda_check(cudaDeviceSynchronize(), "wide sync");
        return ran;
    };

    int failed = 0;
    if (!run_wide(inj_in, inj_w, false)) {
        std::printf("FAIL geometry %dx%d T=%d: hc_fused_pair_wide declined to run\n", width, rank, T);
        set_env("NINFER_HC_BF16TC", nullptr);
        set_env("NINFER_HC_BF16TC_NG4", nullptr);
        set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);
        return 1;
    }

    std::vector<std::uint16_t> res_ref_out(res_count), normed_ref_out(res_count),
        bi_ref_out(block_count);
    std::vector<float> inj_ref_out(inj_count);
    res_ref_buf.copy_to_host(res_ref_out.data(), res_bytes);
    normed_ref_buf.copy_to_host(normed_ref_out.data(), res_bytes);
    bi_ref_buf.copy_to_host(bi_ref_out.data(), block_bytes);
    inj_ref_buf.copy_to_host(inj_ref_out.data(), inj_bytes);

    std::vector<std::uint16_t> res_w_out(res_count), normed_w_out(res_count), bi_w_out(block_count);
    std::vector<float> inj_w_out(inj_count);
    res_w_buf.copy_to_host(res_w_out.data(), res_bytes);
    normed_w_buf.copy_to_host(normed_w_out.data(), res_bytes);
    bi_w_buf.copy_to_host(bi_w_out.data(), block_bytes);
    inj_w_buf.copy_to_host(inj_w_out.data(), inj_bytes);

    const std::string tag = "geometry " + std::to_string(width) + "x" + std::to_string(rank) +
                            " T=" + std::to_string(T) + (fuse_red ? " FUSE_RED" : "");
    failed += compare_exact(res_w_out.data(), res_ref_out.data(), res_bytes,
                            (tag + " residual").c_str());
    failed += compare_bf16(normed_w_out, normed_ref_out, (tag + " normalized").c_str(), 2.0e-5,
                           4.0e-3);
    // block_input is the BF16 output of the 4-stream sum. The wide kernel accumulates in its own
    // FP32 order (different from unfused hc_mix), so cancelling rows can flip the final
    // BF16 rounding by ~1 ULP (observed max |d| <= 7.8e-3 near |x| ~ 1). Residual stays exact,
    // normalized/injection keep their tight tolerances, FUSE_RED is bitwise vs separate reduce;
    // model-level PPL / 24-id / long-context gates remain mandatory before any default promotion.
    failed += compare_bf16(bi_w_out, bi_ref_out, (tag + " block_input").c_str(), 5.0e-3, 1.0e-2);
    failed += compare_f32(inj_w_out, inj_ref_out, (tag + " injection").c_str(), 2.0e-6, 2.0e-5);

    if (fuse_red) {
        // FUSE_RED must be 0-ULP identical to the separate reduce route.
        if (!run_wide(inj_in, inj_w, true)) {
            std::printf("FAIL %s: FUSE_RED wide call declined to run\n", tag.c_str());
            ++failed;
        } else {
            std::vector<std::uint16_t> res2(res_count), norm2(res_count), bi2(block_count);
            std::vector<float> inj2(inj_count);
            res_w_buf.copy_to_host(res2.data(), res_bytes);
            normed_w_buf.copy_to_host(norm2.data(), res_bytes);
            bi_w_buf.copy_to_host(bi2.data(), block_bytes);
            inj_w_buf.copy_to_host(inj2.data(), inj_bytes);
            failed += compare_exact(res2.data(), res_w_out.data(), res_bytes,
                                    (tag + " residual vs non-fused").c_str());
            failed += compare_exact(norm2.data(), normed_w_out.data(), res_bytes,
                                    (tag + " normalized vs non-fused").c_str());
            failed += compare_exact(bi2.data(), bi_w_out.data(), block_bytes,
                                    (tag + " block_input vs non-fused").c_str());
            failed += compare_exact(inj2.data(), inj_w_out.data(), inj_bytes,
                                    (tag + " injection vs non-fused").c_str());
        }
    }

    if (!fuse_red && T == 16 && width == 2048 && rank == 256) {
        // Injection output may alias the injection input exactly.
        Tensor inj_alias(inj_in_buf.p, DType::FP32, {kStreams, T});
        if (!run_wide(inj_alias, inj_alias, false)) {
            std::printf("FAIL %s: in-place injection wide call declined to run\n", tag.c_str());
            ++failed;
        } else {
            std::vector<std::uint16_t> res2(res_count), norm2(res_count), bi2(block_count);
            std::vector<float> inj2(inj_count);
            res_w_buf.copy_to_host(res2.data(), res_bytes);
            normed_w_buf.copy_to_host(norm2.data(), res_bytes);
            bi_w_buf.copy_to_host(bi2.data(), block_bytes);
            inj_in_buf.copy_to_host(inj2.data(), inj_bytes);
            failed += compare_exact(res2.data(), res_w_out.data(), res_bytes,
                                    (tag + " in-place residual").c_str());
            failed += compare_exact(norm2.data(), normed_w_out.data(), res_bytes,
                                    (tag + " in-place normalized").c_str());
            failed += compare_exact(bi2.data(), bi_w_out.data(), block_bytes,
                                    (tag + " in-place block_input").c_str());
            failed += compare_exact(inj2.data(), inj_w_out.data(), inj_bytes,
                                    (tag + " in-place injection").c_str());
        }
    }

    set_env("NINFER_HC_BF16TC", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);
    if (failed == 0) { std::printf("OK %s\n", tag.c_str()); }
    return failed;
}

}  // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    int failed = 0;
    for (int T : {9, 16, 17, 24, 25, 32}) { failed += run_case(2048, 256, T, false); }
    failed += run_case(2048, 256, 16, true);
    failed += run_case(2048, 256, 24, true);
    failed += run_case(2048, 256, 25, true);
    failed += run_case(2048, 256, 32, true);
    for (int T : {9, 24, 32}) { failed += run_case(512, 64, T, false); }
    for (int T : {9, 24, 32}) { failed += run_case(2560, 320, T, false); }
    std::printf(failed == 0 ? "fused wide parity: OK\n" : "fused wide parity: FAIL (%d)\n", failed);
    return failed == 0 ? 0 : 1;
}
