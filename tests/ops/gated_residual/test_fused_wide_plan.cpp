// Host-only checks for the workspace reservation the sequence planner adds for the opt-in
// wide BF16-TC fused HC pair (startup.cpp, hc_mix_scratch). No CUDA device is needed: the test
// only exercises the policy, the HC geometry and the capacity arithmetic the planner calls.
//
// The planner prices max(mix scratch, wide scratch) for the wide token counts a rectangle
// [first, last] can reach: the clamp [max(first, 9), min(last, max_tokens)]. This test pins the
// three geometries the wide path is exercised on (512x64, 2048x256, 2560x320) at T=1..32, with
// the base switch and with NG4, and checks the interval rule against a brute-force maximum.

#include "ops/gated_residual/wide_pair.h"

#include "core/device.h"
#include "core/weight.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>

namespace {

namespace wp = ninfer::ops::detail::hc::wide_policy;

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

int failures = 0;
#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// Metadata only: the capacity queries describe the matrix and never touch the backing.
ninfer::Weight bf16_matrix(int rows, int columns) {
    ninfer::Weight w{};
    w.qtype               = ninfer::QType::BF16;
    w.layout              = ninfer::QuantLayout::Contiguous;
    w.ndim                = 2;
    w.n                   = rows;
    w.k                   = columns;
    w.shape[0]            = rows;
    w.shape[1]            = columns;
    w.padded_shape[0]     = rows;
    w.padded_shape[1]     = columns;
    w.payload_bytes       = std::uint64_t(rows) * std::uint64_t(columns) * sizeof(std::uint16_t);
    return w;
}

ninfer::ops::HcMixWeights compact_pair(int width, int rank) {
    return {bf16_matrix(rank + 4, 4 * width), bf16_matrix(4 * width, rank)};
}

std::size_t mix_capacity(int width, int rank, int first, int last) {
    ninfer::DeviceExecutionView exec{};
    exec.multiprocessor_count = 148; // any positive count: the query only validates it
    return ninfer::ops::hc_mix_workspace_capacity_bytes(compact_pair(width, rank), first, last,
                                                        exec);
}

// The exact rule startup.cpp hc_mix_scratch applies, kept beside the brute-force check.
std::size_t reserved_wide(int first, int last, int max_tokens) {
    const int lo = std::max(first, wp::kMinTokens);
    const int hi = std::min(last, max_tokens);
    if (lo > hi) { return 0; }
    return ninfer::ops::detail::hc::hc_fused_pair_wide_workspace_bytes(hi);
}

void check_geometry(int width, int rank, bool with_ng4) {
    using namespace ninfer;
    ops::set_hc_geometry(width, rank);
    const int max_tokens = wp::max_tokens(with_ng4);
    CHECK(wp::max_tokens() == max_tokens);
    CHECK(max_tokens == (with_ng4 ? 32 : 24));
    CHECK(wp::geometry_ok(width, rank));

    // The wide helper's own domain (T=9..32) is the same for both switches; eligibility (the
    // runtime gate) is what NG4 widens. The planner asks for a token count inside the switch's
    // eligibility domain only, hence the max_tokens clamp below.
    for (int t = 1; t <= 32; ++t) {
        const std::size_t wide = ops::detail::hc::hc_fused_pair_wide_workspace_bytes(t);
        if (t < wp::kMinTokens) {
            CHECK(wide == 0);
        } else {
            CHECK(wide == wp::workspace_bytes(t, width, rank));
            CHECK(wide % 256U == 0);
            CHECK(wide > 0);
        }
        const bool expected_eligible =
            t >= wp::kMinTokens && t <= (with_ng4 ? wp::kNg4MaxTokens : wp::kBaseMaxTokens);
        CHECK(wp::eligible(t, width, rank) == expected_eligible);
    }
    CHECK(ops::detail::hc::hc_fused_pair_wide_workspace_bytes(33) == 0);

    // Wide scratch vs the mix scratch for the same rectangle. On 2048x256 and 2560x320 the wide
    // layout is strictly larger from T=9 on, which is why the planner must take the max; on
    // 512x64 the mix scratch already covers it (the max then keeps the mix reservation).
    for (int t = wp::kMinTokens; t <= wp::kNg4MaxTokens; ++t) {
        const std::size_t wide = ops::detail::hc::hc_fused_pair_wide_workspace_bytes(t);
        const std::size_t mix  = mix_capacity(width, rank, t, t);
        if (width == 512) {
            CHECK(wide <= mix);
        } else {
            CHECK(wide > mix);
        }
    }
    // Selection examples (numbers are the documented worst case on 2560x320).
    if (width == 2560 && rank == 320) {
        CHECK(ops::detail::hc::hc_fused_pair_wide_workspace_bytes(16) == 424960U);
        CHECK(ops::detail::hc::hc_fused_pair_wide_workspace_bytes(32) == 849920U);
    }
    if (width == 2048 && rank == 256) {
        CHECK(ops::detail::hc::hc_fused_pair_wide_workspace_bytes(16) == 274432U);
        CHECK(ops::detail::hc::hc_fused_pair_wide_workspace_bytes(32) == 548864U);
    }

    // Every rectangle the planner prices: a prefill chunk interval, decode/verify exact widths,
    // batch*verify aggregates, and rectangles that cannot reach or cannot use the wide path.
    constexpr int kIntervals[][2] = {
        {1, 128},   {1, 512},   {1, 4096}, {9, 16},   {9, 24},  {1, 16},  {16, 16},
        {17, 24},   {24, 24},   {25, 32},  {17, 32},  {1, 32},  {4, 12},  {1, 8},
        {33, 64},   {128, 128}, {7, 25},   {8, 8},    {25, 25}, {9, 9},   {2, 4},
    };
    for (const auto& interval : kIntervals) {
        const int first = interval[0];
        const int last  = interval[1];
        std::size_t brute   = 0;
        for (int t = first; t <= last; ++t) {
            if (wp::eligible(t, width, rank)) {
                brute = std::max(brute,
                                 ops::detail::hc::hc_fused_pair_wide_workspace_bytes(t));
            }
        }
        const std::size_t reserved = reserved_wide(first, last, max_tokens);
        CHECK(reserved == brute);
        const std::size_t mix = mix_capacity(width, rank, first, last);
        const std::size_t total = std::max(mix, reserved);
        CHECK(total >= mix);
        CHECK(total >= brute);
        // A rectangle whose tokens are all outside the wide domain reserves nothing new.
        if (last < wp::kMinTokens || first > max_tokens) { CHECK(reserved == 0); }
    }

    // The concrete promotions the model-level gates rely on:
    //   T=16 (MTP k7 batch 2 / DFlash2 window 15) and T=24 (base max) are covered by base;
    //   T=32 (batch*verify aggregate) needs NG4, and without NG4 the reservation stays at 24.
    {
        const std::size_t wide16 = ops::detail::hc::hc_fused_pair_wide_workspace_bytes(16);
        CHECK(reserved_wide(9, 16, max_tokens) == wide16);
        CHECK(std::max(mix_capacity(width, rank, 9, 16), reserved_wide(9, 16, max_tokens)) >=
              wide16);
        const std::size_t wide_max =
            ops::detail::hc::hc_fused_pair_wide_workspace_bytes(max_tokens);
        CHECK(reserved_wide(1, 128, max_tokens) == wide_max);
        CHECK(reserved_wide(1, 4096, max_tokens) == wide_max);
    }
}

} // namespace

int main() {
    set_env("NINFER_HC_BF16TC", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);
    // task-62: defaults are ON (wide + NG4 + FUSE_RED), max_tokens = 32. The planner's
    // hc_wide_planned snapshot reads enabled() at startup and prices the wide scratch.
    CHECK(wp::enabled());
    CHECK(wp::ng4_enabled());
    CHECK(wp::fuse_red_enabled());
    CHECK(wp::max_tokens() == 32);
    for (const auto& geometry : {std::pair{512, 64}, std::pair{2048, 256}, std::pair{2560, 320}}) {
        check_geometry(geometry.first, geometry.second, true);
    }

    // Base switch with NG4 explicitly off: T=9..24 only.
    set_env("NINFER_HC_BF16TC", "1");
    set_env("NINFER_HC_BF16TC_NG4", "0");
    CHECK(wp::enabled());
    CHECK(!wp::ng4_enabled());
    CHECK(wp::max_tokens() == 24);
    for (const auto& geometry : {std::pair{512, 64}, std::pair{2048, 256}, std::pair{2560, 320}}) {
        check_geometry(geometry.first, geometry.second, false);
    }

    // NG4 switch: T=25..32 joins the domain.
    set_env("NINFER_HC_BF16TC_NG4", "1");
    CHECK(wp::ng4_enabled());
    for (const auto& geometry : {std::pair{512, 64}, std::pair{2048, 256}, std::pair{2560, 320}}) {
        check_geometry(geometry.first, geometry.second, true);
    }

    // Explicit base off (0/false): no wide reservation and no eligibility.
    set_env("NINFER_HC_BF16TC", "0");
    CHECK(!wp::enabled());
    CHECK(!wp::ng4_enabled());
    CHECK(!wp::fuse_red_enabled());
    CHECK(wp::max_tokens() == 0);
    CHECK(!wp::eligible(16, 2048, 256));

    // A geometry outside the tiled domain (width not a multiple of 512) is rejected by the
    // policy and prices no wide scratch. Tokens below the wide domain likewise price zero.
    set_env("NINFER_HC_BF16TC", "1");
    set_env("NINFER_HC_BF16TC_NG4", nullptr);
    CHECK(wp::ng4_enabled()); // unset = default ON (NG4)
    CHECK(!wp::geometry_ok(1000, 256));
    CHECK(wp::workspace_bytes(16, 1000, 256) == 0);
    CHECK(!wp::eligible(16, 1000, 256));
    ninfer::ops::set_hc_geometry(512, 64);
    CHECK(ninfer::ops::detail::hc::hc_fused_pair_wide_workspace_bytes(8) == 0);
    CHECK(reserved_wide(1, 8, wp::max_tokens()) == 0);

    ninfer::ops::set_hc_geometry(2560, 320);
    set_env("NINFER_HC_BF16TC", nullptr);
    set_env("NINFER_HC_BF16TC_NG4", "0");
    set_env("NINFER_HC_BF16TC_FUSE_RED", nullptr);

    if (failures == 0) { std::printf("fused wide plan: ok\n"); }
    return failures == 0 ? 0 : 1;
}
