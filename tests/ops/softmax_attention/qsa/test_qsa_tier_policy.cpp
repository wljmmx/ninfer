// Host-only gate for the QSA three-tier policy (task-28, docs/maintainer/three-tier-memory-design-
// 2026-12-31.md §3.1/§4): direct-branch eligibility (no normal-path slot<0 host UVA fallback),
// the A3 overflow-chunk opt-in, budget-aware n_slots/window selection (explicit env wins,
// auto/stable keep the controller-mode window cap, performance may raise within pinned budget),
// and the A7 device-resident VRAM fit check (C1 262K ≈2.72 GiB possible, C8 ≈21.8 GiB not).

#include "ops/softmax_attention/qsa/qsa_tier_policy.h"
#include "ops/softmax_attention/qsa/qsa_tier_stats.h"
#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa tier policy: %s failed\n", label.c_str());
        ++failures;
    }
}

constexpr std::uint64_t kBlockBytes = 2176; // rk4v4 / 2 kv heads / D256 streamed slot block
constexpr std::uint32_t kLayers = 10;       // Qwen4-35B-A3B indexed QSA layers

void union_bound_cases() {
    check(qsa_stream_read_cap(512) == 513, "read cap = selected_blocks + 1");
    check(qsa_stream_read_cap(0) == 1, "read cap degenerate");
    // C1 262K bench chunk 32: width=4096, visible_blocks=33792, cap=512 -> union is the visible
    // prefix (the width*cap term is far larger).
    check(qsa_stream_union_bound(1, 4096, 33792, 512) == 33792, "C1 262K chunk visible bound");
    check(qsa_stream_union_bound(1, 4096, 65536, 512) == 65536, "C1 262K full visible bound");
    // C8 262K: 8 lanes x 65536 visible blocks; the union is 8x a single lane, so 65536 slots can
    // never make it direct -> demand + window.
    check(qsa_stream_union_bound(8, 2048, 65536, 512) == 8ULL * 65536ULL,
          "C8 262K union bound");
    // Decode C8: width=1 -> 8 x 513 = 4104.
    check(qsa_stream_union_bound(8, 1, 65536, 512) == 8ULL * 513ULL, "C8 decode union bound");
    // Zero/inert inputs.
    check(qsa_stream_union_bound(0, 1, 100, 512) == 0, "zero batch");
    check(qsa_stream_union_bound(1, 0, 100, 512) == 0, "zero width");
    check(qsa_stream_union_bound(1, 1, 0, 512) == 0, "zero visible");
}

void direct_eligibility() {
    QsaDirectInputs in;
    in.batch = 1;
    in.width = 4096;
    in.visible_blocks = 33792;
    in.selected_blocks = 512;
    in.window_covers_prefix = true;

    // Default `n_slots=32768`: the 262K chunk-32 pass overflows -> direct denied -> demand path.
    in.n_slots = 32768;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct, "union 33792 > 32768 denies direct by default");
        check(std::string(d.reason) == "union_over_slots", "demand-routing reason");
    }
    // With the budget-raised 65536-slot pool: direct is eligible and provably overflow-free.
    in.n_slots = 65536;
    {
        const auto d = qsa_decide_direct(in);
        check(d.direct && !d.chunked && std::string(d.reason) == "ok",
              "65536 slots admits direct for the C1 262K pass");
    }
    // Window not covering the prefix -> never direct, even with a huge pool.
    in.window_covers_prefix = false;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct && std::string(d.reason) == "window_not_covered", "window must cover");
    }
    in.window_covers_prefix = true;
    // NINFER_QSA_NO_TIER_WINDOW_DIRECT wins.
    in.direct_disabled = true;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct && std::string(d.reason) == "direct_disabled", "direct disabled env");
    }
    in.direct_disabled = false;

    // A3 opt-in: NINFER_QSA_OVERFLOW_CHUNK=1 re-admits direct through the chunk loop when the
    // pool is 32768: kv_chunk = 32768 / (512+2) = 63, chunk bound 63*513 <= 32768.
    in.n_slots = 32768;
    in.overflow_chunk = true;
    {
        const auto d = qsa_decide_direct(in);
        check(d.direct && d.chunked, "overflow chunk admits direct when chunks fit");
        check(std::string(d.reason) == "overflow_chunk", "overflow chunk reason");
        check(d.kv_chunk == 63, "overflow chunk size for 32768 slots / 512 cap");
        check(std::uint64_t(d.kv_chunk) * qsa_stream_read_cap(512) <= 32768,
              "every chunk's union bound fits the pool");
    }
    // A pool smaller than one query's read set cannot be made safe by chunking.
    in.n_slots = 500;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct && std::string(d.reason) == "no_safe_chunk",
              "tiny pool cannot chunk safely");
    }
    in.overflow_chunk = false;

    // Decode C8 (width=1, batch=8): union 4104.
    in.batch = 8;
    in.width = 1;
    in.visible_blocks = 65536;
    in.n_slots = 8192;
    {
        const auto d = qsa_decide_direct(in);
        check(d.direct && !d.chunked && std::string(d.reason) == "ok", "C8 decode direct at 8192");
    }
    in.n_slots = 32768;
    check(qsa_decide_direct(in).direct, "C8 decode direct at 32768");
    // 4096 slots: union 4104 > 4096 -> default demand (no UVA fallback); a captured decode keeps
    // the pre-existing direct exception because the demand pager cannot be captured.
    in.n_slots = 4096;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct && std::string(d.reason) == "union_over_slots",
              "C8 decode with 4096 slots routes to demand by default");
    }
    in.capture_decode = true;
    {
        const auto d = qsa_decide_direct(in);
        check(d.direct && std::string(d.reason) == "capture_decode",
              "captured decode keeps the direct branch");
    }
    in.capture_decode = false;

    // C8 262K prefill with a 65536-slot pool: union 8x65536 -> still demand.
    in.batch = 8;
    in.width = 2048;
    in.visible_blocks = 65536;
    in.n_slots = 65536;
    {
        const auto d = qsa_decide_direct(in);
        check(!d.direct, "C8 262K prefill stays on the demand path");
        check(d.union_bound == 8ULL * 65536ULL, "C8 union bound");
    }
}

QsaResidencyPlanInputs base_inputs() {
    QsaResidencyPlanInputs in;
    in.n_blocks = 2 * 65536; // C1-like: 2 table rows x 262K/4 blocks
    in.blocks_per_row = 65536;
    in.block_bytes = kBlockBytes;
    in.layers = kLayers;
    in.mode = QsaTierMode::Auto;
    in.mode_window_cap = 131072;
    return in;
}

void residency_selection() {
    // Defaults (no budget, no env): historical 32768-slot pool and the mode window cap.
    {
        const auto p = qsa_plan_stream_residency(base_inputs());
        check(p.slots == 32768 && std::string(p.slots_source) == "default", "default slots");
        check(p.window_blocks == 131072 && std::string(p.window_source) == "mode_cap",
              "default window");
        check(p.visible_need == 65536 && !p.slots_cover_visible, "visible need uncovered");
        check(p.slots_bytes == 32768ULL * kBlockBytes * kLayers, "slot bytes");
        check(p.window_bytes == 131072ULL * kBlockBytes * kLayers, "window bytes");
    }
    // VRAM budget covering the visible demand raises slots to 65536 -> direct becomes eligible.
    {
        auto in = base_inputs();
        in.vram_budget_bytes = 65536ULL * kBlockBytes * kLayers + (1ULL << 20);
        const auto p = qsa_plan_stream_residency(in);
        check(p.slots == 65536 && std::string(p.slots_source) == "vram_budget",
              "budget raises slots to visible need");
        check(p.slots_cover_visible, "visible need covered");
    }
    // A budget above the visible need is capped at the visible demand (not n_blocks).
    {
        auto in = base_inputs();
        in.vram_budget_bytes = 4ULL << 30;
        const auto p = qsa_plan_stream_residency(in);
        check(p.slots == 65536, "slots capped at one-context visible demand");
    }
    // A below-default budget never lowers the historical pool.
    {
        auto in = base_inputs();
        in.vram_budget_bytes = 8192ULL * kBlockBytes * kLayers;
        const auto p = qsa_plan_stream_residency(in);
        check(p.slots == 32768 && std::string(p.slots_source) == "default",
              "budget below default keeps the historical pool");
    }
    // Explicit env wins over budgets and caps.
    {
        auto in = base_inputs();
        in.explicit_slots = 8192;
        in.explicit_window = 4096;
        in.vram_budget_bytes = 4ULL << 30;
        in.pinned_budget_bytes = 4ULL << 30;
        in.mode = QsaTierMode::Performance;
        const auto p = qsa_plan_stream_residency(in);
        check(p.slots == 8192 && std::string(p.slots_source) == "explicit", "explicit slots win");
        check(p.window_blocks == 4096 && std::string(p.window_source) == "explicit",
              "explicit window wins");
    }
    // Explicit slots clamp to n_blocks.
    {
        auto in = base_inputs();
        in.n_blocks = 1024;
        in.blocks_per_row = 1024;
        in.explicit_slots = 5000;
        in.explicit_window = 5000;
        in.mode_window_cap = 1024;
        const auto p = qsa_plan_stream_residency(in);
        check(p.slots == 1024 && p.window_blocks == 1024, "explicit clamps to n_blocks");
    }
    // Performance may raise the window within the pinned budget; auto/stable keep the mode cap.
    {
        auto in = base_inputs();
        in.n_blocks = 16 * 65536; // C8-like large table
        in.mode = QsaTierMode::Performance;
        in.mode_window_cap = 131072;
        in.pinned_budget_bytes = 4ULL << 30;
        const auto perf = qsa_plan_stream_residency(in);
        const std::uint64_t budget_blocks = (4ULL << 30) / (kBlockBytes * kLayers);
        check(perf.window_blocks == budget_blocks && std::string(perf.window_source) ==
              "pinned_budget", "performance window raised within pinned budget");
        in.mode = QsaTierMode::Auto;
        const auto auto_plan = qsa_plan_stream_residency(in);
        check(auto_plan.window_blocks == 131072 &&
                  std::string(auto_plan.window_source) == "mode_cap",
              "auto keeps the controller-mode window cap");
        in.mode = QsaTierMode::Stable;
        const auto stable = qsa_plan_stream_residency(in);
        check(stable.window_blocks == 131072, "stable keeps the mode cap");
        // C8 262K: even a large VRAM budget cannot cover 16 rows' union; slots stay at one
        // row's visible demand (65536), so wide prefill runs demand + window.
        in.mode = QsaTierMode::Auto;
        in.vram_budget_bytes = 6ULL << 30;
        const auto c8 = qsa_plan_stream_residency(in);
        check(c8.slots == 65536 && c8.visible_need == 65536, "C8 slots cap at one-row demand");
        const auto d = qsa_decide_direct({true, false, false, false, 8, 2048, 65536, 65536, 512});
        check(!d.direct, "C8 wide prefill demand even at 65536 slots");
    }
    // Auto mode ignores pinned budget (no raise beyond policy cap).
    {
        auto in = base_inputs();
        in.n_blocks = 16 * 65536;
        in.mode = QsaTierMode::Auto;
        in.mode_window_cap = 131072;
        in.pinned_budget_bytes = 4ULL << 30;
        const auto p = qsa_plan_stream_residency(in);
        check(p.window_blocks == 131072 && std::string(p.window_source) == "mode_cap",
              "auto ignores pinned budget");
    }
}

void device_resident_fit() {
    const std::uint64_t c1_needed =
        kv_stream_device_resident_bytes(131072ULL, kBlockBytes, kLayers);
    const std::uint64_t c8_needed =
        kv_stream_device_resident_bytes(1048576ULL, kBlockBytes, kLayers);
    const std::uint64_t reserve = 1300ULL << 20;
    check(c1_needed == 131072ULL * kBlockBytes * kLayers, "C1 262K resident bytes");
    check(c8_needed == 1048576ULL * kBlockBytes * kLayers, "C8 262K resident bytes");
    // C1 262K ≈ 2.72 GiB: fits when free VRAM covers it plus the 1300 MiB reserve.
    check(qsa_device_resident_fits(c1_needed, c1_needed + reserve, reserve),
          "C1 262K fits with reserve");
    check(!qsa_device_resident_fits(c1_needed, c1_needed + reserve - 1, reserve),
          "C1 262K needs the reserve intact");
    check(qsa_device_resident_fits(c1_needed, 8ULL << 30, reserve),
          "C1 262K fits on a scene with EC freed");
    // C8 262K ≈ 21.8 GiB: a 24 GB card cannot keep the 1300 MiB band plus this.
    // A 24 GB card reports < 24 GiB free before weights/workspace; 20 GiB is already generous and
    // still below 21.8 GiB + 1.3 GiB reserve.
    const std::uint64_t free_24g = 20ULL << 30;
    check(!qsa_device_resident_fits(c8_needed, free_24g, reserve),
          "C8 262K does not fit on a 24 GB card");
    check(!qsa_device_resident_fits(0, 16ULL << 30, reserve), "zero need is not a fit");
    check(qsa_device_resident_fits(c1_needed, c1_needed, 0),
          "zero reserve: free == needed fits");
}

void counters_smoke() {
    auto& c = qsa_tier_counters();
    const std::uint64_t before = c.slot_misses.load(std::memory_order_relaxed);
    qsa_tier_stats_add(c.slot_misses, 7);
    qsa_tier_stats_add(c.fallback_passes, 1);
    qsa_tier_stats_add(c.direct_passes, 1);
    qsa_tier_stats_add(c.demand_window_hits, 1);
    check(c.slot_misses.load(std::memory_order_relaxed) == before + 7, "slot_misses counter");
    qsa_tier_stats_tick();
}

} // namespace

int main() {
    union_bound_cases();
    direct_eligibility();
    residency_selection();
    device_resident_fit();
    counters_smoke();
    if (failures != 0) {
        std::fprintf(stderr, "qsa tier policy: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf(
        "OK qsa_tier_policy (direct eligibility + demand routing, A3 chunk opt-in, budget slots/"
        "window, C1 262K device-resident fits / C8 262K denied)\n");
    return 0;
}
