// task-33: pure three-tier budget (VRAM + RAM + SSD request accounting) host tests.
//
// Every number below is in MiB unless a test explicitly works in GiB, so the expected grants can
// be read against docs/maintainer/three-tier-memory-design-2026-12-31.md without a calculator:
//   * steady free-VRAM band [1200, 1300] MiB, WDDM LOW/HIGH 850/1100 MiB;
//   * host expert arena 19000 MiB, full-pin, QSA pinned C8+1M 680+80+2640+660 = 4060 MiB;
//   * SSD per-store headroom 2 GiB, C8+1M QSA backing 42.5 GiB.

#include "runtime/engine/tier_budget.h"
#include "models/common/text_arch/execution/tree16_state.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <cstring>
#include <string>

namespace {

using namespace ninfer::runtime;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

bool same(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

constexpr std::uint64_t mib(std::uint64_t value) { return value << 20; }
constexpr std::uint64_t gib(std::uint64_t value) { return value << 30; }

VramTierFacts base_vram_facts() {
    VramTierFacts f;
    f.total_bytes = mib(24576);
    f.free_bytes = mib(3072);
    f.weights_bytes = mib(21504);
    f.workspace_bytes = mib(1024);
    f.state_bytes = mib(512);
    f.graphs_bytes = mib(205);
    return f;
}

void test_vram_auto_fills_reserve_band() {
    const auto g = solve_vram_tier(base_vram_facts());
    check(g.capacity_known, "free+weights capacity is known");
    check(g.capacity_bytes == mib(24576), "capacity is free + resident weights");
    check(g.fixed_bytes == mib(23245), "fixed includes weights+workspace+state+graphs");
    check(g.available_bytes == mib(1331), "available is capacity - fixed");
    check(g.reserve_target_bytes == mib(1300), "default reserve target is the 1300 MiB band top");
    check(g.ec_bytes == mib(31), "auto EC takes what remains after KV and the 1300 band");
    check(g.kv_device_bytes == 0, "no KV request grants no KV");
    check(g.free_after_bytes == mib(1300), "free after auto EC is the band high");
    check(!g.below_band, "1300 MiB is inside the [1200,1300] band");
    check(g.wddm_high_ok && g.wddm_low_ok, "1300 MiB clears both WDDM watermarks");
    check(g.auto_kv_headroom_ok, "1300 MiB covers the 1024 MiB auto KV headroom");
    check(!g.rejected && same(g.reason, "ok") && same(g.fallback, "none"), "healthy plan has no fallback");
}

void test_vram_ec_reduced_before_kv() {
    VramTierFacts f;
    f.total_bytes = mib(24576);
    f.weights_bytes = mib(18432);
    f.workspace_bytes = mib(1024);
    f.state_bytes = mib(512);
    f.graphs_bytes = mib(512); // fixed 20480, available 4096, budget 2796
    f.free_bytes = mib(6144);  // free+weights = 24576

    f.kv_request_bytes = mib(1024);
    f.kv_min_bytes = mib(512);
    f.ec_explicit = true;
    f.ec_request_bytes = mib(2048);
    f.ec_min_bytes = mib(1024);
    const auto g = solve_vram_tier(f);
    check(g.ec_reduced && !g.kv_reduced, "EC is reduced first, KV keeps its request");
    check(g.ec_bytes == mib(1772), "EC gives up exactly the 276 MiB shortfall");
    check(g.kv_device_bytes == mib(1024), "KV request survives the EC reduction");
    check(g.free_after_bytes == mib(1300), "the 1300 band is preserved");
    check(same(g.reason, "ec_reduced_vram") && same(g.fallback, "ec_to_floor"), "reason names the EC step");
}

void test_vram_ec_then_kv_reduced() {
    VramTierFacts f;
    f.weights_bytes = mib(18432);
    f.workspace_bytes = mib(1024);
    f.state_bytes = mib(512);
    f.graphs_bytes = mib(512); // fixed 20480
    f.free_bytes = mib(6144);  // capacity 24576, available 4096, budget 2796
    f.kv_request_bytes = mib(2048);
    f.kv_min_bytes = mib(1024);
    f.ec_explicit = true;
    f.ec_request_bytes = mib(2048);
    f.ec_min_bytes = mib(1024);
    const auto g = solve_vram_tier(f);
    check(g.ec_reduced && g.kv_reduced, "EC reaches its floor before KV is reduced");
    check(g.ec_bytes == mib(1024), "EC lands on its floor");
    check(g.kv_device_bytes == mib(1772), "KV gives up the remaining 276 MiB");
    check(g.free_after_bytes == mib(1300), "band still preserved");
    check(same(g.reason, "ec_then_kv_reduced") && same(g.fallback, "kv_to_host_demand"),
          "reason records both steps");
}

void test_vram_kv_floor_and_reserve_floor() {
    VramTierFacts f;
    f.weights_bytes = mib(21504);
    f.free_bytes = mib(3072); // capacity 24576, fixed 21504, available 3072
    f.kv_request_bytes = mib(2048);
    f.kv_min_bytes = mib(1024);
    f.ec_min_bytes = mib(1024);
    const auto g = solve_vram_tier(f);
    check(g.kv_reduced, "KV is reduced to its floor");
    check(g.kv_device_bytes == mib(1024), "KV lands on its floor");
    check(g.ec_bytes == mib(1024), "auto EC holds its floor");
    check(g.reserve_lowered, "reserve is lowered after EC and KV floors");
    check(g.free_after_bytes == mib(1024), "actual free equals the reduced reserve");
    check(g.below_band, "1024 MiB is below the 1200 MiB band low");
    check(g.wddm_low_ok, "1024 MiB still clears WDDM LOW 850 MiB");
    check(same(g.reason, "kv_device_reduced") && same(g.fallback, "kv_to_host_demand"),
          "KV reduction is the primary reason");
}

void test_vram_reject_explicit_kv() {
    VramTierFacts f;
    f.weights_bytes = mib(21504);
    f.free_bytes = mib(3072); // capacity 24576, fixed 21504, available 3072
    f.kv_request_bytes = mib(2048);
    f.kv_explicit = true;
    f.ec_min_bytes = mib(1024);
    const auto g = solve_vram_tier(f);
    check(g.rejected, "explicit KV that cannot fit is rejected, never silently reduced");
    check(!g.below_floor_fixed_only, "an explicit KV rejection is not the fixed baseline");
    check(g.kv_device_bytes == mib(2048), "the rejected plan still reports the explicit request");
    check(g.deficit_bytes == mib(850), "deficit is measured against the WDDM LOW floor plan");
    check(same(g.reason, "explicit_kv_vram_low") && same(g.fallback, "reject"), "reject reason names KV");
}

void test_vram_reject_fixed_exceeded() {
    VramTierFacts f;
    f.total_bytes = mib(24576);
    f.weights_bytes = mib(24000);
    f.workspace_bytes = mib(1024);
    const auto g = solve_vram_tier(f);
    check(g.rejected && same(g.reason, "vram_fixed_exceeded") && same(g.fallback, "reject"),
          "fixed items beyond capacity reject with vram_fixed_exceeded");
    check(g.deficit_bytes == mib(448), "fixed deficit is exact");
}

void test_vram_unknown_capacity() {
    VramTierFacts f;
    const auto g = solve_vram_tier(f);
    check(!g.capacity_known && !g.rejected && same(g.reason, "vram_unknown"),
          "an unknown capacity with no demand is reported, not rejected");
    VramTierFacts d;
    d.kv_request_bytes = mib(100);
    const auto r = solve_vram_tier(d);
    check(r.rejected && same(r.reason, "vram_unknown") && same(r.fallback, "reject"),
          "an unknown capacity with a KV demand rejects");
}

void test_vram_wddm_and_band_boundaries() {
    auto facts_at_free = [](std::uint64_t free_after) {
        VramTierFacts f;
        f.weights_bytes = mib(24576) - free_after;
        f.free_bytes = free_after; // capacity = free + weights = 24576
        return f;
    };
    const auto at_1300 = solve_vram_tier(facts_at_free(mib(1300)));
    check(at_1300.free_after_bytes == mib(1300) && !at_1300.below_band &&
              same(at_1300.reason, "ok"),
          "1300 MiB is the top of the good band");
    const auto at_1200 = solve_vram_tier(facts_at_free(mib(1200)));
    check(at_1200.free_after_bytes == mib(1200) && !at_1200.below_band &&
              same(at_1200.reason, "ok"),
          "1200 MiB is the bottom of the good band");
    const auto at_1199 = solve_vram_tier(facts_at_free(mib(1199)));
    check(at_1199.below_band && !at_1199.rejected && same(at_1199.reason, "vram_below_band"),
          "1199 MiB is reported below the band but not rejected above WDDM LOW");
    const auto at_850 = solve_vram_tier(facts_at_free(mib(850)));
    check(at_850.free_after_bytes == mib(850) && at_850.wddm_low_ok && !at_850.rejected,
          "850 MiB is exactly WDDM LOW and still legal");
    const auto at_849 = solve_vram_tier(facts_at_free(mib(849)));
    check(at_849.rejected && same(at_849.reason, "vram_low") && at_849.deficit_bytes == mib(1),
          "below WDDM LOW is rejected with a 1 MiB deficit");
    check(at_849.below_floor_fixed_only,
          "a fixed baseline with no KV/EC claim is flagged as soft (nothing left to trim)");
    // 32K/C8 dynamic serve: fixed baseline + a one-page KV floor leaves ~663 MiB, below the WDDM
    // LOW floor; all movable claims are already at their floor, so it is the same tight baseline.
    VramTierFacts floor_f;
    floor_f.weights_bytes = mib(20000);
    floor_f.free_bytes = mib(663); // capacity 20663, fixed 20000, available 663
    floor_f.kv_request_bytes = mib(862);
    floor_f.kv_min_bytes = 1; // one residency page floor (bytes, not MiB)
    const auto floor_g = solve_vram_tier(floor_f);
    check(floor_g.rejected && floor_g.kv_device_bytes == 1 &&
              floor_g.below_floor_fixed_only,
          "KV already reduced to its one-page floor is reported as the tight baseline");
}

void test_vram_kv_min_never_exceeds_request() {
    VramTierFacts f = base_vram_facts();
    f.kv_request_bytes = 0;
    f.kv_min_bytes = mib(2048);
    const auto g = solve_vram_tier(f);
    check(g.kv_device_bytes == 0 && g.kv_min_bytes == 0,
          "a floor larger than a zero request cannot invent a KV grant");
    check(g.ec_bytes == mib(31), "auto EC keeps the remaining 31 MiB");
}

RamTierFacts base_ram_facts() {
    RamTierFacts f;
    f.total_phys_ram_bytes = mib(65536);
    f.avail_host_ram_bytes = mib(51200);
    f.commit_avail_bytes = mib(40960);
    f.commit_known = true;
    f.is_windows = true;
    f.wddm_shared_budget_bytes = mib(32768);
    f.wddm_shared_usage_bytes = mib(2048);
    return f;
}

void test_ram_healthy_c8_1m_all_pinned() {
    RamTierFacts f = base_ram_facts();
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.qsa_pinned_window_bytes = mib(680);
    f.qsa_slot_table_bytes = mib(80);
    f.qsa_host_index_bytes = mib(3300); // 2640 leaf + 660 coarse
    f.state_host_bytes = mib(512);
    f.staging_bytes = mib(216);
    f.host_kv_auto_budget_bytes = mib(24576);

    const auto g = solve_ram_tier(f);
    check(g.fixed_host_bytes == mib(4788), "pinned window+table+index+state+staging are fixed");
    check(g.host_kv_grant_bytes == mib(24576) && !g.host_kv_capped,
          "the 24576 MiB derived KV budget survives beside the 19000 MiB arena");
    check(g.host_kv_ceiling_bytes == mib(25364), "fit-branch ceiling is avail-fixed-arena-2GiB");
    check(g.later_host_applied, "the arena is always counted as later_host for a derived budget");
    check(g.pinned_request_bytes == mib(23060), "pinned request = 4060 QSA + 19000 arena");
    check(!g.pin_refused && g.pinned_grant_bytes == mib(23060), "whole request fits WDDM/guard");
    check(g.pageable_tail_bytes == 0, "full-pin leaves no pageable tail");
    check(!g.arena_spills && g.host_arena_backed_bytes == mib(19000),
          "the arena is not capped by RAM in the healthy snapshot");
    check(!g.rejected && same(g.reason, "ok") && same(g.fallback, "none"), "healthy RAM plan has no fallback");
}

void test_ram_later_host_caps_host_kv() {
    RamTierFacts f = base_ram_facts();
    f.avail_host_ram_bytes = mib(36864);
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.qsa_pinned_window_bytes = mib(680);
    f.qsa_slot_table_bytes = mib(80);
    f.state_host_bytes = mib(512);
    f.staging_bytes = mib(216);
    f.host_kv_auto_budget_bytes = mib(24576);

    const auto g = solve_ram_tier(f);
    check(g.fixed_host_bytes == mib(1488), "fixed host = 760 QSA + 512 state + 216 staging");
    check(g.host_kv_ceiling_bytes == mib(14328),
          "fit-branch ceiling = 35376 avail after fixed - 19000 arena - 2048 reserve");
    check(g.host_kv_grant_bytes == mib(14328) && g.host_kv_capped,
          "derived host KV budget is capped to the later_host ceiling");
    check(same(g.reason, "later_host_cap") && same(g.fallback, "host_kv_lower"),
          "reason names the arena-first reservation");
    check(!g.arena_spills && !g.pin_refused, "healthy-ish box still pins and backs the arena");
}

void test_ram_arena_spill_and_pin_refused() {
    RamTierFacts f;
    f.total_phys_ram_bytes = mib(32768); // <=34 GiB -> auto os reserve 4 GiB
    f.avail_host_ram_bytes = mib(14336);
    f.commit_avail_bytes = mib(20480);
    f.commit_known = true;
    f.is_windows = true;
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.host_kv_auto_budget_bytes = mib(8192);

    const auto g = solve_ram_tier(f);
    check(g.os_reserve_bytes == mib(4096), "32 GiB box uses the 4 GiB auto OS reserve");
    check(g.host_kv_ceiling_bytes == mib(4096),
          "spill branch ceiling = min(avail-6GiB, 40% of avail-os) = 4096 MiB");
    check(g.host_kv_grant_bytes == mib(4096) && g.host_kv_capped,
          "host KV takes the bounded spill share");
    check(g.host_arena_backed_bytes == mib(10240) && g.arena_spills,
          "only 10240 MiB of the 19000 MiB arena can be backed beside host KV");
    check(g.pin_refused, "19000 MiB pinned exceeds the RAM/commit allowance (2048 MiB room)");
    check(g.pinned_allowance_bytes == mib(2048), "pin room = phys avail 14336 - 12288 reserve");
    check(g.pinned_grant_bytes == mib(2048), "only the allowed prefix is pinned");
    check(g.host_arena_pinned_bytes == mib(2048) && g.pageable_tail_bytes == mib(16952),
          "the rest of the arena becomes pageable tail");
    check(same(g.reason, "ram_pin_refused") && same(g.fallback, "pageable_tail"),
          "pin refusal is the reported reason beside the later_host cap");
}

void test_ram_explicit_host_kv_over_ceiling() {
    RamTierFacts f = base_ram_facts();
    f.avail_host_ram_bytes = mib(36864);
    f.host_arena_bytes = mib(19000);
    f.host_kv_explicit = true;
    f.host_kv_request_bytes = mib(30000);
    f.host_kv_auto_budget_bytes = mib(1024); // must be ignored for an explicit budget

    const auto g = solve_ram_tier(f);
    check(g.host_kv_ceiling_bytes == mib(15816), "ceiling still computed for the report");
    check(g.host_kv_grant_bytes == mib(30000) && !g.host_kv_capped,
          "an explicit --host-context-mib is not silently rewritten");
    check(g.host_kv_over_ceiling, "the plan reports that the explicit value is over the ceiling");
    check(same(g.reason, "explicit_host_kv_over_ceiling") && same(g.fallback, "explicit_override"),
          "explicit override is named in the reason");
    check(!g.later_host_applied, "explicit host KV does not take the later_host adjustment");
    check(g.arena_spills, "the arena is reported as spilling when explicit KV eats the room");
}

void test_ram_auto_budget_defaults_to_ceiling() {
    RamTierFacts f = base_ram_facts();
    f.avail_host_ram_bytes = mib(36864);
    f.host_arena_bytes = mib(19000);
    const auto g = solve_ram_tier(f);
    check(g.host_kv_ceiling_bytes == mib(15816), "no fixed host claims: ceiling = avail-arena-2GiB");
    check(g.host_kv_request_bytes == mib(15816) && g.host_kv_grant_bytes == mib(15816),
          "with no derived budget given, the ceiling is the automatic budget");
    check(!g.host_kv_capped && g.later_host_applied && same(g.reason, "ok"),
          "using the ceiling is not a cap fallback");
}

void test_ram_qsa_window_shrinks_before_host_kv() {
    RamTierFacts f = base_ram_facts();
    f.avail_host_ram_bytes = mib(19968);
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.qsa_pinned_window_bytes = mib(1024);
    f.qsa_window_floor_bytes = mib(256);
    f.host_kv_auto_budget_bytes = mib(8192);

    const auto g = solve_ram_tier(f);
    check(g.qsa_window_reduced && g.qsa_window_grant_bytes == mib(968),
          "window gives up the 56 MiB that squeezed arena + KV minimum");
    check(!g.qsa_window_below_floor, "the 256 MiB floor is respected");
    check(g.fixed_host_bytes == mib(968), "fixed host follows the shrunk window");
    check(g.host_kv_grant_bytes == 0, "after the window shrinks there is no RAM left for host KV");
    check(g.host_arena_backed_bytes == mib(19000) && !g.arena_spills,
          "the arena itself fits exactly after the window shrink");
    check(same(g.reason, "qsa_window_reduced") && same(g.fallback, "qsa_window_shrink"),
          "reason names the QSA window fallback first");
    check(g.pin_refused, "pinning 19000+968 still exceeds the RAM/commit pin allowance");
}

void test_ram_qsa_window_never_shrinks_below_floor() {
    RamTierFacts f = base_ram_facts();
    f.avail_host_ram_bytes = mib(19000);
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.qsa_pinned_window_bytes = mib(1024);
    f.qsa_window_floor_bytes = mib(1024); // conservative: floor == request
    f.host_kv_auto_budget_bytes = mib(8192);
    const auto g = solve_ram_tier(f);
    check(!g.qsa_window_reduced && g.qsa_window_grant_bytes == mib(1024),
          "a non-reducible window is never shrunk in the plan");
    check(g.arena_spills && g.host_kv_grant_bytes == 0,
          "the arena gives way instead of a plan-only window change");

    RamTierFacts e = base_ram_facts();
    e.avail_host_ram_bytes = mib(19000);
    e.host_arena_bytes = mib(19000);
    e.qsa_pinned_window_bytes = mib(1024);
    e.qsa_window_floor_bytes = 0;
    e.qsa_window_explicit = true;
    e.host_kv_auto_budget_bytes = mib(8192);
    const auto ge = solve_ram_tier(e);
    check(!ge.qsa_window_reduced && ge.qsa_window_grant_bytes == mib(1024),
          "an explicit QSA window is never reduced by the plan");

    RamTierFacts t = base_ram_facts();
    t.avail_host_ram_bytes = mib(512);
    t.qsa_pinned_window_bytes = mib(1024);
    t.qsa_window_floor_bytes = mib(1024);
    t.host_kv_auto_budget_bytes = mib(8192);
    const auto gt = solve_ram_tier(t);
    check(!gt.qsa_window_reduced && gt.qsa_window_grant_bytes == mib(1024) &&
              gt.qsa_window_below_floor && same(gt.reason, "qsa_window_below_floor"),
          "a window that cannot fit is reported below_floor, not rewritten");
}

void test_ram_unmeasured_keeps_asks() {
    RamTierFacts f;
    f.total_phys_ram_bytes = mib(65536);
    f.host_arena_bytes = mib(19000);
    f.host_arena_pinned_bytes = mib(19000);
    f.qsa_pinned_window_bytes = mib(680);
    f.qsa_slot_table_bytes = mib(80);
    f.qsa_host_index_bytes = mib(3300);
    f.state_host_bytes = mib(512);
    f.staging_bytes = mib(216);
    f.host_kv_auto_budget_bytes = mib(8192);
    const auto g = solve_ram_tier(f);
    check(!g.physical_known && same(g.reason, "ok_unmeasured") && !g.rejected,
          "unreadable RAM is not treated as empty");
    check(!g.host_kv_ceiling_known &&
              g.host_kv_ceiling_bytes == std::numeric_limits<std::uint64_t>::max(),
          "unreadable RAM does not clamp the host KV ceiling");
    check(g.host_kv_grant_bytes == mib(8192) && !g.host_kv_capped,
          "the derived host KV budget keeps its ask");
    check(g.host_arena_backed_bytes == mib(19000), "the arena keeps its ask");
    check(!g.pin_refused && g.pageable_tail_bytes == 0,
          "unmeasured RAM/commit leaves the 29 GiB WDDM auto pin cap in force");
}

void test_ram_fixed_exceeded() {
    RamTierFacts f;
    f.total_phys_ram_bytes = mib(32768);
    f.avail_host_ram_bytes = mib(1024);
    f.state_host_bytes = mib(2048);
    const auto g = solve_ram_tier(f);
    check(g.rejected && same(g.reason, "ram_fixed_exceeded") && same(g.fallback, "reject"),
          "fixed host claims beyond RAM reject");
    check(g.deficit_bytes == mib(1024), "fixed host deficit is exact");
    check(g.host_kv_grant_bytes == 0, "no host KV is granted on a rejected fixed plan");
}

void test_ssd_headroom_and_shared_quota() {
    SsdTierFacts f;
    f.volume_known = true;
    f.volume_free_bytes = mib(51200); // 50 GiB
    f.qsa_backing_request_bytes = mib(43520); // 42.5 GiB
    f.legacy_spill_request_bytes = mib(717);  // ~0.7 GiB
    const auto g = solve_ssd_tier(f);
    check(g.headroom_bytes == gib(2), "default per-store headroom is 2 GiB");
    check(g.qsa_grant_bytes == mib(43520) && g.spill_grant_bytes == mib(717),
          "both stores fit inside free - 2 GiB");
    check(g.committed_bytes == mib(44237) && g.free_after_bytes == mib(6963),
          "committed and free-after are exact");
    check(!g.rejected && same(g.reason, "ok") && same(g.fallback, "none"), "healthy SSD plan");
}

void test_ssd_auto_caps_to_free() {
    SsdTierFacts f;
    f.volume_known = true;
    f.volume_free_bytes = mib(45056); // 44 GiB -> pool 42 GiB
    f.qsa_backing_request_bytes = mib(43520); // 42.5 GiB
    f.legacy_spill_request_bytes = mib(717);
    const auto g = solve_ssd_tier(f);
    check(g.qsa_reduced && g.qsa_grant_bytes == mib(43008), "QSA backing is capped to 42 GiB pool");
    check(g.spill_reduced && g.spill_grant_bytes == 0,
          "auto spill gets nothing once QSA backing took the pool");
    check(!g.rejected && same(g.reason, "ssd_free_low_auto_capped") && same(g.fallback, "store_capped"),
          "auto capping is reported without rejecting startup");
    check(g.free_after_bytes == mib(2048), "exactly the 2 GiB headroom remains");
}

void test_ssd_explicit_not_rewritten() {
    SsdTierFacts f;
    f.volume_known = true;
    f.volume_free_bytes = mib(4096); // 4 GiB -> pool 2 GiB
    f.qsa_backing_request_bytes = mib(43520);
    f.legacy_spill_request_bytes = mib(7168); // explicit 7 GiB > pool
    f.legacy_spill_explicit = true;
    const auto g = solve_ssd_tier(f);
    check(g.spill_refused && g.spill_grant_bytes == 0,
          "an explicit spill capacity that cannot fit is refused, not shrunk");
    check(g.deficit_bytes == mib(5120),
          "explicit refusal reports the missing capacity against the 2 GiB pool");
    check(g.qsa_grant_bytes == mib(2048), "the auto store still gets what fits after the refusal");
    check(g.rejected && same(g.reason, "ssd_free_low") && same(g.fallback, "reject_store"),
          "explicit SSD refusal is a plan rejection");
}

void test_ssd_explicit_priority() {
    SsdTierFacts f;
    f.volume_known = true;
    f.volume_free_bytes = mib(51200); // pool 48 GiB = 49152 MiB
    f.qsa_backing_request_bytes = mib(43520);
    f.legacy_spill_request_bytes = mib(7168); // explicit 7 GiB
    f.legacy_spill_explicit = true;
    const auto g = solve_ssd_tier(f);
    check(g.spill_grant_bytes == mib(7168) && !g.spill_refused,
          "the explicit store is served first and keeps its exact value");
    check(g.qsa_grant_bytes == mib(41984) && g.qsa_reduced,
          "the automatic QSA backing is the one that shrinks (49152 - 7168)");
    check(g.committed_bytes == mib(49152) && g.free_after_bytes == mib(2048),
          "committed equals free - headroom");
    check(!g.rejected && same(g.reason, "ssd_free_low_auto_capped"),
          "only the auto store was capped");
}

void test_ssd_unknown_volume() {
    SsdTierFacts f;
    f.qsa_backing_request_bytes = mib(43520);
    f.legacy_spill_request_bytes = mib(717);
    const auto g = solve_ssd_tier(f);
    check(!g.volume_known && !g.rejected, "unknown volume is not rejected");
    check(g.qsa_grant_bytes == mib(43520) && g.spill_grant_bytes == mib(717),
          "an unknown volume keeps both requests");
    check(same(g.reason, "ssd_free_unknown") && !g.rejected, "unknown SSD free is visible, not a refusal");
}

void test_master_plan_and_reasons() {
    TierBudgetInput in;
    in.mode = TierPolicyMode::performance;
    in.vram = base_vram_facts();
    in.ram = base_ram_facts();
    in.ram.host_arena_bytes = mib(19000);
    in.ram.host_kv_auto_budget_bytes = mib(8192);
    in.ssd.volume_known = true;
    in.ssd.volume_free_bytes = mib(51200);
    in.ssd.qsa_backing_request_bytes = mib(43520);
    const auto plan = solve_tier_budget(in);
    check(!plan.rejected && same(plan.reason, "ok"), "healthy three-tier plan is ok");
    check(std::string(tier_policy_mode_name(plan.mode)) == "performance",
          "mode name maps performance");
    check(plan.vram.ec_bytes == mib(31) && plan.ram.host_kv_grant_bytes == mib(8192),
          "master returns each tier's grant");

    TierBudgetInput bad = in;
    bad.vram.kv_explicit = true;
    bad.vram.kv_request_bytes = mib(2048);
    bad.vram.weights_bytes = mib(21504);
    bad.vram.free_bytes = mib(3072);
    bad.vram.workspace_bytes = 0;
    bad.vram.state_bytes = 0;
    bad.vram.graphs_bytes = 0;
    bad.vram.ec_explicit = false;
    bad.vram.ec_min_bytes = mib(1024);
    const auto rejected = solve_tier_budget(bad);
    check(rejected.rejected && same(rejected.reason, "explicit_kv_vram_low"),
          "VRAM rejection propagates to the master plan");

    TierBudgetInput ssd_bad = in;
    ssd_bad.ssd.volume_free_bytes = mib(4096);
    ssd_bad.ssd.legacy_spill_request_bytes = mib(7168);
    ssd_bad.ssd.legacy_spill_explicit = true;
    const auto ssd_rejected = solve_tier_budget(ssd_bad);
    check(ssd_rejected.rejected && same(ssd_rejected.reason, "ssd_free_low"),
          "explicit SSD refusal propagates to the master plan");

    check(tier_sat_add(std::numeric_limits<std::uint64_t>::max(), 1) ==
              std::numeric_limits<std::uint64_t>::max(),
          "saturating add never wraps");
}

void test_vram_admission_thresholds() {
    const auto at_192 = tier_vram_admission(mib(192), true);
    check(!at_192.evict_graphs_before_instantiate && !at_192.allow_restore &&
              std::string(at_192.reason) == "wddm_restore_below_256mib",
          "192 MiB is the exact graph-eviction boundary but still below the restore floor");
    const auto at_191 = tier_vram_admission(mib(191), true);
    check(at_191.evict_graphs_before_instantiate && !at_191.allow_restore &&
              std::string(at_191.reason) == "wddm_restore_below_256mib",
          "191 MiB asks for eviction before instantiation and skips restore");
    const auto at_256 = tier_vram_admission(mib(256), true);
    check(!at_256.evict_graphs_before_instantiate && at_256.allow_restore &&
              std::string(at_256.reason) == "ok",
          "256 MiB allows conversation restore");
    const auto at_255 = tier_vram_admission(mib(255), true);
    check(!at_255.evict_graphs_before_instantiate && !at_255.allow_restore &&
              std::string(at_255.reason) == "wddm_restore_below_256mib",
          "255 MiB skips restore before graph capture needs the headroom");
    const auto other = tier_vram_admission(0, false);
    check(!other.evict_graphs_before_instantiate && other.allow_restore &&
              std::string(other.reason) == "ok",
          "non-Windows hosts are never gated by the WDDM thresholds");
}

// task-48: Tree-16 T16-D startup scratch request and headroom decision.
void test_tree16_scratch_request_sizes() {
    using namespace ninfer::models::text_arch::execution;
    const auto c8 = tree16_tier_request(
        plan_tree16_state(tree16_qwen4_35b_state_geometry(8, kTree16VerifyColumns)));
    check(c8.valid, "Tree-16 C8 x 16 plan is valid");
    check(c8.vram_workspace_bytes == 74096640ULL,
          "Tree-16 C8 x 16 request is 74,096,640 B (70.66 MiB)");
    check(c8.host_ram_bytes == 0 && c8.ssd_bytes == 0,
          "Tree-16 scratch is VRAM-only (host/SSD authority is zero)");
    check(c8.requires_explicit_grant && c8.preserves_existing_band,
          "Tree-16 request requires an explicit grant and preserves the band");
    const auto c1 = tree16_tier_request(
        plan_tree16_state(tree16_qwen4_35b_state_geometry(1, kTree16VerifyColumns)));
    const auto c4 = tree16_tier_request(
        plan_tree16_state(tree16_qwen4_35b_state_geometry(4, kTree16VerifyColumns)));
    check(c1.valid && c1.vram_workspace_bytes == 9262080ULL,
          "Tree-16 C1 x 16 request is 9,262,080 B (8.83 MiB)");
    check(c4.valid && c4.vram_workspace_bytes == 37048320ULL,
          "Tree-16 C4 x 16 request is 37,048,320 B (35.33 MiB)");
}

void test_tree16_headroom_decision_branches() {
    constexpr std::uint64_t kScratch = 74096640ULL;
    VramTierGrant baseline;
    baseline.capacity_bytes = mib(24576);
    baseline.capacity_known = true;
    baseline.fixed_bytes = mib(23245);
    baseline.ec_bytes = mib(200);
    baseline.kv_device_bytes = 0;
    baseline.reserve_bytes = mib(1300);
    baseline.free_after_bytes = mib(1300);
    baseline.ec_explicit = false;
    VramTierGrant with_tree = baseline;
    with_tree.fixed_bytes += kScratch;
    with_tree.ec_bytes -= kScratch;
    // fixed +70.66 MiB, automatic EC -70.66 MiB: free_after stays at the 1300 MiB band.
    with_tree.free_after_bytes = baseline.free_after_bytes;

    auto zero = decide_tree16_headroom(baseline, baseline, 0);
    check(!zero.granted && same(zero.reason, "no_request"),
          "no tree request never grants headroom");

    auto granted = decide_tree16_headroom(baseline, with_tree, kScratch);
    check(granted.granted && granted.granted_bytes == kScratch &&
              granted.requested_bytes == kScratch && same(granted.reason, "granted"),
          "auto EC may shrink by the fixed scratch while the band stays intact");
    check(granted.free_after_bytes == mib(1300),
          "granted free_after is the candidate's free memory (still at 1300 MiB)");

    VramTierGrant rejected = baseline;
    rejected.rejected = true;
    check(!decide_tree16_headroom(rejected, with_tree, kScratch).granted &&
              same(decide_tree16_headroom(rejected, with_tree, kScratch).reason,
                   "baseline_rejected"),
          "a rejected baseline never grants tree scratch");

    VramTierGrant below = baseline;
    below.below_band = true;
    below.free_after_bytes = mib(1150);
    check(!decide_tree16_headroom(below, with_tree, kScratch).granted &&
              same(decide_tree16_headroom(below, with_tree, kScratch).reason,
                   "baseline_below_band"),
          "a baseline already below 1200 MiB never grants tree scratch");

    VramTierGrant tree_rejected = with_tree;
    tree_rejected.rejected = true;
    check(!decide_tree16_headroom(baseline, tree_rejected, kScratch).granted &&
              same(decide_tree16_headroom(baseline, tree_rejected, kScratch).reason,
                   "tree_budget_rejected"),
          "a rejected candidate does not grant tree scratch");

    VramTierGrant lowered = with_tree;
    lowered.reserve_lowered = true;
    check(!decide_tree16_headroom(baseline, lowered, kScratch).granted &&
              same(decide_tree16_headroom(baseline, lowered, kScratch).reason,
                   "reserve_lowered"),
          "a lowered reserve rejects the tree scratch");

    VramTierGrant broken = baseline;
    broken.ec_explicit = true;
    broken.free_after_bytes = mib(1220);
    VramTierGrant broken_tree = with_tree;
    broken_tree.ec_explicit = true;
    broken_tree.free_after_bytes = mib(1220) - kScratch;
    broken_tree.below_band = true;
    check(!decide_tree16_headroom(broken, broken_tree, kScratch).granted &&
              same(decide_tree16_headroom(broken, broken_tree, kScratch).reason,
                   "band_would_break"),
          "a candidate below 1200 MiB is denied as band_would_break");

    VramTierGrant explicit_ec = baseline;
    explicit_ec.ec_explicit = true;
    explicit_ec.ec_bytes = mib(1000);
    VramTierGrant explicit_tree = with_tree;
    explicit_tree.ec_explicit = true;
    explicit_tree.ec_bytes = mib(1000) - kScratch;
    check(!decide_tree16_headroom(explicit_ec, explicit_tree, kScratch).granted &&
              same(decide_tree16_headroom(explicit_ec, explicit_tree, kScratch).reason,
                   "ec_reduced"),
          "explicit EC is protected from the tree scratch");

    VramTierGrant kv_base = baseline;
    kv_base.kv_device_bytes = mib(1024);
    VramTierGrant kv_tree = with_tree;
    kv_tree.kv_device_bytes = mib(1024) - kScratch;
    check(!decide_tree16_headroom(kv_base, kv_tree, kScratch).granted &&
              same(decide_tree16_headroom(kv_base, kv_tree, kScratch).reason,
                   "kv_device_reduced"),
          "KV device reduction is not allowed to pay for the tree scratch");
}

void test_tree16_headroom_solver_band() {
    // Mirror the startup gate: the baseline solve is the settled plan, the candidate adds the
    // C8 x 16 scratch (70.66 MiB) to the fixed workspace and locks KV at the settled request.
    constexpr std::uint64_t kScratch = 74096640ULL;
    const auto solve_pair = [&](VramTierFacts base, VramTierGrant& baseline,
                                VramTierGrant& candidate) {
        base.target_free_low_bytes = 0;
        baseline = solve_vram_tier(base);
        VramTierFacts tree = base;
        tree.workspace_bytes += kScratch;
        tree.kv_min_bytes = tree.kv_request_bytes;
        tree.kv_explicit = true;
        candidate = solve_vram_tier(tree);
    };

    // 1) Explicit EC with ample free memory above the band: granted, EC/KV unchanged.
    VramTierFacts roomy;
    roomy.total_bytes = mib(32768);
    roomy.free_bytes = mib(11264); // free + weights = 32768
    roomy.weights_bytes = mib(21504);
    roomy.workspace_bytes = mib(1024);
    roomy.state_bytes = mib(512);
    roomy.graphs_bytes = mib(205);
    roomy.kv_request_bytes = mib(1024);
    roomy.ec_request_bytes = mib(6000);
    roomy.ec_explicit = true;
    roomy.kv_explicit = true;
    VramTierGrant roomy_base, roomy_tree;
    solve_pair(roomy, roomy_base, roomy_tree);
    auto roomy_decision = decide_tree16_headroom(roomy_base, roomy_tree, kScratch);
    check(roomy_base.free_after_bytes == mib(2499) && !roomy_base.below_band,
          "roomy baseline leaves 2499 MiB after fixed/KV/EC");
    check(roomy_tree.ec_bytes == roomy_base.ec_bytes &&
              roomy_tree.kv_device_bytes == roomy_base.kv_device_bytes,
          "roomy candidate keeps explicit EC and KV");
    check(roomy_decision.granted && roomy_decision.granted_bytes == kScratch,
          "headroom above the band grants the C8 scratch");
    check(roomy_tree.free_after_bytes == roomy_base.free_after_bytes - kScratch,
          "granted scratch is paid by free_after, not by EC/KV");

    // 2) Explicit EC with only the 1300 MiB band left: the candidate must reduce EC or dip below
    // 1200 MiB, so it is denied and the baseline stays authoritative.
    VramTierFacts tight_ec = roomy;
    tight_ec.ec_request_bytes = mib(8223); // baseline free_after = 1300 MiB exactly
    VramTierGrant tight_ec_base, tight_ec_tree;
    solve_pair(tight_ec, tight_ec_base, tight_ec_tree);
    auto tight_ec_decision = decide_tree16_headroom(tight_ec_base, tight_ec_tree, kScratch);
    check(tight_ec_base.free_after_bytes == mib(1300) && !tight_ec_base.below_band,
          "tight explicit EC baseline sits at the 1300 MiB band top");
    check(tight_ec_tree.ec_bytes < tight_ec_base.ec_bytes,
          "candidate would have to shrink explicit EC");
    check(!tight_ec_decision.granted && same(tight_ec_decision.reason, "ec_reduced"),
          "explicit EC reduction rejects the tree scratch");

    // 3) Explicit EC at its floor with free_after 1273 MiB: the candidate has to lower the reserve
    // by the scratch, so the grant is denied (the baseline stays authoritative).
    VramTierFacts edge_ec = roomy;
    edge_ec.ec_request_bytes = mib(7226);
    edge_ec.ec_min_bytes = mib(7226);
    VramTierGrant edge_base, edge_tree;
    solve_pair(edge_ec, edge_base, edge_tree);
    auto edge_decision = decide_tree16_headroom(edge_base, edge_tree, kScratch);
    check(edge_base.free_after_bytes == mib(1273) && edge_base.reserve_lowered &&
              !edge_base.below_band,
          "explicit EC floor baseline sits at 1273 MiB with a lowered reserve");
    check(edge_tree.reserve_lowered && edge_tree.free_after_bytes == mib(1273) - kScratch &&
              edge_tree.free_after_bytes >= mib(1200),
          "candidate stays above 1200 MiB but only by lowering the reserve");
    check(!edge_decision.granted && same(edge_decision.reason, "reserve_lowered"),
          "reserve lowering rejects the tree scratch even above 1200 MiB");

    // 4) Auto EC fills to the 1300 band top; the scratch is paid by the automatic cache while
    // free_after stays above 1200 MiB (no band/reserve/KV reduction).
    VramTierFacts auto_facts;
    auto_facts.total_bytes = mib(24576);
    auto_facts.free_bytes = mib(3072);
    auto_facts.weights_bytes = mib(21504);
    auto_facts.workspace_bytes = mib(1024);
    auto_facts.state_bytes = mib(512);
    auto_facts.graphs_bytes = mib(205);
    VramTierGrant auto_base, auto_tree;
    solve_pair(auto_facts, auto_base, auto_tree);
    auto auto_decision = decide_tree16_headroom(auto_base, auto_tree, kScratch);
    check(auto_base.free_after_bytes == mib(1300) && auto_base.ec_bytes == mib(31),
          "auto EC baseline fills to 1300 MiB");
    check(auto_tree.ec_bytes == 0 && auto_tree.free_after_bytes == mib(1331) - kScratch,
          "auto EC absorbs the fixed scratch and free_after stays above 1200 MiB");
    check(auto_decision.granted && auto_decision.granted_bytes == kScratch,
          "auto EC reduction keeps the band and grants the scratch");

    // 5) Auto EC at its floor: the solver lowers the reserve, which must deny the scratch.
    VramTierFacts floor_facts = auto_facts;
    floor_facts.ec_min_bytes = mib(20);
    VramTierGrant floor_base, floor_tree;
    solve_pair(floor_facts, floor_base, floor_tree);
    auto floor_decision = decide_tree16_headroom(floor_base, floor_tree, kScratch);
    check(floor_base.free_after_bytes == mib(1300) && floor_base.ec_bytes == mib(31),
          "auto EC floor baseline still sits at 1300 MiB");
    check(floor_tree.reserve_lowered && floor_tree.free_after_bytes < mib(1300),
          "floor candidate lowers the reserve for the scratch");
    check(!floor_decision.granted && same(floor_decision.reason, "reserve_lowered"),
          "reserve lowering rejects the tree scratch");

    // 6) Baseline already below the band (reserve lowered into the [850,1200) WDDM zone).
    VramTierFacts below_facts = auto_facts;
    below_facts.ec_min_bytes = mib(231); // 200 MiB above the 31 MiB budget
    below_facts.ec_explicit = false;
    VramTierGrant below_base, below_tree;
    solve_pair(below_facts, below_base, below_tree);
    check(below_base.below_band && below_base.free_after_bytes == mib(1100),
          "baseline below the 1200 MiB band is reported, not hidden");
    auto below_decision = decide_tree16_headroom(below_base, below_tree, kScratch);
    check(!below_decision.granted && same(below_decision.reason, "baseline_below_band"),
          "below-band baseline never grants optional tree scratch");
}

// task-58: Tree-16 scratch geometry derived from the current pack config.
void test_tree16_geometry_from_pack() {
    using namespace ninfer::models::text_arch::execution;
    Tree16PackGeometryFacts qwen;
    qwen.lanes = 8;
    qwen.columns = 16;
    qwen.streamed_qsa_kv = true;
    qwen.attention_layers = 10;
    qwen.attention_head_dim = 256;
    qwen.attention_kv_heads = 2;
    qwen.has_gdn = true;
    qwen.gdn_key_heads = 16;
    qwen.gdn_key_head_dim = 128;
    qwen.gdn_value_heads = 32;
    qwen.gdn_value_head_dim = 128;
    qwen.gdn_conv_kernel_dim = 4;
    qwen.has_ple = true;
    qwen.ple_embed_dim = 2048;

    const auto qwen_legacy = tree16_tier_request(
        plan_tree16_state(tree16_qwen4_35b_state_geometry(8, kTree16VerifyColumns)));
    check(qwen_legacy.valid && qwen_legacy.vram_workspace_bytes == 74096640ULL,
          "Qwen4-35B legacy geometry still requests 74,096,640 B");
    check(tree16_scratch_bytes_for_pack(qwen) == qwen_legacy.vram_workspace_bytes,
          "pack-derived Qwen4-35B facts reproduce the legacy C8 x 16 upper bound");
    auto qwen_c1 = qwen;
    qwen_c1.lanes = 1;
    auto qwen_c4 = qwen;
    qwen_c4.lanes = 4;
    check(tree16_scratch_bytes_for_pack(qwen_c1) == 9262080ULL,
          "pack-derived Qwen4-35B C1 x 16 request is 8.83 MiB");
    check(tree16_scratch_bytes_for_pack(qwen_c4) == 37048320ULL,
          "pack-derived Qwen4-35B C4 x 16 request is 35.33 MiB");

    // Non-Qwen4 pack: dense BF16 K+V over all text layers, no GDN/PLE region.
    Tree16PackGeometryFacts dense;
    dense.lanes = 8;
    dense.columns = 16;
    dense.attention_layers = 8;
    dense.attention_head_dim = 128;
    dense.attention_kv_heads = 4;
    check(dense.attention_head_dim * dense.attention_kv_heads * 4 == 2048ULL,
          "dense BF16 KV block is head_dim * kv_heads * 4 B per token");
    check(tree16_scratch_bytes_for_pack(dense) == 2097152ULL,
          "dense 8-layer pack request is 8*16*2048*8 = 2,097,152 B");
    Tree16StateGeometry dense_geometry;
    dense_geometry.kv_block_bytes = 2048;
    dense_geometry.kv_block_tokens = 1;
    dense_geometry.kv_layers_budgeted = 8;
    dense_geometry.gdn_layers_budgeted = 0;
    dense_geometry.ple_layers_budgeted = 0;
    dense_geometry.lanes = 8;
    dense_geometry.columns = 16;
    check(plan_tree16_state(dense_geometry).total_scratch_bytes == 2097152ULL,
          "derived dense pack request equals the canonical tree16_state plan");

    // GDN region derived from the pack's linear attention config.
    Tree16PackGeometryFacts gdn;
    gdn.lanes = 8;
    gdn.columns = 16;
    gdn.attention_layers = 4;
    gdn.attention_head_dim = 256;
    gdn.attention_kv_heads = 2;
    gdn.has_gdn = true;
    gdn.gdn_key_heads = 8;
    gdn.gdn_key_head_dim = 128;
    gdn.gdn_value_heads = 24;
    gdn.gdn_value_head_dim = 128;
    gdn.gdn_conv_kernel_dim = 4;
    // GDN layer: (2*8*128 + 24*128)*3*2 + 128*128*24*4 = 30,720 + 1,572,864 = 1,603,584 B.
    // KV: 8*16*2048*4 = 1,048,576 B; GDN region: 8*4*1,603,584 = 51,314,688 B.
    check(tree16_scratch_bytes_for_pack(gdn) == 52363264ULL,
          "GDN pack request adds the derived conv + recurrent layer-local region");

    // PLE-only region derived from ple.embed_dim (2048 channels x 4 streams x 9 history x BF16).
    Tree16PackGeometryFacts ple;
    ple.lanes = 8;
    ple.columns = 16;
    ple.has_ple = true;
    ple.ple_embed_dim = 2048;
    check(tree16_scratch_bytes_for_pack(ple) == 4718592ULL,
          "PLE pack request is 8 lanes * 4 copies * 147,456 B");

    check(tree16_scratch_bytes_for_pack(Tree16PackGeometryFacts{}) == 0,
          "empty geometry facts request zero scratch");
}

// task-58: process-wide actual-event counters for graph eviction and restore skip.
void test_tier_policy_process_event_counters() {
    using namespace tier_policy_events;
    check(graph_family_evictions().load() == 0 && restore_skips_low_vram().load() == 0,
          "process event counters start at zero");
    std::vector<std::string> tokens;
    append_process_fallbacks(tokens);
    check(tokens.empty(), "no policy token is emitted before an actual event");
    note_graph_family_evicted();
    note_graph_family_evicted();
    note_restore_skipped_low_vram();
    check(graph_family_evictions().load() == 2 && restore_skips_low_vram().load() == 1,
          "event site increments the process-wide counters");
    append_process_fallbacks(tokens);
    check(tokens.size() == 2 && tokens[0] == "graph_family_evicted" &&
              tokens[1] == "restore_skipped_low_vram",
          "actual events append the graph/restore policy tokens");
}

} // namespace

int main() {
    test_vram_auto_fills_reserve_band();
    test_vram_ec_reduced_before_kv();
    test_vram_ec_then_kv_reduced();
    test_vram_kv_floor_and_reserve_floor();
    test_vram_reject_explicit_kv();
    test_vram_reject_fixed_exceeded();
    test_vram_unknown_capacity();
    test_vram_wddm_and_band_boundaries();
    test_vram_kv_min_never_exceeds_request();
    test_ram_healthy_c8_1m_all_pinned();
    test_ram_later_host_caps_host_kv();
    test_ram_arena_spill_and_pin_refused();
    test_ram_explicit_host_kv_over_ceiling();
    test_ram_auto_budget_defaults_to_ceiling();
    test_ram_qsa_window_shrinks_before_host_kv();
    test_ram_qsa_window_never_shrinks_below_floor();
    test_ram_unmeasured_keeps_asks();
    test_ram_fixed_exceeded();
    test_ssd_headroom_and_shared_quota();
    test_ssd_auto_caps_to_free();
    test_ssd_explicit_not_rewritten();
    test_ssd_explicit_priority();
    test_ssd_unknown_volume();
    test_master_plan_and_reasons();
    test_vram_admission_thresholds();
    test_tree16_scratch_request_sizes();
    test_tree16_headroom_decision_branches();
    test_tree16_headroom_solver_band();
    test_tree16_geometry_from_pack();
    test_tier_policy_process_event_counters();
    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
