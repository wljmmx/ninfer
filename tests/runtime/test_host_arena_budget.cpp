// V10-75: the host expert tier's ask, without a Device.
//
// allocate_host_arena() has to turn a candidate size plus a commit budget into the bytes it asks
// cudaHostAlloc for. The three answers are not interchangeable, and only one of them used to be
// wrong: a measured ZERO budget was read as "no clamp" and the full candidate was asked for anyway.
// That branch cannot be reached on a healthy box (it needs the page file to be empty), so it is
// pinned here instead: the decision is pure, and this test is its whole contract.

#include "runtime/engine/host_arena_budget.h"
#include "runtime/engine/context_cache/retained_quota.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace {

using ninfer::runtime::host_arena_ask;

constexpr std::uint64_t kMib = 1024ULL * 1024ULL;
constexpr std::uint64_t kGib = 1024ULL * kMib;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

// The tier asks 14550 MiB and the box has 21000 MiB of headroom: nothing to clamp.
void test_a_budget_above_the_ask_leaves_it_alone() {
    check(host_arena_ask(14550 * kMib, 21000 * kMib, false) == 14550 * kMib,
          "a budget above the ask does not move it");
}

// The tier asks more than the page file can back: the budget is the answer, so the tier is sized
// from what was granted rather than from what was wanted.
void test_a_budget_below_the_ask_clamps() {
    check(host_arena_ask(14550 * kMib, 3684 * kMib, false) == 3684 * kMib,
          "a budget below the ask is the ask");
    check(host_arena_ask(14550 * kMib, 1, false) == 1, "a one-byte budget is still a budget");
}

// The branch V10-75 changed: a measured zero budget asks for NOTHING, so allocate_host_arena()
// refuses with its own message instead of attempting a block the commit budget says cannot exist.
void test_a_measured_zero_budget_asks_for_nothing() {
    check(host_arena_ask(14550 * kMib, 0, false) == 0, "a measured zero budget asks for nothing");
    check(host_arena_ask(1, 0, false) == 0, "a measured zero budget asks for nothing at any size");
}

// ... and "the box cannot be measured" is NOT that answer: a platform without the query keeps its
// whole ask, because reading nothing must not be read as zero.
void test_an_unknown_budget_keeps_the_ask() {
    check(host_arena_ask(14550 * kMib, std::nullopt, false) == 14550 * kMib,
          "an unmeasurable budget leaves the ask as named");
}

// The explicit override (NINFER_EXPERT_HOST_ARENA_MB) is asked for as named at every budget,
// including zero: an experiment must not silently run at a different size, and a refusal there is
// the caller's error rather than the engine's.
void test_an_exact_ask_is_never_clamped() {
    check(host_arena_ask(14550 * kMib, 3684 * kMib, true) == 14550 * kMib,
          "an exact ask ignores a smaller budget");
    check(host_arena_ask(14550 * kMib, 0, true) == 14550 * kMib,
          "an exact ask ignores a zero budget");
    check(host_arena_ask(14550 * kMib, std::nullopt, true) == 14550 * kMib,
          "an exact ask ignores an unknown budget");
}

// The property the whole clamp exists for: the answer never exceeds the candidate, whatever the
// budget says, so a caller cannot be handed a tier larger than the one it sized its ledger for.
void test_the_answer_never_exceeds_the_candidate() {
    for (std::uint64_t budget = 0; budget <= 24 * kGib; budget += 512 * kMib) {
        const std::uint64_t ask = host_arena_ask(16 * kGib, budget, false);
        check(ask <= 16 * kGib, "the clamped ask never exceeds the candidate");
        check(ask == (budget < 16 * kGib ? budget : 16 * kGib), "the clamp is the minimum");
    }
}

// ---------------------------------------------------------------------------------------------------
// The startup memory guard (2026-12-08). The pin the host tier asks for is the largest allocation the
// process makes; asking for it against a machine that cannot back it is the deadlock that has
// hard-cycled this box twice. These tests pin the arithmetic that decides whether the attempt happens
// at all: it never invents memory, it never turns an unreadable snapshot into a refusal, and a
// measured zero allows nothing.
using ninfer::runtime::HostMemoryFacts;
using ninfer::runtime::host_pin_admitted;
using ninfer::runtime::host_pin_allowance;
using ninfer::runtime::host_pin_budget_derived;
using ninfer::runtime::host_pin_guarded;
using ninfer::runtime::host_pin_measurable;
using ninfer::runtime::kHostGuardCommitReserve;
using ninfer::runtime::kHostGuardPhysicalReserve;

void test_a_healthy_snapshot_admits_a_29_gib_pin() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes      = 50 * kGib;
    facts.commit_headroom_bytes = std::uint64_t{199} * kGib;
    check(host_pin_measurable(facts), "a measured snapshot is measurable");
    check(host_pin_allowance(facts) == 38 * kGib, "allowance is the physical reserve");
    check(host_pin_admitted(29 * kGib, facts), "a healthy box takes a 29 GiB pin");
    check(!host_pin_admitted(40 * kGib, facts), "a pin past the allowance is refused");
}

void test_a_low_free_ram_snapshot_allows_nothing() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes      = 11 * kGib; // measured on the box at the second wedge
    facts.commit_headroom_bytes = std::uint64_t{90} * kGib;
    check(host_pin_allowance(facts) == 0, "free RAM under the reserve allows no pin");
    check(host_pin_guarded(29 * kGib, facts) == 0, "the guarded ask is the allowance");
    check(!host_pin_admitted(1, facts), "a zero allowance refuses every pin");
}

void test_a_low_commit_snapshot_clamps_the_pin() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes      = 50 * kGib;
    facts.commit_headroom_bytes = std::uint64_t{6} * kGib; // the page file is nearly full
    check(host_pin_allowance(facts) == 2 * kGib, "commit headroom past its reserve governs");
    check(host_pin_guarded(29 * kGib, facts) == 2 * kGib, "the guard never asks past commit");
    check(!host_pin_admitted(3 * kGib, facts), "a pin past commit is refused");
}

void test_the_reserves_are_exact_boundaries() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes = kHostGuardPhysicalReserve;
    check(host_pin_allowance(facts) == 0, "exactly the physical reserve allows nothing");
    facts.phys_avail_bytes = kHostGuardPhysicalReserve + 1;
    check(host_pin_allowance(facts) == 1, "one byte past the reserve is one byte");
    facts.phys_avail_bytes      = 50 * kGib;
    facts.commit_headroom_bytes = kHostGuardCommitReserve;
    check(host_pin_allowance(facts) == 0, "exactly the commit reserve allows nothing");
}

void test_an_unreadable_snapshot_keeps_the_ask() {
    HostMemoryFacts facts; // neither measurement
    check(!host_pin_measurable(facts), "no measurement is not measurable");
    check(host_pin_allowance(facts) == std::numeric_limits<std::uint64_t>::max(),
          "no measurement invents no limit");
    check(host_pin_admitted(29 * kGib, facts), "the full ask stands when the box cannot be read");
    check(host_pin_guarded(29 * kGib, facts) == 29 * kGib, "the guarded ask is the ask");
}

void test_an_unreadable_commit_still_uses_physical_ram() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes = 20 * kGib; // commit accounting missing
    check(host_pin_allowance(facts) == 8 * kGib, "physical RAM alone still bounds the ask");
    check(host_pin_admitted(8 * kGib, facts), "the boundary is admitted");
    check(!host_pin_admitted(9 * kGib, facts), "past it is refused");
}

void test_the_guard_never_grows_the_ask() {
    HostMemoryFacts facts;
    facts.phys_avail_bytes      = 50 * kGib;
    facts.commit_headroom_bytes = std::uint64_t{199} * kGib;
    for (std::uint64_t ask = 0; ask <= 40 * kGib; ask += kGib) {
        check(host_pin_guarded(ask, facts) <= ask, "the guard never exceeds the ask");
        check(host_pin_guarded(ask, facts) == std::min(ask, host_pin_allowance(facts)),
              "the guarded value is the minimum of ask and allowance");
    }
}

// Round 20: the mapped-alias lock budget is model-derived (the model's host complement ask)
// and clipped only by the measured guard allowance. A model whose complement is 31017 MiB must
// get its full ask on a box that can back it (the old 29 GiB cap cut it to 29696 MiB and
// disabled the static seat plan); a tight box clips to the allowance; an unreadable box keeps
// the model ask. The budget never exceeds the model ask and never exceeds the allowance.
void test_model_derived_pin_budget() {
    const std::uint64_t mtp_ask = 31017 * kMib; // Flash-Next MTP k7 bf16 host complement
    const std::uint64_t c8_ask  = 30895 * kMib; // Flash-Next C8 fp8 host complement
    HostMemoryFacts healthy;
    healthy.phys_avail_bytes      = 50 * kGib;
    healthy.commit_headroom_bytes = std::uint64_t{199} * kGib; // allowance 38 GiB
    check(host_pin_budget_derived(mtp_ask, true, host_pin_allowance(healthy)) == mtp_ask,
          "round 20: a 31017 MiB model gets its full ask when the guard allows it");
    check(host_pin_budget_derived(c8_ask, true, host_pin_allowance(healthy)) == c8_ask,
          "round 20: the model ask, not the old 29 GiB cap, is the budget");
    check(host_pin_budget_derived(mtp_ask, true, host_pin_allowance(healthy)) > (29ull << 30),
          "round 20: the old fixed 29 GiB cap is gone");
    HostMemoryFacts tight;
    tight.phys_avail_bytes      = 42816 * kMib;
    tight.commit_headroom_bytes = 58949 * kMib; // allowance 30528 MiB
    const std::uint64_t allowance = host_pin_allowance(tight);
    check(host_pin_budget_derived(mtp_ask, true, allowance) == allowance,
          "round 20: a tight box clips the budget to the guard allowance");
    check(host_pin_budget_derived(mtp_ask, true, allowance) <= allowance,
          "round 20: the derived budget never exceeds the guard allowance");
    check(host_pin_budget_derived(8 * kGib, true, allowance) == 8 * kGib,
          "round 20: a small model keeps its smaller ask, not the allowance");
    HostMemoryFacts unreadable;
    check(host_pin_budget_derived(mtp_ask, host_pin_measurable(unreadable),
                                  host_pin_allowance(unreadable)) == mtp_ask,
          "round 20: an unreadable snapshot keeps the model ask");
    for (std::uint64_t ask = 0; ask <= 40 * kGib; ask += kGib) {
        const std::uint64_t derived = host_pin_budget_derived(ask, true, allowance);
        check(derived <= ask, "round 20: the derived budget never exceeds the model ask");
        check(derived == std::min(ask, allowance),
              "round 20: the derived budget is min(model ask, allowance)");
    }
}

// ---------------------------------------------------------------------------------------------------
// WDDM shared-segment pin cap / automatic Windows pin ceiling (Strata 67c2a95ce + e24c03943 Q4-06):
// the measured segment leaves budget - usage - reserve; an unreadable segment on a <96 GB PC falls
// back to Strata's 29 GiB automatic pin default; a zero result locks nothing (the whole arena stays
// pageable host RAM). The prefix-vs-whole-block decision and the 2 GiB refusal backoff are pure too.
using ninfer::runtime::decide_host_pin;
using ninfer::runtime::host_kv_budget_ceiling;
using ninfer::runtime::host_kv_saturating_add;
using ninfer::runtime::HostKvBudgetFacts;
using ninfer::runtime::host_pin_prefix_target;
using ninfer::runtime::HostPinDecision;
using ninfer::runtime::kWddmAutoPinCapBytes;
using ninfer::runtime::kWddmAutoPinThresholdBytes;
using ninfer::runtime::kWddmPinRefusalReleaseBytes;
using ninfer::runtime::pin_slices_to_release_on_refusal;
using ninfer::runtime::wddm_auto_pin_cap;
using ninfer::runtime::WddmSharedSegmentFacts;

void test_wddm_auto_pin_cap_measured() {
    WddmSharedSegmentFacts facts;
    facts.measured     = true;
    facts.budget_bytes = 16 * kGib;
    facts.usage_bytes  = 1 * kGib;
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 32 * kGib) ==
              16 * kGib - 1 * kGib - 1536 * kMib,
          "measured: budget - usage - reserve is the automatic prefix allowance");
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 128 * kGib) ==
              16 * kGib - 1 * kGib - 1536 * kMib,
          "measured: the 29 GiB <96 GB default does not override a readable segment");
    facts.usage_bytes = facts.budget_bytes;
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 32 * kGib) == 0,
          "measured: usage at the budget leaves zero pin room");
    facts.usage_bytes = facts.budget_bytes + 1 * kGib;
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 32 * kGib) == 0,
          "measured: usage past the budget clamps to zero, never underflows");
    facts.usage_bytes = 1 * kGib;
    check(wddm_auto_pin_cap(facts, 16 * kGib, 32 * kGib) == 0,
          "measured: a reserve that eats the whole room leaves zero");
    check(wddm_auto_pin_cap(facts, 0, 32 * kGib) == 15 * kGib,
          "measured: a zero reserve leaves budget - usage");
}

void test_wddm_auto_pin_cap_unmeasured() {
    WddmSharedSegmentFacts facts; // measured == false
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 32 * kGib) == kWddmAutoPinCapBytes,
          "unmeasured on a 32 GiB PC: Strata's 29 GiB automatic pin default");
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 64 * kGib) == kWddmAutoPinCapBytes,
          "unmeasured on a 64 GiB PC: still under 96 GB RAM -> 29 GiB default");
    check(wddm_auto_pin_cap(facts, 1536 * kMib, kWddmAutoPinThresholdBytes) ==
              std::numeric_limits<std::uint64_t>::max(),
          "unmeasured at the 96 GB boundary: no cap");
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 128 * kGib) ==
              std::numeric_limits<std::uint64_t>::max(),
          "unmeasured on a >=96 GB PC: uncapped");
    check(wddm_auto_pin_cap(facts, 1536 * kMib, 0) ==
              std::numeric_limits<std::uint64_t>::max(),
          "unmeasured with no total-RAM fact: uncapped (unknown is not small)");
}

void test_host_pin_prefix_target() {
    check(host_pin_prefix_target(19000 * kMib, 30 * kGib, 28 * kGib) == 19000 * kMib,
          "within both allowances the prefix is the whole arena");
    check(host_pin_prefix_target(32 * kGib, 40 * kGib, 28 * kGib) == 28 * kGib,
          "the WDDM allowance caps a larger prefix");
    check(host_pin_prefix_target(32 * kGib, 20 * kGib, 40 * kGib) == 20 * kGib,
          "the RAM/commit guard caps a larger prefix");
    check(host_pin_prefix_target(32 * kGib, 20 * kGib, 16 * kGib) == 16 * kGib,
          "the smaller of guard and WDDM allowance wins");
    check(host_pin_prefix_target(32 * kGib, 0, 40 * kGib) == 0, "a zero guard locks nothing");
    check(host_pin_prefix_target(32 * kGib, 40 * kGib, 0) == 0,
          "a zero WDDM allowance locks nothing");
    check(host_pin_prefix_target(0, 40 * kGib, 40 * kGib) == 0, "an empty arena needs no pin");
}

void test_pin_slices_to_release_on_refusal() {
    check(kWddmPinRefusalReleaseBytes == 2 * kGib, "Q4-06 releases 2 GiB of headroom");
    check(pin_slices_to_release_on_refusal(std::span<const std::uint64_t>{}) == 0,
          "no registered slices releases none");
    const std::uint64_t slices[4] = {512 * kMib, 1 * kGib, 1 * kGib, 512 * kMib};
    check(pin_slices_to_release_on_refusal(slices) == 3,
          "default 2 GiB target releases trailing 512M + 1G + 1G = 2.5 GiB");
    check(pin_slices_to_release_on_refusal(slices, 1 * kGib) == 2,
          "1 GiB target releases the trailing 512M then the 1G slice");
    check(pin_slices_to_release_on_refusal(slices, 512 * kMib) == 1,
          "512 MiB target releases exactly the last slice");
    check(pin_slices_to_release_on_refusal(slices, 0) == 0, "a zero target releases none");
    const std::uint64_t exact[2] = {1 * kGib, 1 * kGib};
    check(pin_slices_to_release_on_refusal(exact, 2 * kGib) == 2,
          "exact 2 GiB boundary releases both 1 GiB slices");
    const std::uint64_t large[1] = {4 * kGib};
    check(pin_slices_to_release_on_refusal(large) == 1,
          "a single slice larger than the target is released whole");
}

void test_decide_host_pin_full_pin_and_prefix_paths() {
    constexpr std::uint64_t arena    = 19000 * kMib;
    constexpr std::uint64_t uncapped = std::numeric_limits<std::uint64_t>::max();
    // full-pin within both budgets keeps the whole-block arm (existing behaviour).
    HostPinDecision d = decide_host_pin(arena, true, false, 0, 40 * kGib, 29 * kGib, true, false);
    check(d.whole_block && d.pin_bytes == arena,
          "full_pin within WDDM/guard keeps the whole-block pin");
    // full-pin over the WDDM allowance becomes a pinned prefix of the same arena.
    d = decide_host_pin(arena, true, false, 0, 40 * kGib, 12 * kGib, true, false);
    check(!d.whole_block && d.pin_bytes == 12 * kGib,
          "full_pin over WDDM falls to a 12 GiB prefix");
    // full-pin over the RAM/commit guard only: the guard caps the prefix too.
    d = decide_host_pin(arena, true, false, 0, 10 * kGib, uncapped, true, false);
    check(!d.whole_block && d.pin_bytes == 10 * kGib,
          "full_pin over the guard falls to a prefix");
    // NINFER_WDDM_PIN_CAP=0 restores the pre-port whole-block decision, even past both budgets.
    d = decide_host_pin(arena, true, false, 0, 10 * kGib, 12 * kGib, false, false);
    check(d.whole_block && d.pin_bytes == arena,
          "WDDM_PIN_CAP=0 keeps the old whole-block arm");
    // plain prefix mode (no full_pin): capped by min(guard, WDDM) when enabled, whole arena if not.
    d = decide_host_pin(arena, false, false, 0, 40 * kGib, 12 * kGib, true, false);
    check(!d.whole_block && d.pin_bytes == 12 * kGib,
          "prefix mode is capped by the WDDM allowance");
    d = decide_host_pin(arena, false, false, 0, 40 * kGib, 12 * kGib, false, false);
    check(!d.whole_block && d.pin_bytes == arena,
          "prefix mode with the cap disabled asks for the arena");
    // explicit NINFER_HOST_PIN_GIB wins over the automatic cap (0 = lock nothing); full_pin ignores it.
    d = decide_host_pin(arena, false, true, 8 * kGib, 6 * kGib, 4 * kGib, true, false);
    check(!d.whole_block && d.pin_bytes == 8 * kGib,
          "explicit PIN_GIB wins over guard/WDDM caps");
    d = decide_host_pin(arena, false, true, 0, 40 * kGib, 12 * kGib, true, false);
    check(!d.whole_block && d.pin_bytes == 0, "explicit PIN_GIB=0 locks nothing");
    d = decide_host_pin(arena, false, true, 40 * kGib, 40 * kGib, 12 * kGib, true, false);
    check(d.pin_bytes == arena, "a named pin never exceeds the arena");
    d = decide_host_pin(arena, true, true, 8 * kGib, 40 * kGib, 12 * kGib, true, false);
    check(!d.whole_block && d.pin_bytes == 12 * kGib, "full_pin ignores NINFER_HOST_PIN_GIB");
    // mapped alias / freeze keep the whole-pin semantics: no automatic prefix cap.
    d = decide_host_pin(arena, false, false, 0, 10 * kGib, 12 * kGib, true, true);
    check(!d.whole_block && d.pin_bytes == arena,
          "mapped alias/freeze keeps the whole pinned prefix");
    d = decide_host_pin(arena, true, false, 0, 10 * kGib, 12 * kGib, true, true);
    check(d.whole_block && d.pin_bytes == arena,
          "mapped alias/freeze full_pin keeps whole-block");
    // WDDM allowance 0 => lock nothing even for full_pin (the arena stays host RAM).
    d = decide_host_pin(arena, true, false, 0, 40 * kGib, 0, true, false);
    check(!d.whole_block && d.pin_bytes == 0,
          "zero WDDM allowance skips pinning for full_pin too");
}

// ---------------------------------------------------------------------------------------------------
// Host KV budget ceiling (Strata e24c03943 Q4-74): OS reserve, Windows commit guard, WDDM shared
// ceiling, and the later_host_bytes unified expert-arena rule (fit branch / bounded 4-tier spill).
void test_host_kv_budget_ceiling_without_later_host() {
    HostKvBudgetFacts f;
    check(host_kv_budget_ceiling(f) == 0, "no available RAM -> zero host KV budget");
    f.avail_host_ram_bytes = 20 * kGib;
    f.total_phys_ram_bytes = 32 * kGib;
    check(host_kv_budget_ceiling(f) == 16 * kGib,
          "<=34 GiB box: 4 GiB OS reserve, no Windows caps");
    f.total_phys_ram_bytes = 64 * kGib;
    check(host_kv_budget_ceiling(f) == 14 * kGib, "64 GiB box: 6 GiB OS reserve");
    f.is_windows           = true;
    f.commit_avail_bytes   = 10 * kGib;
    // os_res 6 GiB; commit cap 4 GiB; WDDM fallback total/2 - 3 GiB = 29 GiB -> commit wins.
    check(host_kv_budget_ceiling(f) == 4 * kGib, "Windows commit guard caps below RAM");
    f.avail_host_ram_bytes       = 40 * kGib;
    f.commit_avail_bytes         = 100 * kGib;
    f.wddm_shared_budget_bytes   = 32 * kGib;
    f.wddm_shared_usage_bytes    = 4 * kGib;
    check(host_kv_budget_ceiling(f) == 25 * kGib, "WDDM shared ceiling: 32 - 4 - 3 = 25 GiB");
    f.wddm_shared_usage_bytes = 30 * kGib;
    check(host_kv_budget_ceiling(f) == 0,
          "WDDM usage above budget - headroom leaves zero");
    f.wddm_shared_budget_bytes = 0; // DXGI unknown
    f.wddm_shared_usage_bytes  = 0;
    // WDDM fallback half RAM - 3 GiB = 29 GiB; avail - 6 = 34 GiB; commit 94 -> 29 GiB.
    check(host_kv_budget_ceiling(f) == 29 * kGib,
          "DXGI unknown: half-RAM - 3 GiB fallback");
    f.total_phys_ram_bytes = 32 * kGib;
    f.avail_host_ram_bytes = 20 * kGib;
    f.commit_avail_bytes   = 100 * kGib;
    // os_res 4; avail - 4 = 16; WDDM fallback 16 - 3 = 13; commit 96 -> 13.
    check(host_kv_budget_ceiling(f) == 13 * kGib,
          "32 GiB Windows fallback WDDM is half - 3 GiB");
}

void test_host_kv_budget_ceiling_later_host_fit_and_spill() {
    HostKvBudgetFacts f;
    f.avail_host_ram_bytes = 40 * kGib;
    f.total_phys_ram_bytes = 64 * kGib; // os_res 6 GiB, fit reserve 2 GiB
    f.later_host_bytes     = 20 * kGib;
    check(host_kv_budget_ceiling(f) == 18 * kGib,
          "full experts fit: 40 - (20 + 2) = 18 GiB left for KV");
    f.os_reserve_bytes = 3 * kGib; // explicit reserve is used as the fit reserve too
    check(host_kv_budget_ceiling(f) == 17 * kGib,
          "explicit OS/fit reserve 3 GiB: 40 - 20 - 3 = 17 GiB");
    f.os_reserve_bytes = 0;
    // The 1 GiB tolerance boundary belongs to the fit branch (0 left, not the spill share).
    f.avail_host_ram_bytes = 19 * kGib;
    f.later_host_bytes     = 20 * kGib;
    check(host_kv_budget_ceiling(f) == 0,
          "avail + 1 GiB >= later_host: fit branch at the boundary leaves zero for KV");
    f.avail_host_ram_bytes = 19 * kGib - 1;
    {
        const std::uint64_t os_res = 6 * kGib; // total 64 GiB
        const std::uint64_t floor  = os_res + 2 * kGib;
        const std::uint64_t spill  = f.avail_host_ram_bytes - floor;
        const std::uint64_t share  = (f.avail_host_ram_bytes - os_res) * 2 / 5;
        check(host_kv_budget_ceiling(f) == std::min(spill, share),
              "one byte below the tolerance takes the bounded 40% spill share");
    }
    // A full arena larger than available RAM: 30 avail, 40 later, 32 GiB total (os_res 4).
    f.avail_host_ram_bytes = 30 * kGib;
    f.total_phys_ram_bytes = 32 * kGib;
    f.later_host_bytes     = 40 * kGib;
    check(host_kv_budget_ceiling(f) == (30 * kGib - 4 * kGib) * 2 / 5,
          "spill share is 40% of (avail - os_reserve) when tighter");
    f.avail_host_ram_bytes = 5 * kGib;
    check(host_kv_budget_ceiling(f) == 0, "avail under the OS reserve leaves zero");
    // WDDM/commit still cap below the later_host fit result.
    f.avail_host_ram_bytes = 40 * kGib;
    f.total_phys_ram_bytes = 64 * kGib;
    f.later_host_bytes     = 20 * kGib;
    f.is_windows           = true;
    f.commit_avail_bytes   = 100 * kGib;
    f.wddm_shared_budget_bytes = 32 * kGib;
    f.wddm_shared_usage_bytes  = 4 * kGib;
    // Strata 56cfb772b: the WDDM shared budget reserves the expert arena first:
    // 32 - 4 - 3 - 20 = 5 GiB, tighter than the 18 GiB later_host fit rule.
    check(host_kv_budget_ceiling(f) == 5 * kGib,
          "WDDM ceiling deducts later_host_bytes: 32 - 4 - 3 - 20 = 5 GiB");
    f.commit_avail_bytes = 10 * kGib; // commit cap 10 - 6 = 4 GiB
    check(host_kv_budget_ceiling(f) == 4 * kGib,
          "commit guard still caps the WDDM/later_host result");
    // DXGI unknown: WDDM fallback half RAM - 3 GiB - later_host = 32 - 3 - 20 = 9 GiB.
    f.commit_avail_bytes       = 100 * kGib;
    f.wddm_shared_budget_bytes = 0;
    f.wddm_shared_usage_bytes  = 0;
    check(host_kv_budget_ceiling(f) == 9 * kGib,
          "WDDM fallback also deducts later_host_bytes: 32 - 3 - 20 = 9 GiB");
    // An arena that leaves nothing inside the shared segment clamps to zero, never wraps.
    f.wddm_shared_budget_bytes = 32 * kGib;
    f.wddm_shared_usage_bytes  = 4 * kGib;
    f.later_host_bytes         = 40 * kGib;
    check(host_kv_budget_ceiling(f) == 0,
          "later_host_bytes above the WDDM budget leaves zero for pinned host KV");
    // Saturating add: a huge later_host_bytes never wraps the WDDM subtraction.
    f.later_host_bytes = std::numeric_limits<std::uint64_t>::max();
    check(host_kv_budget_ceiling(f) == 0, "WDDM later_host reservation saturates to zero");
    // Without the arena reservation the legacy WDDM formula is unchanged.
    f.later_host_bytes = 0;
    check(host_kv_budget_ceiling(f) == 25 * kGib,
          "later_host_bytes = 0 keeps WDDM 32 - 4 - 3 = 25 GiB");
}

void test_host_kv_budget_ceiling_saturates() {
    check(host_kv_saturating_add(1, 2) == 3, "saturating add behaves as add when it fits");
    check(host_kv_saturating_add(std::numeric_limits<std::uint64_t>::max(), 1) ==
              std::numeric_limits<std::uint64_t>::max(),
          "saturating add never wraps");
    HostKvBudgetFacts f;
    f.avail_host_ram_bytes = std::numeric_limits<std::uint64_t>::max();
    f.total_phys_ram_bytes = 64 * kGib;
    f.later_host_bytes     = std::numeric_limits<std::uint64_t>::max();
    // avail + 1 GiB saturates to max, so this is the fit branch; later + 2 GiB saturates to max;
    // avail > max is false -> zero, never a wrapped huge budget.
    check(host_kv_budget_ceiling(f) == 0, "saturating later_host/fit arithmetic never wraps");
}

// ---------------------------------------------------------------------------------------------------
// Low-priority WDDM policy helpers (Strata chunk-8: 177e1136f F21, 965ae966b #8817, 3c6f02830
// F14/F19). These pin the thresholds and opt-in env parsing; the GPU call sites are in
// model_instance.cpp (transient retry, F21) or documented for wiring outside task-24 (graph/restore).
using ninfer::runtime::kWddmGraphEvictFloorBytes;
using ninfer::runtime::kWddmOomShrinkFastAttempts;
using ninfer::runtime::kWddmOomShrinkMaxAttempts;
using ninfer::runtime::kWddmRestoreVramFloorBytes;
using ninfer::runtime::kWddmTransientLowVramBytes;
using ninfer::runtime::kWddmTransientRetryDelaysMs;
using ninfer::runtime::kWddmWinLongChunkDefault;
using ninfer::runtime::kWddmWinLongContextTokens;
using ninfer::runtime::wddm_expert_cache_regrow_target;
using ninfer::runtime::wddm_graph_needs_eviction;
using ninfer::runtime::wddm_oom_shrink_next;
using ninfer::runtime::wddm_restore_vram_ok;
using ninfer::runtime::wddm_transient_low_vram;
using ninfer::runtime::wddm_win_long_chunk_env_cap;
using ninfer::runtime::wddm_win_long_prefill_chunk;

void test_wddm_win_long_chunk_env_and_cap() {
    check(wddm_win_long_chunk_env_cap(nullptr) == 0, "unset NINFER_WIN_LONG_CHUNK disables the cap");
    check(wddm_win_long_chunk_env_cap("") == 0, "empty NINFER_WIN_LONG_CHUNK disables the cap");
    check(wddm_win_long_chunk_env_cap("0") == 0, "0 disables the cap");
    check(wddm_win_long_chunk_env_cap("1") == 0, "a token count below 512 is rejected");
    check(wddm_win_long_chunk_env_cap("511") == 0, "511 is below the minimum cap");
    check(wddm_win_long_chunk_env_cap("512") == 512, "512 is the smallest accepted cap");
    check(wddm_win_long_chunk_env_cap("2048") == 2048, "a numeric token cap is parsed");
    check(wddm_win_long_chunk_env_cap("auto") == kWddmWinLongChunkDefault,
          "auto selects Strata's 2048 default");
    check(wddm_win_long_chunk_env_cap("AUTO") == kWddmWinLongChunkDefault,
          "auto is case-insensitive");
    check(wddm_win_long_chunk_env_cap("2048x") == 0, "trailing garbage rejects the cap");
    check(wddm_win_long_chunk_env_cap("999999999999999999999") == 0, "overflow rejects the cap");

    check(wddm_win_long_prefill_chunk(4096, true, true, 262144, 2048) == 2048,
          "Windows >100K auto chunk 4096 is capped to 2048");
    check(wddm_win_long_prefill_chunk(4096, true, true, 262144, 0) == 4096,
          "the cap is opt-in: 0 keeps the measured chunk");
    check(wddm_win_long_prefill_chunk(4096, false, true, 262144, 2048) == 4096,
          "non-Windows keeps the chunk");
    check(wddm_win_long_prefill_chunk(4096, true, false, 262144, 2048) == 4096,
          "non-Generation purposes keep the chunk");
    check(wddm_win_long_prefill_chunk(4096, true, true, kWddmWinLongContextTokens, 2048) == 4096,
          "exactly 100K context is not capped");
    check(wddm_win_long_prefill_chunk(4096, true, true, kWddmWinLongContextTokens + 1, 2048) ==
              2048,
          "one token past 100K enables the cap");
    check(wddm_win_long_prefill_chunk(1024, true, true, 262144, 2048) == 1024,
          "the cap never grows a smaller chunk");
    check(wddm_win_long_prefill_chunk(2048, true, true, 262144, 2048) == 2048,
          "a chunk already at the cap is unchanged");
}

void test_wddm_transient_low_vram_and_retry_schedule() {
    check(wddm_transient_low_vram(0), "a zero free-VRAM reading is transient-low");
    check(wddm_transient_low_vram(kWddmTransientLowVramBytes - 1),
          "one byte below 16 MiB is transient-low");
    check(!wddm_transient_low_vram(kWddmTransientLowVramBytes),
          "exactly 16 MiB is not transient-low");
    check(!wddm_transient_low_vram(1024 * kMib), "a healthy reading is not transient-low");
    check(kWddmTransientRetryDelaysMs[0] == 50 && kWddmTransientRetryDelaysMs[1] == 100 &&
              kWddmTransientRetryDelaysMs[2] == 200,
          "F19 retry backoff is 50/100/200 ms");
}

void test_wddm_oom_shrink_and_regrow_arithmetic() {
    check(kWddmOomShrinkFastAttempts == 16 && kWddmOomShrinkMaxAttempts == 32,
          "F14 retry budget is 16 fast then 16 quarter steps");
    const std::uint64_t cache = 16 * kGib;
    check(wddm_oom_shrink_next(cache, 0) == 15 * kGib, "attempt 0 shrinks 15/16");
    check(wddm_oom_shrink_next(cache, 15) == 15 * kGib, "attempt 15 is still 15/16");
    check(wddm_oom_shrink_next(cache, 16) == 12 * kGib, "attempt 16 switches to 3/4");
    check(wddm_oom_shrink_next(cache, 31) == 12 * kGib, "attempt 31 is still 3/4");
    check(wddm_oom_shrink_next(cache, 32) == 0, "attempt 32 exhausts the retry budget");
    check(wddm_oom_shrink_next(1000, 0) == 937, "15/16 floors exactly like current*15/16");
    check(wddm_oom_shrink_next(1000, 16) == 750, "3/4 floors exactly like current*3/4");

    const std::uint64_t want    = 10 * kGib;
    const std::uint64_t current = 8 * kGib;
    const std::uint64_t original = 20 * kGib;
    check(wddm_expert_cache_regrow_target(want + (512 * kMib), want, current, original) == current,
          "regrow requires strictly more than 512 MiB free above want");
    check(wddm_expert_cache_regrow_target(want + (512 * kMib) + 1, want, current, original) ==
              current + (384 * kMib) + 1,
          "rebound regrows by free - want - 128 MiB");
    check(wddm_expert_cache_regrow_target(100 * kGib, want, current, original) == original,
          "regrow never exceeds the original cache bytes");
    check(wddm_expert_cache_regrow_target(100 * kGib, want, current, current + (100 * kMib)) ==
              current,
          "a gain below 256 MiB is not worth a regrow");
    check(wddm_expert_cache_regrow_target(100 * kGib, want, original, original) == original,
          "an unshrunk cache never regrows");
}

void test_wddm_graph_and_restore_headroom() {
    check(kWddmGraphEvictFloorBytes == 192 * kMib, "#8817 graph floor is 192 MiB");
    check(kWddmRestoreVramFloorBytes == 256 * kMib, "#8817 restore floor is 256 MiB");
    check(wddm_graph_needs_eviction(0, true), "Windows zero free VRAM needs graph eviction");
    check(wddm_graph_needs_eviction(kWddmGraphEvictFloorBytes - 1, true),
          "one byte below 192 MiB needs graph eviction");
    check(!wddm_graph_needs_eviction(kWddmGraphEvictFloorBytes, true),
          "exactly 192 MiB is enough for graph instantiate");
    check(!wddm_graph_needs_eviction(0, false), "non-Windows never applies the WDDM graph floor");
    check(!wddm_restore_vram_ok(0, true), "Windows zero free VRAM rejects restore");
    check(!wddm_restore_vram_ok(kWddmRestoreVramFloorBytes - 1, true),
          "one byte below 256 MiB rejects restore");
    check(wddm_restore_vram_ok(kWddmRestoreVramFloorBytes, true),
          "exactly 256 MiB allows restore");
    check(wddm_restore_vram_ok(0, false), "non-Windows never applies the WDDM restore floor");
}

void test_wddm_graph_admission_hook_scope() {
    using ninfer::runtime::WddmGraphAdmissionScope;
    using ninfer::runtime::wddm_graph_admission_context;
    using ninfer::runtime::wddm_graph_admission_gate;
    const auto gate = [](void*, std::uint64_t) { return true; };
    check(wddm_graph_admission_gate == nullptr, "graph admission hook starts null");
    check(wddm_graph_admission_context == nullptr, "graph admission context starts null");
    {
        WddmGraphAdmissionScope scope(gate, reinterpret_cast<void*>(std::uintptr_t{0x1234}));
        check(wddm_graph_admission_gate == gate, "scope installs the admission gate");
        check(wddm_graph_admission_context == reinterpret_cast<void*>(std::uintptr_t{0x1234}),
              "scope installs the admission context");
        {
            WddmGraphAdmissionScope inner(nullptr, nullptr);
            check(wddm_graph_admission_gate == nullptr, "inner scope overrides the outer gate");
        }
        check(wddm_graph_admission_gate == gate, "nested scope restores the outer hook");
    }
    check(wddm_graph_admission_gate == nullptr && wddm_graph_admission_context == nullptr,
          "scope destructor restores the previous hook");
}

// task-94 (round 17): derived host-context budget leaves an explicit host-RAM margin beside the
// pinned host expert arena.
void test_host_context_budget_derived_ram_reserve() {
    using ninfer::runtime::host_context_budget_derived_bytes;
    const std::uint64_t free_host = 48577 * kMib;
    const std::uint64_t arena     = 19000 * kMib;
    const std::uint64_t reserve   = 8192 * kMib;
    check(host_context_budget_derived_bytes(free_host, arena, reserve) == 21385 * kMib,
          "task-94: 48577 MiB free - 19000 arena - 8192 reserve caps the derived budget at 21385 MiB");
    check(host_context_budget_derived_bytes(free_host, arena, 0) == free_host / 2,
          "task-94: reserve 0 restores the legacy half-of-free 24288 MiB budget");
    check(host_context_budget_derived_bytes(free_host, 0, reserve) == free_host / 2,
          "task-94: without a named arena the half-of-free cap still wins when not binding");
    check(host_context_budget_derived_bytes(60000 * kMib, arena, reserve) == 30000 * kMib,
          "task-94: the half-of-free cap still bounds a large box");
    check(host_context_budget_derived_bytes(30000 * kMib, arena, reserve) == 4096 * kMib,
          "task-94: the 4 GiB default KV floor is preserved when the remainder is smaller");
    check(host_context_budget_derived_bytes(0, arena, reserve) == 0,
          "task-94: an unmeasured free-RAM reading returns 0 (no derived budget)");
    check(host_context_budget_derived_bytes(free_host, arena, reserve, 0) == 21385 * kMib,
          "task-94: the reserve cap is independent of the floor when the floor is not binding");
}

// task-95: retained-cache quota policy (LRU, newest protection, protected entries, single
// oversized newest entry, budget 0 legacy).
void test_retained_cache_quota_lru() {
    using ninfer::runtime::context_cache::plan_retained_quota;
    using ninfer::runtime::context_cache::RetainedQuotaEntry;
    const auto run = [&](std::vector<RetainedQuotaEntry> entries, std::uint64_t budget,
                         std::uint64_t newest) { return plan_retained_quota(entries, budget, newest); };
    {
        const std::vector<RetainedQuotaEntry> e{{0, 300, 100, 1, true}, {1, 300, 200, 2, true},
                                                {2, 300, 300, 3, true}};
        const auto p = run(e, 500, 2);
        check(p.evict_ids.size() == 2 && p.evict_ids[0] == 0 && p.evict_ids[1] == 1 &&
                  p.remaining_bytes == 300 && !p.newest_over_budget,
              "task-95: LRU evicts oldest A,B until <=budget and keeps newest C");
        check(p.total_bytes == 900, "task-95: total retained bytes reported");
    }
    {
        const std::vector<RetainedQuotaEntry> e{{0, 300, 10, 1, false}, // protected old entry
                                                {1, 200, 50, 2, true}, {2, 200, 300, 3, true}};
        const auto p = run(e, 500, 2);
        check(p.evict_ids.size() == 1 && p.evict_ids[0] == 1 && p.remaining_bytes == 500,
              "task-95: protected old entry is never evicted; evictable B is taken instead");
    }
    {
        const std::vector<RetainedQuotaEntry> e{{0, 100, 10, 1, true}, {1, 600, 20, 2, true}};
        const auto p = run(e, 500, 1);
        check(p.evict_ids.size() == 2 && p.evict_ids[0] == 0 && p.evict_ids[1] == 1 &&
                  p.remaining_bytes == 0 && p.newest_over_budget,
              "task-95: a single newest entry larger than the whole budget is also dropped");
    }
    {
        const std::vector<RetainedQuotaEntry> e{{0, 400, 10, 1, false}, {1, 400, 20, 2, true}};
        const auto p = run(e, 500, 1);
        check(p.evict_ids.empty() && p.remaining_bytes == 800 && !p.newest_over_budget,
              "task-95: protected old entry + in-budget newest stays over budget, not evicted");
    }
    {
        const std::vector<RetainedQuotaEntry> e{{0, 300, 200, 2, true}, {1, 300, 200, 1, true},
                                                {2, 300, 300, 3, true}};
        const auto p = run(e, 300, 2);
        check(p.evict_ids.size() == 2 && p.evict_ids[0] == 1 && p.evict_ids[1] == 0 &&
                  p.remaining_bytes == 300,
              "task-95: equal last_touch uses ordinal as the LRU tie-break");
    }
    {
        const std::vector<RetainedQuotaEntry> e{{0, 300, 10, 1, true}, {1, 300, 20, 2, true}};
        const auto p = run(e, 0, 1);
        check(p.evict_ids.empty() && p.remaining_bytes == 600,
              "task-95: budget 0 disables the quota (legacy unlimited retention)");
        const auto under = run(e, 1024, 1);
        check(under.evict_ids.empty() && under.remaining_bytes == 600,
              "task-95: under-budget retained entries are untouched");
    }
}

} // namespace

int main() {
    test_a_budget_above_the_ask_leaves_it_alone();
    test_a_budget_below_the_ask_clamps();
    test_a_measured_zero_budget_asks_for_nothing();
    test_an_unknown_budget_keeps_the_ask();
    test_an_exact_ask_is_never_clamped();
    test_the_answer_never_exceeds_the_candidate();
    test_a_healthy_snapshot_admits_a_29_gib_pin();
    test_a_low_free_ram_snapshot_allows_nothing();
    test_a_low_commit_snapshot_clamps_the_pin();
    test_the_reserves_are_exact_boundaries();
    test_an_unreadable_snapshot_keeps_the_ask();
    test_an_unreadable_commit_still_uses_physical_ram();
    test_the_guard_never_grows_the_ask();
    test_model_derived_pin_budget();
    test_wddm_auto_pin_cap_measured();
    test_wddm_auto_pin_cap_unmeasured();
    test_host_pin_prefix_target();
    test_pin_slices_to_release_on_refusal();
    test_decide_host_pin_full_pin_and_prefix_paths();
    test_host_kv_budget_ceiling_without_later_host();
    test_host_kv_budget_ceiling_later_host_fit_and_spill();
    test_host_kv_budget_ceiling_saturates();
    test_wddm_win_long_chunk_env_and_cap();
    test_wddm_transient_low_vram_and_retry_schedule();
    test_wddm_oom_shrink_and_regrow_arithmetic();
    test_wddm_graph_and_restore_headroom();
    test_wddm_graph_admission_hook_scope();
    test_host_context_budget_derived_ram_reserve();
    test_retained_cache_quota_lru();
    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
