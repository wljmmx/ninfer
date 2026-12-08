// V10-75: the host expert tier's ask, without a Device.
//
// allocate_host_arena() has to turn a candidate size plus a commit budget into the bytes it asks
// cudaHostAlloc for. The three answers are not interchangeable, and only one of them used to be
// wrong: a measured ZERO budget was read as "no clamp" and the full candidate was asked for anyway.
// That branch cannot be reached on a healthy box (it needs the page file to be empty), so it is
// pinned here instead: the decision is pure, and this test is its whole contract.

#include "runtime/engine/host_arena_budget.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>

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
    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
