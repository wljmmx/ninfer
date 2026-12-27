// task-52: host checks for the dynamic P0-7 decode-turn quota used beside a long single-lane
// prefill. Pure host arithmetic from expert_path_control.h; no device/model/worker.
//
// Context: Auto's calibrated decode_turns_per_prefill=3 was measured on short (1024-token)
// prefill turns. A long-context QSA host-tier 4096-token turn can take 2.5-5 s, so 3 decode
// rounds per turn still left the decode lane at 1-5 tok/s (live 106k prefill at ~819 tok/s,
// WDDM not yet active). The rule keeps the mode's base quota for short and merged turns and
// raises it only for long single-lane turns so measured decode time may use at most
// `time_share` of the prefill turn wall time; the measured decode-round wall converts time to
// turns. Auto is capped, Performance keeps its higher base, Stable (base=1) is never changed.

#include "models/common/text_arch/execution/expert_path_control.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace execution = ninfer::models::text_arch::execution;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void check_eq(std::uint32_t actual, std::uint32_t expected, const char* what) {
    if (actual == expected) { return; }
    std::fprintf(stderr, "FAIL: %s (got %u, want %u)\n", what, actual, expected);
    ++failures;
}

constexpr std::uint32_t kAutoBase = 3;
constexpr std::uint32_t kPerfBase = 8;
constexpr std::uint32_t kStableBase = 1;

} // namespace

int main() {
    using execution::effective_decode_turns_per_prefill;

    // Short single-lane prefill (P0-7 1024-token calibration, ~0.5 s turn): the base quota stays.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 0.50, 0.05, true), kAutoBase,
             "short single-lane prefill keeps Auto=3 (P0-7 calibration preserved)");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 1.00, 0.05, true), kAutoBase,
             "a turn at the long-turn threshold keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 0.99, 0.01, true), kAutoBase,
             "a sub-threshold turn never scales past base");

    // Live-like long prefill (106k prompt, 4096-token turn ~4.2 s, decode round ~0.4 s):
    // share 0.5 wants 4.2*0.5/0.4=5.25 -> 6 turns (Auto 3 -> 6), still capped below 32.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true), 6,
             "4.2 s single-lane turn vs 0.4 s decode round raises Auto 3 -> 6");
    // With a faster decode round the same time share needs more turns (time -> count).
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.2, true), 11,
             "same prefill, faster decode round -> 11 turns (same time share)");
    // Slower decode rounds need fewer turns.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.8, true), 3,
             "ceil(4.2*0.5/0.8)=3 stays at Auto base");
    // Recovery: prefill turns back under 1 s -> back to base.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 0.4, 0.4, true), kAutoBase,
             "recovered short prefill falls back to Auto=3");

    // Time-share override semantics.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true, 0.25), kAutoBase,
             "share 0.25 on a 4.2 s turn wants 2.6 -> base (no change)");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true, 1.0), 11,
             "share 1.0 on a 4.2 s turn wants 10.5 -> 11");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true, 0.0), kAutoBase,
             "share 0 disables the dynamic quota");

    // Cap: an extreme prefill turn cannot grow the quota without bound.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 100.0, 0.1, true), 32,
             "an extreme turn is capped at 32 decode turns");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 10.0, 0.4, true), 13,
             "10 s turn vs 0.4 s decode round -> 13 turns");

    // Only single-lane turns are eligible. Merged turns (C8/C4 merge, fairness) keep base.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, false), kAutoBase,
             "merged prefill turns keep the mode base quota (no C8/C4 merge change)");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 100.0, 0.01, false), kAutoBase,
             "an extreme merged turn still keeps base");

    // Stable's strict one-turn alternation is never changed; Performance raises only when its
    // base 8 is below the long-turn time-share target.
    check_eq(effective_decode_turns_per_prefill(kStableBase, 100.0, 0.01, true), kStableBase,
             "Stable base=1 strict alternation is never raised");
    check_eq(effective_decode_turns_per_prefill(kPerfBase, 4.2, 0.4, true), kPerfBase,
             "Performance 4.2 s/0.4 s target 6 < base 8 -> base 8 preserved");
    check_eq(effective_decode_turns_per_prefill(kPerfBase, 10.0, 0.4, true), 13,
             "Performance raises 8 -> 13 when the long turn target exceeds 8");
    check_eq(effective_decode_turns_per_prefill(kPerfBase, 100.0, 0.1, true), 32,
             "Performance also respects the 32-turn cap");

    // Unknown/bad timings keep base; the engine uses 0 until it has measured both arms.
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 0.0, 0.4, true), kAutoBase,
             "unmeasured prefill turn keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.0, true), kAutoBase,
             "unmeasured decode round keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, -0.4, true), kAutoBase,
             "negative decode round keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true, -0.5), kAutoBase,
             "negative share keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2, 0.4, true,
                                                std::numeric_limits<double>::quiet_NaN()),
             kAutoBase, "NaN share keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase,
                                                std::numeric_limits<double>::quiet_NaN(), 0.4,
                                                true),
             kAutoBase, "NaN prefill turn keeps base");
    check_eq(effective_decode_turns_per_prefill(kAutoBase, 4.2,
                                                std::numeric_limits<double>::infinity(), true),
             kAutoBase, "infinite decode round keeps base");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill decode quota: dynamic long single-lane turns OK\n");
    return 0;
}
