// task-47: host checks for the measured prefill-merge throughput gate.
//
// The gate compares realized throughput (tokens / wall second) of committed merged passes with
// committed single-lane prefill passes. The model fit (prefill_batch_fit) remains the first gate;
// these checks drive the PolicyController state machine directly with deterministic samples and
// a fake clock. No device, model or worker is needed.
//
// Covered:
//   * no measurements -> model-fit behaviour is unchanged (fit, bootstrap, fit refusal);
//   * C4 2x1024 slow case (merged ~1.23k vs separate ~1.63k tokens/s) blocks after 2 merged
//     samples against the single-lane baseline (>= 1 separate sample); one merged sample is not
//     enough, and samples below 256 tokens are ignored;
//   * 90%..95% hysteresis band: active stays active, blocked probe stays blocked;
//   * C8 fast merge (merged > separate) keeps merge allowed by default;
//   * blocked merge opens a timed probe after 10 s, then backs off 20/40/80/120 s on failures;
//   * a probe with merged >= 95% of separate resumes; a changed merged shape (C4 -> C8) opens a
//     probe immediately instead of waiting for the interval;
//   * invalid samples are ignored; operator/test disable leaves the model fit in charge.

#include "models/common/text_arch/execution/expert_path_control.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace execution = ninfer::models::text_arch::execution;

namespace {

using execution::PolicyController;
using execution::PrefillMergeThroughput;
using Clock = std::chrono::steady_clock;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

Clock::time_point fake_now = Clock::time_point{} + std::chrono::seconds(1000);

Clock::time_point fake_clock() { return fake_now; }

// Throughput ratio: 8192-token samples give a token-weighted EWMA alpha of 0.5, so two equal
// samples settle exactly on the sample value and the arithmetic stays readable.
constexpr std::uint32_t kTokens = 8192;

void feed_tps(PolicyController& c, double merged_tps, double separate_tps, int count = 1) {
    for (int i = 0; i < count; ++i) {
        c.observe_prefill_separate_pass(kTokens, static_cast<double>(kTokens) / separate_tps);
        c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / merged_tps);
    }
}

void configure(PolicyController& c, std::uint32_t lanes = 2, std::uint32_t width = 1024,
               std::uint32_t queued = 2) {
    fake_now = Clock::time_point{} + std::chrono::seconds(1000);
    c.clock_now                = &fake_clock;
    c.mode                     = ninfer::ControllerMode::Auto;
    c.prefill_merged_ms        = -1.0;
    c.prefill_separate_ms      = -1.0;
    c.observe_prefill_waiting(0);
    // Model fit says one merged pass is cheaper (1600 ms < 2100 ms * 0.95).
    c.observe_prefill_fit(queued, 1600.0, 2100.0);
    c.observe_prefill_shape(lanes, width);
}

void block_c4_slow(PolicyController& c) {
    configure(c);
    feed_tps(c, 1200.0, 1600.0, 2);
    check(c.prefill_merge_throughput.blocked, "C4 slow merged samples block the merge");
    check(!c.want_prefill_merge(), "blocked C4 slow merge is refused by the controller");
}

void test_unmeasured_keeps_model_fit() {
    PolicyController c;
    configure(c);
    check(c.want_prefill_merge(), "no measurements: model fit still wants merge");
    check(!c.prefill_merge_throughput.blocked, "no measurements: gate is neutral");

    // Model fit says merge is not cheaper: the gate must not override that.
    c.observe_prefill_fit(2, 3000.0, 2100.0);
    check(!c.want_prefill_merge(), "model fit refusal is preserved without measurements");

    // Bootstrap state (2+ requests with prefill work, fewer than 2 priced lanes) is preserved.
    c.observe_prefill_fit(1, 0.0, 0.0);
    c.observe_prefill_waiting(1);
    check(c.want_prefill_merge(), "bootstrap want (queued 1 + waiting) is preserved");
    c.observe_prefill_waiting(0);
}

void test_c4_slow_blocks_after_two_samples() {
    PolicyController c;
    configure(c);
    feed_tps(c, 1200.0, 1600.0, 1);
    check(!c.prefill_merge_throughput.blocked, "one merged sample below 90% is not enough");
    check(c.want_prefill_merge(), "one merged sample does not block the merge");
    feed_tps(c, 1200.0, 1600.0, 1);
    const auto& state = c.prefill_merge_throughput;
    check(state.blocked, "two slow merged samples block the merge");
    check(state.blocks == 1, "one block transition counted");
    check(state.probe_failures == 0, "a fresh block starts the backoff at zero failures");
    check(state.probe_after == fake_now + std::chrono::seconds(10),
          "fresh block schedules the first probe 10 s out");
    check(std::fabs(state.merged_tps - 1200.0) < 0.5, "merged EWMA is the measured ~1.23k tok/s");
    check(std::fabs(state.separate_tps - 1600.0) < 0.5,
          "separate EWMA is the measured ~1.63k tok/s baseline");
    check(!c.want_prefill_merge(), "blocked merge is vetoed even though the fit says cheaper");

    // Samples arriving while the disabled switch is draining do not disturb the state.
    const double merged_before = state.merged_tps;
    feed_tps(c, 500.0, 1600.0, 3);
    check(state.blocked && state.merged_tps == merged_before,
          "merged samples while blocked (not probing) are ignored");
    check(!c.want_prefill_merge(), "still blocked before the probe interval");

    // A single single-lane sample is enough baseline evidence; two slow merged passes against it
    // block. (Requiring two separate samples would miss a burst whose only single-lane pass ran
    // before the merge turned on.)
    PolicyController one_baseline;
    configure(one_baseline);
    one_baseline.observe_prefill_separate_pass(kTokens, static_cast<double>(kTokens) / 1600.0);
    one_baseline.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 800.0);
    check(!one_baseline.prefill_merge_throughput.blocked,
          "one merged sample is not enough even with a one-sample baseline");
    one_baseline.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 800.0);
    check(one_baseline.prefill_merge_throughput.blocked,
          "two slow merged samples against a one-sample baseline block");
}

void test_hysteresis_band() {
    // Active and measured at 93% of baseline: the 90..95% band keeps the current (active) state.
    PolicyController c;
    configure(c);
    feed_tps(c, 0.93 * 1600.0, 1600.0, 2);
    check(!c.prefill_merge_throughput.blocked, "93% active merge stays active (hysteresis band)");
    check(c.want_prefill_merge(), "93% active merge is still allowed");

    // Blocked probe measured at 93%: needs >= 95% to resume, so the block stays.
    block_c4_slow(c);
    fake_now += std::chrono::seconds(10);
    check(c.want_prefill_merge(), "due probe opens and lets the fit try merge again");
    check(c.prefill_merge_throughput.probing, "probe state is active");
    feed_tps(c, 0.93 * 1600.0, 1600.0, 2);
    check(c.prefill_merge_throughput.blocked, "93% probe does not resume a blocked merge");
    check(!c.prefill_merge_throughput.probing, "failed probe closes");
    check(c.prefill_merge_throughput.probe_failures == 1, "failed probe increments backoff count");
    check(!c.want_prefill_merge(), "failed probe keeps merge blocked");
}

void test_probe_backoff_and_resume() {
    PolicyController c;
    block_c4_slow(c);
    const std::chrono::seconds expected_delay[] = {
        std::chrono::seconds(10),  std::chrono::seconds(20),  std::chrono::seconds(40),
        std::chrono::seconds(80),  std::chrono::seconds(120), std::chrono::seconds(120)};
    for (std::size_t i = 0; i < std::size(expected_delay); ++i) {
        check(!c.want_prefill_merge(), "blocked merge stays off between probes");
        fake_now += expected_delay[i] - std::chrono::seconds(1);
        check(!c.want_prefill_merge(), "merge stays off one second before the probe");
        fake_now += std::chrono::seconds(1);
        check(c.want_prefill_merge(), "timed probe becomes due and allows the fit to try merge");
        check(c.prefill_merge_throughput.probing, "timed probe state is active");
        check(c.prefill_merge_throughput.merged_tps < 0.0,
              "probe resets the merged EWMA for fresh samples");
        check(c.prefill_merge_throughput.merged_samples == 0,
              "probe resets the merged sample count");
        // Still slower than the separate baseline: the probe fails and the delay grows.
        c.observe_prefill_separate_pass(kTokens, static_cast<double>(kTokens) / 1600.0);
        c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 1200.0);
        check(c.prefill_merge_throughput.merged_samples == 1,
              "first probe merged sample is recorded");
        check(c.want_prefill_merge() && c.prefill_merge_throughput.probing &&
                  c.prefill_merge_throughput.merged_samples == 1,
              "repeated want calls during a probe do not reset the probe samples");
        c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 1200.0);
        check(c.prefill_merge_throughput.blocked, "still-slow probe stays blocked");
        check(c.prefill_merge_throughput.probe_failures == i + 1,
              "failed probe increments the failure count");
        const auto next_delay =
            i + 1 < std::size(expected_delay) ? expected_delay[i + 1] : std::chrono::seconds(120);
        check(c.prefill_merge_throughput.probe_after == fake_now + next_delay,
              "failed probe backs off 10/20/40/80/120 s (capped at 120 s)");
        check(!c.want_prefill_merge(), "merge remains off after a failed probe");
    }
    // Next due probe with a genuinely fast merge resumes it.
    fake_now = c.prefill_merge_throughput.probe_after;
    check(c.want_prefill_merge(), "next due probe opens");
    feed_tps(c, 2200.0, 1600.0, 2);
    check(!c.prefill_merge_throughput.blocked, "fast probe clears the block");
    check(!c.prefill_merge_throughput.probing, "resumed state leaves probe");
    check(c.prefill_merge_throughput.probe_failures == 0, "resume resets probe failures");
    check(c.prefill_merge_throughput.probe_successes == 1, "probe success counted");
    check(c.want_prefill_merge(), "resumed fast merge stays allowed");
}

void test_c8_fast_merge_keeps_default() {
    PolicyController c;
    configure(c, /*lanes=*/8, /*width=*/512, /*queued=*/8);
    feed_tps(c, 2200.0, 1600.0, 2);
    const auto& state = c.prefill_merge_throughput;
    check(!state.blocked, "C8 merge faster than separate is not blocked");
    check(state.merged_tps > state.separate_tps, "C8 merged EWMA is above the baseline");
    check(c.want_prefill_merge(), "C8 fast merge keeps the model-fit default (allowed)");
    feed_tps(c, 2000.0, 1600.0, 4);
    check(!c.prefill_merge_throughput.blocked, "continued fast C8 samples do not trip the gate");
    check(c.want_prefill_merge(), "C8 stays allowed");

    // Shape change from a blocked C4 2x1024 opens a probe immediately (not after 10 s), and a
    // fast C8 rectangle then clears the block: the C4 evidence does not veto C8.
    PolicyController blocked;
    block_c4_slow(blocked);
    fake_now += std::chrono::seconds(1);
    blocked.observe_prefill_shape(8, 512);
    check(blocked.want_prefill_merge(), "C4 block does not veto a changed C8 shape");
    check(blocked.prefill_merge_throughput.probing, "shape change opens a probe immediately");
    check(blocked.prefill_merge_throughput.probes == 1, "shape probe counted");
    feed_tps(blocked, 2200.0, 1600.0, 2);
    check(!blocked.prefill_merge_throughput.blocked, "fast C8 probe clears the C4 block");
    check(blocked.want_prefill_merge(), "fast C8 merge is allowed after shape probe");
}

void test_probe_respects_fit_refusal() {
    PolicyController c;
    block_c4_slow(c);
    fake_now += std::chrono::seconds(10);
    c.observe_prefill_fit(2, 3000.0, 2100.0); // model fit refuses
    check(!c.want_prefill_merge(), "due probe does not override a model-fit refusal");
    check(c.prefill_merge_throughput.probing, "due probe stays open while the fit refuses");
    c.observe_prefill_fit(2, 1600.0, 2100.0); // fit wants merge again
    check(c.want_prefill_merge(), "open probe allows merge when the fit wants it");
    feed_tps(c, 2200.0, 1600.0, 2);
    check(!c.prefill_merge_throughput.blocked, "probe completes and resumes merge");
}

void test_shape_probe_failure_respects_backoff() {
    PolicyController c;
    block_c4_slow(c); // blocked on 2x1024, first interval probe due in 10 s
    fake_now += std::chrono::seconds(1);
    c.observe_prefill_shape(8, 512);
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing,
          "changed shape opens a probe before the interval");
    c.observe_prefill_separate_pass(kTokens, static_cast<double>(kTokens) / 1600.0);
    c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 1200.0);
    c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 1200.0);
    check(c.prefill_merge_throughput.blocked && !c.prefill_merge_throughput.probing,
          "slow probe on the new shape re-blocks");
    check(c.prefill_merge_throughput.probe_failures == 1,
          "failed shape probe counts a failure");
    check(c.prefill_merge_throughput.probe_after == fake_now + std::chrono::seconds(20),
          "failed shape probe backs off 20 s");
    check(c.prefill_merge_throughput.blocked_lanes == 8 &&
              c.prefill_merge_throughput.blocked_width == 512,
          "failed shape probe adopts the new blocked shape");
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing,
          "same shape after failed probe stays blocked (no immediate re-probe)");
    fake_now += std::chrono::seconds(20);
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing,
          "interval probe opens after the shape-probe backoff");
}

void test_invalid_samples_and_min_samples() {
    PolicyController c;
    configure(c);
    c.observe_prefill_merge_pass(0, 1.0);
    c.observe_prefill_merge_pass(kTokens, 0.0);
    c.observe_prefill_merge_pass(kTokens, -1.0);
    c.observe_prefill_merge_pass(kTokens, std::numeric_limits<double>::quiet_NaN());
    c.observe_prefill_separate_pass(0, 1.0);
    c.observe_prefill_separate_pass(kTokens, 0.0);
    c.observe_prefill_separate_pass(kTokens, -1.0);
    c.observe_prefill_separate_pass(kTokens, std::numeric_limits<double>::quiet_NaN());
    c.observe_prefill_merge_pass(16, 0.0001);    // below the 256-token steady-pass floor
    c.observe_prefill_separate_pass(16, 0.0001);
    check(c.prefill_merge_throughput.merged_samples == 0,
          "invalid/sub-256-token merged samples are ignored");
    check(c.prefill_merge_throughput.separate_samples == 0,
          "invalid/sub-256-token separate samples are ignored");

    // Many separate samples and one slow merged sample: still no block until the merged arm has
    // the required two samples.
    feed_tps(c, 1200.0, 1600.0, 1);
    for (int i = 0; i < 4; ++i) {
        c.observe_prefill_separate_pass(kTokens, static_cast<double>(kTokens) / 1600.0);
    }
    check(!c.prefill_merge_throughput.blocked && c.want_prefill_merge(),
          "one merged sample is below the minimum even with many separate samples");
    c.observe_prefill_merge_pass(kTokens, static_cast<double>(kTokens) / 1200.0);
    check(c.prefill_merge_throughput.blocked, "the second slow merged sample blocks");
}

void test_gate_disable_hook() {
    PolicyController c;
    configure(c);
    c.prefill_merge_measure_gate = false;
    feed_tps(c, 1200.0, 1600.0, 4);
    check(!c.prefill_merge_throughput.blocked,
          "disabled measured gate leaves merge on the model fit");
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.separate_samples == 0,
          "disabled measured gate does not collect samples");
    check(c.want_prefill_merge(), "disabled measured gate keeps the model-fit want");
}

} // namespace

int main() {
    test_unmeasured_keeps_model_fit();
    test_c4_slow_blocks_after_two_samples();
    test_hysteresis_band();
    test_probe_backoff_and_resume();
    test_c8_fast_merge_keeps_default();
    test_probe_respects_fit_refusal();
    test_shape_probe_failure_respects_backoff();
    test_invalid_samples_and_min_samples();
    test_gate_disable_hook();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill merge throughput: measured gate OK\n");
    return 0;
}
