// task-47/50: host checks for the measured prefill-merge throughput gate.
//
// The gate compares realized throughput (tokens / wall second) of committed merged passes with
// committed single-lane prefill passes. The model fit (prefill_batch_fit) remains the first gate;
// these checks drive the PolicyController state machine directly with deterministic samples and
// a fake clock. No device, model or worker is needed.
//
// task-47 covered: C4 slow case blocks after 2 merged samples, 90..95% hysteresis, probe at 10 s
// with 20/40/80/120 s backoff, probe OK resumes, invalid/disable cases.
// task-50 additions (task-48 observations):
//   * C3 startup cold merged samples (4040/3777 tok/s) are warmup and must NOT block a healthy
//     3x1024 merge; the first 3 merged samples of every measurement epoch are discarded;
//   * a warmed separate baseline needs >= 2 full-size (>= 512-token) samples;
//   * a shape change resets the merged measurement epoch (no mixing startup shapes);
//   * shape shrink/tail (fewer lanes) and starting-frame ramps (shape not stable, block too
//     young) do not open a shape probe; a stable grown shape may;
//   * after any probe opens, further shape probes are disabled for that block epoch (a failed
//     shape probe cannot churn shapes); timed periodic probes still retry;
//   * a persistent slow shape (future 8x512) still blocks after warmup and still probes;
//   * C8's 4x1024 shape (task-49 revert) with a faster merge stays allowed.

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

void feed_merged(PolicyController& c, double tps, std::uint32_t tokens = kTokens) {
    c.observe_prefill_merge_pass(tokens, static_cast<double>(tokens) / tps);
}

void feed_separate(PolicyController& c, double tps, std::uint32_t tokens = kTokens) {
    c.observe_prefill_separate_pass(tokens, static_cast<double>(tokens) / tps);
}

// Consume the task-50 per-epoch merged warmup (3 samples). The values are discarded regardless
// of how good or bad they look; pass a typical value for readability.
void warm_merged(PolicyController& c, double tps = 1600.0) {
    for (std::uint32_t i = 0; i < execution::kPrefillMergeWarmupSamples; ++i) {
        feed_merged(c, tps);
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
    c.observe_prefill_shape(lanes, width); // starts a warmup epoch (shape passes = 1)
}

// Establish a warmed baseline (2 full samples at 1600 tok/s), consume the merged warmup, then
// feed two slow merged samples which must block.
void block_at(PolicyController& c, std::uint32_t lanes, std::uint32_t width,
              std::uint32_t queued) {
    configure(c, lanes, width, queued);
    feed_separate(c, 1600.0, kTokens);
    feed_separate(c, 1600.0, kTokens);
    warm_merged(c, 1600.0);
    feed_merged(c, 1200.0);
    feed_merged(c, 1200.0);
    check(c.prefill_merge_throughput.blocked, "two slow steady merged samples block the merge");
    check(!c.want_prefill_merge(), "blocked slow merge is refused by the controller");
}

void block_c4_slow(PolicyController& c) {
    block_at(c, /*lanes=*/2, /*width=*/1024, /*queued=*/2);
}

void grow_shape(PolicyController& c, std::uint32_t lanes, std::uint32_t width) {
    for (std::uint32_t i = 0; i < execution::kPrefillMergeShapeStablePasses; ++i) {
        c.observe_prefill_shape(lanes, width);
    }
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

void test_c4_slow_blocks_after_warmup_and_two_samples() {
    PolicyController c;
    configure(c);
    feed_separate(c, 1600.0, kTokens);
    feed_separate(c, 1600.0, kTokens);
    warm_merged(c, 1600.0);
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.merged_warmup_skipped ==
                  execution::kPrefillMergeWarmupSamples,
          "the first merged samples are discarded as warmup, not measured");
    feed_merged(c, 1200.0);
    check(!c.prefill_merge_throughput.blocked, "one measured merged sample below 90% is not enough");
    check(c.want_prefill_merge(), "one measured merged sample does not block the merge");
    feed_merged(c, 1200.0);
    const auto& state = c.prefill_merge_throughput;
    check(state.blocked, "two slow steady merged samples block the merge");
    check(state.merged_samples == 2 && state.separate_samples == 2,
          "block records two measured samples of each arm");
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
    feed_merged(c, 500.0);
    feed_merged(c, 500.0);
    feed_merged(c, 500.0);
    check(state.blocked && state.merged_tps == merged_before,
          "merged samples while blocked (not probing) are ignored");
    check(!c.want_prefill_merge(), "still blocked before the probe interval");

    // task-50: a warmed baseline needs two full-size separate samples. One separate sample plus
    // one 487-token startup tail (ignored: below 512) is not enough; the second full sample lets
    // the next merged evaluation block.
    PolicyController one_baseline;
    configure(one_baseline);
    feed_separate(one_baseline, 1600.0, kTokens);
    feed_separate(one_baseline, 1517.0, 487);
    check(one_baseline.prefill_merge_throughput.separate_samples == 1,
          "a sub-512-token separate sample does not warm the baseline");
    warm_merged(one_baseline, 1600.0);
    feed_merged(one_baseline, 800.0);
    feed_merged(one_baseline, 800.0);
    check(!one_baseline.prefill_merge_throughput.blocked,
          "one full separate sample is not a warmed baseline");
    check(one_baseline.want_prefill_merge(), "unwarmed baseline leaves merge allowed");
    check(one_baseline.prefill_merge_throughput.merged_samples == 2,
          "two merged samples accumulated while the baseline was still unwarmed");
    feed_separate(one_baseline, 1600.0, kTokens);
    check(one_baseline.want_prefill_merge(),
          "a baseline update alone does not decide without new merged evidence");
    feed_merged(one_baseline, 800.0);
    check(one_baseline.prefill_merge_throughput.blocked,
          "after the baseline is warmed the next merged evidence blocks");
}

void test_c3_startup_warmup_does_not_false_block() {
    // Reproduce the task-48 C3 startup: 2 separate cold samples + a 487-token startup pass, then
    // cold merged passes while the fit shape goes 2x2048 -> 3x1024, then steady ~5.6-5.9k tok/s
    // merged against ~4.7k separate. task-47 blocked at ratio 0.85 after 2 merged samples.
    PolicyController c;
    configure(c, /*lanes=*/2, /*width=*/2048, /*queued=*/3);
    feed_separate(c, 3888.3, 4096);
    feed_separate(c, 1517.4, 487); // below kPrefillMergeMinTokens -> ignored
    feed_separate(c, 3893.0, 4096);
    feed_separate(c, 6408.6, 4096);
    check(c.prefill_merge_throughput.separate_samples == 3,
          "C3 warmed baseline excludes the 487-token startup pass");
    check(std::fabs(c.prefill_merge_throughput.separate_tps - 4729.4) < 1.0,
          "C3 baseline EWMA is the warmed ~4.7k tok/s value, not the cold 3.8k");

    // First merged pass is on the starting 2x2048 shape and is cold: one warmup sample consumed.
    feed_merged(c, 4040.5, 4096);
    check(c.prefill_merge_throughput.merged_samples == 0,
          "the cold 2x2048 startup merged sample is warmup, not measured");

    // The shape becomes 3x1024: a new measurement epoch (warmup restarts, old samples dropped).
    c.observe_prefill_shape(3, 1024);
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.merged_tps < 0.0 &&
              c.prefill_merge_throughput.merged_warmup_remaining ==
                  execution::kPrefillMergeWarmupSamples,
          "a fit shape change resets the merged EWMA and warmup");
    feed_merged(c, 3777.3, 3072); // cold
    feed_merged(c, 5413.9, 3072); // transition
    feed_merged(c, 5538.2, 3072); // still within the 3-sample warmup
    check(c.prefill_merge_throughput.merged_samples == 0,
          "the first three 3x1024 merged samples are warmup");
    check(!c.prefill_merge_throughput.blocked && c.want_prefill_merge(),
          "C3 startup warmup must not block (task-48 false BLOCK 0.85)");
    feed_merged(c, 5816.0, 3072);
    feed_merged(c, 5922.9, 3072);
    check(c.prefill_merge_throughput.merged_samples == 2, "two steady C3 merged samples measured");
    check(!c.prefill_merge_throughput.blocked && c.want_prefill_merge(),
          "steady C3 merged ~5.8k vs baseline ~4.7k is not blocked");
    feed_merged(c, 5538.2, 3072);
    feed_merged(c, 5614.0, 3072);
    feed_merged(c, 5732.5, 3072);
    check(c.prefill_merge_throughput.blocks == 0 && c.prefill_merge_throughput.probes == 0 &&
              !c.prefill_merge_throughput.blocked,
          "C3 never blocks or probes after startup warmup");
    check(c.want_prefill_merge(), "C3 merge stays allowed");

    // Same C3 numbers with a stable 3x1024 shape from the first sample: the first three merged
    // samples are cold and discarded; the steady ones keep merge allowed too.
    PolicyController stable;
    configure(stable, 3, 1024, 3);
    feed_separate(stable, 3888.3, 4096);
    feed_separate(stable, 3893.0, 4096);
    feed_separate(stable, 6408.6, 4096);
    feed_merged(stable, 4040.5, 3072);
    feed_merged(stable, 3777.3, 3072);
    feed_merged(stable, 5413.9, 3072);
    check(stable.prefill_merge_throughput.merged_warmup_remaining == 0 &&
              stable.prefill_merge_throughput.merged_samples == 0,
          "stable-shape startup consumes its first three merged samples as warmup");
    feed_merged(stable, 5538.2, 3072);
    feed_merged(stable, 5816.0, 3072);
    check(!stable.prefill_merge_throughput.blocked && stable.want_prefill_merge(),
          "stable-shape C3 is not blocked by its cold startup samples");
}

void test_hysteresis_band() {
    // Active and measured at 93% of baseline: the 90..95% band keeps the current (active) state.
    PolicyController c;
    configure(c);
    feed_separate(c, 1600.0, kTokens);
    feed_separate(c, 1600.0, kTokens);
    warm_merged(c, 1600.0);
    feed_merged(c, 0.93 * 1600.0);
    feed_merged(c, 0.93 * 1600.0);
    check(!c.prefill_merge_throughput.blocked, "93% active merge stays active (hysteresis band)");
    check(c.want_prefill_merge(), "93% active merge is still allowed");

    // Blocked probe measured at 93%: needs >= 95% to resume, so the block stays.
    PolicyController blocked;
    block_c4_slow(blocked);
    fake_now += std::chrono::seconds(10);
    check(blocked.want_prefill_merge(), "due probe opens and lets the fit try merge again");
    check(blocked.prefill_merge_throughput.probing, "probe state is active");
    warm_merged(blocked, 1600.0); // probe warmup (discarded)
    feed_merged(blocked, 0.93 * 1600.0);
    feed_merged(blocked, 0.93 * 1600.0);
    check(blocked.prefill_merge_throughput.blocked, "93% probe does not resume a blocked merge");
    check(!blocked.prefill_merge_throughput.probing, "failed probe closes");
    check(blocked.prefill_merge_throughput.probe_failures == 1,
          "failed probe increments backoff count");
    check(!blocked.want_prefill_merge(), "failed probe keeps merge blocked");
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
        check(c.prefill_merge_throughput.merged_tps < 0.0 &&
                  c.prefill_merge_throughput.merged_samples == 0 &&
                  c.prefill_merge_throughput.merged_warmup_remaining ==
                      execution::kPrefillMergeWarmupSamples,
              "a probe resets the merged EWMA, samples and warmup");
        // Still slower than the separate baseline: consume probe warmup, then the probe fails
        // after two measured merged samples and the delay grows.
        warm_merged(c, 1200.0);
        check(c.prefill_merge_throughput.merged_samples == 0,
              "probe warmup samples are discarded");
        feed_merged(c, 1200.0);
        check(c.prefill_merge_throughput.merged_samples == 1,
              "first measured probe merged sample is recorded");
        check(c.want_prefill_merge() && c.prefill_merge_throughput.probing &&
                  c.prefill_merge_throughput.merged_samples == 1,
              "repeated want calls during a probe do not reset the probe samples");
        feed_merged(c, 1200.0);
        check(c.prefill_merge_throughput.blocked, "still-slow probe stays blocked");
        check(c.prefill_merge_throughput.probe_failures == i + 1,
              "failed probe increments the failure count");
        const auto next_delay =
            i + 1 < std::size(expected_delay) ? expected_delay[i + 1] : std::chrono::seconds(120);
        check(c.prefill_merge_throughput.probe_after == fake_now + next_delay,
              "failed probe backs off 10/20/40/80/120 s (capped at 120 s)");
        check(!c.want_prefill_merge(), "merge remains off after a failed probe");
    }
    // Next due probe with a genuinely fast merge resumes it (after its warmup).
    fake_now = c.prefill_merge_throughput.probe_after;
    check(c.want_prefill_merge(), "next due probe opens");
    warm_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    check(!c.prefill_merge_throughput.blocked, "fast probe clears the block");
    check(!c.prefill_merge_throughput.probing, "resumed state leaves probe");
    check(c.prefill_merge_throughput.probe_failures == 0, "resume resets probe failures");
    check(c.prefill_merge_throughput.probe_successes == 1, "probe success counted");
    check(c.want_prefill_merge(), "resumed fast merge stays allowed");
}

void test_c8_4x1024_fast_merge_keeps_default() {
    // task-49 reverts C8 to 4x1024 (4 lanes x 1024 columns), the same rectangle C4 can price.
    PolicyController c;
    configure(c, /*lanes=*/4, /*width=*/1024, /*queued=*/8);
    feed_separate(c, 1600.0, kTokens);
    feed_separate(c, 1600.0, kTokens);
    // Warmup contains deliberately cold/erratic startup samples: they must not block.
    feed_merged(c, 900.0);
    feed_merged(c, 500.0);
    feed_merged(c, 1000.0);
    feed_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    const auto& state = c.prefill_merge_throughput;
    check(!state.blocked, "C8 4x1024 fast merge is not blocked by cold startup samples");
    check(state.merged_tps > state.separate_tps, "C8 merged EWMA is above the baseline");
    check(c.want_prefill_merge(), "C8 4x1024 fast merge keeps the model-fit default (allowed)");
    feed_merged(c, 2000.0);
    feed_merged(c, 2000.0);
    feed_merged(c, 2000.0);
    feed_merged(c, 2000.0);
    check(!c.prefill_merge_throughput.blocked, "continued fast C8 samples do not trip the gate");
    check(c.want_prefill_merge(), "C8 stays allowed");
}

void test_shape_growth_probe_needs_stability_and_age() {
    // Blocked on 2x1024. A grown 4x1024 shape (C8 after task-49) opens a shape probe only after
    // it has been stable for 4 scheduling passes and the block is at least 5 s old.
    PolicyController c;
    block_c4_slow(c);
    fake_now += std::chrono::seconds(2); // too young for a shape probe
    grow_shape(c, 4, 1024);
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing,
          "a grown shape before the block settle age does not trigger a shape probe");
    check(c.prefill_merge_throughput.probes == 0, "no probe opened while the block is too young");
    fake_now += std::chrono::seconds(3); // block age = 5 s
    // The shape was observed 4 times already; the block is now old enough.
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing,
          "a stable grown shape opens a shape probe after the settle age");
    check(c.prefill_merge_throughput.probes == 1, "shape probe counted");
    check(c.prefill_merge_throughput.shape_probe_used, "shape probe marked used for this block");
    warm_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    check(!c.prefill_merge_throughput.blocked, "fast probe on the grown shape clears the block");
    check(!c.prefill_merge_throughput.shape_probe_used, "resume re-arms future shape probes");
    check(c.want_prefill_merge(), "C8 4x1024 merge is allowed after the shape probe");

    // Starting-frame ramp: a shape that changes before it is stable does not probe.
    PolicyController ramp;
    block_c4_slow(ramp);
    fake_now += std::chrono::seconds(6);
    ramp.observe_prefill_shape(4, 1024);
    ramp.observe_prefill_shape(4, 1024); // only 2 consecutive passes
    check(!ramp.want_prefill_merge() && !ramp.prefill_merge_throughput.probing,
          "an unstable growing shape does not open a probe");
    ramp.observe_prefill_shape(3, 1024); // ramp changes shape again -> pass counter resets
    ramp.observe_prefill_shape(4, 1024); // first pass of this run
    ramp.observe_prefill_shape(4, 1024);
    ramp.observe_prefill_shape(4, 1024);
    check(!ramp.want_prefill_merge() && !ramp.prefill_merge_throughput.probing,
          "fewer than 4 consecutive passes of the grown shape does not probe");
    ramp.observe_prefill_shape(4, 1024); // fourth consecutive pass
    check(ramp.want_prefill_merge() && ramp.prefill_merge_throughput.probing,
          "the fourth stable pass of the grown shape opens the probe");
}

void test_shape_shrink_tail_does_not_probe() {
    // Blocked on the C8-style 4x1024 rectangle. As lanes finish, the fit shape contracts
    // (3x1024, then 2x2048). None of these may open a shape probe; only the timed probe does.
    PolicyController c;
    block_at(c, /*lanes=*/4, /*width=*/1024, /*queued=*/8);
    fake_now += std::chrono::seconds(6);
    for (int i = 0; i < 6; ++i) { c.observe_prefill_shape(3, 1024); }
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing,
          "a shrinking 3x1024 tail does not open a shape probe");
    for (int i = 0; i < 6; ++i) { c.observe_prefill_shape(2, 2048); }
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing,
          "a shrinking 2x2048 tail does not open a shape probe");
    check(c.prefill_merge_throughput.probes == 0, "no shape probes during tail contraction");
    fake_now = c.prefill_merge_throughput.probe_after;
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing,
          "the timed probe still opens after the tail");
}

void test_failed_shape_probe_no_churn() {
    // Block on 2x1024; grow to 4x1024 -> one shape probe; make it fail; then a further grown
    // 8x512 shape (and a shrinking one) must NOT open another shape probe before the backoff.
    PolicyController c;
    block_c4_slow(c);
    fake_now += std::chrono::seconds(6);
    grow_shape(c, 4, 1024);
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing &&
              c.prefill_merge_throughput.probes == 1,
          "grown 4x1024 opens a shape probe");
    warm_merged(c, 1200.0);
    feed_merged(c, 1200.0);
    feed_merged(c, 1200.0);
    check(c.prefill_merge_throughput.blocked && !c.prefill_merge_throughput.probing,
          "slow probe on 4x1024 re-blocks");
    check(c.prefill_merge_throughput.probe_failures == 1,
          "failed shape probe counts a failure");
    check(c.prefill_merge_throughput.probe_after == fake_now + std::chrono::seconds(20),
          "failed shape probe backs off 20 s");
    check(c.prefill_merge_throughput.blocked_lanes == 4 &&
              c.prefill_merge_throughput.blocked_width == 1024,
          "failed shape probe adopts the new blocked shape");
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing,
          "same shape after failed probe stays blocked");
    // A bigger shape appears quickly (would have been a growth probe); shape probes are spent
    // for this block epoch and the backoff must be respected.
    fake_now += std::chrono::seconds(1);
    grow_shape(c, 8, 512);
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing &&
              c.prefill_merge_throughput.probes == 1,
          "failed shape probe disables further shape probes for this block epoch");
    // A shrinking shape is ignored too.
    fake_now += std::chrono::seconds(1);
    for (int i = 0; i < 6; ++i) { c.observe_prefill_shape(3, 1024); }
    check(!c.want_prefill_merge() && !c.prefill_merge_throughput.probing &&
              c.prefill_merge_throughput.probes == 1,
          "shrinking after a failed shape probe does not probe");
    fake_now = c.prefill_merge_throughput.probe_after;
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing &&
              c.prefill_merge_throughput.probes == 2,
          "interval probe opens after the shape-probe backoff");
}

void test_future_slow_shape_still_blocks_and_probes() {
    // A persistently slow 8x512 shape (task-48's problematic shape) still blocks after warmup and
    // still fails its probes; warmup must not suppress real evidence.
    PolicyController c;
    configure(c, /*lanes=*/8, /*width=*/512, /*queued=*/8);
    feed_separate(c, 3000.0, kTokens);
    feed_separate(c, 3000.0, kTokens);
    warm_merged(c, 2800.0);
    feed_merged(c, 2500.0);
    feed_merged(c, 2500.0);
    check(c.prefill_merge_throughput.blocked, "persistent slow 8x512 still blocks after warmup");
    check(c.prefill_merge_throughput.blocked_lanes == 8 &&
              c.prefill_merge_throughput.blocked_width == 512,
          "8x512 block remembers its shape");
    check(!c.want_prefill_merge(), "slow 8x512 merge is vetoed");
    fake_now += std::chrono::seconds(10);
    check(c.want_prefill_merge() && c.prefill_merge_throughput.probing,
          "timed probe still retries a slow 8x512 block");
    warm_merged(c, 2500.0);
    feed_merged(c, 2500.0);
    feed_merged(c, 2500.0);
    check(c.prefill_merge_throughput.blocked && !c.prefill_merge_throughput.probing &&
              c.prefill_merge_throughput.probe_failures == 1,
          "slow 8x512 probe fails and backs off again");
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
    warm_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    feed_merged(c, 2200.0);
    check(!c.prefill_merge_throughput.blocked, "probe completes and resumes merge");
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
    c.observe_prefill_merge_pass(16, 0.0001);       // below the 512-token steady-pass floor
    c.observe_prefill_separate_pass(16, 0.0001);
    c.observe_prefill_merge_pass(487, 0.0001);      // task-48 startup tail, now ignored
    c.observe_prefill_separate_pass(487, 0.0001);
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.merged_warmup_skipped == 0,
          "invalid/sub-512-token merged samples are ignored without consuming warmup");
    check(c.prefill_merge_throughput.separate_samples == 0,
          "invalid/sub-512-token separate samples are ignored");

    // A warmed baseline (>=2 full samples) plus many merged samples: the warmup is consumed, one
    // measured slow merged sample is not enough, the second blocks.
    feed_separate(c, 1600.0, kTokens);
    feed_separate(c, 1600.0, kTokens);
    warm_merged(c, 1600.0);
    feed_merged(c, 1200.0);
    check(!c.prefill_merge_throughput.blocked && c.want_prefill_merge(),
          "one measured merged sample is below the minimum");
    feed_merged(c, 1200.0);
    check(c.prefill_merge_throughput.blocked, "the second slow measured merged sample blocks");
}

void test_gate_disable_hook() {
    PolicyController c;
    configure(c);
    c.prefill_merge_measure_gate = false;
    for (int i = 0; i < 4; ++i) {
        feed_separate(c, 1600.0, kTokens);
        warm_merged(c, 1200.0);
        feed_merged(c, 1200.0);
        feed_merged(c, 1200.0);
    }
    check(!c.prefill_merge_throughput.blocked,
          "disabled measured gate leaves merge on the model fit");
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.separate_samples == 0 &&
              c.prefill_merge_throughput.merged_warmup_skipped == 0,
          "disabled measured gate does not collect samples or burn warmup");
    check(c.want_prefill_merge(), "disabled measured gate keeps the model-fit want");
}

// task-62: a C8 state-image / EC geometry transition must discard old-geometry merge evidence.
// Task-61 grew state4->8 and the next fresh 4x1024 burst was blocked at ratio0.81 (then probes
// 0.52/0.66/0.61) because the merged EWMA and separate baseline came from the previous state/EC
// geometry. reset_prefill_merge_epoch() clears both arms, any old block/probe and re-arms warmup
// while leaving the static fit untouched.
void test_state_geometry_reset_discards_old_evidence() {
    PolicyController c;
    block_at(c, /*lanes=*/4, /*width=*/1024, /*queued=*/8); // old-geometry block
    check(c.prefill_merge_throughput.blocked, "old-geometry merge block established");
    check(c.prefill_merge_throughput.merged_samples == 2 &&
              c.prefill_merge_throughput.separate_samples == 2,
          "old-geometry evidence exists before geometry reset");

    c.reset_prefill_merge_epoch("state grow 4->8");
    const auto& after_reset = c.prefill_merge_throughput;
    check(!after_reset.blocked && !after_reset.probing,
          "geometry reset clears the old block/probe verdict");
    check(after_reset.merged_tps < 0.0 && after_reset.separate_tps < 0.0,
          "geometry reset discards both EWMAs");
    check(after_reset.merged_samples == 0 && after_reset.separate_samples == 0,
          "geometry reset discards both sample arms");
    check(after_reset.merged_warmup_remaining == execution::kPrefillMergeWarmupSamples,
          "geometry reset re-arms the merged warmup");
    check(after_reset.shape_passes == 0 && after_reset.blocked_lanes == 0 &&
              after_reset.blocked_width == 0 && !after_reset.shape_probe_used,
          "geometry reset clears the shape stability/probe state");
    check(after_reset.epoch_resets == 1, "geometry reset counted once");

    // Static fit is NOT reset: a model-fit refusal still vetoes even with no measurements.
    c.observe_prefill_fit(8, 3000.0, 2100.0);
    check(!c.want_prefill_merge(), "geometry reset must keep the static fit refusal");
    c.observe_prefill_fit(8, 1600.0, 2100.0);
    check(c.want_prefill_merge(), "geometry reset leaves the static fit decision in charge");

    // After reset there is no separate baseline: two low merged samples after the 3-sample
    // warmup cannot block (old separate evidence is gone).
    warm_merged(c, 700.0);
    feed_merged(c, 800.0);
    feed_merged(c, 800.0);
    check(c.prefill_merge_throughput.merged_samples == 2 &&
              c.prefill_merge_throughput.separate_samples == 0,
          "post-reset merged samples collected without old separate baseline");
    check(!c.prefill_merge_throughput.blocked,
          "post-reset merged samples cannot block against discarded old separate evidence");

    // A second geometry reset clears those measured samples; fresh (new-geometry) evidence can
    // then keep merge healthy without reusing anything.
    c.reset_prefill_merge_epoch("second geometry change");
    check(c.prefill_merge_throughput.merged_samples == 0 &&
              c.prefill_merge_throughput.separate_samples == 0 &&
              c.prefill_merge_throughput.epoch_resets == 2,
          "second geometry reset discards fresh-but-old-geometry samples");
    feed_separate(c, 3200.0);
    feed_separate(c, 3200.0);
    warm_merged(c, 3000.0);
    feed_merged(c, 3000.0);
    feed_merged(c, 3000.0);
    check(!c.prefill_merge_throughput.blocked,
          "fresh geometry epoch with a fresh baseline stays allowed");

    // The measured gate still works after a reset: fresh slow merged samples block.
    c.reset_prefill_merge_epoch("third geometry change");
    const auto blocks_before = c.prefill_merge_throughput.blocks;
    feed_separate(c, 1600.0);
    feed_separate(c, 1600.0);
    warm_merged(c, 1600.0);
    feed_merged(c, 1200.0);
    feed_merged(c, 1200.0);
    check(c.prefill_merge_throughput.blocked &&
              c.prefill_merge_throughput.blocks == blocks_before + 1,
          "fresh-geometry slow merge still blocks after reset");
}

} // namespace

int main() {
    test_unmeasured_keeps_model_fit();
    test_c4_slow_blocks_after_warmup_and_two_samples();
    test_c3_startup_warmup_does_not_false_block();
    test_hysteresis_band();
    test_probe_backoff_and_resume();
    test_c8_4x1024_fast_merge_keeps_default();
    test_shape_growth_probe_needs_stability_and_age();
    test_shape_shrink_tail_does_not_probe();
    test_failed_shape_probe_no_churn();
    test_future_slow_shape_still_blocks_and_probes();
    test_probe_respects_fit_refusal();
    test_invalid_samples_and_min_samples();
    test_gate_disable_hook();
    test_state_geometry_reset_discards_old_evidence();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefill merge throughput: measured gate OK\n");
    return 0;
}
