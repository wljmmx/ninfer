// NINFER_MTP_SPEC_COST: the cost-aware adaptive MTP draft window
// (models/common/text_arch/program/speculative/mtp_cost_window.h), after Strata v0.2.47
// strata::spec::DraftPolicy's STRATA_SPEC_COST rule (keep_draft / cost_ms / clamp_sample /
// set_context / observe). Pure host policy, so the whole contract is assertable without a Device.
//
// What is pinned here:
//   * NINFER_MTP_SPEC_COST parsing: only "1" enables, unset/other is off;
//   * the fresh-policy probe picks the widest planned frame, and kShape prices unmeasured widths;
//   * a frame whose drafts keep holding (4/4 for three rounds) keeps the wide frame, while late
//     drafts failing (2/4) moves the choice to the narrow frame, cost included;
//   * context buckets (<6K, <24K, longer) inherit one sample's worth of the nearest measured
//     bucket and re-open the probe; robust clamp_sample replaces a width's first timed round by
//     the scaled guess and caps a stalled sample at twice the known cost;
//   * without robust the cost is the plain 0.1 EMA and set_context is a no-op;
//   * seed_costs only fills unmeasured widths;
//   * keep_draft reproduces Strata's E and probe walk; choose_rows only returns a planned width.
//   * V2: Strata's 8-bucket probability->acceptance table (draft_rate/observe_probs, kCalDecay),
//     its use as the marginal acceptance of the last round's probability profile, the fallback to
//     the per-position table where no probability is available, and the NINFER_MTP_SPEC_COST_PROBS
//     / _PERSIST env parsing.
#include "models/common/text_arch/program/speculative/mtp_cost_window.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

using ninfer::models::text_arch::MtpCostWindowPolicy;

int failures = 0;

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double tol = 1e-6) { return std::abs(a - b) <= tol; }

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value);
#else
    if (value[0] == '\0') {
        unsetenv(name);
    } else {
        (void)setenv(name, value, 1);
    }
#endif
}

void set_spec_cost_env(const char* value) { set_env("NINFER_MTP_SPEC_COST", value); }

void env_switch_defaults_off() {
    set_spec_cost_env("");
    require(!ninfer::models::text_arch::mtp_spec_cost_env_enabled(), "unset NINFER_MTP_SPEC_COST is off");
    set_spec_cost_env("0");
    require(!ninfer::models::text_arch::mtp_spec_cost_env_enabled(), "NINFER_MTP_SPEC_COST=0 is off");
    set_spec_cost_env("");
    require(!ninfer::models::text_arch::mtp_spec_cost_env_enabled(), "empty NINFER_MTP_SPEC_COST is off");
    set_spec_cost_env("1");
    require(ninfer::models::text_arch::mtp_spec_cost_env_enabled(), "NINFER_MTP_SPEC_COST=1 is on");
    set_spec_cost_env("");
    set_env("NINFER_MTP_SPEC_COST_PROBS", "");
    require(!ninfer::models::text_arch::mtp_spec_cost_probs_env_enabled(),
            "unset NINFER_MTP_SPEC_COST_PROBS is off");
    set_env("NINFER_MTP_SPEC_COST_PROBS", "1");
    require(ninfer::models::text_arch::mtp_spec_cost_probs_env_enabled(),
            "NINFER_MTP_SPEC_COST_PROBS=1 is on");
    set_env("NINFER_MTP_SPEC_COST_PROBS", "0");
    require(!ninfer::models::text_arch::mtp_spec_cost_probs_env_enabled(),
            "NINFER_MTP_SPEC_COST_PROBS=0 is off");
    set_env("NINFER_MTP_SPEC_COST_PROBS", "");
    set_env("NINFER_MTP_SPEC_COST_PERSIST", "");
    require(!ninfer::models::text_arch::mtp_spec_cost_persist_env_enabled(),
            "unset NINFER_MTP_SPEC_COST_PERSIST is off");
    set_env("NINFER_MTP_SPEC_COST_PERSIST", "1");
    require(ninfer::models::text_arch::mtp_spec_cost_persist_env_enabled(),
            "NINFER_MTP_SPEC_COST_PERSIST=1 is on");
    set_env("NINFER_MTP_SPEC_COST_PERSIST", "");
}

void fresh_policy_probes_the_widest_candidate() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    const int candidates[2] = {3, 5};
    require(p.max_rows() == 5, "max_rows");
    require(p.choose_rows(candidates, 2) == 5, "fresh policy probes the widest planned frame");
    // Prior E(rows) = 1 + .8 + .8^2 + ... with no observation yet.
    require(near(p.expected_tokens(5), 1.0 + 0.8 + 0.64 + 0.512 + 0.4096, 1e-9),
            "fresh prior E(5)");
    require(near(p.expected_tokens(3), 1.0 + 0.8 + 0.64, 1e-9), "fresh prior E(3)");
    require(near(p.cost_ms(5), 2.45, 1e-9), "unmeasured cost(5) is kShape[5]");
    require(near(p.cost_ms(3), 1.70, 1e-9), "unmeasured cost(3) is kShape[3]");
}

void good_wide_acceptance_keeps_the_wide_frame() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    for (int i = 0; i < 3; ++i) { p.observe_round(4, 4, 5, 40.0); }
    require(p.cost_samples(5) == 3.0, "wide has three cost samples");
    require(near(p.cost_ms(5), 40.0, 1e-9), "wide cost measured");
    require(near(p.cost_ms(3), 40.0 * 1.70 / 2.45, 1e-9), "low cost scaled from wide by kShape");
    // Smoothed cumulative rates: (accepted + 4 * .8^(i+1)) / (reached + 4).
    const double r0 = (3 + 4 * 0.8) / 7.0;
    const double r1 = (3 + 4 * 0.64) / 7.0;
    const double r2 = (3 + 4 * 0.512) / 7.0;
    const double r3 = (3 + 4 * 0.4096) / 7.0;
    require(near(p.position_rate(0), r0, 1e-9), "position_rate(0) smoothing");
    require(near(p.position_rate(3), r3, 1e-9), "position_rate(3) smoothing");
    require(near(p.expected_tokens(3), 1 + r0 + r1, 1e-9), "measured E(3)");
    require(near(p.expected_tokens(5), 1 + r0 + r1 + r2 + r3, 1e-9), "measured E(5)");
    const double v3 = (1 + r0 + r1) / (40.0 * 1.70 / 2.45);
    const double v5 = (1 + r0 + r1 + r2 + r3) / 40.0;
    require(v5 > v3 * 1.01, "wide value beats low by the margin");
    const int candidates[2] = {3, 5};
    require(p.choose_rows(candidates, 2) == 5, "good wide acceptance -> wide");
}

void late_drafts_failing_moves_to_the_narrow_frame() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    for (int i = 0; i < 3; ++i) { p.observe_round(4, 2, 5, 40.0); }
    const double r0 = (3 + 4 * 0.8) / 7.0;
    const double r1 = (3 + 4 * 0.64) / 7.0;
    const double r2 = (0 + 4 * 0.512) / 7.0;
    const double r3 = (0 + 4 * 0.4096) / 7.0;
    require(near(p.expected_tokens(3), 1 + r0 + r1, 1e-9), "partial E(3)");
    require(near(p.expected_tokens(5), 1 + r0 + r1 + r2 + r3, 1e-9), "partial E(5)");
    const double v3 = (1 + r0 + r1) / (40.0 * 1.70 / 2.45);
    const double v5 = (1 + r0 + r1 + r2 + r3) / 40.0;
    require(v3 > v5 * 1.01, "low value beats wide by the margin");
    const int candidates[2] = {3, 5};
    require(p.choose_rows(candidates, 2) == 3, "low late acceptance -> narrow frame");

    // Low then runs; its measured cost beats the scaled guess and keeps low.
    for (int i = 0; i < 3; ++i) { p.observe_round(2, 2, 3, 25.0); }
    // robust: first low sample is clamped to the scaled guess (40 * 1.70 / 2.45), then two 25 ms
    // samples with alpha = max(0.1, 1/(n+1)) = 1/2 and 1/3.
    const double scaled = 40.0 * 1.70 / 2.45;
    const double c2     = 0.5 * scaled + 0.5 * 25.0;
    const double c3     = (2.0 / 3.0) * c2 + (1.0 / 3.0) * 25.0;
    require(near(p.cost_samples(3), 3.0, 1e-12), "low has three cost samples");
    require(near(p.cost_ms(3), c3, 1e-9), "low cost EMA with the robust first-sample clamp");
    require(p.choose_rows(candidates, 2) == 3, "measured low stays the choice");
}

void context_buckets_inherit_and_reprobe() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    p.set_context(100);
    require(p.context_bucket() == 0, "context < 6K is bucket 0");
    for (int i = 0; i < 3; ++i) { p.observe_round(2, 2, 3, 20.0); }
    p.set_context(10000);
    require(p.context_bucket() == 1, "context < 24K is bucket 1");
    require(p.cost_samples(3) == 1.0, "new bucket inherits one sample's worth");
    require(near(p.cost_ms(3), 20.0, 1e-9), "new bucket inherits the nearest cost");
    p.set_context(30000);
    require(p.context_bucket() == 2, "context >= 24K is bucket 2");
    require(p.cost_samples(3) == 1.0, "far bucket inherits one sample's worth");
    require(near(p.cost_ms(3), 20.0, 1e-9), "far bucket inherits the nearest cost");
    const int candidates[2] = {3, 5};
    require(p.choose_rows(candidates, 2) == 5, "bucket switch re-opens the probe");
}

void robust_clamp_protects_first_and_stalled_samples() {
    MtpCostWindowPolicy q;
    q.reset(5);
    q.set_robust(true);
    for (int i = 0; i < 3; ++i) { q.observe_round(4, 4, 5, 40.0); }
    const double known_low = 40.0 * 1.70 / 2.45;
    q.observe_round(2, 2, 3, 1000.0);
    require(near(q.cost_ms(3), known_low, 1e-9),
            "robust first timed round of a width is the scaled guess, not its capture time");
    q.observe_round(2, 2, 3, 1000.0);
    const double expected = 0.5 * known_low + 0.5 * 2.0 * known_low;
    require(near(q.cost_ms(3), expected, 1e-6), "robust stalled sample is capped at 2x the known cost");
}

void non_robust_is_a_plain_ema_and_ignores_context() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_context(30000);
    require(p.context_bucket() == 0, "set_context is a no-op without set_robust(true)");
    p.observe_round(2, 2, 3, 10.0);
    p.observe_round(2, 2, 3, 20.0);
    require(near(p.cost_ms(3), 0.9 * 10.0 + 0.1 * 20.0, 1e-9), "plain 0.1 EMA without robust");
    require(near(p.clamp_sample(3, 1000.0), 1000.0, 1e-9), "no sample clamp without robust");
}

void seed_costs_only_fill_unmeasured_widths() {
    MtpCostWindowPolicy p;
    p.reset(5);
    const double table[5] = {12.0, 16.0, 20.0, 24.0, 28.0};
    p.seed_costs(table, 5, 6.0, 0);
    require(p.cost_samples(3) == 6.0, "seeded weight");
    require(near(p.cost_ms(3), 20.0, 1e-9), "seeded cost");
    p.seed_costs(table, 5, 6.0, 0);
    require(p.cost_samples(3) == 6.0, "a second seed does not double-count");
    require(p.choose_rows(nullptr, 0) == 1, "no candidates answers the anchor alone");
}

void keep_draft_walks_to_the_cap_with_the_prior() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    MtpCostWindowPolicy::ChainState st;
    for (int idx = 0; idx + 2 <= 5; ++idx) { (void)p.keep_draft(st, idx, 5); }
    require(st.best_rows == 5, "unrestricted prior scan probes every width to the cap");
    require(st.kept == 4, "kept == best_rows - 1");
    require(near(st.e, p.expected_tokens(5), 1e-9), "chain e == E(5)");
    const int candidates[2] = {3, 5};
    require(p.choose_rows(candidates, 2) == 5, "candidate-restricted walk returns a planned width");
}

void candidate_restriction_only_returns_planned_widths() {
    MtpCostWindowPolicy p;
    p.reset(9);
    p.set_robust(true);
    // Wide (rows 9) holds only its first two drafts; the planned frames are rows 5 and 9.
    for (int i = 0; i < 3; ++i) { p.observe_round(8, 2, 9, 55.0); }
    const int candidates[2] = {5, 9};
    const int rows = p.choose_rows(candidates, 2);
    require(rows == 5 || rows == 9, "choose_rows returns a candidate");
    require(rows == 5, "failing late drafts select the narrow planned frame");
    const int one[1] = {1};
    require(p.choose_rows(one, 1) == 1, "anchor-only candidate returns 1");
}

void probability_buckets_follow_strata() {
    using P = MtpCostWindowPolicy;
    require(P::probability_bucket(-1.0F) == 0, "bucket clamps negatives to 0");
    require(P::probability_bucket(0.0F) == 0, "p=0 is bucket 0");
    require(P::probability_bucket(0.125F) == 1, "p=0.125 is bucket 1");
    require(P::probability_bucket(0.999F) == 7, "p<1 is bucket 7");
    require(P::probability_bucket(1.0F) == 7, "p=1 clamps to bucket 7");
    require(P::clamp_probability(std::numeric_limits<float>::quiet_NaN()) == 0.0F,
            "NaN probability clamps to 0");
    require(P::clamp_probability(2.0F) == 1.0F, "p>1 clamps to 1");

    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    // No observations: draft_rate(p) is the draft's own probability (prior centre).
    require(near(p.draft_rate(0.9F), 0.9), "prior draft_rate(0.9)");
    require(near(p.draft_rate(0.05F), 0.05), "prior draft_rate(0.05)");
    // One reached draft that held: (ok=1, n=1), smoothed as (1 + 4*0.9) / (1 + 4).
    const float one[1] = {0.9F};
    p.observe_probs(one, 1, 1);
    require(near(p.draft_rate(0.9F), (1.0 + 4.0 * 0.9) / 5.0), "draft_rate after one hold");
    // One reached draft that missed, same bucket: decayed 0.995 then (ok += 0, n += 1).
    p.observe_probs(one, 1, 0);
    const double ok = 0.995 * 1.0;
    const double n  = 0.995 * 1.0 + 1.0;
    require(near(p.draft_rate(0.9F), (ok + 4.0 * 0.9) / (n + 4.0)),
            "draft_rate after a decayed miss");
    // Observe loop: j < n && j <= accepted - the first miss counts, later drafts do not.
    MtpCostWindowPolicy q;
    q.reset(5);
    q.set_robust(true);
    const float four[4] = {0.95F, 0.9F, 0.05F, 0.02F};
    q.observe_round(4, 2, 5, 40.0, four, 4);
    // j=0,1 held (bucket 7 twice), j=2 missed (bucket 0), j=3 never reached (bucket 0 untouched).
    const double ok7 = 0.995 * 1.0 + 1.0;  // second update in the same bucket
    const double n7  = 0.995 * 1.0 + 1.0;
    require(near(q.draft_rate(0.9F), (ok7 + 4.0 * 0.9) / (n7 + 4.0)),
            "two holds in bucket 7");
    require(near(q.draft_rate(0.02F), (0.0 + 4.0 * 0.02) / (1.0 + 4.0)),
            "unreached draft j=3 did not update its bucket");
    require(near(q.draft_rate(0.1F), (0.0 + 4.0 * 0.1) / (1.0 + 4.0)),
            "bucket 0 carries only the first miss");
}

void probability_profile_supplies_marginal_acceptance() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    const float probs[4] = {0.95F, 0.9F, 0.05F, 0.02F};
    p.observe_round(4, 2, 5, 40.0, probs, 4);
    require(p.probability_count() == 4, "probability profile covers the frame's drafts");
    // Marginal acceptance is draft_rate of the last round's top-1 probability.
    const double a0 = p.draft_rate(0.95F);
    const double a1 = p.draft_rate(0.9F);
    const double a2 = p.draft_rate(0.05F);
    const double a3 = p.draft_rate(0.02F);
    // Bucket 7 saw two holds (p=0.95 and p=0.90): pa_ok = pa_n = 1.995.
    require(near(a0, (1.995 + 4.0 * 0.95) / (1.995 + 4.0)), "a0 from bucket 7");
    require(near(a1, (1.995 + 4.0 * 0.9) / (1.995 + 4.0)), "a1 from bucket 7");
    require(near(a2, 0.2 / 5.0), "a2 from bucket 0");
    require(near(a3, 0.08 / 5.0), "a3 from bucket 0 (prior only)");
    require(near(p.chain_acceptance(0, 1.0), a0, 1e-12), "chain_acceptance(0) is draft_rate(p0)");
    require(near(p.chain_acceptance(3, 0.5), a3, 1e-12),
            "chain_acceptance(3) is draft_rate(p3) while a probability is available");
    const double q0 = a0;
    const double q1 = q0 * a1;
    const double q2 = q1 * a2;
    const double q3 = q2 * a3;
    require(near(p.expected_tokens(3), 1.0 + q0 + q1, 1e-9), "probability E(3)");
    require(near(p.expected_tokens(5), 1.0 + q0 + q1 + q2 + q3, 1e-9), "probability E(5)");
    require(near(p.expected_tokens(1), 1.0, 1e-12), "E(1) is the anchor alone");
}

void probabilities_move_the_choice_to_the_narrow_frame() {
    // Same round outcome with and without probabilities: the per-position V1 rule has no
    // evidence about positions 2..3 beyond the prior and probes wide again; the probability table
    // sees the low-confidence tail (0.05, 0.02) and keeps the narrow frame.
    const float probs[4] = {0.95F, 0.9F, 0.05F, 0.02F};
    MtpCostWindowPolicy v1;
    v1.reset(5);
    v1.set_robust(true);
    v1.observe_round(4, 2, 5, 40.0);
    MtpCostWindowPolicy v2;
    v2.reset(5);
    v2.set_robust(true);
    v2.observe_round(4, 2, 5, 40.0, probs, 4);
    const int candidates[2] = {3, 5};
    require(v1.probability_count() == 0, "V1 carries no probability profile");
    require(v1.choose_rows(candidates, 2) == 5, "V1 probes the wide frame again");
    require(v2.probability_count() == 4, "V2 carries the probability profile");
    require(v2.choose_rows(candidates, 2) == 3, "probability tail moves the choice to the low frame");
    // A second wide round keeps the low frame as long as the tail stays low.
    v2.observe_round(4, 2, 5, 40.0, probs, 4);
    require(v2.choose_rows(candidates, 2) == 3, "low frame retained on repeated low tail");
}

void probability_profile_falls_back_where_no_probability_was_read() {
    // A low-frame round carries probabilities for positions 0..1 only; positions 2..3 fall back
    // to the per-position table (prior 0.8 here, since wide has never been offered).
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    const float low_probs[2] = {0.9F, 0.8F};
    p.observe_round(2, 2, 3, 30.0, low_probs, 2);
    require(p.probability_count() == 2, "only two positions carry a probability");
    require(near(p.draft_rate(0.9F), (1.0 + 4.0 * 0.9) / 5.0), "position 0 draft_rate");
    require(near(p.draft_rate(0.8F), (1.0 + 4.0 * 0.8) / 5.0), "position 1 draft_rate");
    require(near(p.chain_acceptance(0, 1.0), p.draft_rate(0.9F), 1e-12),
            "position 0 uses draft_rate");
    const double q0 = p.chain_acceptance(0, 1.0);
    require(near(p.chain_acceptance(1, q0), p.draft_rate(0.8F), 1e-12),
            "position 1 uses draft_rate");
    const double q01 = q0 * p.draft_rate(0.8F);
    // Position 2 was never offered: its measured cumulative rate is 4*.8^3 / 4 = .512, and the
    // fallback re-anchors the chain to it (a = rate / q) instead of multiplying a marginal ratio.
    require(near(p.position_rate(2), 0.512, 1e-9), "unoffered position 2 cumulative rate");
    require(near(p.chain_acceptance(2, q01), std::min(1.0, 0.512 / q01), 1e-9),
            "position 2 fallback re-anchors the chain to the per-position rate");
    // A round without probabilities returns to the V1 per-position rule entirely.
    p.observe_round(2, 2, 3, 30.0);
    require(p.probability_count() == 0, "a round without probabilities clears the profile");
    require(near(p.chain_acceptance(0, 1.0), p.position_acceptance(0), 1e-12),
            "without a profile chain_acceptance is position_acceptance");
}

void probability_state_resets_and_persists_with_the_policy() {
    MtpCostWindowPolicy p;
    p.reset(5);
    p.set_robust(true);
    const float probs[4] = {0.9F, 0.85F, 0.6F, 0.4F};
    for (int i = 0; i < 3; ++i) { p.observe_round(4, 3, 5, 40.0, probs, 4); }
    const double rate_before = p.draft_rate(0.9F);
    const double cost_before = p.cost_ms(5);
    const double e_before    = p.expected_tokens(5);
    // Persistent per-lane mode simply keeps this policy across requests (no reset).
    require(p.probability_count() == 4, "probability profile persisted");
    require(near(p.draft_rate(0.9F), rate_before, 1e-12), "bucket rate persisted");
    require(near(p.cost_ms(5), cost_before, 1e-12), "cost table persisted");
    require(near(p.expected_tokens(5), e_before, 1e-12), "expected tokens persisted");
    // A reset (the default per-request V1/V2 behaviour) clears every table.
    p.reset(5);
    p.set_robust(true);
    require(p.probability_count() == 0, "reset clears the probability profile");
    require(near(p.draft_rate(0.9F), 0.9), "reset clears the probability buckets");
    require(near(p.cost_ms(5), 2.45, 1e-9), "reset clears the cost table");
    require(near(p.expected_tokens(5), 1.0 + 0.8 + 0.64 + 0.512 + 0.4096, 1e-9),
            "reset restores the V1 prior");
}

} // namespace

int main() {
    env_switch_defaults_off();
    fresh_policy_probes_the_widest_candidate();
    good_wide_acceptance_keeps_the_wide_frame();
    late_drafts_failing_moves_to_the_narrow_frame();
    context_buckets_inherit_and_reprobe();
    robust_clamp_protects_first_and_stalled_samples();
    non_robust_is_a_plain_ema_and_ignores_context();
    seed_costs_only_fill_unmeasured_widths();
    keep_draft_walks_to_the_cap_with_the_prior();
    candidate_restriction_only_returns_planned_widths();
    probability_buckets_follow_strata();
    probability_profile_supplies_marginal_acceptance();
    probabilities_move_the_choice_to_the_narrow_frame();
    probability_profile_falls_back_where_no_probability_was_read();
    probability_state_resets_and_persists_with_the_policy();
    if (failures != 0) {
        std::fprintf(stderr, "FAIL mtp_cost_window: %d assertion(s)\n", failures);
        return 1;
    }
    std::printf("ok mtp_cost_window\n");
    return 0;
}
