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
#include "models/common/text_arch/program/speculative/mtp_cost_window.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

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

void set_spec_cost_env(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("NINFER_MTP_SPEC_COST", value);
#else
    if (value[0] == '\0') {
        unsetenv("NINFER_MTP_SPEC_COST");
    } else {
        (void)setenv("NINFER_MTP_SPEC_COST", value, 1);
    }
#endif
}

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
    if (failures != 0) {
        std::fprintf(stderr, "FAIL mtp_cost_window: %d assertion(s)\n", failures);
        return 1;
    }
    std::printf("ok mtp_cost_window\n");
    return 0;
}
