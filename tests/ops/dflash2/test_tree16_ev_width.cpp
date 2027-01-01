// Host gate for T16 task-81: Strata EV tree-width clipping + ninfer auto gate.
//
// Pure host code, no GPU/model. Pins:
//   * Rtx30SpecSelector-style EV choice: palette {2,3,4,6,8,12,16}, cap/plan.T/max_width clamping,
//     reach decay, conservative default max_width=8, configurable GDN rejection penalty,
//     context-length buckets (3K / 12K thresholds), hysteresis and online ms[T] EWMA/observe;
//   * ninfer auto gate semantics (Strata df2_tree16_cal_allowed): explicit env always wins;
//     without explicit env, auto allows only draft_conf<=0, draft_tokens>=8, greedy/no-grammar,
//     and kTree16CalAutoDefaultOn stays false (round 10/11 default OFF);
//   * NINFER_DF2_TREE16_EV opt-in parsing (default off; unset/0/false/off/no off).
//
// Build and run from the repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -I src -I src/ops/dflash2 tests/ops/dflash2/test_tree16_ev_width.cpp -o tree16_ev_width_test
//   ./tree16_ev_width_test
#include "ops/dflash2/dflash2_tree16.h"

#include <cmath>
#include <cstdio>
#include <cstdint>

namespace {

using strata::spec::Df2Tree16CalParams;
using strata::spec::Tree16EvConfig;
using strata::spec::Tree16EvSelector;
using strata::spec::TreePlan16;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_near(double a, double b, double tol, const char* what) {
    if (!(std::fabs(a - b) <= tol)) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %.6f expected %.6f)\n", what, a, b);
    }
}

TreePlan16 make_plan(const float* reaches, int n, bool linear_parents) {
    TreePlan16 p;
    p.T = n;
    p.tok[0] = 42;
    p.parent[0] = -1;
    p.depth[0] = 0;
    p.reach[0] = 1.0f;
    for (int u = 1; u < n; ++u) {
        p.tok[u] = 100 + u;
        p.parent[u] = linear_parents ? (u - 1) : (u <= 2 ? 0 : u - 1);
        p.depth[u] = linear_parents ? u : (u == 1 ? 1 : (u == 2 ? 1 : p.depth[u - 1] + 1));
        p.reach[u] = reaches[u];
    }
    return p;
}

Tree16EvConfig base_cfg() {
    Tree16EvConfig c;
    c.hyst_margin = 0.0;
    c.gdn_recover_ms_per_rej = 0.06;
    c.base_ms = 22.0;
    c.step_ms = 1.5;
    c.tree_cal_prior = 0.75;
    c.max_width = 8;
    return c;
}

void test_ev_env_parsing() {
    using strata::spec::df2_tree16_ev_value_enabled;
    using strata::spec::df2_tree16_ev_observe_value_enabled;
    check(!df2_tree16_ev_value_enabled(nullptr), "EV env: unset -> off");
    check(!df2_tree16_ev_value_enabled(""), "EV env: empty -> off");
    check(!df2_tree16_ev_value_enabled("0"), "EV env: 0 -> off");
    check(!df2_tree16_ev_value_enabled("false"), "EV env: false -> off");
    check(!df2_tree16_ev_value_enabled("OFF"), "EV env: OFF -> off");
    check(!df2_tree16_ev_value_enabled("no"), "EV env: no -> off");
    check(df2_tree16_ev_value_enabled("1"), "EV env: 1 -> on");
    check(df2_tree16_ev_value_enabled("true"), "EV env: true -> on");
    // Round 15 (task-90): NINFER_DF2_TREE16_EV_OBSERVE default ON; explicit 0/false/off/no off.
    check(df2_tree16_ev_observe_value_enabled(nullptr), "observe env: unset -> on (default)");
    check(df2_tree16_ev_observe_value_enabled(""), "observe env: empty -> on (default)");
    check(df2_tree16_ev_observe_value_enabled("1"), "observe env: 1 -> on");
    check(df2_tree16_ev_observe_value_enabled("on"), "observe env: on -> on");
    check(df2_tree16_ev_observe_value_enabled("true"), "observe env: true -> on");
    check(!df2_tree16_ev_observe_value_enabled("0"), "observe env: 0 -> off");
    check(!df2_tree16_ev_observe_value_enabled("false"), "observe env: false -> off");
    check(!df2_tree16_ev_observe_value_enabled("off"), "observe env: off -> off");
    check(!df2_tree16_ev_observe_value_enabled("OFF"), "observe env: OFF -> off");
    check(!df2_tree16_ev_observe_value_enabled("no"), "observe env: no -> off");
}

void test_cal_gate() {
    using strata::spec::df2_tree16_cal_allowed;
    using strata::spec::df2_tree16_cal_round_enabled;
    check(df2_tree16_cal_allowed(false, false, 8, true),
          "auto gate: draft_conf<=0 + k>=8 + greedy/no-grammar -> allowed");
    check(!df2_tree16_cal_allowed(false, false, 7, true), "auto gate: k=7 -> not allowed");
    check(!df2_tree16_cal_allowed(false, true, 12, true),
          "auto gate: draft_conf>0 -> not allowed");
    check(!df2_tree16_cal_allowed(false, false, 12, false),
          "auto gate: non-greedy/grammar -> not allowed");
    check(df2_tree16_cal_allowed(true, true, 4, false),
          "auto gate: explicit env always allowed");
    check(df2_tree16_cal_round_enabled("1", true, 4, false),
          "round gate: explicit 1 wins over auto conditions");
    check(!df2_tree16_cal_round_enabled("0", false, 12, true),
          "round gate: explicit 0 wins over auto conditions");
    check(!df2_tree16_cal_round_enabled(nullptr, false, 12, true),
          "round gate: unset stays OFF while kTree16CalAutoDefaultOn == false");
    check(!strata::spec::kTree16CalAutoDefaultOn,
          "round 10/11 default auto switch remains OFF");
}

void test_width_choice() {
    Tree16EvConfig cfg = base_cfg();
    Tree16EvSelector sel(cfg);
    sel.set_context(1000);

    float flat[16] = {};
    float decay[16] = {};
    float low[16] = {};
    flat[0] = decay[0] = low[0] = 0.0f;
    for (int u = 1; u < 16; ++u) {
        flat[u] = 0.9f;
        decay[u] = (u == 1) ? 0.9f : (u == 2) ? 0.5f : (u == 3) ? 0.2f : (u == 4) ? 0.1f
                   : (u == 5) ? 0.05f : (u == 6) ? 0.03f : 0.02f;
        low[u] = (u == 1) ? 0.01f : 0.005f;
    }
    const TreePlan16 flat_plan = make_plan(flat, 13, false);
    const TreePlan16 decay_plan = make_plan(decay, 13, false);
    const TreePlan16 low_plan = make_plan(low, 13, false);

    // Conservative default max_width=8: palette is {2,3,4,6,8}.
    check(sel.choose_tree16_T(flat_plan, 13, 0.0) == 8,
          "EV: flat high reach with default max_width=8 -> T=8");
    check(sel.choose_tree16_T(low_plan, 13, 0.0) == 2,
          "EV: near-zero reach -> T=2");
    const int decay_T = sel.choose_tree16_T(decay_plan, 13, 0.0);
    check(decay_T == 2 || decay_T == 3 || decay_T == 4 || decay_T == 6 || decay_T == 8,
          "EV: decay plan -> palette width <=8");
    check(decay_T <= 8, "EV: default max_width caps decay plan at 8");

    // cap smaller than palette / plan.T: lim = min(cap, plan.T, max_width).
    check(sel.choose_tree16_T(flat_plan, 2, 0.0) == 2, "EV: cap=2 -> T=2");
    check(sel.choose_tree16_T(flat_plan, 3, 0.0) == 3 || sel.choose_tree16_T(flat_plan, 3, 0.0) == 2,
          "EV: cap=3 -> palette width <=3");
    float long_flat[16] = {};
    for (int u = 1; u < 16; ++u) { long_flat[u] = 0.9f; }
    const TreePlan16 long_plan = make_plan(long_flat, 16, true);
    check(sel.choose_tree16_T(long_plan, 16, 0.0) <= 8,
          "EV: plan.T=16 still capped by default max_width=8");

    // Full palette {2,3,4,6,8,12,16} when max_width=16.
    Tree16EvConfig wide_cfg = base_cfg();
    wide_cfg.max_width = 16;
    Tree16EvSelector wide_sel(wide_cfg);
    wide_sel.set_context(1000);
    const int wide_T = wide_sel.choose_tree16_T(long_plan, 16, 0.0);
    check(wide_T == 16, "EV: flat reach + max_width=16 -> T=16");

    // GDN rejection penalty: applies for T>=4, zero below; monotone non-increasing choice.
    Tree16EvConfig gdn_cfg = base_cfg();
    gdn_cfg.gdn_recover_ms_per_rej = 2.0;
    Tree16EvSelector gdn_sel(gdn_cfg);
    gdn_sel.set_context(1000);
    const double base_ms8 = sel.effective_ms(8, 5.0);
    const double gdn_ms8 = gdn_sel.effective_ms(8, 5.0);
    check_near(gdn_ms8 - base_ms8, (2.0 - 0.06) * (8.0 - 5.0), 1e-9,
               "EV: GDN penalty delta = (per_rej_ms_cfg - per_rej_ms_base) * max(0, T - ec)");
    check_near(gdn_sel.effective_ms(3, 2.0), sel.effective_ms(3, 2.0), 1e-9,
               "EV: GDN penalty zero for T<4");
    check(gdn_sel.choose_tree16_T(decay_plan, 13, 0.0) <= decay_T,
          "EV: stronger GDN penalty never picks a larger width");

    // Context buckets: thresholds 3072 / 12288; higher bucket costs more, choice not larger.
    check(Tree16EvSelector::ctx_bucket_of(3071) == 0, "EV: ctx 3071 -> bucket 0");
    check(Tree16EvSelector::ctx_bucket_of(3072) == 1, "EV: ctx 3072 -> bucket 1");
    check(Tree16EvSelector::ctx_bucket_of(12287) == 1, "EV: ctx 12287 -> bucket 1");
    check(Tree16EvSelector::ctx_bucket_of(12288) == 2, "EV: ctx 12288 -> bucket 2");
    Tree16EvSelector b0(base_cfg());
    Tree16EvSelector b1(base_cfg());
    b0.set_context(1000);
    b1.set_context(4096);
    check(b1.est_ms(8) > b0.est_ms(8), "EV: bucket 1 prior cost > bucket 0");
    check(b1.choose_tree16_T(flat_plan, 13, 0.0) <= b0.choose_tree16_T(flat_plan, 13, 0.0),
          "EV: higher context bucket never picks a larger width");

    // Hysteresis: 1.5%+ margin keeps the previous width while still competitive.
    Tree16EvSelector hyst(base_cfg());
    hyst.set_context(1000);
    const int best = hyst.choose_tree16_T(decay_plan, 13, 0.0);
    check(best == 4, "EV: decay plan best width is T=4");
    Tree16EvConfig hcfg = base_cfg();
    hcfg.hyst_margin = 0.25;
    Tree16EvSelector hsel(hcfg);
    hsel.set_context(1000);
    hsel.last_T_ = 6;
    check(hsel.choose_tree16_T(decay_plan, 13, 0.0) == 6,
          "EV: hysteresis keeps last_T=6 when within margin");
    Tree16EvSelector nhsel(base_cfg());
    nhsel.set_context(1000);
    nhsel.last_T_ = 6;
    check(nhsel.choose_tree16_T(decay_plan, 13, 0.0) == best,
          "EV: zero hysteresis switches to the best width");

    // Online observe: EWMA ms[T], tree calibration, spike rejection, monotone re-anchoring.
    // Round 15 (task-90): the FIRST sample per (bucket, T) is warm-up only for ms[T] (the accept
    // EWMA still updates); the second sample anchors ms[T]; later samples use the original EWMA.
    Tree16EvSelector osel(base_cfg());
    osel.set_context(1000);
    (void)osel.choose_tree16_T(flat_plan, 13, 0.0);
    const double cal0 = osel.tree_cal();
    const double prior8 = osel.prior_of(8, 0);
    osel.observe(8, 40.0, 3, true, -1.0);
    check_near(osel.ms[0][8], prior8, 1e-9,
               "EV observe: first sample is warm-up, ms[8] keeps the prior");
    check(osel.obs[0][8] == 0 && osel.warm[0][8] == 1,
          "EV observe: warm-up sample is flagged and not counted as an ms sample");
    check(osel.tree_cal() < cal0, "EV observe: tree_cal moves toward accepted/raw ratio");
    osel.observe(8, 40.0, 3, true, -1.0);   // second sample: anchor (obs 0 -> 1)
    check_near(osel.ms[0][8], 40.0, 1e-9, "EV observe: second sample anchors ms[8]");
    check(osel.obs[0][8] == 1, "EV observe: anchor sample counts as obs=1");
    osel.observe(8, 100.0, 3, true, -1.0);  // > 1.6x current -> spike rejected
    check_near(osel.ms[0][8], 40.0, 1e-9, "EV observe: single-round spike rejected");
    osel.observe(8, 38.0, 3, true, -1.0);   // obs=1 -> alpha 0.35
    check_near(osel.ms[0][8], 39.3, 1e-6, "EV observe: EWMA alpha 0.35 for first 4 samples");
    // Observed width re-anchors unobserved widths preserving the 0.12 ms monotone floor.
    check(osel.ms[0][9] >= osel.ms[0][8] + 0.12 - 1e-9,
          "EV observe: unobserved ms[T] re-anchored above ms[T-1]+0.12");
}

void test_linear_prefix() {
    float reaches[16] = {};
    for (int u = 1; u < 8; ++u) { reaches[u] = 0.4f; }
    const TreePlan16 linear = make_plan(reaches, 8, true);
    check(linear.is_linear_prefix(4), "EV: linear parents prefix is linear");
    const TreePlan16 branching = make_plan(reaches, 8, false);
    check(!branching.is_linear_prefix(3), "EV: branching prefix is not linear");
}

// Round 13 (task-86): online observe feedback routing (draft.cpp Finish -> decode.cpp row loop).
// Pins per-lane pending bookkeeping, one-shot consumption, chain-lane no-op, tree acceptance
// calibration update, and a synthetic sequence where the observed ms table moves the chosen width.
void test_observe_feedback() {
    using strata::spec::Tree16EvFeedback;
    Tree16EvFeedback fb;
    fb.begin_round();
    fb.note_tree_round(1, 4);
    fb.note_tree_round(2, 1);   // T < 2: not a tree round
    fb.note_tree_round(-1, 4);  // invalid lanes ignored
    fb.note_tree_round(99, 4);
    check(fb.pending_live(1) == 4, "EV feedback: staged tree width recorded per lane");
    check(fb.pending_live(0) == 0, "EV feedback: lane without a tree round has no pending entry");
    check(fb.pending_live(2) == 0, "EV feedback: T<2 is not a tree round");
    fb.begin_round();
    check(fb.pending_live(1) == 0, "EV feedback: begin_round clears pending entries");

    float decay[16] = {};
    for (int u = 1; u < 16; ++u) {
        decay[u] = (u == 1) ? 0.9f : (u == 2) ? 0.5f : (u == 3) ? 0.2f : (u == 4) ? 0.1f
                   : (u == 5) ? 0.05f : (u == 6) ? 0.03f : 0.02f;
    }
    const TreePlan16 decay_plan = make_plan(decay, 13, false);

    Tree16EvSelector sel(base_cfg());
    sel.set_context(1000);
    const int base_T = sel.choose_tree16_T(decay_plan, 13, 0.0);
    check(base_T == 4, "EV feedback: prior decay plan picks T=4");
    const double hit0 = sel.tree_obs_hit_;
    check(!fb.observe_round(0, sel, 3, 36.0), "EV feedback: chain lane observe is a no-op");
    check_near(sel.ms[0][4], 28.0, 1e-9, "EV feedback: chain lane leaves ms[4] at prior");
    fb.note_tree_round(0, 4);
    check(fb.observe_round(0, sel, 3, 36.0), "EV feedback: tree lane observes its staged T");
    check_near(sel.ms[0][4], 28.0, 1e-9,
               "EV feedback: first round sample is warm-up (ms[4] keeps prior)");
    check(sel.obs[0][4] == 0, "EV feedback: warm-up sample not counted as ms sample");
    check(sel.tree_obs_hit_ != hit0, "EV feedback: accepted count feeds tree calibration EWMA");
    check(!fb.observe_round(0, sel, 3, 36.0), "EV feedback: pending consumed once per round");
    fb.begin_round();
    check(fb.pending_live(0) == 0, "EV feedback: begin_round clears after observe");
    fb.note_tree_round(0, 4);
    check(fb.observe_round(0, sel, 3, 36.0), "EV feedback: second tree round observed");
    check_near(sel.ms[0][4], 36.0, 1e-9,
               "EV feedback: second sample anchors ms[0][4] to the round ms");
    check(sel.obs[0][4] == 1, "EV feedback: anchor sample counts obs=1");

    // Synthetic sequence: cheap observed T=2 rounds re-anchor the cost table and change the choice.
    Tree16EvSelector cheap(base_cfg());
    cheap.set_context(1000);
    check(cheap.choose_tree16_T(decay_plan, 13, 0.0) == 4, "EV feedback: baseline choice T=4");
    Tree16EvFeedback cfb;
    cfb.begin_round();
    cfb.note_tree_round(3, 2);
    check(cfb.observe_round(3, cheap, 1, 10.0), "EV feedback: observed cheap T=2 round (warm-up)");
    check_near(cheap.ms[0][2], 25.0, 1e-9, "EV feedback: warm-up keeps ms[2] at prior");
    check(cheap.choose_tree16_T(decay_plan, 13, 0.0) == 4,
          "EV feedback: warm-up alone leaves the choice at T=4");
    cfb.begin_round();
    cfb.note_tree_round(3, 2);
    check(cfb.observe_round(3, cheap, 1, 10.0),
          "EV feedback: second cheap T=2 round anchors ms[2]");
    check_near(cheap.ms[0][2], 10.0, 1e-9, "EV feedback: second sample anchors ms[0][2]=10");
    const int moved = cheap.choose_tree16_T(decay_plan, 13, 0.0);
    check(moved == 3, "EV feedback: online ms table moves the chosen width (4 -> 3)");
    check(moved >= 2 && moved <= 8, "EV feedback: choice stays inside the conservative palette");
}

// Round 15 (task-90): OBSERVE=0 static deterministic selection + cold-start first-sample bias fix.
void test_ev_observe_switch_and_bias() {
    using strata::spec::Tree16EvFeedback;
    float decay[16] = {};
    for (int u = 1; u < 16; ++u) {
        decay[u] = (u == 1) ? 0.9f : (u == 2) ? 0.5f : (u == 3) ? 0.2f : (u == 4) ? 0.1f
                   : (u == 5) ? 0.05f : (u == 6) ? 0.03f : 0.02f;
    }
    const TreePlan16 decay_plan = make_plan(decay, 13, false);

    // OBSERVE=0: pending is consumed/cleared but the selector is untouched -> static deterministic T.
    Tree16EvSelector sel(base_cfg());
    sel.set_context(1000);
    check(sel.choose_tree16_T(decay_plan, 13, 0.0) == 4, "OBSERVE=0: baseline static choice T=4");
    const double ms4 = sel.ms[0][4];
    const double hit0 = sel.tree_obs_hit_;
    const double raw0 = sel.tree_obs_raw_;
    const int last_T0 = sel.last_T_;
    Tree16EvFeedback fb;
    for (int r = 0; r < 8; ++r) {
        fb.begin_round();
        fb.note_tree_round(0, 4);
        check(!fb.observe_round(0, sel, 1, 36.0, /*observe_enabled=*/false),
              "OBSERVE=0: pending consumed without updating the selector");
        check(fb.pending_live(0) == 0, "OBSERVE=0: pending cleared");
    }
    check_near(sel.ms[0][4], ms4, 1e-9, "OBSERVE=0: ms[T] stays on the static prior");
    check_near(sel.tree_obs_hit_, hit0, 1e-12, "OBSERVE=0: accept EWMA hit untouched");
    check_near(sel.tree_obs_raw_, raw0, 1e-12, "OBSERVE=0: accept EWMA raw untouched");
    check(sel.last_T_ == last_T0, "OBSERVE=0: last_T_ untouched by skipped observe");
    check(sel.obs[0][4] == 0 && sel.warm[0][4] == 0, "OBSERVE=0: no ms samples recorded");
    for (int i = 0; i < 5; ++i) {
        check(sel.choose_tree16_T(decay_plan, 13, 0.0) == 4,
              "OBSERVE=0: repeated static choose stays T=4");
    }
    Tree16EvSelector a(base_cfg());
    Tree16EvSelector b(base_cfg());
    for (Tree16EvSelector* s : {&a, &b}) {
        s->set_context(1000);
        for (int i = 0; i < 4; ++i) { (void)s->choose_tree16_T(decay_plan, 50, 0.0); }
    }
    check(a.last_T_ == b.last_T_ && a.ms[0][4] == b.ms[0][4] &&
              a.tree_cal() == b.tree_cal(),
          "OBSERVE=0: two fresh selectors stay identical (static deterministic T)");

    // Cold-start bias: first sample per (bucket, T) is warm-up only for ms[T].
    Tree16EvSelector bias(base_cfg());
    bias.set_context(1000);
    (void)bias.choose_tree16_T(decay_plan, 13, 0.0);  // sets last_tree_raw_acc_ as Forward does
    const double prior8 = bias.prior_of(8, 0);
    const double cal_before = bias.tree_cal();
    bias.observe(8, 148.0, 3, true, -1.0);  // run-14 style first T=8 sample
    check_near(bias.ms[0][8], prior8, 1e-9,
               "observe bias: first 148ms sample leaves ms[8] at the prior");
    check(bias.obs[0][8] == 0 && bias.warm[0][8] == 1, "observe bias: first sample is warm-up");
    check(bias.tree_cal() != cal_before, "observe bias: warm-up still updates accept calibration");
    bias.observe(8, 37.0, 3, true, -1.0);   // second sample anchors ms[8]
    check_near(bias.ms[0][8], 37.0, 1e-9, "observe bias: second 37ms sample anchors ms[8]=37");
    check(bias.obs[0][8] == 1, "observe bias: anchor sample counts as obs=1");
    bias.observe(8, 39.0, 3, true, -1.0);   // obs=1 -> alpha 0.35
    check_near(bias.ms[0][8], 37.7, 1e-6, "observe bias: later samples follow EWMA alpha 0.35");
    bias.observe(8, 100.0, 3, true, -1.0);  // 100 > 1.6*37.7 -> spike rejected
    check_near(bias.ms[0][8], 37.7, 1e-6, "observe bias: late spike still rejected");
    // T=4 likewise: 32ms cold sample skipped, 29ms anchors.
    const double ms4_before = bias.ms[0][4];
    bias.observe(4, 32.0, 2, true, -1.0);
    check_near(bias.ms[0][4], ms4_before, 1e-9,
               "observe bias: first T=4 sample leaves ms[4] unchanged");
    bias.observe(4, 29.0, 2, true, -1.0);
    check_near(bias.ms[0][4], 29.0, 1e-9, "observe bias: second T=4 sample anchors 29ms");
    // Warm-up is per context bucket: bucket 1 T=8 starts with its own prior.
    bias.set_context(4096);
    const double prior8_b1 = bias.prior_of(8, 1);
    bias.observe(8, 150.0, 3, true, -1.0);
    check_near(bias.ms[1][8], prior8_b1, 1e-9, "observe bias: bucket-1 first sample keeps prior");
    bias.observe(8, 38.0, 3, true, -1.0);
    check_near(bias.ms[1][8], 38.0, 1e-9, "observe bias: bucket-1 second sample anchors 38ms");
    // A warm-up sample must not move the chosen width away from the static plan before anchoring.
    Tree16EvSelector fresh(base_cfg());
    fresh.set_context(1000);
    const int static_T = fresh.choose_tree16_T(decay_plan, 13, 0.0);
    fresh.observe(static_T, 148.0, 1, true, -1.0);
    const int after_warm = fresh.choose_tree16_T(decay_plan, 13, 0.0);
    check(after_warm == static_T,
          "observe bias: warm-up sample does not move the width away from static choice");
}

} // namespace

int main() {
    test_ev_env_parsing();
    test_cal_gate();
    test_width_choice();
    test_linear_prefix();
    test_observe_feedback();
    test_ev_observe_switch_and_bias();
    if (failures != 0) {
        std::fprintf(stderr, "tree16_ev_width_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("tree16_ev_width_test: OK (EV palette/width, GDN/context/hysteresis, observe EWMA, "
                "observe warm-up/OBSERVE switch, feedback routing, auto gate and default-off "
                "switch)\n");
    return 0;
}
