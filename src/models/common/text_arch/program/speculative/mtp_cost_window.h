#pragma once

// Cost-aware adaptive MTP draft window (NINFER_MTP_SPEC_COST=1), ported from Strata v0.2.47.
//
// Strata reference: strata::spec::DraftPolicy's STRATA_SPEC_COST rule (D2, v0.2.45; enabled for
// Ada sm_89 by v0.2.47 009bb3212):
//   engine/include/strata/spec/draft_policy.hpp   DraftPolicy::ChainState/keep_draft/cost_ms/
//                                                 set_context/set_robust/seed_costs/draft_rate
//   engine/src/spec/draft_policy.cpp              kShape, kCostAlpha, kProbes, clamp_sample,
//                                                 cost_ms, set_context, observe, keep_draft
//
// Strata's rule, for an MTP chain drafted one step at a time (STRATA_SPEC_COST=1):
//   q_i = prod_{k<=i} a(p_k)     probability that drafts 0..i all hold, a() the acceptance
//                                measured for drafts of that top-1 probability p
//   E_j = 1 + q_0 + ... + q_j    expected licensed tokens of the window of j + 2 rows
//   v_j = E_j / cost_ms(j + 2)   expected tokens per ms, cost_ms the measured round time of that
//                                window size (draft included) in the current context bucket
// keeps the width with the best v_j (margin/3 hysteresis), probes a width whose cost has fewer
// than kProbes samples while the chain is still likely to reach it (q >= 0.15), and prices a
// width never measured from the measured ones by the kShape prior. The rule only chooses which
// drafts are verified; the sampled output is unchanged.
//
// ninfer mapping (V1): the per-round draft probabilities (proposal_q) stay device-only; reading
// them back to the host would add a D2H copy and widen the round egress. The host already keeps
// the equivalent statistic: a position's accepted/offered counts give q_i directly, because a
// draft at position i is counted accepted only when every earlier draft held (decode.cpp
// mtp_adaptive_observe), smoothed with Strata's draft_rate prior weight around kPriorAcceptance
// per step (V1 has no per-draft probability on the host). Round costs are the measured host round
// milliseconds of the frame that ran (rows = frame drafts + 1).
//
// V2 (NINFER_MTP_SPEC_COST_PROBS=1, only with NINFER_MTP_SPEC_COST=1): the round's proposal_q
// top-1 probabilities are read back to the host by decode.cpp and fed here. Strata's 8-bucket
// a(p) table (draft_rate: (pa_ok + kPriorN * p) / (pa_n + kPriorN), bucket = int(p * 8);
// observe_probs: decayed pa_ok/pa_n per bucket over the reached drafts; kCalDecay = 0.995) then
// supplies the marginal acceptance of a position, and the last round's probabilities are the
// confidence profile the next choice walks. ninfer drafts a whole frame at once, so the profile is
// one round old rather than Strata's live chain value; positions without a fresh probability keep
// the per-position fallback. Without probabilities the policy is exactly the V1 rule.
//
// Pure C++, no CUDA and no I/O, so the policy can be unit-tested on the host.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

namespace ninfer::models::text_arch {

// Reads NINFER_MTP_SPEC_COST (Strata: "1" enables, anything else is off). Off leaves every
// existing fixed-window and prototype adaptive path untouched.
[[nodiscard]] inline bool mtp_spec_cost_env_enabled() noexcept {
    const char* const value = std::getenv("NINFER_MTP_SPEC_COST");
    return value != nullptr && value[0] == '1';
}

// V2 switches, both only effective together with NINFER_MTP_SPEC_COST=1:
//   NINFER_MTP_SPEC_COST_PROBS=1    read the round's proposal_q top-1 probabilities back to the
//                                   host (one small async D2H on the round's stream) and use
//                                   Strata's probability-bucket acceptance table.
//   NINFER_MTP_SPEC_COST_PERSIST=1  keep the per-lane policy tables (costs, acceptance,
//                                   probability buckets) across requests instead of resetting
//                                   them in mtp_adaptive_init.
[[nodiscard]] inline bool mtp_spec_cost_probs_env_enabled() noexcept {
    const char* const value = std::getenv("NINFER_MTP_SPEC_COST_PROBS");
    return value != nullptr && value[0] == '1';
}

[[nodiscard]] inline bool mtp_spec_cost_persist_env_enabled() noexcept {
    const char* const value = std::getenv("NINFER_MTP_SPEC_COST_PERSIST");
    return value != nullptr && value[0] == '1';
}

class MtpCostWindowPolicy {
public:
    static constexpr int kMaxT       = 64;  // rows (1 + drafts), Strata DraftPolicy::kMaxT
    static constexpr int kCtxBuckets = 3;   // round cost by context length: <6K, <24K, longer
    static constexpr int kProbBuckets = 8;  // Strata p_bucket: int(p * 8), clamped to 0..7

    // Strata DraftPolicy(max_t, margin = 0.03): a wider window must beat the incumbent by
    // margin/3 (~1%) to replace it.
    static constexpr double kDefaultMargin   = 0.03;
    // Strata keep_draft: a width with fewer than kProbes cost samples is forced while the chain
    // probability q is at least this much.
    static constexpr double kProbeMinQ       = 0.15;
    // Strata draft_policy.cpp: cost EMA weight, prior weight and probe count. Strata's draft_rate
    // is (ok + kPriorN * p) / (n + kPriorN): the prior centre is the draft's own probability p,
    // worth kPriorN observations, so one cold round never collapses a rate to zero. V1 has no
    // per-draft probability on the host, so the prior centre is the per-step acceptance
    // NINFER_DRAFT_EXPECTED_P already defaults to (0.8) and the prior for position i is
    // kPriorAcceptance^(i+1).
    static constexpr double kCostAlpha       = 0.1;
    static constexpr int    kProbes          = 3;
    static constexpr double kPriorWeight     = 4.0;
    static constexpr double kPriorAcceptance = 0.8;
    // Strata kCalDecay: the MTP probability -> acceptance table fades slowly.
    static constexpr double kCalDecay        = 0.995;

    // Strata DraftPolicy::ChainState: the state of a chain drafted step by step.
    struct ChainState {
        double q         = 1.0;  // probability that all drafts so far held
        double e         = 1.0;  // expected licensed tokens of the window scanned so far
        double best_v    = 0.0;  // best expected tokens per ms found
        int    best_rows = 1;    // window (1 + drafts) holding best_v; 1 = anchor alone
        int    kept      = 0;    // best_rows - 1 drafts kept
    };

    MtpCostWindowPolicy() = default;

    // Clears every measurement for a frame of up to `max_rows` rows (1 + the widest draft window).
    // Called once per request by the MTP host loop.
    void reset(int max_rows) noexcept {
        max_rows_ = std::clamp(max_rows, 2, kMaxT);
        robust_   = false;
        bk_       = 0;
        cost_     = {};
        cost_n_   = {};
        reached_  = {};
        accepted_ = {};
        pa_ok_    = {};
        pa_n_     = {};
        last_prob_ = {};
        prob_count_ = 0;
    }

    // STRATA_SPEC_COST sets policy.set_robust(spec_cost): the first use of a width (a graph
    // capture) does not price it out, a stalled round counts for less, and context buckets switch.
    void set_robust(bool on) noexcept { robust_ = on; }
    [[nodiscard]] bool robust() const noexcept { return robust_; }
    [[nodiscard]] int max_rows() const noexcept { return max_rows_; }
    [[nodiscard]] int context_bucket() const noexcept { return bk_; }

    // Strata seed_costs: a per-card row-cost table counted as `weight` earlier rounds each.
    void seed_costs(const double* ms, int count, double weight, int bucket = 0) noexcept {
        if (ms == nullptr || !(weight > 0.0)) { return; }
        bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
        for (int t = 1; t <= std::min(count, max_rows_); ++t) {
            if (ms[t - 1] > 0.0 && cost_n_[bucket][t] == 0.0) {
                cost_[bucket][t]   = ms[t - 1];
                cost_n_[bucket][t] = weight;
            }
        }
    }

    // Strata set_context: the context position of the round being observed selects its row-cost
    // table (< 6000, < 24000, longer). A no-op without set_robust(true). A bucket with nothing
    // measured yet is seeded with one sample's worth of the nearest bucket that has data.
    void set_context(long long position) noexcept {
        if (!robust_) { return; }
        const int next = position < 6000 ? 0 : position < 24000 ? 1 : 2;
        if (next == bk_) { return; }
        bool has = false;
        for (int t = 1; t <= max_rows_; ++t) { has = has || cost_n_[next][t] > 0.0; }
        if (!has) {
            for (int d = 1; d < kCtxBuckets && !has; ++d) {
                for (const int src : {next - d, next + d}) {
                    if (src < 0 || src >= kCtxBuckets || has) { continue; }
                    for (int t = 1; t <= max_rows_; ++t) {
                        if (cost_n_[src][t] > 0.0) {
                            cost_[next][t]   = cost_[src][t];
                            cost_n_[next][t] = 1.0;
                            has              = true;
                        }
                    }
                }
            }
        }
        bk_ = next;
    }

    // Round cost of a window of `rows` rows (1 + drafts) in the current context bucket: the
    // measured EMA when that width was seen, otherwise scaled from the measured widths by kShape
    // (weighted by min(samples, 20)), otherwise the bare kShape (the same units as any other
    // unmeasured width). Strata DraftPolicy::cost_ms.
    [[nodiscard]] double cost_ms(int rows) const noexcept {
        rows = std::clamp(rows, 1, max_rows_);
        if (cost_n_[bk_][rows] > 0.0) { return cost_[bk_][rows]; }
        double num = 0.0;
        double den = 0.0;
        for (int u = 1; u <= max_rows_; ++u) {
            if (cost_n_[bk_][u] > 0.0) {
                const double w = std::min(cost_n_[bk_][u], 20.0);
                num += w * cost_[bk_][u] * shape(rows) / shape(u);
                den += w;
            }
        }
        return den > 0.0 ? num / den : shape(rows);
    }

    // Number of cost samples a width has in the current bucket (fractional after a bucket seed or
    // a copied bucket).
    [[nodiscard]] double cost_samples(int rows, int bucket = -1) const noexcept {
        rows   = std::clamp(rows, 1, max_rows_);
        bucket = bucket < 0 ? bk_ : std::clamp(bucket, 0, kCtxBuckets - 1);
        return cost_n_[bucket][rows];
    }

    // Strata clamp_sample: under robust, a width's first timed round never sets its cost (the
    // scaled guess from the other widths stands in), and a later round is capped at twice the
    // known cost so one stalled round cannot price the width out.
    [[nodiscard]] double clamp_sample(int rows, double round_ms) const noexcept {
        if (!robust_) { return round_ms; }
        rows = std::clamp(rows, 1, max_rows_);
        const double known = cost_ms(rows);
        if (cost_n_[bk_][rows] == 0.0) {
            for (int u = 1; u <= max_rows_; ++u) {
                if (cost_n_[bk_][u] > 0.0) { return known; }
            }
            return round_ms;  // the first width ever measured: nothing to scale from yet
        }
        return std::min(round_ms, 2.0 * known);
    }

    // Records one finished round: `drafts_offered` draft positions were verified, `accepted` of
    // them held, the frame that ran has `round_rows` rows (frame drafts + 1), and the round took
    // `round_ms` milliseconds (<= 0: untimed, the cost model learns nothing from it). The cost
    // belongs to the frame that ran even when confidence pruning capped the verified prefix below
    // it (the frame's compute is fixed by its width).
    //
    // `draft_probs[0..prob_count)` are the round's top-1 proposal probabilities per draft step
    // (proposal_q top-1: the probability of the greedy draft token, Strata's dwin/dprob). When
    // present, the reached drafts (positions < drafts_offered, up to and including the first miss)
    // update the 8-bucket probability->acceptance table (Strata observe_probs) and the frame's
    // probabilities become the confidence profile the next choice walks. prob_count == 0 keeps
    // the V1 per-position rule exactly.
    void observe_round(int drafts_offered, int accepted, int round_rows, double round_ms,
                       const float* draft_probs = nullptr, int prob_count = 0) noexcept {
        const int positions = max_rows_ - 1;
        drafts_offered      = std::clamp(drafts_offered, 0, positions);
        accepted            = std::clamp(accepted, 0, drafts_offered);
        for (int j = 0; j < drafts_offered; ++j) {
            ++reached_[j];
            if (j < accepted) { ++accepted_[j]; }
        }
        if (draft_probs != nullptr && prob_count > 0) {
            prob_count_ = std::clamp(prob_count, 0, positions);
            for (int j = 0; j < prob_count_; ++j) {
                last_prob_[j] = clamp_probability(draft_probs[j]);
            }
            // Strata observe_probs: draft j was reached when the drafts before it held; it held
            // when j < accepted. Only verified drafts have a known outcome: n = min(frame
            // drafts, offered drafts).
            observe_probs(last_prob_.data(), std::min(prob_count_, drafts_offered), accepted);
        } else {
            prob_count_ = 0;
        }
        if (!(round_ms > 0.0)) { return; }
        round_rows = std::clamp(round_rows, 1, max_rows_);
        round_ms   = clamp_sample(round_rows, round_ms);
        // Strata observe(): a running mean for the first samples under robust (alpha =
        // max(0.1, 1/(n+1))), then the 0.1 EMA; without robust the plain 0.1 EMA.
        const double alpha =
            robust_ ? std::max(kCostAlpha, 1.0 / (cost_n_[bk_][round_rows] + 1.0)) : kCostAlpha;
        cost_[bk_][round_rows] = cost_n_[bk_][round_rows] > 0.0
                                     ? (1.0 - alpha) * cost_[bk_][round_rows] + alpha * round_ms
                                     : round_ms;
        cost_n_[bk_][round_rows] += 1.0;
    }

    // Clamps a proposal probability to [0, 1]; a NaN answers 0.
    [[nodiscard]] static float clamp_probability(float p) noexcept {
        return p > 0.0F ? (p > 1.0F ? 1.0F : p) : 0.0F;
    }

    // Strata p_bucket(p) = clamp(int(p * 8), 0, 7).
    [[nodiscard]] static int probability_bucket(float p) noexcept {
        const int b = static_cast<int>(p * 8.0F);
        return b < 0 ? 0 : (b > 7 ? 7 : b);
    }

    // Strata DraftPolicy::draft_rate: acceptance measured for drafts whose top-1 proposal
    // probability fell in the same bucket of eight, smoothed toward the draft's own probability
    // (kPriorN observations, so a bucket with no data answers p).
    [[nodiscard]] double draft_rate(float p) const noexcept {
        const float q       = clamp_probability(p);
        const int b         = probability_bucket(q);
        const double centre = static_cast<double>(q);
        return (pa_ok_[b] + kPriorWeight * centre) / (pa_n_[b] + kPriorWeight);
    }

    // Strata DraftPolicy::observe_probs: draft j was reached when the drafts before it held; it
    // held when j < accepted. Buckets fade with kCalDecay.
    void observe_probs(const float* p, int n, int accepted) noexcept {
        if (p == nullptr || n <= 0) { return; }
        accepted = std::clamp(accepted, 0, n);
        for (int j = 0; j < n && j <= accepted; ++j) {
            const int b = probability_bucket(clamp_probability(p[j]));
            pa_ok_[b]   = kCalDecay * pa_ok_[b] + (j < accepted ? 1.0 : 0.0);
            pa_n_[b]    = kCalDecay * pa_n_[b] + 1.0;
        }
    }

    // Number of leading draft positions that carry a probability from the last observed round.
    [[nodiscard]] int probability_count() const noexcept { return prob_count_; }

    // Smoothed cumulative acceptance q_i = P(drafts 0..i all held): the per-position statistic the
    // host already tracks, accepted_i / reached_i, with Strata's draft_rate smoothing around the
    // prior kPriorAcceptance^(i+1) worth kPriorWeight observations. Unoffered positions return the
    // prior. Clamped to [0, 1].
    [[nodiscard]] double position_rate(int position) const noexcept {
        if (position < 0) { return 1.0; }
        if (position >= max_rows_ - 1) { return 0.0; }
        double prior = 1.0;
        for (int i = 0; i <= position; ++i) { prior *= kPriorAcceptance; }
        const double q = (static_cast<double>(accepted_[position]) + kPriorWeight * prior) /
                         (static_cast<double>(reached_[position]) + kPriorWeight);
        return std::clamp(q, 0.0, 1.0);
    }

    // Marginal acceptance a_i of the draft at position i given that drafts 0..i-1 held:
    // position_rate(i) / position_rate(i-1) (Strata's a(p_i)). Clamped to [0, 1]; `position < 0`
    // is 1 (the anchor always holds).
    [[nodiscard]] double position_acceptance(int position) const noexcept {
        if (position < 0) { return 1.0; }
        if (position >= max_rows_ - 1) { return 0.0; }
        const double q_prev = position == 0 ? 1.0 : position_rate(position - 1);
        if (!(q_prev > 0.0)) { return 0.0; }
        return std::clamp(position_rate(position) / q_prev, 0.0, 1.0);
    }

    // Marginal acceptance multiplying the running cumulative q (the probability that all drafts
    // before `position` held) for the next window choice:
    //   * position < probability_count(): Strata's probability-bucket rate draft_rate(p) of the
    //     last round's top-1 probability;
    //   * otherwise the per-position table. With probability_count() == 0 this is exactly V1's
    //     position_acceptance(). After a probability-covered prefix the fallback re-anchors the
    //     chain to the measured cumulative position_rate(position) (a = rate / q), so a frame that
    //     ran narrower (only its own probabilities) does not leave the wider positions estimated
    //     from a mix of two estimators.
    [[nodiscard]] double chain_acceptance(int position, double q_so_far) const noexcept {
        if (position < 0) { return 1.0; }
        if (position < prob_count_) { return draft_rate(last_prob_[position]); }
        if (prob_count_ == 0) { return position_acceptance(position); }
        const double target = position_rate(position);
        if (!(q_so_far > 0.0)) { return 0.0; }
        return std::clamp(target / q_so_far, 0.0, 1.0);
    }

    // Expected licensed tokens of a window of `rows` rows: Strata E_j = 1 + q_0 + ... + q_j with
    // q_i the product of the chain acceptance of positions 0..i (the positions telescope to
    // position_rate without probabilities).
    [[nodiscard]] double expected_tokens(int rows) const noexcept {
        rows = std::clamp(rows, 1, max_rows_);
        double q = 1.0;
        double e = 1.0;
        for (int position = 0; position + 1 < rows; ++position) {
            const double a = chain_acceptance(position, q);
            q *= a;
            e += q;
        }
        return e;
    }

    // Strata DraftPolicy::keep_draft: draft `index` (0-based) of a chain whose widest window is
    // `cap` rows was just computed. Updates `state`; returns whether to compute draft index + 1.
    // Strata's per-draft probability argument is replaced by the position acceptance table (see
    // the file comment). When `candidates` is non-null, only those window widths (rows, ascending)
    // are selectable; an empty candidate set allows every width 2..cap (the Strata behaviour).
    bool keep_draft(ChainState& state, int index, int cap, const int* candidates = nullptr,
                    int candidate_count = 0) const noexcept {
        cap = std::clamp(cap, 1, max_rows_);
        const auto allowed = [&](int rows) {
            if (candidates == nullptr || candidate_count <= 0) { return true; }
            for (int i = 0; i < candidate_count; ++i) {
                if (candidates[i] == rows) { return true; }
            }
            return false;
        };
        if (index == 0) {
            state        = ChainState{};
            state.best_v = 1.0 / cost_ms(1);
        }
        const double a = chain_acceptance(index, state.q);
        state.q *= a;
        state.e += state.q;
        const int rows = index + 2;
        if (rows <= cap && allowed(rows)) {
            const double v = state.e / cost_ms(rows);
            if (v > state.best_v * (1.0 + margin_ / 3.0)) {
                state.best_v    = v;
                state.best_rows = rows;
            }
            // a width not measured yet is tried a few times when the chain is likely to hold that
            // far (Strata: !fixed_ && cost_n < kProbes && q >= 0.15)
            if (cost_n_[bk_][rows] < kProbes && state.q >= kProbeMinQ) { state.best_rows = rows; }
        }
        state.kept = state.best_rows - 1;
        if (rows + 1 > cap) { return false; }  // no row left for another draft
        // one or two more drafts, each as likely to hold as this one did, could they beat the best
        // width so far? (Strata's exact continue test)
        const double v1 = (state.e + state.q * a) / cost_ms(rows + 1);
        const double v2 =
            rows + 2 <= cap
                ? (state.e + state.q * a + state.q * a * a) / cost_ms(rows + 2)
                : 0.0;
        return std::max(v1, v2) > state.best_v * (1.0 + margin_ / 3.0) ||
               (cost_n_[bk_][rows + 1] < kProbes && state.q * a >= kProbeMinQ);
    }

    // The window (rows) a round should verify, among `candidates` (rows values in [1, max_rows_]):
    // runs the Strata keep_draft walk over every draft position up to the widest candidate and
    // returns the best candidate width. When Strata would verify the anchor alone (best_rows == 1)
    // the narrowest candidate is returned, because every ninfer MTP round drafts inside a planned
    // frame; the narrowest frame is then the cheapest one this backend can run. Returns 1 when
    // there is no usable candidate.
    [[nodiscard]] int choose_rows(const int* candidates, int candidate_count) const noexcept {
        int cap = 1;
        for (int i = 0; i < candidate_count; ++i) {
            if (candidates[i] >= 1 && candidates[i] <= max_rows_) {
                cap = std::max(cap, candidates[i]);
            }
        }
        if (cap < 2) { return 1; }
        ChainState state;
        // The ninfer graph drafts every position whatever the walk decides, so every position is
        // scanned and the returned width is the walk's best candidate.
        for (int index = 0; index + 2 <= cap; ++index) {
            (void)keep_draft(state, index, cap, candidates, candidate_count);
        }
        if (state.best_rows >= 2) { return state.best_rows; }
        int narrowest = 0;
        for (int i = 0; i < candidate_count; ++i) {
            const int rows = candidates[i];
            if (rows < 1 || rows > max_rows_) { continue; }
            if (narrowest == 0 || rows < narrowest) { narrowest = rows; }
        }
        return narrowest != 0 ? narrowest : 1;
    }

private:
    // The shape of a round's cost by window size, relative to one row, used only for widths not
    // measured yet. Copied verbatim from strata engine/src/spec/draft_policy.cpp (kShape).
    [[nodiscard]] static constexpr double shape(int rows) noexcept {
        constexpr double kShape[kMaxT + 1] = {
            0.00, 1.00, 1.35, 1.70, 2.05, 2.45, 2.85, 3.25, 3.60,
            4.00, 4.40, 4.80, 5.20, 5.60, 6.00, 6.40, 6.80, 6.90,
            7.00, 7.10, 7.20, 7.30, 7.40, 7.50, 7.60, 7.70, 7.80,
            7.90, 8.00, 8.10, 8.20, 8.30, 8.40, 8.50, 8.60, 8.70,
            8.80, 8.90, 9.00, 9.10, 9.20, 9.30, 9.40, 9.50, 9.60,
            9.70, 9.80, 9.90, 10.00, 10.10, 10.20, 10.30, 10.40, 10.50,
            10.60, 10.70, 10.80, 10.90, 11.00, 11.10, 11.20, 11.30, 11.40,
            11.50, 11.60};
        return kShape[rows];
    }

    int    max_rows_ = kMaxT;
    double margin_   = kDefaultMargin;
    bool   robust_   = false;
    int    bk_       = 0;
    // Round-cost EMA by context bucket and window rows (Strata cost_/cost_n_).
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_{};
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_n_{};
    // Per-position offer/acceptance counters: reached_[i] rounds offered draft i, accepted_[i] of
    // them accepted it (and every earlier draft). accepted/reached is q_i.
    std::array<std::uint64_t, kMaxT> reached_{};
    std::array<std::uint64_t, kMaxT> accepted_{};
    // Strata pa_ok_/pa_n_: decayed acceptance per probability bucket (V2 probability egress).
    std::array<double, kProbBuckets> pa_ok_{};
    std::array<double, kProbBuckets> pa_n_{};
    // The last round's top-1 proposal probability per position (V2): the confidence profile the
    // next choice walks. Only the leading prob_count_ positions carry a fresh value.
    std::array<float, kMaxT> last_prob_{};
    int prob_count_ = 0;
};

} // namespace ninfer::models::text_arch
