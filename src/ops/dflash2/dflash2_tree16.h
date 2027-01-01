// DFlash2 calibrated Tree-16 selector: host-side planning, ordering and width policy.
//
// Partial port of Strata v0.2.47 `engine/include/strata/spec/ubtree.hpp` (03bfd7fa6):
//   * the Tree-16 host reference added by b2f155e9c (#12062): Df2Tree16CalParams, the
//     temperature-scaled row softmax, the exact calibrated best-first selector, the ancestor-path
//     penalty rows, and the server/CLI width policy;
//   * the TreePlan16 plan, `walk_tree16_greedy` and the heavy-child-last DFS op packer that the
//     selector result and a tree verifier consume. These pre-date b2f155e9c but are required for
//     any verify ordering and are kept text-identical to upstream so a future sync is mechanical.
//
// What this file is NOT: the tree verification itself. ninfer's verify pass is a chain/rectangle
// (`speculative_prepare_verify_inputs` writes positions base + min(j, extent)); a tree also needs
// per-column KV/state addressing, an ancestor visibility mask, and per-node sampling history
// (tree_penalty_rows). Those touch execution/verify/accept/graph code outside this port's scope;
// see docs/maintainer/dflash2-tree16-v0247-port.md for the measured gap and the split plan.
//
// Header-only and free of device types: this is the CPU oracle the GPU selector
// (`df2_select_tree16_calibrated` in dflash2_tree16.cu) is checked against, and the host contract
// a tree verification pass would consume. It does not change any existing single-token, MTP or
// DFlash2 chain behavior: nothing in the engine calls it yet.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::spec {

/// Calibration parameters for the opt-in DFlash2 Tree-16 selector.
/// Defaults match Strata v0.2.47: tau=1.5, beta0=0.5, beta_deep=0.5, gamma=1.0.
struct Df2Tree16CalParams {
    float tau = 1.5f;
    float beta0 = 0.5f;
    float beta_deep = 0.5f;
    float gamma = 1.0f;
};

inline bool df2_tree16_cal_env_truthy(const char* v) {
    return v != nullptr && v[0] != '\0' && v[0] != '0' && v[0] != 'f' && v[0] != 'F' &&
           v[0] != 'n' && v[0] != 'N';
}

/// The operator-facing switch, read once. Upstream reads `STRATA_DF2_TREE16_CAL` only; ninfer keeps
/// that name as an alias so a ported environment keeps working, with `NINFER_DF2_TREE16_CAL` as the
/// primary name (all ninfer-owned knobs use the NINFER_ prefix). Round 10 default is OFF
/// (task-63 had default ON): an unset or empty variable keeps the chain verifier, because measured
/// short greedy was slower with the tree (d12 24.7% / 90-92 tok/s vs chain 29.7% / 125 tok/s;
/// d7 39.3% / 105 tok/s vs 45.7% / 131.3 tok/s) and long prompts are never tree-eligible
/// (frontier+width > 4*S = 2048). An explicit truthy value (1/true/on/...) enables the calibrated
/// tree; an explicit falsy value (0/false/no/...) turns it off. Repeatable mode pins
/// NINFER_DF2_TREE16_CAL=0. The readiness gate still limits activation to
/// supported rounds (greedy, non-captured, BF16 non-streamed attention KV, QSA dense subset,
/// GDN/PLE per-node, granted headroom); everything else stays on the chain verifier.
inline const char* df2_tree16_cal_env_value() {
    const char* value = std::getenv("NINFER_DF2_TREE16_CAL");
    return value != nullptr ? value : std::getenv("STRATA_DF2_TREE16_CAL");
}

inline bool df2_tree16_cal_value_enabled(const char* value) {
    return value != nullptr && value[0] != '\0' && df2_tree16_cal_env_truthy(value);
}

/// Round 10 changed the default to OFF; round 11 keeps it OFF while EV width clipping is A/B'd.
/// This is the single switch to flip when lead restores default ON: an unset env then enables the
/// tree globally (same as a truthy explicit env) and the round-aware auto gate
/// `df2_tree16_cal_allowed` (draft_conf<=0, k>=8, greedy/no-grammar) restricts each round in
/// draft.cpp. decode.cpp's bypass precheck and model_instance.cpp's scratch request follow
/// `df2_tree16_cal_enabled()`; they do not yet consult k/draft_conf, so with the default flipped
/// they may bypass/request for rounds draft.cpp later keeps on chain (correct but eager); see
/// docs/maintainer/tree16-ev-width-round11.md for the required follow-up edits.
inline constexpr bool kTree16CalAutoDefaultOn = false;

inline bool df2_tree16_cal_enabled() {
    static const bool on = [] {
        const char* value = df2_tree16_cal_env_value();
        return value != nullptr ? df2_tree16_cal_value_enabled(value) : kTree16CalAutoDefaultOn;
    }();
    return on;
}

/// Round 11 (task-81): ninfer semantics for Strata's `df2_tree16_cal_allowed` auto gate.
/// Strata: an explicit STRATA_DF2_TREE16_CAL env ALWAYS wins; with no explicit env, Tree-16 is
/// auto-allowed only when draft_conf <= 0 && requested width >= 8. ninfer has no --draft-conf
/// CLI; the corresponding inputs are `state.execution.draft_conf` (>0 when draft_conf pruning is
/// active) and `--draft-tokens` k, plus the round's greedy/no-grammar facts (tree verification is
/// greedy-only). `explicit_env_set` means the operator set NINFER_DF2_TREE16_CAL (or its STRATA
/// alias) at all, even to an empty/falsy value.
inline constexpr bool df2_tree16_cal_allowed(bool explicit_env_set, bool draft_conf_positive,
                                             int draft_tokens, bool greedy_no_grammar) noexcept {
    return explicit_env_set ||
           (!draft_conf_positive && draft_tokens >= 8 && greedy_no_grammar);
}

inline bool df2_tree16_cal_round_enabled(const char* cal_env_value, bool draft_conf_positive,
                                         int draft_tokens, bool greedy_no_grammar) noexcept {
    if (cal_env_value != nullptr) { return df2_tree16_cal_value_enabled(cal_env_value); }
    return kTree16CalAutoDefaultOn &&
           df2_tree16_cal_allowed(false, draft_conf_positive, draft_tokens, greedy_no_grammar);
}

/// True only when the calibrated Tree-16 switch is on and the engine runs the DFlash2 speculative
/// backend (the only path that runs the pack-native Tree-16 drafter). MTP / DFlash / no-draft and
/// other live startups therefore never reserve the tree scratch in TierBudgetPlan, so the default-ON
/// switch does not change their EC/KV/[1200,1300] MiB band plan.
inline constexpr bool df2_tree16_scratch_requested(bool env_on, bool dflash2_backend) noexcept {
    return env_on && dflash2_backend;
}

/// Temperature-scaled softmax over one row of 16 candidates. A candidate is real when its token id
/// is non-negative and its raw score is finite; a row with no real candidate yields all zeros.
inline void cpu_df2_softmax_row16(const float* raw_scores, const int32_t* tok_row, float inv_tau,
                                  float* out_probs, bool* out_real) {
    float mx = 0.0f;
    int valid_n = 0;
    for (int c = 0; c < 16; ++c) {
        const bool ok = (tok_row[c] >= 0) && std::isfinite(raw_scores[c]);
        out_real[c] = ok;
        if (ok) {
            const float z = raw_scores[c] * inv_tau;
            if (valid_n == 0 || z > mx) { mx = z; }
            ++valid_n;
        }
    }
    if (valid_n == 0) {
        for (int c = 0; c < 16; ++c) { out_probs[c] = 0.0f; }
        return;
    }
    float sum = 0.0f;
    for (int c = 0; c < 16; ++c) {
        if (out_real[c]) {
            const float e = std::exp(raw_scores[c] * inv_tau - mx);
            out_probs[c] = e;
            sum += e;
        } else {
            out_probs[c] = 0.0f;
        }
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = 0; c < 16; ++c) { out_probs[c] *= inv_s; }
}

/// Additive rooted token-tree plan for Tree-16 speculation. Node 0 is the anchor (the token the
/// previous round emitted); nodes 1..T-1 are drafted tokens in best-first expansion order, so
/// parent[u] < u always holds. `anc_mask[u]` is the strict-ancestor bitmask (the visibility a
/// tree-masked attention row needs is anc_mask[u] | (1u << u)).
struct TreePlan16 {
    static constexpr int kMaxT = 32;
    int T = 1;
    int32_t tok[kMaxT] = {};
    int32_t parent[kMaxT] = {};
    int32_t depth[kMaxT] = {};
    uint32_t anc_mask[kMaxT] = {};
    float reach[kMaxT] = {};
    float draft_p[kMaxT] = {};          ///< conditional draft prob of the edge that added the node
    const float* d_draft_p = nullptr;   ///< optional device-resident draft prob buffer (nullable)

    /// True iff prefix [0..n-1] is a plain linear chain parent[u] == u - 1.
    bool is_linear_prefix(int n) const {
        const int lim = std::clamp(n, 1, T);
        if (parent[0] != -1) { return false; }
        for (int u = 1; u < lim; ++u) {
            if (parent[u] != u - 1) { return false; }
        }
        return true;
    }
};

/// Host reference for calibrated best-first Tree-16 expansion over a precomputed score lattice.
/// `scores0[16]` holds row 0 scores (given anchor_tok); `scores_pair[(r-1)*256 + p*16 + c]` holds
/// row r>=1 scores for predecessor candidate p. `row_alpha` (optional) scales each row's
/// probability mass: the GPU derives it from the head's tail logit mass (log_z_tail) so the top-16
/// mass is not treated as the whole vocabulary.
///
/// The selector expands the single best frontier edge per step:
///   score(u -> c) = reach[u] * gamma * p(c | row depth[u], predecessor cand_idx[u])
/// and keeps the anchor plus up to `max_nodes - 1` nodes. Ties prefer the lower node index, then the
/// lower token id, then the lower candidate index, matching the GPU selector bit-for-bit.
inline TreePlan16 select_tree16_calibrated_host(int rows, int max_nodes, int32_t anchor_tok,
                                                const int32_t* cand_tok, const float* scores0,
                                                const float* scores_pair,
                                                const Df2Tree16CalParams& cal = {},
                                                const float* row_alpha = nullptr) {
    TreePlan16 plan{};
    const int n_rows = std::clamp(rows, 1, 14);
    const int budget = std::clamp(max_nodes, 2, 16);
    const float inv_tau = 1.0f / std::clamp(cal.tau, 0.1f, 10.0f);
    const float g = std::clamp(cal.gamma, 0.1f, 1.0f);

    bool real[14][16] = {};
    float p0[16] = {};
    float prob[13][16][16] = {};

    const float alpha0 = row_alpha ? std::clamp(row_alpha[0], 0.0f, 1.0f) : 1.0f;
    cpu_df2_softmax_row16(scores0, cand_tok, inv_tau, p0, real[0]);
    for (int c = 0; c < 16; ++c) { p0[c] *= alpha0; }

    for (int r = 1; r < n_rows; ++r) {
        const float alphar = row_alpha ? std::clamp(row_alpha[r], 0.0f, 1.0f) : 1.0f;
        const int32_t* tok_r = cand_tok + (size_t) r * 16u;
        for (int p = 0; p < 16; ++p) {
            bool dummy_real[16] = {};
            const float* sc = scores_pair + ((size_t) (r - 1) * 16u + (size_t) p) * 16u;
            cpu_df2_softmax_row16(sc, tok_r, inv_tau, prob[r - 1][p], dummy_real);
            for (int c = 0; c < 16; ++c) { prob[r - 1][p][c] *= alphar; }
        }
        for (int c = 0; c < 16; ++c) { real[r][c] = (tok_r[c] >= 0); }
    }

    uint16_t expanded[16] = {};
    int cand_idx[16] = {};
    plan.T = 1;
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    plan.draft_p[0] = 1.0f;
    cand_idx[0] = -1;

    for (int step = 1; step < budget; ++step) {
        bool found = false;
        float best_sc = -1.0f;
        float best_trans = 0.0f;
        int best_u = 0;
        int best_c = 0;
        int32_t best_id = 0;

        for (int u = 0; u < step; ++u) {
            const int d = plan.depth[u];
            if (d >= n_rows) { continue; }
            const float np = plan.reach[u];
            const int pc = cand_idx[u];
            if (d >= 1 && (pc < 0 || !real[d - 1][pc])) { continue; }
            for (int c = 0; c < 16; ++c) {
                if (((expanded[u] >> c) & 1u) != 0u) { continue; }
                if (!real[d][c]) { continue; }
                const int32_t cid = cand_tok[(size_t) d * 16u + (size_t) c];
                bool dup_sib = false;
                for (int v = u + 1; v < step; ++v) {
                    if (plan.parent[v] == u && plan.tok[v] == cid) {
                        dup_sib = true;
                        break;
                    }
                }
                if (dup_sib) { continue; }
                const float trans = ((d == 0) ? p0[c] : prob[d - 1][pc][c]) * g;
                const float sc = np * trans;
                if (!found || sc > best_sc ||
                    (sc == best_sc &&
                     (u < best_u ||
                      (u == best_u && (cid < best_id || (cid == best_id && c < best_c)))))) {
                    found = true;
                    best_sc = sc;
                    best_trans = trans;
                    best_u = u;
                    best_c = c;
                    best_id = cid;
                }
            }
        }
        if (!found) { break; }

        plan.tok[step] = best_id;
        plan.parent[step] = best_u;
        plan.depth[step] = plan.depth[best_u] + 1;
        plan.anc_mask[step] = plan.anc_mask[best_u] | (1u << best_u);
        plan.reach[step] = best_sc;
        plan.draft_p[step] = best_trans;
        cand_idx[step] = best_c;
        expanded[best_u] = (uint16_t) (expanded[best_u] | (uint16_t(1u) << best_c));
        expanded[step] = 0u;
        plan.T = step + 1;
    }
    return plan;
}

/// Exact ancestor-path penalty history rows for a TreePlan16 (zero sibling leakage).
/// For each tree node u in [0, T), fills out[u * h .. (u + 1) * h) with the last h tokens of
/// (tail[0..n_tail), path_to_u[0..depth[u]]), left-padded with -1. A verify pass that applies
/// repeat/frequency penalties per row must use these rows rather than a shared prefix history: two
/// siblings are alternative futures of the same position and must never see each other's tokens.
inline void tree_penalty_rows(const int32_t* tail, int64_t n_tail, const TreePlan16& plan, int T,
                              int h, int32_t* out) {
    if (h <= 0 || out == nullptr) { return; }
    const int n_nodes = std::clamp(T, 1, plan.T);
    const int64_t safe_tail = (tail != nullptr && n_tail > 0) ? n_tail : 0;
    for (int u = 0; u < n_nodes; ++u) {
        int32_t path[TreePlan16::kMaxT];
        int len = 0;
        int cur = u;
        while (cur >= 0 && cur < plan.T && len < TreePlan16::kMaxT) {
            path[len++] = plan.tok[cur];
            cur = plan.parent[cur];
        }
        for (int i = 0; i < len / 2; ++i) { std::swap(path[i], path[len - 1 - i]); }
        int32_t* row = out + (size_t) u * (size_t) h;
        const int64_t avail = safe_tail + (int64_t) len;
        const int take = (int) std::min<int64_t>((int64_t) h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t idx = avail - take + j;
            row[h - take + j] = (idx < safe_tail) ? tail[idx] : path[idx - safe_tail];
        }
    }
}

/// Walk the verified per-node target outputs `ver_out[0..T-1]` down the tree starting from root 0.
/// At node u the verifier's token must equal one child of u; the walk follows that child, emits its
/// token, and repeats. Writes accepted node indices `path_out[0..a]` (path_out[0] == 0, strictly
/// increasing in the best-first order) and emitted tokens `emitted_out[0..a]`. Returns `a` = the
/// number of accepted draft tokens; the total emitted tokens is `a + 1` (the last is the
/// correction/bonus token at the stopping node). `ver_out[u]` for rejected nodes is ignored.
inline int walk_tree16_greedy(const TreePlan16& plan, int active_T, const int32_t* ver_out,
                              int32_t* path_out, int32_t* emitted_out) {
    const int T = std::clamp(active_T, 1, plan.T);
    int u = 0, a = 0;
    path_out[0] = 0;
    emitted_out[0] = ver_out[0];
    while (true) {
        const int32_t target = ver_out[u];
        int match = -1;
        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] == u && plan.tok[v] == target) {
                match = v;
                break;
            }
        }
        if (match < 0) { break; }
        ++a;
        path_out[a] = match;
        emitted_out[a] = ver_out[match];
        u = match;
    }
    return a;
}

/// Heavy-child-last DFS op packer for arbitrary rooted trees up to T=16 (provably bounds stack
/// depth <= 3). A tree verify that must replay a recurrent (GDN) state per path uses this schedule:
/// each op names a node and the stack slot to restore before / save after it, so siblings never
/// share a mutated state and only <= 3 saved states are live.
/// Writes T packed words into `ops_out[0..T-1]`:
///   bits 0..4:  node index u in [0, T-1] (5-bit encoding, flagged by bit 17 on ops_out[0])
///   bits 5..8:  (rslot + 1), where rslot in {-1, 0, 1} is the stack slot to restore BEFORE u
///   bits 9..12: (sslot + 1), where sslot in {-1, 0, 1} is the stack slot to save AFTER u
///   bit  16 on ops_out[0]: 1 iff the tree is strictly linear (parent[u] == u - 1 for all u >= 1).
/// Returns peak stack depth used.
inline int pack_tree16_dfs_ops(const int32_t* parent, int T, int32_t* ops_out) {
    const int n = std::clamp(T, 1, TreePlan16::kMaxT);
    bool linear = (parent[0] == -1);
    for (int u = 1; u < n; ++u) {
        if (parent[u] != u - 1) { linear = false; }
    }
    uint32_t child_mask[TreePlan16::kMaxT] = {};
    uint8_t sz[TreePlan16::kMaxT] = {};
    for (int u = 0; u < n; ++u) { sz[u] = 1; }
    for (int u = n - 1; u >= 1; --u) {
        const int p = parent[u];
        if (p >= 0 && p < u) {
            child_mask[p] |= (1u << u);
            sz[p] += sz[u];
        }
    }
    int dfs_u[TreePlan16::kMaxT], dfs_r[TreePlan16::kMaxT], dfs_pop[TreePlan16::kMaxT];
    int top = 0, sp = 0, max_sp = 0, n_out = 0;
    dfs_u[top] = 0;
    dfs_r[top] = -1;
    dfs_pop[top] = 0;
    ++top;
    while (top > 0) {
        --top;
        const int u = dfs_u[top], rslot = dfs_r[top], do_pop = dfs_pop[top];
        if (do_pop) { --sp; }
        int sslot = -1;
        const uint32_t m = child_mask[u];
        if (m == 0u) {
        } else if ((m & (m - 1u)) == 0u) {
            int c = 0;
            while (((m >> c) & 1u) == 0u) { ++c; }
            dfs_u[top] = c;
            dfs_r[top] = -1;
            dfs_pop[top] = 0;
            ++top;
        } else {
            int heavy = -1, hsz = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && (int) sz[c] > hsz) {
                    hsz = (int) sz[c];
                    heavy = c;
                }
            }
            sslot = sp++;
            if (sp > max_sp) { max_sp = sp; }
            dfs_u[top] = heavy;
            dfs_r[top] = sslot;
            dfs_pop[top] = 1;
            ++top;
            int first_light = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && c != heavy) {
                    first_light = c;
                    break;
                }
            }
            for (int c = n - 1; c >= 1; --c) {
                if (((m >> c) & 1u) && c != heavy) {
                    dfs_u[top] = c;
                    dfs_r[top] = (c == first_light) ? -1 : sslot;
                    dfs_pop[top] = 0;
                    ++top;
                }
            }
        }
        ops_out[n_out++] = (u & 31) | (((rslot + 1) & 15) << 5) | (((sslot + 1) & 15) << 9);
    }
    for (int i = n_out; i < TreePlan16::kMaxT; ++i) { ops_out[i] = 0; }
    if (n_out > 0) {
        ops_out[0] |= (1 << 17); // 5-bit node id encoding for T<=32
        if (linear) { ops_out[0] |= (1 << 16); }
    }
    return max_sp;
}

/// Unified width-selection policy after TreePlan16 construction (shared by server and CLI).
/// - When calibrated Tree-16 is active:
///   * explicit --draft-conf <= 0 always disables adaptive pruning and uses FullCap (even when
///     STRATA_RTX30_Q4_SPEC_EV=1 is also set);
///   * omitted or positive --draft-conf (including strata_control/drafting.py's 0.35 default)
///     selects CalibratedEv (choose_cal_tree16_T) when rtx30_ev_on is true.
/// - When calibrated Tree-16 is inactive, preserves legacy !rtx30_ev_on gating and
///   LegacyRtx30Ev vs Dinkelbach dispatch.
enum class Tree16WidthPolicy : uint8_t {
    FullCap = 0,
    CalibratedEv = 1,
    LegacyRtx30Ev = 2,
    Dinkelbach = 3,
};

inline constexpr Tree16WidthPolicy select_tree16_width_policy(bool cal_tree_active,
                                                              bool rtx30_ev_on,
                                                              bool draft_conf_set,
                                                              double draft_conf) {
    const bool explicit_zero_conf = draft_conf_set && draft_conf <= 0.0;
    if (cal_tree_active) {
        if (explicit_zero_conf) { return Tree16WidthPolicy::FullCap; }
        return rtx30_ev_on ? Tree16WidthPolicy::CalibratedEv : Tree16WidthPolicy::FullCap;
    }
    if (!rtx30_ev_on && explicit_zero_conf) { return Tree16WidthPolicy::FullCap; }
    return rtx30_ev_on ? Tree16WidthPolicy::LegacyRtx30Ev : Tree16WidthPolicy::Dinkelbach;
}

/// Whether calibrated Tree-16 enables Rtx30SpecSelector EV tracking in server mode. True whenever
/// calibrated Tree-16 is active, Dinkelbach is off, and explicit --draft-conf <= 0 is not forcing
/// full cap (so positive --draft-conf such as 0.35 reaches CalibratedEv without requiring
/// STRATA_RTX30_Q4_SPEC_EV=1).
inline constexpr bool cal_tree16_server_ev_enabled(bool cal_tree_active, bool dink_on,
                                                   bool draft_conf_set, double draft_conf) {
    return cal_tree_active && !dink_on && !(draft_conf_set && draft_conf <= 0.0);
}

// ---- Round 11 (task-81): EV tree-width clipping -----------------------------------------------
// Port of Strata v0.2.48's Rtx30SpecSelector::choose_tree16_T + generate.cpp choose_cal_tree16_T
// (palette {2,3,4,6,8,12,16}), adapted to ninfer's TreePlan16 (cap <= 16) and a configurable cost
// table because ninfer has no measured 4090 ms[T] prior yet. Pure host/header-only: inputs are
// the selector plan's per-node reach[u], cost priors / online ms[T] by context bucket, the GDN
// rejection penalty and hysteresis; output is a width T in the palette <= min(cap, plan.T,
// max_width). `NINFER_DF2_TREE16_EV` (default off) gates the use in draft.cpp; `NINFER_DF2_TREE16_EV_MAXT`
// defaults to a conservative 8 (palette {2,3,4,6,8}), 16 restores the full palette.

inline bool df2_tree16_ev_value_enabled(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0' || value[0] == '0') { return false; }
    const auto iequals = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            if (ca >= 'A' && ca <= 'Z') { ca = static_cast<char>(ca - 'A' + 'a'); }
            if (ca != *b++) { return false; }
        }
        return *a == '\0' && *b == '\0';
    };
    return !(iequals(value, "false") || iequals(value, "off") || iequals(value, "no"));
}

inline bool df2_tree16_ev_enabled() noexcept {
    static const bool on = df2_tree16_ev_value_enabled(std::getenv("NINFER_DF2_TREE16_EV"));
    return on;
}

// ---- Round 15 (task-90): online observe switch + cold-start bias fix ---------------------------
// NINFER_DF2_TREE16_EV_OBSERVE (default ON): when explicitly 0/false/off/no the EV selector does
// not consume online feedback at all -- tree16_ev_note_tree_round/tree16_ev_observe_round still
// run (pending is consumed and cleared) but Tree16EvSelector::observe is skipped, so ms[T] stays
// on the static cost prior and tree_cal stays on cfg.tree_cal_prior. choose_tree16_T then depends
// only on the plan/context/static table/hysteresis state -> deterministic T for a given plan
// sequence (numerical gates / reproducibility). Unset/empty keeps the default ON (online observe).
inline bool df2_tree16_ev_observe_value_enabled(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') { return true; }
    return df2_tree16_ev_value_enabled(value);
}

inline bool df2_tree16_ev_observe_enabled() noexcept {
    static const bool on =
        df2_tree16_ev_observe_value_enabled(std::getenv("NINFER_DF2_TREE16_EV_OBSERVE"));
    return on;
}

// ---- Round 14 (task-87): opt-in verify-rectangle trim -------------------------------------------
// NINFER_DF2_TREE16_TRIM (default off): when the CAL tree path is enabled AND EV is enabled AND the
// round has a single active row (batch == 1) AND EV chooses a width T with 2 <= T < width = k + 1
// (and the linear-prefix chain fallback did not fire), the target verify rectangle itself runs
// with W = T columns instead of width columns with an inert tail. The frame builder then gets
// max_columns = T and node_limit = T (frame.columns = T, valid_nodes = T); Finish, accept and all
// commits use W. Every other path (trim env off, CAL/EV off, batch > 1, T == width, linear-prefix
// fallback, chain verifier) keeps the existing width = k + 1 rectangle bit-for-bit.
inline bool df2_tree16_trim_value_enabled(const char* value) noexcept {
    return df2_tree16_ev_value_enabled(value);
}

inline bool df2_tree16_trim_enabled() noexcept {
    static const bool on = df2_tree16_trim_value_enabled(std::getenv("NINFER_DF2_TREE16_TRIM"));
    return on;
}

/// Width of the target verify rectangle for one tree round. `width` is the draft-window capacity
/// (k + 1); `ev_nodes` is the width EV chose (T); `linear_prefix` is the EV chain-fallback flag.
/// Returns T only when trim is active (trim env + CAL tree round + EV on), batch == 1, EV chose a
/// non-linear T with 2 <= T < width; otherwise returns `width` unchanged.
[[nodiscard]] inline constexpr int df2_tree16_trim_rect_width(bool trim_on, bool cal_on,
                                                              bool ev_on, int batch_size,
                                                              int width, int ev_nodes,
                                                              bool linear_prefix) noexcept {
    if (!(trim_on && cal_on && ev_on) || batch_size != 1 || linear_prefix) { return width; }
    if (ev_nodes < 2 || ev_nodes > 16 || ev_nodes >= width) { return width; }
    return ev_nodes;
}

inline double df2_tree16_ev_env_double(const char* name, double fallback, double lo,
                                       double hi) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') { return fallback; }
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) { return fallback; }
    return std::clamp(parsed, lo, hi);
}

inline int df2_tree16_ev_env_int(const char* name, int fallback, int lo, int hi) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') { return fallback; }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < lo || parsed > hi) { return fallback; }
    return static_cast<int>(parsed);
}

struct Tree16EvConfig {
    double hyst_margin = 0.015;            // Strata default 1.5%
    double gdn_recover_ms_per_rej = 0.06;  // GDN rejection recovery penalty per expected rejection
    double base_ms = 22.0;                 // ninfer round-cost prior at T=0 (ms; fixed part)
    double step_ms = 1.5;                  // prior marginal cost per tree node (ms)
    double tree_cal_prior = 0.75;          // prior tree_cal = EWMA accepted / EWMA raw reach sum
    int max_width = 8;                     // conservative palette cap {2,3,4,6,8}; 16 = full palette
};

inline Tree16EvConfig df2_tree16_ev_config_from_env() noexcept {
    Tree16EvConfig c;
    c.hyst_margin =
        df2_tree16_ev_env_double("NINFER_DF2_TREE16_EV_HYST", c.hyst_margin, 0.0, 0.25);
    c.gdn_recover_ms_per_rej = df2_tree16_ev_env_double(
        "NINFER_DF2_TREE16_EV_GDN_MS", c.gdn_recover_ms_per_rej, 0.0, 2.0);
    c.base_ms = df2_tree16_ev_env_double("NINFER_DF2_TREE16_EV_BASE_MS", c.base_ms, 0.0, 200.0);
    c.step_ms = df2_tree16_ev_env_double("NINFER_DF2_TREE16_EV_STEP_MS", c.step_ms, 0.0, 20.0);
    c.tree_cal_prior =
        df2_tree16_ev_env_double("NINFER_DF2_TREE16_EV_CAL", c.tree_cal_prior, 0.05, 1.05);
    c.max_width = df2_tree16_ev_env_int("NINFER_DF2_TREE16_EV_MAXT", c.max_width, 2, 16);
    return c;
}

struct Tree16EvSelector {
    static constexpr int kMaxN = 16;
    static constexpr int kCtxBuckets = 3;  // 0: <3K, 1: 3K..12K, 2: >=12K (Strata thresholds)

    Tree16EvConfig cfg;
    double ms[kCtxBuckets][kMaxN + 1] = {};
    int obs[kCtxBuckets][kMaxN + 1] = {};
    // Round 15 (task-90): warm-up flag per (bucket, T). The first observe() sample for a cell is
    // recorded here and skipped for ms[] (cold-start / first-round stalls must not seed the cost
    // table); the next sample becomes the initial anchor. obs[] still counts only real ms samples.
    int warm[kCtxBuckets][kMaxN + 1] = {};
    int cur_b_ = 0;
    double tree_obs_hit_ = 0.0;
    double tree_obs_raw_ = 0.0;
    double miss_frac_ema_ = 0.0;
    double miss_cost_per_row_ms_ = 0.0;
    int last_T_ = 0;
    mutable double last_tree_raw_acc_ = 0.0;

    Tree16EvSelector() : cfg{} { reset(); }
    explicit Tree16EvSelector(Tree16EvConfig config) : cfg(config) { reset(); }

    static constexpr int ctx_bucket_of(std::int64_t pos) noexcept {
        if (pos < 3072) { return 0; }
        if (pos < 12288) { return 1; }
        return 2;
    }

    void reset() noexcept {
        cur_b_ = 0;
        last_T_ = 0;
        miss_frac_ema_ = 0.0;
        miss_cost_per_row_ms_ = 0.0;
        tree_obs_raw_ = 2.0;
        tree_obs_hit_ = 2.0 * std::clamp(cfg.tree_cal_prior, 0.05, 1.05);
        last_tree_raw_acc_ = 0.0;
        for (int b = 0; b < kCtxBuckets; ++b) {
            for (int t = 0; t <= kMaxN; ++t) {
                ms[b][t] = prior_of(t, b);
                obs[b][t] = 0;
                warm[b][t] = 0;
            }
        }
    }

    double prior_of(int t, int b = -1) const noexcept {
        const int idx = std::clamp(t, 0, kMaxN);
        const int bb = (b >= 0 && b < kCtxBuckets) ? b : cur_b_;
        const double base = cfg.base_ms + cfg.step_ms * static_cast<double>(idx);
        const double ctx_add =
            (bb == 0) ? 0.0 : (bb == 1 ? (0.45 + 0.12 * idx) : (1.10 + 0.25 * idx));
        return base + ctx_add;
    }

    void set_context(std::int64_t pos) noexcept {
        const int b = ctx_bucket_of(pos);
        if (b != cur_b_) {
            cur_b_ = b;
            last_T_ = 0;
        }
    }

    double tree_cal() const noexcept {
        return std::clamp(tree_obs_hit_ / std::max(0.10, tree_obs_raw_), 0.05, 1.05);
    }

    double est_ms(int T) const noexcept {
        const int b = cur_b_;
        if (T < 1) { return ms[b][1]; }
        if (T > kMaxN) { return ms[b][kMaxN] + cfg.step_ms * static_cast<double>(T - kMaxN); }
        return ms[b][T];
    }

    double effective_ms(int T, double ec, double draft_ms_saved = 0.0) const noexcept {
        const double base = std::max(0.5, est_ms(T) - draft_ms_saved);
        const double exp_rej = std::max(0.0, static_cast<double>(T) - ec);
        const double gdn_pen =
            (T >= 4) ? (cfg.gdn_recover_ms_per_rej * exp_rej) : 0.0;
        const double miss_pen =
            (T >= 2) ? (miss_cost_per_row_ms_ * static_cast<double>(T - 1)) : 0.0;
        return base + gdn_pen + miss_pen;
    }

    /// Optimal prefix size T* in the Strata calibrated EV palette {2,3,4,6,8,12,16}, clamped to
    /// cap, plan.T and cfg.max_width. Hysteresis sticks with the previous width while the best
    /// rate is within (1+hyst_margin) of the previous width's rate. Updates last_T_ (the chosen
    /// width) so repeated calls across rounds implement hysteresis without a separate observe().
    int choose_tree16_T(const TreePlan16& plan, int cap, double draft_ms_saved = 0.0) noexcept {
        const int lim = std::min({cap, plan.T, kMaxN, std::clamp(cfg.max_width, 2, kMaxN)});
        last_tree_raw_acc_ = 0.0;
        if (lim <= 1) {
            last_T_ = std::max(1, lim);
            return last_T_;
        }
        const double tc = tree_cal();
        double rates[kMaxN + 1] = {};
        double raw_acc_at[kMaxN + 1] = {};
        double raw_acc = 0.0;
        double ec = 1.0;
        int max_eval = 2;
        for (int t = 2; t <= lim; ++t) {
            const double r = std::clamp(static_cast<double>(plan.reach[t - 1]), 0.0, 1.0);
            if (t > 2 && r <= 1e-4) { break; }
            raw_acc += r;
            raw_acc_at[t] = raw_acc;
            ec += std::clamp(r * tc, 0.0, 1.0);
            rates[t] = ec / effective_ms(t, ec, draft_ms_saved);
            max_eval = t;
        }
        static constexpr int kPalette[] = {2, 3, 4, 6, 8, 12, 16};
        int best_T = 2;
        double best_rate = rates[2];
        bool have_last = false;
        for (const int b : kPalette) {
            if (b > lim || b > max_eval) { break; }
            if (b == last_T_) { have_last = true; }
            if (rates[b] > best_rate) {
                best_rate = rates[b];
                best_T = b;
            }
        }
        int chosen = best_T;
        if (cfg.hyst_margin > 0.0 && have_last && last_T_ >= 2 && last_T_ <= max_eval &&
            best_T != last_T_) {
            if (best_rate <= rates[last_T_] * (1.0 + cfg.hyst_margin)) { chosen = last_T_; }
        }
        last_tree_raw_acc_ = raw_acc_at[chosen];
        last_T_ = chosen;
        return chosen;
    }

    /// Online update (Strata Rtx30SpecSelector::observe): EWMA of ms[bucket][T], tree acceptance
    /// calibration (accepted drafts vs the last chosen raw reach sum), optional miss fraction and
    /// single-round graph/OS spike rejection. Round 13 (task-86) wires this to the real round
    /// feedback: draft.cpp's Finish pass records the live tree width T it actually staged per lane
    /// (Tree16EvFeedback below, host-only), and decode.cpp calls observe_round() after its existing
    /// round stream wait with the round's host-measured wall time and the accepted draft count
    /// already present in host egress. No new D2H copy or synchronization is added.
    /// Round 15 (task-90): the FIRST sample for each (bucket, T) is a warm-up sample: it updates
    /// the accept calibration / miss EWMA below but does NOT touch ms[bucket][T] (keeps the static
    /// prior). The next sample anchors ms[bucket][T] to its round_ms (obs 0 -> 1), and every later
    /// sample follows the original Strata EWMA with the existing 1.6x spike filter and 0.12 ms
    /// monotone re-anchoring. This removes the round-14 cold-start bias (e.g. a first T=8 sample
    /// of 122-148 ms before steady ~37 ms rounds) without changing the width policy.
    void observe(int T, double round_ms, int accepted = -1, bool is_tree = false,
                 double miss_frac = -1.0) noexcept {
        if (T < 1 || T > kMaxN || !(round_ms > 0.1) || round_ms > 1000.0) { return; }
        last_T_ = T;
        const int b = cur_b_;
        if (accepted >= 0 && T >= 2) {
            if (is_tree && last_tree_raw_acc_ > 0.05) {
                const double a_d =
                    static_cast<double>(std::clamp(accepted, 0, T - 1));
                tree_obs_hit_ = 0.88 * tree_obs_hit_ + 0.12 * a_d;
                tree_obs_raw_ = 0.88 * tree_obs_raw_ + 0.12 * last_tree_raw_acc_;
            }
        }
        if (miss_frac >= 0.0 && miss_frac <= 1.0) {
            const double prev = miss_frac_ema_;
            miss_frac_ema_ =
                (obs[b][T] == 0 && prev == 0.0) ? miss_frac : (0.85 * prev + 0.15 * miss_frac);
            const double spike = std::max(0.0, miss_frac - miss_frac_ema_);
            miss_cost_per_row_ms_ = 0.7 * miss_cost_per_row_ms_ + 0.3 * (spike * 4.0);
        }
        // Round 15 (task-90): first-ever ms sample for this (bucket, T) is warm-up only.
        if (obs[b][T] == 0 && warm[b][T] == 0) {
            warm[b][T] = 1;
            return;
        }
        const double max_jump = 12.0;
        if (obs[b][T] >= 1 && round_ms > 1.60 * ms[b][T]) { return; }
        if (obs[b][T] == 0 && T >= 2 && round_ms > ms[b][T - 1] + max_jump) { return; }
        const double alpha = (obs[b][T] < 4) ? 0.35 : 0.12;
        ms[b][T] = (obs[b][T] == 0) ? round_ms : ((1.0 - alpha) * ms[b][T] + alpha * round_ms);
        ++obs[b][T];
        double off_sum = 0.0;
        int off_n = 0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[b][u] > 0) {
                off_sum += (ms[b][u] - prior_of(u, b));
                ++off_n;
            }
        }
        const double shift = (off_n > 0) ? (off_sum / static_cast<double>(off_n)) : 0.0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[b][u] == 0) { ms[b][u] = std::max(1.0, prior_of(u, b) + shift); }
            if (u >= 2 && ms[b][u] < ms[b][u - 1] + 0.12) { ms[b][u] = ms[b][u - 1] + 0.12; }
        }
    }
};

/// Round 13 (task-86): host-only feedback router for Tree16EvSelector::observe. One pending slot per
/// engine lane. `begin_round()` clears the slots at the start of Forward; Finish's tree staging calls
/// `note_tree_round(lane, live)` only when the lane's target verify actually ran the tree path
/// (readiness active, scratch granted, non-chain EV width T = live node count); decode.cpp then calls
/// `observe_round(lane, selector, accepted, round_ms)` per row after its existing round wait, using
/// the host egress accepted-draft count and the round's host-measured wall clock. Lanes whose round
/// stayed on the chain verifier (EV off, linear-prefix fallback, readiness gate off) have no pending
/// slot and are skipped, so EV off keeps the selector untouched and the default path unchanged.
struct Tree16EvFeedback {
    static constexpr int kMaxLanes = 16;
    struct Pending {
        int live_nodes = 0; // T of the staged tree verify; 0 = no tree round observed for this lane
    };
    std::array<Pending, kMaxLanes> pending{};

    void begin_round() noexcept { pending = {}; }

    void note_tree_round(int lane, int live_nodes) noexcept {
        if (lane < 0 || lane >= kMaxLanes || live_nodes < 2 ||
            live_nodes > Tree16EvSelector::kMaxN) {
            return;
        }
        pending[static_cast<std::size_t>(lane)].live_nodes = live_nodes;
    }

    [[nodiscard]] int pending_live(int lane) const noexcept {
        if (lane < 0 || lane >= kMaxLanes) { return 0; }
        return pending[static_cast<std::size_t>(lane)].live_nodes;
    }

    /// Consumes this round's pending tree width for `lane` and feeds ONE observe() update:
    /// ms[bucket][T] EWMA, tree acceptance calibration and spike rejection (Strata semantics:
    /// observed ms is the round wall time, accepted is the host egress accepted-draft count,
    /// is_tree = true). Returns true when a tree round was observed; a chain round returns false.
    /// `observe_enabled == false` (NINFER_DF2_TREE16_EV_OBSERVE=0/off/false, task-90) still consumes
    /// and clears the pending slot but skips the selector update entirely, returning false.
    bool observe_round(int lane, Tree16EvSelector& selector, int accepted,
                       double round_ms, bool observe_enabled = true) noexcept {
        if (lane < 0 || lane >= kMaxLanes) { return false; }
        Pending& slot = pending[static_cast<std::size_t>(lane)];
        const int T = slot.live_nodes;
        if (T < 2) { return false; }
        slot.live_nodes = 0;
        if (!observe_enabled) { return false; }
        selector.observe(T, round_ms, accepted, /*is_tree=*/true);
        return true;
    }
};

// ---- GPU selector slot contract (T16-B) --------------------------------------------------------
// The GPU selector (`df2_select_tree16_calibrated`) writes a fixed set of slots in best-first order:
// out_tok/out_parent/out_depth/out_anc/out_reach[u] for u in [0, budget). Slot 0 is the anchor
// (parent -1, depth 0, anc 0, reach 1). An admitted node u >= 1 has parent[u] < u, depth[u] in
// [1, rows], reach[u] > 0. When the selector cannot fill its budget it writes its sentinel into the
// remaining slots: depth = rows, parent = 0, reach = 0, anc = 1, tok = anchor. Unlike the host
// reference, which stops at the first empty step, the GPU output therefore has to be normalized
// before it is used as a TreePlan16.

/// Normalize the GPU selector's fixed slot output into a TreePlan16. `slots` is the budget passed as
/// max_nodes (clamped to [1, 16]); slots at index >= slots are ignored. The first slot that fails
/// the admitted-node predicate (the sentinel) ends the plan, so T >= 1 (the anchor). `tok[0]` is
/// the selector's anchor token (copied from the device slot; the host does not need the anchor
/// separately). `draft_p[u]` is taken from `draft_p` when supplied, else derived as
/// reach[u] / reach[parent[u]]; the anchor's is 1. Reach of the anchor is normalized to 1.0 as in
/// the TreePlan16 contract.
inline TreePlan16 tree16_plan_from_selector_slots(int rows, int slots, const int32_t* tok,
                                                  const int32_t* parent, const int32_t* depth,
                                                  const uint32_t* anc_mask, const float* reach,
                                                  const float* draft_p = nullptr) {
    TreePlan16 plan{};
    const int n_rows = std::max(rows, 1);
    const int n_slots = std::clamp(slots, 1, 16);
    plan.T = 1;
    plan.tok[0] = tok[0];
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    plan.draft_p[0] = 1.0f;
    for (int u = 1; u < n_slots; ++u) {
        const bool admitted = parent[u] >= 0 && parent[u] < u && depth[u] >= 1 &&
                              depth[u] <= n_rows && reach[u] > 0.0f;
        if (!admitted) { break; }
        plan.tok[u] = tok[u];
        plan.parent[u] = parent[u];
        plan.depth[u] = depth[u];
        plan.anc_mask[u] = anc_mask[u];
        plan.reach[u] = reach[u];
        if (draft_p != nullptr) {
            plan.draft_p[u] = draft_p[u];
        } else {
            const float parent_reach = plan.reach[parent[u]];
            plan.draft_p[u] = (parent_reach > 0.0f) ? (reach[u] / parent_reach) : 0.0f;
        }
        plan.T = u + 1;
    }
    return plan;
}

/// The best draft chain inside a plan: starting at the anchor, follow the highest-reach child (ties
/// to the lower node index) for at most `max_drafts` edges. Writes the drafted tokens (the anchor is
/// not written) to `out_tok` and returns their count in [0, max_drafts]. With the best-first plan
/// this is the maximum-reach root-to-leaf path; it is the shape a chain-only verifier could consume
/// while a real tree verifier (T16-C..F) consumes the whole plan.
inline int tree16_best_spine(const TreePlan16& plan, int max_drafts, int32_t* out_tok) {
    const int lim = std::clamp(max_drafts, 0, TreePlan16::kMaxT - 1);
    int u = 0;
    int n = 0;
    while (n < lim) {
        int best = -1;
        for (int v = 1; v < plan.T; ++v) {
            if (plan.parent[v] != u) { continue; }
            if (best < 0 || plan.reach[v] > plan.reach[best] ||
                (plan.reach[v] == plan.reach[best] && v < best)) {
                best = v;
            }
        }
        if (best < 0) { break; }
        if (out_tok != nullptr) { out_tok[n] = plan.tok[best]; }
        u = best;
        ++n;
    }
    return n;
}

} // namespace strata::spec
