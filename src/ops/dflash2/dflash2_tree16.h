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

inline bool df2_tree16_cal_enabled() {
    static const bool on = df2_tree16_cal_value_enabled(df2_tree16_cal_env_value());
    return on;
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
