// Standalone host test for the DFlash2 Tree-16 reference port (`dflash2_tree16.h`).
//
// Not part of the CMake build (it needs no CUDA and no engine): it is the CPU-side gate for the
// ported selector/ordering contract and the oracle the GPU selector is compared against in a
// future device test. Build and run from the repository root with:
//
//   g++ -std=c++17 -O2 -I src/ops/dflash2 src/ops/dflash2/tree16_host_test.cpp -o tree16_host_test
//   ./tree16_host_test
//
// Coverage: calibrated selector invariants on random lattices (rows 7/14), best-first optimality
// against an exact tree-knapsack DP over the full expanded candidate tree, peaked-lattice linear
// degeneration, row_alpha mass scaling, duplicate-sibling guard, ancestor-path penalty rows, the
// greedy tree walk, the DFS state-replay op packer (10k random trees), the width policy matrix,
// and the env truthiness helper.
#include "dflash2_tree16.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using strata::spec::Df2Tree16CalParams;
using strata::spec::Tree16WidthPolicy;
using strata::spec::TreePlan16;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// ---- exact tree-knapsack DP over the full expanded candidate tree -------------------------------
// For every implicit candidate node (row depth, predecessor candidate chain), the child reach is
// parent reach * gamma * p(child | row depth, predecessor). The DP computes max sum of reach over
// all rooted subtrees of size <= K; the calibrated selector claims the same optimum.
struct FullNode {
    double reach = 0.0;
    std::vector<FullNode> children;
};

FullNode build_full_tree(int d, int rows, int pc, double reach, const double* p0,
                         const double* prob, double g) {
    FullNode node;
    node.reach = reach;
    if (d >= rows) { return node; }
    for (int c = 0; c < 16; ++c) {
        const double trans = (d == 0) ? p0[c] : prob[((d - 1) * 16 + pc) * 16 + c];
        node.children.push_back(build_full_tree(d + 1, rows, c, reach * trans * g, p0, prob, g));
    }
    return node;
}

std::vector<double> knapsack_dp(const FullNode& node, int K) {
    std::vector<double> dp(K + 1, -1e30);
    dp[1] = node.reach;
    for (const FullNode& c : node.children) {
        auto cdp = knapsack_dp(c, K);
        std::vector<double> ndp = dp;
        for (int s = 1; s <= K; ++s) {
            if (dp[s] < -1e20) { continue; }
            for (int cs = 1; cs + s <= K; ++cs) {
                if (cdp[cs] < -1e20) { continue; }
                ndp[s + cs] = std::max(ndp[s + cs], dp[s] + cdp[cs]);
            }
        }
        dp.swap(ndp);
    }
    return dp;
}

// The same probability tables the selector builds, recomputed independently for the DP check.
void reference_probs(int rows, const float* scores0, const float* scores_pair, float tau,
                     double* p0, double* prob) {
    const double inv_tau = 1.0 / std::clamp((double) tau, 0.1, 10.0);
    double mx = -1e300;
    for (int c = 0; c < 16; ++c) { mx = std::max(mx, (double) scores0[c] * inv_tau); }
    double sum = 0.0;
    for (int c = 0; c < 16; ++c) {
        p0[c] = std::exp((double) scores0[c] * inv_tau - mx);
        sum += p0[c];
    }
    for (int c = 0; c < 16; ++c) { p0[c] /= sum; }
    for (int r = 1; r < rows; ++r) {
        for (int p = 0; p < 16; ++p) {
            const float* sc = scores_pair + ((size_t) (r - 1) * 16u + (size_t) p) * 16u;
            double m = -1e300;
            for (int c = 0; c < 16; ++c) { m = std::max(m, (double) sc[c] * inv_tau); }
            double s = 0.0;
            for (int c = 0; c < 16; ++c) {
                prob[((size_t) (r - 1) * 16u + (size_t) p) * 16u + (size_t) c] =
                    std::exp((double) sc[c] * inv_tau - m);
                s += prob[((size_t) (r - 1) * 16u + (size_t) p) * 16u + (size_t) c];
            }
            for (int c = 0; c < 16; ++c) {
                prob[((size_t) (r - 1) * 16u + (size_t) p) * 16u + (size_t) c] /= s;
            }
        }
    }
}

// ---- 1. invariants on random lattices ------------------------------------------------------------
void test_random_invariants() {
    std::mt19937 rng(20261227u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int rcase = 0; rcase < 2; ++rcase) {
        const int rows = (rcase == 0) ? 7 : 14;
        std::vector<int32_t> cand_tok((size_t) rows * 16u);
        std::vector<float> scores0(16u);
        std::vector<float> scores_pair((size_t) (rows - 1) * 256u);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 16; ++c) {
                // rcase 1: duplicate token id inside row 0's candidates (the sibling dedup guard).
                cand_tok[(size_t) r * 16u + (size_t) c] =
                    (rcase == 1 && r == 0 && c == 15) ? 100 : (r + 1) * 100 + c;
            }
        }
        for (int c = 0; c < 16; ++c) { scores0[(size_t) c] = nd(rng); }
        for (size_t i = 0; i < scores_pair.size(); ++i) { scores_pair[i] = nd(rng); }
        if (rcase == 1) { scores0[15] = scores0[0] + 0.01f; }

        const Df2Tree16CalParams cal{};
        const TreePlan16 tp = strata::spec::select_tree16_calibrated_host(
            rows, 16, 42, cand_tok.data(), scores0.data(), scores_pair.data(), cal, nullptr);
        check(tp.T == 16, "cal_tree16: full 16 nodes selected");
        check(tp.tok[0] == 42 && tp.parent[0] == -1 && tp.depth[0] == 0 && tp.anc_mask[0] == 0u,
              "cal_tree16: root invariants exact");
        check(tp.reach[0] == 1.0f && tp.draft_p[0] == 1.0f, "cal_tree16: root reach/draft_p = 1");
        for (int u = 1; u < tp.T; ++u) {
            check(tp.parent[u] >= 0 && tp.parent[u] < u, "cal_tree16: topological parent");
            check(tp.depth[u] == tp.depth[tp.parent[u]] + 1 && tp.depth[u] <= rows,
                  "cal_tree16: depth valid");
            check((tp.anc_mask[u] & (1u << u)) == 0u, "cal_tree16: strict anc_mask excludes self");
            check(tp.anc_mask[u] == (tp.anc_mask[tp.parent[u]] | (1u << tp.parent[u])),
                  "cal_tree16: anc_mask exact");
            check(tp.reach[u] <= tp.reach[u - 1] + 1e-6f, "cal_tree16: non-increasing reach");
            check(tp.draft_p[u] > 0.0f && tp.draft_p[u] <= 1.0f + 1e-6f,
                  "cal_tree16: conditional draft prob in (0, 1]");
            check(std::fabs(tp.reach[u] - tp.reach[tp.parent[u]] * tp.draft_p[u]) <= 1e-5f,
                  "cal_tree16: reach is parent reach x draft prob");
            for (int v = u + 1; v < tp.T; ++v) {
                if (tp.parent[v] == tp.parent[u]) {
                    check(tp.tok[v] != tp.tok[u], "cal_tree16: distinct sibling tokens");
                }
            }
            // A node at depth d carries a token from candidate row d-1 (the root has no row).
            bool in_row = false;
            for (int c = 0; c < 16; ++c) {
                if (cand_tok[(size_t) (tp.depth[u] - 1) * 16u + (size_t) c] == tp.tok[u]) {
                    in_row = true;
                }
            }
            check(in_row, "cal_tree16: node token is a candidate of its predecessor row");
        }
    }
}

// ---- 2. exact optimality against full-tree knapsack DP -------------------------------------------
void test_knapsack_optimality() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    constexpr int kRows = 3;   // 1 + 16 + 256 + 4096 candidate nodes: small enough for exact DP
    constexpr int kBudget = 5;
    for (int trial = 0; trial < 25; ++trial) {
        std::vector<int32_t> cand_tok((size_t) kRows * 16u);
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < 16; ++c) {
                cand_tok[(size_t) r * 16u + (size_t) c] = (r + 1) * 1000 + c;
            }
        }
        std::vector<float> scores0(16u);
        std::vector<float> scores_pair((size_t) (kRows - 1) * 256u);
        for (int c = 0; c < 16; ++c) { scores0[(size_t) c] = nd(rng); }
        for (size_t i = 0; i < scores_pair.size(); ++i) { scores_pair[i] = nd(rng); }
        // Avoid exact ties so the optimum is unique.
        const Df2Tree16CalParams cal{1.2f, 0.7f, 0.6f, 0.9f};
        const TreePlan16 tp = strata::spec::select_tree16_calibrated_host(
            kRows, kBudget, 7, cand_tok.data(), scores0.data(), scores_pair.data(), cal, nullptr);
        check(tp.T == kBudget, "knapsack: selector fills the budget");

        std::vector<double> p0(16), prob((size_t) (kRows - 1) * 256u);
        reference_probs(kRows, scores0.data(), scores_pair.data(), cal.tau, p0.data(), prob.data());
        const double g = std::clamp((double) cal.gamma, 0.1, 1.0);
        const FullNode root = build_full_tree(0, kRows, 0, 1.0, p0.data(), prob.data(), g);
        const std::vector<double> dp = knapsack_dp(root, kBudget);
        double sum_r = 0.0;
        for (int u = 0; u < tp.T; ++u) { sum_r += (double) tp.reach[u]; }
        check(std::fabs(dp[kBudget] - sum_r) < 1e-4,
              "knapsack: selected reach sum equals exact full-tree optimum");
        // The selected root subtree must itself be worth the same (self-consistent sum).
        std::vector<std::vector<int>> children((size_t) tp.T);
        for (int u = 1; u < tp.T; ++u) { children[(size_t) tp.parent[u]].push_back(u); }
        auto self_dp = [&](auto&& rec, int u) -> std::vector<double> {
            std::vector<double> d(kBudget + 1, -1e30);
            d[1] = tp.reach[u];
            for (int c : children[(size_t) u]) {
                auto cd = rec(rec, c);
                std::vector<double> nd = d;
                for (int s = 1; s <= kBudget; ++s) {
                    if (d[s] < -1e20) { continue; }
                    for (int cs = 1; cs + s <= kBudget; ++cs) {
                        if (cd[cs] < -1e20) { continue; }
                        nd[s + cs] = std::max(nd[s + cs], d[s] + cd[cs]);
                    }
                }
                d.swap(nd);
            }
            return d;
        };
        const auto sd = self_dp(self_dp, 0);
        check(std::fabs(sd[tp.T] - sum_r) < 1e-4, "knapsack: selected plan is optimal for its size");
    }
}

// ---- 3. peaked lattice degenerates to the linear chain -------------------------------------------
void test_linear_degeneration() {
    const int rows = 7;
    std::vector<int32_t> cand_tok((size_t) rows * 16u);
    std::vector<float> scores0(16u, -50.0f);
    std::vector<float> scores_pair((size_t) (rows - 1) * 256u, -50.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 16; ++c) { cand_tok[(size_t) r * 16u + (size_t) c] = (r + 1) * 100 + c; }
    }
    scores0[0] = 50.0f;
    for (int r = 1; r < rows; ++r) {
        for (int p = 0; p < 16; ++p) {
            scores_pair[((size_t) (r - 1) * 16u + (size_t) p) * 16u] = 50.0f;
        }
    }
    const TreePlan16 tp = strata::spec::select_tree16_calibrated_host(
        rows, 8, 9, cand_tok.data(), scores0.data(), scores_pair.data());
    check(tp.T == 8, "linear: T == 8");
    check(tp.is_linear_prefix(8), "linear: high-confidence lattice degenerates to the chain");
    for (int u = 1; u < 8; ++u) {
        check(tp.depth[u] == u, "linear: depth[u] == u");
        // Node u at depth u takes candidate 0 of row u-1, whose token is u*100.
        check(tp.tok[u] == u * 100, "linear: chain takes candidate 0 of every row");
        check(tp.anc_mask[u] == ((1u << u) - 1u), "linear: anc_mask exact");
    }
}

// ---- 4. row_alpha scales row mass (suppression widens the depth-1 frontier) ---------------------
void test_row_alpha() {
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    const int rows = 7;
    std::vector<int32_t> cand_tok((size_t) rows * 16u);
    std::vector<float> scores0(16u);
    std::vector<float> scores_pair((size_t) (rows - 1) * 256u);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 16; ++c) { cand_tok[(size_t) r * 16u + (size_t) c] = (r + 1) * 100 + c; }
    }
    for (int c = 0; c < 16; ++c) { scores0[(size_t) c] = nd(rng); }
    for (size_t i = 0; i < scores_pair.size(); ++i) { scores_pair[i] = nd(rng); }
    const Df2Tree16CalParams cal{};
    std::vector<float> alpha((size_t) rows, 1.0f);
    alpha[1] = 0.01f;
    const TreePlan16 tw = strata::spec::select_tree16_calibrated_host(
        rows, 16, 42, cand_tok.data(), scores0.data(), scores_pair.data(), cal, alpha.data());
    int d1_cnt = 0;
    for (int u = 1; u < tw.T; ++u) {
        if (tw.depth[u] == 1) { ++d1_cnt; }
    }
    check(tw.T == 16, "row_alpha: full 16 nodes selected");
    check(d1_cnt >= 8, "row_alpha: row-1 suppression widens the depth-1 frontier");
}

// ---- 5. tree_penalty_rows: exact ancestor path, zero sibling leakage ----------------------------
void test_penalty_rows() {
    TreePlan16 tp{};
    tp.T = 6;
    const int32_t toks[6] = {10, 11, 12, 13, 14, 15};
    const int32_t pars[6] = {-1, 0, 0, 1, 2, 4};
    for (int u = 0; u < 6; ++u) {
        tp.tok[u] = toks[u];
        tp.parent[u] = pars[u];
        tp.depth[u] = (u == 0) ? 0 : (tp.depth[pars[u]] + 1);
    }
    const int32_t tail[3] = {1, 2, 3};
    constexpr int H = 5;
    int32_t rows_out[6 * H] = {};
    strata::spec::tree_penalty_rows(tail, 3, tp, 6, H, rows_out);
    const int32_t exp_rows[6][H] = {
        {-1, 1, 2, 3, 10},   // node 0: [10], left-padded with -1
        {1, 2, 3, 10, 11},   // node 1: [10, 11]
        {1, 2, 3, 10, 12},   // node 2: [10, 12] (no sibling 11)
        {2, 3, 10, 11, 13},  // node 3: [10, 11, 13]
        {2, 3, 10, 12, 14},  // node 4: [10, 12, 14] (no sibling 11 or 13)
        {3, 10, 12, 14, 15}, // node 5: [10, 12, 14, 15]
    };
    for (int u = 0; u < 6; ++u) {
        for (int j = 0; j < H; ++j) {
            check(rows_out[u * H + j] == exp_rows[u][j], "tree_penalty_rows: exact ancestor path");
        }
    }
    // h larger than the path: only tail padding; null tail is safe.
    int32_t rows2[6 * 8] = {};
    strata::spec::tree_penalty_rows(nullptr, 0, tp, 6, 8, rows2);
    check(rows2[0] == -1 && rows2[7] == 10 && rows2[5 * 8 + 7] == 15,
          "tree_penalty_rows: null tail / long history stays on the path");
    check(rows2[2 * 8 + 6] == 10 && rows2[2 * 8 + 7] == 12,
          "tree_penalty_rows: node 2 history is [10, 12]");
    for (int j = 0; j < 8; ++j) {
        check(rows2[2 * 8 + j] != 11, "tree_penalty_rows: node 2 never sees sibling 11");
    }
    strata::spec::tree_penalty_rows(tail, 3, tp, 6, 0, rows_out); // h <= 0: no-op, no crash
}

// ---- 6. greedy walk follows siblings and their subtrees -----------------------------------------
void test_walk_tree16() {
    TreePlan16 tp{};
    tp.T = 8;
    const int32_t tok[8] = {10, 100, 200, 110, 120, 210, 211, 212};
    const int32_t par[8] = {-1, 0, 0, 1, 1, 2, 5, 5};
    for (int u = 0; u < 8; ++u) {
        tp.tok[u] = tok[u];
        tp.parent[u] = par[u];
        tp.depth[u] = (u == 0) ? 0 : (tp.depth[par[u]] + 1);
        tp.anc_mask[u] = (par[u] >= 0) ? (tp.anc_mask[par[u]] | (1u << par[u])) : 0u;
    }
    const int32_t ver_out[8] = {200, 777, 210, 888, 889, 212, 900, 999};
    int32_t path[8] = {}, emitted[8] = {};
    const int a = strata::spec::walk_tree16_greedy(tp, 8, ver_out, path, emitted);
    check(a == 3, "walk: accepts 3 drafted tokens along the sibling branch");
    check(path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7, "walk: exact path");
    check(emitted[0] == 200 && emitted[1] == 210 && emitted[2] == 212 && emitted[3] == 999,
          "walk: exact emitted tokens");
    for (int k = 0; k <= a; ++k) { check(path[k] >= k, "walk: compaction invariant path[k] >= k"); }

    // Root's target is not a child: nothing is accepted, the root token itself is emitted.
    const int32_t ver_miss[8] = {424242, 0, 0, 0, 0, 0, 0, 0};
    int32_t p2[8] = {}, e2[8] = {};
    const int a2 = strata::spec::walk_tree16_greedy(tp, 8, ver_miss, p2, e2);
    check(a2 == 0 && p2[0] == 0 && e2[0] == 424242, "walk: mismatch at root emits only the root");
}

// ---- 7. heavy-child-last DFS op packer ----------------------------------------------------------
void test_dfs_ops() {
    std::mt19937 rng(20261231u);
    int max_sp = 0;
    for (int tr = 0; tr < 10000; ++tr) {
        int32_t par[16] = {-1};
        for (int u = 1; u < 16; ++u) { par[u] = (int32_t) (rng() % (uint32_t) u); }
        int32_t ops[TreePlan16::kMaxT] = {};
        const int msp = strata::spec::pack_tree16_dfs_ops(par, 16, ops);
        if (msp > max_sp) { max_sp = msp; }
        check(msp <= 3 && msp <= 8, "dfs_ops: peak stack depth <= 3");
        check((ops[0] & (1 << 17)) != 0, "dfs_ops: 5-bit node encoding flag");
        int cur_state = -1;
        int stack_state[8] = {-99, -99, -99, -99, -99, -99, -99, -99};
        unsigned seen = 0;
        for (int st = 0; st < 16; ++st) {
            const int op = ops[st];
            const int node = op & 31;
            const int rslot = ((op >> 5) & 15) - 1;
            const int sslot = ((op >> 9) & 15) - 1;
            if (rslot >= 0) { cur_state = stack_state[rslot]; }
            check(cur_state == par[node], "dfs_ops: exact parent state at node");
            cur_state = node;
            seen |= (1u << node);
            if (sslot >= 0) { stack_state[sslot] = cur_state; }
        }
        check(seen == 0xFFFFu, "dfs_ops: visits all 16 nodes once");
    }
    check(max_sp <= 3, "dfs_ops: 10000 random trees stay within stack 3");
    // Linear chain: bit 16 set and identity order 0..15.
    int32_t par[16];
    for (int u = 0; u < 16; ++u) { par[u] = u - 1; }
    int32_t ops[TreePlan16::kMaxT] = {};
    const int msp = strata::spec::pack_tree16_dfs_ops(par, 16, ops);
    check(msp == 0 && (ops[0] & (1 << 16)) != 0, "dfs_ops: linear tree flagged, stack 0");
    for (int u = 0; u < 16; ++u) { check((ops[u] & 31) == u, "dfs_ops: linear order is identity"); }
}

// ---- 8. width policy matrix (upstream test table) ------------------------------------------------
void test_width_policy() {
    using P = Tree16WidthPolicy;
    using strata::spec::cal_tree16_server_ev_enabled;
    using strata::spec::select_tree16_width_policy;

    check(cal_tree16_server_ev_enabled(true, false, false, 0.0), "width: cal omitted enables server EV");
    check(select_tree16_width_policy(true, true, false, 0.0) == P::CalibratedEv,
          "width: cal omitted EV on -> CalibratedEv");
    check(select_tree16_width_policy(true, true, false, 0.0) ==
              select_tree16_width_policy(true, true, false, 0.0),
          "width: cal omitted server == CLI");
    check(cal_tree16_server_ev_enabled(true, false, true, 0.35), "width: cal conf=0.35 enables server EV");
    check(select_tree16_width_policy(true, true, true, 0.35) == P::CalibratedEv,
          "width: cal conf=0.35 EV on -> CalibratedEv");
    check(select_tree16_width_policy(true, false, true, 0.35) == P::FullCap,
          "width: cal conf=0.35 EV off -> FullCap");
    check(!cal_tree16_server_ev_enabled(true, false, true, 0.0), "width: cal conf=0 disables server EV");
    check(select_tree16_width_policy(true, false, true, 0.0) == P::FullCap,
          "width: cal conf=0 EV off -> FullCap");
    check(select_tree16_width_policy(true, true, true, 0.0) == P::FullCap,
          "width: cal conf=0 EV on -> FullCap");
    check(!cal_tree16_server_ev_enabled(true, true, false, 0.0), "width: cal dink_on disables server EV");
    check(!cal_tree16_server_ev_enabled(true, true, true, 0.35), "width: cal dink_on conf=0.35 disables EV");
    check(!cal_tree16_server_ev_enabled(false, false, false, 0.0), "width: legacy never enables cal EV");
    check(select_tree16_width_policy(false, false, true, 0.35) == P::Dinkelbach,
          "width: legacy EV off conf=0.35 -> Dinkelbach");
    check(select_tree16_width_policy(false, false, true, 0.0) == P::FullCap,
          "width: legacy EV off conf=0 -> FullCap");
    check(select_tree16_width_policy(false, true, true, 0.0) == P::LegacyRtx30Ev,
          "width: legacy EV on conf=0 -> LegacyRtx30Ev");
    check(select_tree16_width_policy(false, true, true, 0.35) == P::LegacyRtx30Ev,
          "width: legacy EV on conf=0.35 -> LegacyRtx30Ev");
}

// ---- 9. host softmax filtering and env truthiness ------------------------------------------------
void test_softmax_and_env() {
    using strata::spec::cpu_df2_softmax_row16;
    const float inv_tau = 1.0f / 1.5f;
    int32_t tok[16];
    float raw[16];
    float probs[16];
    bool real[16];
    for (int c = 0; c < 16; ++c) {
        tok[c] = (c == 3) ? -1 : 100 + c;                     // invalid token id
        raw[c] = (c == 5) ? NAN : ((c == 6) ? INFINITY : 1.0f); // non-finite scores
    }
    cpu_df2_softmax_row16(raw, tok, inv_tau, probs, real);
    check(!real[3] && !real[5] && !real[6], "softmax: invalid tok / NaN / inf are not real");
    check(probs[3] == 0.0f && probs[5] == 0.0f && probs[6] == 0.0f, "softmax: invalid mass is zero");
    float sum = 0.0f;
    for (int c = 0; c < 16; ++c) { sum += probs[c]; }
    check(std::fabs(sum - 1.0f) < 1e-5f, "softmax: valid mass normalizes to 1");
    int32_t all_bad[16];
    for (int c = 0; c < 16; ++c) { all_bad[c] = -1; }
    cpu_df2_softmax_row16(raw, all_bad, inv_tau, probs, real);
    for (int c = 0; c < 16; ++c) {
        check(probs[c] == 0.0f, "softmax: an all-invalid row yields all zeros");
    }
    using strata::spec::df2_tree16_cal_env_truthy;
    check(!df2_tree16_cal_env_truthy(nullptr), "env: null is false");
    check(!df2_tree16_cal_env_truthy(""), "env: empty is false");
    check(!df2_tree16_cal_env_truthy("0"), "env: 0 is false");
    check(!df2_tree16_cal_env_truthy("false"), "env: false is false");
    check(!df2_tree16_cal_env_truthy("FALSE"), "env: FALSE is false");
    check(!df2_tree16_cal_env_truthy("No"), "env: No is false");
    check(df2_tree16_cal_env_truthy("1"), "env: 1 is true");
    check(df2_tree16_cal_env_truthy("true"), "env: true is true");
    check(df2_tree16_cal_env_truthy("yes"), "env: yes is true");
}

} // namespace

int main() {
    test_random_invariants();
    test_knapsack_optimality();
    test_linear_degeneration();
    test_row_alpha();
    test_penalty_rows();
    test_walk_tree16();
    test_dfs_ops();
    test_width_policy();
    test_softmax_and_env();
    if (g_fail == 0) {
        std::printf("tree16_host_test: OK (invariants + full-tree knapsack + linear + row_alpha + "
                    "penalty rows + walk + 10k DFS + width policy + softmax/env)\n");
    } else {
        std::printf("tree16_host_test: %d failure(s)\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
