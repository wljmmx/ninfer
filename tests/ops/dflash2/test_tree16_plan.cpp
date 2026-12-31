// Host gate for the DFlash2 Tree-16 plan contract used by the drafter's T16-B tree mode.
//
// Pure host code, no CUDA and no model: it pins the mapping from the GPU selector's fixed slot
// output (`df2_select_tree16_calibrated`: 16 best-first slots plus sentinel) to a `TreePlan16`, and
// the derived best-spine chain that a chain-only verifier could consume while the real tree verify
// (T16-C..F) is still being built. The selector itself is covered by src/ops/dflash2/tree16_host_test.cpp.
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra -I src/ops/dflash2 tests/ops/dflash2/test_tree16_plan.cpp -o tree16_plan_test
//   ./tree16_plan_test
// Registered by the lead in tests/ops/tests.cmake (out of this task's write scope), e.g.:
//   ninfer_add_op_test(ninfer_tree16_plan_test
//     SOURCES "${CMAKE_CURRENT_LIST_DIR}/dflash2/test_tree16_plan.cpp"
//     LIBRARIES ninfer_ops)
#include "ops/dflash2/dflash2_tree16.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using strata::spec::Df2Tree16CalParams;
using strata::spec::TreePlan16;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// What the GPU selector writes: slots 0..budget-1. Slots at and after the last admitted node carry
// the upstream sentinel (depth = rows, parent = 0, reach = 0, anc = 1, tok = anchor).
struct GpuSlots {
    int rows = 0;
    int budget = 0;
    std::int32_t tok[16] = {};
    std::int32_t parent[16] = {};
    std::int32_t depth[16] = {};
    std::uint32_t anc_mask[16] = {};
    float reach[16] = {};
};

GpuSlots slots_from_plan(const TreePlan16& plan, int rows, int budget) {
    GpuSlots s;
    s.rows = rows;
    s.budget = budget;
    for (int u = 0; u < budget; ++u) { s.tok[u] = plan.tok[0]; }
    for (int u = 0; u < plan.T && u < budget; ++u) {
        s.tok[u] = plan.tok[u];
        s.parent[u] = plan.parent[u];
        s.depth[u] = plan.depth[u];
        s.anc_mask[u] = plan.anc_mask[u];
        s.reach[u] = plan.reach[u];
    }
    for (int u = std::max(1, plan.T); u < budget; ++u) {
        s.tok[u] = plan.tok[0];
        s.parent[u] = 0;
        s.depth[u] = rows;
        s.anc_mask[u] = 1u;
        s.reach[u] = 0.0f;
    }
    return s;
}

TreePlan16 normalize(const GpuSlots& s) {
    return strata::spec::tree16_plan_from_selector_slots(s.rows, s.budget, s.tok, s.parent, s.depth,
                                                         s.anc_mask, s.reach);
}

void random_lattice(std::mt19937& rng, int rows, std::vector<int32_t>& cand_tok,
                    std::vector<float>& scores0, std::vector<float>& scores_pair) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    cand_tok.assign(static_cast<std::size_t>(rows) * 16u, 0);
    scores_pair.assign(static_cast<std::size_t>(rows - 1) * 256u, 0.0f);
    scores0.assign(16u, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 16; ++c) {
            cand_tok[static_cast<std::size_t>(r) * 16u + static_cast<std::size_t>(c)] =
                (r + 1) * 100 + c;
        }
    }
    for (float& x : scores0) { x = nd(rng); }
    for (float& x : scores_pair) { x = nd(rng); }
}

// 1. The GPU slot layout round-trips the host reference plan, including the sentinel tail.
void test_slot_roundtrip() {
    std::mt19937 rng(20261231u);
    for (int trial = 0; trial < 20; ++trial) {
        const int rows = (trial % 3 == 0) ? 14 : 7;
        std::vector<int32_t> cand_tok;
        std::vector<float> scores0, scores_pair;
        random_lattice(rng, rows, cand_tok, scores0, scores_pair);
        const Df2Tree16CalParams cal{};
        // Full budget: the random lattice fills all 16 nodes, so no sentinel is written.
        const TreePlan16 full = strata::spec::select_tree16_calibrated_host(
            rows, 16, 42, cand_tok.data(), scores0.data(), scores_pair.data(), cal, nullptr);
        check(full.T == 16, "roundtrip: full plan has 16 nodes");
        const GpuSlots s_full = slots_from_plan(full, rows, 16);
        const TreePlan16 back = normalize(s_full);
        check(back.T == full.T, "roundtrip: T preserved (full budget)");
        for (int u = 0; u < back.T; ++u) {
            check(back.tok[u] == full.tok[u], "roundtrip: tok preserved");
            check(back.parent[u] == full.parent[u], "roundtrip: parent preserved");
            check(back.depth[u] == full.depth[u], "roundtrip: depth preserved");
            check(back.anc_mask[u] == full.anc_mask[u], "roundtrip: anc_mask preserved");
            check(back.reach[u] == full.reach[u], "roundtrip: reach preserved");
            check(std::fabs(back.draft_p[u] - full.draft_p[u]) <= 1e-5f,
                  "roundtrip: draft_p derived from reach matches");
        }

        // Budget-limited plan: slots after T are the kernel sentinel, slots >= budget were never
        // written (left as garbage here) and must not be read.
        const int budget = 6;
        const TreePlan16 lim = strata::spec::select_tree16_calibrated_host(
            rows, budget, 42, cand_tok.data(), scores0.data(), scores_pair.data(), cal, nullptr);
        check(lim.T == budget, "roundtrip: budget-limited plan fills its budget");
        GpuSlots s_lim = slots_from_plan(lim, rows, budget);
        for (int u = budget; u < 16; ++u) {
            // Garbage past the budget: a valid-looking node that must be ignored because slots < u.
            s_lim.tok[u] = 9999;
            s_lim.parent[u] = 0;
            s_lim.depth[u] = 1;
            s_lim.anc_mask[u] = 1u;
            s_lim.reach[u] = 0.9f;
        }
        const TreePlan16 back_lim = normalize(s_lim);
        check(back_lim.T == lim.T, "roundtrip: T preserved (budget-limited)");
        for (int u = 0; u < back_lim.T; ++u) {
            check(back_lim.tok[u] == lim.tok[u] && back_lim.parent[u] == lim.parent[u],
                  "roundtrip: budget-limited nodes preserved");
        }
    }
}

// 2. Sentinel handling and malformed-slot cutoff.
void test_sentinel_and_cutoff() {
    // Root + one admitted node, then the sentinel; later garbage-looking slots must not be admitted.
    GpuSlots s;
    s.rows = 7;
    s.budget = 16;
    for (int u = 0; u < 16; ++u) {
        s.tok[u] = 500 + u;
        s.parent[u] = u == 0 ? -1 : 0;
        s.depth[u] = u == 0 ? 0 : 1;
        s.anc_mask[u] = u == 0 ? 0u : 1u;
        s.reach[u] = u == 0 ? 1.0f : 0.5f;
    }
    // Slot 1 and 2 are real; slot 3 is the selector sentinel.
    s.tok[3] = s.tok[0];
    s.parent[3] = 0;
    s.depth[3] = s.rows;
    s.anc_mask[3] = 1u;
    s.reach[3] = 0.0f;
    TreePlan16 p = normalize(s);
    check(p.T == 3, "sentinel: plan stops at the first sentinel slot");
    check(p.tok[0] == 500 && p.tok[1] == 501 && p.tok[2] == 502, "sentinel: prefix preserved");

    // No child at all: slot 1 is the sentinel -> T == 1 (anchor only).
    GpuSlots empty;
    empty.rows = 7;
    empty.budget = 16;
    for (int u = 0; u < 16; ++u) {
        empty.tok[u] = 500;
        empty.parent[u] = 0;
        empty.depth[u] = empty.rows;
        empty.anc_mask[u] = 1u;
        empty.reach[u] = 0.0f;
    }
    empty.tok[0] = 500;
    empty.parent[0] = -1;
    empty.depth[0] = 0;
    empty.anc_mask[0] = 0u;
    empty.reach[0] = 1.0f;
    const TreePlan16 e = normalize(empty);
    check(e.T == 1 && e.tok[0] == 500 && e.reach[0] == 1.0f, "sentinel: empty tree is the anchor");
    check(e.parent[0] == -1 && e.depth[0] == 0 && e.anc_mask[0] == 0u, "sentinel: root invariants");

    // A node whose parent is not earlier (bad topology) ends the plan as well.
    GpuSlots bad = s;
    bad.parent[2] = 3;   // parent must be < u
    const TreePlan16 b = normalize(bad);
    check(b.T == 2, "cutoff: non-topological parent cuts the plan");
    // A node deeper than rows cannot be admitted.
    GpuSlots deep = s;
    deep.depth[2] = s.rows + 1;
    const TreePlan16 d = normalize(deep);
    check(d.T == 2, "cutoff: depth beyond rows cuts the plan");

    // A caller-supplied conditional draft probability overrides the derived reach ratio.
    GpuSlots dp = s;
    dp.reach[1] = 0.4f;
    dp.reach[2] = 0.4f;
    float draft_p[16] = {};
    draft_p[1] = 0.4f;
    draft_p[2] = 0.25f;
    const TreePlan16 q = strata::spec::tree16_plan_from_selector_slots(
        dp.rows, dp.budget, dp.tok, dp.parent, dp.depth, dp.anc_mask, dp.reach, draft_p);
    check(q.T == 3, "draft_p: override keeps the plan");
    check(q.draft_p[1] == 0.4f && q.draft_p[2] == 0.25f, "draft_p: explicit values preserved");
    const TreePlan16 r = normalize(dp);
    check(std::fabs(r.draft_p[1] - 0.4f) <= 1e-6f && std::fabs(r.draft_p[2] - 0.4f) <= 1e-6f,
          "draft_p: derived values are reach[u] / reach[parent[u]]");
}

// 3. Best-spine derivation: highest-reach child, ties to the lower index, max_drafts cap.
void test_best_spine() {
    TreePlan16 p{};
    p.T = 8;
    const int32_t tok[8] = {10, 100, 200, 110, 120, 210, 211, 212};
    const int32_t par[8] = {-1, 0, 0, 1, 1, 2, 5, 5};
    const float reach[8] = {1.0f, 0.4f, 0.5f, 0.2f, 0.1f, 0.3f, 0.25f, 0.28f};
    for (int u = 0; u < 8; ++u) {
        p.tok[u] = tok[u];
        p.parent[u] = par[u];
        p.reach[u] = reach[u];
        p.depth[u] = (u == 0) ? 0 : (p.depth[par[u]] + 1);
    }
    int32_t spine[8] = {};
    // Root's best child is 2 (0.5) > 1 (0.4); 2's best child is 5 (0.3) > 4 (0.1);
    // 5's best child is 7 (0.28) > 6 (0.25).
    int n = strata::spec::tree16_best_spine(p, 7, spine);
    check(n == 3, "spine: full path length 3");
    check(spine[0] == 200 && spine[1] == 210 && spine[2] == 212, "spine: exact best-reach path");
    n = strata::spec::tree16_best_spine(p, 2, spine);
    check(n == 2 && spine[0] == 200 && spine[1] == 210, "spine: honors max_drafts");
    n = strata::spec::tree16_best_spine(p, 0, spine);
    check(n == 0, "spine: zero drafts yields an empty spine");

    // Tie on reach: the lower node index wins.
    TreePlan16 tie{};
    tie.T = 3;
    tie.tok[0] = 1;
    tie.parent[0] = -1;
    tie.reach[0] = 1.0f;
    tie.tok[1] = 11;
    tie.parent[1] = 0;
    tie.reach[1] = 0.5f;
    tie.tok[2] = 22;
    tie.parent[2] = 0;
    tie.reach[2] = 0.5f;
    int32_t ts[3] = {};
    n = strata::spec::tree16_best_spine(tie, 2, ts);
    check(n == 1 && ts[0] == 11, "spine: equal-reach siblings break the tie to the lower index");

    // A linear plan's spine is its linear chain, in order.
    std::mt19937 rng(7u);
    std::vector<int32_t> cand_tok;
    std::vector<float> scores0, scores_pair;
    random_lattice(rng, 7, cand_tok, scores0, scores_pair);
    const TreePlan16 plan = strata::spec::select_tree16_calibrated_host(
        7, 8, 3, cand_tok.data(), scores0.data(), scores_pair.data(), Df2Tree16CalParams{}, nullptr);
    if (plan.is_linear_prefix(plan.T)) {
        int32_t s[8] = {};
        const int m = strata::spec::tree16_best_spine(plan, 7, s);
        check(m == plan.T - 1, "spine: linear plan walks the whole chain");
        for (int u = 1; u < plan.T; ++u) { check(s[u - 1] == plan.tok[u], "spine: linear order"); }
    }

    // Random plans: the spine is a proper root path and each step takes the max-reach child.
    for (int trial = 0; trial < 30; ++trial) {
        random_lattice(rng, 7, cand_tok, scores0, scores_pair);
        const TreePlan16 rp = strata::spec::select_tree16_calibrated_host(
            7, 16, 5, cand_tok.data(), scores0.data(), scores_pair.data(), Df2Tree16CalParams{},
            nullptr);
        int32_t rs[16] = {};
        const int len = strata::spec::tree16_best_spine(rp, 7, rs);
        check(len >= 1 && len <= 7, "spine: random plan path length in range");
        int u = 0;
        for (int i = 0; i < len; ++i) {
            int best = -1;
            for (int v = 1; v < rp.T; ++v) {
                if (rp.parent[v] != u) { continue; }
                if (best < 0 || rp.reach[v] > rp.reach[best]) { best = v; }
            }
            check(best >= 0, "spine: every step has a child");
            check(rs[i] == rp.tok[best], "spine: step takes the best-reach child token");
            u = best;
        }
    }
}

} // namespace

int main() {
    test_slot_roundtrip();
    test_sentinel_and_cutoff();
    test_best_spine();
    if (g_fail == 0) {
        std::printf("tree16_plan_test: OK (slot roundtrip + sentinel/cutoff + best spine)\n");
    } else {
        std::printf("tree16_plan_test: %d failure(s)\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
