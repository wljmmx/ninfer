// Host gate for the Tree-16 target-verify frame and attention-visibility contract (T16-C).
//
// Pure host code, no CUDA and no model. It pins:
//   * the mapping from a TreePlan16 (best-first selector order) to the verify frame: ids, cache
//     positions = base + depth (non-monotone in column order), RoPE positions = rope base + depth,
//     per-column visibility band = strict ancestors | self, and the inert tail;
//   * that the visibility band is an ancestor-only attention mask: siblings at equal depth (equal
//     position) are invisible to each other even though a position-causal rule would expose them,
//     and the band matches the existing SpeculativeTree::visibility_bits contract;
//   * the host reference of the device frame builder (selector slot output with sentinel tail);
//   * the greedy-only / FullCap policy gate (non-greedy rows explicitly stay on the chain path).
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2 tests/ops/dflash2/test_tree16_verify_frame.cpp -o tree16_verify_frame_test
//   ./tree16_verify_frame_test
#include "models/common/text_arch/execution/speculative_tree.h"
#include "models/common/text_arch/execution/tree16_verify.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using ninfer::models::text_arch::execution::Tree16VerifyFrame;
using ninfer::models::text_arch::execution::Tree16VerifyGate;
using ninfer::models::text_arch::execution::build_tree16_verify_frame;
using ninfer::models::text_arch::execution::build_tree16_verify_frame_from_selector_slots;
using ninfer::models::text_arch::execution::tree16_verify_gate;
using ninfer::models::text_arch::execution::tree16_verify_gate_reason;
using ninfer::models::text_arch::execution::tree16_visible;
using ninfer::models::text_arch::execution::tree16_visible_matrix;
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

void random_lattice(std::mt19937& rng, int rows, std::vector<int32_t>& cand_tok,
                    std::vector<float>& scores0, std::vector<float>& scores_pair) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    cand_tok.assign(static_cast<std::size_t>(rows) * 16u, 0);
    scores0.assign(16u, 0.0f);
    scores_pair.assign(static_cast<std::size_t>(rows - 1) * 256u, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 16; ++c) {
            cand_tok[static_cast<std::size_t>(r) * 16u + static_cast<std::size_t>(c)] =
                (r + 1) * 100 + c;
        }
    }
    for (float& x : scores0) { x = nd(rng); }
    for (float& x : scores_pair) { x = nd(rng); }
}

// Independent ancestor closure (strict ancestors, node indices) for a plan.
std::uint32_t ancestors_of(const TreePlan16& plan, int u) {
    std::uint32_t mask = 0;
    int cur = plan.parent[u];
    int guard = 0;
    while (cur >= 0 && cur < u && guard++ < 64) {
        mask |= 1u << static_cast<unsigned>(cur);
        cur = plan.parent[cur];
    }
    return mask;
}

// 1. A chain plan degenerates to the existing causal-prefix contract.
void test_chain_degeneration() {
    const int rows = 7;
    std::vector<int32_t> cand_tok(static_cast<std::size_t>(rows) * 16u, 0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 16; ++c) {
            cand_tok[static_cast<std::size_t>(r) * 16u + static_cast<std::size_t>(c)] =
                (r + 1) * 100 + c;
        }
    }
    std::vector<float> scores0(16u, -50.0f);
    std::vector<float> scores_pair(static_cast<std::size_t>(rows - 1) * 256u, -50.0f);
    scores0[0] = 50.0f;
    for (int r = 1; r < rows; ++r) {
        for (int p = 0; p < 16; ++p) {
            scores_pair[(static_cast<std::size_t>(r - 1) * 16u + static_cast<std::size_t>(p)) * 16u] =
                50.0f;
        }
    }
    const TreePlan16 plan = strata::spec::select_tree16_calibrated_host(
        rows, 8, 9, cand_tok.data(), scores0.data(), scores_pair.data());
    check(plan.T == 8 && plan.is_linear_prefix(8), "chain: selector yields the linear prefix");
    const Tree16VerifyFrame frame = build_tree16_verify_frame(plan, 8, 1000, 5000);
    check(frame.columns == 8 && frame.T == 8, "chain: frame width/count");
    for (int u = 0; u < 8; ++u) {
        check(frame.ids[u] == plan.tok[u], "chain: ids are plan tokens");
        check(frame.cache_positions[u] == 1000 + u, "chain: cache position = base + depth");
        check(frame.rope_positions[u] == 5000 + u, "chain: rope position = rope base + depth");
        const std::uint32_t expected = (1u << static_cast<unsigned>(u + 1)) - 1u;
        check(frame.visible[u] == expected, "chain: visibility is the causal prefix [0..u]");
        for (int c = 0; c < 8; ++c) {
            // On a chain, the ancestor band equals the position-causal rule c <= u.
            check(tree16_visible(frame, u, c) == (c <= u),
                  "chain: ancestor band equals position-causal prefix");
        }
    }
    std::uint8_t matrix[64] = {};
    tree16_visible_matrix(frame, matrix);
    for (int u = 0; u < 8; ++u) {
        for (int c = 0; c < 8; ++c) {
            check(matrix[u * 8 + c] == (c <= u ? 1u : 0u), "chain: dense matrix matches");
        }
    }
}

// 2. A branching plan: positions are not monotone, and same-depth siblings (same position) must not
//    see each other even though a position-causal rule would expose them.
void test_branching_mask() {
    TreePlan16 plan{};
    plan.T = 4;
    const int32_t tok[4] = {10, 100, 200, 101};
    const int32_t par[4] = {-1, 0, 1, 0};
    for (int u = 0; u < 4; ++u) {
        plan.tok[u] = tok[u];
        plan.parent[u] = par[u];
        plan.depth[u] = (u == 0) ? 0 : (plan.depth[par[u]] + 1);
        plan.anc_mask[u] = ancestors_of(plan, u);
        plan.reach[u] = 0.5f;
    }
    // Node 2 (depth 2) precedes node 3 (depth 1) in best-first order.
    const Tree16VerifyFrame frame = build_tree16_verify_frame(plan, 8, 100, 900);
    check(frame.T == 4 && frame.columns == 8, "branch: T/columns");
    check(frame.cache_positions[0] == 100 && frame.cache_positions[1] == 101 &&
              frame.cache_positions[2] == 102 && frame.cache_positions[3] == 101,
          "branch: positions = base + depth");
    check(frame.rope_positions[2] == 902 && frame.rope_positions[3] == 901,
          "branch: rope positions = rope base + depth");
    check(frame.cache_positions[2] > frame.cache_positions[3],
          "branch: non-monotone positions (best-first order)");
    check(frame.visible[0] == 0x1u, "branch: anchor sees only itself in-tree");
    check(frame.visible[1] == 0x3u, "branch: node 1 sees anchor + self");
    check(frame.visible[2] == 0x7u, "branch: node 2 sees anchor, parent 1, self");
    check(frame.visible[3] == 0x9u, "branch: node 3 sees anchor + self only");

    // Siblings 1 and 3 share depth 1 and the same cache position; neither may read the other.
    check(frame.cache_positions[1] == frame.cache_positions[3], "branch: siblings share a position");
    check(!tree16_visible(frame, 3, 1) && !tree16_visible(frame, 1, 3),
          "branch: same-depth siblings are invisible to each other");
    // A pure position-causal rule would expose them (and the depth-2 node would read sibling 3).
    const auto position_causal = [&](int u, int c) {
        return frame.cache_positions[c] <= frame.cache_positions[u];
    };
    check(position_causal(3, 1) && !tree16_visible(frame, 3, 1),
          "branch: position-causal leaks sibling 1 into node 3; band forbids it");
    check(position_causal(2, 3) && !tree16_visible(frame, 2, 3),
          "branch: position-causal leaks sibling 3 into node 2; band forbids it");
    // Node 2 may read its ancestor 1 and anchor 0; node 3 must not read node 2.
    check(tree16_visible(frame, 2, 0) && tree16_visible(frame, 2, 1) &&
              tree16_visible(frame, 2, 2) && !tree16_visible(frame, 2, 3),
          "branch: node 2 visibility set");
    check(tree16_visible(frame, 3, 0) && tree16_visible(frame, 3, 3) &&
              !tree16_visible(frame, 3, 1) && !tree16_visible(frame, 3, 2),
          "branch: node 3 visibility set");
    // Tail columns are inert and never visible.
    for (int u = 0; u < 4; ++u) {
        for (int c = 4; c < 8; ++c) {
            check(!tree16_visible(frame, u, c), "branch: tail columns are never visible");
        }
    }
    check(frame.ids[4] == tok[0] && frame.cache_positions[4] == frame.cache_positions[3] &&
              frame.rope_positions[4] == frame.rope_positions[3] && frame.visible[4] == 0u,
          "branch: inert tail repeats last live position and carries no visibility");
    std::uint8_t matrix[16] = {};
    tree16_visible_matrix(frame, matrix);
    const std::uint8_t expected[16] = {1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1};
    for (int i = 0; i < 16; ++i) { check(matrix[i] == expected[i], "branch: dense mask exact"); }
}

// 3. Random selector plans: band == ancestor closure | self, positions == base + depth, matches
//    SpeculativeTree::visibility_bits, siblings invisible, transitivity, non-monotone observed.
void test_random_selector_plans() {
    std::mt19937 rng(20261231u);
    int non_monotone_plans = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const int rows = (trial % 3 == 0) ? 14 : 7;
        std::vector<int32_t> cand_tok;
        std::vector<float> scores0, scores_pair;
        random_lattice(rng, rows, cand_tok, scores0, scores_pair);
        const int budget = (trial % 4 == 0) ? 8 : 16;
        const TreePlan16 plan = strata::spec::select_tree16_calibrated_host(
            rows, budget, 42, cand_tok.data(), scores0.data(), scores_pair.data(),
            Df2Tree16CalParams{}, nullptr);
        const int base = 300 + trial;
        const int rope = 5000 + 2 * trial;
        const int columns = 16;
        const Tree16VerifyFrame frame = build_tree16_verify_frame(plan, columns, base, rope);
        check(frame.columns == columns, "random: columns preserved");
        check(frame.T == std::min(plan.T, columns), "random: T = min(plan.T, columns)");
        bool non_monotone = false;
        for (int u = 0; u < frame.T; ++u) {
            const std::uint32_t expected =
                (ancestors_of(plan, u) | (1u << static_cast<unsigned>(u))) &
                ((frame.T >= 32) ? 0xffffffffu : ((1u << static_cast<unsigned>(frame.T)) - 1u));
            check(frame.visible[u] == expected, "random: visible = ancestors | self");
            check(frame.ids[u] == plan.tok[u], "random: ids follow node order");
            check(frame.cache_positions[u] == base + plan.depth[u], "random: cache pos = base+depth");
            check(frame.rope_positions[u] == rope + plan.depth[u], "random: rope pos");
            check(u == 0 || frame.visible[u] != 0u, "random: live nodes are never invisible");
            if (u > 0 && u < frame.T - 1 && frame.cache_positions[u] > frame.cache_positions[u + 1]) {
                non_monotone = true;
            }
            // Siblings are never visible to each other.
            for (int v = u + 1; v < frame.T; ++v) {
                if (plan.parent[v] == plan.parent[u]) {
                    check(!tree16_visible(frame, u, v) && !tree16_visible(frame, v, u),
                          "random: siblings invisible");
                }
            }
            // Transitivity of ancestor visibility: c visible to u and u visible to w => c visible to w.
            for (int c = 0; c < frame.T; ++c) {
                if (!tree16_visible(frame, u, c)) { continue; }
                for (int w = 0; w < frame.T; ++w) {
                    if (tree16_visible(frame, w, u)) {
                        check(tree16_visible(frame, w, c), "random: ancestor visibility transitive");
                    }
                }
            }
        }
        for (int u = 0; u < frame.T; ++u) {
            for (int c = 0; c < frame.columns; ++c) {
                if (c >= frame.T) { check(!tree16_visible(frame, u, c), "random: tail invisible"); }
            }
        }
        if (non_monotone) { ++non_monotone_plans; }
        // Cross-check against the repository's existing SpeculativeTree visibility contract.
        if (frame.T <= 64) {
            ninfer::models::text_arch::execution::SpeculativeTree st;
            st.parent.assign(plan.parent, plan.parent + frame.T);
            st.path_probability.assign(static_cast<std::size_t>(frame.T), 1.0f);
            const auto bits = st.visibility_bits();
            check(bits.size() == static_cast<std::size_t>(frame.T), "random: SpeculativeTree bits");
            for (int u = 0; u < frame.T; ++u) {
                const std::uint64_t want =
                    static_cast<std::uint64_t>(frame.visible[u]) &
                    ((frame.T >= 32) ? 0xffffffffull
                                     : ((1ull << static_cast<unsigned>(frame.T)) - 1ull));
                check(bits[static_cast<std::size_t>(u)] == want,
                      "random: band matches SpeculativeTree::visibility_bits");
            }
        }
    }
    check(non_monotone_plans > 0, "random: some selector plans have non-monotone positions");
}

// 4. Width clamping and inert tail.
void test_width_clamp_and_tail() {
    TreePlan16 plan{};
    plan.T = 5;
    const int32_t tok[5] = {7, 70, 71, 72, 73};
    const int32_t par[5] = {-1, 0, 0, 1, 2};
    for (int u = 0; u < 5; ++u) {
        plan.tok[u] = tok[u];
        plan.parent[u] = par[u];
        plan.depth[u] = (u == 0) ? 0 : (plan.depth[par[u]] + 1);
        plan.anc_mask[u] = ancestors_of(plan, u);
    }
    const Tree16VerifyFrame wide = build_tree16_verify_frame(plan, 9, 10, 20);
    check(wide.columns == 9 && wide.T == 5, "tail: T/columns");
    for (int u = 5; u < 9; ++u) {
        check(wide.ids[u] == tok[0], "tail: id is anchor");
        check(wide.cache_positions[u] == 10 + plan.depth[4], "tail: last live cache position");
        check(wide.rope_positions[u] == 20 + plan.depth[4], "tail: last live rope position");
        check(wide.visible[u] == 0u, "tail: no visibility");
    }
    // Clamp to fewer columns than the plan: T shrinks and the band is masked to live columns.
    const Tree16VerifyFrame narrow = build_tree16_verify_frame(plan, 3, 10, 20);
    check(narrow.columns == 3 && narrow.T == 3, "clamp: T = columns");
    for (int u = 0; u < 3; ++u) {
        check((narrow.visible[u] >> 3) == 0u, "clamp: visibility bits past T are cleared");
    }
    for (int u = 0; u < 5; ++u) {
        for (int c = wide.T; c < wide.columns; ++c) {
            check(!tree16_visible(wide, u, c), "tail: invisible");
        }
    }
}

// 5. Host reference of the device builder: fixed selector slots with sentinel/garbage tail.
void test_selector_slot_reference() {
    std::mt19937 rng(77u);
    for (int trial = 0; trial < 10; ++trial) {
        const int rows = 7;
        std::vector<int32_t> cand_tok;
        std::vector<float> scores0, scores_pair;
        random_lattice(rng, rows, cand_tok, scores0, scores_pair);
        const TreePlan16 plan = strata::spec::select_tree16_calibrated_host(
            rows, 16, 42, cand_tok.data(), scores0.data(), scores_pair.data(),
            Df2Tree16CalParams{}, nullptr);
        const int budget = 16;
        int32_t tok[16] = {}, par[16] = {}, dep[16] = {};
        std::uint32_t anc[16] = {};
        float reach[16] = {};
        for (int u = 0; u < budget; ++u) {
            tok[u] = plan.tok[0];
            par[u] = 0;
            dep[u] = rows;
            anc[u] = 1u;
            reach[u] = 0.0f;
        }
        for (int u = 0; u < plan.T && u < budget; ++u) {
            tok[u] = plan.tok[u];
            par[u] = plan.parent[u];
            dep[u] = plan.depth[u];
            anc[u] = plan.anc_mask[u];
            reach[u] = plan.reach[u];
        }
        const Tree16VerifyFrame from_slots = build_tree16_verify_frame_from_selector_slots(
            rows, budget, tok, par, dep, anc, reach, 16, 1000, 6000);
        const Tree16VerifyFrame direct = build_tree16_verify_frame(plan, 16, 1000, 6000);
        check(from_slots.T == direct.T && from_slots.columns == direct.columns,
              "slots: T/columns match");
        for (int u = 0; u < direct.columns; ++u) {
            check(from_slots.ids[u] == direct.ids[u], "slots: ids match");
            check(from_slots.cache_positions[u] == direct.cache_positions[u],
                  "slots: cache positions match");
            check(from_slots.rope_positions[u] == direct.rope_positions[u],
                  "slots: rope positions match");
            check(from_slots.visible[u] == direct.visible[u], "slots: visible matches");
        }
    }

    // Sentinel cutoff at slot 3 with valid-looking garbage after it: the plan ends at the first
    // sentinel, matching the device builder's admitted-node prefix rule.
    int32_t tok[8] = {55, 56, 57, 55, 60, 61, 62, 63};
    int32_t par[8] = {-1, 0, 1, 0, 0, 0, 0, 0};
    int32_t dep[8] = {0, 1, 2, 7, 1, 1, 1, 1};
    std::uint32_t anc[8] = {0, 1, 3, 1, 1, 1, 1, 1};
    float reach[8] = {1.0f, 0.5f, 0.25f, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f};
    const Tree16VerifyFrame frame = build_tree16_verify_frame_from_selector_slots(
        7, 8, tok, par, dep, anc, reach, 8, 100, 900);
    check(frame.T == 3, "slots: sentinel cutoff");
    check(frame.ids[2] == 57 && frame.cache_positions[2] == 102, "slots: prefix values");
    check(frame.ids[3] == 55 && frame.cache_positions[3] == 102 && frame.visible[3] == 0u,
          "slots: tail after sentinel");

    // Budget-limited: slots beyond the budget are not read.
    const Tree16VerifyFrame limited = build_tree16_verify_frame_from_selector_slots(
        7, 5, tok, par, dep, anc, reach, 8, 100, 900);
    check(limited.T == 3 && limited.columns == 8, "slots: budget-limited T and width");
    check(limited.ids[5] == 55 && limited.visible[5] == 0u, "slots: budget tail");
}

// 6. Policy gate: default-off, greedy-only, no grammar, FullCap.
void test_gate() {
    using G = Tree16VerifyGate;
    check(tree16_verify_gate(false, true, false, true) == G::EnvOff, "gate: env off");
    check(tree16_verify_gate(true, false, false, true) == G::NonGreedy,
          "gate: non-greedy rows exit to chain");
    check(tree16_verify_gate(true, true, true, true) == G::GrammarMasked,
          "gate: grammar-masked rows exit to chain");
    check(tree16_verify_gate(true, true, false, false) == G::TooWide,
          "gate: plan too wide exits to chain");
    check(tree16_verify_gate(true, true, false, true) == G::Ready, "gate: ready");
    // Dense-only path: QSA/indexed attention layers and non-BF16 dense KV stay on the chain.
    check(tree16_verify_gate(true, true, false, true, true) == G::IndexedAttention,
          "gate: indexed (QSA) attention exits to chain");
    check(tree16_verify_gate(true, true, false, true, false, false) == G::KvStorageUnsupported,
          "gate: non-BF16 dense KV exits to chain");
    check(tree16_verify_gate(true, true, false, true, false, true) == G::Ready,
          "gate: dense BF16 ready");
    check(tree16_verify_gate(true, true, false, true, false, true, true) == G::GdnStateUnsupported,
          "gate: GDN/linear-attention layers exit to chain");
    check(tree16_verify_gate(true, true, false, true, false, true, false, true) ==
              G::PleUnsupported,
          "gate: PLE models exit to chain");
    check(tree16_verify_gate(true, true, false, true, false, true, true, true) ==
              G::GdnStateUnsupported,
          "gate: GDN precedes PLE");
    // Capability flags: with the per-node kernels wired, a real pack passes the same gates.
    check(tree16_verify_gate(true, true, false, true, true, true, true, true, true, true, true) ==
              G::Ready,
          "gate: indexed + GDN + PLE ready when all per-node kernels are wired");
    check(tree16_verify_gate(true, true, false, true, false, true, true, true, false, false,
                             false) == G::GdnStateUnsupported,
          "gate: GDN still chain without its per-node kernel");
    check(tree16_verify_gate(true, true, false, true, true, true, false, false, false, false,
                             false) == G::IndexedAttention,
          "gate: QSA still chain without its tree-aware path");
    check(tree16_verify_gate(false, true, false, true, true, false) == G::EnvOff,
          "gate: env off precedes capability gates");
    check(tree16_verify_gate(true, true, false, true, true, false) == G::IndexedAttention,
          "gate: indexed precedes KV storage");
    check(tree16_verify_gate_reason(G::NonGreedy) != nullptr &&
              tree16_verify_gate_reason(G::Ready) != nullptr &&
              tree16_verify_gate_reason(G::IndexedAttention) != nullptr &&
              tree16_verify_gate_reason(G::KvStorageUnsupported) != nullptr,
          "gate: reasons available");
}

} // namespace

int main() {
    test_chain_degeneration();
    test_branching_mask();
    test_random_selector_plans();
    test_width_clamp_and_tail();
    test_selector_slot_reference();
    test_gate();
    if (g_fail == 0) {
        std::printf("tree16_verify_frame_test: OK (chain + branching mask + non-monotone positions + "
                    "random bands + SpeculativeTree parity + tail/clamp + slots ref + gate)\n");
    } else {
        std::printf("tree16_verify_frame_test: %d failure(s)\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
