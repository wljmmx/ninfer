// Host gate for the Tree-16 T16-D per-node state contract (tree16_state.h).
//
// Pure host code, no CUDA and no model. It pins:
//   * the exact Qwen4-35B-A3B 16-column VRAM scratch budget (KV columns, GDN 4-copy DFS state,
//     PLE 4-copy history) for C1/C4/C8 and the layer-local KV variant, and that the plan never
//     requests host RAM or SSD bytes (three-tier invariant: tree intermediates are VRAM-only);
//   * the DFS schedule decode against strata::spec::pack_tree16_dfs_ops: exhaustive over every
//     increasing tree up to 8 nodes and random trees up to 16 nodes, replaying symbolic states to
//     prove each node runs on its parent's post-state and that at most 3 saved slots are live;
//   * the greedy tree accept helper against strata::spec::walk_tree16_greedy (branching trees,
//     sibling ordering, root mismatch, chain degeneration, active_T cap, commit positions);
//   * the policy/budget gate: non-greedy/grammar/env-off/too-wide stay on the chain verifier, and
//     scratch beyond the headroom above the [1200, 1300] MiB band declines tree verify.
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2 tests/ops/dflash2/test_tree16_state.cpp -o tree16_state_test
//   ./tree16_state_test
#include "models/common/text_arch/execution/tree16_state.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using ninfer::models::text_arch::execution::Tree16DfsStep;
using ninfer::models::text_arch::execution::Tree16GreedyAccept;
using ninfer::models::text_arch::execution::Tree16DenseKeyPlan;
using ninfer::models::text_arch::execution::Tree16CaptureRoundFacts;
using ninfer::models::text_arch::execution::Tree16ProposalRoundFacts;
using ninfer::models::text_arch::execution::Tree16PleHistorySource;
using ninfer::models::text_arch::execution::Tree16RoundReadiness;
using ninfer::models::text_arch::execution::Tree16StateGate;
using ninfer::models::text_arch::execution::Tree16StateGeometry;
using ninfer::models::text_arch::execution::Tree16StatePlan;
using ninfer::models::text_arch::execution::Tree16VerifyFrame;
using ninfer::models::text_arch::execution::Tree16VerifyGate;
using ninfer::models::text_arch::execution::Tree16VerifyModelFacts;
using ninfer::models::text_arch::execution::build_tree16_verify_frame;
using ninfer::models::text_arch::execution::kTree16StateCopies;
using ninfer::models::text_arch::execution::plan_tree16_state;
using ninfer::models::text_arch::execution::tree16_build_dfs_schedule;
using ninfer::models::text_arch::execution::tree16_dense_key_plan;
using ninfer::models::text_arch::execution::tree16_dfs_stack_bound;
using ninfer::models::text_arch::execution::tree16_greedy_accept;
using ninfer::models::text_arch::execution::tree16_attention_kv_supported;
using ninfer::models::text_arch::execution::tree16_capture_bypass_eligible;
using ninfer::models::text_arch::execution::tree16_proposal_selector_allowed;
using ninfer::models::text_arch::execution::tree16_env_default_on_value;
using ninfer::models::text_arch::execution::tree16_qsa_dense_subset_supported;
using ninfer::models::text_arch::execution::tree16_qsa_dense_subset_visible_limit;
using ninfer::models::text_arch::execution::tree16_streamed_qsa_device_ready;
using ninfer::models::text_arch::execution::tree16_streamed_qsa_tree_supported;
using ninfer::models::text_arch::execution::tree16_ple_history_sources;
using ninfer::models::text_arch::execution::tree16_qwen4_35b_state_geometry;
using ninfer::models::text_arch::execution::tree16_round_readiness;
using ninfer::models::text_arch::execution::tree16_scratch_fits;
using ninfer::models::text_arch::execution::tree16_selected_hidden_column;
using ninfer::models::text_arch::execution::tree16_state_gate;
using ninfer::models::text_arch::execution::tree16_state_gate_reason;
using ninfer::models::text_arch::execution::tree16_tier_request;
using ninfer::models::text_arch::execution::kTree16Qwen435BGdnConvBytes;
using ninfer::models::text_arch::execution::kTree16Qwen435BGdnLayerStateBytes;
using ninfer::models::text_arch::execution::kTree16Qwen435BGdnRecurrentBytes;
using ninfer::models::text_arch::execution::kTree16Qwen435BKvBlockBytes;
using ninfer::models::text_arch::execution::kTree16Qwen435BKvColumnBytes;
using ninfer::models::text_arch::execution::kTree16Qwen435BPleHistoryBytes;
using strata::spec::TreePlan16;
using strata::spec::pack_tree16_dfs_ops;
using strata::spec::walk_tree16_greedy;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

constexpr std::uint64_t kBaseState = 0x243f6a8885a308d3ULL;

std::uint64_t child_state(std::uint64_t parent_state, int node) {
    return mix64(parent_state ^ (0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(node + 1)));
}

// Replay the decoded DFS schedule with symbolic states. The state after node u is a pure function
// of the parent's post-state and u, so replay verifies exactly the ancestor relationship the GDN
// per-node recurrence needs: every node starts from its parent's post-state and only 3 saved slots
// (plus the working copy) are ever live.
void check_schedule(const std::int32_t* parent, int T) {
    Tree16DfsStep steps[16];
    const int peak = tree16_build_dfs_schedule(parent, T, steps);
    check(peak >= 0, "schedule: valid tree must decode");
    if (peak < 0) { return; }
    check(peak <= tree16_dfs_stack_bound(T), "schedule: peak <= width stack bound");
    check(peak <= 3, "schedule: peak <= 3 saved slots");

    std::int32_t ops[TreePlan16::kMaxT] = {};
    const int packed_peak = pack_tree16_dfs_ops(parent, T, ops);
    check(peak == packed_peak, "schedule: peak equals pack_tree16_dfs_ops return");

    std::uint64_t out_state[16] = {};
    bool computed[16] = {};
    std::uint64_t saved[3] = {};
    bool saved_valid[3] = {false, false, false};
    std::uint64_t working = kBaseState;
    int seen = 0;
    int max_save = 0;
    for (int k = 0; k < T; ++k) {
        const Tree16DfsStep& s = steps[k];
        if (s.node < 0 || s.node >= T) {
            check(false, "schedule: step node in range");
            return;
        }
        if (s.restore_slot >= 0) {
            if (s.restore_slot >= 3 || !saved_valid[s.restore_slot]) {
                check(false, "schedule: restore slot was saved earlier");
                return;
            }
            working = saved[s.restore_slot];
        }
        bool expected_ok = true;
        std::uint64_t expected = kBaseState;
        if (s.node == 0) {
            if (parent[0] != -1) { expected_ok = false; }
        } else {
            const std::int32_t p = parent[s.node];
            if (p < 0 || p >= s.node || !computed[p]) {
                expected_ok = false;
            } else {
                expected = out_state[p];
            }
        }
        check(expected_ok, "schedule: parent computed before child, root has no parent");
        check(working == expected, "schedule: node runs on its parent's post-state");
        check(!computed[s.node], "schedule: each node visited exactly once");
        working = child_state(working, s.node);
        out_state[s.node] = working;
        computed[s.node] = true;
        ++seen;
        if (s.save_slot >= 0) {
            if (s.save_slot >= 3) {
                check(false, "schedule: save slot in range");
                return;
            }
            saved[s.save_slot] = working;
            saved_valid[s.save_slot] = true;
            max_save = std::max(max_save, s.save_slot + 1);
        }
    }
    check(seen == T, "schedule: every node visited");
    check(max_save == peak, "schedule: peak equals highest saved slot + 1");
    for (int u = 0; u < T; ++u) { check(computed[u], "schedule: node output state exists"); }
}

void check_schedule_invalid() {
    Tree16DfsStep steps[16];
    std::int32_t parent[16] = {};
    parent[0] = -1;
    check(tree16_build_dfs_schedule(nullptr, 1, steps) == -1, "schedule invalid: null parent");
    check(tree16_build_dfs_schedule(parent, 1, nullptr) == -1, "schedule invalid: null steps");
    check(tree16_build_dfs_schedule(parent, 0, steps) == -1, "schedule invalid: T=0");
    check(tree16_build_dfs_schedule(parent, 17, steps) == -1, "schedule invalid: T=17");
    parent[0] = 0;
    check(tree16_build_dfs_schedule(parent, 1, steps) == -1, "schedule invalid: root parent != -1");
    parent[0] = -1;
    parent[1] = 1;
    check(tree16_build_dfs_schedule(parent, 2, steps) == -1, "schedule invalid: parent[u] == u");
    parent[1] = 2;
    check(tree16_build_dfs_schedule(parent, 3, steps) == -1, "schedule invalid: parent[u] > u");
}

void enumerate_trees(int T, int u, std::int32_t* parent) {
    if (u == T) {
        check_schedule(parent, T);
        return;
    }
    for (int p = 0; p < u; ++p) {
        parent[u] = p;
        enumerate_trees(T, u + 1, parent);
    }
}

void test_dfs_schedule() {
    // Exhaustive: all increasing trees for T = 1..8 (1 + 1 + 2 + 6 + 24 + 120 + 720 + 5,040).
    for (int T = 1; T <= 8; ++T) {
        std::int32_t parent[16] = {};
        parent[0] = -1;
        enumerate_trees(T, 1, parent);
    }

    // Worst-case saved-slot counts: perfectly balanced trees of 3, 7 and 15 nodes (heap parent).
    for (int T : {3, 7, 15}) {
        std::int32_t parent[16] = {};
        parent[0] = -1;
        for (int u = 1; u < T; ++u) { parent[u] = (u - 1) / 2; }
        Tree16DfsStep steps[16];
        const int peak = tree16_build_dfs_schedule(parent, T, steps);
        const int expected = (T == 3) ? 1 : (T == 7 ? 2 : 3);
        check(peak == expected, "schedule: balanced tree achieves the slot bound");
        check(tree16_dfs_stack_bound(T) == expected, "stack bound: exact at 3/7/15 nodes");
        check_schedule(parent, T);
    }
    for (int c = 1; c <= 16; ++c) {
        const int expected = (c < 3) ? 0 : (c < 7 ? 1 : (c < 15 ? 2 : 3));
        check(tree16_dfs_stack_bound(c) == expected, "stack bound: width table");
    }
    check(kTree16StateCopies == 4, "state copies: working + 3 saved");

    // Random trees for every T in 1..16, including wide/star and deep/chain shapes.
    std::uint64_t rng = 0x123456789abcdef0ULL;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    for (int iter = 0; iter < 20000; ++iter) {
        const int T = 1 + static_cast<int>(next() % 16);
        std::int32_t parent[16] = {};
        parent[0] = -1;
        const int shape = static_cast<int>(next() % 4);
        for (int u = 1; u < T; ++u) {
            if (shape == 0) {
                parent[u] = u - 1; // chain
            } else if (shape == 1) {
                parent[u] = 0; // star
            } else if (shape == 2) {
                parent[u] = (u - 1) / 2; // heap
            } else {
                parent[u] = static_cast<int>(next() % static_cast<std::uint64_t>(u));
            }
        }
        check_schedule(parent, T);
    }
    check_schedule_invalid();
}

void test_budget() {
    // Per-layer / per-block constants used by the 16-column budget.
    check(kTree16Qwen435BGdnConvBytes == 49152ULL, "budget: GDN conv = 49,152 B");
    check(kTree16Qwen435BGdnRecurrentBytes == 2097152ULL, "budget: GDN recurrent = 2,097,152 B");
    check(kTree16Qwen435BGdnLayerStateBytes == 2146304ULL, "budget: GDN layer state = 2,146,304 B");
    check(kTree16Qwen435BGdnLayerStateBytes * 30 == 64389120ULL,
          "budget: 30 GDN layers = 64,389,120 B (StateImage 64,405,504 B incl. hidden)");
    check(kTree16Qwen435BKvBlockBytes == 2176ULL, "budget: rk4v4 KV block = 2,176 B / 4 tokens");
    check(kTree16Qwen435BKvColumnBytes == 544ULL, "budget: KV column = 544 B / token / layer");
    check(kTree16Qwen435BPleHistoryBytes == 147456ULL, "budget: PLE history = 147,456 B");

    struct Case {
        int lanes;
        std::uint64_t kv, gdn, ple, total;
    };
    const Case cases[] = {
        {1, 87040ULL, 8585216ULL, 589824ULL, 9262080ULL},
        {4, 348160ULL, 34340864ULL, 2359296ULL, 37048320ULL},
        {8, 696320ULL, 68681728ULL, 4718592ULL, 74096640ULL},
    };
    for (const Case& c : cases) {
        const Tree16StatePlan plan = plan_tree16_state(tree16_qwen4_35b_state_geometry(c.lanes));
        check(plan.valid, "budget: plan valid");
        check(plan.columns == 16 && plan.lanes == c.lanes, "budget: plan lanes/columns");
        check(plan.stack == 3 && plan.state_copies == 4, "budget: 16 columns use 4 state copies");
        check(plan.kv_scratch_bytes == c.kv, "budget: KV scratch exact");
        check(plan.gdn_scratch_bytes == c.gdn, "budget: GDN scratch exact");
        check(plan.ple_scratch_bytes == c.ple, "budget: PLE scratch exact");
        check(plan.total_scratch_bytes == c.total, "budget: total scratch exact");
        check(plan.kv_offset_bytes == 0, "budget: KV offset 0");
        check(plan.gdn_offset_bytes == plan.kv_scratch_bytes, "budget: GDN offset after KV");
        check(plan.ple_offset_bytes == plan.kv_scratch_bytes + plan.gdn_scratch_bytes,
              "budget: PLE offset after GDN");
        check(plan.total_scratch_bytes == plan.kv_scratch_bytes + plan.gdn_scratch_bytes +
                                              plan.ple_scratch_bytes,
              "budget: total is sum of regions");
        check(plan.total_scratch_bytes % 256 == 0, "budget: total 256-byte aligned");
        check(plan.host_authority_bytes == 0, "three-tier: no host authority for tree state");
        check(plan.ssd_authority_bytes == 0, "three-tier: no SSD authority for tree state");
    }

    // C8 x 16 columns = 70.66 MiB, ~5.4% of the 1300 MiB band. It must be granted from headroom
    // above the band, never by lowering the band.
    constexpr std::uint64_t kBandLow = 1200ULL << 20;
    constexpr std::uint64_t kBandHigh = 1300ULL << 20;
    const Tree16StatePlan c8 = plan_tree16_state(tree16_qwen4_35b_state_geometry(8));
    check(c8.total_scratch_bytes == 74096640ULL, "budget: C8 = 74,096,640 B (70.66 MiB)");
    check(c8.total_scratch_bytes < kBandHigh, "budget: C8 scratch below the 1300 MiB band");
    check(c8.total_scratch_bytes < kBandLow, "budget: C8 scratch below the 1200 MiB band floor");
    check(c8.total_scratch_bytes * 100 < kBandHigh * 6, "budget: C8 scratch < 6% of band");
    check(c8.total_scratch_bytes > kBandHigh / 20, "budget: C8 scratch > 5% of band (70.66 MiB)");

    // Layer-local KV reuse variant (requires a path-fold commit that re-derives accepted KV).
    const Tree16StatePlan c8_local =
        plan_tree16_state(tree16_qwen4_35b_state_geometry(8, 16, true));
    check(c8_local.valid, "budget local: plan valid");
    check(c8_local.kv_scratch_bytes == 69632ULL, "budget local: C8 KV = 69,632 B (1 layer)");
    check(c8_local.total_scratch_bytes == 73469952ULL, "budget local: C8 total = 73,469,952 B");
    check(c8_local.kv_scratch_bytes < c8.kv_scratch_bytes, "budget local: KV smaller");

    // Narrow widths use fewer state copies and whole streamed KV blocks.
    const Tree16StatePlan c1n =
        plan_tree16_state(tree16_qwen4_35b_state_geometry(1, 2));
    check(c1n.valid && c1n.stack == 0 && c1n.state_copies == 1, "budget narrow: 2 columns need 1 copy");
    check(c1n.kv_scratch_bytes == 21760ULL, "budget narrow: whole 4-token block x 10 layers");
    check(c1n.gdn_scratch_bytes == 2146304ULL && c1n.ple_scratch_bytes == 147456ULL,
          "budget narrow: single GDN/PLE copy");
    check(c1n.total_scratch_bytes == 2315520ULL, "budget narrow: total exact");
    const Tree16StatePlan c1w6 =
        plan_tree16_state(tree16_qwen4_35b_state_geometry(1, 6));
    check(c1w6.stack == 1 && c1w6.state_copies == 2, "budget narrow: 6 columns need 2 copies");
    check(c1w6.gdn_scratch_bytes == 2ULL * 2146304ULL, "budget narrow: 6 columns GDN = 2 copies");
    const Tree16StatePlan c1w14 =
        plan_tree16_state(tree16_qwen4_35b_state_geometry(1, 14));
    check(c1w14.stack == 2 && c1w14.state_copies == 3, "budget narrow: 14 columns need 3 copies");

    // Dense BF16 KV alternative: 2 KV heads x 256 dim x K+V x 2 B = 2048 B per token per layer.
    Tree16StateGeometry dense = tree16_qwen4_35b_state_geometry(8);
    dense.kv_block_bytes = 2048;
    dense.kv_block_tokens = 1;
    const Tree16StatePlan dense_plan = plan_tree16_state(dense);
    check(dense_plan.valid && dense_plan.kv_scratch_bytes == 2621440ULL,
          "budget dense: C8 KV = 2,621,440 B");
    check(dense_plan.total_scratch_bytes == 76021760ULL, "budget dense: C8 total = 76,021,760 B");

    // Tier request: VRAM-only, explicit, preserves the band.
    const auto request = tree16_tier_request(c8);
    check(request.valid, "tier: request valid");
    check(request.lanes == 8 && request.columns == 16, "tier: request lanes/columns");
    check(request.vram_workspace_bytes == c8.total_scratch_bytes, "tier: VRAM request = scratch");
    check(request.host_ram_bytes == 0 && request.ssd_bytes == 0, "tier: zero RAM/SSD request");
    check(request.requires_explicit_grant && request.preserves_existing_band, "tier: flags");
    const auto bad_request = tree16_tier_request(Tree16StatePlan{});
    check(!bad_request.valid && bad_request.vram_workspace_bytes == 0, "tier: invalid plan -> empty");
}

void test_invalid_geometry() {
    auto geo = tree16_qwen4_35b_state_geometry(1);
    check(!plan_tree16_state(Tree16StateGeometry{}).valid, "geometry invalid: zeroed");
    geo = tree16_qwen4_35b_state_geometry(0);
    check(!plan_tree16_state(geo).valid, "geometry invalid: lanes 0");
    geo = tree16_qwen4_35b_state_geometry(1, 0);
    check(!plan_tree16_state(geo).valid, "geometry invalid: columns 0");
    geo = tree16_qwen4_35b_state_geometry(1, 17);
    check(!plan_tree16_state(geo).valid, "geometry invalid: columns 17");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.kv_block_bytes = 0;
    check(!plan_tree16_state(geo).valid, "geometry invalid: kv bytes 0 with budgeted layers");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.kv_block_tokens = 0;
    check(!plan_tree16_state(geo).valid, "geometry invalid: kv block tokens 0");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.kv_layers_budgeted = 0;
    geo.kv_block_bytes = 0;
    check(plan_tree16_state(geo).valid && plan_tree16_state(geo).kv_scratch_bytes == 0,
          "geometry valid: no attention layers needs no KV scratch");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.gdn_layer_state_bytes = 0;
    check(!plan_tree16_state(geo).valid, "geometry invalid: GDN bytes 0 with budgeted layers");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.gdn_layers_budgeted = 0;
    geo.gdn_layer_state_bytes = 0;
    check(plan_tree16_state(geo).valid && plan_tree16_state(geo).gdn_scratch_bytes == 0,
          "geometry valid: no GDN layers needs no GDN scratch");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.ple_history_bytes = 0;
    check(!plan_tree16_state(geo).valid, "geometry invalid: PLE bytes 0 with budgeted layers");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.ple_layers_budgeted = 0;
    geo.ple_history_bytes = 0;
    check(plan_tree16_state(geo).valid && plan_tree16_state(geo).ple_scratch_bytes == 0,
          "geometry valid: no PLE layers needs no PLE scratch");
    geo = tree16_qwen4_35b_state_geometry(1);
    geo.lanes = 1025;
    check(!plan_tree16_state(geo).valid, "geometry invalid: lanes > 1024");
    Tree16StateGeometry huge = tree16_qwen4_35b_state_geometry(1024);
    huge.gdn_layer_state_bytes = (1ULL << 63);
    check(!plan_tree16_state(huge).valid, "geometry invalid: overflow rejected");
}

void test_greedy_accept() {
    // Branching tree: root 0 -> {1:21, 2:22}; 1 -> {3:31, 4:32}; 2 -> {5:33, 6:34}.
    TreePlan16 plan;
    plan.T = 7;
    const std::int32_t tok[7] = {10, 21, 22, 31, 32, 33, 34};
    const std::int32_t parent[7] = {-1, 0, 0, 1, 1, 2, 2};
    const std::int32_t depth[7] = {0, 1, 1, 2, 2, 2, 2};
    for (int u = 0; u < 7; ++u) {
        plan.tok[u] = tok[u];
        plan.parent[u] = parent[u];
        plan.depth[u] = depth[u];
        plan.anc_mask[u] = (u == 0) ? 0u : (u == 1 ? 1u : u == 2 ? 1u
                                          : u == 3 || u == 4 ? 3u : 5u);
    }
    const std::int32_t base = 400;

    {
        // Accepted path 0 -> 2 -> 5; rejected siblings 1, 3, 4 and the unused node 6 carry
        // garbage targets that must not influence the walk.
        const std::int32_t targets[7] = {22, -777, 33, -888, -999, 99, -555};
        Tree16GreedyAccept out;
        check(tree16_greedy_accept(plan, 7, targets, base, out), "accept: valid branching tree");
        check(out.accepted == 2 && out.licensed_count == 3, "accept: a=2, licensed=3");
        check(out.path[0] == 0 && out.path[1] == 2 && out.path[2] == 5, "accept: path 0,2,5");
        check(out.emitted[0] == 22 && out.emitted[1] == 33 && out.emitted[2] == 99,
              "accept: emitted = accepted drafts + bonus token");
        check(out.commit_positions[0] == 400 && out.commit_positions[1] == 401 &&
                  out.commit_positions[2] == 402,
              "accept: commit positions contiguous from base");
        for (int k = 0; k < out.licensed_count; ++k) {
            check(out.commit_positions[k] == base + plan.depth[out.path[k]],
                  "accept: position = base + depth[path[k]]");
            if (k > 0) { check(out.path[k] > out.path[k - 1], "accept: path strictly increasing"); }
            if (k + 1 < out.licensed_count) {
                check(out.emitted[k] == plan.tok[out.path[k + 1]],
                      "accept: emitted draft equals tree token at next path node");
            }
        }
        check(std::find(out.path, out.path + out.licensed_count, 1) == out.path + out.licensed_count,
              "accept: rejected sibling 1 absent from commit path");
        check(std::find(out.path, out.path + out.licensed_count, 3) == out.path + out.licensed_count,
              "accept: rejected sibling 3 absent from commit path");
        check(std::find(out.path, out.path + out.licensed_count, 4) == out.path + out.licensed_count,
              "accept: rejected sibling 4 absent from commit path");
        check(std::find(out.path, out.path + out.licensed_count, 6) == out.path + out.licensed_count,
              "accept: unused sibling 6 absent from commit path");
    }
    {
        // Root mismatch: accepted = 0, emitted[0] = target token at root (the correction token).
        Tree16GreedyAccept out;
        const std::int32_t targets[7] = {77, 21, 22, 31, 32, 33, 34};
        check(tree16_greedy_accept(plan, 7, targets, base, out), "accept: root mismatch valid");
        check(out.accepted == 0 && out.licensed_count == 1, "accept: root mismatch a=0");
        check(out.path[0] == 0 && out.emitted[0] == 77, "accept: root mismatch emits target[0]");
        check(out.commit_positions[0] == base, "accept: root mismatch commits column 0");
    }
    {
        // active_T cap: child 2 is outside active_T = 2 (only nodes 0,1 active), so the walk stops
        // at the root even though target[0] == 22 names node 2.
        Tree16GreedyAccept out;
        const std::int32_t targets[7] = {22, 21, 33, 31, 32, 33, 34};
        check(tree16_greedy_accept(plan, 2, targets, base, out), "accept: active_T cap valid");
        check(out.accepted == 0 && out.licensed_count == 1, "accept: child beyond active_T ignored");
        // active_T = 16 (device passes the verify width; tail parent = -1) clamps to plan.T.
        check(tree16_greedy_accept(plan, 16, targets, base, out), "accept: active_T=16 valid");
        check(out.accepted == 2 && out.path[2] == 5, "accept: active_T=16 behaves as full tree");
    }
    {
        // Sibling token tie: first child in column order wins (matches device ascending scan).
        TreePlan16 tie = plan;
        tie.T = 3;
        tie.tok[0] = 10; tie.tok[1] = 7; tie.tok[2] = 7;
        tie.parent[0] = -1; tie.parent[1] = 0; tie.parent[2] = 0;
        tie.depth[0] = 0; tie.depth[1] = 1; tie.depth[2] = 1;
        const std::int32_t targets[3] = {7, 50, 60};
        Tree16GreedyAccept out;
        check(tree16_greedy_accept(tie, 3, targets, base, out), "accept tie: valid");
        check(out.accepted == 1 && out.path[1] == 1, "accept tie: first child in column order");
        check(out.emitted[0] == 7 && out.emitted[1] == 50, "accept tie: emits matched child's target");
    }
    {
        // Chain degeneration: accepted prefix stops at first mismatch.
        TreePlan16 chain;
        chain.T = 6;
        for (int u = 0; u < 6; ++u) {
            chain.tok[u] = 100 + u;
            chain.parent[u] = u - 1;
            chain.depth[u] = u;
        }
        const std::int32_t targets[6] = {101, 102, 103, 999, 105, 106};
        Tree16GreedyAccept out;
        check(tree16_greedy_accept(chain, 6, targets, 10, out), "accept chain: valid");
        check(out.accepted == 3 && out.licensed_count == 4, "accept chain: a=3");
        check(out.path[0] == 0 && out.path[1] == 1 && out.path[2] == 2 && out.path[3] == 3,
              "accept chain: contiguous path");
        check(out.emitted[0] == 101 && out.emitted[1] == 102 && out.emitted[2] == 103 &&
                  out.emitted[3] == 999,
              "accept chain: emitted drafts + correction");
        check(out.commit_positions[3] == 13, "accept chain: last commit position = base + a");
    }
    {
        // Invalid inputs.
        Tree16GreedyAccept out;
        const std::int32_t targets[7] = {22, 0, 0, 0, 0, 0, 0};
        check(!tree16_greedy_accept(plan, 7, nullptr, base, out), "accept invalid: null targets");
        check(!out.valid && out.accepted == -1, "accept invalid: out reset");
        check(!tree16_greedy_accept(plan, 0, targets, base, out), "accept invalid: active_T 0");
        check(!tree16_greedy_accept(plan, 17, targets, base, out), "accept invalid: active_T 17");
        TreePlan16 bad = plan;
        bad.T = 17;
        check(!tree16_greedy_accept(bad, 7, targets, base, out), "accept invalid: plan.T 17");
        bad = plan;
        bad.parent[3] = 3;
        check(!tree16_greedy_accept(bad, 7, targets, base, out), "accept invalid: parent[u] == u");
        bad = plan;
        bad.depth[3] = 5;
        check(!tree16_greedy_accept(bad, 7, targets, base, out),
              "accept invalid: inconsistent depth");
        bad = plan;
        bad.depth[0] = 1;
        check(!tree16_greedy_accept(bad, 7, targets, base, out), "accept invalid: root depth != 0");
    }
    {
        // Random trees/targets: host helper equals walk_tree16_greedy, positions are base + k.
        std::uint64_t rng = 0xfeedfacecafebeefULL;
        auto next = [&rng]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        for (int iter = 0; iter < 10000; ++iter) {
            TreePlan16 rp;
            const int T = 1 + static_cast<int>(next() % 16);
            rp.T = T;
            rp.parent[0] = -1;
            rp.depth[0] = 0;
            rp.tok[0] = static_cast<std::int32_t>(next() % 8);
            for (int u = 1; u < T; ++u) {
                const int p = static_cast<int>(next() % static_cast<std::uint64_t>(u));
                rp.parent[u] = p;
                rp.depth[u] = rp.depth[p] + 1;
                rp.tok[u] = static_cast<std::int32_t>(next() % 8);
                rp.anc_mask[u] = rp.anc_mask[p] | (1u << p);
            }
            std::int32_t targets[16] = {};
            for (int u = 0; u < T; ++u) {
                targets[u] = static_cast<std::int32_t>(next() % 9) - 1; // includes -1
            }
            const std::int32_t rbase = static_cast<std::int32_t>(next() % 1000);
            const int active_T = 1 + static_cast<int>(next() % 16);
            Tree16GreedyAccept out;
            const bool ok = tree16_greedy_accept(rp, active_T, targets, rbase, out);
            std::int32_t ref_path[16] = {};
            std::int32_t ref_emitted[16] = {};
            const int ref_a =
                walk_tree16_greedy(rp, std::min(active_T, T), targets, ref_path, ref_emitted);
            check(ok, "accept random: valid");
            check(out.accepted == ref_a && out.licensed_count == ref_a + 1,
                  "accept random: accepted matches walk_tree16_greedy");
            for (int k = 0; k <= ref_a; ++k) {
                check(out.path[k] == ref_path[k] && out.emitted[k] == ref_emitted[k],
                      "accept random: path/emitted match reference");
                check(out.commit_positions[k] == rbase + k,
                      "accept random: commit position = base + k");
                check(out.commit_positions[k] == rbase + rp.depth[out.path[k]],
                      "accept random: commit position = base + depth");
            }
        }
    }
}

void test_gate() {
    const Tree16StatePlan c8 = plan_tree16_state(tree16_qwen4_35b_state_geometry(8));
    const Tree16StatePlan invalid;
    constexpr std::uint64_t kEnough = 128ULL << 20;

    check(tree16_state_gate(Tree16VerifyGate::EnvOff, c8, kEnough) == Tree16StateGate::PolicyBlocked,
          "gate: env off -> policy blocked");
    check(tree16_state_gate(Tree16VerifyGate::NonGreedy, c8, kEnough) ==
              Tree16StateGate::PolicyBlocked,
          "gate: non-greedy -> policy blocked (chain)");
    check(tree16_state_gate(Tree16VerifyGate::GrammarMasked, c8, kEnough) ==
              Tree16StateGate::PolicyBlocked,
          "gate: grammar masked -> policy blocked (chain)");
    check(tree16_state_gate(Tree16VerifyGate::TooWide, c8, kEnough) ==
              Tree16StateGate::PolicyBlocked,
          "gate: too wide -> policy blocked (chain)");
    check(tree16_state_gate(Tree16VerifyGate::Ready, invalid, kEnough) ==
              Tree16StateGate::InvalidPlan,
          "gate: invalid plan");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, c8.total_scratch_bytes) ==
              Tree16StateGate::Ready,
          "gate: exact headroom -> Ready");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, c8.total_scratch_bytes + 1) ==
              Tree16StateGate::Ready,
          "gate: headroom above scratch -> Ready");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, c8.total_scratch_bytes - 1) ==
              Tree16StateGate::BudgetBlocked,
          "gate: one byte short -> budget blocked (stay chain)");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, 0) == Tree16StateGate::BudgetBlocked,
          "gate: no headroom -> budget blocked");
    check(tree16_scratch_fits(c8, kEnough) && !tree16_scratch_fits(c8, 0),
          "gate: fits helper");
    check(!tree16_scratch_fits(invalid, kEnough), "gate: invalid never fits");

    // C1 scratch is 8.83 MiB: even a tight 16 MiB headroom keeps 1-lane tree verify ready while
    // C8 (70.66 MiB) declines; the batch can fall back to C1 or the chain without lowering the band.
    const Tree16StatePlan c1 = plan_tree16_state(tree16_qwen4_35b_state_geometry(1));
    constexpr std::uint64_t kTight = 16ULL << 20;
    check(tree16_state_gate(Tree16VerifyGate::Ready, c1, kTight) == Tree16StateGate::Ready,
          "gate: C1 fits 16 MiB headroom");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, kTight) == Tree16StateGate::BudgetBlocked,
          "gate: C8 declines 16 MiB headroom");

    // The gate only grants from headroom above the band; the 1300 MiB band itself is never spent.
    constexpr std::uint64_t kBandHigh = 1300ULL << 20;
    check(c8.total_scratch_bytes < kBandHigh, "gate: C8 scratch smaller than the band");
    check(tree16_state_gate(Tree16VerifyGate::Ready, c8, kBandHigh - c8.total_scratch_bytes) ==
              Tree16StateGate::Ready,
          "gate: headroom above band covers C8 exactly when band is preserved");
    for (int v = 0; v < 4; ++v) {
        const auto g = static_cast<Tree16StateGate>(v);
        check(tree16_state_gate_reason(g) != nullptr, "gate: reason string present");
    }
}

// T16-D/E dense tree helpers: masked key plan, accepted-hidden selector and PLE path history
// sources (the host references of the device ops in dflash2_tree16.cu).
void test_dense_helpers() {
    // Branching plan: 0 -> {1, 2}; 1 -> {3}; 2 -> {4, 5}.
    TreePlan16 plan;
    plan.T = 6;
    const std::int32_t parent[6] = {-1, 0, 0, 1, 2, 2};
    const std::int32_t depth[6] = {0, 1, 1, 2, 2, 2};
    for (int u = 0; u < 6; ++u) {
        plan.tok[u] = 10 + u;
        plan.parent[u] = parent[u];
        plan.depth[u] = depth[u];
        plan.anc_mask[u] = (u == 0) ? 0u : (plan.anc_mask[parent[u]] | (1u << parent[u]));
    }
    const Tree16VerifyFrame frame = build_tree16_verify_frame(plan, 8, 100, 100);
    check(frame.columns == 8 && frame.T == 6, "dense frame: columns 8, T 6");
    check(frame.cache_positions[0] == 100 && frame.cache_positions[5] == 102,
          "dense frame: positions are base + depth (non-monotone)");

    // Query column u attends persistent [0, base) plus scratch columns in visible[u].
    for (int u = 0; u < 6; ++u) {
        const Tree16DenseKeyPlan keys = tree16_dense_key_plan(frame, u);
        const std::uint32_t expected = plan.anc_mask[u] | (1u << u);
        check(keys.live, "dense keys: live column");
        check(keys.persistent_keys == 100, "dense keys: persistent [0, base)");
        check(keys.scratch_mask == expected, "dense keys: band = ancestors | self");
        check((keys.scratch_mask & (1u << u)) != 0, "dense keys: self key in scratch");
    }
    for (int u = 6; u < 8; ++u) {
        const Tree16DenseKeyPlan keys = tree16_dense_key_plan(frame, u);
        check(!keys.live && keys.scratch_mask == 0, "dense keys: tail inert");
    }
    check(!tree16_dense_key_plan(frame, -1).live && !tree16_dense_key_plan(frame, 8).live,
          "dense keys: out-of-range inert");
    // Equal-depth siblings share a position yet never see each other (no position-causal leak).
    check((tree16_dense_key_plan(frame, 1).scratch_mask & (1u << 2)) == 0,
          "dense keys: sibling 2 invisible to 1");
    check((tree16_dense_key_plan(frame, 4).scratch_mask & (1u << 5)) == 0,
          "dense keys: sibling 5 invisible to 4");
    check((tree16_dense_key_plan(frame, 4).scratch_mask & (1u << 0)) != 0 &&
              (tree16_dense_key_plan(frame, 4).scratch_mask & (1u << 2)) != 0,
          "dense keys: query 4 sees ancestor 0, parent 2 and itself");

    // Accepted path 0 -> 2 -> 4 with bonus token at the leaf (target 77).
    const std::int32_t targets[6] = {12, 11, 14, 13, 77, 55};
    Tree16GreedyAccept accept;
    check(tree16_greedy_accept(plan, 6, targets, 100, accept), "dense accept: valid");
    check(accept.accepted == 2 && accept.path[2] == 4, "dense accept: path 0,2,4");
    check(tree16_selected_hidden_column(accept) == 4,
          "dense hidden: selector is path[accepted], not rectangle column accepted");
    check(accept.commit_positions[2] == 102, "dense accept: last commit position base + 2");
    const std::int32_t root_mismatch[6] = {55, 11, 12, 13, 14, 15};
    Tree16GreedyAccept root_accept;
    check(tree16_greedy_accept(plan, 6, root_mismatch, 100, root_accept), "dense accept: root miss");
    check(root_accept.accepted == 0 && tree16_selected_hidden_column(root_accept) == 0,
          "dense hidden: root mismatch selects the anchor column 0");
    Tree16GreedyAccept empty_accept;
    check(tree16_selected_hidden_column(empty_accept) == -1, "dense hidden: invalid accept -> -1");

    // PLE history sources. licensed_count = 3 (anchor + 2 accepted drafts): the newest 3 slots are
    // path[0..2] records, the older 6 slots are before-history slots 3..8.
    Tree16PleHistorySource src[9];
    check(tree16_ple_history_sources(accept.path, accept.licensed_count, frame.columns, src),
          "ple sources: valid");
    for (int j = 0; j < 6; ++j) {
        check(src[j].from_before && src[j].index == j + 3, "ple sources: older slots from before");
    }
    for (int j = 6; j < 9; ++j) {
        check(!src[j].from_before && src[j].index == accept.path[j - 6],
              "ple sources: newer slots from accepted path records");
    }
    // licensed_count = 9: all nine slots come from path[0..8]; 10: path[1..9].
    std::int32_t p16[16] = {};
    for (int i = 0; i < 16; ++i) { p16[i] = i; }
    check(tree16_ple_history_sources(p16, 9, 16, src), "ple sources: 9 valid");
    for (int j = 0; j < 9; ++j) {
        check(!src[j].from_before && src[j].index == j, "ple sources: 9 records at path[0..8]");
    }
    check(tree16_ple_history_sources(p16, 10, 16, src), "ple sources: 10 valid");
    for (int j = 0; j < 9; ++j) {
        check(!src[j].from_before && src[j].index == j + 1, "ple sources: 10 -> path[1..9]");
    }
    check(!tree16_ple_history_sources(nullptr, 3, 8, src), "ple sources invalid: null path");
    check(!tree16_ple_history_sources(p16, 0, 16, src), "ple sources invalid: count 0");
    check(!tree16_ple_history_sources(p16, 17, 16, src), "ple sources invalid: count > 16");
    check(!tree16_ple_history_sources(p16, 3, 0, src), "ple sources invalid: columns 0");
    check(!tree16_ple_history_sources(p16, 3, 17, src), "ple sources invalid: columns 17");
    check(tree16_ple_history_sources(p16, 4, 4, src), "ple sources: count == columns ok");
    std::int32_t bad_path[16] = {};
    bad_path[0] = 20;
    check(!tree16_ple_history_sources(bad_path, 1, 16, src),
          "ple sources invalid: path column out of range");
    Tree16PleHistorySource* const no_out = nullptr;
    check(!tree16_ple_history_sources(p16, 3, 16, no_out), "ple sources invalid: null out");
}

// Single round readiness contract: policy gate composed with the VRAM state/budget gate.
void test_readiness() {
    const Tree16StatePlan c8 = plan_tree16_state(tree16_qwen4_35b_state_geometry(8));
    constexpr std::uint64_t kEnough = 128ULL << 20;
    Tree16VerifyModelFacts facts;
    facts.env_on = true;
    facts.all_rows_greedy = true;
    facts.any_grammar_masked = false;
    facts.plan_fits = true;
    facts.indexed_attention_present = false;
    facts.dense_kv_bf16_supported = true;
    facts.has_linear_attention_layers = false;
    facts.has_ple = false;

    const Tree16RoundReadiness ready = tree16_round_readiness(facts, c8, kEnough);
    check(ready.active, "readiness: dense-only greedy round inside headroom is active");
    check(ready.policy == Tree16VerifyGate::Ready && ready.state == Tree16StateGate::Ready,
          "readiness: both gates Ready");
    check(ready.reason != nullptr, "readiness: reason present");

    const Tree16RoundReadiness off = tree16_round_readiness(Tree16VerifyModelFacts{}, c8, kEnough);
    check(!off.active && off.policy == Tree16VerifyGate::EnvOff &&
              off.state == Tree16StateGate::PolicyBlocked,
          "readiness: default off is policy blocked");

    Tree16VerifyModelFacts gdn = facts;
    gdn.has_linear_attention_layers = true;
    const Tree16RoundReadiness gdn_r = tree16_round_readiness(gdn, c8, kEnough);
    check(!gdn_r.active && gdn_r.policy == Tree16VerifyGate::GdnStateUnsupported,
          "readiness: GDN model stays chain");
    Tree16VerifyModelFacts ple = facts;
    ple.has_ple = true;
    check(tree16_round_readiness(ple, c8, kEnough).policy == Tree16VerifyGate::PleUnsupported,
          "readiness: PLE model stays chain");
    Tree16VerifyModelFacts qsa = facts;
    qsa.indexed_attention_present = true;
    check(tree16_round_readiness(qsa, c8, kEnough).policy == Tree16VerifyGate::IndexedAttention,
          "readiness: QSA model stays chain");
    Tree16VerifyModelFacts non_greedy = facts;
    non_greedy.all_rows_greedy = false;
    check(tree16_round_readiness(non_greedy, c8, kEnough).policy == Tree16VerifyGate::NonGreedy,
          "readiness: non-greedy stays chain");
    Tree16VerifyModelFacts grammar = facts;
    grammar.any_grammar_masked = true;
    check(tree16_round_readiness(grammar, c8, kEnough).policy == Tree16VerifyGate::GrammarMasked,
          "readiness: grammar stays chain");
    Tree16VerifyModelFacts full = gdn;
    full.indexed_attention_present = true;
    full.has_ple = true;
    full.indexed_tree_supported = true;
    full.gdn_tree_supported = true;
    full.ple_tree_supported = true;
    const Tree16RoundReadiness full_ready = tree16_round_readiness(full, c8, kEnough);
    check(full_ready.active && full_ready.policy == Tree16VerifyGate::Ready,
          "readiness: QSA + GDN + PLE pack is active once per-node kernels are wired");

    const Tree16RoundReadiness tight = tree16_round_readiness(facts, c8, c8.total_scratch_bytes - 1);
    check(!tight.active && tight.policy == Tree16VerifyGate::Ready &&
              tight.state == Tree16StateGate::BudgetBlocked,
          "readiness: scratch beyond headroom is budget blocked");
    check(tree16_round_readiness(facts, c8, c8.total_scratch_bytes).active,
          "readiness: exact headroom is enough");
    check(tree16_round_readiness(facts, Tree16StatePlan{}, kEnough).state ==
              Tree16StateGate::InvalidPlan,
          "readiness: invalid plan");
    // T16 task-56 host precheck: attention-layer KV storage must be BF16, QSA must be non-streamed.
    check(tree16_attention_kv_supported(true, false), "precheck: BF16 non-streamed supported");
    check(!tree16_attention_kv_supported(true, true), "precheck: streamed QSA refused");
    check(!tree16_attention_kv_supported(false, false), "precheck: non-BF16 refused");
    check(!tree16_attention_kv_supported(false, true), "precheck: non-BF16 streamed refused");
    Tree16VerifyModelFacts bad_kv = facts;
    bad_kv.dense_kv_bf16_supported = false;
    check(tree16_round_readiness(bad_kv, c8, kEnough).policy ==
              Tree16VerifyGate::KvStorageUnsupported,
          "readiness: non-BF16 attention KV stays chain");
    Tree16VerifyModelFacts qsa_streamed = qsa;
    qsa_streamed.indexed_tree_supported = false;
    check(tree16_round_readiness(qsa_streamed, c8, kEnough).policy ==
              Tree16VerifyGate::IndexedAttention,
          "readiness: streamed QSA (device gate false) stays chain");
    // T16 task-55/56 QSA dense-equivalent subset: frontier + live T <= 4 * selection_blocks.
    check(tree16_qsa_dense_subset_visible_limit(512) == 2048,
          "qsa subset: 512 selection blocks -> 2048 visible tokens");
    check(tree16_qsa_dense_subset_visible_limit(0) == 0, "qsa subset: zero selection blocks");
    const std::int32_t frontier_ok[3] = {0, 100, 2000};
    const std::int32_t live_ok[3] = {16, 16, 48}; // 2000 + 48 = 2048 exactly
    check(tree16_qsa_dense_subset_supported(frontier_ok, live_ok, 3, 512),
          "qsa subset: rows at or below the selection cap supported");
    const std::int32_t live_over[3] = {16, 16, 49};
    check(!tree16_qsa_dense_subset_supported(frontier_ok, live_over, 3, 512),
          "qsa subset: one row over the cap stays chain");
    const std::int32_t frontier_neg[1] = {-1};
    const std::int32_t live_one[1] = {1};
    check(!tree16_qsa_dense_subset_supported(frontier_neg, live_one, 1, 512),
          "qsa subset: negative frontier refused");
    check(!tree16_qsa_dense_subset_supported(frontier_ok, live_ok, 3, 0),
          "qsa subset: no selection cap refused");
    Tree16VerifyModelFacts qsa_subset = full;
    qsa_subset.indexed_tree_supported = false; // what draft.cpp computes when the subset fails
    check(tree16_round_readiness(qsa_subset, c8, kEnough).policy ==
              Tree16VerifyGate::IndexedAttention,
          "readiness: QSA prefix over the dense-subset cap stays chain");
}

// T16 task-63 default ON -> round 10 default OFF (measured short-greedy cost; explicit truthy
// enables); the startup scratch request is made only for the DFlash2 speculative backend.
void test_default_on() {
    check(!strata::spec::df2_tree16_cal_value_enabled(nullptr),
          "round 10 default-off: unset env keeps the chain verifier");
    check(!strata::spec::df2_tree16_cal_value_enabled(""),
          "round 10 default-off: empty env keeps the chain verifier");
    check(strata::spec::df2_tree16_cal_value_enabled("1"), "default-on: explicit 1 enabled");
    check(strata::spec::df2_tree16_cal_value_enabled("true"), "default-on: truthy enabled");
    check(!strata::spec::df2_tree16_cal_value_enabled("0"),
          "default-on: explicit 0 disables the calibrated tree");
    check(!strata::spec::df2_tree16_cal_value_enabled("false"),
          "default-on: explicit false disables the calibrated tree");
    check(!strata::spec::df2_tree16_cal_value_enabled("no"),
          "default-on: explicit no disables the calibrated tree");
    check(strata::spec::df2_tree16_scratch_requested(true, true),
          "scratch request: env on + DFlash2 backend reserves");
    check(!strata::spec::df2_tree16_scratch_requested(true, false),
          "scratch request: MTP/DFlash/None backend reserves zero");
    check(!strata::spec::df2_tree16_scratch_requested(false, true),
          "scratch request: explicit env off reserves zero");
    if (std::getenv("NINFER_DF2_TREE16_CAL") == nullptr &&
        std::getenv("STRATA_DF2_TREE16_CAL") == nullptr) {
        check(!strata::spec::df2_tree16_cal_enabled(),
              "round 10 default-off: process default is disabled when both env names are unset");
    }
}

// T16 task-65: tree-eligible rounds bypass the Finish CUDA graph (eager verify/accept);
// NINFER_DF2_TREE16_CAPTURE=0 restores the old captured->chain gate.
void test_capture_bypass() {
    check(tree16_env_default_on_value(nullptr), "capture bypass env: unset -> on");
    check(tree16_env_default_on_value(""), "capture bypass env: empty -> on");
    check(tree16_env_default_on_value("1"), "capture bypass env: 1 -> on");
    check(!tree16_env_default_on_value("0"), "capture bypass env: 0 -> off");
    check(!tree16_env_default_on_value("false"), "capture bypass env: false -> off");
    check(!tree16_env_default_on_value("no"), "capture bypass env: no -> off");
    Tree16CaptureRoundFacts f;
    f.capture_bypass_enabled = true;
    f.tree_env_on = true;
    f.all_rows_greedy = true;
    f.any_grammar_masked = false;
    f.attention_kv_supported = true;
    f.gdn_supported = true;
    f.ple_supported = true;
    f.headroom_granted = true;
    f.qsa_subset_ok = true;
    f.full_extent = true;
    check(tree16_capture_bypass_eligible(f),
          "capture bypass: all tree-eligible facts -> eager Finish round");
    { Tree16CaptureRoundFacts g = f; g.capture_bypass_enabled = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: NINFER_DF2_TREE16_CAPTURE=0 -> no bypass"); }
    { Tree16CaptureRoundFacts g = f; g.tree_env_on = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: tree env off -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.all_rows_greedy = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: non-greedy -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.any_grammar_masked = true;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: grammar -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.attention_kv_supported = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: unsupported/streamed KV -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.gdn_supported = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: unsupported GDN -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.ple_supported = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: unsupported PLE -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.headroom_granted = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: no headroom grant -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.qsa_subset_ok = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: QSA prefix over 4*S -> captured"); }
    { Tree16CaptureRoundFacts g = f; g.full_extent = false;
      check(!tree16_capture_bypass_eligible(g), "capture bypass: partial extent -> captured"); }
    // T16 task-66: streamed QSA tree readiness (placeholder marker is false while task-66 is in
    // progress; the helper itself is exercised for all three conditions).
    check(tree16_streamed_qsa_tree_supported(true, true, true),
          "streamed qsa: marker + all-indexed + BF16/rk4v4 storage -> supported");
    check(!tree16_streamed_qsa_tree_supported(false, true, true),
          "streamed qsa: device marker false -> chain");
    check(!tree16_streamed_qsa_tree_supported(true, false, true),
          "streamed qsa: dense attention layer present -> chain");
    check(!tree16_streamed_qsa_tree_supported(true, true, false),
          "streamed qsa: unsupported storage -> chain");
    (void)tree16_streamed_qsa_device_ready; // placeholder now; replaced by the QSA streamed marker
}

// T16 task-67: the Forward selector/frame work and the Finish valid_nodes synchronize are skipped
// for rounds that fail the cheap host gate (long context outside the dense-equivalent QSA subset,
// non-greedy, grammar, partial extent, no headroom grant, env off / capture / warm). The chain
// proposal is unaffected; the selector never writes drafts/proposal_q.
void test_proposal_gate() {
    Tree16ProposalRoundFacts f;
    f.env_on = true;
    f.headroom_granted = true;
    f.all_rows_greedy = true;
    f.any_grammar_masked = false;
    f.full_extent = true;
    f.indexed_attention_present = false;
    f.qsa_subset_ok = true;
    check(tree16_proposal_selector_allowed(f),
          "proposal gate: tree env on + headroom + greedy + full extent -> selector allowed");
    { Tree16ProposalRoundFacts g = f; g.env_on = false;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: NINFER_DF2_TREE16_CAL=0/capture/warm -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.headroom_granted = false;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: no tree scratch headroom grant -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.all_rows_greedy = false;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: non-greedy round -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.any_grammar_masked = true;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: grammar-constrained round -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.full_extent = false;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: partial proposal extent -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.indexed_attention_present = true; g.qsa_subset_ok = false;
      check(!tree16_proposal_selector_allowed(g),
            "proposal gate: QSA frontier+width over 4*S (long context) -> selector skipped"); }
    { Tree16ProposalRoundFacts g = f; g.indexed_attention_present = true; g.qsa_subset_ok = true;
      check(tree16_proposal_selector_allowed(g),
            "proposal gate: indexed pack inside the dense-equivalent subset -> selector allowed"); }
    // Conservative width arithmetic: frontier + width <= 4 * selection_blocks.
    check(42 + 13 <= 4 * 512, "proposal gate: short prefix 42 + d12 width 13 inside S=512 subset");
    check(!(60000 + 13 <= 4 * 512), "proposal gate: 60k prefix outside S=512 subset");
}

} // namespace

int main() {
    test_budget();
    test_invalid_geometry();
    test_dfs_schedule();
    test_greedy_accept();
    test_gate();
    test_dense_helpers();
    test_readiness();
    test_default_on();
    test_capture_bypass();
    test_proposal_gate();
    if (g_fail == 0) {
        std::printf("tree16_state_test: OK (%d checks: budget + geometry + exhaustive/random DFS "
                    "schedule + greedy accept vs walk + tier gate + dense helpers)\n",
                    g_checks);
    } else {
        std::printf("tree16_state_test: %d failure(s) of %d checks\n", g_fail, g_checks);
    }
    return g_fail == 0 ? 0 : 1;
}
