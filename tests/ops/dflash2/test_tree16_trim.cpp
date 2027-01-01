// Host gate for T16 task-87: opt-in Tree-16 verify-rectangle trim (NINFER_DF2_TREE16_TRIM).
//
// Pure host code, no GPU/model. Pins:
//   * the trim env parser (default off; truthy "1"/"on"/"true" etc.) and the round-width helper
//     df2_tree16_trim_rect_width: only trim_on && cal_on && ev_on && batch==1 && non-linear
//     EV width T with 2 <= T < width yields W = T; every other input yields width unchanged;
//   * the Finish frame-columns gate tree16_frame_columns_allowed (non-trim requires
//     frame.columns == width; trim rounds accept 2 <= frame.columns < width for batch == 1);
//   * the host verify-frame builder at max_columns = T (W = T): frame.columns == T, frame.T == T,
//     ancestor visibility/data preserved, no inert tail inside the trimmed rectangle;
//   * accept boundaries under active_T = W = T: licensed_count <= W, accepted <= T - 1, path
//     columns < T, nodes outside [0, T) never walked, commit positions base + depth.
//
// Build and run from the repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -I src -I src/ops/dflash2 -I include \
//       tests/ops/dflash2/test_tree16_trim.cpp -o tree16_trim_test
//   ./tree16_trim_test
#include "models/common/text_arch/execution/tree16_state.h"
#include "models/common/text_arch/execution/tree16_verify.h"
#include "ops/dflash2/dflash2_tree16.h"

#include <cstdint>
#include <cstdio>

namespace {

using ninfer::models::text_arch::execution::Tree16GreedyAccept;
using ninfer::models::text_arch::execution::Tree16VerifyFrame;
using ninfer::models::text_arch::execution::build_tree16_verify_frame;
using ninfer::models::text_arch::execution::tree16_frame_columns_allowed;
using ninfer::models::text_arch::execution::tree16_greedy_accept;
using ninfer::models::text_arch::execution::tree16_visible;
using strata::spec::TreePlan16;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

TreePlan16 make_linear_plan(int n, int base_tok) {
    TreePlan16 p{};
    p.T = n;
    p.tok[0] = base_tok;
    p.parent[0] = -1;
    p.depth[0] = 0;
    p.anc_mask[0] = 0u;
    p.reach[0] = 1.0f;
    for (int u = 1; u < n; ++u) {
        p.tok[u] = base_tok + u;
        p.parent[u] = u - 1;
        p.depth[u] = u;
        p.anc_mask[u] = (1u << static_cast<unsigned>(u)) - 1u;
        p.reach[u] = 0.5f;
    }
    return p;
}

TreePlan16 make_branch_plan() {
    struct Edge {
        int parent;
        int depth;
    };
    static constexpr Edge edges[8] = {
        {-1, 0}, {0, 1}, {0, 1}, {1, 2}, {1, 2}, {3, 3}, {2, 2}, {6, 3},
    };
    TreePlan16 p{};
    p.T = 8;
    for (int u = 0; u < 8; ++u) {
        p.tok[u] = 100 + u;
        p.parent[u] = edges[u].parent;
        p.depth[u] = edges[u].depth;
        p.reach[u] = (u == 0) ? 1.0f : 0.5f;
        p.anc_mask[u] = 0u;
        if (u > 0) {
            p.anc_mask[u] = p.anc_mask[edges[u].parent] |
                            (1u << static_cast<unsigned>(edges[u].parent));
        }
    }
    return p;
}

void test_trim_env() {
    using strata::spec::df2_tree16_trim_value_enabled;
    check(!df2_tree16_trim_value_enabled(nullptr), "trim env: unset -> off");
    check(!df2_tree16_trim_value_enabled(""), "trim env: empty -> off");
    check(!df2_tree16_trim_value_enabled("0"), "trim env: 0 -> off");
    check(!df2_tree16_trim_value_enabled("false"), "trim env: false -> off");
    check(!df2_tree16_trim_value_enabled("OFF"), "trim env: OFF -> off");
    check(!df2_tree16_trim_value_enabled("no"), "trim env: no -> off");
    check(df2_tree16_trim_value_enabled("1"), "trim env: 1 -> on");
    check(df2_tree16_trim_value_enabled("on"), "trim env: on -> on");
    check(df2_tree16_trim_value_enabled("true"), "trim env: true -> on");
}

void test_trim_rect_width() {
    using strata::spec::df2_tree16_trim_rect_width;
    constexpr int width = 13;  // k = 12 -> k + 1
    // All three switches on, single row, non-linear T in (2, width): trimmed to T.
    for (int T = 2; T < width; ++T) {
        check(df2_tree16_trim_rect_width(true, true, true, 1, width, T, false) == T,
              "trim rect: CAL+EV+trim, batch=1, 2<=T<width -> W=T");
    }
    // Each switch off keeps the full width.
    check(df2_tree16_trim_rect_width(false, true, true, 1, width, 5, false) == width,
          "trim rect: trim env off -> width");
    check(df2_tree16_trim_rect_width(true, false, true, 1, width, 5, false) == width,
          "trim rect: CAL off -> width");
    check(df2_tree16_trim_rect_width(true, true, false, 1, width, 5, false) == width,
          "trim rect: EV off -> width");
    // Only batch == 1 trims.
    check(df2_tree16_trim_rect_width(true, true, true, 2, width, 5, false) == width,
          "trim rect: batch=2 -> width");
    check(df2_tree16_trim_rect_width(true, true, true, 8, width, 5, false) == width,
          "trim rect: batch=8 -> width");
    // T bounds: T must be in [2, width) and <= 16.
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, 1, false) == width,
          "trim rect: T=1 stays width");
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, 0, false) == width,
          "trim rect: T=0 stays width");
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, width, false) == width,
          "trim rect: T==width stays width");
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, width + 1, false) == width,
          "trim rect: T>width stays width");
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, 17, false) == width,
          "trim rect: T=17 stays width");
    // Linear-prefix chain fallback never trims.
    check(df2_tree16_trim_rect_width(true, true, true, 1, width, 5, true) == width,
          "trim rect: linear-prefix fallback -> width");
    // k=7 (width=8): T=6 trims, T=8 stays width.
    check(df2_tree16_trim_rect_width(true, true, true, 1, 8, 6, false) == 6,
          "trim rect: k=7 width=8 T=6 -> 6");
    check(df2_tree16_trim_rect_width(true, true, true, 1, 8, 8, false) == 8,
          "trim rect: k=7 width=8 T=8 -> 8");
}

void test_frame_columns_gate() {
    using ninfer::models::text_arch::execution::tree16_frame_columns_allowed;
    check(tree16_frame_columns_allowed(13, 13, false, 1),
          "frame gate: non-trim full width allowed");
    check(tree16_frame_columns_allowed(13, 13, true, 1),
          "frame gate: trim round full width allowed");
    check(!tree16_frame_columns_allowed(5, 13, false, 1),
          "frame gate: non-trim narrower frame rejected");
    check(tree16_frame_columns_allowed(5, 13, true, 1),
          "frame gate: trim round narrower frame (batch=1) allowed");
    check(!tree16_frame_columns_allowed(1, 13, true, 1),
          "frame gate: frame_columns=1 rejected (trim requires W>=2)");
    check(!tree16_frame_columns_allowed(5, 13, true, 2),
          "frame gate: trim round requires batch=1");
    check(!tree16_frame_columns_allowed(0, 13, true, 1),
          "frame gate: invalidated frame (columns=0) rejected");
    check(!tree16_frame_columns_allowed(14, 13, true, 1),
          "frame gate: frame wider than width rejected");
}

void test_trimmed_frame_and_accept() {
    using ninfer::models::text_arch::execution::kTree16VerifyColumns;
    const TreePlan16 branch = make_branch_plan();
    const Tree16VerifyFrame frame = build_tree16_verify_frame(branch, /*max_columns=*/5, 1000, 2000);
    check(frame.columns == 5, "trim frame: columns = T");
    check(frame.T == 5, "trim frame: live nodes T = min(plan.T, columns)");
    for (int u = 0; u < 5; ++u) {
        check(frame.ids[u] == branch.tok[u], "trim frame: ids follow plan");
        check(frame.cache_positions[u] == 1000 + branch.depth[u],
              "trim frame: cache position = base + depth");
        check(frame.rope_positions[u] == 2000 + branch.depth[u],
              "trim frame: rope position = rope base + depth");
        const std::uint32_t live_mask = (1u << static_cast<unsigned>(frame.T)) - 1u;
        check(frame.visible[u] == ((branch.anc_mask[u] | (1u << static_cast<unsigned>(u))) & live_mask),
              "trim frame: visible band limited to live T");
    }
    check(tree16_visible(frame, 3, 1) && tree16_visible(frame, 3, 3) && !tree16_visible(frame, 3, 2),
          "trim frame: ancestor visibility preserved");
    check(!tree16_visible(frame, 3, 5) && !tree16_visible(frame, 4, 5),
          "trim frame: columns >= T are invisible");
    check(frame.columns == frame.T, "trim frame: no inert tail when columns == T");

    // Full-width frame with a 5-node plan keeps the inert tail (non-trim path unchanged).
    const TreePlan16 tail_plan = make_linear_plan(5, 300);
    const Tree16VerifyFrame full = build_tree16_verify_frame(tail_plan, /*max_columns=*/8, 1000, 2000);
    check(full.columns == 8 && full.T == 5, "non-trim frame: columns=8, T=5");
    check(full.visible[5] == 0u && full.visible[7] == 0u && full.ids[6] == tail_plan.tok[0],
          "non-trim frame: inert tail repeats anchor with zero visibility");

    // Accept with active_T = W = 5 on a linear chain: every live node matches, the child beyond
    // active_T is never walked, so accepted == T - 1 and licensed_count == T == W.
    const TreePlan16 linear = make_linear_plan(8, 500);
    std::int32_t targets[kTree16VerifyColumns] = {};
    for (int u = 0; u < 5; ++u) { targets[u] = linear.tok[u + 1]; }
    Tree16GreedyAccept acc{};
    check(tree16_greedy_accept(linear, /*active_T=*/5, targets, /*base_position=*/40, acc),
          "trim accept: greedy accept runs");
    check(acc.valid && acc.accepted == 4, "trim accept: accepted == T-1");
    check(acc.licensed_count == 5, "trim accept: licensed_count == T == W");
    for (int u = 0; u < 5; ++u) {
        check(acc.path[u] == u, "trim accept: linear path columns 0..T-1");
        check(acc.commit_positions[u] == 40 + u, "trim accept: commit position base + k");
        check(acc.emitted[u] == linear.tok[u + 1], "trim accept: emitted token from target");
    }
    check(acc.accepted <= 4, "trim accept: accepted never exceeds W-1");

    // Branching accept at active_T = 4: root -> 1 -> 3, then node 3's only child (5) lies outside
    // [0, T), so the walk stops there. Node 2 is a sibling at depth 1 and is never taken.
    std::int32_t btargets[kTree16VerifyColumns] = {};
    btargets[0] = branch.tok[1];
    btargets[1] = branch.tok[3];
    btargets[2] = branch.tok[6];
    btargets[3] = branch.tok[5];
    Tree16GreedyAccept bacc{};
    check(tree16_greedy_accept(branch, /*active_T=*/4, btargets, 70, bacc),
          "trim accept: branching accept runs");
    check(bacc.valid && bacc.accepted == 2 && bacc.licensed_count == 3,
          "trim accept: branching path 0->1->3 accepts 2 drafts");
    check(bacc.path[0] == 0 && bacc.path[1] == 1 && bacc.path[2] == 3,
          "trim accept: branching path columns inside [0, T)");
    check(bacc.emitted[0] == branch.tok[1] && bacc.emitted[1] == branch.tok[3] &&
              bacc.emitted[2] == branch.tok[5],
          "trim accept: emitted tokens follow target at path nodes");
    check(bacc.commit_positions[0] == 70 && bacc.commit_positions[1] == 71 &&
              bacc.commit_positions[2] == 72,
          "trim accept: commit positions base + depth (contiguous)");

    // Root target token equal to a grandchild (not a child in [0, T)) stops at the anchor.
    std::int32_t stop_targets[kTree16VerifyColumns] = {};
    stop_targets[0] = branch.tok[6];
    Tree16GreedyAccept stop{};
    check(tree16_greedy_accept(branch, /*active_T=*/4, stop_targets, 70, stop),
          "trim accept: non-child root target runs");
    check(stop.valid && stop.accepted == 0 && stop.licensed_count == 1 && stop.path[0] == 0,
          "trim accept: non-child target licenses only the anchor");
    check(stop.emitted[0] == branch.tok[6], "trim accept: anchor emits the target token");
}

} // namespace

int main() {
    test_trim_env();
    test_trim_rect_width();
    test_frame_columns_gate();
    test_trimmed_frame_and_accept();
    if (failures != 0) {
        std::fprintf(stderr, "tree16_trim_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("tree16_trim_test: OK (trim env, W=T rect rule, frame-columns gate, trimmed frame "
                "geometry, accept boundaries)\n");
    return 0;
}
