// Host-only gate for the Tree-16 QSA tree-aware verify planner/reference (task-52).
//
// Covers:
//   * frame validation (tree ancestor masks, depth -> cache/rope positions, capacity);
//   * per-node chain / logical-position / physical-staging-cell planning;
//   * logical indexer selection -> physical cells remap (committed blocks, straddling blocks,
//     tail, appended ancestors, sibling isolation);
//   * host reference attention: single-path tree == chain (dense and sparse; exact same token
//     order), sibling isolation, output gate, empty selection;
//   * accept commit plan (accepted path only, in-place ascending, rejected columns excluded);
//   * the dense-equivalent visible limit helpers and the device_ready marker (task-55: the BF16
//     non-streamed paged dense-equivalent subset is implemented, so device_ready is true);
//   * task-64: rk4v4 non-streamed paged support markers and the staged rk4v4 cell layout
//     constants (272 bytes = K data 128 + K scale 8 + V data 128 + V scale 8).
//   * task-66: streamed QSA tree device marker (shadow verify + stream accept commit).

#include "ops/softmax_attention/qsa/qsa_tree16.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer::ops::detail::qsa;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::fprintf(stderr, "qsa tree16: %s failed\n", label.c_str());
        ++failures;
    }
}

QsaTree16Frame make_frame(const std::vector<int>& parents, int columns, int base,
                          int base_rope = 100) {
    QsaTree16Frame f{};
    f.columns = columns;
    f.T = static_cast<int>(parents.size());
    std::vector<int> depth(parents.size(), 0);
    std::vector<std::uint32_t> vis(parents.size(), 0);
    for (int u = 0; u < f.T; ++u) {
        const int p = parents[static_cast<std::size_t>(u)];
        depth[static_cast<std::size_t>(u)] =
            p < 0 ? 0 : depth[static_cast<std::size_t>(p)] + 1;
        vis[static_cast<std::size_t>(u)] =
            (p < 0 ? 0u : vis[static_cast<std::size_t>(p)]) | (1u << u);
        f.cache_positions[u] = base + depth[static_cast<std::size_t>(u)];
        f.rope_positions[u] = base_rope + depth[static_cast<std::size_t>(u)];
        f.visible[u] = vis[static_cast<std::size_t>(u)];
    }
    for (int u = f.T; u < columns; ++u) {
        f.cache_positions[u] = base + depth.back();
        f.rope_positions[u] = base_rope + depth.back();
        f.visible[u] = 0u;
    }
    return f;
}

float val(int kind, int cell, int kvh, int d) {
    int x = (kind * 131 + cell * 37 + kvh * 11 + d * 7 + 3) % 23;
    return static_cast<float>(x - 11) * 0.05f;
}

struct KVTables {
    int base = 0;
    int columns = 0;
    int kv_heads = 1;
    int head_dim = 4;
    std::vector<float> ck, cv, sk, sv;
    KVTables(int b, int cols, int kvh, int hd) : base(b), columns(cols), kv_heads(kvh), head_dim(hd) {
        ck.resize(static_cast<std::size_t>(base * kvh * hd));
        cv.resize(ck.size());
        sk.resize(static_cast<std::size_t>(columns * kvh * hd));
        sv.resize(sk.size());
        for (int t = 0; t < base; ++t)
            for (int h = 0; h < kvh; ++h)
                for (int d = 0; d < hd; ++d) {
                    const std::size_t i =
                        (static_cast<std::size_t>(t) * kvh + h) * hd + d;
                    ck[i] = val(1, t, h, d);
                    cv[i] = val(2, t, h, d);
                }
        for (int c = 0; c < columns; ++c)
            for (int h = 0; h < kvh; ++h)
                for (int d = 0; d < hd; ++d) {
                    const std::size_t i = (static_cast<std::size_t>(c) * kvh + h) * hd + d;
                    sk[i] = val(3, c, h, d);
                    sv[i] = val(4, c, h, d);
                }
    }
};

bool same_cells(const std::vector<int>& a, const std::vector<int>& b) {
    return a == b;
}

void frame_validation() {
    const QsaTree16Frame valid = make_frame({-1, 0, 1, 0, 3, 1}, 16, 8);
    check(qsa_tree16_validate_frame(valid, 8) == QsaTree16FrameError::None, "valid frame");
    check(qsa_tree16_validate_frame(valid, 8, 14) == QsaTree16FrameError::None,
          "valid frame at capacity");
    check(qsa_tree16_validate_frame(valid, 8, 13) == QsaTree16FrameError::CapacityExceeded,
          "capacity overflow");
    check(qsa_tree16_validate_frame(valid, -1) == QsaTree16FrameError::BadBasePosition,
          "negative base");
    {
        QsaTree16Frame f = valid;
        f.columns = 0;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadColumns, "columns 0");
        f.columns = 17;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadColumns, "columns 17");
        f = valid;
        f.T = 0;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadLiveNodes, "T 0");
        f.T = 17;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadLiveNodes, "T too big");
    }
    {
        QsaTree16Frame f = valid;
        f.cache_positions[4] += 1;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadCachePosition,
              "cache position depth mismatch");
        f = valid;
        f.rope_positions[2] += 1;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadRopePosition,
              "rope position depth mismatch");
    }
    {
        QsaTree16Frame f = valid;
        f.visible[2] = 0u; // bit u missing
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadVisibleMask,
              "bit u missing");
        f = valid;
        f.visible[1] |= (1u << 2); // ancestor column > u
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadVisibleMask,
              "ancestor column greater than node");
        f = valid;
        f.visible[2] = (1u << 1) | (1u << 2); // drops ancestor 0 but keeps 1
        f.cache_positions[2] = 8 + 1;        // keep depth-consistency so transitivity is checked
        f.rope_positions[2] = 100 + 1;
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::NonTransitiveVisible,
              "non-transitive visible mask");
        f = valid;
        f.visible[2] = (1u << 0) | (1u << 1); // drops bit u itself
        check(qsa_tree16_validate_frame(f, 8) == QsaTree16FrameError::BadVisibleMask,
              "inclusive mask must contain the node bit");
    }
}

void plan_cases() {
    const QsaTree16Frame frame = make_frame({-1, 0, 1, 0, 3, 1}, 16, 8);
    QsaTree16Plan plan;
    check(qsa_tree16_build_plan(frame, 8, plan), "build plan");
    check(plan.T == 6 && plan.base_position == 8 && plan.columns == 16, "plan header");
    check(plan.node[2].depth == 2 && plan.node[2].chain_length == 3 &&
              plan.node[2].logical_position == 10 && plan.node[2].candidate_blocks == 2 &&
              plan.node[2].tail_first_logical == 8 && plan.node[2].tail_logical_tokens == 3,
          "node 2 logical step");
    check(plan.node[2].chain_columns[0] == 0 && plan.node[2].chain_columns[1] == 1 &&
              plan.node[2].chain_columns[2] == 2,
          "node 2 chain columns");
    check(plan.node[4].chain_columns[0] == 0 && plan.node[4].chain_columns[1] == 3 &&
              plan.node[4].chain_columns[2] == 4,
          "node 4 chain columns");
    check(plan.node[5].chain_columns[0] == 0 && plan.node[5].chain_columns[1] == 1 &&
              plan.node[5].chain_columns[2] == 5,
          "node 5 chain columns");
    check(plan.node[4].staging_cell == 12 && plan.node[5].staging_cell == 13,
          "staging cell = base + column");
    check(qsa_tree16_physical_cell(plan, 4, 7) == 7, "physical committed token");
    check(qsa_tree16_physical_cell(plan, 4, 8) == 8, "physical logical token base+0");
    check(qsa_tree16_physical_cell(plan, 4, 9) == 11, "physical logical token base+1 -> col 3");
    check(qsa_tree16_physical_cell(plan, 4, 10) == 12, "physical logical token base+2 -> col 4");
    check(qsa_tree16_physical_cell(plan, 4, 11) == -1, "physical token past logical position");
    // task-55 dense-equivalent subset: every node's logical position + 1 must be <= 4*S.
    check(qsa_tree16_dense_subset_visible_limit(512) == 2048,
          "dense subset limit = 4 * selection_blocks");
    check(qsa_tree16_dense_subset_visible_limit(0) == 0, "degenerate selection limit");
    check(qsa_tree16_plan_within_dense_subset(plan, 3), "plan within dense subset (11 <= 12)");
    check(!qsa_tree16_plan_within_dense_subset(plan, 2), "plan outside dense subset (11 > 8)");
    check(qsa_tree16_plan_within_dense_subset(plan, 512), "plan within default dense subset");
    check(!qsa_tree16_build_plan(make_frame({-1, 0}, 1, 8), 8, plan),
          "build plan rejects bad frame (T > columns)");
}

void selection_remap() {
    const QsaTree16Frame frame = make_frame({-1, 0, 1, 0, 3, 1}, 16, 8);
    QsaTree16Plan plan;
    check(qsa_tree16_build_plan(frame, 8, plan), "remap build plan");
    {
        const int blocks[2] = {0, 1};
        const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 4, blocks, 2);
        check(same_cells(sel.committed_block_ids, {0, 1}), "node4 committed blocks");
        check(sel.committed_token_ids.empty(), "node4 no committed tokens");
        check(same_cells(sel.staging_cells, {8, 11, 12}), "node4 ancestor staging cells");
        const std::vector<int> cells = qsa_tree16_selection_cells(sel);
        check(same_cells(cells, {0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12}), "node4 selection cells");
        check(!same_cells(cells, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
              "node4 never reads siblings 1/2");
    }
    {
        const int blocks[1] = {0};
        const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 4, blocks, 1);
        check(same_cells(sel.committed_block_ids, {0}), "node4 block0 only");
        check(same_cells(sel.staging_cells, {8, 11, 12}), "node4 block0 tail+ancestors");
        check(same_cells(qsa_tree16_selection_cells(sel), {0, 1, 2, 3, 8, 11, 12}),
              "node4 block0 cells");
    }
    {
        const int blocks[1] = {1};
        const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 5, blocks, 1);
        check(same_cells(sel.committed_block_ids, {1}), "node5 block1");
        check(same_cells(sel.staging_cells, {8, 9, 13}), "node5 tail+ancestors");
        check(same_cells(qsa_tree16_selection_cells(sel), {4, 5, 6, 7, 8, 9, 13}),
              "node5 cells");
    }
    // A base position that is not 4-token aligned: a selected logical block can straddle the
    // committed prefix and the tree staging cells.
    {
        const QsaTree16Frame f10 = make_frame({-1, 0, 1, 0, 3, 1}, 16, 10);
        QsaTree16Plan p10;
        check(qsa_tree16_build_plan(f10, 10, p10), "straddle build plan");
        const int blocks[3] = {0, 1, 2};
        const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(p10, 3, blocks, 3);
        check(same_cells(sel.committed_block_ids, {0, 1}), "straddle committed blocks");
        check(same_cells(sel.committed_token_ids, {8, 9}), "straddle committed tokens");
        check(same_cells(sel.staging_cells, {10, 13}), "straddle staging cells (chain 0,3)");
        check(same_cells(qsa_tree16_selection_cells(sel), {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13}),
              "straddle selection cells");
        const int tail_empty[1] = {0};
        const QsaTree16SelectionPlan s1 = qsa_tree16_remap_selection(p10, 3, tail_empty, 1);
        check(s1.logical_tail_first == 12 && s1.logical_tail_tokens == 0, "tail metadata");
    }
    // Non-ancestor / out-of-range ids are ignored; duplicates are normalized.
    {
        const int blocks[4] = {1, 1, -1, 99};
        const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 4, blocks, 4);
        check(same_cells(sel.committed_block_ids, {1}), "invalid/duplicate ids ignored");
    }
}

struct QueryTables {
    std::vector<float> q, gate;
    QueryTables(int q_heads, int head_dim) {
        q.resize(static_cast<std::size_t>(q_heads * head_dim));
        gate.resize(q.size());
        for (int h = 0; h < q_heads; ++h)
            for (int d = 0; d < head_dim; ++d) {
                const std::size_t i = static_cast<std::size_t>(h * head_dim + d);
                q[i] = val(5, h, 0, d);
                gate[i] = val(6, h, 0, d);
            }
    }
};

QsaTree16ReferenceInputs make_inputs(const QsaTree16Plan& plan, const KVTables& kv,
                                     const QueryTables& qt, int node, bool with_gate) {
    QsaTree16ReferenceInputs in;
    in.plan = &plan;
    in.node = node;
    in.query = qt.q.data();
    in.gate = with_gate ? qt.gate.data() : nullptr;
    in.committed_k = kv.ck.data();
    in.committed_v = kv.cv.data();
    in.staging_k = kv.sk.data();
    in.staging_v = kv.sv.data();
    in.head_dim = kv.head_dim;
    in.q_heads = 2;
    in.kv_heads = kv.kv_heads;
    return in;
}

void reference_consistency() {
    const int hd = 4;
    const int kvh = 1;
    const int qh = 2;
    // Single path (chain) T=4 at base 8: tree dense reference must equal chain dense reference.
    {
        const QsaTree16Frame chain = make_frame({-1, 0, 1, 2}, 16, 8);
        QsaTree16Plan plan;
        check(qsa_tree16_build_plan(chain, 8, plan), "chain plan");
        KVTables kv(8, 16, kvh, hd);
        QueryTables qt(qh, hd);
        std::vector<float> tree_out, chain_out;
        for (int node = 0; node < 4; ++node) {
            QsaTree16ReferenceInputs in = make_inputs(plan, kv, qt, node, false);
            check(qsa_tree16_reference_attention_dense(in, tree_out), "tree dense ref");
            check(qsa_tree16_reference_attention_chain(in, node + 1, chain_out),
                  "chain dense ref");
            check(tree_out == chain_out, "chain node dense tree == chain");
        }
        // With output gate.
        QsaTree16ReferenceInputs in = make_inputs(plan, kv, qt, 3, true);
        std::vector<float> gated, plain;
        QsaTree16ReferenceInputs plain_in = in;
        plain_in.gate = nullptr;
        check(qsa_tree16_reference_attention_dense(in, gated), "gated ref");
        check(qsa_tree16_reference_attention_dense(plain_in, plain), "plain ref");
        bool gate_ok = true;
        for (std::size_t i = 0; i < gated.size(); ++i) {
            const float x = qt.gate[i];
            const float sig = 1.0f / (1.0f + std::exp(-x));
            if (std::fabs(gated[i] - plain[i] * sig) > 1e-6f) gate_ok = false;
        }
        check(gate_ok, "output gate multiplies sigmoid");
    }
    // Sparse chain reference: remapped selection cells equal the logical chain token set, and the
    // sparse reference equals the direct cell reference (same token order).
    {
        const int base = 10;
        const QsaTree16Frame chain = make_frame({-1, 0, 1, 2}, 16, base);
        QsaTree16Plan plan;
        check(qsa_tree16_build_plan(chain, base, plan), "sparse chain plan");
        KVTables kv(base, 16, kvh, hd);
        QueryTables qt(qh, hd);
        QsaTree16ReferenceInputs in = make_inputs(plan, kv, qt, 3, false);
        {
            const int blocks[1] = {1};
            const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 3, blocks, 1);
            const std::vector<int> expected = {4, 5, 6, 7, 10, 11, 12, 13};
            check(same_cells(qsa_tree16_selection_cells(sel), expected),
                  "sparse chain selection cells (block 1)");
            std::vector<float> sparse_out, direct_out;
            check(qsa_tree16_reference_attention_sparse(in, sel, sparse_out), "sparse ref");
            check(qsa_tree16_reference_attention_cells(in, expected, direct_out),
                  "direct cells ref");
            check(sparse_out == direct_out, "sparse chain == direct cells");
        }
        {
            const int blocks[1] = {2};
            const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 3, blocks, 1);
            // Block 2 (logical 8..11) straddles base 10: committed 8,9 + chain 0,1 (cells 10,11);
            // tail 12,13 = chain 2,3 (cells 12,13); ancestors append 10..13.
            const std::vector<int> expected = {8, 9, 10, 11, 12, 13};
            check(same_cells(qsa_tree16_selection_cells(sel), expected),
                  "sparse chain selection cells (straddle block 2)");
            std::vector<float> sparse_out, direct_out;
            check(qsa_tree16_reference_attention_sparse(in, sel, sparse_out), "straddle sparse");
            check(qsa_tree16_reference_attention_cells(in, expected, direct_out),
                  "straddle direct");
            check(sparse_out == direct_out, "straddle sparse == direct cells");
        }
        {
            const int blocks[1] = {0};
            const QsaTree16SelectionPlan sel = qsa_tree16_remap_selection(plan, 3, blocks, 1);
            const std::vector<int> expected = {0, 1, 2, 3, 10, 11, 12, 13};
            check(same_cells(qsa_tree16_selection_cells(sel), expected),
                  "sparse chain selection cells (block 0 + tail + ancestors)");
        }
    }
    // Sibling isolation: a non-ancestor column never enters a node's cells and mutating its
    // staging K/V does not change the node's output.
    {
        const QsaTree16Frame frame = make_frame({-1, 0, 1, 0, 3, 1}, 16, 8);
        QsaTree16Plan plan;
        check(qsa_tree16_build_plan(frame, 8, plan), "tree plan");
        KVTables kv(8, 16, kvh, hd);
        QueryTables qt(qh, hd);
        QsaTree16ReferenceInputs in4 = make_inputs(plan, kv, qt, 4, true);
        std::vector<float> before, after;
        check(qsa_tree16_reference_attention_dense(in4, before), "node4 dense before");
        // Siblings 1,2,5 and unrelated node 9/10 columns must not affect node 4 (chain 0,3,4).
        for (int col : {1, 2, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15}) {
            for (int h = 0; h < kvh; ++h)
                for (int d = 0; d < hd; ++d) {
                    const std::size_t i = (static_cast<std::size_t>(col) * kvh + h) * hd + d;
                    kv.sk[i] += 10.0f;
                    kv.sv[i] -= 7.0f;
                }
        }
        check(qsa_tree16_reference_attention_dense(in4, after), "node4 dense after");
        check(before == after, "node4 sibling isolation");
        // Mutating an ancestor column (3) must change the output.
        for (int h = 0; h < kvh; ++h)
            for (int d = 0; d < hd; ++d) {
                const std::size_t i = (static_cast<std::size_t>(3) * kvh + h) * hd + d;
                kv.sk[i] += 1.0f;
            }
        std::vector<float> changed;
        check(qsa_tree16_reference_attention_dense(in4, changed), "node4 dense changed");
        check(changed != before, "node4 sees its ancestor");
        std::vector<float> empty_out;
        // Empty visible set (only possible for a synthetic cell list) produces exact zeros.
        check(qsa_tree16_reference_attention_cells(in4, std::vector<int>{}, empty_out) &&
                  empty_out.size() == static_cast<std::size_t>(qh * hd),
              "empty cell list accepted");
        bool all_zero = true;
        for (float x : empty_out)
            if (x != 0.0f) all_zero = false;
        check(all_zero, "empty cell list -> zero output");
    }
}

void commit_cases() {
    const QsaTree16Frame frame = make_frame({-1, 0, 1, 0, 3, 1}, 16, 8);
    QsaTree16Plan plan;
    check(qsa_tree16_build_plan(frame, 8, plan), "commit plan");
    QsaTree16CommitPlan commit;
    {
        const int path[3] = {0, 1, 2};
        check(qsa_tree16_build_commit_plan(plan, path, 3, commit), "commit path 0,1,2");
        check(commit.accepted_tokens == 3 && commit.accepted_path_mask == 0b111u,
              "commit path mask");
        check(commit.source_cells[0] == 8 && commit.source_cells[1] == 9 &&
                  commit.source_cells[2] == 10,
              "commit sources 0,1,2");
        check(commit.destination_cells[0] == 8 && commit.destination_cells[1] == 9 &&
                  commit.destination_cells[2] == 10,
              "commit destinations 0,1,2");
    }
    {
        const int path[3] = {0, 3, 4};
        check(qsa_tree16_build_commit_plan(plan, path, 3, commit), "commit path 0,3,4");
        check(commit.source_cells[1] == 11 && commit.source_cells[2] == 12 &&
                  commit.destination_cells[1] == 9 && commit.destination_cells[2] == 10 &&
                  commit.accepted_path_mask == ((1u << 0) | (1u << 3) | (1u << 4)),
              "commit sources/dests 0,3,4");
        // Apply on a flat cell buffer: only accepted path cells land in base..base+2.
        constexpr int cells_n = 24;
        constexpr std::size_t cell_bytes = 4;
        std::vector<std::uint8_t> buffer(static_cast<std::size_t>(cells_n) * cell_bytes, 0u);
        for (int c = 0; c < cells_n; ++c) {
            const std::uint32_t marker = 0x1000u + static_cast<std::uint32_t>(c);
            std::memcpy(buffer.data() + static_cast<std::size_t>(c) * cell_bytes, &marker,
                        cell_bytes);
        }
        check(qsa_tree16_apply_commit(commit, buffer.data(), cell_bytes), "apply commit");
        auto marker_at = [&](int c) {
            std::uint32_t m = 0;
            std::memcpy(&m, buffer.data() + static_cast<std::size_t>(c) * cell_bytes,
                        cell_bytes);
            return m;
        };
        check(marker_at(8) == 0x1000u + 8u, "commit dest 8 = node 0");
        check(marker_at(9) == 0x1000u + 11u, "commit dest 9 = node 3 (source 11)");
        check(marker_at(10) == 0x1000u + 12u, "commit dest 10 = node 4 (source 12)");
        check(marker_at(11) == 0x1000u + 11u, "commit leaves cells past accepted range untouched");
        check(marker_at(7) == 0x1000u + 7u, "commit leaves committed prefix untouched");
    }
    // Invalid paths.
    {
        const int bad_dup[3] = {0, 1, 1};
        check(!qsa_tree16_build_commit_plan(plan, bad_dup, 3, commit), "duplicate path rejected");
        const int bad_depth[2] = {0, 2};
        check(!qsa_tree16_build_commit_plan(plan, bad_depth, 2, commit),
              "depth mismatch rejected");
        const int bad_root[2] = {1, 2};
        check(!qsa_tree16_build_commit_plan(plan, bad_root, 2, commit),
              "path must start at anchor root");
        const int bad_chain[3] = {0, 3, 5};
        check(!qsa_tree16_build_commit_plan(plan, bad_chain, 3, commit),
              "non-ancestor path rejected");
        const int bad_range[2] = {0, 99};
        check(!qsa_tree16_build_commit_plan(plan, bad_range, 2, commit),
              "out-of-range column rejected");
        const int ok[1] = {0};
        check(qsa_tree16_build_commit_plan(plan, ok, 1, commit), "single anchor path accepted");
        check(qsa_tree16_build_commit_plan(plan, nullptr, 0, commit) == true &&
                  commit.accepted_tokens == 0,
              "empty accept path is a no-op");
        check(!qsa_tree16_build_commit_plan(plan, nullptr, 1, commit),
              "null path with tokens rejected");
    }
}

// task-89 (Tree-16 verify rectangle trim): the verify rectangle width W = T = tb.columns
// (batch == 1) can be any value in [1, k+1 <= 16] selected per round by the EV policy. The QSA
// tree frame/plan/remap/reference/commit contract is exercised at W < 16 with no inert tail
// columns (T == W), plus one mixed shape (W = 8, T = 5) where the tail stays inert.
void trimmed_width_cases() {
    const int hd = 4;
    const int kvh = 1;
    const int qh = 2;
    const int base = 11;
    const int limit = qsa_tree16_dense_subset_visible_limit(512);
    for (int W : {1, 2, 3, 4, 6, 8, 13, 16}) {
        std::vector<int> chain_parents(static_cast<std::size_t>(W));
        chain_parents[0] = -1;
        for (int u = 1; u < W; ++u) chain_parents[static_cast<std::size_t>(u)] = u - 1;
        const QsaTree16Frame chain = make_frame(chain_parents, W, base);
        check(chain.columns == W && chain.T == W, "trim W: chain frame columns == T == W");
        check(qsa_tree16_validate_frame(chain, base) == QsaTree16FrameError::None,
              "trim W: chain frame validates");
        check(qsa_tree16_validate_frame(chain, base, base + W) == QsaTree16FrameError::None,
              "trim W: chain frame fits base + T capacity");
        check(qsa_tree16_validate_frame(chain, base, base + W - 1) ==
                  QsaTree16FrameError::CapacityExceeded,
              "trim W: capacity tracks T = W, not the untrimmed width");
        QsaTree16Plan plan;
        check(qsa_tree16_build_plan(chain, base, plan), "trim W: chain plan builds");
        check(plan.columns == W && plan.T == W && plan.base_position == base,
              "trim W: plan columns/T/base carry W");
        bool chain_ok = true;
        for (int u = 0; u < W; ++u) {
            if (plan.node[u].depth != u || plan.node[u].chain_length != u + 1 ||
                plan.node[u].staging_cell != base + u ||
                plan.node[u].logical_position != base + u ||
                plan.node[u].chain_columns[u] != u) {
                chain_ok = false;
            }
        }
        check(chain_ok, "trim W: chain node plan (depth/staging/logical/chain column)");
        check(qsa_tree16_plan_within_dense_subset(plan, 512),
              "trim W: chain plan inside the dense subset");
        // Dense-subset boundary uses base + T (= base + W trimmed), not base + columns of the
        // untrimmed rectangle.
        {
            QsaTree16Plan edge;
            const QsaTree16Frame edge_frame = make_frame(chain_parents, W, limit - W);
            check(qsa_tree16_build_plan(edge_frame, limit - W, edge),
                  "trim W: edge plan builds");
            check(qsa_tree16_plan_within_dense_subset(edge, 512),
                  "trim W: base + T == 4*S is inside the dense subset");
            QsaTree16Plan beyond;
            const QsaTree16Frame beyond_frame = make_frame(chain_parents, W, limit + 1 - W);
            check(qsa_tree16_build_plan(beyond_frame, limit + 1 - W, beyond),
                  "trim W: beyond plan builds");
            check(!qsa_tree16_plan_within_dense_subset(beyond, 512),
                  "trim W: base + T == 4*S + 1 is outside the dense subset");
        }
        // Reference attention / selection remap at the trimmed width: a chain frame's dense
        // tree reference equals the chain reference for every node, and selecting all candidate
        // blocks maps to the node's dense cells.
        {
            KVTables kv(base, W, kvh, hd);
            QueryTables qt(qh, hd);
            std::vector<float> tree_out, chain_out;
            bool ref_ok = true;
            for (int node = 0; node < W; ++node) {
                QsaTree16ReferenceInputs in = make_inputs(plan, kv, qt, node, false);
                if (!qsa_tree16_reference_attention_dense(in, tree_out) ||
                    !qsa_tree16_reference_attention_chain(in, node + 1, chain_out) ||
                    tree_out != chain_out) {
                    ref_ok = false;
                }
            }
            check(ref_ok, "trim W: chain dense tree reference == chain reference");
            QsaTree16ReferenceInputs in = make_inputs(plan, kv, qt, W - 1, false);
            const int blocks_n = (base + W) / 4;
            std::vector<int> all_blocks(static_cast<std::size_t>(blocks_n));
            for (int g = 0; g < blocks_n; ++g) {
                all_blocks[static_cast<std::size_t>(g)] = g;
            }
            const QsaTree16SelectionPlan sel =
                qsa_tree16_remap_selection(plan, W - 1, all_blocks.data(), blocks_n);
            const std::vector<int> dense = qsa_tree16_dense_cells(plan, W - 1);
            check(qsa_tree16_selection_cells(sel) == dense,
                  "trim W: all-blocks selection remap equals dense cells");
            std::vector<float> sparse_out, direct_out;
            check(qsa_tree16_reference_attention_sparse(in, sel, sparse_out) &&
                      qsa_tree16_reference_attention_cells(in, dense, direct_out) &&
                      sparse_out == direct_out,
                  "trim W: sparse reference equals dense cells");
        }
        // Accept commit plan at the trimmed width: a full-width accepted path spans all W
        // nodes, a shorter prefix is accepted too, and the destination cells stay base + k.
        {
            std::vector<int> full_path(static_cast<std::size_t>(W));
            for (int k = 0; k < W; ++k) full_path[static_cast<std::size_t>(k)] = k;
            QsaTree16CommitPlan commit;
            check(qsa_tree16_build_commit_plan(plan, full_path.data(), W, commit),
                  "trim W: full-width accept path");
            check(commit.accepted_tokens == W &&
                      commit.accepted_path_mask == ((1u << W) - 1u),
                  "trim W: full-width commit mask");
            bool cells_ok = true;
            for (int k = 0; k < W; ++k) {
                if (commit.source_cells[k] != base + k ||
                    commit.destination_cells[k] != base + k) {
                    cells_ok = false;
                }
            }
            check(cells_ok, "trim W: full-width commit cells");
            if (W >= 2) {
                check(qsa_tree16_build_commit_plan(plan, full_path.data(), W - 1, commit) &&
                          commit.accepted_tokens == W - 1,
                      "trim W: prefix accept path");
            }
        }
    }
    // Mixed shape at a trimmed width: columns W = 8 but only T = 5 live nodes; tail columns
    // [5, 8) stay inert and cannot be accepted. Non-identity commit paths (0,3,4) move cells
    // base+3/base+4 to base+1/base+2 by ascending memmove.
    {
        const QsaTree16Frame frame = make_frame({-1, 0, 1, 0, 3}, 8, 10);
        check(frame.columns == 8 && frame.T == 5, "trim tail: frame columns=8 T=5");
        check(qsa_tree16_validate_frame(frame, 10) == QsaTree16FrameError::None,
              "trim tail: frame validates");
        QsaTree16Plan plan;
        check(qsa_tree16_build_plan(frame, 10, plan), "trim tail: plan builds");
        check(plan.columns == 8 && plan.T == 5, "trim tail: plan carries columns=8 T=5");
        QsaTree16CommitPlan commit;
        const int with_tail[3] = {0, 3, 5};
        check(!qsa_tree16_build_commit_plan(plan, with_tail, 3, commit),
              "trim tail: tail column cannot be accepted");
        const int ok_path[3] = {0, 3, 4};
        check(qsa_tree16_build_commit_plan(plan, ok_path, 3, commit),
              "trim tail: live path accepted");
        check(commit.source_cells[0] == 10 && commit.source_cells[1] == 13 &&
                  commit.source_cells[2] == 14,
              "trim tail: commit sources base+0/3/4");
        check(commit.destination_cells[0] == 10 && commit.destination_cells[1] == 11 &&
                  commit.destination_cells[2] == 12,
              "trim tail: commit destinations base+0/1/2");
        constexpr int cells_n = 20;
        std::vector<std::uint8_t> buffer(static_cast<std::size_t>(cells_n) * 4u, 0u);
        for (int c = 0; c < cells_n; ++c) {
            const std::uint32_t marker = 0x3000u + static_cast<std::uint32_t>(c);
            std::memcpy(buffer.data() + static_cast<std::size_t>(c) * 4u, &marker, 4u);
        }
        check(qsa_tree16_apply_commit(commit, buffer.data(), 4u),
              "trim tail: apply commit");
        auto marker_at = [&](int c) {
            std::uint32_t m = 0;
            std::memcpy(&m, buffer.data() + static_cast<std::size_t>(c) * 4u, 4u);
            return m;
        };
        check(marker_at(10) == 0x3000u + 10u, "trim tail: dest 10 = root");
        check(marker_at(11) == 0x3000u + 13u, "trim tail: dest 11 = source 13");
        check(marker_at(12) == 0x3000u + 14u, "trim tail: dest 12 = source 14");
        check(marker_at(13) == 0x3000u + 13u, "trim tail: rejected cell untouched");
        check(marker_at(14) == 0x3000u + 14u, "trim tail: tail/out-of-range cell untouched");
    }
}

// task-89: host layout planner for the QSA tree scratch (qsa_tree16_scratch_layout). Pins the
// capacity-reuse contract of qsa_tree16_acquire_scratch: the holder reserves the maximum-width
// (columns == 16) capacity for the held storage/head geometry, so any per-round trimmed width
// W in [1, 16] fits in the held bytes (no cudaFree/cudaMalloc on W changes) and the layout for W
// is a valid, aligned, non-overlapping partition. The actual cudaMalloc/cudaFree reuse and the
// view pointer update are GPU-side behavior and are not exercised by this host test.
void scratch_layout_cases() {
    using ninfer::KvCacheStorage;
    struct Geometry {
        const char* name;
        int layers;
        int batch;
        int kv_heads;
        int logical_pages;
        int table_rows_cap;
        int pages_per_row;
    };
    const Geometry geometries[] = {
        {"non-streamed BF16-ish", 40, 1, 1, 3, 1, 2},
        {"streamed shadow", 40, 1, 1, 32, 8, 32},
        {"batch8 non-streamed", 40, 8, 2, 40, 8, 2},
    };
    const KvCacheStorage storages[] = {KvCacheStorage::BFloat16,
                                       KvCacheStorage::RotatedInt4KeyInt4ValueGroup64};
    for (const KvCacheStorage storage : storages) {
        const bool rk4v4 = storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
        for (const Geometry& g : geometries) {
            std::size_t previous_total = 0;
            std::size_t total_at_16 = 0;
            std::size_t fixed_offsets[6] = {0, 0, 0, 0, 0, 0};
            bool offsets_stable = true;
            for (int W = 1; W <= kQsaTree16MaxColumns; ++W) {
                QsaTree16ScratchLayout l{};
                const std::string tag = std::string(g.name) + " W=" + std::to_string(W);
                check(qsa_tree16_scratch_layout(g.layers, W, g.batch, 256, g.kv_heads,
                                                g.logical_pages, g.table_rows_cap,
                                                g.pages_per_row, storage, l),
                      "scratch layout valid (" + tag + ")");
                const std::size_t offsets[] = {
                    l.k_pages,     l.v_pages,        l.k_scales,     l.v_scales,
                    l.index_keys,  l.block_tables,   l.stage_positions, l.offsets_zero,
                    l.base_positions, l.raw_records, l.rope_records, l.kv_stage};
                for (const std::size_t offset : offsets) {
                    if ((offset & 255u) != 0u || offset > l.total_bytes) {
                        check(false, "scratch layout alignment/range (" + tag + ")");
                    }
                }
                check(l.pages == g.pages_per_row * g.batch, "scratch pages (" + tag + ")");
                check(l.raw_layer_bytes == 128LL * W * g.batch * 2, "raw layer bytes (" + tag + ")");
                check(l.rope_layer_bytes == 3LL * W * g.batch * 4, "rope layer bytes (" + tag + ")");
                const std::int64_t expected_stage =
                    rk4v4 ? static_cast<std::int64_t>(g.batch) * g.kv_heads * W *
                                kQsaTree16Rk4v4CellBytes
                          : 0;
                check(l.kv_stage_layer_bytes == expected_stage,
                      "kv stage layer bytes (" + tag + ")");
                // Non-overlap in layout order (zero-byte regions may share an offset).
                const std::size_t kv_bytes =
                    static_cast<std::size_t>(l.pages) *
                    (rk4v4 ? 128u * 64u * static_cast<std::size_t>(g.kv_heads)
                           : 256u * 64u * static_cast<std::size_t>(g.kv_heads) * 2u);
                const std::size_t scale_bytes =
                    rk4v4 ? static_cast<std::size_t>(l.pages) * 64u *
                                static_cast<std::size_t>(g.kv_heads) * 8u
                          : 0u;
                const std::size_t index_bytes = static_cast<std::size_t>(l.pages) * 4096u;
                const std::size_t table_bytes =
                    static_cast<std::size_t>(g.table_rows_cap) * g.logical_pages * 4u;
                const std::size_t positions_bytes =
                    static_cast<std::size_t>(W) * g.batch * 4u;
                const std::size_t scalar_bytes = static_cast<std::size_t>(g.batch) * 4u;
                bool ordered = l.v_pages >= l.k_pages + kv_bytes;
                ordered = ordered && l.k_scales >= l.v_pages + kv_bytes &&
                          l.v_scales >= l.k_scales + scale_bytes &&
                          l.index_keys >= l.v_scales + scale_bytes &&
                          l.block_tables >= l.index_keys + index_bytes &&
                          l.stage_positions >= l.block_tables + table_bytes &&
                          l.offsets_zero >= l.stage_positions + positions_bytes &&
                          l.base_positions >= l.offsets_zero + scalar_bytes &&
                          l.raw_records >= l.base_positions + scalar_bytes &&
                          l.rope_records >=
                              l.raw_records + static_cast<std::size_t>(g.layers) *
                                                  static_cast<std::size_t>(l.raw_layer_bytes) &&
                          l.kv_stage >=
                              l.rope_records + static_cast<std::size_t>(g.layers) *
                                                   static_cast<std::size_t>(l.rope_layer_bytes) &&
                          l.total_bytes >=
                              l.kv_stage + static_cast<std::size_t>(g.layers) *
                                               static_cast<std::size_t>(l.kv_stage_layer_bytes);
                check(ordered, "scratch layout regions ordered/non-overlapping (" + tag + ")");
                check(l.total_bytes >= previous_total, "scratch total monotonic in W (" + tag + ")");
                previous_total = l.total_bytes;
                if (W == kQsaTree16MaxColumns) total_at_16 = l.total_bytes;
                const std::size_t fixed[] = {l.k_pages, l.v_pages, l.k_scales, l.v_scales,
                                             l.index_keys, l.block_tables};
                if (W == 1) {
                    for (int i = 0; i < 6; ++i) fixed_offsets[i] = fixed[i];
                } else {
                    for (int i = 0; i < 6; ++i) {
                        if (fixed[i] != fixed_offsets[i]) offsets_stable = false;
                    }
                }
            }
            // Column-independent paged regions keep their offsets across W; the maximum-width
            // total is the capacity the holder reserves, so every trimmed W fits it.
            check(offsets_stable, "scratch paged-region offsets independent of W");
            check(total_at_16 >= previous_total && total_at_16 > 0,
                  "scratch capacity reserved at W=16 covers every W");
            for (int W : {1, 2, 3, 4, 6, 8, 13}) {
                QsaTree16ScratchLayout l{};
                check(qsa_tree16_scratch_layout(g.layers, W, g.batch, 256, g.kv_heads,
                                                g.logical_pages, g.table_rows_cap,
                                                g.pages_per_row, storage, l) &&
                          l.total_bytes <= total_at_16,
                      "trimmed W fits the W=16 scratch capacity (" + std::string(g.name) + ")");
            }
        }
    }
    // Invalid geometries are rejected and clear the output.
    {
        QsaTree16ScratchLayout l{};
        auto expect_invalid = [&](int layers, int columns, int batch, int head_dim, int kv_heads,
                                  int logical_pages, int table_rows_cap, int pages_per_row,
                                  KvCacheStorage storage, const char* label) {
            l.total_bytes = 123u;
            check(!qsa_tree16_scratch_layout(layers, columns, batch, head_dim, kv_heads,
                                             logical_pages, table_rows_cap, pages_per_row,
                                             storage, l) &&
                      l.total_bytes == 0,
                  std::string("scratch layout rejects ") + label);
        };
        const KvCacheStorage bf16 = KvCacheStorage::BFloat16;
        expect_invalid(0, 4, 1, 256, 1, 4, 1, 2, bf16, "layers 0");
        expect_invalid(257, 4, 1, 256, 1, 4, 1, 2, bf16, "layers 257");
        expect_invalid(40, 0, 1, 256, 1, 4, 1, 2, bf16, "columns 0");
        expect_invalid(40, 17, 1, 256, 1, 4, 1, 2, bf16, "columns 17");
        expect_invalid(40, 4, 0, 256, 1, 4, 1, 2, bf16, "batch 0");
        expect_invalid(40, 4, 9, 256, 1, 4, 1, 2, bf16, "batch 9");
        expect_invalid(40, 4, 1, 128, 1, 4, 1, 2, bf16, "head_dim 128");
        expect_invalid(40, 4, 1, 256, 0, 4, 1, 2, bf16, "kv_heads 0");
        expect_invalid(40, 4, 1, 256, 3, 4, 1, 2, bf16, "kv_heads 3");
        expect_invalid(40, 4, 1, 256, 1, 0, 1, 2, bf16, "logical_pages 0");
        expect_invalid(40, 4, 1, 256, 1, 4097, 1, 2, bf16, "logical_pages 4097");
        expect_invalid(40, 4, 1, 256, 1, 4, 0, 2, bf16, "table_rows_cap 0");
        expect_invalid(40, 4, 1, 256, 1, 4, 65, 2, bf16, "table_rows_cap 65");
        expect_invalid(40, 4, 1, 256, 1, 4, 1, 0, bf16, "pages_per_row 0");
        expect_invalid(40, 4, 1, 256, 1, 4, 1, 65, bf16, "pages_per_row 65");
        expect_invalid(40, 4, 1, 256, 1, 4, 1, 2, KvCacheStorage::Int8Group64,
                       "unsupported storage");
    }
}

} // namespace

int main() {
    static_assert(qsa_tree16_device_ready,
                  "task-55: the BF16 non-streamed paged dense-equivalent device subset is ready");
    static_assert(qsa_tree16_rk4v4_device_ready,
                  "task-64: the rk4v4 non-streamed paged dense-equivalent device subset is ready");
    static_assert(qsa_tree16_streamed_device_ready,
                  "task-66: the streamed QSA tree subset is device ready");
    static_assert(qsa_tree16_paged_storage_supported(ninfer::KvCacheStorage::BFloat16),
                  "BF16 paged storage supported");
    static_assert(qsa_tree16_paged_storage_supported(
                      ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64),
                  "rk4v4 paged storage supported");
    static_assert(!qsa_tree16_paged_storage_supported(ninfer::KvCacheStorage::Int8Group64),
                  "non-admitted storage rejected");
    static_assert(kQsaTree16Rk4v4KDataBytes == 128 && kQsaTree16Rk4v4KScaleBytes == 8 &&
                      kQsaTree16Rk4v4VScaleBytes == 8,
                  "rk4v4 cell sub-fields");
    static_assert(kQsaTree16Rk4v4KScaleOffset == 128 && kQsaTree16Rk4v4VDataOffset == 136 &&
                      kQsaTree16Rk4v4VScaleOffset == 264 &&
                      kQsaTree16Rk4v4CellBytes == 272,
                  "rk4v4 staged cell layout offsets");
    frame_validation();
    plan_cases();
    selection_remap();
    reference_consistency();
    commit_cases();
    trimmed_width_cases();
    scratch_layout_cases();
    if (failures != 0) {
        std::fprintf(stderr, "qsa tree16: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf(
        "OK qsa_tree16 (frame validation; chain/staging plan; selection remap + ancestor append; "
        "dense/sparse chain-consistency + sibling isolation; accept commit plan in place; "
        "dense-subset visible limit; device_ready=true; rk4v4 ready + cell layout; "
        "streamed ready; task-89 trimmed W<16 frame/plan/remap/reference/commit; "
        "scratch layout capacity reuse)\n");
    return 0;
}
