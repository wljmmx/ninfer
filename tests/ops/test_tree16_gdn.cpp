// Host reference test for the Tree-16 GDN per-node verify and accepted-path fold (task-50).
//
// Pure host, no CUDA device: the Geometry/DFS-plan functions live in execution/tree16_gdn.h, and
// the device path's state algebra (causal conv with a 3-wide history + gated delta recurrence) is
// mirrored by a scalar toy model so the DFS working/saved-copy schedule and the accepted-path fold
// can be checked against a chain run on every root-to-node path.

#include "models/common/text_arch/execution/tree16_gdn.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ninfer::models::text_arch;
using namespace ninfer::models::text_arch::execution;

namespace {

int failures = 0;
#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// ---- scalar toy GDN: 4 conv channels (q, k, v, spare) + one scalar recurrent state -------------
struct ToyState {
    float conv[4][3] = {}; // trailing three pre-conv inputs per channel, oldest first
    float s          = 0.0F;
    bool operator==(const ToyState& o) const { return std::memcmp(this, &o, sizeof(ToyState)) == 0; }
};

struct ToyRecord {
    float x[4] = {};
    float k = 0.0F;
    float v = 0.0F;
    float g = 0.0F;
    float beta = 0.0F;
};

float silu(float x) { return x / (1.0F + std::exp(-x)); }

ToyRecord make_record(int token) {
    ToyRecord r;
    for (int c = 0; c < 4; ++c) {
        r.x[c] = static_cast<float>((token + 3 + 5 * c) % 17 - 8) * 0.125F;
    }
    r.g    = -0.25F * static_cast<float>(token % 5);
    r.beta = 0.125F + 0.0625F * static_cast<float>(token % 7);
    return r;
}

// One op-mirroring token step: causal conv (width 4, history width 3), SiLU, then the scalar
// gated-delta recurrence: alpha=exp(g), delta=beta*(v - alpha*s*k), s=alpha*s+delta*k, out=s*q.
// Also records the post-conv key/value for this node (the replay-record columns the fold consumes).
ToyState toy_step(ToyState st, ToyRecord& rec, float& out) {
    float y[4];
    for (int c = 0; c < 4; ++c) {
        const float w[4] = {0.25F, -0.5F, 0.75F, 0.125F + 0.0625F * static_cast<float>(c)};
        const float sum = w[0] * st.conv[c][0] + w[1] * st.conv[c][1] + w[2] * st.conv[c][2] +
                          w[3] * rec.x[c];
        y[c]          = silu(sum);
        st.conv[c][0] = st.conv[c][1];
        st.conv[c][1] = st.conv[c][2];
        st.conv[c][2] = rec.x[c];
    }
    const float q     = y[0];
    const float k     = y[1];
    const float v     = y[2];
    rec.k             = k;
    rec.v             = v;
    const float alpha = std::exp(rec.g);
    const float delta = rec.beta * (v - alpha * st.s * k);
    st.s              = alpha * st.s + delta * k;
    out               = st.s * q;
    return st;
}

ToyState toy_chain(const ToyState& base, std::vector<ToyRecord>& records,
                   const std::vector<std::int32_t>& path) {
    ToyState st = base;
    for (const std::int32_t node : path) {
        float out = 0.0F;
        st = toy_step(st, records[static_cast<std::size_t>(node)], out);
    }
    return st;
}

// The toy fold: the conv history follows the conv records of the accepted path (tail 3 of old
// history || conv_record[path[k]]), the recurrent state replays the key/value/gate records.
// `base` carries the old conv history (and any starting recurrent state is overwritten by replay).
ToyState toy_fold(const ToyState& base, const std::vector<ToyRecord>& records,
                  const std::vector<std::int32_t>& path) {
    ToyState st = base; // conv history starts from the persistent base state
    float x[4][3];
    for (int c = 0; c < 4; ++c) {
        for (int j = 0; j < 3; ++j) { x[c][j] = st.conv[c][j]; }
    }
    for (const std::int32_t node : path) {
        const ToyRecord& rec = records[static_cast<std::size_t>(node)];
        for (int c = 0; c < 4; ++c) {
            x[c][0] = x[c][1];
            x[c][1] = x[c][2];
            x[c][2] = rec.x[c];
        }
    }
    st.s = base.s;
    for (const std::int32_t node : path) {
        const ToyRecord& rec = records[static_cast<std::size_t>(node)];
        const float alpha    = std::exp(rec.g);
        const float delta    = rec.beta * (rec.v - alpha * st.s * rec.k);
        st.s                 = alpha * st.s + delta * rec.k;
    }
    for (int c = 0; c < 4; ++c) {
        for (int j = 0; j < 3; ++j) { st.conv[c][j] = x[c][j]; }
    }
    return st;
}

GdnConfig config_for(int key_heads, int value_heads) {
    GdnConfig c;
    c.linear_num_key_heads   = static_cast<std::uint32_t>(key_heads);
    c.linear_num_value_heads = static_cast<std::uint32_t>(value_heads);
    c.linear_key_head_dim    = 128;
    c.linear_value_head_dim  = 128;
    c.linear_conv_kernel_dim = 4;
    return c;
}

void test_geometry() {
    const Tree16GdnGeometry qwen4 = tree16_gdn_geometry(config_for(16, 32));
    CHECK(qwen4.valid);
    CHECK(qwen4.conv_channels == 8192);
    CHECK(qwen4.conv_width == 3);
    CHECK(qwen4.conv_state_bytes == 49152);
    CHECK(qwen4.recurrent_state_bytes == 2097152);
    CHECK(qwen4.layer_state_bytes == kTree16Qwen435BGdnLayerStateBytes);
    CHECK(qwen4.layer_state_bytes == 2146304);
    CHECK(tree16_gdn_copy_offset_bytes(qwen4, 1) == 2146304);
    CHECK(tree16_gdn_copy_offset_bytes(qwen4, 3) == 3 * 2146304);
    CHECK(tree16_gdn_copy_offset_bytes(qwen4, 4) == 0); // out of the plan's copy count
    CHECK(tree16_gdn_lane_scratch_bytes(qwen4, 4) == 8585216);

    const Tree16GdnGeometry qwen38 = tree16_gdn_geometry(config_for(16, 48));
    CHECK(qwen38.valid);
    CHECK(qwen38.conv_channels == 10240);
    CHECK(qwen38.conv_state_bytes == 61440);
    CHECK(qwen38.layer_state_bytes == 61440 + 128 * 128 * 48 * 4);
    const Tree16GdnGeometry small = tree16_gdn_geometry(config_for(8, 24));
    CHECK(small.valid);
    CHECK(small.conv_channels == 5120);
    CHECK(small.layer_state_bytes == 5120 * 3 * 2 + 128 * 128 * 24 * 4);

    // Unregistered head maps / dimensions / conv widths are invalid.
    CHECK(!tree16_gdn_geometry(config_for(16, 16)).valid);
    CHECK(!tree16_gdn_geometry(config_for(16, 64)).valid);
    GdnConfig bad = config_for(16, 32);
    bad.linear_conv_kernel_dim = 3;
    CHECK(!tree16_gdn_geometry(bad).valid);
    bad = config_for(16, 32);
    bad.linear_key_head_dim = 64;
    CHECK(!tree16_gdn_geometry(bad).valid);
    bad = config_for(16, 32);
    bad.linear_num_value_heads = 0;
    CHECK(!tree16_gdn_geometry(bad).valid);

    // The GDN region of the three-tier state plan is exactly lanes * copies * layer_state_bytes.
    Tree16StateGeometry geo;
    geo.kv_block_bytes        = 0;
    geo.kv_block_tokens       = 4;
    geo.kv_layers_budgeted    = 0;
    geo.gdn_layer_state_bytes = qwen4.layer_state_bytes;
    geo.gdn_layers_budgeted   = 1;
    geo.ple_history_bytes     = 0;
    geo.ple_layers_budgeted   = 0;
    geo.lanes                 = 8;
    geo.columns               = 16;
    const Tree16StatePlan plan = plan_tree16_state(geo);
    CHECK(plan.valid);
    CHECK(plan.state_copies == 4);
    CHECK(plan.gdn_scratch_bytes == 8u * 4u * qwen4.layer_state_bytes);
    CHECK(qwen4.matches_state_plan(plan));
}

void check_tree(const std::vector<std::int32_t>& parent, int columns) {
    const int live = static_cast<int>(parent.size());
    Tree16GdnRowPlan plan;
    CHECK(tree16_gdn_plan_row(parent.data(), live, columns, plan));
    CHECK(plan.valid && plan.live_nodes == live && plan.columns == columns);
    CHECK(plan.stack_peak >= 0 && plan.stack_peak <= tree16_dfs_stack_bound(columns));
    CHECK(plan.stack_peak + 1 <= kTree16StateCopies);

    std::vector<ToyRecord> records(static_cast<std::size_t>(live));
    for (int u = 0; u < live; ++u) { records[static_cast<std::size_t>(u)] = make_record(u); }

    ToyState base;
    for (int c = 0; c < 4; ++c) {
        for (int j = 0; j < 3; ++j) { base.conv[c][j] = 0.01F * static_cast<float>(c + 3 * j); }
    }
    base.s = 0.375F;

    // Per-node DFS run (working copy 0, saved slot s -> copy s+1 by the production offset helper).
    const Tree16GdnGeometry geometry = tree16_gdn_geometry(config_for(16, 32));
    const int copies                 = plan.stack_peak + 1;
    for (int copy = 1; copy < copies; ++copy) {
        CHECK(tree16_gdn_copy_offset_bytes(geometry, copy) ==
              static_cast<std::size_t>(copy) * geometry.layer_state_bytes);
    }
    std::vector<ToyState> copies_state(static_cast<std::size_t>(copies));
    copies_state[0] = base; // working copy starts at the persistent base state
    std::vector<ToyState> node_state(static_cast<std::size_t>(live));
    std::vector<bool> seen(static_cast<std::size_t>(live), false);
    bool visits_ok = true;
    for (int k = 0; k < live; ++k) {
        const Tree16DfsStep& step = plan.steps[k];
        if (step.node < 0 || step.node >= live || seen[static_cast<std::size_t>(step.node)]) {
            visits_ok = false;
            break;
        }
        seen[static_cast<std::size_t>(step.node)] = true;
        if (step.restore_slot >= 0) {
            CHECK(step.restore_slot + 1 < copies);
            copies_state[0] = copies_state[static_cast<std::size_t>(step.restore_slot + 1)];
        }
        float out = 0.0F;
        copies_state[0] =
            toy_step(copies_state[0], records[static_cast<std::size_t>(step.node)], out);
        node_state[static_cast<std::size_t>(step.node)] = copies_state[0];
        if (step.save_slot >= 0) {
            CHECK(step.save_slot + 1 < copies);
            copies_state[static_cast<std::size_t>(step.save_slot + 1)] = copies_state[0];
        }
    }
    CHECK(visits_ok);

    // Every root-to-node path replayed by the chain must equal the DFS node state.
    for (int u = 0; u < live; ++u) {
        std::vector<std::int32_t> path;
        for (int v = u; v >= 0; v = parent[static_cast<std::size_t>(v)]) {
            path.push_back(v);
        }
        std::vector<std::int32_t> root_to_u(path.rbegin(), path.rend());
        const ToyState chain = toy_chain(base, records, root_to_u);
        CHECK(node_state[static_cast<std::size_t>(u)] == chain);
    }

    // For a chain tree (one root-to-leaf path) the whole DFS equals a plain chain run.
    bool is_chain = true;
    for (int u = 1; u < live; ++u) {
        if (parent[static_cast<std::size_t>(u)] != u - 1) { is_chain = false; }
    }
    if (is_chain) {
        std::vector<std::int32_t> full;
        for (int u = 0; u < live; ++u) { full.push_back(u); }
        CHECK(copies_state[0] == toy_chain(base, records, full));
        bool any_restore = false;
        for (int k = 0; k < live; ++k) {
            if (plan.steps[k].restore_slot >= 0) { any_restore = true; }
        }
        CHECK(!any_restore);
    }

    // Accepted-path fold: only the accepted path reaches the persistent slot. Replaying the
    // records along the path from the base state equals the chain over that path and the DFS state
    // at the accepted leaf.
    for (int leaf = 0; leaf < live; ++leaf) {
        std::vector<std::int32_t> rev;
        for (int v = leaf; v >= 0; v = parent[static_cast<std::size_t>(v)]) { rev.push_back(v); }
        std::vector<std::int32_t> path(rev.rbegin(), rev.rend());
        const ToyState folded = toy_fold(base, records, path);
        CHECK(folded == toy_chain(base, records, path));
        CHECK(folded == node_state[static_cast<std::size_t>(leaf)]);
    }
}

void test_trees() {
    // Single path (chain) of 16 nodes: the widest verify frame, no restores.
    {
        std::vector<std::int32_t> parent(16);
        parent[0] = -1;
        for (int u = 1; u < 16; ++u) { parent[static_cast<std::size_t>(u)] = u - 1; }
        check_tree(parent, 16);
    }
    // Balanced 15-node tree: worst-case 3 saved slots.
    {
        std::vector<std::int32_t> parent(15);
        parent[0] = -1;
        for (int u = 1; u < 15; ++u) { parent[static_cast<std::size_t>(u)] = (u - 1) / 2; }
        check_tree(parent, 16);
    }
    // Star: root + 15 drafts.
    {
        std::vector<std::int32_t> parent(16, 0);
        parent[0] = -1;
        check_tree(parent, 16);
    }
    // Mixed small trees with live < columns (inert tail columns).
    for (const int live : {2, 3, 4, 7, 8, 9, 12, 15, 16}) {
        std::vector<std::int32_t> parent(static_cast<std::size_t>(live));
        parent[0] = -1;
        std::uint32_t rng = 0x9e3779b9u ^ static_cast<std::uint32_t>(live);
        for (int u = 1; u < live; ++u) {
            rng = rng * 1664525u + 1013904223u;
            parent[static_cast<std::size_t>(u)] = static_cast<std::int32_t>(rng % static_cast<std::uint32_t>(u));
        }
        check_tree(parent, 16);
    }
}

void test_validation() {
    Tree16GdnRowPlan plan;
    std::int32_t parent[4] = {-1, 0, 1, 2};
    CHECK(tree16_gdn_plan_row(parent, 4, 16, plan));
    CHECK(!tree16_gdn_plan_row(nullptr, 4, 16, plan));
    CHECK(!tree16_gdn_plan_row(parent, 0, 16, plan));
    CHECK(!tree16_gdn_plan_row(parent, 4, 0, plan));
    CHECK(!tree16_gdn_plan_row(parent, 4, 17, plan));
    // live_nodes must not exceed the rectangle width (parent has only 4 entries here).
    CHECK(!tree16_gdn_plan_row(parent, 5, 4, plan));
    std::int32_t bad_root[3] = {0, 0, 1};
    CHECK(!tree16_gdn_plan_row(bad_root, 3, 16, plan));
    std::int32_t bad_parent[3] = {-1, 1, 0};
    CHECK(!tree16_gdn_plan_row(bad_parent, 3, 16, plan));
    std::int32_t ok_parent[3] = {-1, 0, 0};
    CHECK(tree16_gdn_plan_row(ok_parent, 3, 16, plan));
    CHECK(plan.stack_peak <= tree16_dfs_stack_bound(16));
    CHECK(plan.steps[0].node == 0 && plan.steps[0].restore_slot == -1);
}

// Round 14: verify-rectangle trim (NINFER_DF2_TREE16_TRIM, batch == 1, CAL+EV). The launch-time
// GdnReplayRecordSpec.width stays k+1 while the rectangle is W = T < k+1: tree16_gdn_verify accepts
// spec.width >= columns for batch == 1, rejects a narrower plane for batch > 1, and trims the
// record layer's width axis to [0, columns) with the original strides so the first W columns sit
// at the same addresses the full-width capture would write.
void test_record_trim() {
    using namespace ninfer;
    // Rule table: (spec_width = launch-time draft width k+1, verify width columns, batch).
    CHECK(tree16_gdn_record_trim_allowed(16, 16, 1)); // default W = k+1
    CHECK(tree16_gdn_record_trim_allowed(16, 16, 4));
    CHECK(tree16_gdn_record_trim_allowed(16, 16, 8));
    CHECK(tree16_gdn_record_trim_allowed(16, 9, 1));  // trimmed W=9 < k+1=16, batch 1
    CHECK(tree16_gdn_record_trim_allowed(16, 2, 1));
    CHECK(tree16_gdn_record_trim_allowed(16, 15, 1));
    CHECK(tree16_gdn_record_trim_allowed(8, 8, 1));
    CHECK(tree16_gdn_record_trim_allowed(8, 4, 1));
    CHECK(!tree16_gdn_record_trim_allowed(16, 9, 2)); // trim only with batch == 1
    CHECK(!tree16_gdn_record_trim_allowed(16, 9, 8));
    CHECK(!tree16_gdn_record_trim_allowed(16, 15, 2));
    CHECK(!tree16_gdn_record_trim_allowed(8, 4, 2));
    CHECK(!tree16_gdn_record_trim_allowed(9, 16, 1)); // rectangle wider than record plane
    CHECK(!tree16_gdn_record_trim_allowed(16, 1, 1)); // verify width must be in [2,16]
    CHECK(!tree16_gdn_record_trim_allowed(16, 0, 1));
    CHECK(!tree16_gdn_record_trim_allowed(16, 17, 1));
    CHECK(!tree16_gdn_record_trim_allowed(16, 9, 0));
    CHECK(!tree16_gdn_record_trim_allowed(16, 9, 9));

    // Synthetic layer in the GdnReplayRecordLayer shapes:
    //   conv [C, width, rows] BF16; key [key_dim, qk_heads, width, rows] BF16;
    //   value [key_dim, value_heads, width, rows] BF16; gate [2, value_heads, width, rows] FP32.
    constexpr std::int32_t C = 12, K = 4, Hq = 2, Hv = 4, width = 16, rows = 1;
    std::vector<std::uint16_t> conv(static_cast<std::size_t>(C) * width * rows);
    std::vector<std::uint16_t> key(static_cast<std::size_t>(K) * Hq * width * rows);
    std::vector<std::uint16_t> value(static_cast<std::size_t>(K) * Hv * width * rows);
    std::vector<float> gate(static_cast<std::size_t>(2) * Hv * width * rows);
    GdnReplayRecordLayer full;
    full.conv  = Tensor(conv.data(), DType::BF16, {C, width, rows});
    full.key   = Tensor(key.data(), DType::BF16, {K, Hq, width, rows});
    full.value = Tensor(value.data(), DType::BF16, {K, Hv, width, rows});
    full.gate  = Tensor(gate.data(), DType::FP32, {2, Hv, width, rows});
    CHECK(full.conv.is_contiguous());
    CHECK(full.key.is_contiguous());
    CHECK(full.value.is_contiguous());
    CHECK(full.gate.is_contiguous());

    // W == spec.width (default k+1): the helper is the identity (same views, strides and bases).
    {
        const GdnReplayRecordLayer same = tree16_gdn_trim_record_layer(full, width);
        CHECK(same.conv.data == full.conv.data && same.conv.ne[1] == width);
        CHECK(same.key.data == full.key.data && same.key.ne[2] == width);
        CHECK(same.value.data == full.value.data && same.value.ne[2] == width);
        CHECK(same.gate.data == full.gate.data && same.gate.ne[2] == width);
        for (int d = 0; d < 4; ++d) {
            CHECK(same.conv.nb[d] == full.conv.nb[d] && same.key.nb[d] == full.key.nb[d]);
            CHECK(same.value.nb[d] == full.value.nb[d] && same.gate.nb[d] == full.gate.nb[d]);
        }
    }

    for (const std::int32_t W : {2, 9, 15}) {
        const GdnReplayRecordLayer trimmed = tree16_gdn_trim_record_layer(full, W);
        // Shapes: only the width axis shrinks; rows stays 1.
        CHECK(trimmed.conv.ne[0] == C && trimmed.conv.ne[1] == W && trimmed.conv.ne[2] == rows);
        CHECK(trimmed.key.ne[0] == K && trimmed.key.ne[1] == Hq && trimmed.key.ne[2] == W &&
              trimmed.key.ne[3] == rows);
        CHECK(trimmed.value.ne[0] == K && trimmed.value.ne[1] == Hv && trimmed.value.ne[2] == W &&
              trimmed.value.ne[3] == rows);
        CHECK(trimmed.gate.ne[0] == 2 && trimmed.gate.ne[1] == Hv && trimmed.gate.ne[2] == W &&
              trimmed.gate.ne[3] == rows);
        // Strides and base pointers are preserved (slice start 0 keeps nb; width extent shortened).
        for (int d = 0; d < 4; ++d) {
            CHECK(trimmed.conv.nb[d] == full.conv.nb[d]);
            CHECK(trimmed.key.nb[d] == full.key.nb[d]);
            CHECK(trimmed.value.nb[d] == full.value.nb[d]);
            CHECK(trimmed.gate.nb[d] == full.gate.nb[d]);
        }
        CHECK(trimmed.conv.data == full.conv.data);
        CHECK(trimmed.key.data == full.key.data);
        CHECK(trimmed.value.data == full.value.data);
        CHECK(trimmed.gate.data == full.gate.data);
        // With rows == 1 the trimmed views still count as contiguous (Tensor::is_contiguous()
        // skips unit dimensions), but the row stride keeps spanning the launch-time spec.width
        // (k+1): the capture kernel addresses base + flat * width elements and never reads the
        // strides, which is what makes the trimmed capture work. Pin both facts here.
        CHECK(trimmed.conv.is_contiguous());
        CHECK(trimmed.key.is_contiguous());
        CHECK(trimmed.value.is_contiguous());
        CHECK(trimmed.gate.is_contiguous());
        CHECK(trimmed.conv.nb[2] == static_cast<std::int64_t>(C) * width * 2);
        CHECK(trimmed.key.nb[3] == static_cast<std::int64_t>(K) * Hq * width * 2);
        CHECK(trimmed.value.nb[3] == static_cast<std::int64_t>(K) * Hv * width * 2);
        CHECK(trimmed.gate.nb[3] == static_cast<std::int64_t>(2) * Hv * width * 4);
        // First W columns sit at the same addresses as in the full-width plane (batch == 1):
        // conv column stride is nb[1]; key/value/gate column stride is nb[2] (gate's per-column
        // pair (g,beta) per head is contiguous inside that column).
        CHECK(full.conv.nb[1] == static_cast<std::int64_t>(C) * 2);
        CHECK(full.key.nb[2] == static_cast<std::int64_t>(K) * Hq * 2);
        CHECK(full.value.nb[2] == static_cast<std::int64_t>(K) * Hv * 2);
        CHECK(full.gate.nb[2] == static_cast<std::int64_t>(2) * Hv * 4);
        for (std::int32_t col = 0; col < W; ++col) {
            const auto col_base = [col](const Tensor& t, int dim) {
                return reinterpret_cast<std::uintptr_t>(
                           static_cast<const std::uint8_t*>(t.data)) +
                       static_cast<std::size_t>(col) * static_cast<std::size_t>(t.nb[dim]);
            };
            CHECK(col_base(trimmed.conv, 1) == col_base(full.conv, 1));
            CHECK(col_base(trimmed.key, 2) == col_base(full.key, 2));
            CHECK(col_base(trimmed.value, 2) == col_base(full.value, 2));
            CHECK(col_base(trimmed.gate, 2) == col_base(full.gate, 2));
            // The capture kernel's dense index for row 0 is flat = 0*width + col = col: the same
            // offsets as the full-width plane's first W columns.
            CHECK(col * full.conv.nb[1] ==
                  static_cast<std::int64_t>(col) * static_cast<std::int64_t>(trimmed.conv.nb[1]));
        }
    }

    // Commit extent: the fold reads records with the launch-time spec.width row stride; a trimmed
    // accepted path commits licensed_count <= W <= spec.width, so the existing bound still admits it.
    CHECK(tree16_gdn_commit_extent_allowed(16, 0));
    CHECK(tree16_gdn_commit_extent_allowed(16, 9));
    CHECK(tree16_gdn_commit_extent_allowed(16, 16));
    CHECK(!tree16_gdn_commit_extent_allowed(16, 17));
    CHECK(!tree16_gdn_commit_extent_allowed(16, -1));
}

} // namespace

int main() {
    test_geometry();
    test_trees();
    test_validation();
    test_record_trim();
    if (failures == 0) { std::printf("tree16 gdn: ok\n"); }
    return failures == 0 ? 0 : 1;
}
