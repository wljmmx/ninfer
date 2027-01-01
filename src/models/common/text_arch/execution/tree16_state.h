#pragma once

// Tree-16 T16-D: per-node KV/GDN/PLE state under the three-tier memory design
// (docs/maintainer/three-tier-memory-design-2026-12-31.md sections 2-3 and 7).
//
// Contract (pure host header, no device types; the device-side accept op is
// kernels::df2_tree16_accept_greedy in src/ops/dflash2/dflash2_tree16.cu):
//
//   * Tree verification is VRAM-only scratch. Intermediate tree nodes write column-addressed KV
//     scratch and the GDN/PLE DFS working/saved copies. They never write the persistent KV pages,
//     QSA stream slots or StateImage authority, and never spill tree intermediates to host RAM or
//     the SSD tier backing. The persistent state is read-only input to the verify pass.
//   * Only the accepted path (path[0..a] from the greedy walk, path[0] = anchor column 0) is
//     committed after target accept:
//       - KV: copy the accepted columns from the VRAM scratch into the persistent KV slots at the
//         contiguous positions base_position .. base_position + a. The conservative budget keeps
//         every attention layer's 16 columns live until accept (kv_layers_budgeted = all attention
//         layers); kv_layer_local_reuse = true is only valid with a path-fold commit that
//         re-derives the accepted KV.
//       - GDN: the layer-local DFS scratch holds only kTree16StateCopies copies (working + 3 saved
//         slots), so the accepted path is folded through the GDN layers a second time from the
//         persistent base state (a + 1 <= 16 tokens per layer) into the persistent StateImage slot.
//       - PLE: history is token-derived; rebuild the accepted path's 9-column history from the
//         committed tail plus the emitted tokens and commit only the accepted path records.
//   * Non-greedy rows and grammar-masked rows never enter the tree verifier: they stay on the chain
//     path (tree16_verify_gate). Tree scratch is granted only for a Ready batch whose request fits
//     the VRAM headroom above the [1200, 1300] MiB band, and the grant must go through
//     TierBudgetPlan (VramTierFacts::workspace_bytes) before the KV/EC solve, never by silently
//     lowering the band.

#include "models/common/text_arch/execution/tree16_verify.h"
#include "ops/softmax_attention/qsa/qsa_tree16.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace ninfer::models::text_arch::execution {

// Heavy-child-last DFS (strata::spec::pack_tree16_dfs_ops) uses at most 3 saved state slots for
// any rooted tree of up to 16 nodes; together with the working copy that is 4 state copies. The
// bounds are achieved at 15 nodes (3 slots) and 7 nodes (2 slots); see tree16_dfs_stack_bound.
inline constexpr int kTree16MaxDfsStack = 3;
inline constexpr int kTree16StateCopies = kTree16MaxDfsStack + 1;
inline constexpr std::uint64_t kTree16ScratchAlign = 256;

// ---------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B geometry used for the 16-column budget (hidden 2048, 40 text layers = 30 GDN + 10
// QSA/indexed attention). Sources: docs/maintainer/qwen4-35b-q4lite-port-plan.md:15 (hidden 2048 /
// 40 layers / PLE 128 / GDN 16-32), src/core/linear_attention_state.cpp layout (conv BF16
// [channels, conv_width], recurrent FP32 [key_head_dim, value_head_dim, value_heads]), and
// src/ops/softmax_attention/qsa/stream_layout.h (rk4v4: 2176-byte block per 4 tokens per layer:
// 2 KV heads x 128-byte codes x K/V + 8-byte scales, K codes [0,1024), V codes [1024,2048), K scales
// [2048,2112), V scales [2112,2176)). The per-slot StateImage record 64,405,504 B
// (docs/maintainer/controller-modes-qwen4exp-vs-qwen4-35b-2026-12-14.md:91) matches 30 GDN layers
// of 2,146,304 B (64,389,120 B) plus the continuation hidden/alignment, which validates the GDN
// per-layer state size below.

inline constexpr int kTree16Qwen435BGdnLayers = 30;
inline constexpr int kTree16Qwen435BQsaLayers = 10;

// GDN layer state: conv channels = 2 * key_width + value_width = 2 * 16 * 128 + 32 * 128 = 8192;
// conv width = linear_conv_kernel_dim - 1 = 3; conv state is BF16 [8192, 3] = 49,152 B; recurrent
// state is FP32 [128, 128, 32] = 2,097,152 B.
inline constexpr std::uint64_t kTree16Qwen435BGdnKeyHeads = 16;
inline constexpr std::uint64_t kTree16Qwen435BGdnValueHeads = 32;
inline constexpr std::uint64_t kTree16Qwen435BGdnHeadDim = 128;
inline constexpr std::uint64_t kTree16Qwen435BGdnConvWidth = 3;
inline constexpr std::uint64_t kTree16Qwen435BGdnConvChannels =
    2 * kTree16Qwen435BGdnKeyHeads * kTree16Qwen435BGdnHeadDim +
    kTree16Qwen435BGdnValueHeads * kTree16Qwen435BGdnHeadDim;
inline constexpr std::uint64_t kTree16Qwen435BGdnConvBytes =
    kTree16Qwen435BGdnConvChannels * kTree16Qwen435BGdnConvWidth * 2; // BF16
inline constexpr std::uint64_t kTree16Qwen435BGdnRecurrentBytes =
    kTree16Qwen435BGdnHeadDim * kTree16Qwen435BGdnHeadDim * kTree16Qwen435BGdnValueHeads * 4; // FP32
inline constexpr std::uint64_t kTree16Qwen435BGdnLayerStateBytes =
    kTree16Qwen435BGdnConvBytes + kTree16Qwen435BGdnRecurrentBytes; // 2,146,304 B

// QSA streamed KV: 2176 B per 4-token block per layer = 544 B per token column per layer.
inline constexpr std::uint64_t kTree16Qwen435BKvBlockBytes = 2176;
inline constexpr int kTree16Qwen435BKvBlockTokens = 4;
inline constexpr std::uint64_t kTree16Qwen435BKvColumnBytes =
    kTree16Qwen435BKvBlockBytes / kTree16Qwen435BKvBlockTokens; // 544 B/token/layer

// PLE: 128-word rows x 16 heads = 2048 elements x 4 streams = 8192 channels; 9 history columns,
// BF16. One PLE layer (ple_layer_ids [1]).
inline constexpr std::uint64_t kTree16Qwen435BPleChannels = 8192;
inline constexpr std::uint64_t kTree16Qwen435BPleHistory = 9;
inline constexpr std::uint64_t kTree16Qwen435BPleHistoryBytes =
    kTree16Qwen435BPleChannels * kTree16Qwen435BPleHistory * 2; // 147,456 B
inline constexpr int kTree16Qwen435BPleLayers = 1;

// ---------------------------------------------------------------------------------------------------
// Worst-case saved-slot count of the heavy-child-last DFS for a tree of at most `columns` nodes.
// The minimum node count whose worst-case tree needs b saved slots is 2^(b+1) - 1 (achieved by a
// perfectly balanced tree: 3 -> 1, 7 -> 2, 15 -> 3), so 16 columns need 3 slots and 4 copies.
[[nodiscard]] inline constexpr int tree16_dfs_stack_bound(int columns) noexcept {
    const int c = std::clamp(columns, 1, static_cast<int>(kTree16VerifyColumns));
    if (c < 3) { return 0; }
    if (c < 7) { return 1; }
    if (c < 15) { return 2; }
    return kTree16MaxDfsStack;
}

// State geometry of one model pack. `kv_block_bytes` / `kv_block_tokens` describe one streamed KV
// block for one attention layer; `kv_layers_budgeted` is the number of attention layers whose
// temporary columns stay live until accept (all indexed attention layers for the conservative
// budget; 1 only with a path-fold commit that re-derives accepted KV). GDN and PLE are layer-local
// (budget 1 layer): after a layer finishes only its per-node hidden output survives, and the
// accepted path is folded again at commit time.
struct Tree16StateGeometry {
    std::uint64_t kv_block_bytes = 0;       // rk4v4: 2176; dense BF16 K+V per token: 2048
    int kv_block_tokens = 4;                // rk4v4: 4; dense BF16: 1
    int kv_layers_budgeted = 0;             // 35B: 10 indexed attention layers (or 1 layer-local)
    std::uint64_t gdn_layer_state_bytes = 0; // 35B: 2,146,304
    int gdn_layers_budgeted = 1;            // layer-local working set: 1
    std::uint64_t ple_history_bytes = 0;    // one PLE layer history: 35B 147,456
    int ple_layers_budgeted = 1;
    int lanes = 1;
    int columns = static_cast<int>(kTree16VerifyColumns);
};

struct Tree16StatePlan {
    bool valid = false;
    int lanes = 0;
    int columns = 0;
    int stack = 0;          // saved slots in the worst case for `columns` nodes (<= 3)
    int state_copies = 0;   // stack + 1 (working copy)
    std::uint64_t kv_scratch_bytes = 0;   // aligned
    std::uint64_t gdn_scratch_bytes = 0;  // aligned
    std::uint64_t ple_scratch_bytes = 0;  // aligned
    std::uint64_t kv_offset_bytes = 0;
    std::uint64_t gdn_offset_bytes = 0;
    std::uint64_t ple_offset_bytes = 0;
    std::uint64_t total_scratch_bytes = 0;
    // Three-tier invariants: tree intermediates have no host/SSD authority and no host/SSD scratch.
    std::uint64_t host_authority_bytes = 0;
    std::uint64_t ssd_authority_bytes = 0;
};

namespace tree16_state_detail {

[[nodiscard]] inline bool mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

[[nodiscard]] inline bool add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) { return false; }
    out = a + b;
    return true;
}

[[nodiscard]] inline bool align_u64(std::uint64_t value, std::uint64_t alignment,
                                    std::uint64_t& out) noexcept {
    std::uint64_t rounded = 0;
    if (!add_u64(value, alignment - 1, rounded)) { return false; }
    out = rounded / alignment * alignment;
    return true;
}

} // namespace tree16_state_detail

// Exact VRAM scratch request for the per-node verify state. Layout: [KV | GDN | PLE], each region
// aligned to 256 B. `host_authority_bytes` / `ssd_authority_bytes` are always zero: nothing here
// may be backed by host RAM or SSD.
[[nodiscard]] inline Tree16StatePlan plan_tree16_state(const Tree16StateGeometry& geometry) noexcept {
    using namespace tree16_state_detail;
    Tree16StatePlan plan;
    if (geometry.lanes < 1 || geometry.lanes > 1024) { return plan; }
    if (geometry.columns < 1 || geometry.columns > static_cast<int>(kTree16VerifyColumns)) {
        return plan;
    }
    if (geometry.kv_layers_budgeted < 0 || geometry.gdn_layers_budgeted < 0 ||
        geometry.ple_layers_budgeted < 0 || geometry.kv_block_tokens < 1) {
        return plan;
    }
    if (geometry.kv_layers_budgeted > 0 &&
        (geometry.kv_block_bytes == 0 || geometry.kv_block_tokens > 16)) {
        return plan;
    }
    if (geometry.gdn_layers_budgeted > 0 && geometry.gdn_layer_state_bytes == 0) { return plan; }
    if (geometry.ple_layers_budgeted > 0 && geometry.ple_history_bytes == 0) { return plan; }

    const int stack = tree16_dfs_stack_bound(geometry.columns);
    const int copies = stack + 1;
    const std::uint64_t lanes = static_cast<std::uint64_t>(geometry.lanes);
    const std::uint64_t columns = static_cast<std::uint64_t>(geometry.columns);
    // KV is stored in whole streamed blocks per layer (rk4v4: 4 tokens per block), so a narrow
    // tree still reserves one complete block.
    const std::uint64_t blocks_per_lane_layer =
        (columns + static_cast<std::uint64_t>(geometry.kv_block_tokens) - 1) /
        static_cast<std::uint64_t>(geometry.kv_block_tokens);

    std::uint64_t kv_raw = 0, gdn_raw = 0, ple_raw = 0;
    if (!mul_u64(lanes, blocks_per_lane_layer, kv_raw) ||
        !mul_u64(kv_raw, geometry.kv_block_bytes, kv_raw) ||
        !mul_u64(kv_raw, static_cast<std::uint64_t>(geometry.kv_layers_budgeted), kv_raw)) {
        return plan;
    }
    if (!mul_u64(lanes, static_cast<std::uint64_t>(copies), gdn_raw) ||
        !mul_u64(gdn_raw, geometry.gdn_layer_state_bytes, gdn_raw) ||
        !mul_u64(gdn_raw, static_cast<std::uint64_t>(geometry.gdn_layers_budgeted), gdn_raw)) {
        return plan;
    }
    if (!mul_u64(lanes, static_cast<std::uint64_t>(copies), ple_raw) ||
        !mul_u64(ple_raw, geometry.ple_history_bytes, ple_raw) ||
        !mul_u64(ple_raw, static_cast<std::uint64_t>(geometry.ple_layers_budgeted), ple_raw)) {
        return plan;
    }
    std::uint64_t kv = 0, gdn = 0, ple = 0;
    if (!align_u64(kv_raw, kTree16ScratchAlign, kv) ||
        !align_u64(gdn_raw, kTree16ScratchAlign, gdn) ||
        !align_u64(ple_raw, kTree16ScratchAlign, ple)) {
        return plan;
    }
    const std::uint64_t gdn_offset = kv;
    std::uint64_t ple_offset = 0, total = 0;
    if (!add_u64(gdn_offset, gdn, ple_offset) || !add_u64(ple_offset, ple, total)) {
        return plan;
    }
    plan.valid = true;
    plan.lanes = geometry.lanes;
    plan.columns = geometry.columns;
    plan.stack = stack;
    plan.state_copies = copies;
    plan.kv_scratch_bytes = kv;
    plan.gdn_scratch_bytes = gdn;
    plan.ple_scratch_bytes = ple;
    plan.kv_offset_bytes = 0;
    plan.gdn_offset_bytes = gdn_offset;
    plan.ple_offset_bytes = ple_offset;
    plan.total_scratch_bytes = total;
    plan.host_authority_bytes = 0;
    plan.ssd_authority_bytes = 0;
    return plan;
}

// Qwen4-35B-A3B geometry:
//   KV  : ceil(columns / 4) * 2176 B per layer; 10 indexed layers (or 1 with layer-local reuse).
//   GDN : 4 copies * 2,146,304 B, layer-local (30 GDN layers reuse the same scratch).
//   PLE : 4 copies * 147,456 B, layer-local (1 PLE layer).
// For C8 x 16 columns: KV 696,320 + GDN 68,681,728 + PLE 4,718,592 = 74,096,640 B (70.66 MiB),
// ~5.4% of the 1300 MiB band, and it must be granted inside that band's headroom, not by lowering
// the band. C1: 9,262,080 B (8.83 MiB). C4: 37,048,320 B (35.33 MiB).
[[nodiscard]] inline Tree16StateGeometry tree16_qwen4_35b_state_geometry(
    int lanes, int columns = static_cast<int>(kTree16VerifyColumns),
    bool kv_layer_local_reuse = false) noexcept {
    Tree16StateGeometry geometry;
    geometry.kv_block_bytes = kTree16Qwen435BKvBlockBytes;
    geometry.kv_block_tokens = kTree16Qwen435BKvBlockTokens;
    geometry.kv_layers_budgeted = kv_layer_local_reuse ? 1 : kTree16Qwen435BQsaLayers;
    geometry.gdn_layer_state_bytes = kTree16Qwen435BGdnLayerStateBytes;
    geometry.gdn_layers_budgeted = 1;
    geometry.ple_history_bytes = kTree16Qwen435BPleHistoryBytes;
    geometry.ple_layers_budgeted = kTree16Qwen435BPleLayers;
    geometry.lanes = lanes;
    geometry.columns = columns;
    return geometry;
}

// ---------------------------------------------------------------------------------------------------
// Per-node DFS schedule: decode strata::spec::pack_tree16_dfs_ops into execution steps [0, T).
// Each step names one tree node and the saved-state slot to restore BEFORE it (-1 = keep the
// current working state, which is the parent's post-state) and to save AFTER it (-1 = do not
// save). Slot indices are in [0, peak). `steps` holds 16 entries; returns the peak stack depth
// used by this tree (0..3), or -1 for invalid parent/T.
struct Tree16DfsStep {
    int node = -1;
    int restore_slot = -1;
    int save_slot = -1;
};

[[nodiscard]] inline int tree16_build_dfs_schedule(const std::int32_t* parent, int T,
                                                   Tree16DfsStep* steps) noexcept {
    if (parent == nullptr || steps == nullptr || T < 1 ||
        T > static_cast<int>(kTree16VerifyColumns)) {
        return -1;
    }
    if (parent[0] != -1) { return -1; }
    for (int u = 1; u < T; ++u) {
        if (parent[u] < 0 || parent[u] >= u) { return -1; }
    }
    // pack_tree16_dfs_ops writes T ops and zero-fills the rest of its kMaxT (32) slot array, so the
    // decode buffer must be the packer's full width, not the 16-node verify width.
    std::int32_t ops[strata::spec::TreePlan16::kMaxT] = {};
    const int peak = strata::spec::pack_tree16_dfs_ops(parent, T, ops);
    int max_save = 0;
    for (int k = 0; k < T; ++k) {
        Tree16DfsStep step;
        step.node = ops[k] & 31;
        step.restore_slot = ((ops[k] >> 5) & 15) - 1;
        step.save_slot = ((ops[k] >> 9) & 15) - 1;
        if (step.node < 0 || step.node >= T) { return -1; }
        if (step.restore_slot < -1 || step.restore_slot >= kTree16MaxDfsStack) { return -1; }
        if (step.save_slot < -1 || step.save_slot >= kTree16MaxDfsStack) { return -1; }
        if (step.save_slot >= 0) { max_save = std::max(max_save, step.save_slot + 1); }
        steps[k] = step;
    }
    if (max_save != peak || peak > kTree16MaxDfsStack) { return -1; }
    return peak;
}

// ---------------------------------------------------------------------------------------------------
// Host greedy tree accept (mirror of the device op df2_tree16_accept_greedy). Matches the existing
// strata::spec::walk_tree16_greedy semantics exactly: at node u the target's token must equal one
// child of u; the first such child in column order is followed. `target_tokens[u]` is the target's
// greedy token at node u (already sampled/scanned). path[0] = 0, emitted[k] = target_tokens at the
// accepted node. Rejected nodes' target tokens are ignored. `licensed_count = accepted + 1`.
// Commit positions are base_position + depth[path[k]] == base_position + k (contiguous), because
// every accepted child is at depth(parent) + 1.
struct Tree16GreedyAccept {
    bool valid = false;
    int accepted = -1;          // a: accepted draft tokens (>= 0), -1 when invalid
    int licensed_count = 0;     // a + 1 emitted tokens
    std::int32_t path[kTree16VerifyColumns] = {};        // accepted node columns
    std::int32_t emitted[kTree16VerifyColumns] = {};     // emitted tokens at each path node
    std::int32_t commit_positions[kTree16VerifyColumns] = {}; // base_position + k
};

[[nodiscard]] inline bool tree16_greedy_accept(const strata::spec::TreePlan16& plan, int active_T,
                                               const std::int32_t* target_tokens,
                                               std::int32_t base_position,
                                               Tree16GreedyAccept& out) noexcept {
    out = Tree16GreedyAccept{};
    if (target_tokens == nullptr) { return false; }
    if (plan.T < 1 || plan.T > static_cast<int>(kTree16VerifyColumns)) { return false; }
    if (active_T < 1 || active_T > static_cast<int>(kTree16VerifyColumns)) { return false; }
    if (plan.parent[0] != -1 || plan.depth[0] != 0) { return false; }
    for (int u = 1; u < plan.T; ++u) {
        if (plan.parent[u] < 0 || plan.parent[u] >= u) { return false; }
        if (plan.depth[u] != plan.depth[plan.parent[u]] + 1) { return false; }
    }
    const int a = strata::spec::walk_tree16_greedy(plan, active_T, target_tokens, out.path,
                                                   out.emitted);
    out.valid = true;
    out.accepted = a;
    out.licensed_count = a + 1;
    for (int k = 0; k <= a; ++k) {
        out.commit_positions[k] = base_position + plan.depth[out.path[k]];
    }
    return true;
}

// Host reference for the T16-E accepted-hidden gather (kernels::df2_tree16_gather_hidden_bf16).
// The continuation hidden of an accepted round is the hidden at the last accepted node column:
// path[accepted]. Chain verify uses the bonus column index `accepted`; under a tree the bonus
// column is path[accepted], not rectangle column `accepted`.
[[nodiscard]] inline std::int32_t tree16_selected_hidden_column(
    const Tree16GreedyAccept& accept) noexcept {
    if (!accept.valid || accept.accepted < 0 || accept.accepted >= kTree16VerifyColumns) {
        return -1;
    }
    const std::int32_t column = accept.path[accept.accepted];
    return (column >= 0 && column < kTree16VerifyColumns) ? column : -1;
}

// ---------------------------------------------------------------------------------------------------
// Host reference for the dense masked verifier's key set (kernels::df2_tree16_attention_masked_bf16).
// Query column u attends the persistent cache positions [0, base) where base is the row's anchor
// position (cache_positions[0]) plus the scratch tree columns c whose bit is set in visible[u]
// (strict ancestors | self, limited to the live nodes T). Tail columns (u >= T) and columns with an
// empty band are inert: the kernel writes exact zero and never touches state or cache.
struct Tree16DenseKeyPlan {
    std::int32_t query_column = -1;
    std::int32_t persistent_keys = 0; // positions [0, base) of the committed context
    std::uint32_t scratch_mask = 0;   // bit c: scratch column c contributes a key
    bool live = false;
};

[[nodiscard]] inline Tree16DenseKeyPlan tree16_dense_key_plan(const Tree16VerifyFrame& frame,
                                                              std::int32_t query) noexcept {
    Tree16DenseKeyPlan plan;
    if (query < 0 || query >= frame.columns || frame.T < 1 || query >= frame.T) { return plan; }
    const std::uint32_t live_mask =
        (frame.T >= 32) ? 0xffffffffu : ((1u << static_cast<unsigned>(frame.T)) - 1u);
    plan.query_column = query;
    plan.persistent_keys = frame.cache_positions[0];
    plan.scratch_mask = frame.visible[query] & live_mask;
    plan.live = plan.scratch_mask != 0u;
    return plan;
}

// ---------------------------------------------------------------------------------------------------
// Host reference for the PLE nine-column history commit (kernels::df2_tree16_ple_commit_path).
// `path[0..licensed_count-1]` are the accepted token columns (path[0] = anchor column 0,
// licensed_count = accepted + 1). Slot j (0 oldest .. 8 newest) of the new history is either
// from_before with index k+9 (0..8, the column inside the pre-verify history) or the record at tree
// column `index`. Returns false for an invalid path/count.
struct Tree16PleHistorySource {
    bool from_before = true;
    int index = 0;
};

[[nodiscard]] inline bool tree16_ple_history_sources(const std::int32_t* path,
                                                    int licensed_count, int columns,
                                                    Tree16PleHistorySource* out) noexcept {
    if (path == nullptr || out == nullptr || columns < 1 ||
        columns > static_cast<int>(kTree16VerifyColumns) || licensed_count < 1 ||
        licensed_count > columns) {
        return false;
    }
    for (int j = 0; j < 9; ++j) {
        const int k = licensed_count - 9 + j;
        if (k < 0) {
            out[j].from_before = true;
            out[j].index = k + 9;
        } else {
            const int column = path[k];
            if (column < 0 || column >= columns) { return false; }
            out[j].from_before = false;
            out[j].index = column;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------
// TierBudgetPlan integration request. The engine adds `vram_workspace_bytes` to
// VramTierFacts::workspace_bytes (fixed VRAM, solved before KV/EC and the [1200, 1300] MiB band),
// then calls tree16_state_gate with the remaining headroom above the band. Host RAM and SSD
// requests are zero: tree intermediates never move to host or SSD authority layers.
struct Tree16TierRequest {
    bool valid = false;
    int lanes = 0;
    int columns = 0;
    std::uint64_t vram_workspace_bytes = 0;
    std::uint64_t host_ram_bytes = 0;
    std::uint64_t ssd_bytes = 0;
    bool requires_explicit_grant = true; // must be part of TierBudgetPlan, not an implicit allocation
    bool preserves_existing_band = true; // band [1200, 1300] MiB and WDDM LOW 850 MiB unchanged
};

[[nodiscard]] inline Tree16TierRequest tree16_tier_request(const Tree16StatePlan& plan) noexcept {
    Tree16TierRequest request;
    if (!plan.valid) { return request; }
    request.valid = true;
    request.lanes = plan.lanes;
    request.columns = plan.columns;
    request.vram_workspace_bytes = plan.total_scratch_bytes;
    request.host_ram_bytes = 0;
    request.ssd_bytes = 0;
    request.requires_explicit_grant = true;
    request.preserves_existing_band = true;
    return request;
}

// True iff the scratch fits the VRAM headroom that remains above the steady-state free band after
// fixed allocations (weights, graph workspace, state images) and the KV/EC solve. The tree path
// must not lower the band to create room: when this is false the batch stays on the chain verifier.
[[nodiscard]] inline bool tree16_scratch_fits(const Tree16StatePlan& plan,
                                              std::uint64_t headroom_above_band_bytes) noexcept {
    return plan.valid && plan.total_scratch_bytes <= headroom_above_band_bytes;
}

enum class Tree16StateGate : std::uint8_t {
    Ready = 0,
    PolicyBlocked, // env off / non-greedy / grammar-masked / plan too wide: chain verifier
    BudgetBlocked, // scratch does not fit the headroom above the band: chain verifier
    InvalidPlan,
};

[[nodiscard]] inline constexpr Tree16StateGate tree16_state_gate(
    Tree16VerifyGate policy, const Tree16StatePlan& plan,
    std::uint64_t headroom_above_band_bytes) noexcept {
    if (policy != Tree16VerifyGate::Ready) { return Tree16StateGate::PolicyBlocked; }
    if (!plan.valid) { return Tree16StateGate::InvalidPlan; }
    if (!tree16_scratch_fits(plan, headroom_above_band_bytes)) {
        return Tree16StateGate::BudgetBlocked;
    }
    return Tree16StateGate::Ready;
}

[[nodiscard]] inline constexpr const char* tree16_state_gate_reason(
    Tree16StateGate gate) noexcept {
    switch (gate) {
    case Tree16StateGate::Ready:
        return "tree state scratch granted in VRAM; persistent authority untouched until accept";
    case Tree16StateGate::PolicyBlocked:
        return "tree policy gate is not Ready (env off, non-greedy, grammar-masked, or too wide); "
               "stay on the chain verifier";
    case Tree16StateGate::BudgetBlocked:
        return "tree state scratch does not fit the VRAM headroom above the [1200,1300] MiB band; "
               "decline tree verify and stay on the chain verifier";
    case Tree16StateGate::InvalidPlan: return "tree state geometry/plan is invalid";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------------------------------
// Single host readiness decision for one DFlash tree-verify round (the T16-E wiring entry point).
// draft.cpp / the engine should call this once per round and build `tree_rows`, bind the tree frame
// and reserve the state scratch only when `active` is true. It composes the model/policy gate
// (tree16_verify_gate: env, greedy, grammar, width, indexed attention, dense BF16 KV, GDN, PLE)
// with the VRAM state/budget gate (tree16_state_gate: valid geometry and scratch within the
// headroom above the [1200, 1300] MiB band). `reason` is the first non-Ready gate's explanation.
struct Tree16VerifyModelFacts {
    bool env_on = false;
    bool all_rows_greedy = false;
    bool any_grammar_masked = false;
    bool plan_fits = false;
    bool indexed_attention_present = false;
    bool dense_kv_bf16_supported = true;
    bool has_linear_attention_layers = false;
    bool has_ple = false;
    // Per-node tree kernels wired for the model's indexed attention / GDN / PLE (default false:
    // those layers keep the chain fallback until the corresponding integration lands).
    bool indexed_tree_supported = false;
    bool gdn_tree_supported = false;
    bool ple_tree_supported = false;
};

struct Tree16RoundReadiness {
    bool active = false; // true only when the policy and state gates are both Ready
    Tree16VerifyGate policy = Tree16VerifyGate::EnvOff;
    Tree16StateGate state = Tree16StateGate::PolicyBlocked;
    const char* reason = "unknown";
};

// T16 task-56 host precheck helper: every non-linear attention layer must use BF16 paged KV and
// indexed (QSA) layers must use the non-streamed layout. draft.cpp maps a false dense-storage
// result to dense_kv_bf16_supported and a false indexed result to indexed_tree_supported, so the
// round stays on the chain verifier. (Layer enumeration itself happens in draft.cpp over
// TextConfig::layer_types.)
[[nodiscard]] inline constexpr bool tree16_attention_kv_supported(
    bool all_attention_layers_bf16, bool qsa_streamed) noexcept {
    return all_attention_layers_bf16 && !qsa_streamed;
}

// T16 task-55/56 QSA dense-equivalent subset: the tree path is valid only when every row's visible
// prefix (frontier + live T) fits the selection cap of 4 tokens per selection block; the indexer
// then selects all blocks, so the tree-masked dense-equivalent attention equals the chain sparse
// attention. Longer prefixes stay on the chain verifier. Mirrors
// qsa_tree16_dense_subset_visible_limit(selection_blocks) in ops/softmax_attention/qsa/qsa_tree16.h.
[[nodiscard]] inline constexpr std::int64_t tree16_qsa_dense_subset_visible_limit(
    int selection_blocks) noexcept {
    return selection_blocks > 0 ? 4LL * static_cast<std::int64_t>(selection_blocks) : 0;
}

[[nodiscard]] inline bool tree16_qsa_dense_subset_supported(const std::int32_t* frontiers,
                                                            const std::int32_t* live_nodes,
                                                            int batch,
                                                            int selection_blocks) noexcept {
    if (frontiers == nullptr || live_nodes == nullptr || batch < 1 || selection_blocks < 1) {
        return false;
    }
    const std::int64_t limit = tree16_qsa_dense_subset_visible_limit(selection_blocks);
    for (int row = 0; row < batch; ++row) {
        const std::int64_t frontier = frontiers[row];
        const std::int64_t live = live_nodes[row];
        if (frontier < 0 || live < 1 || frontier + live > limit) { return false; }
    }
    return true;
}

[[nodiscard]] inline Tree16RoundReadiness tree16_round_readiness(
    const Tree16VerifyModelFacts& facts, const Tree16StatePlan& plan,
    std::uint64_t headroom_above_band_bytes) noexcept {
    Tree16RoundReadiness out;
    out.policy = tree16_verify_gate(
        facts.env_on, facts.all_rows_greedy, facts.any_grammar_masked, facts.plan_fits,
        facts.indexed_attention_present, facts.dense_kv_bf16_supported,
        facts.has_linear_attention_layers, facts.has_ple, facts.indexed_tree_supported,
        facts.gdn_tree_supported, facts.ple_tree_supported);
    out.state = tree16_state_gate(out.policy, plan, headroom_above_band_bytes);
    out.active = out.policy == Tree16VerifyGate::Ready && out.state == Tree16StateGate::Ready;
    if (out.policy != Tree16VerifyGate::Ready) {
        out.reason = tree16_verify_gate_reason(out.policy);
    } else if (out.state != Tree16StateGate::Ready) {
        out.reason = tree16_state_gate_reason(out.state);
    } else {
        out.reason = "tree verify ready (dense-only, greedy, VRAM scratch granted)";
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------
// T16 task-65: CUDA Graph + Tree-16. When CUDA Graph is enabled, DFlash2 Finish rounds are normally
// captured and `capturing == true` forces the chain verifier (tree frames/accept/commits use host
// readbacks). To let Tree-16 run with CUDA Graph on, a tree-eligible round bypasses the Finish
// graph in decode.cpp (`finish = nullptr` -> eager verify/accept, `capturing == false`) while every
// other round keeps the captured Finish graph. NINFER_DF2_TREE16_CAPTURE (default ON; explicit
// falsy value disables) restores the old captured->chain gate when set to 0.
// `qsa_subset_ok` is evaluated with the conservative worst-case live_T = width so any tree plan
// (T <= width) the selector produces stays inside the dense-equivalent QSA subset.
[[nodiscard]] inline bool tree16_env_default_on_value(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') { return true; }
    return !(value[0] == '0' || value[0] == 'f' || value[0] == 'F' || value[0] == 'n' ||
             value[0] == 'N');
}

[[nodiscard]] inline bool tree16_capture_bypass_enabled() noexcept {
    static const bool on = tree16_env_default_on_value(std::getenv("NINFER_DF2_TREE16_CAPTURE"));
    return on;
}

struct Tree16CaptureRoundFacts {
    bool capture_bypass_enabled = false; // NINFER_DF2_TREE16_CAPTURE
    bool tree_env_on = false;            // calibrated Tree-16 switch
    bool all_rows_greedy = false;
    bool any_grammar_masked = true;
    bool attention_kv_supported = false; // dense BF16; indexed BF16/rk4v4; non-streamed
    bool gdn_supported = false;          // no GDN layers, or geometry valid + per-node wired
    bool ple_supported = false;          // no PLE, or per-node wired
    bool headroom_granted = false;       // tree16_scratch_headroom_bytes != 0
    bool qsa_subset_ok = true;           // every row frontier + width <= 4*selection_blocks
    bool full_extent = true;             // every row proposal_extent + 1 == width
};

[[nodiscard]] inline constexpr bool tree16_capture_bypass_eligible(
    const Tree16CaptureRoundFacts& facts) noexcept {
    return facts.capture_bypass_enabled && facts.tree_env_on && facts.all_rows_greedy &&
           !facts.any_grammar_masked && facts.attention_kv_supported && facts.gdn_supported &&
           facts.ple_supported && facts.headroom_granted && facts.qsa_subset_ok &&
           facts.full_extent;
}

// T16 task-66: streamed QSA tree readiness. Allowed only when the QSA streamed device subset is
// ready, every attention layer is indexed (the 35B layout; streamed QSA with dense FullAttention
// layers stays chain), the streamed storage is BF16 or rk4v4, and the round is non-captured with
// the same dense-equivalent QSA subset. `streamed_device_ready` is fed from
// ninfer::ops::detail::qsa::qsa_tree16_streamed_device_ready at the draft.cpp/decode.cpp call
// sites (see the placeholder below until the QSA header declares that marker).
[[nodiscard]] inline constexpr bool tree16_streamed_qsa_tree_supported(
    bool streamed_device_ready, bool all_attention_layers_indexed,
    bool storage_supported) noexcept {
    return streamed_device_ready && all_attention_layers_indexed && storage_supported;
}

// The streamed QSA tree device marker (task-66). Draft/round prechecks key on this alias so the
// gate opens automatically when qsa-prompt flips qsa_tree16_streamed_device_ready.
inline constexpr bool tree16_streamed_qsa_device_ready =
    ninfer::ops::detail::qsa::qsa_tree16_streamed_device_ready;

// T16 task-67: host-only gate for the per-round Tree-16 selector/frame work in the DFlash2
// proposal (Forward) and for the per-row valid_nodes readback in Finish. Rounds that fail these
// cheap host conditions can never run the tree verifier (long context beyond the dense-equivalent
// QSA subset, non-greedy, grammar-constrained, partial extent, no headroom grant, capture/warm),
// so skipping the selector kernels (and, in Finish, the D2H synchronize) removes pure overhead
// without changing the chain proposals: `select_tree16` never writes the chain drafts or
// proposal_q, and Finish rejects a lane whose frame was not rebuilt this round.
struct Tree16ProposalRoundFacts {
    bool env_on = false;               // tree env on && !capturing && !warm_dry_run()
    bool headroom_granted = false;     // tree16_scratch_headroom_bytes != 0
    bool all_rows_greedy = false;
    bool any_grammar_masked = true;
    bool full_extent = false;          // every row proposal_extent + 1 == width
    bool indexed_attention_present = false;
    bool qsa_subset_ok = true;         // every row frontier + width <= 4*selection_blocks
};

[[nodiscard]] inline constexpr bool tree16_proposal_selector_allowed(
    const Tree16ProposalRoundFacts& facts) noexcept {
    return facts.env_on && facts.headroom_granted && facts.all_rows_greedy &&
           !facts.any_grammar_masked && facts.full_extent &&
           (!facts.indexed_attention_present || facts.qsa_subset_ok);
}

// T16 task-73: per-round metadata cache shared by the QSA Tree-16 verify and streamed accept
// commit hot paths. Both paths run once per indexed layer inside one round with identical
// per-row metadata (base position, live node count, table row, accepted count) that used to be
// copied back from the device with a cudaStreamSynchronize for every layer (10 layers -> 10
// synchronizes per round in each path). The cache keeps the host copy - and, in the verify path,
// the host-built scratch tables uploaded for the round - while the compact layer ordinal
// strictly increases inside the round. A new round restarts at ordinal 0, which is never greater
// than the cached ordinal, so the first layer always reloads; the caller also compares its own
// key (frame/row pointers, tensor addresses, geometry) and reloads on any mismatch. The ordinal
// advances on store()/touch(), so a failed layer never poisons the next call, and calling the
// same ordinal twice is treated as a new round boundary and reloads rather than reusing values
// that may have been refreshed by another pass.
template <typename Payload>
struct Tree16RoundMetaCache {
    bool valid = false;
    int last_ordinal = -1;
    Payload payload{};

    [[nodiscard]] bool hits(int ordinal) const noexcept {
        return valid && ordinal > last_ordinal;
    }
    void store(int ordinal, const Payload& value) noexcept {
        payload = value;
        last_ordinal = ordinal;
        valid = true;
    }
    void touch(int ordinal) noexcept { last_ordinal = ordinal; }
};

// T16 task-86: host-only online EV observation handoff between draft.cpp (Finish tree staging) and
// decode.cpp (the round's host timing + accepted counts). draft.cpp owns one Tree16EvSelector per
// engine lane; Finish records the live tree width T it actually staged per lane and decode.cpp
// consumes it once per round after its existing round stream wait. Neither call touches the device
// or adds a D2H copy/synchronization: the pending table is plain host memory and the observed
// milliseconds are decode.cpp's already-measured round wall time (`seconds * 1000`). EV off or a
// chain round makes all three no-ops (no pending slot is recorded), so the default path is
// unchanged. `tree16_ev_observe_round` is called per active row with the row's lane id and the
// accepted draft count already read from host egress.
void tree16_ev_round_begin() noexcept;
void tree16_ev_note_tree_round(int lane, int live_nodes) noexcept;
void tree16_ev_observe_round(int lane, int accepted, double round_ms) noexcept;

} // namespace ninfer::models::text_arch::execution
