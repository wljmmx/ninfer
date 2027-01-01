#pragma once

// Tree-16 target-verify frame (T16-C): the host contract plus the device-backing reference for the
// frame that PackDrafter::build_tree16_verify_frame materialises
// (kernels::df2_tree16_build_verify_frame in src/ops/dflash2/dflash2_tree16.cu).
//
// Column u is tree node u in best-first selector order (node 0 = anchor; parent[u] < u, so every
// ancestor has a lower column index). Two consequences drive the verify layer:
//   * cache positions (and RoPE positions) are base + depth[u]. Best-first order is NOT
//     breadth-first: a grandchild can precede a shallower sibling, so positions are not monotone in
//     column order.
//   * equal depth means equal position. Siblings share a position, so a position-causal rule would
//     let them read each other. The authoritative in-tree visibility is the per-column band
//     visible[u] = strict ancestors of u | u (bit c = column c). Committed context before the base
//     position is outside the band and visible to every node.
//
// The band is the attention mask contract. What still has to consume it (outside this task's write
// scope, see docs/maintainer/dflash2-tree16-t16c-verify-frame.md):
//   * a masked variant of ops::causal_softmax_attention (dense arm) and of the QSA prepare/sparse
//     GQA path (indexed arm) that accepts the per-column band instead of deriving visibility from
//     positions alone;
//   * column-addressed KV staging, because the position-indexed KV append writes two same-depth
//     siblings into the same slot (T16-D);
//   * per-node GDN replay/state addressing and PLE per-node history (T16-D);
//   * tree accept with the greedy walk and the non-greedy explicit exit (T16-E).
// Until those exist the engine keeps verifying the chain drafts; the calibrated selector builds the
// frame only under the (round 10 default-off, explicit truthy on) NINFER_DF2_TREE16_CAL switch; gate
// readiness still decides whether a round runs the tree verifier or stays on the chain.

#include "ops/dflash2/dflash2_tree16.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::models::text_arch::execution {

inline constexpr std::int32_t kTree16VerifyColumns = 16;

// Host-side frame for one request row. `columns` is the verify width the row asks for (1..16, the
// [width] slot of the verify rectangle); `T` is the live node count and the row's valid_columns.
// Columns [0, T) are live; [T, columns) are inert tail columns that repeat the last live position,
// carry visible = 0 and must produce exact zero without mutating state.
struct Tree16VerifyFrame {
    std::int32_t columns = 0;
    std::int32_t T = 1;
    std::int32_t ids[kTree16VerifyColumns] = {};
    std::int32_t cache_positions[kTree16VerifyColumns] = {};
    std::int32_t rope_positions[kTree16VerifyColumns] = {};
    std::uint32_t visible[kTree16VerifyColumns] = {};
};

// Host builder from a TreePlan16 (the reference of the device frame builder).
// `base_position` is the execution frontier (anchor position, column 0); `base_rope_position` is
// the row's target RoPE position at column 0 (frontier + rope_delta). The plan's node order, tok,
// depth and ancestor masks are preserved; nothing is reordered.
[[nodiscard]] inline Tree16VerifyFrame build_tree16_verify_frame(
    const strata::spec::TreePlan16& plan, std::int32_t max_columns, std::int32_t base_position,
    std::int32_t base_rope_position) {
    Tree16VerifyFrame frame{};
    frame.columns = std::clamp<std::int32_t>(max_columns, 1, kTree16VerifyColumns);
    frame.T = std::clamp<std::int32_t>(plan.T, 1, frame.columns);
    const std::uint32_t live_mask =
        (frame.T >= 32) ? 0xffffffffu : ((1u << static_cast<unsigned>(frame.T)) - 1u);
    for (std::int32_t u = 0; u < frame.T; ++u) {
        frame.ids[u] = plan.tok[u];
        frame.cache_positions[u] = base_position + plan.depth[u];
        frame.rope_positions[u] = base_rope_position + plan.depth[u];
        frame.visible[u] =
            (plan.anc_mask[u] | (1u << static_cast<unsigned>(u))) & live_mask;
    }
    const std::int32_t tail_cache = base_position + plan.depth[frame.T - 1];
    const std::int32_t tail_rope = base_rope_position + plan.depth[frame.T - 1];
    for (std::int32_t u = frame.T; u < frame.columns; ++u) {
        frame.ids[u] = plan.tok[0];
        frame.cache_positions[u] = tail_cache;
        frame.rope_positions[u] = tail_rope;
        frame.visible[u] = 0u;
    }
    return frame;
}

// Host reference of the device builder for the selector's fixed-slot output (sentinel tail, slots
// after the last admitted node): normalize the slots with
// strata::spec::tree16_plan_from_selector_slots, then build the frame.
[[nodiscard]] inline Tree16VerifyFrame build_tree16_verify_frame_from_selector_slots(
    int rows, int slots, const std::int32_t* tok, const std::int32_t* parent,
    const std::int32_t* depth, const std::uint32_t* anc_mask, const float* reach,
    std::int32_t max_columns, std::int32_t base_position, std::int32_t base_rope_position) {
    const strata::spec::TreePlan16 plan =
        strata::spec::tree16_plan_from_selector_slots(rows, slots, tok, parent, depth, anc_mask,
                                                      reach);
    return build_tree16_verify_frame(plan, max_columns, base_position, base_rope_position);
}

// Bit c of visible[u] is set iff column c is an ancestor of u or u itself. Columns outside [0, T)
// are never visible. This is the per-(query, key) answer a tree-masked attention kernel must
// implement for the in-tree columns.
[[nodiscard]] inline bool tree16_visible(const Tree16VerifyFrame& frame, std::int32_t query,
                                         std::int32_t key) noexcept {
    if (query < 0 || key < 0 || query >= frame.T || key >= frame.T) { return false; }
    return ((frame.visible[query] >> static_cast<unsigned>(key)) & 1u) != 0u;
}

// Dense [T][T] byte form of the in-tree mask (row-major by query; 1 = visible). Host reference for
// tests and a CPU attention oracle; the device contract is the bit band above.
inline void tree16_visible_matrix(const Tree16VerifyFrame& frame, std::uint8_t* out) noexcept {
    if (out == nullptr) { return; }
    for (std::int32_t u = 0; u < frame.T; ++u) {
        for (std::int32_t c = 0; c < frame.T; ++c) {
            out[static_cast<std::size_t>(u) * static_cast<std::size_t>(frame.T) +
                static_cast<std::size_t>(c)] = tree16_visible(frame, u, c) ? 1u : 0u;
        }
    }
}

// Policy gate for a Tree-16 verify round (T16-E policy half): greedy-only and no grammar mask.
// Width: round 11 (task-81) adds the host EV width selector (dflash2_tree16.h Tree16EvSelector,
// Strata Rtx30SpecSelector port) so the plan can be a prefix T <= cap <= 16 instead of FullCap;
// the verify rectangle stays at `width` columns (k+1) with [T, width) inert tail columns and
// `plan_fits` still requires width <= 16 and a valid plan. The selector's log_z_tail producer is
// wired as an opt-in (NINFER_DF2_TREE16_SINK default off). Non-greedy rows must stay on the chain
// verifier: stochastic tree verification needs depth-keyed exp-race sampling (Gumbel draws keyed by
// token and depth) and per-node ancestor penalty histories, which ninfer's sampler does not have.
// An explicit zero / non-positive temperature is greedy; the caller evaluates `all_rows_greedy`
// from the request sampling configs, `any_grammar_masked` from whether any row carries a
// non-trivial grammar bitmap, and `plan_fits` from the tree width (<= 16) and a valid plan.
//
// Dense-only tree path (T16-D/E): the tree verifier has no tree-aware QSA/indexed-attention prepare
// or sparse GQA, so a model (or layer set) carrying indexed attention layers stays on the chain
// verifier (`IndexedAttention`). Likewise the dense masked verifier is written for the BF16 paged
// KV profile only; any other dense KV storage stays on the chain (`KvStorageUnsupported`). Both
// conditions are caller-supplied model facts and default to the permissive value so the original
// four-argument call sites remain valid.
//
// Per-node GDN and PLE are not wired into the tree verifier yet (the chain recurrence/conv and the
// column-ordered PLE window only implement one row-chain per rectangle). A model with linear
// (GDN) layers or PLE therefore stays on the chain verifier (`GdnStateUnsupported`,
// `PleUnsupported`) until those per-node kernels exist. Every current pack carries GDN, so the
// tree verifier is dense-only and, for now, model-capability blocked in practice.
enum class Tree16VerifyGate : std::uint8_t {
    Ready = 0,
    EnvOff,
    NonGreedy,
    GrammarMasked,
    TooWide,
    IndexedAttention,
    KvStorageUnsupported,
    GdnStateUnsupported,
    PleUnsupported,
};

[[nodiscard]] inline constexpr Tree16VerifyGate tree16_verify_gate(bool env_on,
                                                                  bool all_rows_greedy,
                                                                  bool any_grammar_masked,
                                                                  bool plan_fits,
                                                                  bool indexed_attention_present = false,
                                                                  bool dense_kv_bf16_supported = true,
                                                                  bool has_linear_attention_layers = false,
                                                                  bool has_ple = false,
                                                                  bool indexed_tree_supported = false,
                                                                  bool gdn_tree_supported = false,
                                                                  bool ple_tree_supported = false) noexcept {
    if (!env_on) { return Tree16VerifyGate::EnvOff; }
    if (!all_rows_greedy) { return Tree16VerifyGate::NonGreedy; }
    if (any_grammar_masked) { return Tree16VerifyGate::GrammarMasked; }
    if (!plan_fits) { return Tree16VerifyGate::TooWide; }
    if (indexed_attention_present && !indexed_tree_supported) {
        return Tree16VerifyGate::IndexedAttention;
    }
    if (!dense_kv_bf16_supported) { return Tree16VerifyGate::KvStorageUnsupported; }
    if (has_linear_attention_layers && !gdn_tree_supported) {
        return Tree16VerifyGate::GdnStateUnsupported;
    }
    if (has_ple && !ple_tree_supported) { return Tree16VerifyGate::PleUnsupported; }
    return Tree16VerifyGate::Ready;
}

// Round 14 (task-87): Finish pre-gate acceptance rule for the frame's `columns`. Non-trim rounds
// keep the existing contract `frame.columns == width`. A trim round (trim env + CAL tree round +
// EV, single active row) also accepts a trimmed frame with 2 <= frame.columns < width; its
// frame.columns IS the round's verify rectangle width W. The trimmed frame is used only when the
// tree readiness gate and scratch allocation succeed; if they fall back to the chain verifier the
// full-width rectangle is used unchanged (the frame is never consulted).
[[nodiscard]] inline constexpr bool tree16_frame_columns_allowed(
    std::int32_t frame_columns, std::int32_t width, bool trim_round,
    std::int32_t batch_size) noexcept {
    if (frame_columns == width) { return true; }
    return trim_round && batch_size == 1 && frame_columns >= 2 && frame_columns < width;
}

[[nodiscard]] inline constexpr const char* tree16_verify_gate_reason(
    Tree16VerifyGate gate) noexcept {
    switch (gate) {
    case Tree16VerifyGate::Ready: return "ready";
    case Tree16VerifyGate::EnvOff: return "NINFER_DF2_TREE16_CAL is off";
    case Tree16VerifyGate::NonGreedy:
        return "tree verify is greedy-only: non-greedy rows stay on the chain verifier";
    case Tree16VerifyGate::GrammarMasked:
        return "grammar-masked rows stay on the chain verifier (per-node grammar is not implemented)";
    case Tree16VerifyGate::TooWide: return "tree plan does not fit the 16-column verify width";
    case Tree16VerifyGate::IndexedAttention:
        return "tree verify is dense-only: QSA/indexed attention layers stay on the chain verifier";
    case Tree16VerifyGate::KvStorageUnsupported:
        return "tree verify supports the BF16 paged KV profile only; other KV storage stays on the "
               "chain verifier";
    case Tree16VerifyGate::GdnStateUnsupported:
        return "tree verify has no per-node GDN state replay/commit yet; linear-attention layers "
               "stay on the chain verifier";
    case Tree16VerifyGate::PleUnsupported:
        return "tree verify has no per-node PLE history/lookup yet; PLE models stay on the chain "
               "verifier";
    }
    return "unknown";
}

// T16 next increment: per-row attention binding consumed by TextContext::attn_mix under a tree
// verify pass. `cache_positions` / `visible` / `valid_nodes` are device I32 [columns] / U32
// [columns] / I32 [1] from PackDrafter::tree16_verify_frame(lane); `kv_k` / `kv_v` point to the
// lane's layer-0 KV columns ([head_dim, kv_heads, columns] BF16 / FP16) and advance by
// `kv_layer_stride_bytes` per attention layer. Pure pointer view; no ownership.
struct Tree16AttentionRow {
    const std::int32_t* cache_positions = nullptr;
    const std::uint32_t* visible = nullptr;
    const std::int32_t* valid_nodes = nullptr;
    void* kv_k = nullptr;
    void* kv_v = nullptr;
};

struct Tree16AttentionBinding {
    const Tree16AttentionRow* rows = nullptr;
    int batch = 0;
    int columns = 0;
    std::size_t kv_layer_stride_bytes = 0;
    // T16 PLE (task-51): host copy of the per-row tree parent arrays, row-major [batch][columns]
    // (parent[u] < u for live nodes, -1 for the anchor and inert tail). Null when the model has no
    // PLE stage; PLE models use it to open a tree window (ancestor n-gram hash + conv).
    const std::int32_t* parents_host = nullptr;
    // T16 GDN per-node (task-50): host mirrors needed to build the per-row DFS binding.
    const std::int32_t* live_nodes_host = nullptr;              // [batch] live T per row
    const std::int32_t* state_source_slots_host = nullptr;      // [batch] persistent source slot
    const std::int32_t* state_destination_slots_host = nullptr; // [batch] commit destination slot
    void* const* gdn_scratch = nullptr;                         // per row lane GDN scratch base
    std::int32_t gdn_state_copies = 0;                          // plan.state_copies
};

} // namespace ninfer::models::text_arch::execution
