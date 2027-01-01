#pragma once

#include "ninfer/types.h"

// task-52 (Tree-16 QSA tree-aware verify): host planner, reference attention and accept commit
// plan for indexed (QSA) verify rectangles.
//
// STATUS (task-55 / task-64 / task-66): the non-streamed paged AND streamed (shadow) paged
// **dense-equivalent** device subset is implemented in qsa_tree16_ops.h/.cu and
// `qsa_tree16_device_ready == true` for BOTH storage BFloat16 and RotatedInt4KeyInt4ValueGroup64
// (rk4v4); streamed QSA tree support is gated by `qsa_tree16_streamed_device_ready`:
//   * tree-masked staging prepare writes prepared K/V + index leaves + raw records into VRAM
//     scratch via ops::qsa_prepare on a scratch paged cache (no persistent KV/index/tail write);
//     BF16 uses K BF16 / V FP16; rk4v4 uses the same rk4v4 int4 + G64 scale layout as the chain
//     prepare (rotated K, original-frame V; index leaves stay BF16 for both storages);
//   * attention is the dense masked tree GQA over the persistent paged main cache [0, base) +
//     visible ancestor columns (BF16: existing df2_tree16_attention_masked_bf16; rk4v4:
//     qsa_tree16_attention_masked_rk4v4 rotates Q and decodes rk4v4 pages / staged columns),
//     followed by the output gate (sigmoid_mul);
//   * accept commit writes only the accepted path: KV via qsa_tree16_commit_kv (rk4v4 copies the
//     staged quantized 272-byte cells; BF16 copies the gathered columns; draft.cpp keeps the
//     existing dense BF16 commit loop), index leaf blocks + raw tail state via
//     qsa_tree16_commit_index_tail.
// The subset is exact only when every complete 4-token block is selected by the QSA indexer,
// i.e. base_position + live_T <= 4 * selection_blocks (2048 tokens for selection_blocks=512); see
// qsa_tree16_dense_subset_visible_limit / qsa_tree16_plan_within_dense_subset. Longer prefixes
// and other storages stay on the chain verifier (qsa_mix throws a guarded std::logic_error if a
// tree binding arrives outside the subset). rk4v4 eligibility is gated by
// qsa_tree16_rk4v4_device_ready / qsa_tree16_paged_storage_supported.
// Streamed QSA (task-66): when `qsa_tree16_streamed_device_ready == true` and the caller gates on
// !capturing, the verify path builds a shadow paged cache in QSA scratch (prefix [0, base) copied
// from the stream authority + staged columns via ops::qsa_prepare) and reuses the dense masked
// tree GQA kernels; accept commits only the accepted path through qsa_stream_tree_commit()
// (state/qsa_stream_runtime.h): stream 4-token K/V blocks in host authority + device-slot
// write-through, stream leaf/coarse index planes, and persistent tail state. All-attention-layers-
// indexed layouts (Qwen4 35B) only; captured rounds stay chain.
//
// Contract (mirrors execution/tree16_verify.h):
//   * column u is a live tree node (0 = anchor root); parent[u] < u (best-first selector order);
//     depth[u] = popcount(visible[u]) - 1; cache_position[u] = base_position + depth[u];
//     rope_position[u] = base_rope + depth[u]; visible[u] bits = strict ancestors | u.
//   * committed context is tokens [0, base_position) in the persistent QSA authority.
//   * tree nodes are staged at PHYSICAL cells base_position + u (column-addressed scratch), so
//     same-depth siblings never collide and no intermediate node touches the persistent
//     KV/index/tail authority. The logical chain position of node u is base_position + depth[u];
//     the indexer sees the logical prefix [0, logical_position] exactly like a chain step, and
//     the selection is remapped to physical cells through the ancestor chain (logical token
//     base+k -> physical cell base + chain_columns[k]). All inclusive ancestors are appended to
//     the attention cell list so every node attends its full chain.
//   * after accept: only the accepted path columns are copied in place (ascending) from
//     base+path[k] to base+k, k = 0..accepted_tokens-1; rejected columns never enter the
//     committed prefix.
//
// The cell ids used here are token-granular "logical QSA cells": a committed token id (< base) or
// a tree staging cell (base + column). The device tree ops must map those cells onto the QSA KV
// block layout (4-token blocks, index leaf/coarse planes, raw tail records); the accept commit
// plan is expressed in the same cell units.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ninfer::ops::detail::qsa {

// Compile-time availability marker for the gating layer (dflash-tree's Tree-16 gate includes this
// header). True since task-55 for the BF16 non-streamed paged **dense-equivalent** device subset
// (requires every row base_position + live_T <= 4 * selection_blocks; see
// qsa_tree16_dense_subset_visible_limit). rk4v4/other storages and streamed host-tier QSA stay on
// the chain verifier; the gate must also keep longer prefixes on the chain verifier.
inline constexpr bool qsa_tree16_device_ready = true;
inline constexpr int kQsaTree16MaxColumns = 16;

// task-64: rk4v4 (RotatedInt4KeyInt4ValueGroup64) non-streamed paged QSA tree support marker.
// Flipped to true together with the compiled/tested rk4v4 gather/attention/commit ops; the
// readiness gate should key rk4v4 eligibility on this marker (or on
// qsa_tree16_paged_storage_supported, which consults it).
inline constexpr bool qsa_tree16_rk4v4_device_ready = true;

// task-66: streamed QSA (host-tier blocks / stream authority) tree support marker. Enabled after
// the streamed shadow verify + stream accept commit ops compiled (nvcc/MSVC), passed host tests
// and passed lead GPU validation on 262K q4native rk4v4 streamed DFlash2 with CUDA Graph on
// (short-prefix dense-equivalent subset; long prefixes > 4*S stay on the chain verifier).
inline constexpr bool qsa_tree16_streamed_device_ready = true;

// True for the QSA paged main-KV storages supported by the tree-aware device subset
// (BFloat16 always; RotatedInt4KeyInt4ValueGroup64 only when qsa_tree16_rk4v4_device_ready).
// The caller must additionally require the non-streamed QSA layout (NINFER_QSA_STREAMED=0) and
// the dense-equivalent visible limit.
[[nodiscard]] inline constexpr bool
qsa_tree16_paged_storage_supported(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::BFloat16 ||
           (qsa_tree16_rk4v4_device_ready &&
            storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64);
}

// task-64 rk4v4 staged quantized cell layout (per kv head, per token column):
//   K data [0,128), K G64 FP16 scales [128,136), V data [136,264), V G64 FP16 scales [264,272).
// The gather kernel copies the scratch rk4v4 cell into this 272-byte layout and the accept commit
// kernel copies it verbatim into the persistent rk4v4 pages (so committed bytes equal a chain
// prepare). Layout constants are host-visible for the gating/tests.
inline constexpr int kQsaTree16Rk4v4KDataBytes = 128;
inline constexpr int kQsaTree16Rk4v4KScaleOffset = 128;
inline constexpr int kQsaTree16Rk4v4KScaleBytes = 8;
inline constexpr int kQsaTree16Rk4v4VDataOffset = 136;
inline constexpr int kQsaTree16Rk4v4VScaleOffset = 264;
inline constexpr int kQsaTree16Rk4v4VScaleBytes = 8;
inline constexpr int kQsaTree16Rk4v4CellBytes = 272;

[[nodiscard]] inline int qsa_tree16_popcount(std::uint32_t v) noexcept {
    int count = 0;
    while (v != 0u) {
        v &= v - 1u;
        ++count;
    }
    return count;
}

// task-55 dense-equivalent subset: the QSA indexer selects every candidate block when
// floor((p+1)/4) <= selection_blocks, so the chain sparse attention reads every visible token
// (all blocks + incomplete tail) and equals dense masked attention over the same cells. The
// largest supported visible prefix is therefore 4 * selection_blocks tokens.
[[nodiscard]] inline constexpr int
qsa_tree16_dense_subset_visible_limit(int selection_blocks) noexcept {
    return selection_blocks > 0 ? selection_blocks * 4 : 0;
}

// task-89 (Tree-16 verify rectangle trim): host layout planner for the process-global QSA tree
// scratch. `qsa_tree16_acquire_scratch` in qsa_tree16_ops.cu computes every view offset and the
// total byte count with this function. With the opt-in trim the active verify width
// `W = columns = active_sequence_width_ = tb.columns = T` may change every round (EV-selected
// tree width, batch == 1), so the acquisition path reserves the capacity of
// kQsaTree16MaxColumns for the held storage/head geometry and reuses it for any W <= 16 by
// recomputing this layout and updating the view (no cudaFree/cudaMalloc per width change).
// Everything except the paged regions and the block table scales with `columns`; offsets are
// 256-byte aligned in the order below, matching QsaTree16ScratchView.
struct QsaTree16ScratchLayout {
    std::size_t total_bytes = 0;
    std::size_t k_pages = 0;
    std::size_t v_pages = 0;
    std::size_t k_scales = 0;
    std::size_t v_scales = 0;
    std::size_t index_keys = 0;
    std::size_t block_tables = 0;
    std::size_t stage_positions = 0;
    std::size_t offsets_zero = 0;
    std::size_t base_positions = 0;
    std::size_t raw_records = 0;
    std::size_t rope_records = 0;
    std::size_t kv_stage = 0;
    std::int64_t raw_layer_bytes = 0;
    std::int64_t rope_layer_bytes = 0;
    std::int64_t kv_stage_layer_bytes = 0;
    int pages = 0;
};

// Validates the geometry (same ranges as qsa_tree16_acquire_scratch: layers 1..256, columns
// 1..16, batch 1..8, head_dim == 256, kv_heads 1..2, logical_pages 1..4096, table_rows_cap 1..64,
// pages_per_row 1..64, storage BFloat16 or RotatedInt4KeyInt4ValueGroup64) and fills the layout.
// Pure host code (no CUDA), shared by the acquisition path and the host tests.
[[nodiscard]] inline bool qsa_tree16_scratch_layout(
    int layers, int columns, int batch, int head_dim, int kv_heads, int logical_pages,
    int table_rows_cap, int pages_per_row, KvCacheStorage storage,
    QsaTree16ScratchLayout& out) noexcept {
    out = QsaTree16ScratchLayout{};
    if (layers < 1 || layers > 256 || columns < 1 || columns > kQsaTree16MaxColumns ||
        batch < 1 || batch > 8 || head_dim != 256 || kv_heads < 1 || kv_heads > 2 ||
        logical_pages < 1 || logical_pages > 4096 || table_rows_cap < 1 || table_rows_cap > 64 ||
        pages_per_row < 1 || pages_per_row > 64) {
        return false;
    }
    const bool rk4v4 = storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    if (storage != KvCacheStorage::BFloat16 && !rk4v4) return false;
    const auto align = [](std::size_t value) { return (value + 255u) & ~std::size_t(255u); };
    const int pages = pages_per_row * batch;
    const std::size_t kv_page_bytes =
        rk4v4 ? static_cast<std::size_t>(128) * 64u * static_cast<std::size_t>(kv_heads)
              : static_cast<std::size_t>(head_dim) * 64u * static_cast<std::size_t>(kv_heads) *
                    2u;
    const std::size_t kv_bytes = static_cast<std::size_t>(pages) * kv_page_bytes;
    const std::size_t scale_bytes =
        rk4v4 ? static_cast<std::size_t>(pages) * 64u * static_cast<std::size_t>(kv_heads) * 4u *
                    2u
              : 0u;
    const std::size_t index_bytes = static_cast<std::size_t>(pages) * 16u * 128u * 2u;
    const std::size_t table_bytes =
        static_cast<std::size_t>(table_rows_cap) * static_cast<std::size_t>(logical_pages) * 4u;
    const std::size_t positions_bytes =
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(batch) * 4u;
    const std::size_t scalar_bytes = static_cast<std::size_t>(batch) * 4u;
    const std::int64_t raw_layer = static_cast<std::int64_t>(128) * columns * batch * 2;
    const std::int64_t rope_layer = static_cast<std::int64_t>(3) * columns * batch * 4;
    const std::size_t raw_bytes =
        static_cast<std::size_t>(layers) * static_cast<std::size_t>(raw_layer);
    const std::size_t rope_bytes =
        static_cast<std::size_t>(layers) * static_cast<std::size_t>(rope_layer);
    const std::int64_t kv_stage_layer =
        rk4v4 ? static_cast<std::int64_t>(batch) * kv_heads * columns *
                    kQsaTree16Rk4v4CellBytes
              : 0;
    const std::size_t kv_stage_bytes =
        static_cast<std::size_t>(layers) * static_cast<std::size_t>(kv_stage_layer);

    std::size_t cursor = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t offset = cursor;
        cursor = align(cursor + bytes);
        return offset;
    };
    out.k_pages = take(kv_bytes);
    out.v_pages = take(kv_bytes);
    out.k_scales = take(scale_bytes);
    out.v_scales = take(scale_bytes);
    out.index_keys = take(index_bytes);
    out.block_tables = take(table_bytes);
    out.stage_positions = take(positions_bytes);
    out.offsets_zero = take(scalar_bytes);
    out.base_positions = take(scalar_bytes);
    out.raw_records = take(raw_bytes);
    out.rope_records = take(rope_bytes);
    out.kv_stage = take(kv_stage_bytes);
    out.total_bytes = std::max<std::size_t>(cursor, 256u);
    out.raw_layer_bytes = raw_layer;
    out.rope_layer_bytes = rope_layer;
    out.kv_stage_layer_bytes = kv_stage_layer;
    out.pages = pages;
    return true;
}

// Host-side frame for one verify row. Same field contract as Tree16VerifyFrame in
// execution/tree16_verify.h; duplicated here so this header has no dependency on execution/.
struct QsaTree16Frame {
    int columns = 0; // verify width (1..16)
    int T = 1;       // live nodes [0, T); [T, columns) are inert tail columns
    std::int32_t cache_positions[kQsaTree16MaxColumns] = {};
    std::int32_t rope_positions[kQsaTree16MaxColumns] = {};
    std::uint32_t visible[kQsaTree16MaxColumns] = {}; // bit c = column c is ancestor of u or u
};

enum class QsaTree16FrameError : std::uint8_t {
    None = 0,
    BadColumns,
    BadLiveNodes,
    BadBasePosition,
    CapacityExceeded,
    BadVisibleMask,
    NonTransitiveVisible,
    BadCachePosition,
    BadRopePosition,
};

[[nodiscard]] inline const char* qsa_tree16_frame_error_name(QsaTree16FrameError e) noexcept {
    switch (e) {
    case QsaTree16FrameError::None: return "ok";
    case QsaTree16FrameError::BadColumns: return "columns must be in [1,16]";
    case QsaTree16FrameError::BadLiveNodes: return "live node count T must be in [1,columns]";
    case QsaTree16FrameError::BadBasePosition: return "base_position must be non-negative";
    case QsaTree16FrameError::CapacityExceeded:
        return "base_position + T exceeds the QSA cache capacity";
    case QsaTree16FrameError::BadVisibleMask:
        return "visible[u] must be the inclusive ancestor bitmask (bit u set, ancestors < u, tree)";
    case QsaTree16FrameError::NonTransitiveVisible:
        return "visible masks are not transitive ancestor chains";
    case QsaTree16FrameError::BadCachePosition:
        return "cache_position[u] must equal base_position + popcount(visible[u]) - 1";
    case QsaTree16FrameError::BadRopePosition:
        return "rope_position[u] must equal rope_position[0] + popcount(visible[u]) - 1";
    }
    return "unknown";
}

// Validates a host tree frame against the base (anchor) position. `max_cache_tokens` > 0 also
// checks that the width physical staging cells base..base+T-1 fit in the QSA cache capacity.
[[nodiscard]] inline QsaTree16FrameError
qsa_tree16_validate_frame(const QsaTree16Frame& frame, int base_position,
                          int max_cache_tokens = 0) noexcept {
    if (frame.columns < 1 || frame.columns > kQsaTree16MaxColumns)
        return QsaTree16FrameError::BadColumns;
    if (frame.T < 1 || frame.T > frame.columns) return QsaTree16FrameError::BadLiveNodes;
    if (base_position < 0) return QsaTree16FrameError::BadBasePosition;
    if (max_cache_tokens > 0 &&
        static_cast<std::int64_t>(base_position) + frame.T > max_cache_tokens)
        return QsaTree16FrameError::CapacityExceeded;
    const std::uint32_t live =
        frame.T >= 32 ? 0xffffffffu : ((1u << static_cast<unsigned>(frame.T)) - 1u);
    for (int u = 0; u < frame.T; ++u) {
        const std::uint32_t vis = frame.visible[u];
        if (vis == 0u || (vis & ~live) != 0u || (vis & (1u << static_cast<unsigned>(u))) == 0u)
            return QsaTree16FrameError::BadVisibleMask;
        // Best-first selector order: every ancestor column is strictly smaller than u.
        if (u + 1 < 32 && (vis >> static_cast<unsigned>(u + 1)) != 0u)
            return QsaTree16FrameError::BadVisibleMask;
        const int depth = qsa_tree16_popcount(vis) - 1;
        if (frame.cache_positions[u] != base_position + depth)
            return QsaTree16FrameError::BadCachePosition;
        if (frame.rope_positions[u] != frame.rope_positions[0] + depth)
            return QsaTree16FrameError::BadRopePosition;
        if (u == 0) {
            if (vis != 1u) return QsaTree16FrameError::BadVisibleMask;
            continue;
        }
        bool found_parent = false;
        for (int a = 0; a < u; ++a) {
            if (((vis >> static_cast<unsigned>(a)) & 1u) == 0u) continue;
            if ((frame.visible[a] & vis) != frame.visible[a])
                return QsaTree16FrameError::NonTransitiveVisible;
            const int adepth = qsa_tree16_popcount(frame.visible[a]) - 1;
            if (adepth == depth - 1 && frame.visible[a] == (vis & ~(1u << static_cast<unsigned>(u))))
                found_parent = true;
        }
        if (!found_parent) return QsaTree16FrameError::BadVisibleMask;
    }
    return QsaTree16FrameError::None;
}

struct QsaTree16QueryPlan {
    int node = 0;
    int depth = 0;             // 0 = anchor/root
    int logical_position = 0;  // base_position + depth (the chain position this node would have)
    int chain_length = 0;      // depth + 1
    int chain_columns[kQsaTree16MaxColumns] = {}; // depth index -> column (root .. node)
    int candidate_blocks = 0;  // floor((logical_position + 1) / 4): indexer candidate blocks
    int tail_first_logical = 0; // 4 * candidate_blocks
    int tail_logical_tokens = 0; // logical_position + 1 - tail_first_logical
    int staging_cell = -1;     // base_position + node (physical scratch cell of this node)
    std::uint32_t visible_mask = 0; // inclusive ancestor columns | node
};

struct QsaTree16Plan {
    int base_position = 0;
    int columns = 0;
    int T = 0;
    QsaTree16QueryPlan node[kQsaTree16MaxColumns] = {};
};

// True when every live node's logical position lies within the dense-equivalent visible limit.
// The gating layer must keep QSA models on the chain verifier for rounds whose frontier + live T
// exceeds this limit (qsa_mix enforces the same condition and throws otherwise).
[[nodiscard]] inline bool
qsa_tree16_plan_within_dense_subset(const QsaTree16Plan& plan, int selection_blocks) noexcept {
    const int limit = qsa_tree16_dense_subset_visible_limit(selection_blocks);
    if (limit <= 0) return false;
    for (int u = 0; u < plan.T; ++u) {
        if (plan.node[u].logical_position < 0) return false;
        if (plan.node[u].logical_position + 1 > limit) return false;
    }
    return true;
}

// Builds the per-node chain/staging plan. Returns false (and leaves `out` empty) when the frame
// fails validation. `max_cache_tokens` is forwarded to qsa_tree16_validate_frame.
[[nodiscard]] inline bool qsa_tree16_build_plan(const QsaTree16Frame& frame, int base_position,
                                                QsaTree16Plan& out,
                                                int max_cache_tokens = 0) noexcept {
    out = QsaTree16Plan{};
    const QsaTree16FrameError err =
        qsa_tree16_validate_frame(frame, base_position, max_cache_tokens);
    if (err != QsaTree16FrameError::None) return false;
    out.base_position = base_position;
    out.columns = frame.columns;
    out.T = frame.T;
    for (int u = 0; u < frame.T; ++u) {
        QsaTree16QueryPlan& qp = out.node[u];
        qp.node = u;
        qp.visible_mask = frame.visible[u];
        qp.depth = qsa_tree16_popcount(qp.visible_mask) - 1;
        qp.chain_length = qp.depth + 1;
        qp.logical_position = base_position + qp.depth;
        qp.candidate_blocks = (qp.logical_position + 1) / 4;
        qp.tail_first_logical = 4 * qp.candidate_blocks;
        qp.tail_logical_tokens = qp.logical_position + 1 - qp.tail_first_logical;
        qp.staging_cell = base_position + u;
        for (int a = 0; a < frame.T; ++a) {
            if (((qp.visible_mask >> static_cast<unsigned>(a)) & 1u) == 0u) continue;
            const int adepth = qsa_tree16_popcount(frame.visible[a]) - 1;
            if (adepth >= 0 && adepth < qp.chain_length) qp.chain_columns[adepth] = a;
        }
    }
    return true;
}

// Physical cell of logical token `logical_token` for `node`: committed token id (< base) or a
// tree staging cell (base + ancestor column). Returns -1 when the token is outside the node's
// visible chain prefix [0, logical_position].
[[nodiscard]] inline int qsa_tree16_physical_cell(const QsaTree16Plan& plan, int node,
                                                   int logical_token) noexcept {
    if (node < 0 || node >= plan.T) return -1;
    const QsaTree16QueryPlan& qp = plan.node[node];
    if (logical_token < 0 || logical_token > qp.logical_position) return -1;
    if (logical_token < plan.base_position) return logical_token;
    const int k = logical_token - plan.base_position;
    if (k < 0 || k >= qp.chain_length) return -1;
    return plan.base_position + qp.chain_columns[k];
}

// Result of remapping a chain/logical indexer selection onto the tree staging layout.
struct QsaTree16SelectionPlan {
    // Whole committed 4-token blocks [4g, 4g+3] entirely below base_position (block ids in
    // [0, base_position/4)).
    std::vector<int> committed_block_ids;
    // Individual committed tokens < base_position (from straddling blocks and the tail).
    std::vector<int> committed_token_ids;
    // Tree staging cells (base_position + column) the node attends: ancestor cells from the
    // selected logical blocks, the tail, and every inclusive ancestor (appended).
    std::vector<int> staging_cells;
    int logical_tail_first = 0;
    int logical_tail_tokens = 0;
};

// Remaps `logical_block_ids[0..count)` (selected logical 4-token blocks among the node's
// candidate blocks floor((logical_position+1)/4), the qsa_indexer output for a chain step) to the
// physical cells of `node` under the tree staging layout. Out-of-range/duplicate ids are ignored.
// Whole blocks below base stay committed blocks; blocks that straddle base (or lie in the tree
// region) contribute individual committed tokens / ancestor staging cells; the incomplete
// logical tail [4*C, logical_position] is always included (qsa_sparse_gqa semantics) and mapped
// the same way; finally every inclusive ancestor staging cell is appended so the node always
// attends its full chain. Vectors are sorted and deduplicated.
[[nodiscard]] inline QsaTree16SelectionPlan
qsa_tree16_remap_selection(const QsaTree16Plan& plan, int node, const int* logical_block_ids,
                           int count) {
    QsaTree16SelectionPlan out;
    if (node < 0 || node >= plan.T) return out;
    const QsaTree16QueryPlan& qp = plan.node[node];
    const int base = plan.base_position;
    out.logical_tail_first = qp.tail_first_logical;
    out.logical_tail_tokens = qp.tail_logical_tokens;
    if (logical_block_ids != nullptr && count > 0) {
        for (int i = 0; i < count; ++i) {
            const int g = logical_block_ids[i];
            if (g < 0 || g >= qp.candidate_blocks) continue;
            const int first = 4 * g;
            if (first + 3 < base) {
                out.committed_block_ids.push_back(g);
                continue;
            }
            for (int j = first; j <= first + 3; ++j) {
                if (j < base) {
                    out.committed_token_ids.push_back(j);
                } else {
                    const int k = j - base;
                    if (k >= 0 && k < qp.chain_length)
                        out.staging_cells.push_back(base + qp.chain_columns[k]);
                }
            }
        }
    }
    for (int j = qp.tail_first_logical; j <= qp.logical_position; ++j) {
        if (j < base) {
            out.committed_token_ids.push_back(j);
        } else {
            const int k = j - base;
            if (k >= 0 && k < qp.chain_length)
                out.staging_cells.push_back(base + qp.chain_columns[k]);
        }
    }
    // qsa_tree_append_ancestors: every inclusive ancestor column (including the node) is attended.
    for (int a = 0; a < plan.T; ++a) {
        if (((qp.visible_mask >> static_cast<unsigned>(a)) & 1u) != 0u)
            out.staging_cells.push_back(base + a);
    }
    const auto normalize = [](std::vector<int>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    normalize(out.committed_block_ids);
    normalize(out.committed_token_ids);
    normalize(out.staging_cells);
    return out;
}

// Canonical ordered physical cells for a selection: committed tokens ascending (whole blocks in
// block order, then individual tokens), then staging cells ascending (which is the root..node
// chain order because best-first order keeps ancestor columns increasing).
[[nodiscard]] inline std::vector<int> qsa_tree16_selection_cells(
    const QsaTree16SelectionPlan& selection) {
    std::vector<int> committed;
    committed.reserve(4 * selection.committed_block_ids.size() +
                      selection.committed_token_ids.size());
    for (const int g : selection.committed_block_ids) {
        for (int j = 0; j < 4; ++j) committed.push_back(4 * g + j);
    }
    for (const int t : selection.committed_token_ids) committed.push_back(t);
    std::sort(committed.begin(), committed.end());
    committed.erase(std::unique(committed.begin(), committed.end()), committed.end());
    std::vector<int> staging = selection.staging_cells;
    std::sort(staging.begin(), staging.end());
    staging.erase(std::unique(staging.begin(), staging.end()), staging.end());
    committed.insert(committed.end(), staging.begin(), staging.end());
    return committed;
}

// Dense visible cell list for `node`: every committed token [0, base) then its ancestor staging
// cells in root..node chain order (ascending cells).
[[nodiscard]] inline std::vector<int> qsa_tree16_dense_cells(const QsaTree16Plan& plan, int node,
                                                             int committed_tokens = -1) {
    std::vector<int> cells;
    if (node < 0 || node >= plan.T) return cells;
    const QsaTree16QueryPlan& qp = plan.node[node];
    const int base = plan.base_position;
    int committed = committed_tokens < 0 ? base : committed_tokens;
    if (committed > base) committed = base;
    cells.reserve(static_cast<std::size_t>(committed) +
                  static_cast<std::size_t>(qp.chain_length));
    for (int t = 0; t < committed; ++t) cells.push_back(t);
    for (int k = 0; k < qp.chain_length; ++k) cells.push_back(base + qp.chain_columns[k]);
    return cells;
}

// Host FP32 reference attention for one tree node (not the device BF16 path).
// Layouts (contiguous, head-major):
//   query / gate / out : [q_heads][head_dim]
//   committed_k/v      : [base_position][kv_heads][head_dim]  (token id = cell < base_position)
//   staging_k/v        : [columns][kv_heads][head_dim]        (column = cell - base_position)
// score_scale <= 0 selects 1/sqrt(head_dim). `gate` may be null (no output gate).
struct QsaTree16ReferenceInputs {
    const QsaTree16Plan* plan = nullptr;
    int node = 0;
    const float* query = nullptr;
    const float* gate = nullptr;
    const float* committed_k = nullptr;
    const float* committed_v = nullptr;
    const float* staging_k = nullptr;
    const float* staging_v = nullptr;
    int head_dim = 0;
    int q_heads = 0;
    int kv_heads = 0;
    float score_scale = 0.0f;
};

[[nodiscard]] inline bool qsa_tree16_reference_attention_cells(
    const QsaTree16ReferenceInputs& in, const std::vector<int>& cells, std::vector<float>& out) {
    if (in.plan == nullptr || in.node < 0 || in.node >= in.plan->T || in.query == nullptr ||
        in.head_dim <= 0 || in.q_heads <= 0 || in.kv_heads <= 0 ||
        in.q_heads % in.kv_heads != 0)
        return false;
    out.assign(static_cast<std::size_t>(in.q_heads) * static_cast<std::size_t>(in.head_dim), 0.0f);
    const int base = in.plan->base_position;
    if (cells.empty()) return true;
    if (base > 0 && (in.committed_k == nullptr || in.committed_v == nullptr)) return false;
    if ((in.staging_k == nullptr || in.staging_v == nullptr) && !cells.empty()) {
        bool needs_staging = false;
        for (const int cell : cells)
            if (cell >= base) needs_staging = true;
        if (needs_staging) return false;
    }
    const float scale = in.score_scale > 0.0f
                            ? in.score_scale
                            : 1.0f / std::sqrt(static_cast<float>(in.head_dim));
    const int group = in.q_heads / in.kv_heads;
    const std::size_t hd = static_cast<std::size_t>(in.head_dim);
    const std::size_t kvh_stride = static_cast<std::size_t>(in.kv_heads) * hd;
    std::vector<float> scores(cells.size());
    for (int h = 0; h < in.q_heads; ++h) {
        const int kvh = h / group;
        const float* q = in.query + static_cast<std::size_t>(h) * hd;
        for (std::size_t ci = 0; ci < cells.size(); ++ci) {
            const int cell = cells[ci];
            const float* k = nullptr;
            if (cell < base) {
                k = in.committed_k + static_cast<std::size_t>(cell) * kvh_stride +
                    static_cast<std::size_t>(kvh) * hd;
            } else {
                const int column = cell - base;
                if (column < 0 || column >= in.plan->columns) return false;
                k = in.staging_k + static_cast<std::size_t>(column) * kvh_stride +
                    static_cast<std::size_t>(kvh) * hd;
            }
            float dot = 0.0f;
            for (std::size_t d = 0; d < hd; ++d) dot += q[d] * k[d];
            scores[ci] = dot * scale;
        }
        float max_score = scores[0];
        for (const float s : scores) max_score = std::max(max_score, s);
        float sum = 0.0f;
        for (std::size_t ci = 0; ci < cells.size(); ++ci) {
            scores[ci] = std::exp(scores[ci] - max_score);
            sum += scores[ci];
        }
        float* o = out.data() + static_cast<std::size_t>(h) * hd;
        if (sum <= 0.0f) continue;
        const float inv = 1.0f / sum;
        for (std::size_t ci = 0; ci < cells.size(); ++ci) {
            const int cell = cells[ci];
            const float* v = nullptr;
            if (cell < base) {
                v = in.committed_v + static_cast<std::size_t>(cell) * kvh_stride +
                    static_cast<std::size_t>(kvh) * hd;
            } else {
                const int column = cell - base;
                v = in.staging_v + static_cast<std::size_t>(column) * kvh_stride +
                    static_cast<std::size_t>(kvh) * hd;
            }
            const float w = scores[ci] * inv;
            for (std::size_t d = 0; d < hd; ++d) o[d] += w * v[d];
        }
        if (in.gate != nullptr) {
            const float* g = in.gate + static_cast<std::size_t>(h) * hd;
            for (std::size_t d = 0; d < hd; ++d) {
                const float x = g[d];
                const float sig = x >= 0.0f ? 1.0f / (1.0f + std::exp(-x))
                                            : std::exp(x) / (1.0f + std::exp(x));
                o[d] *= sig;
            }
        }
    }
    return true;
}

// Dense reference over [0, base) + the node's full ancestor chain.
[[nodiscard]] inline bool qsa_tree16_reference_attention_dense(
    const QsaTree16ReferenceInputs& in, std::vector<float>& out) {
    if (in.plan == nullptr || in.node < 0 || in.node >= in.plan->T) return false;
    return qsa_tree16_reference_attention_cells(in, qsa_tree16_dense_cells(*in.plan, in.node),
                                                out);
}

// Sparse reference over the remapped selection cells (committed selected blocks + committed
// tokens + ancestor staging cells, in canonical order).
[[nodiscard]] inline bool qsa_tree16_reference_attention_sparse(
    const QsaTree16ReferenceInputs& in, const QsaTree16SelectionPlan& selection,
    std::vector<float>& out) {
    return qsa_tree16_reference_attention_cells(in, qsa_tree16_selection_cells(selection), out);
}

// Chain reference: a plain chain with `chain_tokens` tokens after the committed prefix, physical
// cells base..base+chain_tokens-1 in order. Equivalent to a single-path tree's dense reference.
[[nodiscard]] inline bool qsa_tree16_reference_attention_chain(
    const QsaTree16ReferenceInputs& in, int chain_tokens, std::vector<float>& out) {
    if (in.plan == nullptr || chain_tokens < 1 || chain_tokens > kQsaTree16MaxColumns) return false;
    std::vector<int> cells;
    const int base = in.plan->base_position;
    cells.reserve(static_cast<std::size_t>(base) + static_cast<std::size_t>(chain_tokens));
    for (int t = 0; t < base; ++t) cells.push_back(t);
    for (int k = 0; k < chain_tokens; ++k) cells.push_back(base + k);
    return qsa_tree16_reference_attention_cells(in, cells, out);
}

// Accept commit plan: accepted path columns (root .. leaf, `accepted_tokens` nodes) -> in-place
// copy of physical staging cells base+path[k] onto committed positions base+k. Rejected columns
// are absent. Best-first order guarantees path[k] >= k, so ascending apply is safe in place.
struct QsaTree16CommitPlan {
    int base_position = 0;
    int accepted_tokens = 0;
    int path_columns[kQsaTree16MaxColumns] = {};
    int source_cells[kQsaTree16MaxColumns] = {};
    int destination_cells[kQsaTree16MaxColumns] = {};
    std::uint32_t accepted_path_mask = 0;
};

[[nodiscard]] inline bool qsa_tree16_build_commit_plan(const QsaTree16Plan& plan,
                                                       const int* path_columns,
                                                       int accepted_tokens,
                                                       QsaTree16CommitPlan& out) noexcept {
    out = QsaTree16CommitPlan{};
    out.base_position = plan.base_position;
    out.accepted_tokens = accepted_tokens;
    if (accepted_tokens < 1 || accepted_tokens > plan.T || path_columns == nullptr) {
        out.accepted_tokens = 0;
        return accepted_tokens == 0;
    }
    for (int k = 0; k < accepted_tokens; ++k) {
        const int col = path_columns[k];
        if (col < 0 || col >= plan.T) return false;
        const QsaTree16QueryPlan& qp = plan.node[col];
        if (qp.depth != k) return false;
        if ((out.accepted_path_mask >> static_cast<unsigned>(col)) & 1u) return false;
        if (k == 0) {
            if (col != 0) return false; // accepted path starts at the anchor root
        } else if (qp.chain_columns[k - 1] != path_columns[k - 1]) {
            return false; // each node's parent must be the previously accepted node
        }
        if (col < k) return false; // in-place safety (path[k] >= k)
        out.path_columns[k] = col;
        out.source_cells[k] = plan.base_position + col;
        out.destination_cells[k] = plan.base_position + k;
        out.accepted_path_mask |= 1u << static_cast<unsigned>(col);
    }
    return true;
}

// Host emulation of the accepted-path KV/index/tail compaction on a flat cell buffer
// ([cells][cell_bytes]). Only destination cells base..base+accepted-1 are written; rejected
// columns' bytes outside the accepted destination range are untouched.
[[nodiscard]] inline bool qsa_tree16_apply_commit(const QsaTree16CommitPlan& plan,
                                                  std::uint8_t* cells,
                                                  std::size_t cell_bytes) noexcept {
    if (plan.accepted_tokens < 0) return false;
    if (plan.accepted_tokens == 0) return true;
    if (cells == nullptr || cell_bytes == 0) return false;
    for (int k = 0; k < plan.accepted_tokens; ++k) {
        const std::size_t src = static_cast<std::size_t>(plan.source_cells[k]) * cell_bytes;
        const std::size_t dst = static_cast<std::size_t>(plan.destination_cells[k]) * cell_bytes;
        if (src != dst) std::memmove(cells + dst, cells + src, cell_bytes);
    }
    return true;
}

} // namespace ninfer::ops::detail::qsa
