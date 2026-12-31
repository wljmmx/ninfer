#pragma once

// task-55: device support for the Tree-16 QSA tree-aware verify dense-equivalent BF16
// non-streamed paged subset.
//
// Scope of the device subset (qsa_tree16_device_ready == true):
//   * storage: BF16 non-streamed 64-token paged QSA main KV (K BF16 / V FP16) + BF16 index leaf
//     plane. rk4v4 / streamed host-tier QSA stays on the chain verifier (gated by the caller).
//   * dense-equivalent: all complete 4-token blocks are selected by the QSA indexer, i.e. for
//     every row base_position + live_T <= 4 * selection_blocks (selection_blocks=512 -> 2048
//     visible tokens). In that regime the QSA sparse attention over "all blocks + tail" equals
//     the dense masked tree attention (committed prefix [0, base) + visible ancestor columns).
//     Longer prefixes must stay on the chain verifier (qsa_mix throws if a tree binding arrives
//     outside the subset).
//   * eager-only (the caller gates !capturing).
//
// The ops here provide:
//   1. a lazily allocated VRAM scratch (per pass) holding a small BF16 paged KV cache + index
//      key pages for the staging prepare, staging positions/base positions/zero offsets, and
//      per-layer raw index-key records + RoPE coordinates retained from verify until accept;
//   2. qsa_tree16_gather_kv_columns: copy the prepared K/V columns written by ops::qsa_prepare
//      into the per-lane column layout used by the dense tree attention/commit kernels;
//   3. qsa_tree16_commit_index_tail: after accept, write only the accepted path's completed
//      index-leaf blocks and the raw tail state (qsa_tail_extract equivalent) from the staged
//      raw records into the persistent QSA index plane/tail state.
//
// The KV commit uses the existing dense-tree path: draft.cpp's per-layer
// df2_tree16_commit_kv_bf16 loop copies the gathered K/V columns (tr.kv_k / tr.kv_v) into the
// persistent BF16 paged cache; this subset's KV columns are produced in exactly that layout.

#include "ninfer/ops/qsa.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace ninfer::ops::detail::qsa {

// Raw scratch view returned by qsa_tree16_acquire_scratch. All pointers are device memory owned
// by the process-global QSA tree scratch (reused across rounds; reallocated only on geometry
// change). The scratch is intentionally QSA-owned: no change to Tree16AttentionBinding or the
// PackDrafter scratch plan is required (VRAM footprint: ~4-8 MiB for 40 layers / 8 lanes).
struct QsaTree16ScratchView {
    void* k_pages = nullptr;      // [2*batch pages][kv_heads][64][head_dim] BF16 staging K
    void* v_pages = nullptr;      // [2*batch pages][kv_heads][64][head_dim] FP16 staging V
    void* index_keys = nullptr;   // [2*batch pages][16][128] BF16 staging index leaves
    std::int32_t* block_tables = nullptr;  // [table_rows_cap][logical_pages] I32
    std::int32_t* stage_positions = nullptr; // [columns][batch] I32 (base + column)
    std::int32_t* offsets_zero = nullptr;    // [batch] I32 zeroed record offsets
    std::int32_t* base_positions = nullptr;  // [batch] I32 anchor/base position per row
    std::uint8_t* raw_records = nullptr;     // [layers][128][columns][batch] BF16 raw index keys
    std::uint8_t* rope_records = nullptr;    // [layers][3][columns][batch] I32 RoPE coordinates
    std::int64_t raw_layer_bytes = 0;
    std::int64_t rope_layer_bytes = 0;
    int pages = 0;            // 2*batch physical staging pages
    int logical_pages = 0;    // logical page capacity covering base..base+columns-1
    int table_rows_cap = 0;
    int layers = 0;
    int columns = 0;
    int batch = 0;
    int head_dim = 0;
    int kv_heads = 0;
};

// Acquires (or reuses) the QSA tree scratch for the given geometry. Returns a view with null
// pointers and a reason in `error` on failure. Geometry validation: columns 1..16, batch 1..8,
// head_dim == 256, kv_heads 1..2, layers 1..256, logical_pages 1..4096, table_rows_cap 1..64.
[[nodiscard]] QsaTree16ScratchView qsa_tree16_acquire_scratch(int layers, int columns, int batch,
                                                             int head_dim, int kv_heads,
                                                             int logical_pages,
                                                             int table_rows_cap,
                                                             std::string* error = nullptr);

// Records the per-layer prepare parameters needed later by the index-leaf commit kernel (the
// index-key norm weight pointer must stay valid across the round; it points into model weights).
[[nodiscard]] bool qsa_tree16_record_layer_meta(int layer, const void* index_key_norm,
                                                float rms_epsilon, float rope_theta,
                                                bool norm_unit_offset) noexcept;

// Copies the prepared staged K/V columns of `layer` from the scratch paged cache into the dense
// tree per-lane column scratch (kv_k/kv_v + layer * kv_layer_stride_bytes):
//   layout [head_dim, kv_heads, columns, batch]; K BF16, V FP16 (byte-copied 16-bit elements).
struct QsaTree16GatherArgs {
    const void* k_pages = nullptr; // scratch k_pages
    const void* v_pages = nullptr; // scratch v_pages
    void* k_out[8] = {};           // per-row device pointer for this layer's column scratch
    void* v_out[8] = {};
    int base[8] = {};              // host base position per row (scratch physical page mapping)
    int columns = 0;
    int batch = 0;
    int head_dim = 0;
    int kv_heads = 0;
};
void qsa_tree16_gather_kv_columns(const QsaTree16GatherArgs& args, cudaStream_t stream);

// Accept-path index-leaf + raw-tail commit (dense-subset, BF16 non-streamed paged, eager only).
// Reads the staged raw index-key records / RoPE coordinates / base positions / per-layer prepare
// metadata from the QSA tree scratch for `layer`; writes:
//   * index leaf keys for every 4-token block completed by the accepted path tokens (positions
//     base..base+licensed_count-1), pooling accepted-path records (and the persistent tail state
//     for a block straddling base) with the same RMSNorm+RoPE rule as qsa_prepare;
//   * the persistent raw tail state (raw_keys last <=3 records + first_rope), matching
//     qsa_tail_extract over the accepted path.
// Only the accepted path is committed. KV is committed by the caller's existing
// df2_tree16_commit_kv_bf16 loop (do not double-commit here). Coarse index planes do not exist
// in the non-streamed NINFER_QSA_INDEX_COARSE profile and are not written.
struct QsaTree16CommitIndexTailArgs {
    int layer = 0;                               // global layer index used at verify (fidx)
    const std::int32_t* path = nullptr;          // device [batch][columns] row-major accepted path
    const std::int32_t* licensed_counts = nullptr; // device [batch] (accepted drafts + 1 anchor)
    const std::int32_t* table_rows = nullptr;    // device [batch] KV table row per row
    QsaIndexCacheView index = {};                // persistent layer index keys + block_tables
    QsaTailStateView before = {};                // persistent tail state (read at source slots)
    QsaTailStateView after = {};                 // persistent tail state (write at destination slots)
};
// Returns false (without launching) when the scratch has no staged records for args.layer or the
// arguments are inconsistent; otherwise launches the commit kernels on `stream`.
[[nodiscard]] bool qsa_tree16_commit_index_tail(const QsaTree16CommitIndexTailArgs& args,
                                                cudaStream_t stream);

} // namespace ninfer::ops::detail::qsa
