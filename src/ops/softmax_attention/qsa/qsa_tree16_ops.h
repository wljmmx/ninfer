#pragma once

// task-55 / task-64 / task-66: device support for the Tree-16 QSA tree-aware verify
// dense-equivalent subset (non-streamed paged and streamed shadow authority; BF16 and rk4v4).
//
// Scope of the device subset (qsa_tree16_device_ready == true):
//   * storage: 64-token paged/shadow QSA main KV with storage BFloat16 (K BF16 / V FP16) or
//     RotatedInt4KeyInt4ValueGroup64 (rk4v4: rotated int4 K + int4 V, G64 FP16 scales, index
//     leaves stay BF16) + the BF16 index leaf plane. Non-streamed and streamed (host-tier /
//     host-pool / device-resident) are supported when the caller gates on
//     qsa_tree16_streamed_device_ready for streamed rounds; all other storages stay chain.
//   * dense-equivalent: all complete 4-token blocks are selected by the QSA indexer, i.e. for
//     every row base_position + live_T <= 4 * selection_blocks (selection_blocks=512 -> 2048
//     visible tokens). In that regime the QSA sparse attention over "all blocks + tail" equals
//     the dense masked tree attention (committed prefix [0, base) + visible ancestor columns).
//     Longer prefixes must stay on the chain verifier (qsa_mix throws if a tree binding arrives
//     outside the subset).
//   * eager-only (the caller gates !capturing).
//
// The ops here provide:
//   1. a lazily allocated VRAM scratch (per pass) holding a small paged KV cache (BF16 K/FP16 V,
//      or rk4v4 int4 data + FP16 G64 scales) + index key pages for the staging prepare, staging
//      positions/base positions/zero offsets, per-layer raw index-key records + RoPE coordinates
//      retained from verify until accept, and (rk4v4 only) a per-layer staged quantized-column
//      region [layers][batch][kv_heads][columns] x 272 bytes for the accept commit;
//   2. qsa_tree16_gather_kv_columns: copy/decode the prepared K/V columns written by
//      ops::qsa_prepare into the per-row column layout [D, kv_heads, columns] used by the dense
//      tree attention/commit kernels (BF16 K / FP16 V; rk4v4 gather decodes to BF16 rotated K /
//      FP16 V and also copies the quantized 272-byte cell into the per-layer stage);
//   3. qsa_tree16_commit_index_tail: after accept, write only the accepted path's completed
//      index-leaf blocks and the raw tail state (qsa_tail_extract equivalent) from the staged
//      raw records into the persistent QSA index plane/tail state (same for both storages:
//      index leaves are BF16);
//   4. qsa_tree16_attention_masked_rk4v4: rk4v4 masked dense tree GQA over the persistent rk4v4
//      prefix + gathered columns;
//   5. qsa_tree16_commit_kv: accept-path KV commit (rk4v4 staged cells -> persistent pages; BF16
//      gathered columns -> persistent pages). draft.cpp's per-layer BF16 dense commit
//      (df2_tree16_commit_kv_bf16) remains valid for BF16; rk4v4 layers use qsa_tree16_commit_kv.

#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/qsa_tree16.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace ninfer::ops::detail::qsa {

// Raw scratch view returned by qsa_tree16_acquire_scratch. All pointers are device memory owned
// by the process-global QSA tree scratch (reused across rounds). task-89: the holder reserves the
// capacity of the maximum width (16 columns) for the held storage/head geometry, so a per-round
// change of the active verify width W = columns (Tree-16 verify rectangle trim, W = T <= k+1,
// batch == 1) reuses the same allocation and only recomputes the view offsets and
// holder.view.columns = W; it reallocates only when the capacity would grow or the storage,
// head_dim or kv_heads change. The scratch is intentionally QSA-owned: no change to
// Tree16AttentionBinding or the PackDrafter scratch plan is required. Non-streamed: 2 pages/row
// (~4.6 MiB rk4v4 / ~3.4 MiB BF16 for 8 lanes / 40 layers / 16 cols). Streamed shadow (task-66):
// pages_per_row = logical_pages covering [0, base+columns) (~9 MiB rk4v4 / ~33.5 MiB BF16 worst
// case at the 2048-token limit).
struct QsaTree16ScratchView {
    void* k_pages = nullptr;      // [pages][kv_heads][64][head_dim] BF16 staging K
    void* v_pages = nullptr;      // [pages][kv_heads][64][head_dim] FP16 staging V
    // rk4v4 only: [pages][kv_heads][64][4] FP16 group scales for K and V (null for BF16).
    void* k_scales = nullptr;
    void* v_scales = nullptr;
    void* index_keys = nullptr;   // [pages][16][128] BF16 staging index leaves
    std::int32_t* block_tables = nullptr;  // [table_rows_cap][logical_pages] I32
    std::int32_t* stage_positions = nullptr; // [columns][batch] I32 (base + column)
    std::int32_t* offsets_zero = nullptr;    // [batch] I32 zeroed record offsets
    std::int32_t* base_positions = nullptr;  // [batch] I32 anchor/base position per row
    std::uint8_t* raw_records = nullptr;     // [layers][128][columns][batch] BF16 raw index keys
    std::uint8_t* rope_records = nullptr;    // [layers][3][columns][batch] I32 RoPE coordinates
    // task-64 rk4v4 only: per-layer staged quantized KV columns for the accept commit,
    // [layers][batch][kv_heads][columns] x 272 bytes (K data 128, K scale 8, V data 128, V scale 8).
    std::uint8_t* kv_stage = nullptr;
    std::int64_t kv_stage_layer_bytes = 0;
    std::int64_t raw_layer_bytes = 0;
    std::int64_t rope_layer_bytes = 0;
    int pages = 0;            // pages_per_row*batch physical staging pages
    int pages_per_row = 2;    // non-streamed: 2 (pages covering base..base+columns-1)
    int logical_pages = 0;    // logical block-table page capacity
    int table_rows_cap = 0;
    int layers = 0;
    int columns = 0;
    int batch = 0;
    int head_dim = 0;
    int kv_heads = 0;
    KvCacheStorage storage = KvCacheStorage::BFloat16;
};

// Acquires (or reuses) the QSA tree scratch for the given geometry. Returns a view with null
// pointers and a reason in `error` on failure. Geometry validation: columns 1..16, batch 1..8,
// head_dim == 256, kv_heads 1..2, layers 1..256, logical_pages 1..4096, table_rows_cap 1..64,
// pages_per_row 1..64, storage BFloat16 or RotatedInt4KeyInt4ValueGroup64. `columns` is the
// active verify width W (under the trim W = T < k+1); the view's `columns` and
// qsa_tree16_stream_info().columns always reflect the width of the most recent acquisition, so
// the streamed accept commit helper's args.columns == info.columns check follows the active W.
[[nodiscard]] QsaTree16ScratchView qsa_tree16_acquire_scratch(int layers, int columns, int batch,
                                                             int head_dim, int kv_heads,
                                                             int logical_pages,
                                                             int table_rows_cap,
                                                             int pages_per_row,
                                                             KvCacheStorage storage,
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
    const void* k_scales = nullptr; // scratch rk4v4 K scales (null for BF16)
    const void* v_scales = nullptr; // scratch rk4v4 V scales (null for BF16)
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    // rk4v4 only: per-layer staged quantized column destination (scratch.kv_stage + layer*stride);
    // null for BF16.
    void* kv_stage = nullptr;
    void* k_out[8] = {};           // per-row device pointer for this layer's column scratch
    void* v_out[8] = {};
    int base[8] = {};              // host base position per row (scratch physical page mapping)
    // task-66 shadow mapping: physical page of row b/logical page lp is
    // b*pages_per_row + (lp - first_page[b]). Non-streamed: pages_per_row=2,
    // first_page[b]=base[b]>>6 (2 pages/row). Streamed shadow: pages_per_row=logical_pages,
    // first_page[b]=0 (all prefix + staged pages shadowed).
    int pages_per_row = 2;
    int first_page[8] = {};
    int columns = 0;
    int batch = 0;
    int head_dim = 0;
    int kv_heads = 0;
};
void qsa_tree16_gather_kv_columns(const QsaTree16GatherArgs& args, cudaStream_t stream);

// rk4v4 masked dense tree GQA (BF16 non-streamed subset keeps using
// strata::kernels::df2_tree16_attention_masked_bf16):
//   * persistent committed prefix [0, base): rk4v4 paged main cache (`k_pages`/`v_pages` U8
//     packed int4 + FP16 G64 scales). K is read in the rotated domain and the query is rotated
//     once per warp with normalized_hadamard_d256_inplace (matching the QSA sparse rk4v4 kernel:
//     score = dot(rot(q), rot(k)) * scale); V is decoded in the original frame.
//   * tree columns: gathered column scratch K BF16 (rotated domain) / V FP16 (original frame),
//     masked by visible[u] & live mask, plus the committed prefix.
// One launch per (row, layer); batch=1 pointer layout matches the dense masked kernel output
// [head_dim, query_heads, columns, 1]. Output gate is applied by the caller (sigmoid_mul).
struct QsaTree16Rk4v4AttentionArgs {
    const void* query = nullptr;             // BF16 [256, Hq, columns, 1] for this row
    const void* k_columns = nullptr;         // BF16 rotated K column scratch [256,Hkv,columns,1]
    const void* v_columns = nullptr;         // FP16 V column scratch [256,Hkv,columns,1]
    const std::int32_t* cache_positions = nullptr; // row [columns]
    const std::uint32_t* visible = nullptr;        // row [columns]
    const std::int32_t* valid_nodes = nullptr;     // row [1]
    const void* k_pages = nullptr;           // persistent rk4v4 K data U8 [128,64,Hkv,pages]
    const void* v_pages = nullptr;           // persistent rk4v4 V data U8 [128,64,Hkv,pages]
    const void* k_scale_pages = nullptr;     // persistent FP16 scales [4,64,Hkv,pages]
    const void* v_scale_pages = nullptr;
    std::int64_t k_token_stride = 0;         // bytes, from Tensor nb[1..3]
    std::int64_t k_head_stride = 0;
    std::int64_t k_page_stride = 0;
    std::int64_t v_token_stride = 0;
    std::int64_t v_head_stride = 0;
    std::int64_t v_page_stride = 0;
    std::int64_t ks_token_stride = 0;
    std::int64_t ks_head_stride = 0;
    std::int64_t ks_page_stride = 0;
    std::int64_t vs_token_stride = 0;
    std::int64_t vs_head_stride = 0;
    std::int64_t vs_page_stride = 0;
    const std::int32_t* block_tables = nullptr; // [logical_pages, table_rows] I32
    const std::int32_t* table_row = nullptr;    // device pointer to this row's table-row id
    int columns = 0;
    int kv_heads = 0;
    int query_heads = 0;
    int logical_pages = 0;
    float scale = 0.0f;
    void* out = nullptr;                     // BF16 [256, Hq, columns, 1] for this row
};
void qsa_tree16_attention_masked_rk4v4(const QsaTree16Rk4v4AttentionArgs& args,
                                       cudaStream_t stream);

// Accept-path KV commit: accepted path columns base+path[k] -> base+k for k in [0, licensed_count).
//   * BFloat16: copies the gathered per-row BF16 K / FP16 V column scratch (kv_k_rows/kv_v_rows +
//     layer*kv_layer_stride_bytes, the same dense-tree column layout used by the verify attention).
//   * RotatedInt4KeyInt4ValueGroup64: copies the per-layer staged quantized rk4v4 K/V data+scales
//     (from QSA scratch kv_stage, filled by the rk4v4 gather) into the persistent rk4v4 paged
//     cache, so the committed bytes equal what ops::qsa_prepare wrote for a chain pass.
// Only the accepted path is written; rejected cells and the committed prefix are untouched.
// Index leaves/tail are committed separately by qsa_tree16_commit_index_tail (index leaves are
// BF16 for both storages).
struct QsaTree16CommitKvArgs {
    int layer = 0;                               // compact attention ordinal used at verify
    const std::int32_t* path = nullptr;          // device [batch][columns] row-major
    const std::int32_t* licensed_counts = nullptr; // device [batch] (a + 1)
    const std::int32_t* table_rows = nullptr;    // device [batch] KV table row per row
    PagedKVBatchLayerView cache = {};            // persistent layer paged cache view
    // BFloat16 only (ignored for rk4v4): per-row column scratch pointers (rows[b].kv_k/kv_v from
    // the verify tree binding) and the per-layer byte stride.
    void* const* kv_k_rows = nullptr;
    void* const* kv_v_rows = nullptr;
    std::size_t kv_layer_stride_bytes = 0;
};
[[nodiscard]] bool qsa_tree16_commit_kv(const QsaTree16CommitKvArgs& args, cudaStream_t stream);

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

// ---------------------------------------------------------------------------------------------
// task-66 streamed QSA tree support (shadow verify + stream accept commit).
// ---------------------------------------------------------------------------------------------

// Shadow prefix copy: copy persistent prefix tokens [0, base) of one table row chunk from the
// stream authority into the QSA shadow paged cache (QSA-owned scratch built by qsa_layer).
// stream_block_base addresses slot 0 of the authority view:
//   * tiered host tier: host_tier->window_device_base() + stream_slot_table=device_slot_table()
//   * non-tiered host pool: host->device_view(), slot table null (direct global block index)
//   * device-resident: state->slots(), slot table null (identity block index)
// Emits tokens [4*first_block, min(base, 4*(first_block+block_count))) of table row `table_row`.
// Shadow destination page of position pos is row_index*pages_per_row + (pos >> 6); token layout
// follows the shadow storage (BF16 K/FP16 V or rk4v4 int4 data + FP16 G64 scales).
struct QsaTree16StreamPrefixArgs {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    const void* k_pages = nullptr;
    const void* v_pages = nullptr;
    const void* k_scales = nullptr;
    const void* v_scales = nullptr;
    int pages_per_row = 0;
    int row_index = 0;
    int table_row = 0;
    int first_block = 0;
    int block_count = 0;
    int base = 0;
    int kv_heads = 0;
    std::int64_t blocks_per_row = 0;
    const void* stream_block_base = nullptr;
    const std::int32_t* stream_slot_table = nullptr;
};
void qsa_tree16_stream_copy_prefix(const QsaTree16StreamPrefixArgs& args, cudaStream_t stream);

// Stream accept KV commit: accepted path tokens base+k write their staged quantized bytes into the
// stream 4-token block layout [head][4 tokens][row] at table_rows[b]*blocks_per_row + (base+k)/4,
// token offset (base+k)&3:
//   * host_blocks: authoritative host/window base pointer. host_slot_table != null addresses the
//     block through host_slot_table[global] (pinned window; negative skips); otherwise
//     host_blocks + global*block_bytes.
//   * device_slots + device_slot_table (optional): write-through when slot_table[global] >= 0.
// rk4v4 copies the 272-byte staged cell (scratch kv_stage of args.layer, filled by the rk4v4
// gather); BF16 copies the per-row gathered column scratch. kv_k_rows/kv_v_rows are per-row
// pointers ALREADY offset to args.layer (rows[b].kv_k/kv_v + layer*kv_layer_stride_bytes);
// kv_layer_stride_bytes is only validated non-zero.
struct QsaTree16StreamCommitKvArgs {
    int layer = 0;
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    const std::int32_t* path = nullptr;
    const std::int32_t* licensed_counts = nullptr;
    const std::int32_t* table_rows = nullptr;
    std::int64_t blocks_per_row = 0;
    void* host_blocks = nullptr;
    const std::int32_t* host_slot_table = nullptr;
    void* device_slots = nullptr;
    const std::int32_t* device_slot_table = nullptr;
    void* const* kv_k_rows = nullptr;
    void* const* kv_v_rows = nullptr;
    std::size_t kv_layer_stride_bytes = 0;
};
[[nodiscard]] bool qsa_tree16_stream_commit_kv(const QsaTree16StreamCommitKvArgs& args,
                                               cudaStream_t stream);

// Stream accept index leaf/coarse + tail commit. Reads the staged raw records/rope/meta of
// args.layer from QSA scratch. Writes the stream leaf index plane (index_keys layout per
// index_key_bits: 0 = BF16 [block][128], 8 = int8 [block][128] + one float scale per block,
// 4 = packed int4 [block][64] + four float group scales per block, 1 = fp8 e4m3 [block][128] +
// scale 1), the Q8 coarse superblock plane when present (bits==8) and the persistent tail state
// (same tail extraction as qsa_tail_extract over the accepted path). Coarse keys: raw-pooled
// (16-token average + norm_rotate + Q8) for superblocks entirely inside the accepted path;
// superblocks straddling base use a deterministic leaf-mean fallback computed from the four
// persistent leaf keys (prefix leaves + newly committed leaves).
struct QsaTree16StreamIndexTailArgs {
    int layer = 0;
    const std::int32_t* path = nullptr;
    const std::int32_t* licensed_counts = nullptr;
    const std::int32_t* table_rows = nullptr;
    std::int64_t blocks_per_row = 0;
    // R4b: compact active-row mapping for the streamed index planes only (0 = identity/full).
    // KV commit/pin targets and the tree prefix copy keep the logical table row.
    int index_max_concurrency = 0;
    int index_active_lanes = 0;
    void* index_keys = nullptr;
    float* index_key_scales = nullptr;
    std::uint8_t index_key_bits = 0;
    void* coarse_keys = nullptr;
    float* coarse_scales = nullptr;
    QsaTailStateView before = {};
    QsaTailStateView after = {};
};
[[nodiscard]] bool qsa_tree16_stream_commit_index_tail(const QsaTree16StreamIndexTailArgs& args,
                                                       cudaStream_t stream);

// Snapshot of the current QSA tree scratch geometry for the models-layer stream accept helper
// (host-tier pin/dirty orchestration). Pointers are device pointers valid until the next
// qsa_tree16_acquire_scratch call.
struct QsaTree16StreamInfo {
    const std::int32_t* base_positions = nullptr;
    int batch = 0;
    int columns = 0;
    int kv_heads = 0;
    int layers = 0;
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    bool ready = false;
};
[[nodiscard]] QsaTree16StreamInfo qsa_tree16_stream_info() noexcept;

} // namespace ninfer::ops::detail::qsa
