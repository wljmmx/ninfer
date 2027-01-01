#pragma once

#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::text_arch {

inline constexpr std::int32_t kKvInt8QuantGroup = 64;
inline constexpr std::int32_t kKvFp8QuantGroup  = 256;

// Qwen4Exp's sparse index plane and raw-index-key tail state. Both are addressed in the main
// cache's page space: one index block holds four tokens, sixteen blocks fill one 64-token page, so
// a logical page id names the same physical row in `block_table` for the main cache and for every
// index plane. There is deliberately no second id space and no table of its own.
struct QsaCacheSpec {
    std::uint32_t indexed_layers       = 0;  // the layers that switch to QSA
    std::int32_t index_head_dim        = 0;  // 128
    std::int32_t index_blocks_per_page = 0;  // 16 = page_tokens / 4
    std::int32_t tail_columns          = 0;  // 3, the unfinished block's visible prefix
    std::int32_t state_slots           = 0;  // pool slots, the Linear Attention slot space
};

struct QsaCacheLayout {
    QsaCacheSpec spec;
    std::vector<TensorRegion> index;      // BF16 [128,16,1,physical_pages], one per indexed layer
    std::vector<TensorRegion> tail_keys;  // BF16 [128,3,state_slots], one per indexed layer
    std::vector<TensorRegion> tail_rope;  // I32 [3,state_slots], one per indexed layer
    // One live column per decode row: a width-1 traversal has exactly one valid column, and the
    // QSA Ops take that count as metadata. Filled with ones once, so no per-call host upload can
    // land inside a captured graph.
    TensorRegion decode_columns;  // I32 [kMaximumConcurrency]

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

struct DecoderStateSpec {
    std::uint32_t full_attention_layers     = 0;
    std::uint32_t mtp_layers                = 0;
    std::uint32_t capacity                  = 0;
    std::int32_t kv_heads                   = 0;
    std::int32_t attention_head_dim         = 0;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    bool enable_mtp                         = false;
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    // Text-cache QSA spec. Absent on every model line that has no indexed mixer.
    std::optional<QsaCacheSpec> qsa;
    // Optional separate QSA state for the single MTP draft layer (indexed_layers must be 1).
    // It is deliberately independent of the text cache's state-slot space. The first MTP arm
    // uses device-paged index planes (never the streamed host tier); see qsa_streamed_enabled
    // gating in decoder_state.cpp.
    std::optional<QsaCacheSpec> mtp_qsa;
    // R4b: streamed-QSA compact active-row index geometry from the startup plan. 0 keeps the
    // historical full-table index allocation (the runtime's opt-in env also remains required).
    std::uint32_t qsa_index_max_concurrency = 0;
    std::uint32_t qsa_index_active_lanes    = 0;
};

struct PagedKVCacheLayout {
    DeviceKVPagePoolLayout pages;
    KVExecutionTableLayout execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    PagedKVStorageLayout layer_storage;
    std::optional<QsaCacheLayout> qsa;
    // Streamed QSA uses a small dummy main-cache plane inventory: page handles/table capacity stay
    // available to the sequence engine, while K/V live in the 4-token-block stream authority.
    bool streamed_qsa = false;
    // R4b: forwarded to QsaStreamRuntime's compact index-row geometry.
    std::uint32_t qsa_index_max_concurrency = 0;
    std::uint32_t qsa_index_active_lanes    = 0;

    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        return pages.payload_bytes() + (qsa ? qsa->payload_bytes() : 0);
    }
};

// The three planes one indexed layer owns: the compressed index keys, and the tail state at one
// slot. `QsaStateSlot` is a pair of tensors because `QsaTailStateView` takes them apart.
struct QsaStateSlot {
    Tensor raw_keys;   // BF16 [128,3,slots]
    Tensor first_rope; // I32 [3,slots]
};

class PagedKVCache;
class QsaStreamRuntime;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer) const;

private:
    friend class PagedKVCache;
    PagedKVCacheView(const PagedKVCache& cache, Tensor block_table, Tensor page_score,
                     Tensor page_score_peak, Tensor page_score_recent) noexcept;

    const PagedKVCache* cache_ = nullptr;
    Tensor block_table_;
    Tensor page_score_;
    Tensor page_score_peak_;
    Tensor page_score_recent_;
};

class PagedKVCache {
public:
    PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout);
    ~PagedKVCache();

    PagedKVCache(const PagedKVCache&)            = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&)                 = delete;
    PagedKVCache& operator=(PagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] KvCacheStorage storage() const noexcept { return layer_storage_.storage; }

    [[nodiscard]] DeviceKVPagePool& page_pool() noexcept { return pages_; }

    [[nodiscard]] const DeviceKVPagePool& page_pool() const noexcept { return pages_; }

    [[nodiscard]] KVExecutionTablePool& execution_tables() noexcept { return execution_tables_; }

    [[nodiscard]] const KVExecutionTablePool& execution_tables() const noexcept {
        return execution_tables_;
    }

    [[nodiscard]] PagedKVCacheView execution_view(const KVExecutionRowLease& row) const;

    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;

    // QSA: absent unless the artifact declares an indexer. `index_layer` is the layer's ordinal
    // among the full-attention layers, which is the same compact index `batch_layer_view` takes.
    [[nodiscard]] bool has_qsa() const noexcept { return qsa_.has_value(); }
    [[nodiscard]] Tensor qsa_index_layer(std::uint32_t layer) const;
    [[nodiscard]] QsaStateSlot qsa_tail_layer(std::uint32_t layer) const;
    // O1 step replay: the QSA per-state-slot tail (raw index records + first RoPE) lives in the
    // persistent KV layout, not in StateImage, so a replay has to put it back explicitly. These
    // pack/unpack every indexed layer's tail tensors into one contiguous device buffer, 16-byte
    // aligned per tensor (the layout is the same order in all three calls).
    [[nodiscard]] std::size_t qsa_tail_bytes() const noexcept;
    void copy_qsa_tail_to(void* destination, cudaStream_t stream) const;
    void copy_qsa_tail_from(const void* source, cudaStream_t stream);
    // Q54: the third tier carries ONE state slot's QSA tail with a checkpoint, because a restored
    // state image may land in a different physical slot than the one it was captured from. Same
    // per-layer keys-then-rope order as the all-slots buffer, 16-byte aligned per piece; only the
    // slot's slice of every [.., state_slots] tensor is touched. Bytes: qsa_tail_slot_bytes().
    [[nodiscard]] std::size_t qsa_tail_slot_bytes() const noexcept;
    [[nodiscard]] std::uint32_t qsa_state_slots() const noexcept {
        return qsa_ ? static_cast<std::uint32_t>(qsa_->spec.state_slots) : 0U;
    }
    void copy_qsa_tail_slot_to(std::int32_t slot, void* destination, cudaStream_t stream) const;
    void copy_qsa_tail_slot_from(std::int32_t slot, const void* source, cudaStream_t stream);
    // QSA page-major index planes: exported per physical page (all indexed layers, page order) so a
    // tier import can write each imported page's plane. Page index is the DeviceKVPagePool physical
    // index. Zero for streamed QSA (no page-major index planes) / non-QSA models.
    [[nodiscard]] std::size_t qsa_index_page_bytes() const noexcept;
    void copy_qsa_index_pages_to(std::span<const std::int32_t> pages, void* destination,
                                 cudaStream_t stream) const;
    void copy_qsa_index_pages_from(std::span<const std::int32_t> pages, const void* source,
                                   cudaStream_t stream);
    // I32 [batch] of ones, the width-1 traversal's live-column count.
    [[nodiscard]] Tensor qsa_decode_columns(std::int32_t batch) const;
    // The physical page count the index plane and the main cache share.
    [[nodiscard]] std::uint32_t qsa_pages() const noexcept;

    // Program-owned streamed-QSA runtime (null on caches without indexed layers). When enabled it
    // owns the per-layer host KV pool, device residency state and direct GPU index-key plane used
    // by qsa_mix; when disabled the existing 64-token paged path remains in effect.
    [[nodiscard]] QsaStreamRuntime* qsa_stream_runtime() noexcept { return qsa_stream_.get(); }
    [[nodiscard]] const QsaStreamRuntime* qsa_stream_runtime() const noexcept {
        return qsa_stream_.get();
    }
    [[nodiscard]] bool qsa_stream_enabled() const noexcept;

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, Tensor block_table,
                                              Tensor page_score = Tensor{},
                                              Tensor page_score_peak = Tensor{},
                                              Tensor page_score_recent = Tensor{}) const;

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    PagedKVStorageLayout layer_storage_;
    std::optional<QsaCacheLayout> qsa_;
    std::vector<Tensor> qsa_index_;      // bound per indexed layer
    std::vector<Tensor> qsa_tail_keys_;  // bound per indexed layer
    std::vector<Tensor> qsa_tail_rope_;  // bound per indexed layer
    Tensor qsa_decode_columns_;
    std::unique_ptr<QsaStreamRuntime> qsa_stream_;
    bool streamed_qsa_ = false;
};

struct DecoderStateLayout {
    PagedKVCacheLayout text_kv;
    std::optional<PagedKVCacheLayout> mtp_kv;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    PagedKVCache text_kv;
    std::optional<PagedKVCache> mtp_kv;

    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout);

    [[nodiscard]] PagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const PagedKVCache* mtp_cache() const noexcept;
};

} // namespace ninfer::models::text_arch
