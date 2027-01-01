#include "models/common/text_arch/state/decoder_state.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "core/controller_mode.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::text_arch {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

namespace {

bool env_number_is_set(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
}

// appendix FD (P3c): a Device arena smaller than the logical capacity is only legal when an eviction
// policy is in force, because the release path is the only thing that gives Device pages back to the
// pool. Masking without releasing would leave every masked page materialized, so the arena would
// still have to hold the whole context. Without a contract the loud startup error stays: refusing to
// turn a start-time rejection into a mid-flight crash is the whole point of BP.4.
bool kv_residency_contract_active() {
    // V10-79: the demand page-in leg is a contract of the same kind, and a strictly better one
    // where it applies: a page the Device does not hold is copied back from the Host tier before
    // the step that reads it, so an arena smaller than the logical capacity is legal with no
    // retention mask at all. Checked first because it does not depend on the mask knobs below.
    // P8: the leg is the default (sequence.cpp / startup.cpp); only an explicit opt-out disables it.
    // This must be the same tri-state as the other two sites, otherwise a default-paged arena would
    // be rejected at layout time unless a mask env happened to be set.
    const bool opted_out = [] {
        const char* value = std::getenv("NINFER_KV_NO_PAGE_IN");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    const char* page_in_value = std::getenv("NINFER_KV_PAGE_IN");
    const bool page_in_requested =
        !opted_out && (page_in_value == nullptr || *page_in_value == '\0' ||
                       std::strtol(page_in_value, nullptr, 10) != 0);
    if (page_in_requested) { return true; }
    const bool releases = env_number_is_set("NINFER_KV_EVICT_RELEASE");
    // A demotion is a contract in the same sense the release switch is: it copies the bytes to the
    // Host tier first and then hands the Device page back, so the pool really does get the page
    // while a later query can still reach the data. Without this, an arena smaller than the logical
    // context could only be legal in the lossy mode - which is exactly the mode that cannot serve a
    // later read - so layering KV onto host memory was unreachable.
    const char* demote   = std::getenv("NINFER_KV_EVICT_HOST_DEMOTE");
    const bool demotes   = demote == nullptr || *demote == '\0' ||
                         std::strtol(demote, nullptr, 10) != 0;
    const bool retains = env_number_is_set("NINFER_KV_EVICT_WINDOW") ||
                         env_number_is_set("NINFER_KV_EVICT_KEEP_FROM_SCORES") ||
                         env_number_is_set("NINFER_KV_EVICT_KEEP_RATIO") ||
                         env_number_is_set("NINFER_KV_EVICT_PROFILE");
    return (releases || demotes) && retains;
}

} // namespace

PagedKVCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                              std::int32_t kv_heads, std::int32_t head_dim, KvCacheStorage storage,
                              std::int32_t table_rows, std::uint32_t physical_page_groups,
                              const QsaCacheSpec* qsa = nullptr,
                              bool allow_streamed_qsa = true,
                              std::uint32_t qsa_index_max_concurrency = 0,
                              std::uint32_t qsa_index_active_lanes = 0) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    const PagedKVStorageLayout layer_storage = paged_kv_storage_layout(storage, head_dim);
    const bool streamed_qsa =
        allow_streamed_qsa && qsa != nullptr && qsa->indexed_layers == layers &&
        qsa_streamed_enabled(controller_mode(), capacity);

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages && !kv_residency_contract_active()) {
        throw std::invalid_argument(
            "Paged KV physical pages are below logical capacity without an eviction contract: set "
            "NINFER_KV_EVICT_RELEASE with a retention knob (NINFER_KV_EVICT_WINDOW / KEEP_FROM_SCORES "
            "/ KEEP_RATIO / PROFILE), or size the arena for the whole context");
    }

    KVPageGeometry geometry;
    if (streamed_qsa) {
        // One tiny dummy plane per full-attention layer keeps page handles, execution tables and
        // sequence capacity accounting intact while freeing the unused paged K/V payload. The real
        // K/V/scales live in QsaStreamRuntime's 4-token-block host/slot layout. Each page group is
        // 4*64=256 bytes (already arena-aligned), so the capacity curve stays exactly affine.
        geometry.planes.reserve(layers);
        for (std::uint32_t layer = 0; layer < layers; ++layer)
            geometry.planes.push_back({DType::U8, 4, 1, 256});
    } else {
        geometry.planes.reserve(static_cast<std::size_t>(layers) * layer_storage.planes_per_layer());
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            geometry.planes.push_back(
                {layer_storage.key.data_dtype, layer_storage.key.data_leading_extent, kv_heads,
                 256});
            geometry.planes.push_back(
                {layer_storage.value.data_dtype, layer_storage.value.data_leading_extent, kv_heads,
                 256});
            if (layer_storage.key.has_scale()) {
                geometry.planes.push_back({layer_storage.key.scale_dtype,
                                           layer_storage.key.scale_leading_extent, kv_heads, 256});
            }
            if (layer_storage.value.has_scale()) {
                geometry.planes.push_back({layer_storage.value.scale_dtype,
                                           layer_storage.value.scale_leading_extent, kv_heads,
                                           256});
            }
        }
    }
    PagedKVCacheLayout layout{
        .pages = plan_device_kv_page_pool(
            builder, DeviceKVPagePoolSpec{.page_group_count = physical_page_groups,
                                          .geometry         = std::move(geometry)}),
        .execution_tables = plan_kv_execution_tables(
            builder,
            KVExecutionTableSpec{.logical_page_capacity = logical_pages, .table_rows = table_rows}),
        .layers        = layers,
        .max_context   = capacity,
        .kv_heads      = kv_heads,
        .layer_storage = layer_storage,
    };
    layout.streamed_qsa = streamed_qsa;
    layout.qsa_index_max_concurrency = qsa_index_max_concurrency;
    layout.qsa_index_active_lanes = qsa_index_active_lanes;
    if (qsa != nullptr) {
        if (qsa->indexed_layers == 0 || qsa->index_head_dim <= 0 ||
            qsa->index_blocks_per_page != kPagedKVPageSize / 4 || qsa->tail_columns <= 0 ||
            qsa->state_slots <= 0 || qsa->indexed_layers > layers) {
            throw std::invalid_argument("QSA index cache geometry is invalid");
        }
        QsaCacheLayout q;
        q.spec = *qsa;
        q.index.reserve(qsa->indexed_layers);
        q.tail_keys.reserve(qsa->indexed_layers);
        q.tail_rope.reserve(qsa->indexed_layers);
        for (std::uint32_t layer = 0; layer < qsa->indexed_layers; ++layer) {
            // One index block per four tokens, sixteen blocks to a page, page-major, every layer
            // in the main cache's own page count so a page id means the same row everywhere.
            // The streamed path keeps its own direct GPU index-key plane; allocating the old
            // page-major index planes here would duplicate that memory (2.5GiB at c4/1m, 5GiB at
            // c8/1m) and is especially fatal on a 24GiB card.
            if (!streamed_qsa) {
                q.index.push_back(builder.add_tensor(
                    DType::BF16,
                    {qsa->index_head_dim, qsa->index_blocks_per_page, 1,
                     static_cast<std::int32_t>(physical_page_groups)},
                    256, "QSA index plane " + std::to_string(layer)));
            }
            q.tail_keys.push_back(builder.add_tensor(
                DType::BF16, {qsa->index_head_dim, qsa->tail_columns, qsa->state_slots}, 256,
                "QSA tail keys " + std::to_string(layer)));
            q.tail_rope.push_back(builder.add_tensor(
                DType::I32, {qsa->tail_columns, qsa->state_slots}, 256,
                "QSA tail coordinates " + std::to_string(layer)));
        }
        q.decode_columns = builder.add_tensor(
            DType::I32, {static_cast<std::int32_t>(kMaximumConcurrency)}, 256,
            "QSA decode live columns");
        layout.qsa = std::move(q);
    }
    return layout;
}

} // namespace

std::size_t QsaCacheLayout::payload_bytes() const noexcept {
    std::size_t total = decode_columns.region.bytes;
    for (const auto* planes : {&index, &tail_keys, &tail_rope}) {
        for (const TensorRegion& plane : *planes) { total += plane.region.bytes; }
    }
    return total;
}

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows,
                                spec.text_physical_page_groups,
                                spec.qsa ? &*spec.qsa : nullptr, true,
                                spec.qsa_index_max_concurrency, spec.qsa_index_active_lanes);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_heads,
                                   spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows,
                                   spec.mtp_physical_page_groups,
                                   spec.mtp_qsa ? &*spec.mtp_qsa : nullptr,
                                   // MTP's own QSA state is a separate device-paged cache in the
                                   // first implementation. Do not give it a streamed host-tier
                                   // runtime just because the text caches use QSA streaming.
                                   false);
    } else if (spec.mtp_qsa) {
        throw std::invalid_argument("MTP QSA cache requires an enabled MTP KV layer");
    }
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout)
    : pages_(backing, layout.pages), execution_tables_(backing, layout.execution_tables, pages_),
      layers_(layout.layers), max_context_(layout.max_context), kv_heads_(layout.kv_heads),
      layer_storage_(layout.layer_storage), streamed_qsa_(layout.streamed_qsa) {
    const std::size_t expected_planes =
        streamed_qsa_ ? static_cast<std::size_t>(layers_)
                      : static_cast<std::size_t>(layers_) * layer_storage_.planes_per_layer();
    if (pages_.plane_count() != expected_planes) {
        throw std::invalid_argument("Paged KV layer plane inventory is inconsistent");
    }
    if (layout.qsa) {
        const QsaCacheLayout& q = *layout.qsa;
        if (q.tail_keys.size() != q.spec.indexed_layers ||
            q.tail_rope.size() != q.spec.indexed_layers) {
            throw std::invalid_argument("QSA cache plane inventory is inconsistent");
        }
        // The index planes are addressed by the main cache's own block table, so they must hold
        // exactly the physical pages that table can name.
        if (!streamed_qsa_ &&
            (q.index.size() != q.spec.indexed_layers ||
             q.index.front().shape[3] !=
                 static_cast<std::int32_t>(pages_.construction_capacity_pages()))) {
            throw std::invalid_argument("QSA index plane page count differs from the main cache");
        }
        if (streamed_qsa_ && !q.index.empty()) {
            throw std::invalid_argument("streamed QSA cache must not allocate page-major index planes");
        }
        qsa_index_.reserve(q.spec.indexed_layers);
        qsa_tail_keys_.reserve(q.spec.indexed_layers);
        qsa_tail_rope_.reserve(q.spec.indexed_layers);
        for (std::uint32_t layer = 0; layer < q.spec.indexed_layers; ++layer) {
            if (!streamed_qsa_) qsa_index_.push_back(q.index[layer].bind(backing));
            qsa_tail_keys_.push_back(q.tail_keys[layer].bind(backing));
            qsa_tail_rope_.push_back(q.tail_rope[layer].bind(backing));
        }
        qsa_decode_columns_ = q.decode_columns.bind(backing);
        // The width-1 traversals read this as their live-column count; filling it once here keeps
        // every later call a pure device read.
        std::array<std::int32_t, kMaximumConcurrency> ones{};
        ones.fill(1);
        if (cudaMemcpy(qsa_decode_columns_.data, ones.data(),
                       static_cast<std::size_t>(qsa_decode_columns_.ne[0]) * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("QSA decode column fill failed");
        }
        qsa_ = q;
        if (q.spec.indexed_layers == layers_) {
            qsa_stream_ = std::make_unique<QsaStreamRuntime>(
                q.spec.indexed_layers, max_context_, kv_heads_, layer_storage_.storage,
                execution_tables_.row_count(), layout.qsa_index_max_concurrency,
                layout.qsa_index_active_lanes);
        }
    }
}

PagedKVCache::~PagedKVCache() = default;

bool PagedKVCache::qsa_stream_enabled() const noexcept {
    return qsa_stream_ != nullptr && qsa_stream_->enabled();
}

namespace {

void require_indexed_layer(const std::optional<QsaCacheLayout>& layout, std::uint32_t layer,
                           const std::vector<Tensor>& planes) {
    if (!layout || layer >= planes.size()) {
        throw std::out_of_range("QSA layer is not an indexed layer of this cache");
    }
}

} // namespace

Tensor PagedKVCache::qsa_index_layer(std::uint32_t layer) const {
    require_indexed_layer(qsa_, layer, qsa_index_);
    return qsa_index_[layer];
}

QsaStateSlot PagedKVCache::qsa_tail_layer(std::uint32_t layer) const {
    require_indexed_layer(qsa_, layer, qsa_tail_keys_);
    return {qsa_tail_keys_[layer], qsa_tail_rope_[layer]};
}

namespace {
constexpr std::size_t qsa_tail_aligned(std::size_t value) noexcept {
    return (value + 15U) & ~std::size_t{15};
}
} // namespace

std::size_t PagedKVCache::qsa_tail_bytes() const noexcept {
    std::size_t total = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        total = qsa_tail_aligned(total + qsa_tail_keys_[layer].bytes());
        total = qsa_tail_aligned(total + qsa_tail_rope_[layer].bytes());
    }
    return total;
}

void PagedKVCache::copy_qsa_tail_to(void* destination, cudaStream_t stream) const {
    auto* out = static_cast<std::byte*>(destination);
    std::size_t offset = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const Tensor* tensor : {&qsa_tail_keys_[layer], &qsa_tail_rope_[layer]}) {
            const cudaError_t status = cudaMemcpyAsync(out + offset, tensor->data, tensor->bytes(),
                                                       cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA tail snapshot copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset = qsa_tail_aligned(offset + tensor->bytes());
        }
    }
}

void PagedKVCache::copy_qsa_tail_from(const void* source, cudaStream_t stream) {
    const auto* in = static_cast<const std::byte*>(source);
    std::size_t offset = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const Tensor* tensor : {&qsa_tail_keys_[layer], &qsa_tail_rope_[layer]}) {
            const cudaError_t status = cudaMemcpyAsync(tensor->data, in + offset, tensor->bytes(),
                                                       cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA tail restore copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset = qsa_tail_aligned(offset + tensor->bytes());
        }
    }
}

std::size_t PagedKVCache::qsa_tail_slot_bytes() const noexcept {
    if (!qsa_) { return 0; }
    const std::size_t slots = qsa_->spec.state_slots;
    if (slots == 0) { return 0; }
    std::size_t total = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const Tensor* tensor : {&qsa_tail_keys_[layer], &qsa_tail_rope_[layer]}) {
            total = qsa_tail_aligned(total + tensor->bytes() / slots);
        }
    }
    return total;
}

void PagedKVCache::copy_qsa_tail_slot_to(std::int32_t slot, void* destination,
                                         cudaStream_t stream) const {
    if (!qsa_ || slot < 0 || static_cast<std::uint32_t>(slot) >= qsa_->spec.state_slots) {
        throw std::out_of_range("QSA tail slot is outside the state-slot range");
    }
    const std::size_t slots = qsa_->spec.state_slots;
    auto* out = static_cast<std::byte*>(destination);
    std::size_t offset = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const Tensor* tensor : {&qsa_tail_keys_[layer], &qsa_tail_rope_[layer]}) {
            const std::size_t piece  = tensor->bytes() / slots;
            const auto* source_slice = static_cast<const std::byte*>(tensor->data) +
                                       static_cast<std::size_t>(slot) * piece;
            const cudaError_t status = cudaMemcpyAsync(out + offset, source_slice, piece,
                                                       cudaMemcpyDeviceToHost, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA tail slot snapshot copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset = qsa_tail_aligned(offset + piece);
        }
    }
}

void PagedKVCache::copy_qsa_tail_slot_from(std::int32_t slot, const void* source,
                                           cudaStream_t stream) {
    if (!qsa_ || slot < 0 || static_cast<std::uint32_t>(slot) >= qsa_->spec.state_slots) {
        throw std::out_of_range("QSA tail slot is outside the state-slot range");
    }
    const std::size_t slots = qsa_->spec.state_slots;
    const auto* in = static_cast<const std::byte*>(source);
    std::size_t offset = 0;
    const std::size_t layers = std::min(qsa_tail_keys_.size(), qsa_tail_rope_.size());
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const Tensor* tensor : {&qsa_tail_keys_[layer], &qsa_tail_rope_[layer]}) {
            const std::size_t piece = tensor->bytes() / slots;
            auto* destination_slice = static_cast<std::byte*>(tensor->data) +
                                      static_cast<std::size_t>(slot) * piece;
            const cudaError_t status = cudaMemcpyAsync(destination_slice, in + offset, piece,
                                                       cudaMemcpyHostToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA tail slot restore copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset = qsa_tail_aligned(offset + piece);
        }
    }
}

std::size_t PagedKVCache::qsa_index_page_bytes() const noexcept {
    std::size_t total = 0;
    for (const Tensor& tensor : qsa_index_) {
        if (tensor.ne[3] <= 0) { return 0; }
        total += tensor.bytes() / static_cast<std::size_t>(tensor.ne[3]);
    }
    return total;
}

void PagedKVCache::copy_qsa_index_pages_to(std::span<const std::int32_t> pages, void* destination,
                                           cudaStream_t stream) const {
    if (qsa_index_.empty()) {
        throw std::logic_error("QSA index-page export needs page-major index planes");
    }
    auto* out = static_cast<std::byte*>(destination);
    const std::size_t per_page = qsa_index_page_bytes();
    for (std::size_t index = 0; index < pages.size(); ++index) {
        std::size_t offset = 0;
        for (const Tensor& tensor : qsa_index_) {
            const std::size_t page_bytes = tensor.bytes() / static_cast<std::size_t>(tensor.ne[3]);
            const std::int32_t page = pages[index];
            if (page < 0 || page >= tensor.ne[3]) {
                throw std::out_of_range("QSA index page is outside the physical page pool");
            }
            const auto* source = static_cast<const std::byte*>(tensor.data) +
                                 static_cast<std::size_t>(page) * page_bytes;
            const cudaError_t status =
                cudaMemcpyAsync(out + index * per_page + offset, source, page_bytes,
                                cudaMemcpyDeviceToHost, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA index page snapshot copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset += page_bytes;
        }
    }
}

void PagedKVCache::copy_qsa_index_pages_from(std::span<const std::int32_t> pages,
                                             const void* source, cudaStream_t stream) {
    if (qsa_index_.empty()) {
        throw std::logic_error("QSA index-page import needs page-major index planes");
    }
    const auto* in = static_cast<const std::byte*>(source);
    const std::size_t per_page = qsa_index_page_bytes();
    for (std::size_t index = 0; index < pages.size(); ++index) {
        std::size_t offset = 0;
        for (const Tensor& tensor : qsa_index_) {
            const std::size_t page_bytes = tensor.bytes() / static_cast<std::size_t>(tensor.ne[3]);
            const std::int32_t page = pages[index];
            if (page < 0 || page >= tensor.ne[3]) {
                throw std::out_of_range("QSA index page is outside the physical page pool");
            }
            auto* destination = static_cast<std::byte*>(tensor.data) +
                                static_cast<std::size_t>(page) * page_bytes;
            const cudaError_t status =
                cudaMemcpyAsync(destination, in + index * per_page + offset, page_bytes,
                                cudaMemcpyHostToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("QSA index page restore copy failed: ") +
                                         cudaGetErrorString(status));
            }
            offset += page_bytes;
        }
    }
}

Tensor PagedKVCache::qsa_decode_columns(std::int32_t batch) const {
    if (!qsa_ || batch <= 0 || batch > qsa_decode_columns_.ne[0]) {
        throw std::out_of_range("QSA decode columns slice is outside the pool");
    }
    return qsa_decode_columns_.slice(0, 0, batch);
}

std::uint32_t PagedKVCache::qsa_pages() const noexcept {
    return qsa_ ? pages_.construction_capacity_pages() : 0U;
}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, Tensor block_table,
                                 Tensor page_score, Tensor page_score_peak,
                                 Tensor page_score_recent) noexcept
    : cache_(&cache), block_table_(block_table), page_score_(page_score),
      page_score_peak_(page_score_peak), page_score_recent_(page_score_recent) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, block_table_, page_score_, page_score_peak_,
                              page_score_recent_);
}

PagedKVCacheView PagedKVCache::execution_view(const KVExecutionRowLease& row) const {
    if (!row.belongs_to(execution_tables_)) {
        throw std::invalid_argument("Paged KV execution row belongs to another cache");
    }
    return PagedKVCacheView(*this, execution_tables_.row(row.handle()),
                            execution_tables_.page_score_row(row.handle()),
                            execution_tables_.page_score_peak_row(row.handle()),
                            execution_tables_.page_score_recent_row(row.handle()));
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer, Tensor block_table,
                                         Tensor page_score, Tensor page_score_peak,
                                         Tensor page_score_recent) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    if (streamed_qsa_) {
        throw std::logic_error(
            "Paged KV main planes are unavailable in streamed QSA mode; use the stream authority");
    }
    const std::size_t stride        = layer_storage_.planes_per_layer();
    const std::size_t base          = static_cast<std::size_t>(layer) * stride;
    const std::size_t k_scale_index = base + 2;
    const std::size_t v_scale_index =
        k_scale_index + static_cast<std::size_t>(layer_storage_.key.has_scale());
    return PagedKVLayerView{
        .k_pages         = pages_.plane(base),
        .v_pages         = pages_.plane(base + 1),
        .k_scale_pages   = layer_storage_.key.has_scale() ? pages_.plane(k_scale_index) : Tensor(),
        .v_scale_pages   = layer_storage_.value.has_scale() ? pages_.plane(v_scale_index) : Tensor(),
        .block_table     = block_table,
        .page_score      = page_score,
        .page_score_peak = page_score_peak,
        .page_score_recent = page_score_recent,
        .head_dim        = layer_storage_.head_dim,
        .num_kv_heads    = kv_heads_,
        .storage         = layer_storage_.storage,
    };
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    const PagedKVLayerView direct = layer_view(layer, Tensor());
    return PagedKVBatchLayerView{
        .k_pages          = direct.k_pages,
        .v_pages          = direct.v_pages,
        .k_scale_pages    = direct.k_scale_pages,
        .v_scale_pages    = direct.v_scale_pages,
        .block_tables     = execution_tables_.matrix(),
        .page_scores      = execution_tables_.page_score_matrix(),
        .page_scores_peak = execution_tables_.page_score_peak_matrix(),
        .page_scores_recent = execution_tables_.page_score_recent_matrix(),
        .head_dim         = direct.head_dim,
        .num_kv_heads     = direct.num_kv_heads,
        .storage          = direct.storage,
    };
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout)
    : text_kv(backing, layout.text_kv) {
    if (layout.mtp_kv) { mtp_kv.emplace(backing, *layout.mtp_kv); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace ninfer::models::text_arch
