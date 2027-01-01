#pragma once

#include "core/paged_kv_storage.h"
#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "runtime/engine/ssd_tier_policy.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail::qsa {
class KvStreamHostPool;
class KvStreamDeviceState;
} // namespace ninfer::ops::detail::qsa

namespace ninfer::models::text_arch {

// task-42 (A7 Layer 3 hook): construction-time failure of the streamed QSA host tier after every
// in-runtime fallback was refused (pinned window shrink ladder -> pageable-window tier -> all-VRAM
// device-resident retry / VRAM fit gate). Derived from std::runtime_error with the original
// message so existing catch sites keep their behavior. `replan_allowed()` is true only on the
// automatic path (no explicit storage/fallback operator env, see
// kv_stream_pin_fallback.h:qsa_stream_auto_replan_allowed_from_env). The Program planner
// (runtime/engine/model_instance.cpp construct_model) may then rebuild the scene as non-streamed
// paged KV (host KV + SSD spill, same max_context) while the partially materialized model unwinds.
class QsaStreamTierUnavailable : public std::runtime_error {
public:
    QsaStreamTierUnavailable(const std::string& what, bool replan_allowed)
        : std::runtime_error(what), replan_allowed_(replan_allowed) {}
    [[nodiscard]] bool replan_allowed() const noexcept { return replan_allowed_; }

private:
    bool replan_allowed_ = false;
};

// task-98: eviction-aware eager incremental pin cache (qsa_eager_pin_incremental_step).
// `tier_identity` is the KvStreamHostTier pointer; `mapping_epoch` is that tier's eviction/resize
// epoch; `window_epoch` is the process-wide resize/drop epoch. Any of these or the row geometry
// changing resets prefix to zero (full re-pin). See the helper for the pin-time epoch check.
struct QsaEagerPinCache {
    const void* tier_identity = nullptr;
    std::uint64_t window_epoch = 0;
    std::uint64_t mapping_epoch = 0;
    std::uint64_t table_rows = 0;
    std::uint64_t blocks_per_row = 0;
    std::uint32_t passes = 0;
    std::uint32_t lane_slots = 0;
    std::uint32_t max_concurrency = 0;
    std::vector<std::uint64_t> prefix;
};

// One indexed QSA layer's streamed-KV authority. The host pool is the full 4-token-block KV store,
// the device state owns the residency map plus resident slots, and direct_index is the GPU-resident
// index-key plane [global block][128 BF16] consumed by the streamed indexer.
struct QsaStreamLayerRuntime {
    QsaStreamLayerRuntime(std::uint64_t n_blocks, std::int32_t n_slots,
                          std::uint64_t block_bytes, bool tiered = false,
                          std::uint64_t tier_window_blocks = 0,
                          bool device_resident_mode = false,
                          const ops::detail::qsa::KvStreamHostTier::SsdConfig* ssd = nullptr,
                          bool pageable_window = false,
                          std::uint64_t index_n_blocks = 0);
    ~QsaStreamLayerRuntime();

    QsaStreamLayerRuntime(const QsaStreamLayerRuntime&) = delete;
    QsaStreamLayerRuntime& operator=(const QsaStreamLayerRuntime&) = delete;

    std::unique_ptr<ops::detail::qsa::KvStreamHostPool> host;
    std::unique_ptr<ops::detail::qsa::KvStreamHostTier> host_tier;
    std::unique_ptr<ops::detail::qsa::KvStreamDeviceState> state;
    // task-22 (A7 part 3 fallback): every 4-token block owns its device slot (n_slots = n_blocks,
    // identity residency map); host and host_tier are null and no resolver/upload runs for this
    // layer. Set only by the QsaStreamRuntime device-resident construction.
    bool device_resident = false;
    std::uint8_t* index_keys = nullptr;
    float* index_key_scales = nullptr;
    std::uint8_t index_key_bits = 0; // 0 = BF16, 8 = int8, 4 = packed int4
    bool index_keys_host = false;    // leaf key plane lives in mapped pinned host memory
    bool index_key_scales_host = false;
    std::uint8_t* index_coarse_keys = nullptr;
    float* index_coarse_scales = nullptr;
    bool index_coarse_host = false; // coarse plane in mapped pinned host memory (opt-in)
    [[nodiscard]] bool tiered() const noexcept { return host_tier != nullptr; }
    // Eager host-tier direct-path incremental pin cache (qsa_eager_pin_incremental_step below).
    // task-98: keyed by tier identity + window epoch + tier mapping/eviction epoch + active row
    // geometry. The pinned window may be smaller than the block table (live 131072 < 1048576):
    // evictions inside pin_blocks() advance the tier mapping epoch, which invalidates the cached
    // prefix and falls back to a full pin on the next step. The captured path keeps its own copy
    // in decode.cpp with the same epoch checks.
    QsaEagerPinCache eager_pin_cache;
};

// One step of the eager host-tier direct-branch incremental pin plan (qsa_layer.cpp). The cached
// prefix is the longest visible prefix of each table row already handed to the tier in the current
// window epoch. It is sound only while the pinned window covers the whole block table (then
// pin_blocks() never evicts a mapped block, so mappings only accumulate) and the cache is dropped
// whenever a window resize or drop_window_mappings() bumps qsa_host_tier_window_epoch().
//
// `pin(globals, count)` is invoked at most once per step with the new table-row-major tail and the
// per-row prefixes advance only after it returns normally. If it throws, the cache keeps the old
// prefix and the next step retries the same tail; pin_blocks() skips blocks that are already
// mapped, so a partially applied batch is safe to re-issue. The prefix is also never lowered when
// the visible prefix shrinks (a new request or a position rollback in the same row): the block
// mappings stay in the window, and the next writes go through them.
template <class PinBlocksFn>
inline void qsa_eager_pin_incremental_step(std::uint64_t& cached_window_epoch,
                                           std::vector<std::uint64_t>& cached_prefix,
                                           std::uint64_t window_epoch, std::uint64_t table_rows,
                                           std::uint64_t blocks_per_row,
                                           std::uint64_t visible_blocks, std::uint32_t passes,
                                           std::uint32_t lane_slots,
                                           std::uint32_t max_concurrency, PinBlocksFn&& pin) {
    // Publish the epoch only after the new prefix storage exists: if assign() throws (bad_alloc),
    // the next call must still see a stale epoch and retry the reset instead of trusting an old
    // prefix that names mappings the resize/drop already removed.
    if (cached_window_epoch != window_epoch ||
        cached_prefix.size() != static_cast<std::size_t>(table_rows)) {
        cached_prefix.assign(static_cast<std::size_t>(table_rows), std::uint64_t{0});
        cached_window_epoch = window_epoch;
    }
    std::vector<std::uint64_t> pins;
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
        const std::uint64_t row_base = static_cast<std::uint64_t>(pass) * max_concurrency;
        for (std::uint32_t lane = 0; lane < lane_slots; ++lane) {
            const std::uint64_t row = row_base + lane;
            if (row >= table_rows) continue; // defensive
            const std::uint64_t pinned = cached_prefix[static_cast<std::size_t>(row)];
            for (std::uint64_t block = pinned; block < visible_blocks; ++block)
                pins.push_back(row * blocks_per_row + block);
        }
    }
    if (!pins.empty()) pin(pins.data(), pins.size());
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
        const std::uint64_t row_base = static_cast<std::uint64_t>(pass) * max_concurrency;
        for (std::uint32_t lane = 0; lane < lane_slots; ++lane) {
            const std::uint64_t row = row_base + lane;
            if (row >= table_rows) continue; // defensive
            auto& pinned = cached_prefix[static_cast<std::size_t>(row)];
            if (pinned < visible_blocks) pinned = visible_blocks;
        }
    }
}

// task-98: eviction-aware eager incremental pin cursor. Same growth/rollback/failure contract
// as the full-window helper above, but also keyed on the per-tier mapping/eviction epoch and the
// active row geometry:
//   * any tier mapping epoch change (resize/drop, or any victim evicted by pin_blocks()) clears
//     the cached prefix so the next step re-pins the whole visible prefix;
//   * if the epoch moves during this step's pin(), the advances are not committed and the prefix
//     is cleared, because the newly pinned tail may have evicted earlier prefix blocks;
//   * geometry changes (tier object, table rows, blocks/row, pass/lane/concurrency layout) reset
//     the prefix.
// The window may be smaller than the block table: pin_blocks() itself is always safe (it flushes
// victims and protects the current batch), and conservative direct mode guarantees the visible
// prefix fits the window so most steps only pin the per-token tail.
template <class PinBlocksFn, class MappingEpochFn>
inline void qsa_eager_pin_incremental_step(QsaEagerPinCache& cache, const void* tier_identity,
                                           std::uint64_t window_epoch, std::uint64_t table_rows,
                                           std::uint64_t blocks_per_row,
                                           std::uint64_t visible_blocks, std::uint32_t passes,
                                           std::uint32_t lane_slots,
                                           std::uint32_t max_concurrency, PinBlocksFn&& pin,
                                           MappingEpochFn&& mapping_epoch_now) {
    const std::uint64_t mapping_before = mapping_epoch_now();
    const bool shape_same =
        cache.tier_identity == tier_identity && cache.window_epoch == window_epoch &&
        cache.mapping_epoch == mapping_before && cache.table_rows == table_rows &&
        cache.blocks_per_row == blocks_per_row && cache.passes == passes &&
        cache.lane_slots == lane_slots && cache.max_concurrency == max_concurrency &&
        cache.prefix.size() == static_cast<std::size_t>(table_rows);
    if (!shape_same) {
        // Build before publishing the new identity/epoch: on bad_alloc the old keys stay stale so
        // the next call retries the reset instead of trusting a half-reset prefix vector.
        cache.prefix.assign(static_cast<std::size_t>(table_rows), std::uint64_t{0});
        cache.tier_identity = tier_identity;
        cache.window_epoch = window_epoch;
        cache.mapping_epoch = mapping_before;
        cache.table_rows = table_rows;
        cache.blocks_per_row = blocks_per_row;
        cache.passes = passes;
        cache.lane_slots = lane_slots;
        cache.max_concurrency = max_concurrency;
    }
    std::vector<std::uint64_t> pins;
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
        const std::uint64_t row_base = static_cast<std::uint64_t>(pass) * max_concurrency;
        for (std::uint32_t lane = 0; lane < lane_slots; ++lane) {
            const std::uint64_t row = row_base + lane;
            if (row >= table_rows) continue;
            const std::uint64_t pinned = cache.prefix[static_cast<std::size_t>(row)];
            for (std::uint64_t block = pinned; block < visible_blocks; ++block) {
                pins.push_back(row * blocks_per_row + block);
            }
        }
    }
    if (!pins.empty()) {
        pin(pins.data(), pins.size());
        const std::uint64_t mapping_after = mapping_epoch_now();
        if (mapping_after != mapping_before) {
            std::fill(cache.prefix.begin(), cache.prefix.end(), std::uint64_t{0});
            cache.mapping_epoch = mapping_after;
            return;
        }
    }
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
        const std::uint64_t row_base = static_cast<std::uint64_t>(pass) * max_concurrency;
        for (std::uint32_t lane = 0; lane < lane_slots; ++lane) {
            const std::uint64_t row = row_base + lane;
            if (row >= table_rows) continue;
            auto& pinned = cache.prefix[static_cast<std::size_t>(row)];
            if (pinned < visible_blocks) pinned = visible_blocks;
        }
    }
}

// Program-owned streamed QSA runtime, attached to the text PagedKVCache. Allocation happens when
// the cache is constructed (before graph capture). The controller mode and max_context decide
// the default (see qsa_streamed_default in controller_mode.h); NINFER_QSA_STREAMED overrides it
// explicitly (0 = off, any other non-empty value = on). Below the mode threshold the existing
// paged QSA path stays active. NINFER_QSA_STREAM_SLOTS can
// override the per-layer slot count; the default is min(n_blocks, 32768), large enough for the
// measured long-context prefill unions (up to ~11k at 44k tokens) while keeping device memory
// bounded for a 4-lane 262k cache.
class QsaStreamRuntime {
public:
    QsaStreamRuntime(std::uint32_t indexed_layers, std::uint32_t max_context,
                     std::int32_t kv_heads, KvCacheStorage storage, std::int32_t table_rows,
                     std::uint32_t index_max_concurrency = 0,
                     std::uint32_t index_active_lanes = 0);
    ~QsaStreamRuntime();

    QsaStreamRuntime(const QsaStreamRuntime&) = delete;
    QsaStreamRuntime& operator=(const QsaStreamRuntime&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return !layers_.empty(); }
    [[nodiscard]] std::uint32_t layers() const noexcept {
        return static_cast<std::uint32_t>(layers_.size());
    }
    [[nodiscard]] std::int64_t blocks_per_row() const noexcept { return blocks_per_row_; }
    [[nodiscard]] std::uint64_t table_rows() const noexcept {
        return blocks_per_row_ > 0 ? static_cast<std::uint64_t>(n_blocks_) /
                                         static_cast<std::uint64_t>(blocks_per_row_)
                                   : 0;
    }
    [[nodiscard]] std::uint64_t block_bytes() const noexcept { return block_bytes_; }
    [[nodiscard]] std::int64_t n_blocks() const noexcept { return n_blocks_; }
    [[nodiscard]] std::int32_t n_slots() const noexcept { return n_slots_; }
    // R4b: physical leaf/coarse index allocation. When the opt-in compact-row path is active the
    // runtime owns `index_rows = loop_passes * bucket_lanes` rows, where bucket_lanes is the
    // power-of-two StateImage lane bucket (1,2,4,8 for a C8 scene); otherwise it owns the
    // historical full `table_rows`. KV block addressing and n_blocks() stay logical/full in both
    // cases. `index_active_lanes()` is the mapped bucket (the kernel mapping parameter), not the
    // instantaneous StateImage lane count.
    [[nodiscard]] std::uint64_t index_rows() const noexcept { return index_rows_; }
    [[nodiscard]] std::uint64_t index_blocks() const noexcept { return index_blocks_; }
    [[nodiscard]] std::uint32_t index_active_lanes() const noexcept {
        return index_active_lanes_;
    }
    [[nodiscard]] std::uint32_t index_max_concurrency() const noexcept {
        return index_max_concurrency_;
    }
    [[nodiscard]] std::uint32_t index_loop_passes() const noexcept {
        return index_loop_passes_;
    }
    [[nodiscard]] bool index_compact_enabled() const noexcept {
        return index_loop_passes_ != 0;
    }
    [[nodiscard]] KvCacheStorage storage() const noexcept { return storage_; }
    [[nodiscard]] std::int32_t kv_heads() const noexcept { return kv_heads_; }
    // task-22 (A7 part 3): true when the runtime runs in the device-resident KV mode (strata's
    // "KV fully resident in VRAM" retry after a refused host pin, or the explicit
    // NINFER_QSA_DEVICE_RESIDENT=1 override). n_slots() then equals n_blocks().
    [[nodiscard]] bool device_resident() const noexcept { return device_resident_; }
    // task-42 (A7 Layer 2): true when the host tier fell back to the pageable-window mode (host
    // window in pageable RAM + device mirror) because the pinned window allocation/registration
    // was refused (or NINFER_QSA_HOST_TIER_PAGEABLE=1 forced it). Window semantics, slot table,
    // SSD backing and logs are unchanged; host<->device copies bridge the two allocations.
    [[nodiscard]] bool pageable_host_tier() const noexcept { return pageable_host_tier_; }

    [[nodiscard]] QsaStreamLayerRuntime& layer(std::uint32_t index);
    [[nodiscard]] const QsaStreamLayerRuntime& layer(std::uint32_t index) const;

    // task-18: observed runtime capacity of the streamed host tier. window_blocks_min/max cover
    // the per-layer pinned windows (the constructor's allocation fallback can leave them
    // different); table_rows is the live table geometry the demand pager's floor derives from.
    struct CapacitySnapshot {
        std::int32_t  slots              = 0;
        std::uint64_t window_blocks_min  = 0;
        std::uint64_t window_blocks_max  = 0;
        std::uint64_t table_rows         = 0;
        std::uint64_t n_blocks           = 0;
        std::uint64_t block_bytes        = 0;
        std::uint32_t layers             = 0;
        // task-102/R3: active rows the current StateImage residency can address (base lanes *
        // loop passes, clamped to table_rows). Program fills this from the live state-image
        // active base slots; the no-arg runtime snapshot reports the full table.
        std::uint64_t active_table_rows  = 0;
        // task-102/R3/R4b: QSA leaf/coarse index planes (device + mapped pinned host split),
        // sized from the ACTUAL allocated index rows (compact active rows when enabled, full
        // table otherwise). resize_capacity() does not change them; resize_index_rows() does.
        // Exposed so /control/state.tiers and tier-plan accounting can show the real footprint.
        std::uint64_t index_leaf_bytes   = 0;
        std::uint64_t index_coarse_bytes = 0;
        std::uint64_t index_device_bytes = 0;
        std::uint64_t index_host_bytes   = 0;
        // R4b: actual physical index geometry and the logical active-row view. `index_rows` is
        // the allocated row count (full when compact rows are off); `index_active_lanes` is the
        // mapped bucket lane capacity used by every kernel/cache mapping (0 when compact rows are
        // off); `index_max_concurrency` is the logical row stride between loop passes;
        // `index_loop_passes` is 0 when compact rows are off and passes > 0 when they are on.
        std::uint64_t index_rows         = 0;
        std::uint32_t index_active_lanes = 0;
        std::uint32_t index_max_concurrency = 0;
        std::uint32_t index_loop_passes  = 0;
    };
    [[nodiscard]] CapacitySnapshot qsa_stream_capacity(std::uint32_t active_base_slots = 0,
                                                       std::uint32_t loop_passes = 0) const noexcept;
    // task-37: SSD-tier backing stats of the streamed host tier (aggregated over every layer's
    // file-backed KvStreamHostTier; enabled=false when the tier is RAM-backed, device-resident or
    // the host tier is disabled). Counters cover backing reads/writes and growth refusals.
    [[nodiscard]] ninfer::runtime::SsdStoreStats ssd_stats() const;
    [[nodiscard]] ninfer::runtime::SsdCounters ssd_counters() const;
    // Runtime resize (task-18): rebuild each tiered layer's pinned window at new_window_blocks
    // (0 keeps the current window) and each layer's device slot pool at new_slots (0 keeps the
    // current count). Needs the idle contract: no kernel may reference the old window/slots and
    // the caller must have released captured graphs that baked the old device pointers. This
    // method synchronizes the device before replacing anything, preserves all mapped window bytes
    // (see KvStreamHostTier::resize_window), and makes the device residency state cold - both when
    // the slot count changes (fresh KvStreamDeviceState per layer) and on a window-only resize
    // (task-92: reset every layer's map so no old-window device mapping can be reused); the next
    // resolver step re-uploads from the host authority. On failure the already-applied window
    // steps are rolled back to their previous size where possible and the exception is rethrown;
    // the slot count changes only after every layer's new state was allocated.
    [[nodiscard]] CapacitySnapshot resize_capacity(std::int32_t new_slots,
                                                    std::uint64_t new_window_blocks);
    // R4b: rebuild every layer's leaf/coarse index planes for `active_lanes` base lanes, keeping
    // the per-layer host/device placement flags. Same idle contract as resize_capacity: the
    // caller must have synchronized the device and released captured graphs that baked the old
    // index pointers. Layers are migrated one at a time (allocate new, copy the overlapping
    // active rows pass*old_active+l -> pass*new_active+l, swap, free old); new rows are zero.
    // No-op when compact rows are off or the lane target is unchanged. KV/host-tier/tail state is
    // untouched. Throws std::invalid_argument for an out-of-range lane target.
    [[nodiscard]] CapacitySnapshot resize_index_rows(std::uint32_t active_lanes);

    // Idle graph-recapture helper: flush and drop every tiered layer's pinned window mappings so a
    // capture dry run never has to evict/synchronise inside capture. The caller must have
    // synchronized the device; the host backing stays authoritative and is re-pinned on demand.
    // task-57: a sparse SSD backing growth refusal while flushing a layer keeps that layer's
    // window mapping (dirty data preserved); the remaining layers are still processed. Returns
    // false when any layer could not be dropped so callers can stay eager / decline the capture
    // dry run instead of failing the worker.
    [[nodiscard]] bool drop_host_tier_window_mappings();

    // Put every layer's streamed-QSA residency map back to the cold state. The map evolves on the
    // Device with every resolver call and is not part of StateImage; a restored map snapshot would
    // still be unsafe because the skipped body may have overwritten a slot it names. A cold map
    // makes the replay's resolver upload the read set again from the host-tier window, whose
    // bytes are authoritative.
    void reset_replay_state(cudaStream_t stream);
    // Debug/full-state arm: snapshot and restore the whole streamed-QSA device state per layer -
    // the residency map arrays AND the slot payloads (n_slots x block_bytes each). Used to test
    // whether the cold-map reset leaves a correctness gap; 16-byte aligned per array, same order.
    [[nodiscard]] std::size_t replay_snapshot_bytes() const noexcept;
    void copy_replay_snapshot_to(void* destination, cudaStream_t stream) const;
    void copy_replay_snapshot_from(const void* source, cudaStream_t stream);
    // Debug arm (NINFER_O1_INDEX_STATE): the QSA index planes - leaf index keys + scales (mapped
    // host memory when host_leaf) and the coarse-index superblock keys + scales (device) - which
    // the prepare kernel writes at 4-token / 16-token block boundaries.
    [[nodiscard]] std::size_t index_snapshot_bytes() const noexcept;
    void copy_index_snapshot_to(void* destination, cudaStream_t stream) const;
    void copy_index_snapshot_from(const void* source, cudaStream_t stream);

    // Tier checkpoint sidecar (Q54 streamed): ONE table row's streamed state for the first
    // `blocks` 4-token blocks (blocks = ceil(frontier / 4)) - the host-authoritative K/V blocks and
    // the QSA index planes (leaf keys/scales, coarse keys/scales) of that row. The device residency
    // map and slot payloads are NOT included: a checkpoint restore lands in a fresh address/row and
    // the resolver rebuilds them from these host blocks (the O1 replay experiments showed a cold
    // map plus correct host/index state reproduces the eager result). Index bytes: per layer, leaf
    // keys -> leaf scales -> coarse keys -> coarse scales, 16-byte aligned per piece. K/V bytes:
    // per layer, `blocks` blocks in global-block order (block g of the row is global
    // row * blocks_per_row + g). Blocks beyond the frontier are not included.
    [[nodiscard]] std::size_t checkpoint_row_kv_bytes(std::uint32_t blocks) const noexcept;
    [[nodiscard]] std::size_t checkpoint_row_index_bytes(std::uint32_t blocks) const noexcept;
    // K/V: destination/source is plain host memory. The host tier is flushed block by block first
    // (the pinned window may be the only up-to-date copy); restore writes the backing block and
    // the pinned window when mapped.
    void copy_checkpoint_row_kv_to(std::uint32_t row, std::uint32_t blocks, void* destination);
    void copy_checkpoint_row_kv_from(std::uint32_t row, std::uint32_t blocks, const void* source);
    void copy_checkpoint_row_index_to(std::uint32_t row, std::uint32_t blocks, void* destination,
                                      cudaStream_t stream) const;
    void copy_checkpoint_row_index_from(std::uint32_t row, std::uint32_t blocks,
                                        const void* source, cudaStream_t stream);

private:
    std::vector<std::unique_ptr<QsaStreamLayerRuntime>> layers_;
    std::int64_t blocks_per_row_ = 0;
    std::uint64_t block_bytes_ = 0;
    std::int64_t n_blocks_ = 0;
    std::uint64_t index_rows_ = 0;
    std::uint64_t index_blocks_ = 0;
    std::uint32_t index_max_concurrency_ = 0;
    std::uint32_t index_active_lanes_ = 0;
    std::uint32_t index_loop_passes_ = 0;
    std::int32_t n_slots_ = 0;
    KvCacheStorage storage_ = KvCacheStorage::BFloat16;
    std::int32_t kv_heads_ = 0;
    bool device_resident_ = false;
    bool pageable_host_tier_ = false;
    // task-37: SSD-tier backing plan captured at construction for stats/logging.
    ninfer::runtime::SsdDirSource ssd_dir_source_ = ninfer::runtime::SsdDirSource::temp;
    std::string ssd_dir_;
    std::uint64_t ssd_requested_bytes_ = 0;
    std::uint64_t ssd_headroom_bytes_ = ninfer::runtime::kSsdTierHeadroomBytes;
    std::uint64_t ssd_free_bytes_ = 0;
    bool ssd_free_known_ = false;
    std::uint64_t ssd_spill_reserved_bytes_ = 0;
    ninfer::runtime::SsdReason ssd_plan_reason_ = ninfer::runtime::SsdReason::none;
};

// task-66: streamed QSA Tree-16 accept commit for one indexed layer. Commits the accepted tree
// path into the persistent stream authority: pins and marks dirty the target 4-token blocks of the
// tiered host window, writes the accepted K/V into the stream block layout (host authority +
// device-slot write-through), writes the stream leaf/coarse index planes and the persistent raw
// tail state. `layer` is the compact attention ordinal (qsa_mix fidx / qsa_tail_layer index).
// BF16 requires per-row column scratch pointers already offset to this layer (rows[b].kv_k/kv_v +
// layer*kv_layer_stride_bytes) in kv_k_rows/kv_v_rows; rk4v4 ignores them (uses the staged
// quantized cells from verify).
// `before`/`after` are the persistent tail state views at the source/destination state slots.
// Returns false when the layer is not a streamed QSA layer or the QSA tree scratch does not match.
// task-89 (Tree-16 verify rectangle trim): `columns` is the active verify width W of the round
// (W = T = k+1 untrimmed, or the EV-selected T < k+1 under the trim; batch == 1 only). It must
// equal qsa_tree16_stream_info().columns, which follows the most recent
// qsa_tree16_acquire_scratch(columns = W) call; the scratch view, the gathered KV columns, the
// path row stride and the leaf/tail commit kernels all use this same W. For BF16 the per-row
// kv_k_rows/kv_v_rows pointers stay offset by the capacity `kv_layer_stride_bytes`, and each
// layer's first W columns are contiguous, so the stride change does not affect addressing. For
// batch > 1 the caller keeps the untrimmed width k+1 (path row stride = columns).
struct QsaStreamTreeCommitArgs {
    const std::int32_t* path = nullptr;            // device [batch][columns] row-major (W)
    const std::int32_t* licensed_counts = nullptr; // device [batch]
    const std::int32_t* table_rows = nullptr;      // device [batch]
    int columns = 0;                               // active verify width W (== info.columns)
    void* const* kv_k_rows = nullptr;
    void* const* kv_v_rows = nullptr;
    std::size_t kv_layer_stride_bytes = 0;
    ops::QsaTailStateView before = {};
    ops::QsaTailStateView after = {};
};
[[nodiscard]] bool qsa_stream_tree_commit(QsaStreamRuntime& runtime, int layer,
                                          const QsaStreamTreeCommitArgs& args,
                                          cudaStream_t stream);

} // namespace ninfer::models::text_arch
