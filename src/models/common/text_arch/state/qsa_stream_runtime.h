#pragma once

#include "core/paged_kv_storage.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::ops::detail::qsa {
class KvStreamHostPool;
class KvStreamDeviceState;
class KvStreamHostTier;
} // namespace ninfer::ops::detail::qsa

namespace ninfer::models::text_arch {

// One indexed QSA layer's streamed-KV authority. The host pool is the full 4-token-block KV store,
// the device state owns the residency map plus resident slots, and direct_index is the GPU-resident
// index-key plane [global block][128 BF16] consumed by the streamed indexer.
struct QsaStreamLayerRuntime {
    QsaStreamLayerRuntime(std::uint64_t n_blocks, std::int32_t n_slots,
                          std::uint64_t block_bytes, bool tiered = false,
                          std::uint64_t tier_window_blocks = 0);
    ~QsaStreamLayerRuntime();

    QsaStreamLayerRuntime(const QsaStreamLayerRuntime&) = delete;
    QsaStreamLayerRuntime& operator=(const QsaStreamLayerRuntime&) = delete;

    std::unique_ptr<ops::detail::qsa::KvStreamHostPool> host;
    std::unique_ptr<ops::detail::qsa::KvStreamHostTier> host_tier;
    std::unique_ptr<ops::detail::qsa::KvStreamDeviceState> state;
    std::uint8_t* index_keys = nullptr;
    float* index_key_scales = nullptr;
    std::uint8_t index_key_bits = 0; // 0 = BF16, 8 = int8, 4 = packed int4
    bool index_keys_host = false;    // leaf key plane lives in mapped pinned host memory
    bool index_key_scales_host = false;
    std::uint8_t* index_coarse_keys = nullptr;
    float* index_coarse_scales = nullptr;
    bool index_coarse_host = false; // coarse plane in mapped pinned host memory (opt-in)
    [[nodiscard]] bool tiered() const noexcept { return host_tier != nullptr; }
};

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
                     std::int32_t kv_heads, KvCacheStorage storage, std::int32_t table_rows);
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
    [[nodiscard]] KvCacheStorage storage() const noexcept { return storage_; }
    [[nodiscard]] std::int32_t kv_heads() const noexcept { return kv_heads_; }

    [[nodiscard]] QsaStreamLayerRuntime& layer(std::uint32_t index);
    [[nodiscard]] const QsaStreamLayerRuntime& layer(std::uint32_t index) const;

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

private:
    std::vector<std::unique_ptr<QsaStreamLayerRuntime>> layers_;
    std::int64_t blocks_per_row_ = 0;
    std::uint64_t block_bytes_ = 0;
    std::int64_t n_blocks_ = 0;
    std::int32_t n_slots_ = 0;
    KvCacheStorage storage_ = KvCacheStorage::BFloat16;
    std::int32_t kv_heads_ = 0;
};

} // namespace ninfer::models::text_arch
