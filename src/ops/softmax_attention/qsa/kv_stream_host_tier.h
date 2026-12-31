#pragma once

#include "runtime/engine/ssd_tier_policy.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace ninfer::ops::detail::qsa {

// task-18: outcome of a runtime pinned-window rebuild (KvStreamHostTier::resize_window).
struct KvStreamHostWindowResize {
    std::uint64_t before_blocks  = 0;
    std::uint64_t after_blocks   = 0;
    std::uint64_t retained_blocks = 0; // mappings copied into the new window unchanged
    std::uint64_t flushed_blocks  = 0; // mappings that no longer fit, flushed to backing
};

// task-18: process-wide epoch bumped by every successful runtime window rebuild. Consumers that
// cache window-derived state (the incremental pin-prefix cache in decode.cpp) compare it with
// their last-seen value and drop that cache when it moves: the host_tier object identity does
// not change on a resize, so pointer identity alone cannot invalidate them.
[[nodiscard]] std::uint64_t qsa_host_tier_window_epoch() noexcept;

// task-37: unified SSD-tier backing plan for the QSA host tier, computed once by QsaStreamRuntime
// BEFORE any layer is constructed (total logical capacity = layers * n_blocks * block_bytes).
//
// The old code checked each layer file independently (`free >= this layer + 2 GiB`). That works
// for fixed-length files because each SetEndOfFile consumes free space, but it is not enough with
// sparse files (creation does not consume free space) and it does not account for a legacy spill
// store planned later on the same volume. This plan:
//   * resolves the directory through runtime/engine/ssd_tier_policy.h (legacy
//     NINFER_QSA_HOST_TIER_DIR > NINFER_TIER_SSD_DIR > OS temp; run subdirectory layout for the
//     unified/temp roots; legacy explicit dir keeps the historical flat layout);
//   * validates/creates the directory (legacy explicit dirs must already exist; unified/temp run
//     subdirectories are created);
//   * reserves the total worst-case logical capacity with policy=required against the volume
//     quota (shared 2 GiB headroom), including an explicit NINFER_KV_SPILL_MB reservation when it
//     targets the same volume (explicit capacity has priority over the required QSA store);
//   * decides the sparse opt-in (NINFER_QSA_HOST_TIER_SPARSE=1 only; default OFF);
//   * reports a refusal with the policy reason and a message containing "backing" (so the
//     QsaStreamRuntime window-halving retry does not loop on a backing failure).
struct KvStreamHostTierBackingPlan {
    bool requested = false; // file-backed QSA host tier applies (large geometry + file backing on)
    bool ok = true;
    ninfer::runtime::SsdReason reason = ninfer::runtime::SsdReason::none;
    std::string detail; // human-readable refusal when !ok
    std::string root;
    std::string directory;
    ninfer::runtime::SsdDirSource dir_source = ninfer::runtime::SsdDirSource::temp;
    bool sparse_requested = false;
    std::uint64_t requested_bytes = 0;
    std::uint64_t granted_bytes = 0;
    std::uint64_t free_bytes = 0;
    bool free_known = false;
    std::uint64_t headroom_bytes = ninfer::runtime::kSsdTierHeadroomBytes;
    std::uint64_t usable_bytes = 0;
    std::uint64_t available_bytes = 0;
    std::uint64_t shortfall_bytes = 0;
    bool spill_reserved = false;
    std::uint64_t spill_reserved_bytes = 0;
};

[[nodiscard]] KvStreamHostTierBackingPlan
plan_kv_stream_host_tier_backing(std::uint64_t n_blocks, std::uint64_t block_bytes,
                                 std::uint64_t layers);

// Phase A scaffold for the 1m host-KV architecture.
//
// The existing KvStreamHostPool allocates one pinned UVA allocation for every possible
// 4-token block of every table row (up to 43.5 GiB for c8/1m), which fails on a 64 GiB
// host and pressures the host expert tier on c4/1m.  This class separates:
//   * a pageable backing store for all blocks (CPU pointer), from
//   * a bounded pinned/UVA working window (window_blocks x block_bytes), plus
//   * a global block -> window slot table and its device mirror.
//
// Demand paging is a batch protocol owned by the single scheduling thread: the GPU resolver
// writes its miss list into mapped pinned memory, the host reads it after one stream
// synchronization, pins the misses in batches, and one upload-range kernel per batch copies
// them into the device slots. A window-release CUDA event guards slot reuse: host pinning must
// only evict a victim after the last kernel that read the window has completed. The old
// per-block CTA mailbox / background pager thread is gone.
//
// task-37: the file-backed backing store is wired to runtime/engine/ssd_tier_policy.h.
//   * directory: legacy NINFER_QSA_HOST_TIER_DIR (flat, must exist) > NINFER_TIER_SSD_DIR
//     (<root>/ninfer-run-<pid>/qsa) > OS temp (same run layout);
//   * logical admission: QsaStreamRuntime plans the total of all layers before constructing any
//     layer and passes SsdConfig{preplanned=true}. A standalone construction (tests, other
//     callers) still checks its single file against the same quota policy;
//   * sparse: opt-in NINFER_QSA_HOST_TIER_SPARSE=1 only. FSCTL_SET_SPARSE is issued BEFORE
//     SetEndOfFile so the full logical length is set on a sparse file and clusters are allocated
//     only as the host flush path writes. FSCTL failure falls back to the fixed layout. Default
//     OFF keeps the historical fixed SetLength behaviour;
//   * pre-write growth check: with sparse backing every host write into the mapping (dirty victim
//     flush, flush_block, flush_all, resize eviction flush, write_backing_block) reserves the
//     first-write bytes through runtime::check_ssd_growth() against the volume free space minus
//     the shared 2 GiB headroom. A refusal keeps the dirty bytes in the pinned window and throws
//     (std::runtime_error) without writing or evicting; callers never observe stale/zero backing;
//   * stats: ssd_stats()/ssd_counters() expose logical/allocated/written bytes, sparse mode,
//     directory/source, growth refusals and backing read/write counters.
class KvStreamHostTier {
public:
    // task-37: SSD-tier configuration handed down by QsaStreamRuntime. When preplanned the
    // callback-less constructor skips its own directory resolution and single-store admission
    // (the caller already planned the total logical capacity and created the run directories).
    struct SsdConfig {
        bool preplanned = false;
        std::string directory; // UTF-8, existing, used when preplanned
        bool sparse_requested = false;
        ninfer::runtime::SsdDirSource dir_source = ninfer::runtime::SsdDirSource::temp;
    };

    KvStreamHostTier(std::uint64_t n_blocks, std::uint64_t block_bytes,
                     std::uint64_t window_blocks = 0, const SsdConfig* ssd = nullptr);
    ~KvStreamHostTier();
    KvStreamHostTier(const KvStreamHostTier&) = delete;
    KvStreamHostTier& operator=(const KvStreamHostTier&) = delete;
    KvStreamHostTier(KvStreamHostTier&&) noexcept;
    KvStreamHostTier& operator=(KvStreamHostTier&&) noexcept;

    [[nodiscard]] std::uint64_t n_blocks() const noexcept { return n_blocks_; }
    [[nodiscard]] std::uint64_t block_bytes() const noexcept { return block_bytes_; }
    [[nodiscard]] std::uint64_t window_blocks() const noexcept { return window_blocks_; }
    [[nodiscard]] std::uint64_t backing_bytes() const noexcept { return n_blocks_ * block_bytes_; }
    [[nodiscard]] std::uint64_t window_bytes() const noexcept {
        return window_blocks_ * block_bytes_;
    }
    // Backing mode: >=512 MiB backings are a temp/SSD file mapping unless NINFER_QSA_HOST_TIER_FILE=0;
    // smaller ones are plain malloc. backing_file_path() is empty when backing_is_file() is false.
    [[nodiscard]] bool backing_is_file() const noexcept { return backing_mapped_; }
    [[nodiscard]] const std::string& backing_file_path() const noexcept {
        return backing_path_;
    }

    // task-37: SSD-tier backing facts for logs and /control/state.tiers.ssd.
    [[nodiscard]] bool backing_is_ssd_file() const noexcept { return file_backed_; }
    [[nodiscard]] bool backing_sparse() const noexcept { return backing_sparse_; }
    [[nodiscard]] std::uint64_t ssd_logical_capacity_bytes() const noexcept {
        return logical_capacity_bytes_;
    }
    // Physical allocation of the backing file: the full logical capacity for the fixed layout,
    // the NTFS allocation size (GetFileInformationByHandleEx) for a sparse file, 0 for malloc.
    [[nodiscard]] std::uint64_t backing_allocated_bytes() const;
    [[nodiscard]] ninfer::runtime::SsdStoreStats ssd_stats() const;
    [[nodiscard]] ninfer::runtime::SsdCounters ssd_counters() const;

    // Pageable authority.  CPU code may read/write blocks that are currently unmapped.
    [[nodiscard]] std::uint8_t* backing_block(std::uint64_t global) noexcept;
    [[nodiscard]] const std::uint8_t* backing_block(std::uint64_t global) const noexcept;

    // Pinned/UVA window.  window_block returns the CPU view; device_window_base is the UVA
    // device pointer corresponding to slot 0 (+slot*block_bytes).  Callers must publish the
    // mapping after pin_block changes before a kernel reads the device table.
    [[nodiscard]] std::uint8_t* window_block(std::uint64_t slot) noexcept;
    [[nodiscard]] const std::uint8_t* window_block(std::uint64_t slot) const noexcept;
    [[nodiscard]] const std::uint8_t* window_device_base() const noexcept;
    [[nodiscard]] const std::int32_t* device_slot_table() const noexcept;
    [[nodiscard]] bool demand_paging_enabled() const noexcept { return demand_enabled_; }
    [[nodiscard]] std::uint32_t pager_batch_blocks() const noexcept {
        return pager_batch_blocks_;
    }

    // Ensure global is in the pinned window.  A victim is flushed to its backing block when it is
    // marked dirty (mark_dirty_global / mark_all_mapped_dirty), and its table entry is cleared;
    // the requested block is copied from backing into the window. Every writer that reaches the
    // window through its mapped device pointer (qsa prepare does) must mark the written blocks
    // dirty: an unmarked victim is treated as read-only and its window bytes are dropped.
    // With sparse backing, a dirty flush that the growth check refuses throws and leaves the
    // victim mapped and dirty (no data loss); pin_block/pin_blocks propagate that failure.
    [[nodiscard]] std::int32_t pin_block(std::uint64_t global);
    // Pin an arbitrary batch of distinct blocks. If the window does not have enough free slots
    // the previous upload kernels must have released the slots: wait for the recorded
    // window-release event (or synchronize `stream` when no event was recorded yet) before
    // evicting victims. This is the host side of the mapped miss-list batch pager.
    void pin_blocks(const std::uint64_t* globals, std::size_t count,
                    cudaStream_t stream = nullptr);
    [[nodiscard]] std::int32_t slot_of(std::uint64_t global) const noexcept;
    void mark_dirty_global(std::uint64_t global) noexcept;
    // Mark every currently mapped window slot dirty. Fallback for a kernel writer that cannot
    // name its blocks on the host; the next eviction then flushes the whole mapped set.
    void mark_all_mapped_dirty() noexcept;
    [[nodiscard]] std::uint64_t free_slots() const noexcept {
        return window_blocks_ - pinned_count_;
    }

    // Copy a mapped block's pinned bytes back to pageable backing (keeps the mapping). With a
    // sparse backing whose growth check refuses, throws before writing; the window bytes stay.
    void flush_block(std::uint64_t global);
    void flush_all();

    // task-18 runtime resize: rebuild the pinned UVA window at a new block count while preserving
    // every mapped block. Blocks that no longer fit are copied to the pageable backing authority
    // first (unconditionally - a kernel write through the mapped window is not always marked
    // dirty); retained mappings keep their slot index and bytes. The slot table (n_blocks-sized)
    // and the backing store are not reallocated, but window_device_base() changes whenever the
    // size changes, so the caller must release any captured graph that baked the old pointer.
    // Idle contract: this synchronizes the device before freeing the old window; no kernel or
    // capture may be using the tier concurrently. Throws without changing state when the new
    // allocation fails or a sparse-backing flush reservation is refused. A target above n_blocks
    // is clamped, zero is refused.
    [[nodiscard]] KvStreamHostWindowResize resize_window(std::uint64_t new_window_blocks);

    // Copy the CPU slot table to the device mirror used by future streamed kernels.
    void publish_mapping();

    // Idle graph-recapture helper: flush every mapped window block to its backing store and drop
    // all window->global slot mappings. A capture dry run pins its representative prefixes through
    // this tier; with the window full of real request blocks it would have to evict, and eviction
    // waits on a stream event / synchronises the stream inside capture (both illegal there).
    // After this call the window is empty (as at startup) and the next resolver/pre-pin re-reads
    // the blocks from the backing store on demand. The caller must have device-synchronized: no
    // kernel may still read the window. Bumps qsa_host_tier_window_epoch() so incremental host pin
    // caches reset. A sparse-backing growth refusal throws before any mapping is dropped.
    void drop_window_mappings();

    // Window-release fence. Record after the last kernel that reads this tier's pinned window;
    // wait before host pinning needs to evict a mapped slot. Both are host-thread calls; the
    // event belongs to one stream and the caller must use that same stream throughout.
    void record_window_release(cudaStream_t stream);
    void wait_window_release(cudaStream_t stream);

    // Phase B helper: host-driven upload of selected blocks into device slots.  Each global block
    // is pinned (evicting/flushing a window victim if needed), then an async H2D copy is queued
    // from its pinned window slot to device_slots[slot].  count must fit in the pinned window;
    // the caller must not call pin_block/flush while the queued copies are still in flight.
    void upload_blocks_to_device(const std::uint64_t* globals, const std::int32_t* slots,
                                 std::size_t count, std::uint8_t* device_slots,
                                 cudaStream_t stream = nullptr);

    // Test/setup helper: seed a backing block.  If the block is already pinned the caller should
    // write window_block instead; this helper updates both views for convenience.
    void write_backing_block(std::uint64_t global, const std::uint8_t* bytes);

private:
    [[nodiscard]] std::uint32_t allocate_slot();
    void release_slot(std::uint32_t slot);
    void reset();
    // Sparse backing growth gate (task-37): reserve the first-write bytes of `count` blocks for
    // the file mapping. No-op for malloc-backed or fixed-layout tiers. Throws after logging and
    // counting when runtime::check_ssd_growth refuses; the caller must not have written yet.
    void reserve_backing_growth(const std::uint64_t* globals, std::size_t count, const char* what);
    // Marks the blocks as written to the backing file and accounts their first-write bytes.
    // Must be called after the copies of a successful reserve_backing_growth() completed.
    void commit_backing_written(const std::uint64_t* globals, std::size_t count) noexcept;
    [[nodiscard]] bool backing_block_written(std::uint64_t global) const noexcept;
    void mark_backing_block_written(std::uint64_t global) noexcept;

    std::uint64_t n_blocks_    = 0;
    std::uint64_t block_bytes_ = 0;
    std::uint64_t window_blocks_ = 0;
    std::uint8_t* backing_ = nullptr;
    void* backing_mapping_ = nullptr;
    void* backing_file_ = nullptr;
    bool backing_mapped_ = false;
    std::string backing_path_;
    std::uint8_t* window_host_ = nullptr;
    std::uint8_t* window_device_ = nullptr;
    std::int32_t* slot_table_host_ = nullptr;
    std::int32_t* slot_table_device_ = nullptr;
    std::int32_t* slot_block_ = nullptr;
    std::uint8_t* slot_dirty_ = nullptr;
    std::uint64_t clock_ = 0;
    std::uint64_t pinned_count_ = 0;
    bool demand_enabled_ = false;
    std::uint32_t pager_batch_blocks_ = 8192;
    cudaEvent_t window_release_ = nullptr;
    bool window_release_pending_ = false;
    // Slot-protection marks for a single pin_blocks() call: a victim chosen while making room
    // must never be a block of the same incoming batch (that block would silently lose its
    // mapping before the upload kernel reads it).
    std::vector<std::uint64_t> slot_guard_;
    std::uint64_t pin_epoch_ = 0;

    // task-37: SSD-tier backing state.
    bool file_backed_ = false;          // a Windows file mapping owns backing_ (not malloc)
    bool backing_sparse_ = false;       // FSCTL_SET_SPARSE succeeded and sparse is active
    ninfer::runtime::SsdGrowthMode growth_mode_ = ninfer::runtime::SsdGrowthMode::fixed_on_create;
    ninfer::runtime::SsdDirSource ssd_dir_source_ = ninfer::runtime::SsdDirSource::temp;
    std::string ssd_root_;
    std::string ssd_dir_;
    std::uint64_t logical_capacity_bytes_ = 0; // granted worst-case logical capacity of this file
    std::uint64_t allocated_bytes_ = 0;        // tracked physical growth (sparse first writes)
    std::uint64_t last_free_bytes_ = 0;
    bool last_free_known_ = false;
    ninfer::runtime::SsdReason last_growth_reason_ = ninfer::runtime::SsdReason::none;
    std::uint64_t growth_refusals_ = 0;
    std::uint64_t backing_reads_ = 0;
    std::uint64_t backing_writes_ = 0;
    std::uint64_t backing_bytes_read_ = 0;
    std::uint64_t backing_bytes_written_ = 0;
    // One bit per global block: has this block ever been copied into the sparse backing file?
    // First-write accounting is what makes check_ssd_growth see real physical growth; rewrites of
    // an already allocated block add nothing. Empty for fixed/malloc backings.
    std::vector<std::uint64_t> written_bitmap_;
};

} // namespace ninfer::ops::detail::qsa
