#pragma once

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
class KvStreamHostTier {
public:
    KvStreamHostTier(std::uint64_t n_blocks, std::uint64_t block_bytes,
                     std::uint64_t window_blocks = 0);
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
    // Backing mode: >=512 MiB backings are a temp-file mapping (SSD, OS page cache provides the
    // RAM-resident part) unless NINFER_QSA_HOST_TIER_FILE=0; smaller ones are plain malloc.
    // NINFER_QSA_HOST_TIER_DIR (UTF-8, must exist) overrides the directory; unset keeps the OS
    // temp directory. backing_file_path() is empty when backing_is_file() is false.
    [[nodiscard]] bool backing_is_file() const noexcept { return backing_mapped_; }
    [[nodiscard]] const std::string& backing_file_path() const noexcept {
        return backing_path_;
    }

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

    // Copy a mapped block's pinned bytes back to pageable backing (keeps the mapping).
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
    // allocation fails; a target above n_blocks is clamped, zero is refused.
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
    // caches reset.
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
};

} // namespace ninfer::ops::detail::qsa
