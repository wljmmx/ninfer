#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <cuda_runtime.h>

namespace ninfer::ops::detail::qsa {

// One per-CTA host paging mailbox in mapped pinned memory. GPU upload workers set block and
// state=1, then spin until the CPU pager writes slot and state=2. state returns to 0 after the
// worker consumed the response. The host pager thread polls all mailboxes.
struct KvStreamPageRequest {
    volatile std::int32_t state;
    volatile std::int32_t block;
    volatile std::int32_t slot;
    volatile std::int32_t reserved;
};

// Phase A scaffold for the 1m host-KV architecture.
//
// The existing KvStreamHostPool allocates one pinned UVA allocation for every possible
// 4-token block of every table row (up to 43.5 GiB for c8/1m), which fails on a 64 GiB
// host and pressures the host expert tier on c4/1m.  This class separates:
//   * a pageable backing store for all blocks (CPU pointer), from
//   * a bounded pinned/UVA working window (window_blocks x block_bytes), plus
//   * a global block -> window slot table and its device mirror.
//
// It is deliberately not wired into prepare/upload/sparse kernels yet.  Those callers still
// need device-staged prepare and host-driven upload; the class is the first testable Phase A
// building block (mapping, eviction/flush, device table publication).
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
    [[nodiscard]] KvStreamPageRequest* page_requests_device() const noexcept {
        return requests_device_;
    }
    [[nodiscard]] bool demand_paging_enabled() const noexcept { return demand_enabled_; }

    // Ensure global is in the pinned window.  A victim is flushed to its backing block and its
    // table entry is cleared; the requested block is copied from backing into the window.
    [[nodiscard]] std::int32_t pin_block(std::uint64_t global);
    [[nodiscard]] std::int32_t slot_of(std::uint64_t global) const noexcept;
    void mark_dirty_global(std::uint64_t global) noexcept;
    [[nodiscard]] std::uint64_t free_slots() const noexcept {
        return window_blocks_ - pinned_count_;
    }

    // Copy a mapped block's pinned bytes back to pageable backing (keeps the mapping).
    void flush_block(std::uint64_t global);
    void flush_all();

    // Copy the CPU slot table to the device mirror used by future streamed kernels.
    void publish_mapping();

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
    struct Pager;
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
    std::uint8_t* window_host_ = nullptr;
    std::uint8_t* window_device_ = nullptr;
    std::int32_t* slot_table_host_ = nullptr;
    std::int32_t* slot_table_device_ = nullptr;
    std::int32_t* slot_block_ = nullptr;
    std::uint8_t* slot_dirty_ = nullptr;
    std::uint64_t clock_ = 0;
    std::uint64_t pinned_count_ = 0;
    KvStreamPageRequest* requests_host_ = nullptr;
    KvStreamPageRequest* requests_device_ = nullptr;
    std::unique_ptr<Pager> pager_;
    bool demand_enabled_ = false;
    std::uint32_t pager_idle_us_ = 50;
    std::uint32_t pager_prefetch_blocks_ = 1;
};

} // namespace ninfer::ops::detail::qsa
