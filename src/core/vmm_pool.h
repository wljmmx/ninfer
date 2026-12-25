#pragma once

#include "core/device.h"

#include <cstddef>
#include <vector>

namespace ninfer {

// port (sm_89): device memory whose physical backing can be handed back to the driver at runtime
// and re-acquired later. The virtual address range is reserved once and stays stable, so offsets
// already handed out by the expert cache remain valid across a release/acquire cycle; only the
// physical segments behind them come and go.
//
// Measured on this machine (Windows 11 / WDDM / sm_89): releasing segments returns the exact bytes
// to the driver, so `cudaMemGetInfo` reports them free again.
//
// Segments are fixed size and mapped independently, so `release` gives back whole segments from the
// top of the range and `acquire` puts them back. Callers must keep their live data below
// `mapped()`.
class VmmPool {
public:
    // `capacity_bytes` is the address-space reservation and the growth ceiling; `mapped_bytes` is
    // how much of it starts backed by physical memory (default: all of it). A pool that will be
    // grown later should pass the live size here: reserving gigabytes of address space and mapping
    // them in one go is what turns a "growth ceiling" into an out-of-memory at startup.
    VmmPool(Device device, std::size_t capacity_bytes, std::size_t segment_bytes,
            std::size_t mapped_bytes = static_cast<std::size_t>(-1));
    ~VmmPool();

    VmmPool(const VmmPool&)            = delete;
    VmmPool& operator=(const VmmPool&) = delete;
    VmmPool(VmmPool&& other) noexcept;
    VmmPool& operator=(VmmPool&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return base_; }
    // Address-space capacity: rounded up to a whole segment and stable for the pool's lifetime.
    [[nodiscard]] std::size_t size() const noexcept { return capacity_; }
    // Physically backed bytes right now (always a multiple of segment_bytes()).
    [[nodiscard]] std::size_t mapped() const noexcept { return mapped_; }
    [[nodiscard]] std::size_t segment_bytes() const noexcept { return segment_; }

    // Unmaps whole segments from the top so that up to `wanted_bytes` are returned, never dropping
    // below `keep_mapped_bytes` and never below one segment. Returns the bytes actually released.
    std::size_t release(std::size_t wanted_bytes, std::size_t keep_mapped_bytes);

    // Maps segments back from the top, up to `wanted_bytes` or the reserved capacity. Returns the
    // bytes added.
    std::size_t acquire(std::size_t wanted_bytes);

    // Sparse segment control for slot-independent reservations (task-39 state images): these do
    // not assume a mapped prefix. `map_segment` backs one fixed-size segment if it is not already
    // mapped; `unmap_segment` returns it to the driver. `mapped()` remains the total physically
    // backed bytes. Existing prefix callers (expert pool) keep using acquire/release unchanged.
    void map_segment(std::size_t index);
    void unmap_segment(std::size_t index);
    [[nodiscard]] bool segment_mapped(std::size_t index) const noexcept;
    [[nodiscard]] std::size_t segment_count() const noexcept { return handles_.size(); }

    // Both require the range to be mapped.
    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t offset = 0) const;

private:
    void map_range(std::size_t offset, std::size_t bytes);
    void unmap_range(std::size_t offset, std::size_t bytes);
    void destroy() noexcept;

    Device device_{};
    void* base_           = nullptr;
    // One physical allocation per segment; nullptr means that segment is not mapped. Segments are
    // released from the top down, so the mapped ones are exactly handles_[0 .. mapped_/segment).
    std::vector<void*> handles_;
    std::size_t capacity_ = 0;
    std::size_t segment_  = 0;
    std::size_t mapped_   = 0;
    int device_ordinal_   = 0;
};

// Driver allocation granularity for pinned device VMM (queried, never hard-coded).
[[nodiscard]] std::size_t vmm_allocation_granularity(Device device);

} // namespace ninfer
