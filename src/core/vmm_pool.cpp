#include "core/vmm_pool.h"

#include "core/device_scope.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

[[noreturn]] void fail(CUresult result, const char* operation) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string("vmm_pool: ") + operation + " failed: " +
                             (name != nullptr ? name : "unknown"));
}

void check(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) { fail(result, operation); }
}

CUmemGenericAllocationHandle as_handle(void* handle) {
    return static_cast<CUmemGenericAllocationHandle>(reinterpret_cast<std::uintptr_t>(handle));
}

void* as_opaque(CUmemGenericAllocationHandle handle) {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(handle));
}

} // namespace

VmmPool::VmmPool(Device device, std::size_t capacity_bytes, std::size_t segment_bytes,
                 std::size_t mapped_bytes)
    : device_(device), segment_(segment_bytes) {
    if (capacity_bytes == 0 || segment_bytes == 0) {
        throw std::invalid_argument("vmm_pool requires a nonzero capacity and segment");
    }
    DeviceScope scope(device_);
    check(cuInit(0), "cuInit");
    int index = 0;
    if (cudaGetDevice(&index) != cudaSuccess) { throw std::runtime_error("vmm_pool: no device"); }
    device_ordinal_ = index;

    // The driver only backs ranges that are a multiple of its allocation granularity (2 MiB on
    // sm_89). Round the request up rather than rejecting a caller that sized its pool from free
    // memory, and check the segment so a bad caller fails here instead of inside cuMemCreate.
    CUmemAllocationProp property{};
    property.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    property.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    property.location.id   = device_ordinal_;
    std::size_t granularity = 0;
    check(cuMemGetAllocationGranularity(&granularity, &property, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "cuMemGetAllocationGranularity");
    if (segment_bytes % granularity != 0) {
        throw std::invalid_argument("vmm_pool segment must be a multiple of the " +
                                    std::to_string(granularity) + "-byte allocation granularity");
    }
    capacity_bytes = (capacity_bytes + segment_bytes - 1) / segment_bytes * segment_bytes;
    capacity_      = capacity_bytes;

    // The reservation alignment is 0 (driver's natural allocation granularity). Segment size is a
    // multiple of that granularity but need not be a power of two when a slot-major StateImage
    // descriptor pads a heterogeneous slot block to the VMM granularity.
    check(cuMemAddressReserve(reinterpret_cast<CUdeviceptr*>(&base_), capacity_, 0, 0, 0),
          "cuMemAddressReserve");

    handles_.assign(capacity_ / segment_, nullptr);
    // Map only what the caller asked for; the rest of the reservation stays address space until
    // acquire() backs it. Rounding down keeps `mapped()` a whole number of segments.
    const std::size_t initial =
        mapped_bytes >= capacity_bytes ? capacity_bytes
                                       : mapped_bytes / segment_ * segment_;
    if (initial != 0) { map_range(0, initial); }
    mapped_ = initial;
}

VmmPool::~VmmPool() { destroy(); }

VmmPool::VmmPool(VmmPool&& other) noexcept
    : device_(other.device_), base_(std::exchange(other.base_, nullptr)),
      handles_(std::move(other.handles_)), capacity_(other.capacity_), segment_(other.segment_),
      mapped_(other.mapped_), device_ordinal_(other.device_ordinal_) {
    other.capacity_ = 0;
    other.segment_  = 0;
    other.mapped_   = 0;
}

VmmPool& VmmPool::operator=(VmmPool&& other) noexcept {
    if (this != &other) {
        destroy();
        device_         = other.device_;
        base_           = std::exchange(other.base_, nullptr);
        handles_        = std::move(other.handles_);
        capacity_       = other.capacity_;
        segment_        = other.segment_;
        mapped_         = other.mapped_;
        device_ordinal_ = other.device_ordinal_;
        other.capacity_ = 0;
        other.segment_  = 0;
        other.mapped_   = 0;
    }
    return *this;
}

void VmmPool::map_range(std::size_t offset, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (bytes % segment_ != 0) { throw std::invalid_argument("vmm_pool: partial segment map"); }
    DeviceScope scope(device_);
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = device_ordinal_;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // Each segment owns its own physical allocation: the driver rejects mapping one handle at
    // several addresses, and an independent handle is what makes a segment returnable on its own.
    for (std::size_t done = 0; done < bytes; done += segment_) {
        const auto index = (offset + done) / segment_;
        if (handles_[index] != nullptr) { continue; }
        CUmemAllocationProp property{};
        property.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        property.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        property.location.id   = device_ordinal_;
        CUmemGenericAllocationHandle handle{};
        check(cuMemCreate(&handle, segment_, &property, 0), "cuMemCreate");
        const auto address = reinterpret_cast<CUdeviceptr>(base_) + offset + done;
        check(cuMemMap(address, segment_, 0, handle, 0), "cuMemMap");
        check(cuMemSetAccess(address, segment_, &access, 1), "cuMemSetAccess");
        handles_[index] = as_opaque(handle);
    }
}

void VmmPool::unmap_range(std::size_t offset, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (bytes % segment_ != 0) { throw std::invalid_argument("vmm_pool: partial segment unmap"); }
    DeviceScope scope(device_);
    for (std::size_t done = 0; done < bytes; done += segment_) {
        const auto index = (offset + done) / segment_;
        if (handles_[index] == nullptr) { continue; }
        check(cuMemUnmap(reinterpret_cast<CUdeviceptr>(base_) + offset + done, segment_),
              "cuMemUnmap");
        check(cuMemRelease(as_handle(handles_[index])), "cuMemRelease");
        handles_[index] = nullptr;
    }
}

std::size_t VmmPool::release(std::size_t wanted_bytes, std::size_t keep_mapped_bytes) {
    if (base_ == nullptr || mapped_ == 0) { return 0; }
    const auto floor = std::max<std::size_t>(keep_mapped_bytes, segment_);
    if (mapped_ <= floor) { return 0; }
    auto target = wanted_bytes >= mapped_ ? 0 : mapped_ - wanted_bytes;
    target      = std::max(target, floor);
    target      = target / segment_ * segment_;
    if (target >= mapped_) { return 0; }
    const auto released = mapped_ - target;
    unmap_range(target, released);
    mapped_ = target;
    return released;
}

std::size_t VmmPool::acquire(std::size_t wanted_bytes) {
    if (base_ == nullptr || mapped_ >= capacity_ || wanted_bytes == 0) { return 0; }
    auto target = std::min(capacity_, mapped_ + wanted_bytes);
    target      = std::min(capacity_, (target + segment_ - 1) / segment_ * segment_);
    if (target <= mapped_) { return 0; }
    const auto added = target - mapped_;
    map_range(mapped_, added);
    mapped_ = target;
    return added;
}

void VmmPool::map_segment(std::size_t index) {
    if (base_ == nullptr || index >= handles_.size()) {
        throw std::out_of_range("vmm_pool: segment index is out of range");
    }
    if (handles_[index] != nullptr) { return; }
    map_range(index * segment_, segment_);
    mapped_ += segment_;
}

void VmmPool::unmap_segment(std::size_t index) {
    if (base_ == nullptr || index >= handles_.size()) {
        throw std::out_of_range("vmm_pool: segment index is out of range");
    }
    if (handles_[index] == nullptr) { return; }
    unmap_range(index * segment_, segment_);
    mapped_ -= segment_;
}

bool VmmPool::segment_mapped(std::size_t index) const noexcept {
    return base_ != nullptr && index < handles_.size() && handles_[index] != nullptr;
}

void VmmPool::fill(int byte_value) {
    if (mapped_ == 0) { return; }
    DeviceScope scope(device_);
    if (cudaMemset(base_, byte_value, mapped_) != cudaSuccess) {
        throw std::runtime_error("vmm_pool: cudaMemset failed");
    }
}

std::size_t vmm_allocation_granularity(Device device) {
    DeviceScope scope(device);
    check(cuInit(0), "cuInit");
    int index = 0;
    if (cudaGetDevice(&index) != cudaSuccess) { throw std::runtime_error("vmm_pool: no device"); }
    CUmemAllocationProp property{};
    property.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    property.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    property.location.id   = index;
    std::size_t granularity = 0;
    check(cuMemGetAllocationGranularity(&granularity, &property, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "cuMemGetAllocationGranularity");
    return granularity;
}

void VmmPool::copy_from_host(const void* source, std::size_t count, std::size_t offset) {
    if (count > mapped_ || offset > mapped_ - count) {
        throw std::out_of_range("vmm_pool: copy exceeds the mapped range");
    }
    DeviceScope scope(device_);
    if (cudaMemcpy(static_cast<std::byte*>(base_) + offset, source, count, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        throw std::runtime_error("vmm_pool: cudaMemcpy failed");
    }
}

void VmmPool::copy_to_host(void* destination, std::size_t count, std::size_t offset) const {
    if (count > mapped_ || offset > mapped_ - count) {
        throw std::out_of_range("vmm_pool: copy exceeds the mapped range");
    }
    DeviceScope scope(device_);
    if (cudaMemcpy(destination, static_cast<const std::byte*>(base_) + offset, count,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("vmm_pool: cudaMemcpy failed");
    }
}

void VmmPool::destroy() noexcept {
    if (base_ == nullptr) { return; }
    try {
        DeviceScope scope(device_);
        // Every handle still mapped must be released, not just the prefix: a pool that was partly
        // released and partly re-acquired still owns the segments in between.
        for (std::size_t index = 0; index < handles_.size(); ++index) {
            if (handles_[index] == nullptr) { continue; }
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(base_) + index * segment_, segment_);
            cuMemRelease(as_handle(handles_[index]));
            handles_[index] = nullptr;
        }
        cuMemAddressFree(reinterpret_cast<CUdeviceptr>(base_), capacity_);
    } catch (...) {
    }
    base_     = nullptr;
    capacity_ = 0;
    mapped_   = 0;
}

} // namespace ninfer
