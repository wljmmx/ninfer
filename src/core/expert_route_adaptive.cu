// Device-side route sampling for layers whose routes are consumed only by a captured graph.
//
// The host-leg resident form (and the precision/q4x resident variants) never need the routing
// ids on the Host. Reading them back with cudaMemcpyAsync + cudaStreamSynchronize is illegal
// inside stream capture, and a per-layer sync would defeat the captured schedule anyway. Count
// into a device table from a kernel recorded in the graph instead; the controller takes a
// snapshot at an idle boundary (one device synchronise + one small D2H copy) and resets it there.
//
// Host-side paths keep using the relaxed atomics in expert_route_adaptive.h; snapshot() merges
// both tables, so callers do not need to know which path sampled a layer.

#include "core/expert_route_adaptive.h"

#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <mutex>

namespace ninfer {
namespace {

constexpr std::size_t kCells = static_cast<std::size_t>(
    expert_route_adaptive_detail::kMaxLayers * expert_route_adaptive_detail::kMaxExperts);
constexpr int kMaxDevices = 16;

std::mutex& table_mutex() noexcept {
    static std::mutex value;
    return value;
}

std::array<std::uint32_t*, kMaxDevices>& tables() noexcept {
    static std::array<std::uint32_t*, kMaxDevices> value{};
    return value;
}

// Caller holds table_mutex(). Returns nullptr when the runtime has no usable device or the
// allocation fails; an unavailable device table degrades to the host-only snapshot.
std::uint32_t* ensure_table_locked(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) { return nullptr; }
    auto*& table = tables()[static_cast<std::size_t>(device)];
    if (table != nullptr) { return table; }
    if (cudaMalloc(&table, kCells * sizeof(std::uint32_t)) != cudaSuccess) {
        table = nullptr;
        (void)cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(table, 0, kCells * sizeof(std::uint32_t)) != cudaSuccess) {
        (void)cudaFree(table);
        table = nullptr;
        (void)cudaGetLastError();
        return nullptr;
    }
    return table;
}

__global__ void adaptive_route_count_kernel(const std::int32_t* __restrict__ ids,
                                           std::uint32_t count, std::uint32_t layer,
                                           std::uint32_t experts,
                                           std::uint32_t* __restrict__ cells) {
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const std::int32_t expert = ids[i];
        if (expert >= 0 && static_cast<std::uint32_t>(expert) < experts) {
            atomicAdd(&cells[static_cast<std::size_t>(layer) *
                                 expert_route_adaptive_detail::kMaxExperts +
                             static_cast<std::uint32_t>(expert)],
                      1U);
        }
    }
}

} // namespace

void expert_route_adaptive_device_prepare() noexcept {
    std::lock_guard<std::mutex> lock(table_mutex());
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    (void)ensure_table_locked(device);
}

bool expert_route_adaptive_device_note(const std::int32_t* route_ids, std::uint32_t count,
                                       std::uint32_t layer, void* stream) noexcept {
    if (route_ids == nullptr || count == 0) { return true; }
    if (layer >= expert_route_adaptive_detail::kMaxLayers) { return true; }
    std::lock_guard<std::mutex> lock(table_mutex());
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    auto* const table = ensure_table_locked(device);
    if (table == nullptr) { return false; }
    auto* const stream_handle = static_cast<cudaStream_t>(stream);
    constexpr std::uint32_t kThreads = 128;
    const std::uint32_t blocks = (count + kThreads - 1U) / kThreads;
    adaptive_route_count_kernel<<<blocks, kThreads, 0, stream_handle>>>(
        route_ids, count, layer, expert_route_adaptive_detail::kMaxExperts, table);
    return cudaPeekAtLastError() == cudaSuccess;
}

void expert_route_adaptive_device_counts(std::uint32_t* counts) noexcept {
    if (counts == nullptr) { return; }
    std::memset(counts, 0, kCells * sizeof(std::uint32_t));
    std::lock_guard<std::mutex> lock(table_mutex());
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    std::uint32_t* table =
        (device >= 0 && device < kMaxDevices) ? tables()[static_cast<std::size_t>(device)] : nullptr;
    if (table == nullptr) { return; }
    // The controller samples at an idle boundary, but the captured round may still be on a
    // non-blocking stream; drain the device before reading the table.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cudaMemcpy(counts, table, kCells * sizeof(std::uint32_t), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        std::memset(counts, 0, kCells * sizeof(std::uint32_t));
        (void)cudaGetLastError();
    }
}

void expert_route_adaptive_device_reset() noexcept {
    std::lock_guard<std::mutex> lock(table_mutex());
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    std::uint32_t* table =
        (device >= 0 && device < kMaxDevices) ? tables()[static_cast<std::size_t>(device)] : nullptr;
    if (table == nullptr) { return; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cudaMemset(table, 0, kCells * sizeof(std::uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

} // namespace ninfer
