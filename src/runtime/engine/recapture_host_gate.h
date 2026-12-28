#pragma once

// task-90: host-physical preflight for graph recapture / deferred recapture retries.
//
// Graph recapture warm runs allocate host staging/checkpoint/graph-metadata buffers while the
// host context may already hold ~25 GiB of lazily pinned pages (and 4x long prompts may keep
// large LMCache/state sidecars). Before releasing graphs or retrying a deferred recapture, keep
// at least the 4 GiB host admission reserve available. UINT64_MAX means the platform cannot
// report available physical memory and must not refuse (same convention as
// EngineCore::available_physical_bytes()). Pure host logic so tests can drive every branch.

#include <cstdint>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ninfer::runtime {

// Same value as EngineCore::kHostAdmissionReserveBytes: the host admission headroom that must
// remain available for the KV/state/checkpoint path. Kept here so model-layer recapture can run
// the same preflight without depending on EngineCore.
inline constexpr std::uint64_t kRecaptureHostReserveBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;

[[nodiscard]] inline constexpr bool
recapture_host_headroom_ok_for(std::uint64_t available_bytes,
                               std::uint64_t reserve_bytes) noexcept {
    return available_bytes == UINT64_MAX || available_bytes >= reserve_bytes;
}

[[nodiscard]] inline std::uint64_t host_available_physical_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (::GlobalMemoryStatusEx(&status) != 0) { return status.ullAvailPhys; }
#endif
    return UINT64_MAX;
}

[[nodiscard]] inline bool recapture_host_headroom_ok_now(
    std::uint64_t reserve_bytes = kRecaptureHostReserveBytes,
    std::uint64_t* available_out = nullptr) noexcept {
    const std::uint64_t available = host_available_physical_bytes();
    if (available_out != nullptr) { *available_out = available; }
    return recapture_host_headroom_ok_for(available, reserve_bytes);
}

} // namespace ninfer::runtime
