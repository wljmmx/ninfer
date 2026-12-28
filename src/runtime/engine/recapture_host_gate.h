#pragma once

// task-91: host-physical diagnostic helper only.
//
// task-90 briefly gated graph recapture on a 4 GiB available-physical reserve. Real runs show the
// host arena / pinned host context normally leave only ~1.8-2.1 GiB available, so that gate
// deferred every recapture and left the engine permanently eager. The task-89 bad allocation was
// StateImage capture-slot exhaustion (`StateImageStore::reserve_reset` returning nullopt ->
// explicit `throw std::bad_alloc()` in graphs.cpp), not host physical OOM. The slot gate/cleanup
// in EngineCore::try_recapture_deferred_pool_graphs_idle owns the real fix; host availability is
// kept as a diagnostic (never a refusal). Unknown platforms return UINT64_MAX.

#include <cstdint>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ninfer::runtime {

[[nodiscard]] inline std::uint64_t host_available_physical_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (::GlobalMemoryStatusEx(&status) != 0) { return status.ullAvailPhys; }
#endif
    return UINT64_MAX;
}

} // namespace ninfer::runtime
