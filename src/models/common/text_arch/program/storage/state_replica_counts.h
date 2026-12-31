#pragma once

#include <cstdint>

namespace ninfer::models::text_arch {

// task-35: observable StateImage replica lifecycle. Every StateImage object is either a live lane
// state (ActiveMutable) or a checkpoint state (CheckpointImmutable) and carries a Device replica
// (VRAM), a Host replica (RAM) or both. The cleanup logs speak of "host-backed checkpoint device
// replicas" (Both: the Device copy is redundant because Host stays authoritative) and
// "unreferenced DeviceOnly checkpoints" (VRAM only; dropping the record loses the prefix). Until
// now those were only transient per-call integers; this snapshot makes current occupancy and the
// cumulative drop counters explicit. Counts only — no policy reads them.
struct StateReplicaCounts {
    std::uint32_t logical_capacity = 0;
    std::uint32_t device_capacity  = 0;
    std::uint32_t device_occupied  = 0;
    // Live lane states.
    std::uint32_t active_device_states = 0;  // ActiveMutable with a Device replica
    std::uint32_t active_host_replicas = 0;  // ActiveMutable with a Host replica (fork/backup)
    // Retained checkpoint states, by the replicas they hold right now.
    std::uint32_t host_backed_checkpoints = 0;  // CheckpointImmutable with Device + Host ("Both")
    std::uint32_t droppable_host_backed_checkpoints = 0;  // ... and safe to drop the Device replica now
    std::uint32_t device_only_checkpoints = 0;  // CheckpointImmutable with Device only
    std::uint32_t unreferenced_device_only_checkpoints = 0;  // ... only the record owner remains
    std::uint32_t host_only_checkpoints = 0;  // CheckpointImmutable with Host only (Device replica dropped)
    std::uint32_t reserved_or_other     = 0;  // ReservedDestination / replay / booking objects
    // Cumulative lifecycle events (monotone, never reset).
    std::uint64_t host_backed_device_replicas_dropped    = 0;  // Device replica of a Both checkpoint dropped, Host kept
    std::uint64_t device_only_checkpoint_records_dropped = 0;  // DeviceOnly checkpoint record owner released
};

namespace detail {

enum class StateImageRole : std::uint8_t {
    Free,
    ActiveMutable,
    CheckpointImmutable,
    ReservedDestination,
};

// Pure classification step used by StateImageStore::replica_counts(); shared with the host test so
// the meaning of each field is pinned without a Device. The three bools are the eligibility
// predicates the store already computes ("clean" = no source pin, no destination pin, no pending
// replica; `droppable_host_backed` additionally needs both replicas; `unreferenced_device_only`
// additionally needs device-only with exactly the record owner's reference).
inline void tally_state_replica(StateReplicaCounts& counts, StateImageRole role, bool device,
                                bool host, bool droppable_host_backed,
                                bool unreferenced_device_only) noexcept {
    switch (role) {
    case StateImageRole::Free:
        return;
    case StateImageRole::ActiveMutable:
        counts.active_device_states += device ? 1U : 0U;
        counts.active_host_replicas += host ? 1U : 0U;
        if (!device && !host) { ++counts.reserved_or_other; }
        return;
    case StateImageRole::CheckpointImmutable:
        if (device && host) {
            ++counts.host_backed_checkpoints;
            if (droppable_host_backed) { ++counts.droppable_host_backed_checkpoints; }
        } else if (device) {
            ++counts.device_only_checkpoints;
            if (unreferenced_device_only) { ++counts.unreferenced_device_only_checkpoints; }
        } else if (host) {
            ++counts.host_only_checkpoints;
        } else {
            ++counts.reserved_or_other;
        }
        return;
    case StateImageRole::ReservedDestination:
        ++counts.reserved_or_other;
        return;
    }
}

} // namespace detail
} // namespace ninfer::models::text_arch
