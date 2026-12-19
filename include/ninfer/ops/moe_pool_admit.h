#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace ninfer::ops {

// Graph-native pool admission prototype (NINFER_POOL_ADMIT, with NINFER_CPU_DOORBELL_GRAPH).
//
// The eager `ensure_split()` decode path on the static_placement form keeps a fixed core set of
// experts per run and admits this step's routed experts into it, swapping out the coldest
// non-routed tail member when the set is full (`static_set_[index]`, admission loop around
// expert_stream.cpp 5418-5505). That decision is host code driven by route ids; a captured body
// cannot run it, so the pool set (and through it the addressable mask / offsets) went stale.
//
// This kernel is the device-side admission step: per bank it owns `set` (capacity entries, coldest
// last), `set_size`, and a `chosen` membership array; it reads this step's route ids and performs
// the same admit/evict loop as the host. It does not yet do the seat/slot assignment that follows
// (ExpertCache::set_resident_experts) - this is the first half of the graph-native install.
struct MoePoolAdmitState {
    std::uint32_t* set;      // [count] current set, coldest at the tail
    std::uint32_t* set_size; // [1] number of valid entries
    std::uint8_t* chosen;    // [count] membership flags (0/1)
    std::int32_t* ids;       // [max_ids] scratch: the route ids last read (validation readback)
};

void moe_pool_admit(const MoePoolAdmitState& state, const std::int32_t* route_ids, int values,
                    int count, int capacity, int max_ids, cudaStream_t stream);

} // namespace ninfer::ops
