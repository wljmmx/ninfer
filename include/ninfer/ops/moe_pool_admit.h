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

// Graph-native pool-seat prototype (NINFER_POOL_SEAT): device-side version of the slot assignment
// half of ExpertCache::Impl::set_resident for the static_placement admission form (default
// kResidencyHot: evict by ascending expert, per-bank LIFO free list). The admission kernel has
// already produced the route-driven set (set/set_size/chosen); this kernel turns that set into
// pool slots and the placement word the expansion kernel reads.
struct MoePoolSeatState {
    const std::uint32_t* set;      // [count] wanted set in set order
    const std::uint8_t* chosen;    // [count] membership
    const std::uint32_t* set_size; // [1]
    std::int32_t* slots;           // [count] expert -> slot, -1 absent (in/out)
    std::uint32_t* free_slots;     // [free_capacity] per-bank LIFO free list (in/out)
    std::uint32_t* free_count;     // [1] (in/out)
    std::uint32_t* placement;      // [count] out: slot id or kPoolAdmitAbsentSlot
    std::uint32_t count;
    std::uint32_t free_capacity;
};
inline constexpr std::uint32_t kPoolAdmitAbsentSlot = 0xffffffffu;

void moe_pool_seat(const MoePoolSeatState& state, cudaStream_t stream);

// NINFER_POOL_UPLOAD prototype: publish the seat state of one run into a mapped host-visible
// mirror: words [0]=gen (device-incremented at the end, after a system fence), [1]=done_gen
// (raised by the host upload service), [2]=set_size, [3]=free_count, then set[count] (u32),
// slots[count] (i32), free_slots[free_capacity] (u32). Layout offsets: 4, 4+count,
// 4+2*count.
// NINFER_POOL_UPLOAD: beside the seat state the mirror also carries this step's routed ids and
// their count, at fixed words 2624.. and 2592 in the caller's per-(layer,run) region, so the host
// upload service can upload the routed keys that are not ready even when their slot did not move.
void moe_pool_seat_publish_mirror(const std::uint32_t* set, const std::uint32_t* set_size,
                                  const std::int32_t* slots, const std::uint32_t* free_slots,
                                  const std::uint32_t* free_count, const std::int32_t* ids,
                                  int values, int max_ids, std::int32_t* mirror_ids,
                                  std::uint32_t* mirror_values, std::uint32_t* mirror,
                                  std::uint32_t count, std::uint32_t free_capacity,
                                  cudaStream_t stream);

} // namespace ninfer::ops
