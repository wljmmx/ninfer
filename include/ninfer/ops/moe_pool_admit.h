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

// NINFER_POOL_UPLOAD: publish the seat state of one run into a mapped host-visible mirror.
//
// The mirror layout is a fixed compile-time capacity shared by the device publisher below and the
// host upload service (CpuDoorbellRuntime::seat_upload_loop). It must NOT depend on the runtime
// per-bank expert count: a previous version packed set/slots/free by `count` in the kernel while
// the host read at offsets for 256 experts, so on a 512-expert bank the host restored set[256..511]
// (all zero) as slots and real slots as the free list.
//
// Words per (layer, run) region:
//   [0]                    gen (device-incremented at the end, after a system fence)
//   [2]                    set_size
//   [3]                    free_count
//   [kSetWord, +Experts)   set[experts] (u32, unused tail ignored)
//   [kSlotsWord, +Experts) slots[experts] (i32, -1 absent)
//   [kFreeWord, +FreeSlots) free_slots (u32)
//   [kDoneWord]            done_gen (host or device writes; own cache line)
//   [kValuesWord]          routed id count
//   [kIdWord, +MaxRoutedIds) routed ids (i32)
inline constexpr std::uint32_t kMoePoolSeatMirrorExperts = 1024;
inline constexpr std::uint32_t kMoePoolSeatMirrorFreeSlots = 2048;
inline constexpr std::uint32_t kMoePoolSeatMirrorMaxRoutedIds = 1024;
inline constexpr std::uint32_t kMoePoolSeatMirrorSetSizeWord = 2;
inline constexpr std::uint32_t kMoePoolSeatMirrorFreeCountWord = 3;
inline constexpr std::uint32_t kMoePoolSeatMirrorSetWord = 4;
inline constexpr std::uint32_t kMoePoolSeatMirrorSlotsWord =
    kMoePoolSeatMirrorSetWord + kMoePoolSeatMirrorExperts;
inline constexpr std::uint32_t kMoePoolSeatMirrorFreeWord =
    kMoePoolSeatMirrorSlotsWord + kMoePoolSeatMirrorExperts;
inline constexpr std::uint32_t kMoePoolSeatMirrorDoneWord =
    ((kMoePoolSeatMirrorFreeWord + kMoePoolSeatMirrorFreeSlots) + 15U) & ~15U;
inline constexpr std::uint32_t kMoePoolSeatMirrorValuesWord = kMoePoolSeatMirrorDoneWord + 16U;
inline constexpr std::uint32_t kMoePoolSeatMirrorIdWord = kMoePoolSeatMirrorValuesWord + 32U;
inline constexpr std::uint32_t kMoePoolSeatMirrorWords =
    kMoePoolSeatMirrorIdWord + kMoePoolSeatMirrorMaxRoutedIds;

// `count` must be <= kMoePoolSeatMirrorExperts and `free_capacity` <= kMoePoolSeatMirrorFreeSlots.
void moe_pool_seat_publish_mirror(const std::uint32_t* set, const std::uint32_t* set_size,
                                  const std::int32_t* slots, const std::uint32_t* free_slots,
                                  const std::uint32_t* free_count, const std::int32_t* ids,
                                  int values, int max_ids, std::int32_t* mirror_ids,
                                  std::uint32_t* mirror_values, std::uint32_t* mirror,
                                  std::uint32_t count, std::uint32_t free_capacity,
                                  cudaStream_t stream);

} // namespace ninfer::ops
