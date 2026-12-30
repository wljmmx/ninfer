#include "ninfer/ops/moe_pool_admit.h"

#include "core/device.h"

namespace ninfer::ops {
namespace {

// One thread mirrors the non-window path of ExpertCache::Impl::set_resident for the
// static_placement admission form (kResidencyHot):
//   1. missing = wanted members without a slot;
//   2. if the per-bank free list is too short, evict experts not in `keep` (here `chosen`) in
//      ascending expert order, pushing their slots to the free list (LIFO);
//   3. held = wanted members already seated; walk the wanted set in set order and seat the
//      missing ones from the back of the free list, stopping at set_size;
//   4. placement[e] = slot id, or absent.
__global__ void moe_pool_seat_kernel(const std::uint32_t* set, const std::uint8_t* chosen,
                                     const std::uint32_t* size_in, std::int32_t* slots,
                                     std::uint32_t* free_slots, std::uint32_t* free_count_inout,
                                     std::uint32_t* placement, std::uint32_t count,
                                     std::uint32_t free_capacity) {
    const std::uint32_t size = *size_in;
    std::uint32_t free_count = *free_count_inout;
    std::uint32_t missing = 0;
    for (std::uint32_t i = 0; i < size; ++i) {
        const std::uint32_t expert = set[i];
        if (expert < count && slots[expert] < 0) { ++missing; }
    }
    if (free_count < missing) {
        std::uint32_t need = missing - free_count;
        for (std::uint32_t expert = 0; expert < count && need > 0; ++expert) {
            if (slots[expert] < 0 || chosen[expert] != 0) { continue; }
            if (free_count >= free_capacity) { break; }
            free_slots[free_count++] = static_cast<std::uint32_t>(slots[expert]);
            slots[expert] = -1;
            --need;
        }
    }
    std::uint32_t held = 0;
    for (std::uint32_t i = 0; i < size; ++i) {
        const std::uint32_t expert = set[i];
        if (expert < count && slots[expert] >= 0) { ++held; }
    }
    std::uint32_t taken = 0;
    for (std::uint32_t i = 0; i < size; ++i) {
        if (held + taken >= size) { break; }
        const std::uint32_t expert = set[i];
        if (expert >= count) { continue; }
        if (slots[expert] >= 0) { continue; }
        if (free_count == 0) { break; }
        slots[expert] = static_cast<std::int32_t>(free_slots[--free_count]);
        ++taken;
    }
    for (std::uint32_t expert = 0; expert < count; ++expert) {
        placement[expert] = slots[expert] >= 0 ? static_cast<std::uint32_t>(slots[expert])
                                                : kPoolAdmitAbsentSlot;
    }
    *free_count_inout = free_count;
}

} // namespace

__global__ void moe_pool_seat_mirror_kernel(const std::uint32_t* set, const std::uint32_t* set_size,
                                           const std::int32_t* slots,
                                           const std::uint32_t* free_slots,
                                           const std::uint32_t* free_count,
                                           const std::int32_t* ids, int values, int max_ids,
                                           std::int32_t* mirror_ids,
                                           std::uint32_t* mirror_values,
                                           std::uint32_t* mirror, std::uint32_t count,
                                           std::uint32_t free_capacity) {
    const std::uint32_t size = *set_size;
    const std::uint32_t fcount = *free_count;
    // The upload waiter is a stream memory wait on a per-round ready word: the publisher clears it
    // before it advances mirror[0], and the host/device upload completion sets it to 1. Clearing it
    // here is ordered before the generation bump and therefore before the captured wait node.
    mirror[kMoePoolSeatMirrorDoneWord] = 0;
    mirror[2] = size;
    mirror[3] = fcount;
    // Fixed-capacity layout shared with the host upload service; see ninfer/ops/moe_pool_admit.h.
    std::uint32_t* mset = mirror + kMoePoolSeatMirrorSetWord;
    std::int32_t* mslots =
        reinterpret_cast<std::int32_t*>(mirror + kMoePoolSeatMirrorSlotsWord);
    std::uint32_t* mfree = mirror + kMoePoolSeatMirrorFreeWord;
    for (std::uint32_t i = 0; i < size && i < count; ++i) { mset[i] = set[i]; }
    for (std::uint32_t e = 0; e < count; ++e) { mslots[e] = slots[e]; }
    const std::uint32_t free_limit =
        free_capacity < kMoePoolSeatMirrorFreeSlots ? free_capacity : kMoePoolSeatMirrorFreeSlots;
    for (std::uint32_t i = 0; i < fcount && i < free_limit; ++i) { mfree[i] = free_slots[i]; }
    *mirror_values = static_cast<std::uint32_t>(values > 0 ? values : 0);
    // task-57 P2: publish every admitted route id (the verify rectangle routes top_k * columns
    // values; the old 32-id decode cap silently hid the rest from the upload service).
    for (int i = 0; i < values && i < max_ids; ++i) { mirror_ids[i] = ids[i]; }
    __threadfence_system();
    mirror[0] = mirror[0] + 1;
    __threadfence_system();
}

void moe_pool_seat_publish_mirror(const std::uint32_t* set, const std::uint32_t* set_size,
                                  const std::int32_t* slots, const std::uint32_t* free_slots,
                                  const std::uint32_t* free_count, const std::int32_t* ids,
                                  int values, int max_ids, std::int32_t* mirror_ids,
                                  std::uint32_t* mirror_values, std::uint32_t* mirror,
                                  std::uint32_t count, std::uint32_t free_capacity,
                                  cudaStream_t stream) {
    moe_pool_seat_mirror_kernel<<<1, 1, 0, stream>>>(
        set, set_size, slots, free_slots, free_count, ids, values, max_ids, mirror_ids,
        mirror_values, mirror, count, free_capacity);
}

void moe_pool_seat(const MoePoolSeatState& state, cudaStream_t stream) {
    moe_pool_seat_kernel<<<1, 1, 0, stream>>>(state.set, state.chosen, state.set_size, state.slots,
                                              state.free_slots, state.free_count, state.placement,
                                              state.count, state.free_capacity);
}

} // namespace ninfer::ops
