#include "ninfer/ops/moe_pool_admit.h"

#include "core/device.h"

namespace ninfer::ops {
namespace {

// One thread owns the whole per-bank decision: the sets are at most 256 entries and one decode
// token has top_k (8) route ids. Reads the route ids from the device tensor the router wrote,
// performs the host loop verbatim (chosen skip -> cpu-only skip -> append while under capacity ->
// otherwise replace the coldest tail member that this step does not route), and leaves the new
// set in device memory.
__global__ void moe_pool_admit_kernel(std::uint32_t* set, std::uint32_t* set_size,
                                     std::uint8_t* chosen, std::int32_t* saved_ids,
                                     const std::int32_t* route_ids, int values, int count,
                                     int capacity, int max_ids) {
    std::uint32_t size = *set_size;
    for (int i = 0; i < values; ++i) {
        const std::int32_t raw = route_ids[i];
        if (i < max_ids) { saved_ids[i] = raw; }
        if (raw < 0 || raw >= count) { continue; }
        const std::uint32_t expert = static_cast<std::uint32_t>(raw);
        if (chosen[expert] != 0) { continue; }
        if (static_cast<int>(size) < capacity) {
            set[size++] = expert;
            chosen[expert] = 1;
            continue;
        }
        int victim = -1;
        for (int k = static_cast<int>(size) - 1; k >= 0; --k) {
            const std::uint32_t candidate = set[k];
            bool routed = false;
            for (int j = 0; j < values; ++j) {
                if (route_ids[j] >= 0 && static_cast<std::uint32_t>(route_ids[j]) == candidate) {
                    routed = true;
                    break;
                }
            }
            if (!routed) { victim = k; break; }
        }
        if (victim < 0) { continue; } // every member is routed this step
        chosen[set[victim]] = 0;
        set[victim] = expert;
        chosen[expert] = 1;
    }
    *set_size = size;
}

} // namespace

void moe_pool_admit(const MoePoolAdmitState& state, const std::int32_t* route_ids, int values,
                    int count, int capacity, int max_ids, cudaStream_t stream) {
    moe_pool_admit_kernel<<<1, 1, 0, stream>>>(state.set, state.set_size, state.chosen, state.ids,
                                               route_ids, values, count, capacity, max_ids);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops

