#include "ninfer/ops/moe_pool_admit.h"

#include "core/device.h"

namespace ninfer::ops {
namespace {

// One thread owns the whole per-bank decision: the sets are at most 256 entries and one decode
// token has top_k (8) route ids. Reads the route ids from the device tensor the router wrote,
// performs the host loop verbatim (chosen skip -> cpu-only skip -> append while under capacity ->
// otherwise replace the coldest tail member that this step does not route), and leaves the new
// set in device memory.
//
// task-57 P2b: the decision is a long dependent chain of small lookups (chosen[expert], set[k],
// routed-map[candidate]), so when it ran straight out of global memory a single thread paid one
// global load latency per step: measured ~1.3 s of a 89-round DFlash k12 verify run (70.5 -> 94.5
// tok/s in the NINFER_POOL_SKIP_ADMIT ablation). The block now stages set / chosen / routed-id
// bitmap / route ids in shared memory (the threads load and store in parallel, one thread walks the
// identical loop there) - same decisions, shared-memory latency instead of global.
__global__ void moe_pool_admit_kernel(std::uint32_t* set, std::uint32_t* set_size,
                                      std::uint8_t* chosen, std::int32_t* saved_ids,
                                      const std::int32_t* route_ids, int values, int count,
                                      int capacity, int max_ids) {
    extern __shared__ unsigned char smem[];
    auto* const s_set    = reinterpret_cast<std::uint32_t*>(smem);
    auto* const s_chosen = reinterpret_cast<std::uint8_t*>(s_set + count);
    auto* const s_routed = s_chosen + count;
    auto* const s_ids    = reinterpret_cast<std::int32_t*>(s_routed + count);
    auto* const s_size   = reinterpret_cast<std::uint32_t*>(s_ids + values);
    const std::uint32_t size_in = *set_size;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x)) {
        s_chosen[i] = chosen[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(size_in);
         i += static_cast<int>(blockDim.x)) {
        s_set[i] = set[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i < values; i += static_cast<int>(blockDim.x)) {
        s_ids[i] = route_ids[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint32_t size = size_in;
        // This step's routed-id bitmap: the victim search is asked, once per set candidate, "does
        // this step route this expert"; scanning the route list for every candidate is
        // O(values * capacity * values) in one thread. The bitmap answers the same question O(1).
        for (int e = 0; e < count; ++e) { s_routed[e] = 0; }
        for (int i = 0; i < values; ++i) {
            const std::int32_t raw = s_ids[i];
            if (i < max_ids) { saved_ids[i] = raw; }
            if (raw >= 0 && raw < count) { s_routed[raw] = 1; }
        }
        for (int i = 0; i < values; ++i) {
            const std::int32_t raw = s_ids[i];
            if (raw < 0 || raw >= count) { continue; }
            const std::uint32_t expert = static_cast<std::uint32_t>(raw);
            if (s_chosen[expert] != 0) { continue; }
            if (static_cast<int>(size) < capacity) {
                s_set[size++] = expert;
                s_chosen[expert] = 1;
                continue;
            }
            // task25: kResidencyHot's set_resident evicts the lowest non-kept expert id, while
            // this kernel previously took the first non-routed member from the tail of `set`.
            // resync_split_set_from_seats() re-sorts `set` ascending before each graph round, so
            // the old rule evicted the highest ids (the opposite of eager) and skewed the pool
            // seats seen by following prefill. Pick the lowest non-chosen, non-routed expert by
            // id, then replace its slot in the set array (the set is no longer order-stable here;
            // victim choice is by id, exactly as ExpertCache::set_resident's hot scan).
            int victim = -1;
            for (int candidate = 0; candidate < count; ++candidate) {
                if (s_chosen[candidate] != 0 && s_routed[candidate] == 0) {
                    victim = candidate;
                    break;
                }
            }
            if (victim < 0) { continue; } // every member is routed this step
            int victim_index = -1;
            for (int k = 0; k < static_cast<int>(size); ++k) {
                if (s_set[k] == static_cast<std::uint32_t>(victim)) { victim_index = k; break; }
            }
            if (victim_index < 0) { continue; }
            s_chosen[victim] = 0;
            s_set[victim_index] = expert;
            s_chosen[expert] = 1;
        }
        *s_size = size;
    }
    __syncthreads();
    const std::uint32_t size_out = *s_size;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x)) {
        chosen[i] = s_chosen[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(size_out);
         i += static_cast<int>(blockDim.x)) {
        set[i] = s_set[i];
    }
    if (threadIdx.x == 0) { *set_size = size_out; }
}

} // namespace

void moe_pool_admit(const MoePoolAdmitState& state, const std::int32_t* route_ids, int values,
                    int count, int capacity, int max_ids, cudaStream_t stream) {
    const std::size_t shared_bytes =
        static_cast<std::size_t>(count) * 6U + static_cast<std::size_t>(values) * 4U + 64U;
    moe_pool_admit_kernel<<<1, 128, shared_bytes, stream>>>(
        state.set, state.set_size, state.chosen, state.ids, route_ids, values, count, capacity,
        max_ids);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
