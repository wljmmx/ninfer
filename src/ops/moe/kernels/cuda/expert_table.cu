// port (sm_89): GH3 - the placement word, expanded on the Device.
//
// The publisher used to build the expert tables on the host: a pool offset table, a pinned-tier offset
// table, and a mask that said "one of the two has an address". Every structure added to the placement
// (the prediction region was the third) added a host loop and a row to push, and the mask - the one
// array the GEMM consults on every route - was the host's opinion rather than a consequence of where
// the experts actually were.
//
// This kernel makes it a consequence. One word per expert says where it lives, and the four arrays
// the kernels read are derived from it: the two offset tables, the host flag, and the mask. The host
// now publishes 4 bytes per moved expert instead of 12, and never writes the mask at all.
#include "ninfer/ops/moe.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {
namespace {

// One expert's row of the four tables. Both entry points - the per-run kernel and the three-run
// batch - call this, so the placement-word rule cannot drift between them.
__device__ __forceinline__ void expand_placement_row(
    const std::uint32_t* placements, int expert, std::uint64_t pool_slot_bytes,
    std::uint64_t pool_bias_bytes, std::uint64_t host_slot_bytes,
    const std::uint64_t* host_slot_offsets, std::uint64_t* pool_offsets,
    std::int32_t* pool_mask, std::uint64_t* host_offsets, std::int32_t* host_flags) {
    const std::uint32_t placement = placements[expert];
    // Absent first: its marker has every bit set, so it would otherwise read as a host slot.
    const bool absent = placement == kExpertPlacementAbsent;
    const bool host   = !absent && (placement & kExpertPlacementHost) != 0;
    const std::uint32_t slot = placement & ~kExpertPlacementHost;
    // The mask means exactly "this route resolves to an address", which is the same rule the host's
    // complement uses for the CPU half. Both legs collapse into it, so a route served by the pinned
    // tier is not a miss.
    if (pool_mask != nullptr) { pool_mask[expert] = absent ? 0 : 1; }
    if (host_flags != nullptr) { host_flags[expert] = host ? 1 : 0; }
    if (pool_offsets != nullptr) {
        pool_offsets[expert] =
            (!absent && !host)
                ? static_cast<std::uint64_t>(slot) * pool_slot_bytes + pool_bias_bytes
                : 0;
    }
    if (host_offsets != nullptr) {
        // port (sm_89), ledger 98: the tier's slots are not all the same width, so a host slot's
        // byte offset is the tier's own table when it publishes one. `slot * host_slot_bytes` is
        // only right when every bank is priced alike - which is what the tier stops doing here.
        host_offsets[expert] =
            !host ? 0
                  : (host_slot_offsets != nullptr
                         ? host_slot_offsets[slot]
                         : static_cast<std::uint64_t>(slot) * host_slot_bytes);
    }
}

// One thread per logical expert. The table is 256 words on this model, so this is a single small
// block - the point is not throughput, it is that the work happens where the tables are read and the
// host is out of the loop.
__global__ void expand_placements_kernel(const std::uint32_t* placements, int count,
                                         std::uint64_t pool_slot_bytes,
                                         std::uint64_t pool_bias_bytes,
                                         std::uint64_t host_slot_bytes,
                                         const std::uint64_t* host_slot_offsets,
                                         std::uint64_t* pool_offsets, std::int32_t* pool_mask,
                                         std::uint64_t* host_offsets, std::int32_t* host_flags) {
    const int expert = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (expert >= count) { return; }
    expand_placement_row(placements, expert, pool_slot_bytes, pool_bias_bytes, host_slot_bytes,
                         host_slot_offsets, pool_offsets, pool_mask, host_offsets, host_flags);
}

// P5.2: the three runs of one split layer as one grid. The runs keep their own placement words,
// strides, biases and host legs - only the launch is shared, so the tables are bit-identical to the
// per-run kernel's.
struct PlacementBatch {
    ExpertPlacementRun runs[kExpertPlacementBatchMaxRuns];
    int run_count = 0;
    int count     = 0;
};

__global__ void expand_placements_batch_kernel(PlacementBatch batch) {
    const int total = batch.run_count * batch.count;
    const int i     = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= total) { return; }
    const int run_index = i / batch.count;
    const int expert    = i - run_index * batch.count;
    const ExpertPlacementRun& run = batch.runs[run_index];
    expand_placement_row(run.placements, expert, run.pool_slot_bytes, run.pool_bias_bytes,
                         run.host_slot_bytes, run.host_slot_offsets, run.pool_offsets,
                         run.pool_mask, run.host_offsets, run.host_flags);
}

// port (sm_89): stage 1 of device-side routing. A layer placed from a prediction has already published
// the tables that say which experts have an address; this kernel asks them the question the host used
// to answer from the read-back ids, so the ids no longer have to come back before the GEMM is issued.
// A route resolves only when every run has it - the gate, up and down matrices are all read - which is
// the same rule the host mask applied. Counted per route entry (top_k * tokens), so a c>1 layer counts
// exactly what the host counted; the ids are also recorded, up to `max_keys`, for the next prediction.
__global__ void route_miss_keys_kernel(const std::int32_t* __restrict__ ids, int values,
                                       const std::int32_t* __restrict__ mask_gate,
                                       const std::int32_t* __restrict__ mask_up,
                                       const std::int32_t* __restrict__ mask_down, int count,
                                       std::uint32_t* __restrict__ miss_count,
                                       std::int32_t* __restrict__ miss_keys, int max_keys) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= values) { return; }
    const std::int32_t expert = ids[i];
    if (expert < 0 || expert >= count) { return; }
    const int e = static_cast<int>(expert);
    const bool missing = (mask_gate != nullptr && mask_gate[e] == 0) ||
                         (mask_up != nullptr && mask_up[e] == 0) ||
                         (mask_down != nullptr && mask_down[e] == 0);
    if (!missing) { return; }
    const std::uint32_t at = atomicAdd(miss_count, 1u);
    if (miss_keys != nullptr && static_cast<int>(at) < max_keys) {
        miss_keys[at] = expert;
    }
}

} // namespace

void moe_route_miss_keys(const std::int32_t* ids, int values, const std::int32_t* mask_gate,
                         const std::int32_t* mask_up, const std::int32_t* mask_down, int count,
                         std::uint32_t* miss_count, std::int32_t* miss_keys, int max_keys,
                         cudaStream_t stream) {
    if (values <= 0 || ids == nullptr || count <= 0 || miss_count == nullptr) { return; }
    constexpr int block = 128;
    const int grid      = (values + block - 1) / block;
    route_miss_keys_kernel<<<grid, block, 0, stream>>>(ids, values, mask_gate, mask_up, mask_down,
                                                       count, miss_count, miss_keys, max_keys);
}

void moe_expand_expert_placements(const std::uint32_t* placements, int count,
                                  std::uint64_t pool_slot_bytes, std::uint64_t pool_bias_bytes,
                                  std::uint64_t host_slot_bytes,
                                  const std::uint64_t* host_slot_offsets,
                                  std::uint64_t* pool_offsets, std::int32_t* pool_mask,
                                  std::uint64_t* host_offsets, std::int32_t* host_flags,
                                  cudaStream_t stream) {
    if (count <= 0 || placements == nullptr) { return; }
    constexpr int block = 256;
    const int grid      = (count + block - 1) / block;
    expand_placements_kernel<<<grid, block, 0, stream>>>(placements, count, pool_slot_bytes,
                                                         pool_bias_bytes, host_slot_bytes,
                                                         host_slot_offsets, pool_offsets,
                                                         pool_mask, host_offsets, host_flags);
}

void moe_expand_expert_placements_batch(const ExpertPlacementRun* runs, int run_count, int count,
                                        cudaStream_t stream) {
    if (runs == nullptr || run_count <= 0 || count <= 0) { return; }
    if (run_count > kExpertPlacementBatchMaxRuns) { run_count = kExpertPlacementBatchMaxRuns; }
    PlacementBatch batch{};
    batch.run_count = run_count;
    batch.count     = count;
    for (int run = 0; run < run_count; ++run) { batch.runs[run] = runs[run]; }
    constexpr int block = 256;
    const int grid      = (run_count * count + block - 1) / block;
    expand_placements_batch_kernel<<<grid, block, 0, stream>>>(batch);
}

} // namespace ninfer::ops
