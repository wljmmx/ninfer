#include "ops/softmax_attention/qsa/kv_stream.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail::qsa {
namespace {

__global__ void kv_stream_resolve_serial_kernel(KvStreamDeviceMap map, const std::int32_t* ids,
                                                const std::int32_t* counts, std::int32_t n_q,
                                                std::int32_t cap, std::int32_t stamp) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    const std::int32_t n_blocks = map.n_blocks;
    const std::int32_t n_slots  = map.n_slots;
    std::int32_t hits           = 0;
    std::int32_t absent        = 0;
    // Pass 1: mark seen ids, touch resident hits, collect absent ids in miss_block (bounded).
    for (int q = 0; q < n_q; ++q) {
        const std::int32_t n = counts[q];
        for (int i = 0; i < n; ++i) {
            const std::int32_t id = ids[i * n_q + q];
            if (id < 0 || id >= n_blocks) { continue; } // callers validate; do not corrupt the map
            if (map.seen_stamp[id] == stamp) { continue; }
            map.seen_stamp[id] = stamp;
            const std::int32_t slot = map.page_table[id];
            if (slot >= 0) {
                map.slot_stamp[slot] = stamp;
                map.slot_ref[slot]   = 1;
                ++hits;
            } else if (absent < n_slots) {
                map.miss_block[absent] = id;
                ++absent;
            } else {
                // More distinct ids than slots: the CPU oracle reports overflow and leaves the
                // residency intact. We still need to consume all ids to keep seen_stamp complete
                // for this epoch; absent stays capped and overflow is recorded below.
                ++absent;
            }
        }
    }
    if (absent > n_slots) {
        map.ctl[0] = stamp;
        map.ctl[2] = 0;
        map.ctl[3] = 1;
        map.ctl[4] = hits;
        return;
    }
    std::int32_t hand = map.ctl[1];
    for (int k = 0; k < absent; ++k) {
        const std::int32_t block = map.miss_block[k];
        std::int32_t victim = -1;
        for (int s = 0; s < n_slots; ++s) {
            if (map.slot_block[s] < 0 && map.slot_stamp[s] != stamp) { victim = s; break; }
        }
        if (victim < 0) {
            for (int scanned = 0; scanned < 2 * n_slots; ) {
                const std::int32_t s = hand;
                hand = (hand + 1) % n_slots;
                ++scanned;
                if (map.slot_stamp[s] == stamp) { continue; }
                if (map.slot_ref[s] != 0) { map.slot_ref[s] = 0; continue; }
                victim = s;
                break;
            }
        }
        if (victim < 0) {
            map.ctl[0] = stamp;
            map.ctl[1] = hand;
            map.ctl[2] = 0;
            map.ctl[3] = 1;
            map.ctl[4] = hits;
            return;
        }
        const std::int32_t old = map.slot_block[victim];
        if (old >= 0) { map.page_table[old] = -1; }
        map.slot_block[victim] = block;
        map.page_table[block]  = victim;
        map.slot_ref[victim]   = 1;
        map.slot_stamp[victim] = stamp;
        map.miss_slot[k]       = victim;
    }
    map.ctl[0] = stamp;
    map.ctl[1] = hand;
    map.ctl[2] = absent;
    map.ctl[3] = 0;
    map.ctl[4] = hits;
}

} // namespace

void kv_stream_resolve_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                              const std::int32_t* counts, std::int32_t n_q, std::int32_t cap,
                              std::int32_t stamp, cudaStream_t stream) {
    (void)cap;
    kv_stream_resolve_serial_kernel<<<1, 1, 0, stream>>>(map, ids, counts, n_q, cap, stamp);
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {
namespace {

__global__ void kv_stream_upload_missed_kernel(KvStreamDeviceMap map,
                                               const std::uint8_t* host_blocks_device,
                                               std::uint8_t* device_slots,
                                               std::uint64_t block_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    const std::int32_t misses = map.ctl[2];
    for (int k = 0; k < misses; ++k) {
        const std::int32_t block = map.miss_block[k];
        const std::int32_t slot  = map.miss_slot[k];
        const auto* src = host_blocks_device + std::uint64_t(block) * block_bytes;
        auto* dst = device_slots + std::uint64_t(slot) * block_bytes;
        for (std::uint64_t i = 0; i < block_bytes; ++i) { dst[i] = src[i]; }
    }
}

} // namespace

void kv_stream_upload_missed(const KvStreamDeviceMap& map, const std::uint8_t* host_blocks_device,
                             std::uint8_t* device_slots, std::uint64_t block_bytes,
                             cudaStream_t stream) {
    kv_stream_upload_missed_kernel<<<1, 1, 0, stream>>>(map, host_blocks_device, device_slots,
                                                       block_bytes);
}

} // namespace ninfer::ops::detail::qsa
