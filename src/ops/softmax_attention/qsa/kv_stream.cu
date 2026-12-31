#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"

#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail::qsa {
namespace {

__device__ void kv_stream_claim_misses(KvStreamDeviceMap map, std::int32_t absent,
                                       std::int32_t hits, std::int32_t stamp) {
    const std::int32_t n_slots = map.n_slots;
    if (absent > n_slots) {
        map.ctl[0] = stamp;
        map.ctl[2] = 0;
        map.ctl[3] = 1;
        map.ctl[4] = hits;
        return;
    }
    std::int32_t hand = map.ctl[1];
    // Build the unprotected CLOCK victim order once into miss_slot (used as scratch until the
    // upload kernel consumes the first `absent` entries): pass 0 takes free/ref-0 slots in circular
    // order, pass 1 the former ref-1 slots after second-chance was cleared. This avoids scanning
    // the ~1000 protected hit slots for every miss (round 20 measured 13.2ms with the old loop).
    int evict = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int scanned = 0; scanned < n_slots; ++scanned) {
            const int s = (hand + scanned) % n_slots;
            if (map.slot_stamp[s] == stamp) { continue; }
            if (pass == 0) {
                if (map.slot_ref[s] == 0) { map.miss_slot[evict++] = s; map.slot_ref[s] = 2; }
                else { map.slot_ref[s] = 0; }
            } else if (map.slot_ref[s] != 2) {
                map.miss_slot[evict++] = s;
            }
        }
    }
    for (int s = 0; s < n_slots; ++s) { if (map.slot_ref[s] == 2) { map.slot_ref[s] = 0; } }
    if (evict < absent) {
        map.ctl[0] = stamp; map.ctl[1] = hand; map.ctl[2] = 0; map.ctl[3] = 1; map.ctl[4] = hits;
        return;
    }
    for (int k = 0; k < absent; ++k) {
        const int victim = map.miss_slot[k]; // first `absent` entries of the candidate order
        const std::int32_t old = map.slot_block[victim];
        if (old >= 0) { map.page_table[old] = -1; }
        map.slot_block[victim] = map.miss_block[k];
        map.page_table[map.miss_block[k]] = victim;
        map.slot_ref[victim]   = 1;
        map.slot_stamp[victim] = stamp;
        hand = (victim + 1) % n_slots;
    }
    map.ctl[0] = stamp;
    map.ctl[1] = hand;
    map.ctl[2] = absent;
    map.ctl[3] = 0;
    map.ctl[4] = hits;
}

__device__ void kv_stream_resolve_serial_device(KvStreamDeviceMap map, const std::int32_t* ids,
                                                const std::int32_t* counts, std::int32_t n_q,
                                                std::int32_t cap, std::int32_t stamp) {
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
    kv_stream_claim_misses(map, absent, hits, stamp);
}

// QSA selection metadata: ids are query-major [q][cap], logical ids are per table row, and a
// partial tail block (g = floor((p+1)/4), only when (p+1)%4 != 0) is part of the read set even
// though the indexer never selects it. This is the resolver contract the real QSA layer uses.
__device__ void kv_stream_resolve_qsa_serial_device(
    KvStreamDeviceMap map, const std::int32_t* ids, const std::int32_t* counts,
    const std::int32_t* positions, const std::int32_t* valid, const std::int32_t* table_rows,
    std::int32_t tokens, std::int32_t batch, std::int64_t blocks_per_row, std::int32_t cap,
    std::int32_t stamp) {
    std::int32_t hits = 0, absent = 0;
    const int n_q = tokens * batch;
    for (int q = 0; q < n_q; ++q) {
        const int b = q / tokens, t = q % tokens;
        if (t >= valid[b]) { continue; }
        const std::int64_t base = std::int64_t(table_rows[b]) * blocks_per_row;
        const auto visit = [&](std::int64_t logical) {
            if (logical < 0 || logical >= blocks_per_row) { return; }
            const std::int64_t id = base + logical;
            if (id < 0 || id >= map.n_blocks || map.seen_stamp[id] == stamp) { return; }
            map.seen_stamp[id] = stamp;
            const std::int32_t slot = map.page_table[id];
            if (slot >= 0) {
                map.slot_stamp[slot] = stamp;
                map.slot_ref[slot]   = 1;
                ++hits;
            } else if (absent < map.n_slots) {
                map.miss_block[absent++] = static_cast<std::int32_t>(id);
            } else {
                ++absent;
            }
        };
        const int p = positions[q];
        if (((p + 1) & 3) != 0) visit(p >> 2);
        const int count = counts[q];
        for (int i = 0; i < count; ++i) visit(ids[std::int64_t(q) * cap + i]);
    }
    kv_stream_claim_misses(map, absent, hits, stamp);
}

__global__ void kv_stream_resolve_serial_kernel(KvStreamDeviceMap map, const std::int32_t* ids,
                                                const std::int32_t* counts, std::int32_t n_q,
                                                std::int32_t cap, std::int32_t stamp) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    kv_stream_resolve_serial_device(map, ids, counts, n_q, cap, stamp);
}

__global__ void kv_stream_resolve_qsa_kernel(
    KvStreamDeviceMap map, const std::int32_t* ids, const std::int32_t* counts,
    const std::int32_t* positions, const std::int32_t* valid, const std::int32_t* table_rows,
    std::int32_t tokens, std::int32_t batch, std::int64_t blocks_per_row, std::int32_t cap) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    const std::int32_t stamp = map.ctl[0] + 1;
    kv_stream_resolve_qsa_serial_device(map, ids, counts, positions, valid, table_rows, tokens,
                                        batch, blocks_per_row, cap, stamp);
}

// One-CTA parallel QSA resolver. The single-thread reference spent ~0.9 ms per layer scanning the
// candidate/CLOCK list two times even at a 4096-slot pool (and would spend ~7 ms at 32768).
// Marking selections, collecting deduplicated misses and building the unprotected CLOCK candidate
// order are independent per id/slot, so 256 threads do them with atomics and __syncthreads. The
// first `absent` candidates are then claimed in parallel; all writes are to distinct ids/slots.
__global__ __launch_bounds__(256) void kv_stream_resolve_qsa_parallel_kernel(
    KvStreamDeviceMap map, const std::int32_t* ids, const std::int32_t* counts,
    const std::int32_t* positions, const std::int32_t* valid, const std::int32_t* table_rows,
    std::int32_t tokens, std::int32_t batch, std::int64_t blocks_per_row, std::int32_t cap) {
    __shared__ int s_stamp, s_hits, s_absent, s_candidates, s_hand;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_stamp = map.ctl[0] + 1;
        s_hand = map.ctl[1];
        s_hits = 0;
        s_absent = 0;
        s_candidates = 0;
    }
    __syncthreads();
    const int stamp = s_stamp;
    const int n_blocks = map.n_blocks, n_slots = map.n_slots;
    const int n_q = tokens * batch;

    // Pass 1: flatten query-major ids across all threads. One thread per query made T=1/B=4 decode
    // process all 2048 selections in four threads (~0.33ms/layer); flattening leaves ~8 ids/thread.
    const auto visit_global = [&](std::int64_t id) {
        if (id < 0 || id >= n_blocks) return;
        if (atomicExch(map.seen_stamp + id, stamp) == stamp) return;
        const std::int32_t slot = map.page_table[id];
        if (slot >= 0) {
            map.slot_stamp[slot] = stamp;
            map.slot_ref[slot] = 1;
            atomicAdd(&s_hits, 1);
        } else {
            const int index = atomicAdd(&s_absent, 1);
            if (index < n_slots) map.miss_block[index] = static_cast<std::int32_t>(id);
        }
    };
    const int total_ids = n_q * cap;
    for (int item = tid; item < total_ids; item += blockDim.x) {
        const int q = item / cap, i = item % cap;
        if (i >= counts[q]) continue;
        const int b = q / tokens, t = q % tokens;
        if (t >= valid[b]) continue;
        const std::int64_t base = std::int64_t(table_rows[b]) * blocks_per_row;
        const std::int64_t logical = ids[item];
        if (logical >= 0 && logical < blocks_per_row)
            visit_global(base + logical);
    }
    // Partial tail blocks are one per live query (never part of the indexer's selected ids).
    for (int q = tid; q < n_q; q += blockDim.x) {
        const int b = q / tokens, t = q % tokens;
        if (t >= valid[b]) continue;
        const int p = positions[q];
        if (((p + 1) & 3) == 0) continue;
        const std::int64_t logical = p >> 2;
        if (logical < 0 || logical >= blocks_per_row) continue;
        visit_global(std::int64_t(table_rows[b]) * blocks_per_row + logical);
    }
    __syncthreads();
    if (tid == 0) map.ctl[0] = stamp;
    const int absent = s_absent, hits = s_hits;
    if (absent > n_slots) {
        if (tid == 0) {
            map.ctl[2] = 0;
            map.ctl[3] = 1;
            map.ctl[4] = hits;
        }
        return;
    }

    // Pass 2: collect only the `absent` unprotected victims needed this step, in parallel from the
    // hand, then stop. This replaces the old O(2*n_slots) scan and avoids tens of thousands of
    // shared atomics on a 32768-slot pool; a victim not selected this step is not protected by it
    // and its second-chance bit is irrelevant once it is chosen.
    const int hand = s_hand;
    // Enumerate each slot index exactly once: `scanned` is a permutation of [0,n_slots) rotated by
    // hand. (Indexing by tid + k*blockDim modulo n_slots can repeat when n_slots is not coprime to
    // blockDim - e.g. n_slots=66 produced duplicate victims and corrupted the map.)
    for (int scanned = tid; scanned < n_slots; scanned += blockDim.x) {
        if (s_candidates >= absent) break;
        const int s = (hand + scanned) % n_slots;
        if (map.slot_stamp[s] == stamp) continue;
        const int index = atomicAdd(&s_candidates, 1);
        if (index < n_slots) map.miss_slot[index] = s;
    }
    __syncthreads();
    const int candidates = s_candidates;
    if (candidates < absent) {
        if (tid == 0) {
            map.ctl[1] = s_hand;
            map.ctl[2] = 0;
            map.ctl[3] = 1;
            map.ctl[4] = hits;
        }
        return;
    }

    // Claim the first `absent` victims: victim slots and absent block ids are both unique.
    for (int k = tid; k < absent; k += blockDim.x) {
        const int victim = map.miss_slot[k];
        const int block = map.miss_block[k];
        const int old = map.slot_block[victim];
        if (old >= 0) map.page_table[old] = -1;
        map.slot_block[victim] = block;
        map.page_table[block] = victim;
        map.slot_ref[victim] = 1;
        map.slot_stamp[victim] = stamp;
    }
    __syncthreads();
    if (tid == 0) {
        map.ctl[1] = absent > 0 ? (map.miss_slot[absent - 1] + 1) % n_slots : s_hand;
        map.ctl[2] = absent;
        map.ctl[3] = 0;
        map.ctl[4] = hits;
    }
}

// Multi-block QSA resolver (NINFER_QSA_RESOLVE_PARALLEL=1). The old single 256-thread CTA spent
// ~5 ms per layer at 2048 queries x 512 ids because one SM had to issue ~1M global atomics in
// series. The mark pass is independent per selected id, so spread it over many CTAs; one claim
// CTA afterwards builds the same CLOCK victim order and writes the same map fields. The two
// device counters in map.work are zeroed at the end of every claim (and at state reset), so a
// captured graph replay starts from the same zero state. Hits/misses/victim order semantics are
// those of the single-CTA kernel: only first-seen duplicated ids are counted, and only the first
// `absent` candidates are claimed.
__global__ __launch_bounds__(256) void kv_stream_resolve_qsa_mark_kernel(
    KvStreamDeviceMap map, const std::int32_t* ids, const std::int32_t* counts,
    const std::int32_t* positions, const std::int32_t* valid, const std::int32_t* table_rows,
    std::int32_t tokens, std::int32_t batch, std::int64_t blocks_per_row, std::int32_t cap) {
    __shared__ int s_stamp, s_hits;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_stamp = map.ctl[0] + 1;
        s_hits = 0;
    }
    __syncthreads();
    const int stamp = s_stamp;
    const int n_blocks = map.n_blocks, n_slots = map.n_slots;
    const int n_q = tokens * batch;
    const int stride = gridDim.x * 256;
    const auto visit_global = [&](std::int64_t id) {
        if (id < 0 || id >= n_blocks) return;
        if (atomicExch(map.seen_stamp + id, stamp) == stamp) return;
        const std::int32_t slot = map.page_table[id];
        if (slot >= 0) {
            map.slot_stamp[slot] = stamp;
            map.slot_ref[slot] = 1;
            atomicAdd(&s_hits, 1);
        } else {
            const int index = atomicAdd(&map.work[0], 1);
            if (index < n_slots) map.miss_block[index] = static_cast<std::int32_t>(id);
        }
    };
    const int total_ids = n_q * cap;
    for (int item = blockIdx.x * 256 + tid; item < total_ids; item += stride) {
        const int q = item / cap, i = item % cap;
        if (i >= counts[q]) continue;
        const int b = q / tokens, t = q % tokens;
        if (t >= valid[b]) continue;
        const std::int64_t base = std::int64_t(table_rows[b]) * blocks_per_row;
        const std::int64_t logical = ids[item];
        if (logical >= 0 && logical < blocks_per_row) visit_global(base + logical);
    }
    for (int q = blockIdx.x * 256 + tid; q < n_q; q += stride) {
        const int b = q / tokens, t = q % tokens;
        if (t >= valid[b]) continue;
        const int p = positions[q];
        if (((p + 1) & 3) == 0) continue;
        const std::int64_t logical = p >> 2;
        if (logical < 0 || logical >= blocks_per_row) continue;
        visit_global(std::int64_t(table_rows[b]) * blocks_per_row + logical);
    }
    __syncthreads();
    if (tid == 0 && s_hits != 0) atomicAdd(&map.work[1], s_hits);
}

__global__ __launch_bounds__(256) void kv_stream_resolve_qsa_claim_kernel(KvStreamDeviceMap map) {
    __shared__ int s_stamp, s_hand, s_candidates;
    const int tid = threadIdx.x;
    const int n_slots = map.n_slots;
    if (tid == 0) {
        s_stamp = map.ctl[0] + 1;
        map.ctl[0] = s_stamp;
        s_hand = map.ctl[1];
        s_candidates = 0;
    }
    __syncthreads();
    const int stamp = s_stamp;
    const int absent = map.work[0], hits = map.work[1];
    if (absent > n_slots) {
        if (tid == 0) {
            map.ctl[2] = 0;
            map.ctl[3] = 1;
            map.ctl[4] = hits;
            map.work[0] = 0;
            map.work[1] = 0;
        }
        return;
    }
    const int hand = s_hand;
    for (int scanned = tid; scanned < n_slots; scanned += 256) {
        if (s_candidates >= absent) break;
        const int s = (hand + scanned) % n_slots;
        if (map.slot_stamp[s] == stamp) continue;
        const int index = atomicAdd(&s_candidates, 1);
        if (index < n_slots) map.miss_slot[index] = s;
    }
    __syncthreads();
    const int candidates = s_candidates;
    if (candidates < absent) {
        if (tid == 0) {
            map.ctl[1] = s_hand;
            map.ctl[2] = 0;
            map.ctl[3] = 1;
            map.ctl[4] = hits;
            map.work[0] = 0;
            map.work[1] = 0;
        }
        return;
    }
    for (int k = tid; k < absent; k += 256) {
        const int victim = map.miss_slot[k];
        const int block = map.miss_block[k];
        const int old = map.slot_block[victim];
        if (old >= 0) map.page_table[old] = -1;
        map.slot_block[victim] = block;
        map.page_table[block] = victim;
        map.slot_ref[victim] = 1;
        map.slot_stamp[victim] = stamp;
    }
    __syncthreads();
    if (tid == 0) {
        map.ctl[1] = absent > 0 ? (map.miss_slot[absent - 1] + 1) % n_slots : s_hand;
        map.ctl[2] = absent;
        map.ctl[3] = 0;
        map.ctl[4] = hits;
        map.work[0] = 0;
        map.work[1] = 0;
    }
}

__global__ void kv_stream_resolve_layers_kernel(KvStreamLayerGroup group) {
    const int l = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0 || l >= group.n_layers) { return; }
    const auto& s = group.layers[l];
    kv_stream_resolve_serial_device(s.map, s.ids, s.counts, group.n_q, group.cap, s.stamp);
}

} // namespace

void kv_stream_resolve_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                              const std::int32_t* counts, std::int32_t n_q, std::int32_t cap,
                              std::int32_t stamp, cudaStream_t stream) {
    (void)cap;
    kv_stream_resolve_serial_kernel<<<1, 1, 0, stream>>>(map, ids, counts, n_q, cap, stamp);
}

void kv_stream_resolve_qsa_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                                  const std::int32_t* counts, const std::int32_t* positions,
                                  const std::int32_t* valid, const std::int32_t* table_rows,
                                  std::int32_t tokens, std::int32_t batch,
                                  std::int64_t blocks_per_row, std::int32_t cap,
                                  cudaStream_t stream) {
    if (tokens <= 0 || batch <= 0 || blocks_per_row <= 0 || cap <= 0) {
        throw std::invalid_argument("kv stream QSA resolve: invalid geometry");
    }
    static const bool multi_block = [] {
        const char* value = std::getenv("NINFER_QSA_RESOLVE_PARALLEL");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    static const std::int32_t grid_override = [] {
        const char* value = std::getenv("NINFER_QSA_RESOLVE_GRID");
        if (value == nullptr || *value == '\0') return std::int32_t(0);
        const long parsed = std::strtol(value, nullptr, 10);
        return parsed > 0 ? static_cast<std::int32_t>(std::min<long>(parsed, 4096)) : 0;
    }();
    if (multi_block && map.work != nullptr) {
        const std::int64_t total = std::int64_t(tokens) * batch * cap;
        const int heuristic = static_cast<int>(
            std::min<std::int64_t>(264, std::max<std::int64_t>(1, (total + 2047) / 2048)));
        const int blocks = grid_override > 0 ? grid_override : heuristic;
        kv_stream_resolve_qsa_mark_kernel<<<blocks, 256, 0, stream>>>(
            map, ids, counts, positions, valid, table_rows, tokens, batch, blocks_per_row, cap);
        kv_stream_resolve_qsa_claim_kernel<<<1, 256, 0, stream>>>(map);
    } else {
        kv_stream_resolve_qsa_parallel_kernel<<<1, 256, 0, stream>>>(
            map, ids, counts, positions, valid, table_rows, tokens, batch, blocks_per_row, cap);
    }
}

void kv_stream_resolve_layers(const KvStreamLayerGroup& group, cudaStream_t stream) {
    if (group.n_layers <= 0 || group.n_layers > kKvStreamLayerMax) {
        throw std::invalid_argument("kv stream layers: invalid layer count");
    }
    if (group.block_bytes == 0 || group.n_q <= 0 || group.cap <= 0) {
        throw std::invalid_argument("kv stream layers: invalid geometry");
    }
    kv_stream_resolve_layers_kernel<<<static_cast<unsigned>(group.n_layers), 1, 0, stream>>>(group);
    for (int l = 0; l < group.n_layers; ++l) {
        const auto& s = group.layers[l];
        kv_stream_upload_missed(s.map, s.host_blocks_device, s.device_slots, group.block_bytes,
                                stream);
    }
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {
namespace {

__global__ void kv_stream_upload_missed_kernel(KvStreamDeviceMap map,
                                               const std::uint8_t* host_blocks_device,
                                               std::uint8_t* device_slots,
                                               std::uint64_t block_bytes) {
    // The grid is a fixed small worker pool: on warm steps ctl[2] is zero and launching one CTA per
    // possible slot (32768 at the 86k target) cost ~0.5-0.8ms per layer just to exit. Workers loop
    // over the actual miss count on device, so capture still needs no host readback.
    const std::int32_t misses = map.ctl[2];
    for (std::int32_t k = blockIdx.x; k < misses; k += gridDim.x) {
        const std::int32_t block = map.miss_block[k];
        const std::int32_t slot  = map.miss_slot[k];
        const auto* src = host_blocks_device + std::uint64_t(block) * block_bytes;
        auto* dst = device_slots + std::uint64_t(slot) * block_bytes;
        if ((block_bytes & 15U) == 0 && (reinterpret_cast<std::uintptr_t>(src) & 15U) == 0 &&
            (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0) {
            const auto* s4 = reinterpret_cast<const uint4*>(src);
            auto* d4 = reinterpret_cast<uint4*>(dst);
            const std::uint64_t n4 = block_bytes / 16U;
            for (std::uint64_t i = threadIdx.x; i < n4; i += blockDim.x) { d4[i] = s4[i]; }
        } else {
            for (std::uint64_t i = threadIdx.x; i < block_bytes; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

} // namespace

void kv_stream_upload_missed(const KvStreamDeviceMap& map, const std::uint8_t* host_blocks_device,
                             std::uint8_t* device_slots, std::uint64_t block_bytes,
                             cudaStream_t stream) {
    // Fixed worker pool, no host read of ctl[2]: workers loop over the device-side miss count.
    constexpr int kMaxUploadBlocks = 256;
    const int blocks = std::min(map.n_slots, kMaxUploadBlocks);
    kv_stream_upload_missed_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        map, host_blocks_device, device_slots, block_bytes);
}

namespace {
__global__ void kv_stream_upload_missed_window_range_kernel(
    KvStreamDeviceMap map, std::int32_t first, std::int32_t count,
    const std::int32_t* host_slot_table, const std::uint8_t* host_window_device,
    std::uint8_t* device_slots, std::uint64_t block_bytes) {
    const std::int32_t total = count < 0 ? map.ctl[2] : count;
    const std::int32_t begin = count < 0 ? 0 : first;
    for (std::int32_t k = blockIdx.x; k < total; k += gridDim.x) {
        const std::int32_t idx = begin + k;
        const std::int32_t block = map.miss_block[idx];
        const std::int32_t slot = map.miss_slot[idx];
        const std::int32_t host_slot = host_slot_table[block];
        if (host_slot < 0) {
            map.ctl[3] = 1;
            continue;
        }
        const auto* src = host_window_device + std::uint64_t(host_slot) * block_bytes;
        auto* dst = device_slots + std::uint64_t(slot) * block_bytes;
        if ((block_bytes & 15U) == 0 && (reinterpret_cast<std::uintptr_t>(src) & 15U) == 0 &&
            (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0) {
            const auto* s4 = reinterpret_cast<const uint4*>(src);
            auto* d4 = reinterpret_cast<uint4*>(dst);
            const std::uint64_t n4 = block_bytes / 16U;
            for (std::uint64_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
        } else {
            for (std::uint64_t i = threadIdx.x; i < block_bytes; i += blockDim.x)
                dst[i] = src[i];
        }
    }
}
} // namespace

void kv_stream_upload_missed_window_range(const KvStreamDeviceMap& map, std::int32_t first,
                                          std::int32_t count,
                                          const std::int32_t* host_slot_table,
                                          const std::uint8_t* host_window_device,
                                          std::uint8_t* device_slots, std::uint64_t block_bytes,
                                          cudaStream_t stream) {
    if (host_slot_table == nullptr || host_window_device == nullptr) {
        throw std::invalid_argument("kv stream window upload: missing host window pointers");
    }
    if (count < -1 || first < 0) {
        throw std::invalid_argument("kv stream window upload: invalid miss range");
    }
    if (count == 0) return;
    const int blocks = count < 0 ? std::min(map.n_slots, 256) : std::min(count, 256);
    if (blocks <= 0) return;
    kv_stream_upload_missed_window_range_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        map, first, count, host_slot_table, host_window_device, device_slots, block_bytes);
}

void kv_stream_upload_missed_window(const KvStreamDeviceMap& map,
                                    const std::int32_t* host_slot_table,
                                    const std::uint8_t* host_window_device,
                                    std::uint8_t* device_slots, std::uint64_t block_bytes,
                                    cudaStream_t stream) {
    kv_stream_upload_missed_window_range(map, 0, -1, host_slot_table, host_window_device,
                                          device_slots, block_bytes, stream);
}

void kv_stream_upload_missed_host(KvStreamDeviceState& state, KvStreamHostTier& host,
                                  cudaStream_t stream) {
    const KvStreamDeviceMap map = state.map();
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream host upload: resolver synchronize failed");
    // The control block and miss arrays live in mapped pinned memory: after the stream
    // synchronizes the host reads the same bytes the resolver wrote, with no D2H copies.
    const std::int32_t* ctl = state.host_ctl();
    if (ctl[3] != 0)
        throw std::runtime_error("kv stream host upload: resolver overflow; cannot upload");
    const std::int32_t misses = ctl[2];
    if (misses <= 0) return;
    if (misses > map.n_slots || static_cast<std::uint64_t>(misses) > host.window_blocks())
        throw std::runtime_error(
            "kv stream host upload: miss count exceeds destination slots or pinned window");
    const std::int32_t* miss_block = state.host_miss_block();
    const std::int32_t* miss_slot = state.host_miss_slot();
    std::vector<std::uint64_t> globals(static_cast<std::size_t>(misses));
    for (std::int32_t i = 0; i < misses; ++i) {
        if (miss_block[i] < 0 || static_cast<std::uint64_t>(miss_block[i]) >= host.n_blocks() ||
            miss_slot[i] < 0 || miss_slot[i] >= map.n_slots)
            throw std::runtime_error("kv stream host upload: miss entry out of range");
        globals[static_cast<std::size_t>(i)] = static_cast<std::uint64_t>(miss_block[i]);
    }
    host.upload_blocks_to_device(globals.data(), miss_slot,
                                 static_cast<std::size_t>(misses), state.slots(), stream);
    if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
        std::fprintf(stderr, "[qsa-host-upload] misses=%d window=%llu block_bytes=%llu bytes=%llu\n",
                     misses, static_cast<unsigned long long>(host.window_blocks()),
                     static_cast<unsigned long long>(host.block_bytes()),
                     static_cast<unsigned long long>(misses) * host.block_bytes());
    }
    // upload_blocks_to_device queues async copies from its pinned window; keep the window mapping
    // stable until those copies finish before the caller pins the next layer's misses.
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream host upload: copy synchronize failed");
}

namespace {

// task-41: shared tail of the demand upload. The caller has already synchronised `stream` (so
// the mapped-pinned ctl[2]/miss arrays are readable on the host) and checked ctl[3]. Both the
// throwing and the overflow-reporting entry points below upload through this one body.
void kv_stream_upload_missed_batch_after_sync(KvStreamDeviceState& state, KvStreamHostTier& host,
                                              cudaStream_t stream) {
    const KvStreamDeviceMap map = state.map();
    const std::int32_t* ctl = state.host_ctl();
    if (ctl[3] != 0)
        throw std::runtime_error("kv stream batch upload: resolver overflow; cannot upload");
    const std::int32_t misses = ctl[2];
    if (misses < 0 || misses > map.n_slots)
        throw std::runtime_error("kv stream batch upload: miss count out of range");
    if (misses == 0) {
        // The stream is synchronized at this point, so the window is free as of now. Record that
        // point so the next layer's host pinning can evict without a second full stream sync.
        host.record_window_release(stream);
        return;
    }
    const std::int32_t* miss_block = state.host_miss_block();
    const std::int32_t* miss_slot = state.host_miss_slot();
    for (std::int32_t i = 0; i < misses; ++i) {
        if (miss_block[i] < 0 || static_cast<std::uint64_t>(miss_block[i]) >= host.n_blocks() ||
            miss_slot[i] < 0 || miss_slot[i] >= map.n_slots) {
            throw std::runtime_error("kv stream batch upload: miss entry out of range");
        }
    }
    const std::uint64_t window = host.window_blocks();
    if (window == 0) throw std::runtime_error("kv stream batch upload: empty pinned window");
    const std::size_t batch_cap = static_cast<std::size_t>(
        std::min<std::uint64_t>(window, host.pager_batch_blocks()));
    if (batch_cap == 0) throw std::runtime_error("kv stream batch upload: zero batch capacity");
    std::vector<std::uint64_t> globals(batch_cap);
    std::size_t batches = 0;
    for (std::int64_t begin = 0; begin < misses; begin += static_cast<std::int64_t>(batch_cap)) {
        const std::int32_t count = static_cast<std::int32_t>(std::min<std::int64_t>(
            static_cast<std::int64_t>(batch_cap), static_cast<std::int64_t>(misses) - begin));
        for (std::int32_t i = 0; i < count; ++i)
            globals[static_cast<std::size_t>(i)] =
                static_cast<std::uint64_t>(miss_block[begin + i]);
        // Host pins may evict only after the previous batch's upload kernel has released the
        // window; the tier checks its recorded event internally.
        host.pin_blocks(globals.data(), static_cast<std::size_t>(count), stream);
        kv_stream_upload_missed_window_range(map, static_cast<std::int32_t>(begin), count,
                                              host.device_slot_table(), host.window_device_base(),
                                              state.slots(), host.block_bytes(), stream);
        host.record_window_release(stream);
        ++batches;
    }
    if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
        std::fprintf(stderr,
                     "[qsa-host-batch] misses=%d batches=%zu batch_cap=%zu window=%llu "
                     "bytes=%llu\n",
                     misses, batches, batch_cap,
                     static_cast<unsigned long long>(host.window_blocks()),
                     static_cast<unsigned long long>(misses) * host.block_bytes());
        std::fflush(stderr);
    }
}

void kv_stream_upload_missed_batch_check_host(const KvStreamDeviceState& state,
                                              const KvStreamHostTier& host) {
    if (host.block_bytes() != state.block_bytes())
        throw std::invalid_argument(
            "kv stream batch upload: host block_bytes differs from device state");
    if (host.n_blocks() < static_cast<std::uint64_t>(state.map().n_blocks))
        throw std::invalid_argument("kv stream batch upload: host tier has fewer blocks than map");
}

} // namespace

void kv_stream_upload_missed_batch(KvStreamDeviceState& state, KvStreamHostTier& host,
                                   cudaStream_t stream) {
    kv_stream_upload_missed_batch_check_host(state, host);
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream batch upload: resolver synchronize failed");
    kv_stream_upload_missed_batch_after_sync(state, host, stream);
}

bool kv_stream_upload_missed_batch_or_overflow(KvStreamDeviceState& state, KvStreamHostTier& host,
                                               cudaStream_t stream) {
    kv_stream_upload_missed_batch_check_host(state, host);
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream batch upload: resolver synchronize failed");
    // Mapped-pinned ctl: the single synchronisation above publishes the resolver's writes.
    if (state.host_ctl()[3] != 0) return false;
    kv_stream_upload_missed_batch_after_sync(state, host, stream);
    return true;
}

bool kv_stream_resolver_overflow(KvStreamDeviceState& state, cudaStream_t stream) {
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream resolver overflow check: synchronize failed");
    return state.host_ctl()[3] != 0;
}

void kv_stream_resolve_qsa_host_step(KvStreamDeviceState& state, KvStreamHostTier& host,
                                     const std::int32_t* ids, const std::int32_t* counts,
                                     const std::int32_t* positions, const std::int32_t* valid,
                                     const std::int32_t* table_rows, std::int32_t tokens,
                                     std::int32_t batch, std::int64_t blocks_per_row,
                                     std::int32_t cap, cudaStream_t stream) {
    if (host.block_bytes() != state.block_bytes())
        throw std::invalid_argument(
            "kv stream QSA host step: host block_bytes differs from device state");
    if (host.n_blocks() < static_cast<std::uint64_t>(state.map().n_blocks))
        throw std::invalid_argument(
            "kv stream QSA host step: host tier has fewer blocks than the map");
    kv_stream_resolve_qsa_serial(state.map(), ids, counts, positions, valid, table_rows, tokens,
                                 batch, blocks_per_row, cap, stream);
    kv_stream_upload_missed_host(state, host, stream);
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {

KvStreamHostPool::KvStreamHostPool(std::uint64_t n_blocks, std::uint64_t block_bytes)
    : n_blocks_(n_blocks), block_bytes_(block_bytes) {
    if (n_blocks == 0 || block_bytes == 0 || n_blocks > (UINT64_MAX / block_bytes)) {
        throw std::invalid_argument("kv stream host pool: invalid geometry");
    }
    const std::size_t bytes = static_cast<std::size_t>(n_blocks * block_bytes);
    void* host = nullptr;
    if (cudaHostAlloc(&host, bytes, cudaHostAllocMapped) != cudaSuccess) {
        throw KvStreamHostPinRefused("kv stream host pool: cudaHostAllocMapped failed");
    }
    void* dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
        cudaFreeHost(host);
        throw KvStreamHostPinRefused("kv stream host pool: cudaHostGetDevicePointer failed");
    }
    data_        = static_cast<std::uint8_t*>(host);
    device_view_ = static_cast<std::uint8_t*>(dev);
}

KvStreamHostPool::~KvStreamHostPool() {
    if (data_ != nullptr) { (void)cudaFreeHost(data_); }
}

KvStreamHostPool::KvStreamHostPool(KvStreamHostPool&& other) noexcept
    : data_(other.data_), device_view_(other.device_view_), n_blocks_(other.n_blocks_),
      block_bytes_(other.block_bytes_) {
    other.data_ = other.device_view_ = nullptr;
    other.n_blocks_ = other.block_bytes_ = 0;
}

KvStreamHostPool& KvStreamHostPool::operator=(KvStreamHostPool&& other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) { (void)cudaFreeHost(data_); }
        data_ = other.data_; device_view_ = other.device_view_;
        n_blocks_ = other.n_blocks_; block_bytes_ = other.block_bytes_;
        other.data_ = other.device_view_ = nullptr;
        other.n_blocks_ = other.block_bytes_ = 0;
    }
    return *this;
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {

KvStreamDeviceState::KvStreamDeviceState(std::int32_t n_blocks, std::int32_t n_slots,
                                         std::uint64_t block_bytes, bool host_visible_control)
    : block_bytes_(block_bytes), control_mapped_(host_visible_control) {
    if (n_blocks <= 0 || n_slots <= 0 || n_slots > n_blocks || block_bytes == 0) {
        throw std::invalid_argument("kv stream device state: invalid geometry");
    }
    map_.n_blocks = n_blocks;
    map_.n_slots  = n_slots;
    const std::size_t nb = std::size_t(n_blocks), ns = std::size_t(n_slots);
    auto alloc = [](std::int32_t** p, std::size_t count) {
        if (cudaMalloc(reinterpret_cast<void**>(p), count * sizeof(std::int32_t)) != cudaSuccess) {
            throw std::runtime_error("kv stream device state: cudaMalloc map failed");
        }
    };
    auto alloc_mapped = [](std::int32_t** device, std::int32_t** host, std::size_t count) {
        void* h = nullptr;
        if (cudaHostAlloc(&h, count * sizeof(std::int32_t), cudaHostAllocMapped) != cudaSuccess)
            throw KvStreamHostPinRefused("kv stream device state: mapped allocation failed");
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            (void)cudaFreeHost(h);
            throw KvStreamHostPinRefused("kv stream device state: mapped device view failed");
        }
        *host = static_cast<std::int32_t*>(h);
        *device = static_cast<std::int32_t*>(d);
    };
    alloc(&map_.page_table, nb); alloc(&map_.slot_block, ns); alloc(&map_.slot_ref, ns);
    alloc(&map_.slot_stamp, ns); alloc(&map_.seen_stamp, nb);
    // The resolver's control block and miss list are written on device and read by the host
    // batch pager right after a stream synchronization: keep them in mapped pinned memory so
    // no D2H copies are needed.
    if (host_visible_control) {
        alloc_mapped(&map_.ctl, &ctl_host_, 8);
        alloc_mapped(&map_.miss_block, &miss_block_host_, ns);
        alloc_mapped(&map_.miss_slot, &miss_slot_host_, ns);
    } else {
        // task-22 (A7 fallback): device-resident KV never runs the host-visible resolver path;
        // keep the same control block in device memory so no host pin is needed.
        ctl_host_ = nullptr;
        miss_block_host_ = nullptr;
        miss_slot_host_ = nullptr;
        alloc(&map_.ctl, 8);
        alloc(&map_.miss_block, ns);
        alloc(&map_.miss_slot, ns);
    }
    alloc(&map_.work, 4);
    if (cudaMalloc(reinterpret_cast<void**>(&slots_), std::size_t(n_slots) * block_bytes) != cudaSuccess) {
        throw std::runtime_error("kv stream device state: cudaMalloc slots failed");
    }
    reset(nullptr);
}

KvStreamDeviceState::~KvStreamDeviceState() {
    auto free_one = [](void* p) { if (p != nullptr) { (void)cudaFree(p); } };
    free_one(map_.page_table); free_one(map_.slot_block); free_one(map_.slot_ref);
    free_one(map_.slot_stamp); free_one(map_.seen_stamp); free_one(map_.work); free_one(slots_);
    if (control_mapped_) {
        if (ctl_host_ != nullptr) (void)cudaFreeHost(ctl_host_);
        if (miss_block_host_ != nullptr) (void)cudaFreeHost(miss_block_host_);
        if (miss_slot_host_ != nullptr) (void)cudaFreeHost(miss_slot_host_);
    } else {
        // Device-only control block: the map_ pointers are the cudaMalloc owners.
        free_one(map_.ctl); free_one(map_.miss_block); free_one(map_.miss_slot);
    }
}

KvStreamDeviceState::KvStreamDeviceState(KvStreamDeviceState&& other) noexcept
    : map_(other.map_), ctl_host_(other.ctl_host_), miss_block_host_(other.miss_block_host_),
      miss_slot_host_(other.miss_slot_host_), slots_(other.slots_),
      block_bytes_(other.block_bytes_), control_mapped_(other.control_mapped_) {
    other.map_ = {};
    other.ctl_host_ = nullptr;
    other.miss_block_host_ = nullptr;
    other.miss_slot_host_ = nullptr;
    other.slots_ = nullptr;
    other.block_bytes_ = 0;
    other.control_mapped_ = true;
}

KvStreamDeviceState& KvStreamDeviceState::operator=(KvStreamDeviceState&& other) noexcept {
    if (this != &other) {
        this->~KvStreamDeviceState();
        new (this) KvStreamDeviceState(std::move(other));
    }
    return *this;
}

void KvStreamDeviceState::reset(cudaStream_t stream) {
    const std::int32_t n_blocks = map_.n_blocks, n_slots = map_.n_slots;
    (void)cudaMemsetAsync(map_.page_table, 0xFF, std::size_t(n_blocks) * 4, stream);
    (void)cudaMemsetAsync(map_.slot_block, 0xFF, std::size_t(n_slots) * 4, stream);
    (void)cudaMemsetAsync(map_.slot_ref, 0, std::size_t(n_slots) * 4, stream);
    (void)cudaMemsetAsync(map_.slot_stamp, 0, std::size_t(n_slots) * 4, stream);
    (void)cudaMemsetAsync(map_.seen_stamp, 0, std::size_t(n_blocks) * 4, stream);
    (void)cudaMemsetAsync(map_.ctl, 0, 8 * 4, stream);
    (void)cudaMemsetAsync(map_.work, 0, 4 * 4, stream);
}

namespace {
// task-22 (A7): identity residency map for the device-resident streamed KV fallback.
__global__ void kv_stream_identity_kernel(KvStreamDeviceMap map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < map.n_blocks) {
        map.page_table[i] = i;
        map.seen_stamp[i] = 0;
    }
    if (i < map.n_slots) {
        map.slot_block[i] = i;
        map.slot_ref[i] = 1;
        map.slot_stamp[i] = 0;
        map.miss_block[i] = 0;
        map.miss_slot[i] = 0;
    }
    if (i < 8) map.ctl[i] = 0;
    if (i < 4) map.work[i] = 0;
}
} // namespace

void KvStreamDeviceState::reset_identity(cudaStream_t stream) {
    if (map_.n_blocks <= 0 || map_.n_slots != map_.n_blocks)
        throw std::logic_error(
            "kv stream device state: identity map requires n_slots == n_blocks");
    const int threads = 256;
    const int blocks = (map_.n_blocks + threads - 1) / threads;
    kv_stream_identity_kernel<<<blocks, threads, 0, stream>>>(map_);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("kv stream device state: identity map launch failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {

void kv_stream_resolve_step(KvStreamDeviceState& state, const KvStreamHostPool& host,
                            const std::int32_t* ids, const std::int32_t* counts, std::int32_t n_q,
                            std::int32_t cap, std::int32_t stamp, cudaStream_t stream) {
    if (host.block_bytes() != state.block_bytes()) {
        throw std::invalid_argument("kv stream step: host block_bytes differs from device state");
    }
    if (host.n_blocks() < static_cast<std::uint64_t>(state.map().n_blocks)) {
        throw std::invalid_argument("kv stream step: host pool has fewer blocks than the map");
    }
    kv_stream_resolve_serial(state.map(), ids, counts, n_q, cap, stamp, stream);
    kv_stream_upload_missed(state.map(), host.device_view(), state.slots(), host.block_bytes(), stream);
}

void kv_stream_resolve_qsa_step(KvStreamDeviceState& state, const KvStreamHostPool& host,
                                const std::int32_t* ids, const std::int32_t* counts,
                                const std::int32_t* positions, const std::int32_t* valid,
                                const std::int32_t* table_rows, std::int32_t tokens,
                                std::int32_t batch, std::int64_t blocks_per_row,
                                std::int32_t cap, cudaStream_t stream) {
    if (host.block_bytes() != state.block_bytes()) {
        throw std::invalid_argument("kv stream QSA step: host block_bytes differs from device state");
    }
    if (host.n_blocks() < static_cast<std::uint64_t>(state.map().n_blocks)) {
        throw std::invalid_argument("kv stream QSA step: host pool has fewer blocks than the map");
    }
    kv_stream_resolve_qsa_serial(state.map(), ids, counts, positions, valid, table_rows, tokens,
                                 batch, blocks_per_row, cap, stream);
    kv_stream_upload_missed(state.map(), host.device_view(), state.slots(), host.block_bytes(),
                            stream);
}

} // namespace ninfer::ops::detail::qsa

namespace ninfer::ops::detail::qsa {

void kv_stream_store_host_block(KvStreamHostPool& host, std::int32_t block,
                                const std::uint8_t* device_src, cudaStream_t stream) {
    if (block < 0 || static_cast<std::uint64_t>(block) >= host.n_blocks()) {
        throw std::out_of_range("kv stream store host block: block outside the pool");
    }
    if (cudaMemcpyAsync(host.block(static_cast<std::uint64_t>(block)), device_src,
                        static_cast<std::size_t>(host.block_bytes()), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess) {
        throw std::runtime_error("kv stream store host block: cudaMemcpyAsync failed");
    }
}

} // namespace ninfer::ops::detail::qsa
