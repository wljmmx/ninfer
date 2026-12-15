#include "ops/softmax_attention/qsa/kv_stream.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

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
    kv_stream_resolve_qsa_kernel<<<1, 1, 0, stream>>>(
        map, ids, counts, positions, valid, table_rows, tokens, batch, blocks_per_row, cap);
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
    const std::int32_t k = blockIdx.x;
    if (k >= map.ctl[2]) { return; }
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
        for (std::uint64_t i = threadIdx.x; i < block_bytes; i += blockDim.x) { dst[i] = src[i]; }
    }
}

} // namespace

void kv_stream_upload_missed(const KvStreamDeviceMap& map, const std::uint8_t* host_blocks_device,
                             std::uint8_t* device_slots, std::uint64_t block_bytes,
                             cudaStream_t stream) {
    // One CTA per possible miss slot; CTAs past ctl[2] return immediately. The kernel is launched
    // with the known capacity so no host read of ctl[2] is needed and it can stay inside a capture.
    kv_stream_upload_missed_kernel<<<static_cast<unsigned>(map.n_slots), 256, 0, stream>>>(
        map, host_blocks_device, device_slots, block_bytes);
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
        throw std::runtime_error("kv stream host pool: cudaHostAllocMapped failed");
    }
    void* dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
        cudaFreeHost(host);
        throw std::runtime_error("kv stream host pool: cudaHostGetDevicePointer failed");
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
                                         std::uint64_t block_bytes)
    : block_bytes_(block_bytes) {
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
    alloc(&map_.page_table, nb); alloc(&map_.slot_block, ns); alloc(&map_.slot_ref, ns);
    alloc(&map_.slot_stamp, ns); alloc(&map_.seen_stamp, nb); alloc(&map_.ctl, 8);
    alloc(&map_.miss_block, ns); alloc(&map_.miss_slot, ns);
    if (cudaMalloc(reinterpret_cast<void**>(&slots_), std::size_t(n_slots) * block_bytes) != cudaSuccess) {
        throw std::runtime_error("kv stream device state: cudaMalloc slots failed");
    }
    reset(nullptr);
}

KvStreamDeviceState::~KvStreamDeviceState() {
    auto free_one = [](void* p) { if (p != nullptr) { (void)cudaFree(p); } };
    free_one(map_.page_table); free_one(map_.slot_block); free_one(map_.slot_ref);
    free_one(map_.slot_stamp); free_one(map_.seen_stamp); free_one(map_.ctl);
    free_one(map_.miss_block); free_one(map_.miss_slot); free_one(slots_);
}

KvStreamDeviceState::KvStreamDeviceState(KvStreamDeviceState&& other) noexcept
    : map_(other.map_), slots_(other.slots_), block_bytes_(other.block_bytes_) {
    other.map_ = {};
    other.slots_ = nullptr;
    other.block_bytes_ = 0;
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
