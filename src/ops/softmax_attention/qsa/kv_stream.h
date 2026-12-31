#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

// Serial GPU reference for the 4-token-block QSA KV-stream residency planner (round 4, 2026-12-15).
// The CPU oracle is `kv_stream_plan.h::KvStreamPlanner`; this kernel must produce the same
// page_table/slot_block, miss list and hit count. One thread executes the whole step: correct but
// not fast; a parallel/CLOCK kernel replaces it once the contract is locked by parity tests.
namespace ninfer::ops::detail::qsa {

class KvStreamHostTier;

struct KvStreamDeviceMap {
    std::int32_t* page_table = nullptr; // [n_blocks] block -> slot, or -1
    std::int32_t* slot_block = nullptr; // [n_slots] slot -> block, or -1
    std::int32_t* slot_ref   = nullptr; // [n_slots] CLOCK second-chance bit
    std::int32_t* slot_stamp = nullptr; // [n_slots] epoch of last use
    std::int32_t* seen_stamp = nullptr; // [n_blocks] epoch when a block id was seen this step
    std::int32_t* ctl        = nullptr; // [8] [0]=epoch [1]=hand [2]=misses (out) [3]=overflow (out)
    std::int32_t* miss_block = nullptr; // [n_slots] upload block ids (out, first-seen order)
    std::int32_t* miss_slot  = nullptr; // [n_slots] upload destination slots (out)
    std::int32_t n_blocks = 0;
    std::int32_t n_slots  = 0;
    // Internal resolver scratch (device memory, not read by the host): [0]=absent, [1]=hits.
    // Allocated by KvStreamDeviceState and reset to zero before/after every resolver step.
    std::int32_t* work    = nullptr; // [4]
};

// ids: [cap][n_q] token-major? The callers in qsa_layer use block_ids [selection_blocks, tokens]:
// id(q, i) = ids[i * n_q + q] (selection_blocks stride, tokens n_q). `counts[q]` is the valid count.
// `stamp` is the new epoch (ctl[0] is set to it). ctl[1] carries the CLOCK hand across calls.
void kv_stream_resolve_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                              const std::int32_t* counts, std::int32_t n_q, std::int32_t cap,
                              std::int32_t stamp, cudaStream_t stream);

// QSA-native resolver (the form qsa_layer calls after qsa_indexer). `ids` is query-major
// `[q][cap]` (the same memory layout as selected.block_ids) and carries local logical blocks.
// `table_row`, `width`, `valid` and `positions` are read on device; each live query's partial
// tail block is added to the read set automatically. The epoch is advanced on device from
// ctl[0], so a CUDA graph replay gets a fresh epoch without a host-side counter.
void kv_stream_resolve_qsa_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                                  const std::int32_t* counts, const std::int32_t* positions,
                                  const std::int32_t* valid, const std::int32_t* table_rows,
                                  std::int32_t tokens, std::int32_t batch,
                                  std::int64_t blocks_per_row, std::int32_t cap,
                                  cudaStream_t stream);

// Upload the missed 4-token blocks produced by `kv_stream_resolve_serial` into the slots the same
// call chose. `host_blocks_device` is the device-side (UVA) view of the pinned host block pool;
// `device_slots` is `n_slots * block_bytes`. The copy is issued on `stream` after the resolve, so
// it must be called on that stream before any attention reads the slots. One-thread reference copy
// (correctness/perf baseline); a coalesced copy replaces it once parity is locked.
void kv_stream_upload_missed(const KvStreamDeviceMap& map, const std::uint8_t* host_blocks_device,
                             std::uint8_t* device_slots, std::uint64_t block_bytes, cudaStream_t stream);


// RAII owner for the pinned, device-mapped host 4-token KV block pool. cudaHostAllocMapped gives the
// UVA device view that `kv_stream_upload_missed` copies from; `data()` is the CPU write view used by
// qsa_prepare / host append. Zero-copy UVA is the same HostKv layout Strata streams from. Throws
// std::runtime_error on allocation failure; no copy/move aliasing of the CUDA allocation.
class KvStreamHostPool {
public:
    KvStreamHostPool(std::uint64_t n_blocks, std::uint64_t block_bytes);
    ~KvStreamHostPool();
    KvStreamHostPool(const KvStreamHostPool&)            = delete;
    KvStreamHostPool& operator=(const KvStreamHostPool&) = delete;
    KvStreamHostPool(KvStreamHostPool&&) noexcept;
    KvStreamHostPool& operator=(KvStreamHostPool&&) noexcept;

    [[nodiscard]] std::uint8_t* data() noexcept { return data_; }
    [[nodiscard]] const std::uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] std::uint8_t* device_view() noexcept { return device_view_; }
    [[nodiscard]] const std::uint8_t* device_view() const noexcept { return device_view_; }
    [[nodiscard]] std::uint64_t n_blocks() const noexcept { return n_blocks_; }
    [[nodiscard]] std::uint64_t block_bytes() const noexcept { return block_bytes_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return n_blocks_ * block_bytes_; }
    [[nodiscard]] std::uint8_t* block(std::uint64_t b) noexcept { return data_ + b * block_bytes_; }
    [[nodiscard]] const std::uint8_t* block(std::uint64_t b) const noexcept { return data_ + b * block_bytes_; }

private:
    std::uint8_t* data_        = nullptr;
    std::uint8_t* device_view_ = nullptr;
    std::uint64_t n_blocks_    = 0;
    std::uint64_t block_bytes_ = 0;
};


// RAII owner of one layer's device half of the 4-token KV stream: page_table/slot_block/slot_ref/
// slot_stamp/seen_stamp/ctl/miss arrays plus the n_slots x block_bytes device K/V slot storage.
// `reset()` puts the residency map in the cold state (all slots free, ctl zero). This is the object
// qsa_layer will hold per indexed layer; the host authority is `KvStreamHostPool`.
class KvStreamDeviceState {
public:
    // `host_visible_control` (task-22 A7 fallback): false allocates the resolver control block and
    // miss arrays in device memory only (no mapped pinned allocation), for the device-resident
    // streamed KV mode where the host never reads them and the OS may refuse host pinning.
    KvStreamDeviceState(std::int32_t n_blocks, std::int32_t n_slots, std::uint64_t block_bytes,
                        bool host_visible_control = true);
    ~KvStreamDeviceState();
    KvStreamDeviceState(const KvStreamDeviceState&)            = delete;
    KvStreamDeviceState& operator=(const KvStreamDeviceState&) = delete;
    KvStreamDeviceState(KvStreamDeviceState&&) noexcept;
    KvStreamDeviceState& operator=(KvStreamDeviceState&&) noexcept;

    [[nodiscard]] KvStreamDeviceMap map() const noexcept { return map_; }
    [[nodiscard]] std::uint8_t* slots() noexcept { return slots_; }
    [[nodiscard]] const std::uint8_t* slots() const noexcept { return slots_; }
    [[nodiscard]] std::int32_t n_slots() const noexcept { return map_.n_slots; }
    [[nodiscard]] std::uint64_t block_bytes() const noexcept { return block_bytes_; }
    // Host views of the mapped-pinned miss list and control block. Valid after the stream has
    // synchronized; the resolver writes them from the device view in map().
    [[nodiscard]] const std::int32_t* host_ctl() const noexcept { return ctl_host_; }
    [[nodiscard]] const std::int32_t* host_miss_block() const noexcept { return miss_block_host_; }
    [[nodiscard]] const std::int32_t* host_miss_slot() const noexcept { return miss_slot_host_; }
    // task-22 (A7): number of resolver control-block/miss arrays allocated in device memory
    // rather than mapped pinned memory (false for the ordinary host-visible mode).
    [[nodiscard]] bool control_host_visible() const noexcept { return control_mapped_; }
    void reset(cudaStream_t stream = nullptr);
    // task-22 (A7): device-resident streamed KV. Requires n_slots == n_blocks and writes the
    // identity residency map: page_table[b] = b, slot_block[s] = s, slot_ref = 1, stamps/ctl/work
    // zero. Every 4-token block already owns its device slot, so no resolver/upload runs and the
    // sparse GQA read consumes the slots directly. The launch is asynchronous on `stream`.
    void reset_identity(cudaStream_t stream = nullptr);

private:
    KvStreamDeviceMap map_{};
    std::int32_t* ctl_host_ = nullptr;
    std::int32_t* miss_block_host_ = nullptr;
    std::int32_t* miss_slot_host_ = nullptr;
    std::uint8_t* slots_ = nullptr;
    std::uint64_t block_bytes_ = 0;
    bool control_mapped_ = true;
};

// Host-driven Phase B upload: synchronize the resolver, read the small miss list to the host,
// pin each block into the bounded host-tier window, and queue pinned-host->device-slot copies.
// This is the bridge used while the old full-pinned host pool is being retired. It synchronizes
// `stream` and fails explicitly on resolver overflow or when misses exceed the pinned window.
void kv_stream_upload_missed_host(KvStreamDeviceState& state, KvStreamHostTier& host,
                                  cudaStream_t stream);

// GPU-only upload through the host tier's pinned window (no host readback/sync): each miss block
// is looked up in host_slot_table and copied from host_window + slot*block_bytes. A negative
// mapping raises ctl[3] instead of dereferencing invalid memory. Used by the conservative prefill
// path where all possible target blocks of the visible prefix were pre-pinned.
void kv_stream_upload_missed_window(const KvStreamDeviceMap& map,
                                    const std::int32_t* host_slot_table,
                                    const std::uint8_t* host_window_device,
                                    std::uint8_t* device_slots, std::uint64_t block_bytes,
                                    cudaStream_t stream);

// Range upload through the pinned window: copies miss entries [first, first+count) using the
// host slot table. count < 0 means the whole list (first ignored), the direct/pre-pinned path.
void kv_stream_upload_missed_window_range(const KvStreamDeviceMap& map, std::int32_t first,
                                          std::int32_t count,
                                          const std::int32_t* host_slot_table,
                                          const std::uint8_t* host_window_device,
                                          std::uint8_t* device_slots, std::uint64_t block_bytes,
                                          cudaStream_t stream);

// Mapped miss-list batch pager (the demand path). Synchronizes the stream once, reads the
// resolver's miss list from mapped pinned memory, pins each batch into the host window and
// launches one upload-range kernel per batch. Slots are reused only after the previous batch's
// window-release event (recorded on `stream` by the tier) completes. Leaves device slots valid
// for the sparse-GQA launch that follows on `stream`; throws on resolver overflow.
void kv_stream_upload_missed_batch(KvStreamDeviceState& state, KvStreamHostTier& host,
                                   cudaStream_t stream);

// task-41: `kv_stream_upload_missed_batch` with the overflow check folded into its one stream
// synchronisation. Returns false when the last resolver call overflowed (the residency map is
// unchanged and nothing is uploaded) instead of throwing; returns true after the misses have
// been pinned and their upload queued on `stream`. Hard errors (geometry mismatch, a bad miss
// entry, a synchronize failure) still throw. Lets the qsa_layer demand loop pay one host sync per
// accepted query group rather than one for the overflow check and one for the upload.
[[nodiscard]] bool kv_stream_upload_missed_batch_or_overflow(KvStreamDeviceState& state,
                                                             KvStreamHostTier& host,
                                                             cudaStream_t stream);

// Synchronizes `stream` and returns whether the last resolver call overflowed the slot list.
// The residency map is left unchanged on overflow, so the caller may retry the same queries in
// smaller query groups.
[[nodiscard]] bool kv_stream_resolver_overflow(KvStreamDeviceState& state, cudaStream_t stream);

// Resolver + host-driven upload step for the Phase B host tier (same inputs as the legacy
// kv_stream_resolve_qsa_step, but the miss list is consumed through kv_stream_upload_missed_host).
void kv_stream_resolve_qsa_host_step(KvStreamDeviceState& state, KvStreamHostTier& host,
                                     const std::int32_t* ids, const std::int32_t* counts,
                                     const std::int32_t* positions, const std::int32_t* valid,
                                     const std::int32_t* table_rows, std::int32_t tokens,
                                     std::int32_t batch, std::int64_t blocks_per_row,
                                     std::int32_t cap, cudaStream_t stream);


// One QSA layer's per-step KV-stream call: run the residency planner over the selected 4-token
// blocks on `state` and upload the missed blocks from `host` into the chosen device slots, in order
// on `stream`. The caller then launches `qsa_sparse_gqa` against the state's slot buffer/map.
// This is the composition qsa_layer will invoke between qsa_indexer and qsa_sparse_gqa.
void kv_stream_resolve_step(KvStreamDeviceState& state, const KvStreamHostPool& host,
                            const std::int32_t* ids, const std::int32_t* counts, std::int32_t n_q,
                            std::int32_t cap, std::int32_t stamp, cudaStream_t stream);

// QSA-native composition of the resolver and miss upload. All geometry is read on device except
// the fixed launch sizes; no host synchronisation is needed between indexer and sparse attention.
void kv_stream_resolve_qsa_step(KvStreamDeviceState& state, const KvStreamHostPool& host,
                                const std::int32_t* ids, const std::int32_t* counts,
                                const std::int32_t* positions, const std::int32_t* valid,
                                const std::int32_t* table_rows, std::int32_t tokens,
                                std::int32_t batch, std::int64_t blocks_per_row,
                                std::int32_t cap, cudaStream_t stream);


// Up to 16 independent layers resolved in one kernel launch: block l (one thread) runs the serial
// planner for layer l against its own map, so layers execute concurrently on different SMs; host
// uploads then launch per layer on the same stream. This is the grouped form qsa_layer will use
// across the indexed layers (Strata kv_stream_resolve_groups).
inline constexpr int kKvStreamLayerMax = 16;
struct KvStreamLayerStep {
    KvStreamDeviceMap map{};
    const std::int32_t* ids = nullptr;
    const std::int32_t* counts = nullptr;
    const std::uint8_t* host_blocks_device = nullptr;
    std::uint8_t* device_slots = nullptr;
    std::int32_t stamp = 0;
};
struct KvStreamLayerGroup {
    KvStreamLayerStep layers[kKvStreamLayerMax]{};
    std::int32_t n_layers = 0;
    std::int32_t n_q = 0;
    std::int32_t cap = 0;
    std::uint64_t block_bytes = 0;
};
void kv_stream_resolve_layers(const KvStreamLayerGroup& group, cudaStream_t stream);


// Write-path helper for qsa_prepare: copy one 4-token block from a device source (e.g. the append
// kernel's staging buffer) into the pinned host pool. This is the host-authoritative side of a
// token append; a future qsa_prepare writes the device-resident slot too when the block is hot.
// `device_src` must be block_bytes long and device-accessible. D2H is queued on `stream`.
void kv_stream_store_host_block(KvStreamHostPool& host, std::int32_t block,
                                const std::uint8_t* device_src, cudaStream_t stream);

} // namespace ninfer::ops::detail::qsa
