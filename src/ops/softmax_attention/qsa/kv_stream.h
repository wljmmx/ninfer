#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

// Serial GPU reference for the 4-token-block QSA KV-stream residency planner (round 4, 2026-12-15).
// The CPU oracle is `kv_stream_plan.h::KvStreamPlanner`; this kernel must produce the same
// page_table/slot_block, miss list and hit count. One thread executes the whole step: correct but
// not fast; a parallel/CLOCK kernel replaces it once the contract is locked by parity tests.
namespace ninfer::ops::detail::qsa {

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
};

// ids: [cap][n_q] token-major? The callers in qsa_layer use block_ids [selection_blocks, tokens]:
// id(q, i) = ids[i * n_q + q] (selection_blocks stride, tokens n_q). `counts[q]` is the valid count.
// `stamp` is the new epoch (ctl[0] is set to it). ctl[1] carries the CLOCK hand across calls.
void kv_stream_resolve_serial(const KvStreamDeviceMap& map, const std::int32_t* ids,
                              const std::int32_t* counts, std::int32_t n_q, std::int32_t cap,
                              std::int32_t stamp, cudaStream_t stream);

// Upload the missed 4-token blocks produced by `kv_stream_resolve_serial` into the slots the same
// call chose. `host_blocks_device` is the device-side (UVA) view of the pinned host block pool;
// `device_slots` is `n_slots * block_bytes`. The copy is issued on `stream` after the resolve, so
// it must be called on that stream before any attention reads the slots. One-thread reference copy
// (correctness/perf baseline); a coalesced copy replaces it once parity is locked.
void kv_stream_upload_missed(const KvStreamDeviceMap& map, const std::uint8_t* host_blocks_device,
                             std::uint8_t* device_slots, std::uint64_t block_bytes, cudaStream_t stream);

} // namespace ninfer::ops::detail::qsa
