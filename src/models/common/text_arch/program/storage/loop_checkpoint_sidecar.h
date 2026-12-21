#pragma once

// Loop checkpoint sidecars shared by local checkpoints (CheckpointState) and imported
// third-tier/LMCache sources (TierSource). The payload layer (tier / LMCache) owns how these
// bytes are serialised; binding owns how they are captured and restored into execution rows and
// extra StateImage slots.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::text_arch::detail {

// Streamed-QSA: the checkpoint rows' host K/V blocks (layer-major, `blocks` 4-token blocks per
// layer) and the matching index-plane slices. Index = pass (0..T-1); rows are
// lane + pass * max_concurrency. Pass 0's row can be overwritten by a looped coda request, so a
// local checkpoint carries all rows; an imported record needs the same.
struct LoopQsaStreamSidecar {
    std::uint32_t blocks = 0;
    std::vector<std::vector<std::byte>> kv;
    std::vector<std::vector<std::byte>> index;
};

// Loop pass>=1 StateImage slots (GDN conv/recurrent state, continuation hidden, optional
// dflash-local) live outside the state store's base range. Index = pass - 1. `qsa_tails` are the
// matching per-slot QSA tails (also outside StateImage).
struct LoopStateSidecar {
    std::size_t base_slots = 0;
    std::vector<std::vector<std::byte>> passes;
    std::vector<std::vector<std::byte>> qsa_tails;
};

} // namespace ninfer::models::text_arch::detail
