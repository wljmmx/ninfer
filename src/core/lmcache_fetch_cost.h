#pragma once

// Geometry-only fetch-cost hint for the engine's prefetch deadline policy.
//
// Pure so the estimates are host-testable; no network lookup and no prompt contents are inspected.
// The v1 fallback object is what the old whole-state bridge would transfer; the v2 primary bytes
// are one pass shard per pass the request is expected to need.

#include "core/lmcache_state_payload.h"
#include "ninfer/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::core::lmcache {

[[nodiscard]] inline CheckpointFetchCost
lmcache_fetch_cost(std::size_t image_bytes, std::size_t chunk_bytes, std::size_t sidecar_capacity,
                   std::size_t v2_sidecar_bytes, std::size_t v2_tail_bytes,
                   std::uint32_t v2_passes, std::size_t prompt_tokens, bool v2_primary,
                   bool v1_fallback_available) noexcept {
    CheckpointFetchCost cost;
    cost.prompt_tokens = static_cast<std::uint32_t>(
        std::min<std::size_t>(prompt_tokens, 0xffffffffULL));
    if (v2_primary) {
        const std::uint64_t shard =
            static_cast<std::uint64_t>(kStateShardHeaderBytes) + image_bytes + v2_tail_bytes +
            v2_sidecar_bytes;
        cost.primary_bytes = shard * std::max<std::uint32_t>(1, v2_passes);
        cost.fallback_bytes =
            v1_fallback_available
                ? static_cast<std::uint64_t>(state_object_bytes(image_bytes, chunk_bytes,
                                                                sidecar_capacity))
                : 0;
    } else {
        cost.primary_bytes =
            static_cast<std::uint64_t>(state_object_bytes(image_bytes, chunk_bytes,
                                                          sidecar_capacity));
        cost.fallback_bytes = 0;
    }
    return cost;
}

} // namespace ninfer::core::lmcache
