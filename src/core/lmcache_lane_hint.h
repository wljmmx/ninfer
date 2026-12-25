#pragma once

// Lane/destination-slot hint policy for LMCache restores.
//
// The engine admission decides which lane/state slot a request will use and may pass that slot to
// CheckpointCacheBackend::fetch. A transport whose shards are lane-agnostic (today's per-pass v2
// shards) still validates the hint against the configured max_concurrency C and falls back to lane
// 0, which is safe because the state image does not belong to a particular lane. The same C is the
// connection and header-fanout budget; nothing here assumes a fixed lane count such as 4.

#include <algorithm>
#include <cstdint>
#include <optional>

namespace ninfer::core::lmcache {

[[nodiscard]] inline std::uint32_t
destination_lane_slot(std::optional<std::uint32_t> hint, std::uint32_t max_concurrency) noexcept {
    if (!hint || max_concurrency == 0 || *hint >= max_concurrency) { return 0; }
    return *hint;
}

[[nodiscard]] inline std::uint32_t
lane_fetch_concurrency(std::uint32_t max_concurrency) noexcept {
    return std::max<std::uint32_t>(1, max_concurrency);
}

} // namespace ninfer::core::lmcache
