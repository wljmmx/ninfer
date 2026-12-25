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

// Default LMCache pool for the v2 path: each of the C concurrent requests may fan its header
// fetch into C ranges, so the pool must hold C*C leases or a request's second range can starve
// another request's first prefetch (the C=2 running=1/waiting=1 case). The configure step caps
// the per-request range count to connections/C, so an explicit smaller pool still cannot
// oversubscribe.
[[nodiscard]] inline std::uint32_t
default_lmcache_connections(std::uint32_t max_concurrency) noexcept {
    const auto c = static_cast<std::uint64_t>(lane_fetch_concurrency(max_concurrency));
    const auto total = c * c;
    return total > 0xffffffffULL ? 0xffffffffU : static_cast<std::uint32_t>(total);
}

} // namespace ninfer::core::lmcache
