#pragma once

// task-28: process-wide QSA tier counters / logs (slot_misses, fallback passes, direct/demand
// routes, demand-window hits, A3 chunks, device-resident passes). Feeds the three-tier telemetry
// (`/control/state.tiers` counters are owned by the telemetry task; this is the QSA-side source).
// Host-only atomics; increments are cheap and always on. Logging is gated:
//   NINFER_QSA_TIER_STATS=1 -> cumulative `[qsa-tier-stats] ...` line every 64 QSA layer passes.
//   NINFER_QSA_TIER_EVENTS     -> per-pass `[qsa-route] ...` summary (qsa_layer.cpp).

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ninfer::ops::detail::qsa {

struct QsaTierCounters {
    std::atomic<std::uint64_t> direct_passes{0};       // direct single-pass GQA launches
    std::atomic<std::uint64_t> chunked_passes{0};      // A3 opt-in chunked passes (NINFER_QSA_OVERFLOW_CHUNK)
    std::atomic<std::uint64_t> demand_passes{0};       // passes routed to the demand path
    std::atomic<std::uint64_t> demand_window_hits{0};  // demand first attempt (whole rectangle) accepted
    std::atomic<std::uint64_t> demand_overflows{0};    // demand resolver overflows (attempts + group retries)
    std::atomic<std::uint64_t> demand_groups{0};       // accepted demand groups executed (resolve+upload+GQA)
    std::atomic<std::uint64_t> device_resident_passes{0};  // device-resident fallback/forced passes
    std::atomic<std::uint64_t> host_pool_passes{0};    // legacy non-tiered full-pinned host pool passes
    std::atomic<std::uint64_t> slot_misses{0};         // GPU slot<0 host-fallback reads (probe window)
    std::atomic<std::uint64_t> fallback_passes{0};     // GQA launches whose slot_misses was non-zero
    std::atomic<std::uint64_t> pageable_fallbacks{0};  // runtimes that fell back to the pageable window tier
    std::atomic<std::uint64_t> pageable_tier_layers{0}; // tiered layers built with the pageable window
    std::atomic<std::uint64_t> layer_passes{0};        // total QSA layer passes observed
};

[[nodiscard]] inline QsaTierCounters& qsa_tier_counters() noexcept {
    static QsaTierCounters counters;
    return counters;
}

inline void qsa_tier_stats_add(std::atomic<std::uint64_t>& counter, std::uint64_t value = 1) noexcept {
    counter.fetch_add(value, std::memory_order_relaxed);
}

[[nodiscard]] inline bool qsa_tier_stats_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_QSA_TIER_STATS");
        return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline void qsa_tier_stats_log() noexcept {
    if (!qsa_tier_stats_enabled()) return;
    auto& c = qsa_tier_counters();
    std::fprintf(stderr,
                 "[qsa-tier-stats] layer_passes=%llu direct=%llu chunked=%llu demand=%llu "
                 "demand_window_hits=%llu demand_overflows=%llu demand_groups=%llu "
                 "device_resident=%llu host_pool=%llu slot_misses=%llu fallback_passes=%llu "
                 "pageable_fallbacks=%llu pageable_tier_layers=%llu\n",
                 static_cast<unsigned long long>(c.layer_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.direct_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.chunked_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.demand_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.demand_window_hits.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.demand_overflows.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.demand_groups.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.device_resident_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.host_pool_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(c.slot_misses.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.fallback_passes.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.pageable_fallbacks.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(
                     c.pageable_tier_layers.load(std::memory_order_relaxed)));
    std::fflush(stderr);
}

// Count one QSA layer pass and print the cumulative summary every 64 passes (tier stats on).
inline void qsa_tier_stats_tick() noexcept {
    auto& c = qsa_tier_counters();
    const std::uint64_t n = c.layer_passes.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n % 64) == 0) qsa_tier_stats_log();
}

} // namespace ninfer::ops::detail::qsa
