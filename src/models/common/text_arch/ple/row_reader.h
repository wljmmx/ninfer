#pragma once

#include "models/common/text_arch/ple/prepare.h"

#include <exception>

namespace ninfer::models::text_arch::ple_detail {

// Controller auto selection for the persistent PLE row cache. The automatic default is the 8-way
// set-associative true-LRU set (Strata's PleReader row cache): it is bit-exact with the historical
// 4-way round-robin cache and the same budget holds more rows. The env channel is an explicit
// operator override only:
//   unset -> auto (8-way LRU; a budget too small for one 8-way set falls back to the 4-way set)
//   NINFER_PLE_ROW_LRU=0 -> opt out, historical 4-way round-robin
//   NINFER_PLE_ROW_LRU=1 -> force 8-way LRU
enum class RowCacheLayout : std::uint8_t { RoundRobin4 = 0, Lru8 = 1 };
enum class RowCacheSelection : std::uint8_t {
    AutoLru8 = 0,
    AutoFallback4 = 1,
    EnvLru8 = 2,
    EnvFallback4 = 3,
    EnvOptOut4 = 4,
    Disabled = 5,
};

struct RowCacheDecision {
    RowCacheLayout layout           = RowCacheLayout::Lru8;
    RowCacheSelection selection     = RowCacheSelection::AutoLru8;
    std::uint32_t ways              = 8;
    std::uint32_t sets              = 0;
    std::uint64_t rows_capacity     = 0;
    std::size_t cache_bytes         = 0;
    bool constructed                = false; // set only in last_decision()
};

// The decision a RowReader with this cache budget would take (pure; reads the env override).
[[nodiscard]] RowCacheDecision ple_row_cache_decision(std::size_t cache_bytes) noexcept;
// The decision the most recently constructed RowReader actually took, for /control/state.
[[nodiscard]] RowCacheDecision ple_row_cache_last_decision() noexcept;
[[nodiscard]] const char* ple_row_cache_layout_name(RowCacheLayout layout) noexcept;
[[nodiscard]] const char* ple_row_cache_selection_name(RowCacheSelection selection) noexcept;
[[nodiscard]] const char* ple_row_cache_reason(RowCacheSelection selection) noexcept;

// Single-threaded row preparation mechanism. Each owner borrows a contiguous BF16 output;
// destination row i occupies [160*i,160*(i+1)). Each destination is requested at most once.
// Cancel suppresses output writes; release additionally requires all its reads to retire.
// Only wake() is cross-thread. Capacity includes retained rows of all unreleased owners.
class RowReader {
public:
    RowReader(const ple::TableSource&, std::uint32_t owners, std::uint32_t rows_per_owner,
              std::uint32_t io_depth, std::size_t cache_bytes, bool io_cached = true);
    ~RowReader();
    RowReader(const RowReader&)            = delete;
    RowReader& operator=(const RowReader&) = delete;

    void begin(std::uint32_t owner, std::span<std::uint16_t> output, bool required);
    void request(std::uint32_t owner, std::uint32_t destination, std::uint32_t row);
    void cancel(std::uint32_t owner, std::uint32_t begin, std::uint32_t end);
    void prioritize(std::uint32_t owner);
    void release(std::uint32_t owner);
    void pump();
    // Strata's PleReader::set_keepalive: while rows are being asked for, one small read every
    // `period_ms` keeps the SSD awake between windows, provided no page is queued or in flight.
    // `period_ms` 0 disables it; `window_s` is how long after the last request it may still issue.
    // Call from the preparation thread (the thread that pumps and waits), not concurrently.
    void set_keepalive(double period_ms, double window_s);
    [[nodiscard]] bool runnable() const noexcept;
    void wait();
    void wake();
    // The owner hashes on its own thread; the nanoseconds it spends there are added to the stats so
    // one record answers "where did the window's time go".
    void record_hash(std::uint64_t nanoseconds);

    [[nodiscard]] std::size_t pending(std::uint32_t owner) const;
    [[nodiscard]] bool drained(std::uint32_t owner) const;
    [[nodiscard]] std::exception_ptr error(std::uint32_t owner) const;
    [[nodiscard]] PleReadStats stats() const noexcept;
    [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::text_arch::ple_detail
