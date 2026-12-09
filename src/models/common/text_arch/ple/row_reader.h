#pragma once

#include "models/common/text_arch/ple/prepare.h"

#include <exception>

namespace ninfer::models::text_arch::ple_detail {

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
