#pragma once

#include "core/prefetch.h"
#include "models/qwen3_8_flash/ple/table.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace ninfer::models::qwen3_8_flash::ple_detail {

// A page that faults in from the page cache costs 1.36 us (ledger 121, 40 574 pages measured); one
// the cache does not hold costs 74 us, and a standby page in this process's mapping measured 100 us.
// Nothing sits in between, so one block of pages answers which side a window is on.
inline constexpr std::uint64_t kPleColdPageNs = 10'000;

struct PlePrefetchStats {
    std::uint64_t pages        = 0; // page claims the planner handed out
    std::uint64_t scheduled    = 0; // claims covered by a job the scheduler accepted
    std::uint64_t jobs         = 0;
    std::uint64_t skipped_jobs = 0; // jobs the filler stopped short of (cold mapping, window done)
    std::uint64_t fault_ns     = 0; // the filler's own establishing time
    std::uint64_t backpressure = 0; // scheduler refusals the planner had to wait out
    bool cold                  = false;
};

// Ledger 122: the PLE window's page set, established ahead of the reader that consumes it.
//
// Nothing is copied and nothing is staged: the table lives in the artifact's own mapping, so a page
// whose mapping is faulted in is served to the reader where it already is. What this owner bounds is
// how far the filler may run *ahead* of the consumer (a byte budget expressed as jobs in flight,
// default 10 MiB) - the bytes belong to the page cache the expert host tier already reads from, and
// ledger 121 measured that adding an anonymous copy of this table costs 40% of prefill throughput.
//
// `core::Prefetcher` is the scheduler: one job is one batch of the plan's pages (1 MiB by default),
// its byte ceiling is the backpressure that paces the planner, and its worker is the filler thread.
// The consumer never waits for the filler: a page it needs first is faulted in by the reader itself
// (same 1.36 us), which is why a warm window costs the reader nothing extra and a cold one costs it
// no more than it did before. The filler's second role is to measure that: a window whose pages are
// not in the page cache is reported through `cold()` and the reader stops using the mapping.
class PagePrefetch {
public:
    PagePrefetch(const ple::TableSource& table, std::uint32_t job_pages, std::size_t lookahead_bytes,
                 std::uint32_t lanes, std::uint32_t chunk_pages = 32);
    ~PagePrefetch();
    PagePrefetch(const PagePrefetch&)            = delete;
    PagePrefetch& operator=(const PagePrefetch&) = delete;

    // A mapped view exists for every file the table spans. Without one the mechanism is off and
    // every page keeps the read-queue path.
    [[nodiscard]] bool usable() const noexcept { return usable_; }
    // The filler measured disk-fault costs: the mapping is not standing on the page cache, so the
    // reader must keep reading pages through the queue instead of touching the view.
    [[nodiscard]] bool cold() const noexcept { return cold_.load(std::memory_order_relaxed); }

    // Planner: one page in plan order.
    void add(std::uint32_t file, std::uint64_t offset);
    // Enqueues the pages planned since the last job even when the batch is not full.
    void flush();
    // The window is ready; the filler has nothing left to establish. Idempotent per window.
    void stop();
    // Drops every claim. Waits for the job in flight first: a job reads the claims it was given.
    void reset();

    // The filler's own reading of "is the mapping cheap". The consumer is the one that pays the
    // fault, so it is also the one that decides: a block of pages whose average touch is a disk
    // fault's cost hands the rest of the window to the read queue (ledger 122: the PLE table's
    // pages are only cheap once they are in this process's working set, and a standby page can cost
    // 100 us against the queue's 2.3 us/page at depth 128 - measured on the PPL corpus).
    void note_page_cost(std::uint64_t nanoseconds, std::uint32_t pages) {
        if (pages == 0 || cold_.load(std::memory_order_relaxed)) return;
        if (nanoseconds / pages <= kPleColdPageNs) return;
        cold_.store(true, std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        stats_.cold = true;
    }
    // The page's bytes where the artifact holds them, and how many are readable.
    [[nodiscard]] const std::byte* page(std::uint32_t file, std::uint64_t offset,
                                        std::size_t& available) const;
    [[nodiscard]] PlePrefetchStats stats() const;

private:
    struct Claim {
        std::uint64_t offset = 0;
        std::uint32_t file   = 0;
        std::uint32_t bytes  = 0;
    };

    void submit(std::uint32_t first, std::uint32_t last);
    void run_job(std::uint32_t first, std::uint32_t last) noexcept;

    const ple::TableSource& table_;
    std::uint32_t job_pages_;
    std::uint32_t lanes_;
    std::uint32_t chunk_pages_;
    bool usable_ = false;
    std::vector<const std::byte*> views_;    std::vector<std::uint64_t> file_bytes_;
    core::Prefetcher scheduler_;

    mutable std::mutex mutex_;
    std::deque<Claim> claims_;
    std::uint32_t scheduled_ = 0; // claims covered by an accepted job
    std::atomic<bool> cold_{false};    std::atomic<bool> stopped_{false};
    PlePrefetchStats stats_{};
};

} // namespace ninfer::models::qwen3_8_flash::ple_detail
