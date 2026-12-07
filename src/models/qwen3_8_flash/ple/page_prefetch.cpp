#include "models/qwen3_8_flash/ple/page_prefetch.h"

#include "artifact/file_io.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>

namespace ninfer::models::qwen3_8_flash::ple_detail {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t since(Clock::time_point begin) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
}

// A page that faults in from the page cache costs 1.36 us (ledger 121); one the cache does not hold
// costs 74 us. Nothing in between: one job answers whether the mapping is worth using at all.
// (kPleColdPageNs lives in the header: both the filler and the consumer measure against it.)

} // namespace

PagePrefetch::PagePrefetch(const ple::TableSource& table, std::uint32_t job_pages,
                           std::size_t lookahead_bytes, std::uint32_t lanes,
                           std::uint32_t chunk_pages)
    : table_(table), job_pages_(std::max<std::uint32_t>(job_pages, 1)),
      lanes_(std::max<std::uint32_t>(lanes, 1)),
      chunk_pages_(std::max<std::uint32_t>(chunk_pages, 1)),
      // enqueue_item() bounds a payload the caller already holds; here the byte ceiling is the
      // lookahead, expressed as the number of jobs that may be resident at once.
      scheduler_(0, /*min_usefulness=*/0.0,
                 std::max<std::size_t>(2, lookahead_bytes / (std::size_t(job_pages_) * 4096)),
                 /*hard_bytes=*/0) {
    const auto files = table.file_count();
    views_.reserve(files);
    file_bytes_.reserve(files);
    bool mapped = files != 0;
    for (std::size_t i = 0; i < files; ++i) {
        const auto& file = table.file(i);
        views_.push_back(file.map_view());
        file_bytes_.push_back(file.bytes());
        mapped = mapped && views_.back() != nullptr;
    }
    usable_ = mapped;
}

PagePrefetch::~PagePrefetch() { scheduler_.stop(); }

const std::byte* PagePrefetch::page(std::uint32_t file, std::uint64_t offset,
                                    std::size_t& available) const {
    if (!usable_ || file >= views_.size() || views_[file] == nullptr || offset >= file_bytes_[file]) {
        available = 0;
        return nullptr;
    }
    available = static_cast<std::size_t>(file_bytes_[file] - offset);
    return views_[file] + offset;
}

void PagePrefetch::add(std::uint32_t file, std::uint64_t offset) {
    std::uint32_t first = 0;
    std::uint32_t last  = 0;
    bool need_job       = false;
    {
        std::lock_guard lock(mutex_);
        const auto room = file < file_bytes_.size() && offset < file_bytes_[file]
                              ? static_cast<std::uint32_t>(
                                    std::min<std::uint64_t>(file_bytes_[file] - offset, 4096))
                              : 0;
        claims_.push_back(Claim{offset, file, room});
        ++stats_.pages;
        if (room && claims_.size() - scheduled_ >= job_pages_) {
            first    = scheduled_;
            last     = static_cast<std::uint32_t>(claims_.size());
            need_job = true;
        }
    }
    if (need_job) submit(first, last);
}

void PagePrefetch::flush() {
    std::uint32_t first = 0;
    std::uint32_t last  = 0;
    {
        std::lock_guard lock(mutex_);
        if (claims_.size() == scheduled_) return;
        first = scheduled_;
        last  = static_cast<std::uint32_t>(claims_.size());
    }
    submit(first, last);
}

void PagePrefetch::submit(std::uint32_t first, std::uint32_t last) {
    if (first >= last || !usable_ || stopped_.load(std::memory_order_relaxed)) return;
    const std::size_t bytes   = std::size_t(last - first) * 4096;
    std::function<bool()> job = [this, first, last] {
        run_job(first, last);
        return true;
    };
    // Backpressure is the lookahead: the planner cannot run further ahead of the filler than
    // `max_pending` jobs. It is a *refusal*, never a wait: the caller is the layer thread's window
    // opening (through the reader's pump), and a page no job covers is still served from the mapping
    // by the reader itself. Waiting here is what put a 10-20 ms stall inside ple_open.
    if (!scheduler_.enqueue_item(job, bytes, /*due=*/1, /*now=*/0)) {
        std::lock_guard lock(mutex_);
        ++stats_.backpressure;
        return;
    }
    std::lock_guard lock(mutex_);
    scheduled_ = std::max(scheduled_, last);
    stats_.scheduled += last - first;
    ++stats_.jobs;
}

void PagePrefetch::run_job(std::uint32_t first, std::uint32_t last) noexcept {
    // The claims of this job are final (the planner only appends), but the deque is read under the
    // lock so a concurrent push_back cannot be observed mid-update.
    std::vector<Claim> batch;
    {
        std::lock_guard lock(mutex_);
        batch.assign(claims_.begin() + first, claims_.begin() + last);
    }
    const auto begin = Clock::now();
    const auto touch = [this, &batch](std::uint32_t lane) {
        std::byte touched[256];
        for (std::uint32_t at = lane * chunk_pages_; at < batch.size();
             at += lanes_ * chunk_pages_) {
            const auto stop = std::min<std::uint32_t>(std::uint32_t(batch.size()), at + chunk_pages_);
            for (std::uint32_t i = at; i < stop; ++i) {
                if (cold_.load(std::memory_order_relaxed) ||
                    stopped_.load(std::memory_order_relaxed))
                    return;
                const auto& c    = batch[i];
                const auto* base = c.file < views_.size() ? views_[c.file] : nullptr;
                if (base == nullptr || c.bytes == 0) continue;
                // One read of the page's own bytes: that is the fault, and it is the whole cost.
                const auto want = std::min<std::size_t>(c.bytes, sizeof(touched));
                std::memcpy(touched, base + c.offset, want);
                touched[0] = static_cast<std::byte>(touched[0] ^ touched[want - 1]);
            }
        }
    };
    if (lanes_ > 1 && batch.size() > chunk_pages_) {
        std::vector<std::thread> lanes;
        lanes.reserve(lanes_ - 1);
        for (std::uint32_t lane = 1; lane < lanes_; ++lane) lanes.emplace_back(touch, lane);
        touch(0);
        for (auto& lane : lanes) lane.join();
    } else {
        touch(0);
    }
    const auto ns    = since(begin);
    const auto pages = std::max<std::size_t>(batch.size(), 1);
    if (ns / pages > kPleColdPageNs && !cold_.load(std::memory_order_relaxed)) {
        // The mapping is not standing on the page cache: every page is a disk fault, which the read
        // queue serves better (43 us against 74 us cold, ledger 121). Say so once; the reader then
        // keeps taking pages from the queue instead of the view.
        cold_.store(true, std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        stats_.cold = true;
        ++stats_.skipped_jobs;
        return;
    }
    std::lock_guard lock(mutex_);
    stats_.fault_ns += ns;
}

void PagePrefetch::stop() {
    stopped_.store(true, std::memory_order_relaxed);
}

void PagePrefetch::reset() {
    // A job reads the claims it was given, so they may only be dropped once it has finished. This is
    // called from the layer thread's window opening, so it never waits for the filler: if a job is
    // still running, the claims stay and the next window's reset clears them.
    const auto deadline = Clock::now() + std::chrono::milliseconds(1);
    while (scheduler_.pending() != 0 && Clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    std::lock_guard lock(mutex_);
    if (scheduler_.pending() != 0) return; // a running job keeps its claims alive; never free them
    claims_.clear();
    scheduled_ = 0;
    stopped_.store(false, std::memory_order_relaxed);
    // A new window gets its own measurement: the previous window's mapping cost says nothing about
    // this one's pages.
    cold_.store(false, std::memory_order_relaxed);
}

PlePrefetchStats PagePrefetch::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

} // namespace ninfer::models::qwen3_8_flash::ple_detail
