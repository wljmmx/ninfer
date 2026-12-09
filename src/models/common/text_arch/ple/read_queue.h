#pragma once

#include "artifact/backing.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::models::text_arch::ple_detail {

enum class ReadAdmission { Accepted, Full };

// One aligned page read: `buffer` indexes the staging slab supplied at construction.
struct ReadRequest {
    std::size_t file    = 0;
    std::size_t buffer  = 0;
    std::uint64_t offset = 0;
    std::uint64_t tag    = 0;
};

struct ReadCompletion {
    std::size_t buffer = 0;
    std::size_t bytes  = 0;
    std::uint64_t tag  = 0;
    // A keep-alive read retired through the reserved slot. It carries no row bytes to decode; it
    // exists only to keep the device awake, so its failure is reported here, not as a row error.
    bool keepalive = false;
    std::exception_ptr error;
};

// port (sm_89): upstream uses io_uring through core/io/read_queue. Windows has no io_uring, so
// this queue keeps the same contract (io_depth aligned reads in flight, retire by completion tag)
// on artifact::InputFile's overlapped + event pairs. Every request is a
// kPayloadAlignment-sized read from a kPayloadAlignment-aligned offset into an aligned buffer.
//
// Ledger 120: `cached` selects the read path. It defaults to the cache manager (buffered,
// RANDOM_ACCESS) because NO_BUFFERING on a file the engine also maps serialises every read against
// the mapped section, which makes io_depth irrelevant; the direct path stays selectable so the two
// can be A/B'd on one binary.
//
// The first `depth` slots are the page buffers the caller supplies. One slot past them is reserved
// for keep-alive reads (Strata's PleReader::set_keepalive): one small periodic read, taken only while
// no page read is in flight, to keep the SSD awake between windows. The reserved slot is why the
// slab must be at least (depth + 1) * read_bytes.
class ReadQueue {
public:
    ReadQueue(const artifact::FileBacking&, std::span<std::byte> slab, std::uint32_t depth,
              std::size_t read_bytes, bool cached = true);
    ~ReadQueue();
    ReadQueue(const ReadQueue&)            = delete;
    ReadQueue& operator=(const ReadQueue&) = delete;

    [[nodiscard]] ReadAdmission try_enqueue(const ReadRequest&);
    // A keep-alive read through the reserved slot. It is not a page of anything: it has its own
    // slot, tag 0, and never counts as row work.
    [[nodiscard]] ReadAdmission try_enqueue_keepalive(std::size_t file, std::uint64_t offset);
    void submit();
    [[nodiscard]] std::size_t poll(std::span<ReadCompletion>);
    // Blocks until at least one in-flight read retires, or until wake() with no outstanding read.
    void wait();
    // `wait()` bounded by a timeout: used for the keep-alive period, when nothing is in flight and
    // the caller wants to come back in time to issue the next read.
    void wait_for(std::uint64_t microseconds);
    void wake();
    // A keep-alive read that could not even be submitted disables keep-alive; the reader interposes
    // this so a device hiccup costs the keep-alive, never the window.
    [[nodiscard]] bool take_keepalive_failure();
    [[nodiscard]] std::size_t outstanding() const noexcept;
    // The most reads this queue has ever had in flight at once, and how many times a caller had to
    // block for one. A depth that is never reached is a request-issuing bug, not a device limit.
    std::size_t peak_outstanding() const noexcept { return peak_outstanding_; }

private:
    struct Slot {
        std::unique_ptr<artifact::DirectReadState> state;
        std::size_t file  = 0;
        std::uint64_t tag = 0;
        bool in_flight    = false;
        bool keepalive    = false;
    };

    std::size_t free_buffer() const;
    void submit_locked();

    const artifact::FileBacking& backing_;
    std::span<std::byte> slab_;
    std::vector<Slot> slots_;
    std::uint32_t page_depth_ = 0;
    std::size_t read_bytes_   = 0;
    bool cached_              = true;
    bool keepalive_failed_    = false;
    std::deque<ReadRequest> pending_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool woken_ = false;
    std::size_t peak_outstanding_ = 0;
};

// Page-aligned staging storage for direct reads. The slab outlives every queued read.
class AlignedSlab {
public:
    AlignedSlab(std::size_t bytes, std::size_t alignment);
    ~AlignedSlab();
    AlignedSlab(const AlignedSlab&)            = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;

    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

private:
    std::byte* data_  = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace ninfer::models::text_arch::ple_detail
