#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::artifact {

// port (sm_89): the artifact is plane-major, so one expert's codes and scales are hundreds of MiB
// apart and reading a single expert costs several seeks. Buffered I/O lets the OS read-ahead hide
// that on a disk; unbuffered I/O only wins where seeks are cheap. Measured on this host: HDD 2.3
// tok/s unbuffered against 61.4 buffered, NVMe 55.8 against 39.3.
enum class ReadMode : std::uint8_t { Buffered, Direct };

// True when the volume behind `path` reports a seek penalty (rotating media). A failed query is
// treated as "no penalty" only for a path without a local volume name; otherwise the conservative
// buffered default wins.
[[nodiscard]] bool volume_incurs_seek_penalty(const std::filesystem::path& path);

// NINFER_EXPERT_IO=buffered|direct overrides; "direct" is still demoted to buffered on a volume
// with a seek penalty, because unbuffered I/O cannot benefit from read-ahead there.
// `artifact_bytes` is the whole model: a model that fits in RAM is worth caching, one that does not
// gains nothing from the page cache and would evict everything else.
[[nodiscard]] ReadMode expert_read_mode(const std::filesystem::path& path,
                                        std::uint64_t artifact_bytes = 0);

// V13-AU: the bounded join. Every overlapped read is joined with a timeout
// (NINFER_IO_JOIN_TIMEOUT_MS, default 60 s, clamped to [1 s, 1 h]); a volume that stops completing
// I/O is cancelled and reported as ArtifactTimeoutError instead of blocking the calling thread
// forever. This host has twice produced a volume that stalled mid-read and then wedged the desktop
// once the engine blocked in GetOverlappedResult; a stalled disk must be a clean engine error the
// caller fails fast on, never an unkillable process.
class ArtifactTimeoutError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

[[nodiscard]] bool is_io_timeout(const std::exception& error) noexcept;
[[nodiscard]] unsigned io_join_timeout_ms();

// State for one in-flight aligned direct read. Windows keeps a OVERLAPPED op
// with its own manual-reset event so several reads can be issued concurrently
// on the same FILE_FLAG_OVERLAPPED handle (NVMe queue depth); POSIX has no
// equivalent here and completes synchronously inside complete_direct_read.
class DirectReadState {
public:
    DirectReadState();
    ~DirectReadState();
    DirectReadState(const DirectReadState&)            = delete;
    DirectReadState& operator=(const DirectReadState&) = delete;
    DirectReadState(DirectReadState&&)                 = delete;
    DirectReadState& operator=(DirectReadState&&)     = delete;

private:
    friend class InputFile;
#ifdef _WIN32
    void* op_event_ = nullptr;  // HANDLE, manual reset
    void* op_       = nullptr;  // OVERLAPPED, heap-stable across the call
    void* file_     = nullptr;  // HANDLE captured at begin for abandoned joins
    bool issued_    = false;
    bool abandoned_ = false;    // V13-AU: not even a cancel retired it; the destructor leaks instead
    bool inline_completed_ = false;
    std::uint32_t inline_bytes_ = 0;
#else
    std::uint64_t offset_    = 0;
    std::byte* destination_ = nullptr;
    std::size_t requested_  = 0;
#endif
};

// Direct reads require aligned offsets and buffers. A short final direct block is allowed;
// read_exact always requires the complete requested byte range.
class InputFile {
public:
    explicit InputFile(std::filesystem::path path);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;

    // Async pair: begin_direct_read issues one aligned NO_BUFFERING read without
    // blocking (Windows) and returns immediately; complete_direct_read joins it.
    // A single state object may host one read at a time. begin_direct_read may
    // complete inline (short EOF); complete_direct_read then returns that count.
    void begin_direct_read(std::uint64_t offset, std::span<std::byte> destination,
                           DirectReadState& state) const;
    [[nodiscard]] std::size_t complete_direct_read(DirectReadState& state) const;
    // port (sm_89): non-blocking readiness and an explicit blocking wait, so the PLE row reader can
    // keep io_depth overlapped reads in flight and retire them as their events signal.
    [[nodiscard]] bool direct_read_ready(const DirectReadState& state) const;
    // Returns false only on timeout; the read stays in flight then.
    [[nodiscard]] bool wait_direct_read(const DirectReadState& state, unsigned timeout_ms) const;

    // Ledger 120: the same pair for a hash-addressed table. A NO_BUFFERING read on a file that the
    // process also maps (map_view) is serialised by the memory manager against that section, so
    // raising the queue depth buys nothing: measured on the PLE table, 40 574 rows at depth 128 ran
    // at 16 k IOPS (8.7 ms per read, identical to depth 1) and the same rows through the cache
    // manager at the same depth ran at 98 k IOPS. These reads therefore take a buffered handle with
    // read-ahead off, which is the page cache the mapping already serves. No alignment is required.
    void begin_random_read(std::uint64_t offset, std::span<std::byte> destination,
                           DirectReadState& state) const;
    [[nodiscard]] std::size_t complete_random_read(DirectReadState& state) const;
    [[nodiscard]] bool random_read_ready(const DirectReadState& state) const;
    [[nodiscard]] bool wait_random_read(const DirectReadState& state, unsigned timeout_ms) const;

    // Ledger 113: the deep fill leg. `lane` names one producer thread and owns its own handles, so
    // the kernel sees one queue per worker instead of every read of every worker behind one; the
    // reads are buffered (an expert's plane offsets and lengths are not page multiples, so
    // FILE_FLAG_NO_BUFFERING cannot express them) and overlapped, which is what lets one lane keep
    // dozens of them in flight. `direct` picks the NO_BUFFERING handle for a segment that happens
    // to be page aligned on both ends, so a reader configured for ReadMode::Direct still bypasses
    // the page cache where the layout allows it.
    void begin_lane_read(unsigned lane, std::uint64_t offset, std::span<std::byte> destination,
                         DirectReadState& state, bool direct = false) const;
    // Joins one lane read on the handle that issued it (not on direct_file_, which one lane may not
    // own). Returns the bytes produced.
    [[nodiscard]] std::size_t complete_lane_read(DirectReadState& state) const;
    // V13-AU: cancels one in-flight read. Best effort: an operation the driver cannot retire within
    // five seconds is abandoned (its state is leaked on purpose, see the destructor) so a stalled
    // disk can never block a thread that is unwinding an error.
    void cancel_lane_read(DirectReadState& state) const;

    // port (sm_89): read-only view of the whole object, created on first use. A bank that lives in
    // one object can then be addressed where it already is instead of being copied into an arena
    // slot - the copy is what made the host tier pay 20 ms per layer. Null when the mapping fails,
    // which keeps the copying path as the fallback.
    [[nodiscard]] const std::byte* map_view() const;

private:
    std::filesystem::path path_;
    // Buffered positional reads move the kernel file pointer, so concurrent read_exact callers
    // must not interleave their seek/read pairs.
    mutable std::mutex read_mutex_;
#ifdef _WIN32
    void* file_               = nullptr;  // HANDLE, buffered positional reads
    mutable void* direct_file_ = nullptr; // HANDLE, FILE_FLAG_NO_BUFFERING positional reads
    mutable void* random_file_ = nullptr; // HANDLE, FILE_FLAG_RANDOM_ACCESS async reads
    // Ledger 113: one handle set per fill lane, opened on first use. `lane_mutex_` guards the vector
    // itself (a lane can be created while another is reading), never the reads.
    mutable std::mutex lane_mutex_;
    mutable std::vector<void*> lane_buffered_;
    mutable std::vector<void*> lane_direct_;
#else
    int fd_                = -1;
    mutable int direct_fd_ = -1;
#endif
    std::uint64_t bytes_   = 0;
    mutable void* mapping_      = nullptr; // HANDLE, read-only file mapping
    mutable const std::byte* view_ = nullptr; // MapViewOfFile base
};

} // namespace ninfer::artifact
