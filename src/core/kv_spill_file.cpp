#include "core/kv_spill_file.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ninfer {
namespace {

[[noreturn]] void fail(const std::string& what, const std::filesystem::path& path) {
    throw std::runtime_error(what + ": " + path.string());
}

} // namespace

KVSpillFile::KVSpillFile(std::filesystem::path path, std::size_t capacity_bytes,
                         std::size_t extent_bytes, std::size_t disk_headroom_bytes, bool sparse)
    : path_(std::move(path)), extent_bytes_(extent_bytes) {
    if (extent_bytes == 0) { throw std::invalid_argument("KV spill extent must be positive"); }
    if (capacity_bytes < extent_bytes) {
        throw std::invalid_argument("KV spill file holds less than one extent");
    }
    if (path_.has_parent_path()) {
        std::error_code error;
        std::filesystem::create_directories(path_.parent_path(), error);
        if (error) { fail("KV spill directory", path_); }
    }
    const auto extents = capacity_bytes / extent_bytes;
    if (extents > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("KV spill file holds too many extents");
    }
    slots_.resize(extents);
    if (extents > std::numeric_limits<std::size_t>::max() / extent_bytes) {
        throw std::invalid_argument("KV spill file size overflows");
    }
    const std::size_t total_bytes = static_cast<std::size_t>(extents) * extent_bytes;
    capacity_bytes_      = total_bytes;
    disk_headroom_bytes_ = disk_headroom_bytes;
    slot_written_.assign(extents, std::uint8_t(0));
    // Check the volume before creating the file. resize_file() is SetEndOfFile on Windows/NTFS,
    // which reserves the whole length in clusters immediately; a capacity sized from the logical
    // KV payload is therefore a real disk commitment even if nothing is written yet. Space-query
    // failure is allowed (some redirected/remote paths have no usable free-space answer) but
    // warned once; an unrepresentable requirement is refused below.
    std::error_code directory_error;
    const std::filesystem::path directory =
        path_.has_parent_path() ? path_.parent_path()
                                : std::filesystem::current_path(directory_error);
    std::error_code space_error;
    const std::filesystem::space_info volume = std::filesystem::space(directory, space_error);
    const std::uintmax_t headroom = static_cast<std::uintmax_t>(disk_headroom_bytes);
    const std::uintmax_t required =
        static_cast<std::uintmax_t>(total_bytes) >
                std::numeric_limits<std::uintmax_t>::max() - headroom
            ? std::numeric_limits<std::uintmax_t>::max()
            : static_cast<std::uintmax_t>(total_bytes) + headroom;
    if (space_error) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                         "[spill] disk-space check unavailable (%s); allowing %s without a free "
                         "space guarantee\n",
                         space_error.message().c_str(), path_.string().c_str());
            std::fflush(stderr);
        }
    } else if (volume.available < required) {
        constexpr std::uintmax_t kMib = 1024ULL * 1024ULL;
        const auto mib = [kMib](std::uintmax_t bytes) {
            return static_cast<unsigned long long>(bytes / kMib + (bytes % kMib != 0 ? 1U : 0U));
        };
        throw std::runtime_error(
            "KV spill file needs " + std::to_string(mib(required)) + " MiB free (" +
            std::to_string(mib(static_cast<std::uintmax_t>(total_bytes))) + " MiB file + " +
            std::to_string(mib(headroom)) + " MiB headroom) but the target volume has " +
            std::to_string(mib(volume.available)) + " MiB available: " + path_.string());
    }
    // Create/truncate and reserve the full length. NTFS charges it now; other filesystems may
    // leave it sparse, but nothing may rely on that. A later I/O failure in write() is rolled
    // back by the caller (HostKVExtentStore::spill).
    bool created = false;
    bool sparse_active = false;
    try {
        {
            std::ofstream create(path_, std::ios::binary | std::ios::trunc);
            if (!create) { fail("KV spill file open", path_); }
            created = true;
        }
#ifdef _WIN32
        // task-37 sparse opt-in: set the sparse flag on the empty file BEFORE resize_file
        // (SetEndOfFile) so the full logical length is recorded without allocating clusters.
        if (sparse) {
            HANDLE handle = CreateFileW(path_.wstring().c_str(), GENERIC_READ | GENERIC_WRITE,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                DWORD returned = 0;
                if (DeviceIoControl(handle, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned,
                                    nullptr) != 0) {
                    sparse_active = true;
                } else {
                    const DWORD sparse_error = GetLastError();
                    std::fprintf(stderr,
                                 "[spill] sparse unavailable path=%s (Win32 error %lu); "
                                 "fallback=fixed\n",
                                 path_.string().c_str(),
                                 static_cast<unsigned long>(sparse_error));
                    std::fflush(stderr);
                }
                (void)CloseHandle(handle);
            }
        }
#else
        (void)sparse;
#endif
        std::error_code resize_error;
        std::filesystem::resize_file(path_, total_bytes, resize_error);
        if (resize_error) { fail("KV spill file preallocate", path_); }
        file_.open(path_, std::ios::binary | std::ios::in | std::ios::out);
        if (!file_) { fail("KV spill file open", path_); }
        sparse_ = sparse_active;
    } catch (...) {
        // A throwing constructor does not run the destructor; remove the scratch file so a failed
        // resize/open (e.g. disk full) does not leave a partial spill file behind.
        if (file_.is_open()) { file_.close(); }
        if (created) {
            std::error_code remove_error;
            std::filesystem::remove(path_, remove_error);
        }
        throw;
    }
}

KVSpillFile::~KVSpillFile() {
    if (!file_.is_open()) { return; }
    file_.close();
    std::error_code error;
    // The file is a scratch tier, not a durable store: leaving it behind only wastes disk.
    std::filesystem::remove(path_, error);
}

std::optional<std::uint32_t> KVSpillFile::free_slot() const noexcept {
    // Fast path: a full file is refused immediately instead of rescanning every slot for every
    // candidate extent in HostKVExtentStore::spill_redundant().
    if (static_cast<std::size_t>(resident_) == slots_.size()) { return std::nullopt; }
    for (std::uint32_t slot = 0; slot < slots_.size(); ++slot) {
        if (!slots_[slot].occupied) { return slot; }
    }
    return std::nullopt;
}

std::optional<std::uint32_t> KVSpillFile::try_write(std::span<const std::byte> bytes,
                                                    std::uint64_t use_epoch) {
    if (bytes.size() > extent_bytes_) {
        throw std::invalid_argument("KV spill image exceeds one extent");
    }
    const auto free = free_slot();
    if (!free) { return std::nullopt; }
    const std::uint32_t slot = *free;
    // task-37 sparse growth gate: before the first physical write into a sparse slot, check that
    // the volume keeps its 2 GiB headroom and the store stays within its logical capacity. A
    // refusal returns nullopt (the caller keeps the page in its current tier; nothing is
    // overwritten). Fixed-length files are fully allocated at creation and skip this check.
    const bool first_sparse_write =
        sparse_ && slot < slot_written_.size() && slot_written_[slot] == 0;
    if (first_sparse_write) {
        ninfer::runtime::SsdGrowthRequest request;
        request.headroom_bytes = disk_headroom_bytes_;
        request.store_logical_capacity_bytes = capacity_bytes_;
        request.store_allocated_bytes = allocated_bytes_tracked_;
        request.additional_bytes = bytes.size();
        request.required = false;
        std::error_code space_error;
        const std::filesystem::path directory =
            path_.has_parent_path() ? path_.parent_path()
                                    : std::filesystem::current_path(space_error);
        space_error.clear();
        const std::filesystem::space_info space = std::filesystem::space(directory, space_error);
        request.free_known = !space_error;
        request.free_bytes =
            space_error ? 0 : static_cast<std::uint64_t>(space.available);
        const ninfer::runtime::SsdGrowthDecision decision =
            ninfer::runtime::check_ssd_growth(request);
        if (!decision.allowed) {
            ++grow_refusals_;
            last_growth_reason_ = decision.reason;
            if (grow_refusals_ <= 3) {
                constexpr double kMib = 1024.0 * 1024.0;
                std::fprintf(stderr,
                             "[spill] grow refused store=legacy_kv_spill reason=%s "
                             "need_mib=%.3f free_mib=%.1f headroom_mib=%zu shortfall_mib=%.3f "
                             "path=%s\n",
                             ninfer::runtime::ssd_reason_name(decision.reason),
                             static_cast<double>(bytes.size()) / kMib,
                             static_cast<double>(request.free_bytes) / kMib,
                             disk_headroom_bytes_,
                             static_cast<double>(decision.shortfall_bytes) / kMib,
                             path_.string().c_str());
                std::fflush(stderr);
            }
            return std::nullopt;
        }
    }
    seek(slot, 0);
    file_.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    if (!file_) {
        file_.clear();
        fail("KV spill write", path_);
    }
    spilled_bytes_ += bytes.size();
    if (first_sparse_write) {
        if (slot < slot_written_.size()) { slot_written_[slot] = 1; }
        allocated_bytes_tracked_ += bytes.size();
    }
    ++writes_;
    slots_[slot].occupied = true;
    ++resident_;
    slots_[slot].use_epoch = use_epoch;
    return slot;
}

std::uint32_t KVSpillFile::write(std::span<const std::byte> bytes, std::uint64_t use_epoch) {
    const auto slot = try_write(bytes, use_epoch);
    if (!slot) { throw std::runtime_error("KV spill file is full: " + path_.string()); }
    return *slot;
}

void KVSpillFile::read(std::uint32_t slot, std::span<std::byte> out) {
    if (slot >= slots_.size() || !slots_[slot].occupied) {
        throw std::invalid_argument("KV spill read from an empty slot");
    }
    if (out.size() > extent_bytes_) {
        throw std::invalid_argument("KV spill read exceeds one extent");
    }
    seek(slot, 0);
    file_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!file_ || file_.gcount() != static_cast<std::streamsize>(out.size())) {
        file_.clear();
        fail("KV spill read", path_);
    }
    restored_bytes_ += out.size();
}

void KVSpillFile::release(std::uint32_t slot) noexcept {
    if (slot >= slots_.size() || !slots_[slot].occupied) { return; }
    slots_[slot].occupied = false;
    slots_[slot].use_epoch = 0;
    --resident_;
}

void KVSpillFile::seek(std::uint32_t slot, std::streamoff offset) {
    const auto position = static_cast<std::streamoff>(slot) *
                              static_cast<std::streamoff>(extent_bytes_) +
                          offset;
    file_.clear();
    file_.seekg(position, std::ios::beg);
    file_.seekp(position, std::ios::beg);
}

std::uint64_t KVSpillFile::allocated_bytes() const {
    if (!sparse_) { return static_cast<std::uint64_t>(capacity_bytes_); }
#ifdef _WIN32
    DWORD high = 0;
    const DWORD low = GetCompressedFileSizeW(path_.wstring().c_str(), &high);
    if (low != INVALID_FILE_SIZE || GetLastError() == NO_ERROR) {
        return (static_cast<std::uint64_t>(high) << 32) | static_cast<std::uint64_t>(low);
    }
#endif
    return allocated_bytes_tracked_;
}

} // namespace ninfer
