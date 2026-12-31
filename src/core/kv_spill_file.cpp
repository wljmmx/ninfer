#include "core/kv_spill_file.h"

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
                         std::size_t extent_bytes, std::size_t disk_headroom_bytes)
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
    try {
        {
            std::ofstream create(path_, std::ios::binary | std::ios::trunc);
            if (!create) { fail("KV spill file open", path_); }
            created = true;
        }
        std::error_code resize_error;
        std::filesystem::resize_file(path_, total_bytes, resize_error);
        if (resize_error) { fail("KV spill file preallocate", path_); }
        file_.open(path_, std::ios::binary | std::ios::in | std::ios::out);
        if (!file_) { fail("KV spill file open", path_); }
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
    seek(slot, 0);
    file_.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    if (!file_) {
        file_.clear();
        fail("KV spill write", path_);
    }
    spilled_bytes_ += bytes.size();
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

} // namespace ninfer
