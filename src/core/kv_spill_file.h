#pragma once

#include "runtime/engine/ssd_tier_policy.h"

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

// Free space that must remain on the target volume beyond the file's own capacity when the
// spill file is created. Windows/NTFS SetEndOfFile reserves the full file length immediately, so
// the capacity is a real disk commitment, not a sparse promise.
inline constexpr std::size_t kSpillDiskHeadroomBytes = 2ULL << 30;

// task-37: opt-in sparse legacy spill file. Only NINFER_KV_SPILL_SPARSE=1 selects the sparse
// layout; unset/any other value keeps the historical fixed SetLength creation (default OFF
// preserves behaviour). The default argument of the KVSpillFile constructor evaluates this at
// the call site, so HostKVExtentStore's lazy auto-spill path (which is outside this task's write
// scope) picks the opt-in up without a code change there.
inline bool kv_spill_sparse_opt_in() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* value = std::getenv("NINFER_KV_SPILL_SPARSE");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// The third KV tier: a fixed-size file holding whole page-group images.
//
// The Host arena is pinned RAM, so it cannot grow past the machine. When a live sequence needs
// more room than the arena has, a page group that is not needed in RAM is written here and its
// arena extent is released; reading it back is an ordinary buffered file read. The file's full
// length is fixed up front; on Windows/NTFS SetEndOfFile reserves that length immediately (it is
// not sparse), so construction checks the volume has `total + disk_headroom_bytes` free. Slots are
// addressed by index so nothing depends on the OS allocation order.
//
// A slot is owned by its writer until release(). The file NEVER reuses a slot that is still
// occupied: the pages that reference that slot would silently read someone else's bytes. A full
// file refuses the write (try_write returns nullopt, write throws); the caller then leaves the
// bytes in the tier it was trying to spill from.
//
// This type owns storage only. Which page group may leave the arena is a policy decision that
// belongs to the caller (see the live/checkpoint split in HostContextArena).
class KVSpillFile {
public:
    // `capacity_bytes` is rounded down to whole extents. The file is created (or truncated) at
    // construction and its directory is created when missing. The full length is reserved up
    // front after the free-space check; `disk_headroom_bytes` is the free space required beyond
    // the file length (default kSpillDiskHeadroomBytes).
    // `sparse` (task-37, opt-in via NINFER_KV_SPILL_SPARSE=1): set FSCTL_SET_SPARSE on the empty
    // file BEFORE SetEndOfFile (resize_file) so the full logical length is recorded without
    // allocating clusters; writes grow the file physically and try_write checks growth through
    // runtime::check_ssd_growth first (refusal returns nullopt, leaving the page in its current
    // tier). Unsupported volumes/sparse=false keep the fixed SetLength layout. The create-time
    // free-space admission (capacity + headroom) is unchanged in both layouts.
    KVSpillFile(std::filesystem::path path, std::size_t capacity_bytes, std::size_t extent_bytes,
                std::size_t disk_headroom_bytes = kSpillDiskHeadroomBytes,
                bool sparse = kv_spill_sparse_opt_in());
    ~KVSpillFile();

    KVSpillFile(const KVSpillFile&)            = delete;
    KVSpillFile& operator=(const KVSpillFile&) = delete;

    [[nodiscard]] std::size_t extent_bytes() const noexcept { return extent_bytes_; }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    [[nodiscard]] std::uint32_t capacity_extents() const noexcept {
        return static_cast<std::uint32_t>(slots_.size());
    }

    [[nodiscard]] std::size_t resident_extents() const noexcept { return resident_; }

    [[nodiscard]] std::size_t spilled_bytes() const noexcept { return spilled_bytes_; }

    [[nodiscard]] std::size_t restored_bytes() const noexcept { return restored_bytes_; }

    // task-37 stats/accounting.
    [[nodiscard]] bool sparse() const noexcept { return sparse_; }
    // Physical allocation on the volume: the whole capacity for the fixed layout, the actual
    // allocation size for a sparse file (GetCompressedFileSizeW), tracked first writes as fallback.
    [[nodiscard]] std::uint64_t allocated_bytes() const;
    [[nodiscard]] std::uint64_t write_count() const noexcept { return writes_; }
    [[nodiscard]] std::uint64_t grow_refusals() const noexcept { return grow_refusals_; }
    [[nodiscard]] ninfer::runtime::SsdReason last_growth_reason() const noexcept {
        return last_growth_reason_;
    }

    // Copies `bytes` into a free slot and returns it; the slot stays owned by the caller until
    // release(). Returns nullopt when every slot is occupied: occupied bytes belong to other
    // pages, so a full file must be reported rather than overwritten. Throws on I/O failure.
    // `use_epoch` records the caller's access ordering for diagnostics only; it never evicts.
    [[nodiscard]] std::optional<std::uint32_t>
    try_write(std::span<const std::byte> bytes, std::uint64_t use_epoch);

    // Throwing form of try_write: convenience for callers that treat a full file as an error.
    [[nodiscard]] std::uint32_t write(std::span<const std::byte> bytes, std::uint64_t use_epoch);

    // Reads a slot back. `out` must be exactly extent_bytes() unless `bytes` was smaller at write
    // time, in which case the trailing bytes are the ones the file already held.
    void read(std::uint32_t slot, std::span<std::byte> out);

    void release(std::uint32_t slot) noexcept;

private:
    struct Slot {
        std::uint64_t use_epoch = 0;
        bool occupied           = false;
    };

    void seek(std::uint32_t slot, std::streamoff offset);
    [[nodiscard]] std::optional<std::uint32_t> free_slot() const noexcept;

    std::filesystem::path path_;
    std::fstream file_;
    std::size_t extent_bytes_   = 0;
    std::size_t resident_       = 0;
    std::size_t spilled_bytes_  = 0;
    std::size_t restored_bytes_ = 0;
    std::size_t capacity_bytes_ = 0;
    std::size_t disk_headroom_bytes_ = kSpillDiskHeadroomBytes;
    bool sparse_ = false;
    std::uint64_t allocated_bytes_tracked_ = 0; // first-write bytes of the sparse file
    std::uint64_t writes_ = 0;
    std::uint64_t grow_refusals_ = 0;
    ninfer::runtime::SsdReason last_growth_reason_ = ninfer::runtime::SsdReason::none;
    std::vector<std::uint8_t> slot_written_; // sparse: slot already physically written once
    std::vector<Slot> slots_;
};

} // namespace ninfer
