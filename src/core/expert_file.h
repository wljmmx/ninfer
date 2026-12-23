#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "artifact/file_io.h"

namespace ninfer {

// V13-BF2: how many lanes the engine is driving, published at the start of every engine scheduling
// pass.
//
// The read side's backfill decides from this width, not from a process-wide switch. One stream makes
// every kept image a row the next step wants back (measured -2.55% at 400 tokens: the memcpy sits
// between a completed read and the copy that consumes it), while several live lanes ask for the same
// missing expert once per window, so keeping it turns the re-read into a hit (measured +10.3% at
// c=8). The count is the number of live requests, so it also covers prefill passes - those run one
// lane at a time but are exactly where the tier for the following decode is prepopulated.
//
// 0 means no engine pass has run yet; the single-threaded CLI never publishes it, so it stays off
// there. The publisher is the engine worker thread and the reader is the preparer thread, so it is an
// atomic: one relaxed store per pass against one relaxed load per read.
inline std::atomic<std::uint32_t>& tier_backfill_rows() {
    static std::atomic<std::uint32_t> rows{0};
    return rows;
}

// port (sm_89): where one expert image lives in the artifact file set.
//
// The image mirrors the cache entry layout, so a fetched expert uploads with one copy.
struct ExpertFileChunk {
    std::uint32_t file_index  = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t bytes       = 0;
    std::uint64_t image_offset = 0;

    friend bool operator==(const ExpertFileChunk&, const ExpertFileChunk&) = default;
};

struct ExpertFileEntry {
    std::uint64_t image_bytes = 0;
    std::vector<ExpertFileChunk> chunks;

    friend bool operator==(const ExpertFileEntry&, const ExpertFileEntry&) = default;
};

struct ExpertFileBank {
    std::vector<ExpertFileEntry> experts;
};

// A checked, token-owned reference to bytes that may outlive the call which obtained them: a
// ring DMA or an upload turn holds it until the stream event that covers that copy has landed.
// The tier keeps a per-slot lease count while the ticket is live, so no fill may reassign or
// rewrite the slot. Release is by owner token through ExpertArenaSource::release_leases(); the
// value itself is move-only and does not release on destruction.
struct ArenaLease {
    std::uint32_t bank = 0;
    std::uint32_t expert = 0;
    std::uint32_t slot = 0;
    std::uint64_t generation = 0;
    const std::byte* host_ptr = nullptr;
    const void* device_ptr = nullptr;
    std::uint64_t bytes = 0;
    std::uint64_t owner_token = 0;

    ArenaLease() = default;
    ArenaLease(const ArenaLease&) = delete;
    ArenaLease& operator=(const ArenaLease&) = delete;
    ArenaLease(ArenaLease&&) noexcept = default;
    ArenaLease& operator=(ArenaLease&&) noexcept = default;
};

// port (sm_89): one slice of an entry image that a reader can point at in place.
struct ExpertBlobSpan {
    const void* source     = nullptr;
    std::uint64_t bytes    = 0;
    std::uint64_t image_offset = 0;
};

// Synchronous artifact reader used by the file tier. Implementations block the uploading
// host thread; they never run inside capture.
class ExpertBlobReader {
public:
    virtual ~ExpertBlobReader() = default;
    // `destination` is exactly entry.image_bytes.
    virtual void read_entry(const ExpertFileEntry& entry, std::span<std::byte> destination) const = 0;
    // port (sm_89): a source that already holds the bytes in place (the Host replica) can name
    // them instead of copying through a staging buffer.
    virtual bool spans(const ExpertFileEntry& entry, std::vector<ExpertBlobSpan>& out) const {
        (void)entry;
        (void)out;
        return false;
    }
    // port (sm_89): base of a whole object, so a bank that lives in one object can be addressed in
    // place. Null when the source cannot name it, which keeps the copying path as the fallback.
    virtual const std::byte* object_base(std::uint32_t object_index) const {
        (void)object_index;
        return nullptr;
    }
    // port (sm_89): read through the OS page cache instead of around it. The Device uploader reads
    // an expert once and drops it, so bypassing the cache is right there; a tier that reads the same
    // expert again on the next step wants the opposite, and on this machine the difference is 8.6 ms
    // against 0.2 ms for the same 1.8 MiB. Sources that have no second path keep the plain read.
    // port (sm_89): the asynchronous half of read_entry, so a tier can keep several experts in
    // flight instead of one - the file tier read at 3.5 GB/s against a 7 GB/s device, one synchronous
    // read per entry. A source that cannot name the read returns false and the caller keeps
    // read_entry; `complete_entry` returns the bytes it produced, which the caller checks against the
    // entry image before trusting them, so a pre-read can only ever save work.
    virtual bool begin_entry(const ExpertFileEntry& entry, std::span<std::byte> destination,
                             std::vector<std::unique_ptr<artifact::DirectReadState>>& states) const {
        (void)entry;
        (void)destination;
        (void)states;
        return false;
    }
    virtual std::size_t complete_entry(
        std::vector<std::unique_ptr<artifact::DirectReadState>>& states) const {
        (void)states;
        return 0;
    }    virtual void read_entry_cached(const ExpertFileEntry& entry,
                                   std::span<std::byte> destination) const {
        read_entry(entry, destination);
    }
    // port (sm_89): Q60 - read a byte range of an object, so a layer's experts can be fetched with ONE
    // read of the range that covers them instead of one read_entry per expert.
    //
    // This is the primitive the plan's "按工件形态分派搬运" was missing. The reader only offered
    // whole-entry reads, so both artifact shapes had to be served by the same per-expert read_entry -
    // which is exactly what 1x.4g measured as "the dispatch never fires". A fused bank keeps a layer's
    // experts in a few contiguous runs of one object; an e2 bank keeps one object per expert. Only the
    // first can be coalesced, and only with a primitive that reads bytes rather than an entry.
    //
    // Returns false when the source cannot answer (no mapping, range outside the object, or a reader
    // with no second path); the caller falls back to read_entry. Additive by construction: a run that
    // never asks gets exactly the old behaviour.
    virtual bool read_range(std::uint32_t object_index, std::uint64_t offset,
                            std::span<std::byte> destination) const {
        (void)object_index;
        (void)offset;
        (void)destination;
        return false;
    }
    // Ledger 113: the deep form of read_entry for a producer that can keep many reads in flight.
    // `lane` names the calling worker's own handle set (one queue per worker), `depth` is how many
    // reads that worker may have outstanding at once, and each entry lands straight in its
    // destination - the destination is the tier's pinned slot, so the SSD -> RAM leg and the
    // RAM -> VRAM leg read the same bytes in the same place. Returns the number of entries it
    // filled; 0 means "this source cannot drive its own I/O" and the caller keeps its own copy
    // (the Host replica answers that way: its bytes are already in RAM).
    virtual std::size_t fill_entries_deep(const ExpertFileEntry* const* entries,
                                          std::byte* const* destinations, std::size_t count,
                                          unsigned lane, unsigned depth) const {
        (void)entries;
        (void)destinations;
        (void)count;
        (void)lane;
        (void)depth;
        return 0;
    }
};

// port (sm_89): a pinned RAM tier the Device uploader can read from, when one exists. The host tier
// already holds the working set in locked memory for the CPU half; an upload that reaches the same
// expert should take it from there rather than from the pageable artifact mapping, which forces the
// driver through its bounce buffer. Queried per expert because the two tiers see the same experts at
// different moments.
class ExpertArenaSource {
public:
    virtual ~ExpertArenaSource() = default;
    // Pointer to the start of one expert's image inside the arena, or null when the arena does not
    // hold it (or is not the backing for that bank). `bytes` receives the image length.
    virtual const std::byte* arena_image(std::uint32_t bank, std::uint32_t expert,
                                         std::uint64_t& bytes) const = 0;
    // The safe form of arena_image() for a copy the caller keeps reading after the call returns:
    // take a private snapshot of the image into `dst` (at most `capacity` bytes) while the tier
    // excludes its own writers and validates that the slot still names this (bank, expert). True
    // means one complete image is in `dst` and `bytes` is its length. The default refuses, leaving
    // the caller's artifact fallback intact.
    virtual bool arena_image_copy(std::uint32_t bank, std::uint32_t expert, std::byte* dst,
                                  std::uint64_t capacity, std::uint64_t& bytes) const {
        (void)bank;
        (void)expert;
        (void)dst;
        (void)capacity;
        bytes = 0;
        return false;
    }
    // Explicitly owned forms of the arena image. The implementation validates the slot key/owner,
    // generation, range and arena readiness under both tier locks, increments a per-slot lease
    // count and returns a token-owned handle. The slot cannot be reassigned or rewritten until
    // release_leases(owner_token) is called after the copy that reads these bytes has landed.
    // "image" is the host address (ring staging / a DMA-ready upload); "image_device" is the
    // aliased device address for a direct device-to-device ring copy. The defaults refuse.
    virtual std::optional<ArenaLease> arena_lease_image(std::uint32_t bank, std::uint32_t expert,
                                                        std::uint64_t owner_token) const {
        (void)bank;
        (void)expert;
        (void)owner_token;
        return std::nullopt;
    }
    virtual std::optional<ArenaLease> arena_lease_image_device(std::uint32_t bank,
                                                              std::uint32_t expert,
                                                              std::uint64_t owner_token) const {
        (void)bank;
        (void)expert;
        (void)owner_token;
        return std::nullopt;
    }
    // Releases every slot held by owner_token. Idempotent; other tokens are untouched.
    virtual void release_leases(std::uint64_t owner_token) {
        (void)owner_token;
    }
    // Existence check for the startup walks and mirror probes: no lease, no use stamp, no slot
    // state change. `bytes` receives the image length when true.
    virtual bool arena_probe_image(std::uint32_t bank, std::uint32_t expert,
                                   std::uint64_t& bytes) const {
        (void)bank;
        (void)expert;
        bytes = 0;
        return false;
    }
    // Ledger 116: whether a pointer handed out above may be the SOURCE of a Device copy directly, or
    // has to be staged through pinned memory first.
    //
    // A pageable block is not locked, so the only path out of it is the driver's own bounce buffer and
    // that copy runs on the CALLING thread: measured 8.9 GB/s, 4.5 ms a turn, against 0.09 ms of
    // submission when the source is pinned. The uploader therefore memcpys such a range into its
    // pinned staging slab (one pass over the CopyPool's threads) and lets the copy engine leave from
    // there - same bytes, same destination, the staging slab the artifact path already uses. A
    // pinned/mapped arena answers true and keeps the direct copy it always had.
    virtual bool arena_dma_ready() const noexcept { return true; }
    // V13-AB: the same question per expert, for a tier whose block is only PARTLY locked. A registered
    // prefix answers true and is copied directly; a slot past it answers false and is staged. The
    // per-expert form defaults to the block-wide answer, so a source that has no partial state keeps
    // its single virtual call.
    virtual bool arena_image_dma_ready(std::uint32_t bank,
                                       std::uint32_t expert) const noexcept {
        (void)bank;
        (void)expert;
        return arena_dma_ready();
    }
    // V13 P3j: the ring's direct leg. The uploader's VRAM leg stages every range into a pinned slab
    // when the tier's blocks are pageable, but the ring already copies into its own pinned staging
    // ring - a third pass over the same bytes that costs the layer thread ~33 ms per layer. A tier
    // whose slot is locked and device-aliased can answer with the device address of the resident
    // bytes instead: the copy engine then leaves straight from the tier and the layer thread only
    // queues the transfer. Same lease semantics as arena_image(): the answer marks the slot until
    // uploads_settled(), and a slot that is not locked answers null so it is staged as before.
    virtual const void* arena_image_device(std::uint32_t bank, std::uint32_t expert,
                                           std::uint64_t& bytes) const {
        (void)bank;
        (void)expert;
        bytes = 0;
        return nullptr;
    }
    // port (sm_89): the copies that were handed out by arena_image() have landed.
    //
    // Handing out that pointer is the moment a slot stops being "a slot I may reuse" and becomes "bytes
    // a copy in flight is reading". Without this call the arena cannot tell the difference, and its
    // coldest-first eviction can free the slot under the copy - which reads another expert's weights
    // with no error anywhere. A tier that never runs copies simply does not override it.
    virtual void uploads_settled() {}
    // V13-BF: the read side's write-back. `image`/`bytes` are an expert the uploader had to read off
    // the artifact this turn; the tier may keep a copy so the next route to that expert is a hit. The
    // uploader owns the bytes only until this call returns (they are a staging slab the copy engine is
    // also reading), so the implementation must copy them synchronously - no lease, no deferral.
    // False means "not kept" (switch off, tier closed, every candidate seat protected, no arena); a
    // tier that cannot place it must not fail the read that already succeeded.
    virtual bool backfill_image(std::uint32_t bank, std::uint32_t expert, const std::byte* image,
                                std::uint64_t bytes) {
        (void)bank;
        (void)expert;
        (void)image;
        (void)bytes;
        return false;
    }
};

} // namespace ninfer
