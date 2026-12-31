#pragma once

#include "core/host_kv_arena.h"
#include "core/kv_spill_file.h"
#include "models/common/text_arch/program/storage/logical_kv_store.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::detail {

class HostKVExtentStore;

struct HostKVPageReplicaRelease {
    LogicalKVPageStore* pages = nullptr;
    LogicalKVPageHandle page;
};

class HostKVExtentReservation {
public:
    HostKVExtentReservation() noexcept = default;
    ~HostKVExtentReservation();

    HostKVExtentReservation(HostKVExtentReservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), descriptor_(other.descriptor_),
          generation_(other.generation_), page_store_(other.page_store_) {}

    HostKVExtentReservation& operator=(HostKVExtentReservation&&)      = delete;
    HostKVExtentReservation(const HostKVExtentReservation&)            = delete;
    HostKVExtentReservation& operator=(const HostKVExtentReservation&) = delete;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

private:
    HostKVExtentStore* owner_       = nullptr;
    std::uint32_t descriptor_       = 0;
    std::uint32_t generation_       = 0;
    LogicalKVPageStore* page_store_ = nullptr;

    friend class HostKVExtentStore;
};

// Owns typed Host extents and the ordered logical pages represented by each allocation. It has no
// checkpoint, retention, or scheduling policy.
class HostKVExtentStore {
public:
    HostKVExtentStore(HostKVArena& arena, std::uint32_t descriptor_capacity)
        : arena_(&arena), extents_(descriptor_capacity), free_(descriptor_capacity),
          free_count_(descriptor_capacity), memberships_(descriptor_capacity),
          free_memberships_(descriptor_capacity), free_membership_count_(descriptor_capacity),
          release_marks_(descriptor_capacity), extent_marks_(descriptor_capacity) {
        if (descriptor_capacity == 0) {
            throw std::invalid_argument("Host KV extent descriptor capacity is zero");
        }
        for (std::uint32_t index = 0; index < descriptor_capacity; ++index) {
            free_[index]             = descriptor_capacity - 1U - index;
            free_memberships_[index] = descriptor_capacity - 1U - index;
        }
        affected_extents_.reserve(descriptor_capacity);
        extent_scan_scratch_.reserve(descriptor_capacity);
        partition_runs_.reserve(descriptor_capacity);
    }

    HostKVExtentStore(const HostKVExtentStore&)            = delete;
    HostKVExtentStore& operator=(const HostKVExtentStore&) = delete;
    HostKVExtentStore(HostKVExtentStore&&)                 = delete;
    HostKVExtentStore& operator=(HostKVExtentStore&&)      = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept {
        return static_cast<std::uint32_t>(extents_.size());
    }

    [[nodiscard]] std::uint32_t occupied() const noexcept { return capacity() - free_count_; }

    [[nodiscard]] const HostKVPageLayout& page_layout(const LogicalKVPageStore& pages) const {
        const HostKVPageLayout* layout = arena_->layout_for(pages.physical_pool().geometry());
        if (layout == nullptr) {
            throw std::invalid_argument("Host KV page store has no arena layout");
        }
        return *layout;
    }

    [[nodiscard]] std::optional<HostKVExtentReservation>
    prepare_for_restore(LogicalKVPageStore& pages,
                        std::span<const LogicalKVPageHandle> membership) {
        if (membership.empty() || free_count_ == 0 || membership.size() > free_membership_count_) {
            return std::nullopt;
        }
        for (const LogicalKVPageHandle page : membership) {
            // The source of a restore is the spill file, not a Device replica, so the pin rules
            // that protect a D2H source do not apply: nothing can change those bytes mid-copy.
            if (!pages.valid(page) || pages.host_resident(page) || pages.source_pins(page) != 0) {
                return std::nullopt;
            }
        }
        const HostKVPageLayout& layout = page_layout(pages);
        const std::uint32_t wanted = static_cast<std::uint32_t>(membership.size());
        const std::size_t needed   = layout.page_stride * static_cast<std::size_t>(membership.size());
        auto allocation            = allocate_with_spill(pages, layout, wanted, needed);
        if (!allocation) {
            note_host_tier_refusal(needed);
            return std::nullopt;
        }
        const std::uint32_t descriptor = free_[--free_count_];
        Extent& extent                 = extents_[descriptor];
        if (extent.state != ExtentState::Free) { std::terminate(); }
        extent.state      = ExtentState::Reserved;
        extent.page_store = &pages;
        extent.allocation = std::move(allocation);
        for (const LogicalKVPageHandle page : membership) {
            const std::uint32_t node = take_membership();
            if (node == kInvalidIndex) { std::terminate(); }
            Membership& entry = memberships_[node];
            entry.page        = page;
            entry.epoch       = pages.content_epoch(page);
            entry.coverage    = pages.committed_columns(page);
            entry.extent      = descriptor;
            entry.offset      = extent.page_count;
            entry.next        = kInvalidIndex;
            if (extent.tail == kInvalidIndex) {
                extent.head = node;
            } else {
                memberships_[extent.tail].next = node;
            }
            extent.tail = node;
            ++extent.page_count;
        }
        HostKVExtentReservation reservation;
        reservation.owner_      = this;
        reservation.descriptor_ = descriptor;
        reservation.generation_ = extent.generation;
        reservation.page_store_ = &pages;
        return reservation;
    }

    [[nodiscard]] std::optional<HostKVExtentReservation>
    prepare(LogicalKVPageStore& pages, std::span<const LogicalKVPageHandle> membership) {
        if (membership.empty() || free_count_ == 0 || membership.size() > free_membership_count_) {
            return std::nullopt;
        }
        for (const LogicalKVPageHandle page : membership) {
            // appendix FF (M3 3.2b): accept a LIVE page. can_pin_source() wants writer_references == 0
            // (a finished source - the checkpoint case); a live sequence's page still holds its writer
            // reference and satisfies can_pin_active_source() instead. kv_address_space.h:505-518 uses
            // exactly this either/or form for the same reason. Pin below is unchanged for both.
            if ((!pages.can_pin_source(page) && !pages.can_pin_active_source(page)) ||
                pages.host_resident(page)) {
                return std::nullopt;
            }
        }

        const HostKVPageLayout& layout = page_layout(pages);
        const std::uint32_t wanted = static_cast<std::uint32_t>(membership.size());
        const std::size_t needed   = layout.page_stride * static_cast<std::size_t>(membership.size());
        // The arena is full and a file tier is configured: give back redundant Host copies first,
        // then the coldest sole copies, and retry until the request fits or nothing more can be
        // spilled. A spill that frees nothing leaves the answer as it was.
        auto allocation = allocate_with_spill(pages, layout, wanted, needed);
        if (!allocation) {
            note_host_tier_refusal(needed);
            return std::nullopt;
        }

        const std::uint32_t descriptor = free_[--free_count_];
        Extent& extent                 = extents_[descriptor];
        if (extent.state != ExtentState::Free) { std::terminate(); }
        extent.state      = ExtentState::Reserved;
        extent.page_store = &pages;
        extent.allocation = std::move(allocation);
        for (const LogicalKVPageHandle page : membership) {
            const std::uint32_t node = take_membership();
            if (node == kInvalidIndex) { std::terminate(); }
            Membership& entry = memberships_[node];
            entry.page        = page;
            entry.epoch       = pages.content_epoch(page);
            entry.coverage    = pages.committed_columns(page);
            entry.extent      = descriptor;
            entry.offset      = extent.page_count;
            entry.next        = kInvalidIndex;
            if (extent.tail == kInvalidIndex) {
                extent.head = node;
            } else {
                memberships_[extent.tail].next = node;
            }
            extent.tail = node;
            ++extent.page_count;
        }
        for (const LogicalKVPageHandle page : membership) { pages.pin_source(page); }

        HostKVExtentReservation reservation;
        reservation.owner_      = this;
        reservation.descriptor_ = descriptor;
        reservation.generation_ = extent.generation;
        reservation.page_store_ = &pages;
        return reservation;
    }

    [[nodiscard]] HostKVAllocationView writable_view(HostKVExtentReservation& reservation) {
        validate(reservation);
        return arena_->writable_view(*extents_[reservation.descriptor_].allocation);
    }

    [[nodiscard]] std::vector<DeviceKVPageHandle>
    device_sources(const HostKVExtentReservation& reservation) const {
        validate(reservation);
        std::vector<DeviceKVPageHandle> out;
        out.resize(extents_[reservation.descriptor_].page_count);
        device_sources(reservation, out);
        return out;
    }

    void device_sources(const HostKVExtentReservation& reservation,
                        std::span<DeviceKVPageHandle> out) const {
        validate(reservation);
        const Extent& extent = extents_[reservation.descriptor_];
        if (out.size() != extent.page_count) {
            throw std::invalid_argument("Host KV device-source output has the wrong size");
        }
        std::uint32_t node = extent.head;
        for (std::size_t index = 0; index < out.size(); ++index) {
            if (node == kInvalidIndex) { std::terminate(); }
            out[index] = extent.page_store->physical(memberships_[node].page);
            node       = memberships_[node].next;
        }
        if (node != kInvalidIndex) { std::terminate(); }
    }

    [[nodiscard]] std::uint32_t page_count(const HostKVExtentReservation& reservation) const {
        validate(reservation);
        return extents_[reservation.descriptor_].page_count;
    }

    // Optional third tier. With a file attached, an extent reservation that does not fit the Host
    // arena first gives back Host copies that are redundant (the Device replica still holds the
    // bytes) and writes them to the file, then tries again.
    void attach_spill_file(std::unique_ptr<KVSpillFile> file) noexcept {
        spill_file_ = std::move(file);
        if (spill_file_) { auto_spill_requested_ = false; }
    }

    [[nodiscard]] KVSpillFile* spill_file() const noexcept { return spill_file_.get(); }

    // Automatic third tier. Nothing is created here: the file is opened on the first spill, so a
    // run whose KV fits in GPU + Host RAM never creates or touches a spill file, and a bad path
    // or a full disk only disables the fallback tier instead of failing construction.
    void enable_auto_spill(std::filesystem::path path, std::size_t capacity_bytes,
                           std::size_t extent_bytes) noexcept {
        if (spill_file_) { return; }
        auto_spill_path_           = std::move(path);
        auto_spill_capacity_bytes_ = capacity_bytes;
        auto_spill_extent_bytes_   = extent_bytes;
        auto_spill_requested_      = capacity_bytes != 0 && extent_bytes != 0;
        auto_spill_failed_         = false;
    }

    [[nodiscard]] bool auto_spill_requested() const noexcept { return auto_spill_requested_; }

    [[nodiscard]] bool auto_spill_failed() const noexcept { return auto_spill_failed_; }

    [[nodiscard]] const std::filesystem::path& auto_spill_path() const noexcept {
        return auto_spill_path_;
    }

    [[nodiscard]] std::size_t auto_spill_capacity_bytes() const noexcept {
        return auto_spill_capacity_bytes_;
    }

    [[nodiscard]] std::size_t auto_spill_extent_bytes() const noexcept {
        return auto_spill_extent_bytes_;
    }

    [[nodiscard]] bool spill_configured() const noexcept {
        return spill_file_ != nullptr || (auto_spill_requested_ && !auto_spill_failed_);
    }
    // task-43: cumulative spill-need events -- spill_redundant() passes that ran with a spill
    // file available (the `[spill] need=...` events). Telemetry only; no policy reads it.
    [[nodiscard]] std::uint64_t spill_need_count() const noexcept { return spill_need_count_; }

    // Spills Host extents until at least `needed_bytes` have been given back, coldest first.
    // Extents whose pages all still hold a Device replica go first: moving that Host copy out
    // cannot lose anything. Only when they are not enough does the pass fall through to extents
    // whose Host copy is the only copy left; those bytes stay in the file and come back through
    // ensure_host_resident() when a reader needs them.
    std::size_t spill_redundant(LogicalKVPageStore& pages, std::size_t needed_bytes) {
        (void)pages; // kept for the caller's vocabulary; candidates carry their own page store
        if (needed_bytes == 0) { return 0; }
        KVSpillFile* file = ensure_spill_file();
        if (file == nullptr) { return 0; }
        // Slots owned by pages that still have a Device replica are pure duplicates: drop them
        // first so the file's capacity is spent on pages for which it is the only copy left.
        reclaim_redundant_spilled();
        struct Candidate {
            std::uint32_t index;
            std::uint64_t coldest;
            std::size_t bytes;
            bool redundant;
        };
        std::vector<Candidate> candidates;
        for (std::uint32_t index = 0; index < extents_.size(); ++index) {
            const Extent& extent = extents_[index];
            if (extent.state != ExtentState::Published || extent.page_store == nullptr ||
                !extent.allocation || extent.page_count == 0) {
                continue;
            }
            // A Host extent may belong to the other logical page store (main vs speculative
            // backend); the arena is shared, so an extent of either store can make the room this
            // request needs. Validate and measure each candidate against its own store.
            LogicalKVPageStore& candidate_pages = *extent.page_store;
            bool spillable    = true;
            bool redundant    = true;
            std::uint64_t cold = std::numeric_limits<std::uint64_t>::max();
            std::uint32_t node = extent.head;
            for (std::uint32_t offset = 0; offset < extent.page_count; ++offset) {
                if (node == kInvalidIndex) {
                    spillable = false;
                    break;
                }
                const LogicalKVPageHandle page = memberships_[node].page;
                if (!candidate_pages.valid(page) || candidate_pages.source_pins(page) != 0 ||
                    candidate_pages.spilled(page) || !candidate_pages.host_resident(page)) {
                    spillable = false;
                    break;
                }
                if (!candidate_pages.device_resident(page)) { redundant = false; }
                cold = std::min(cold, candidate_pages.content_epoch(page));
                node = memberships_[node].next;
            }
            if (!spillable) { continue; }
            candidates.push_back({index, cold,
                                  static_cast<std::size_t>(extent.page_count) *
                                      page_layout(candidate_pages).page_stride,
                                  redundant});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) {
                      if (a.redundant != b.redundant) { return a.redundant; }
                      return a.coldest < b.coldest;
                  });
        std::size_t freed = 0;
        for (const Candidate& candidate : candidates) {
            if (freed >= needed_bytes) { break; }
            const Extent& extent = extents_[candidate.index];
            if (extent.page_store == nullptr ||
                page_layout(*extent.page_store).page_stride > file->extent_bytes()) {
                continue;
            }
            const HostKVExtentCapability capability(this, candidate.index,
                                                    extents_[candidate.index].generation);
            if (spill(capability, *file, ++spill_epoch_).has_value()) {
                freed += candidate.bytes;
            }
        }
        ++spill_need_count_;
        if (std::getenv("NINFER_KV_SPILL_DEBUG") != nullptr) {
            std::fprintf(stderr, "[spill] need=%zu freed=%zu candidates=%zu\n", needed_bytes,
                         freed, candidates.size());
            std::fflush(stderr);
        }
        return freed;
    }

    [[nodiscard]] HostKVExtentCapability publish(HostKVExtentReservation&& reservation,
                                                 bool unpin_sources = true) noexcept {
        if (!valid(reservation)) { std::terminate(); }
        Extent& extent     = extents_[reservation.descriptor_];
        std::uint32_t node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            if (node == kInvalidIndex) { std::terminate(); }
            const Membership& entry = memberships_[node];
            if (!extent.page_store->can_attach_host_replica(entry.page, entry.epoch,
                                                            entry.coverage)) {
                std::terminate();
            }
            node = entry.next;
        }
        if (node != kInvalidIndex) { std::terminate(); }
        extent.allocation->publish();
        extent.state = ExtentState::Published;
        const HostKVExtentCapability capability(this, reservation.descriptor_, extent.generation);
        node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            Membership& entry = memberships_[node];
            try {
                extent.page_store->attach_host_replica(
                    entry.page, HostKVPageReplica{.extent            = capability,
                                                  .page_offset       = index,
                                                  .membership_node   = node,
                                                  .content_epoch     = entry.epoch,
                                                  .committed_columns = entry.coverage});
            } catch (...) { std::terminate(); }
            if (unpin_sources) { extent.page_store->unpin_source(entry.page); }
            node = entry.next;
        }
        consume(reservation);
        return capability;
    }

    void abort(HostKVExtentReservation& reservation) noexcept {
        if (!valid(reservation)) {
            consume(reservation);
            return;
        }
        Extent& extent     = extents_[reservation.descriptor_];
        std::uint32_t node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            if (node == kInvalidIndex) { std::terminate(); }
            const LogicalKVPageHandle page = memberships_[node].page;
            if (!extent.page_store->valid(page)) {
                std::terminate();
            }
            // prepare() pins every source; prepare_for_restore() deliberately pins none. abort()
            // serves both, so only a pin that exists is given back.
            if (extent.page_store->source_pins(page) != 0) {
                try {
                    extent.page_store->unpin_source(page);
                } catch (...) { std::terminate(); }
            }
            node = memberships_[node].next;
        }
        release_descriptor(reservation.descriptor_, extent);
        consume(reservation);
    }

    [[nodiscard]] bool valid(HostKVExtentCapability capability) const noexcept {
        return capability.owner_ == this && capability.index_ < extents_.size() &&
               extents_[capability.index_].state == ExtentState::Published &&
               extents_[capability.index_].generation == capability.generation_;
    }

    [[nodiscard]] HostKVAllocationConstView view(HostKVExtentCapability capability) const {
        const Extent& extent = require(capability);
        return arena_->view(*extent.allocation);
    }

    // The Host bytes of ONE page, for the checkpoint export. The extent is shared by several pages,
    // so this subviews the page instead of handing back the whole allocation -- a caller that read
    // the whole extent would copy its neighbours' pages as if they were this prefix.
    [[nodiscard]] std::optional<HostKVAllocationConstView>
    page_view(LogicalKVPageStore& pages, LogicalKVPageHandle page) const {
        if (!pages.valid(page) || !pages.host_resident(page)) { return std::nullopt; }
        const HostKVPageReplica replica = pages.host_replica(page);
        if (!valid(replica.extent)) { return std::nullopt; }
        const Extent& extent = require(replica.extent);
        if (!extent.allocation) { return std::nullopt; }
        const HostKVAllocationConstView whole = arena_->view(*extent.allocation);
        if (!whole.valid() || replica.page_offset >= whole.page_count()) { return std::nullopt; }
        return whole.subview(replica.page_offset, 1);
    }

    [[nodiscard]] bool release(HostKVExtentCapability capability) noexcept {
        if (!valid(capability)) { return false; }
        Extent& extent     = extents_[capability.index_];
        std::uint32_t node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            if (node == kInvalidIndex) { return false; }
            const Membership& membership   = memberships_[node];
            const LogicalKVPageHandle page = membership.page;
            const HostKVPageReplica replica =
                extent.page_store->valid(page) && extent.page_store->host_resident(page)
                    ? extent.page_store->host_replica(page)
                    : HostKVPageReplica{};
            if (!extent.page_store->valid(page) || !extent.page_store->host_resident(page) ||
                replica.extent != capability || replica.page_offset != index ||
                replica.membership_node != node || membership.extent != capability.index_ ||
                membership.offset != index ||
                (!extent.page_store->device_resident(page) &&
                 extent.page_store->address_references(page) != 0)) {
                return false;
            }
            node = memberships_[node].next;
        }
        if (node != kInvalidIndex) { return false; }
        node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            const LogicalKVPageHandle page = memberships_[node].page;
            if (!extent.page_store->detach_host_replica(page, capability)) { std::terminate(); }
            node = memberships_[node].next;
        }
        release_descriptor(capability.index_, extent);
        return true;
    }

    // Moves a published extent's bytes into the spill file and gives its Host arena back. Every
    // page keeps its content epoch and committed coverage, so each one remains a valid Host
    // replica for its readers; only the address of the bytes changes. Returns the file slot, or
    // nullopt when the extent is not spillable (stale, or a page has a source pinned mid-transfer).
    [[nodiscard]] std::optional<std::uint32_t> spill(HostKVExtentCapability capability,
                                                     KVSpillFile& file, std::uint64_t use_epoch) {
        if (!valid(capability)) { return std::nullopt; }
        Extent& extent = extents_[capability.index_];
        if (extent.page_store == nullptr || !extent.allocation) { return std::nullopt; }
        LogicalKVPageStore& pages = *extent.page_store;
        std::uint32_t node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            if (node == kInvalidIndex) { return std::nullopt; }
            const Membership& entry = memberships_[node];
            if (!pages.valid(entry.page) || pages.source_pins(entry.page) != 0) {
                return std::nullopt;
            }
            node = entry.next;
        }
        const HostKVAllocationConstView view = arena_->view(*extent.allocation);
        const auto stride                    = view.layout().page_stride;
        // A page must fit one slot. The file is sized for the widest supported layout; a smaller
        // page leaves the rest of its slot unused, a larger one can never be stored.
        if (stride == 0 || stride > file.extent_bytes()) { return std::nullopt; }

        // One file slot per page: a Host extent can hold any number of pages, while a slot is a
        // fixed extent of the file. Per-page slots also match the replica, which is per page.
        struct Spilled {
            LogicalKVPageHandle page;
            std::uint32_t slot;
            std::uint64_t epoch;
            std::uint32_t coverage;
        };
        std::vector<Spilled> spilled;
        spilled.reserve(extent.page_count);
        node = extent.head;
        const auto rollback_slots = [&file, &spilled]() noexcept {
            for (const Spilled& entry : spilled) { file.release(entry.slot); }
            spilled.clear();
        };
        try {
            for (std::uint32_t index = 0; index < extent.page_count; ++index) {
                if (node == kInvalidIndex) { std::terminate(); }
                const Membership& entry = memberships_[node];
                const auto page_bytes   = std::span<const std::byte>(
                    view.data() + static_cast<std::size_t>(index) * stride, stride);
                const auto slot = file.try_write(page_bytes, use_epoch);
                if (!slot) {
                    // The file is full. Nothing was detached, so the extent simply stays in the
                    // arena and the caller can try another candidate or refuse honestly.
                    rollback_slots();
                    return std::nullopt;
                }
                spilled.push_back({entry.page, *slot, entry.epoch, entry.coverage});
                node = entry.next;
            }
        } catch (const std::exception& error) {
            rollback_slots();
            note_spill_failure(error.what());
            return std::nullopt;
        } catch (...) {
            rollback_slots();
            note_spill_failure("unknown error");
            return std::nullopt;
        }
        try {
            spilled_owners_.reserve(spilled_owners_.size() + spilled.size());
            for (const Spilled& entry : spilled) {
                spilled_owners_[entry.slot] = SpilledOwner{&pages, entry.page};
            }
        } catch (...) {
            for (const Spilled& entry : spilled) { spilled_owners_.erase(entry.slot); }
            rollback_slots();
            note_spill_failure("spill owner table allocation failed");
            return std::nullopt;
        }

        // A page cannot hold two Host replicas, so the extent's membership is replaced by the
        // spilled markers one page at a time. A failure here means the extent and the page store
        // disagree about who owns the bytes, which is not recoverable.
        node = extent.head;
        for (std::uint32_t index = 0; index < extent.page_count; ++index) {
            if (node == kInvalidIndex) { std::terminate(); }
            const std::uint32_t next = memberships_[node].next;
            if (!pages.detach_host_replica_for_spill(memberships_[node].page, capability)) {
                std::terminate();
            }
            node = next;
        }
        for (const Spilled& entry : spilled) {
            if (!pages.attach_spilled_replica(entry.page, entry.slot, entry.epoch,
                                              entry.coverage)) {
                std::terminate();
            }
        }
        release_descriptor(capability.index_, extent);
        return spilled.empty() ? std::nullopt
                               : std::optional<std::uint32_t>{spilled.front().slot};
    }

    // Lays a spilled extent back into a fresh Host extent. Epoch and coverage are unchanged, so
    // nothing that read the page has to be invalidated; the slot is returned to the file only
    // after the new extent is published.
    //
    // If the arena cannot take the pages back, their spilled markers are restored, so a failed
    // restore leaves the store exactly as it was rather than dropping the Host replica.
    // Brings a spilled page back into the arena before a reader touches it. Returns false when the
    // page has no Host replica at all, or when the arena cannot take it back - the bytes stay in
    // the file in that case, so a later attempt can still succeed.
    [[nodiscard]] bool ensure_host_resident(LogicalKVPageStore& pages, LogicalKVPageHandle page) {
        if (!pages.valid(page) || !pages.host_resident(page)) { return false; }
        if (!pages.spilled(page)) { return true; }
        KVSpillFile* file = ensure_spill_file();
        if (file == nullptr) { return false; }
        const std::array<LogicalKVPageHandle, 1> one{page};
        return restore(pages, one, *file);
    }

    // Drops a spilled Host replica outright when another tier still owns the bytes (the Device
    // copy is about to be rewritten in place, or nothing references the page). Used by the
    // writable-tail path, which can drop an in-arena Host replica but has no extent to release
    // for a spilled one.
    [[nodiscard]] bool drop_spilled_replica(LogicalKVPageStore& pages,
                                            LogicalKVPageHandle page) noexcept {
        if (!pages.valid(page) || !pages.spilled(page) || pages.source_pins(page) != 0) {
            return false;
        }
        if (!pages.device_resident(page) && pages.address_references(page) != 0) {
            return false;
        }
        const auto replica = pages.host_replica(page);
        if (!replica.spill_slot.has_value()) { return false; }
        const std::uint32_t slot = *replica.spill_slot;
        if (!pages.detach_spilled_replica(page, slot)) { return false; }
        if (spill_file_) { spill_file_->release(slot); }
        spilled_owners_.erase(slot);
        return true;
    }

    [[nodiscard]] bool restore(LogicalKVPageStore& pages,
                               std::span<const LogicalKVPageHandle> membership, KVSpillFile& file) {
        if (membership.empty()) { return false; }
        struct Marker {
            LogicalKVPageHandle page;
            std::uint32_t slot;
            std::uint64_t epoch;
            std::uint32_t coverage;
        };
        std::vector<Marker> markers;
        markers.reserve(membership.size());
        for (const LogicalKVPageHandle page : membership) {
            if (!pages.valid(page) || !pages.spilled(page) || pages.source_pins(page) != 0) {
                return false;
            }
            // Detaching a zero-reference marker would free its descriptor, and restoring into it
            // would then have nowhere to attach. Such a page has no reader; release_unreferenced()
            // reclaims its slot and descriptor.
            if (pages.address_references(page) == 0 && !pages.device_resident(page)) { return false; }
            const HostKVPageReplica replica = pages.host_replica(page);
            markers.push_back({page, *replica.spill_slot, pages.content_epoch(page),
                               pages.committed_columns(page)});
        }
        const auto attach_markers = [&pages, &markers](std::size_t count) noexcept {
            for (std::size_t index = 0; index < count; ++index) {
                (void)pages.attach_spilled_replica(markers[index].page, markers[index].slot,
                                                   markers[index].epoch, markers[index].coverage);
            }
        };
        std::size_t detached = 0;
        for (; detached < markers.size(); ++detached) {
            if (!pages.detach_spilled_replica(markers[detached].page, markers[detached].slot)) {
                break;
            }
        }
        if (detached != markers.size()) {
            attach_markers(detached);
            return false;
        }
        // The restoring pages are temporarily not spilled, so the owner map must not treat their
        // slots as stale while prepare_for_restore() may run spill_redundant() for other pages.
        // Put the owners back if the restore fails; a successful restore releases the slots below.
        const auto restore_owners = [&]() noexcept {
            try {
                for (const Marker& marker : markers) {
                    spilled_owners_[marker.slot] = SpilledOwner{&pages, marker.page};
                }
            } catch (...) {}
        };
        for (const Marker& marker : markers) { spilled_owners_.erase(marker.slot); }
        std::optional<HostKVExtentReservation> reservation;
        try {
            // HostKVExtentReservation deliberately deletes assignment (a reservation owns a
            // pinned extent and must not silently drop one), so its optional cannot be assigned
            // either; move-construct the result into the engaged slot instead.
            auto prepared = prepare_for_restore(pages, membership);
            if (prepared) { reservation.emplace(std::move(*prepared)); }
        } catch (const std::exception& error) {
            note_spill_failure(error.what());
            restore_owners();
            attach_markers(markers.size());
            return false;
        } catch (...) {
            note_spill_failure("unknown error");
            restore_owners();
            attach_markers(markers.size());
            return false;
        }
        if (!reservation) {
            // Put the markers back: without them the Host replica would be gone from both tiers.
            restore_owners();
            attach_markers(markers.size());
            return false;
        }
        bool read_ok = true;
        try {
            const HostKVAllocationView view = writable_view(*reservation);
            const auto stride               = view.layout().page_stride;
            for (std::size_t index = 0; index < markers.size(); ++index) {
                file.read(markers[index].slot,
                          std::span<std::byte>(view.data() + index * stride, stride));
            }
        } catch (const std::exception& error) {
            note_spill_failure(error.what());
            read_ok = false;
        } catch (...) {
            note_spill_failure("unknown error");
            read_ok = false;
        }
        if (!read_ok) {
            // The reservation never pinned a source, so abort() releases the extent without
            // touching page pins; then the markers go back and the slots stay owned by them.
            abort(*reservation);
            reservation.reset();
            restore_owners();
            attach_markers(markers.size());
            return false;
        }
        // The restore never pinned a source, so publication must not unpin one.
        (void)publish(std::move(*reservation), false);
        for (const Marker& marker : markers) {
            spilled_owners_.erase(marker.slot);
            file.release(marker.slot);
        }
        return true;
    }

    [[nodiscard]] bool can_release_page_replica(LogicalKVPageStore& pages,
                                                LogicalKVPageHandle page) const noexcept {
        if (!pages.valid(page) || !pages.host_resident(page) || pages.source_pins(page) != 0 ||
            (!pages.device_resident(page) && pages.address_references(page) != 0)) {
            return false;
        }
        const HostKVPageReplica replica = pages.host_replica(page);
        if (!valid(replica.extent)) { return false; }
        const Extent& extent     = extents_[replica.extent.index_];
        const std::uint32_t node = replica.membership_node;
        if (extent.page_store != &pages || replica.page_offset >= extent.page_count ||
            node >= memberships_.size() || memberships_[node].page != page ||
            memberships_[node].extent != replica.extent.index_ ||
            memberships_[node].offset != replica.page_offset) {
            return false;
        }
        return true;
    }

    [[nodiscard]] bool
    can_release_page_replicas(std::span<const HostKVPageReplicaRelease> releases) const noexcept {
        begin_release_marks();
        for (const HostKVPageReplicaRelease& release : releases) {
            if (release.pages == nullptr || !mark_release(*release.pages, release.page)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool
    can_release_page_replicas(LogicalKVPageStore& pages,
                              std::span<const LogicalKVPageHandle> releases) const noexcept {
        begin_release_marks();
        for (const LogicalKVPageHandle release : releases) {
            if (!mark_release(pages, release)) { return false; }
        }
        return true;
    }

    [[nodiscard]] bool release_page_replicas(std::span<const HostKVPageReplicaRelease> releases) {
        if (!can_release_page_replicas(releases)) { return false; }
        release_marked_extents();
        return true;
    }

    [[nodiscard]] bool release_page_replicas(LogicalKVPageStore& pages,
                                             std::span<const LogicalKVPageHandle> releases) {
        if (!can_release_page_replicas(pages, releases)) { return false; }
        release_marked_extents();
        return true;
    }

    // Address-space teardown can leave part of an extent with no logical owner. Partition each
    // affected extent once, release all zero-reference runs, and republish retained runs with
    // generation-checked capabilities. Descriptor capacity is provisioned per Host page.
    [[nodiscard]] std::size_t release_unreferenced() noexcept {
        std::size_t released_bytes = 0;
        try {
            extent_scan_scratch_.clear();
            for (std::uint32_t index = 0; index < extents_.size(); ++index) {
                const Extent& extent = extents_[index];
                if (extent.state == ExtentState::Published && extent.allocation &&
                    extent.page_store != nullptr) {
                    extent_scan_scratch_.push_back(index);
                }
            }
            for (const std::uint32_t index : extent_scan_scratch_) {
                const std::size_t bytes =
                    partition_extent(index, [](const LogicalKVPageStore& pages,
                                               LogicalKVPageHandle page, std::uint32_t) {
                        return pages.address_references(page) == 0 && pages.source_pins(page) == 0;
                    });
                if (bytes > std::numeric_limits<std::size_t>::max() - released_bytes) {
                    std::terminate();
                }
                released_bytes += bytes;
            }
            // Spilled replicas are not part of any Host extent, so the extent walk above never
            // sees them. A page whose last reference has gone still holds its logical descriptor
            // (release_reference keeps it because host_replica is set) and its file slot. Reclaim
            // both here, or a long run leaks descriptors and file extents on every dropped
            // checkpoint. The owner map is keyed by the file slot that was assigned at spill
            // time; an entry whose page is no longer spilled through that slot is stale (restored
            // or reinterpreted) and is simply forgotten.
            for (auto it = spilled_owners_.begin(); it != spilled_owners_.end();) {
                const SpilledOwner& owner = it->second;
                const bool live =
                    owner.pages != nullptr && owner.pages->valid(owner.page) &&
                    owner.pages->spilled(owner.page) &&
                    owner.pages->host_replica(owner.page).spill_slot.has_value() &&
                    *owner.pages->host_replica(owner.page).spill_slot == it->first;
                if (!live) {
                    it = spilled_owners_.erase(it);
                    continue;
                }
                if (owner.pages->address_references(owner.page) != 0 ||
                    owner.pages->active_address_references(owner.page) != 0 ||
                    owner.pages->source_pins(owner.page) != 0 ||
                    owner.pages->device_resident(owner.page)) {
                    ++it;
                    continue;
                }
                const std::uint32_t slot = it->first;
                if (owner.pages->detach_spilled_replica(owner.page, slot)) {
                    if (spill_file_) { spill_file_->release(slot); }
                    it = spilled_owners_.erase(it);
                } else {
                    ++it;
                }
            }
        } catch (...) { std::terminate(); }
        return released_bytes;
    }

private:
    static constexpr std::uint32_t kInvalidIndex = std::numeric_limits<std::uint32_t>::max();

    [[nodiscard]] std::optional<HostKVAllocation>
    allocate_with_spill(LogicalKVPageStore& pages, const HostKVPageLayout& layout,
                        std::uint32_t wanted_pages, std::size_t needed_bytes) {
        auto allocation = arena_->allocate(layout, wanted_pages);
        while (!allocation && spill_configured()) {
            const std::size_t freed = spill_redundant(pages, needed_bytes);
            allocation = arena_->allocate(layout, wanted_pages);
            if (!allocation && freed == 0) { break; }
        }
        return allocation;
    }

    [[nodiscard]] KVSpillFile* ensure_spill_file() noexcept {
        if (spill_file_) { return spill_file_.get(); }
        if (!auto_spill_requested_ || auto_spill_failed_) { return nullptr; }
        try {
            spill_file_ = std::make_unique<KVSpillFile>(auto_spill_path_,
                                                        auto_spill_capacity_bytes_,
                                                        auto_spill_extent_bytes_);
            constexpr double kMib = 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[spill] opened file=%s capacity=%.0f MiB slots=%u extent=%zu\n",
                         auto_spill_path_.string().c_str(),
                         static_cast<double>(auto_spill_capacity_bytes_) / kMib,
                         spill_file_->capacity_extents(), spill_file_->extent_bytes());
            std::fflush(stderr);
        } catch (const std::exception& error) {
            auto_spill_failed_ = true;
            spill_file_.reset();
            std::fprintf(stderr, "[spill] auto spill disabled: %s\n", error.what());
            std::fflush(stderr);
            return nullptr;
        } catch (...) {
            auto_spill_failed_ = true;
            spill_file_.reset();
            std::fprintf(stderr, "[spill] auto spill disabled: unknown error\n");
            std::fflush(stderr);
            return nullptr;
        }
        return spill_file_.get();
    }

    void note_spill_failure(const char* what) noexcept {
        if (spill_failure_reports_ >= 3) { return; }
        ++spill_failure_reports_;
        std::fprintf(stderr, "[spill] refused: %s (bytes stay in their current tier)\n",
                     what != nullptr ? what : "unknown error");
        std::fflush(stderr);
    }

    void reclaim_redundant_spilled() noexcept {
        if (spilled_owners_.empty()) { return; }
        for (auto it = spilled_owners_.begin(); it != spilled_owners_.end();) {
            const SpilledOwner& owner = it->second;
            const bool live = owner.pages != nullptr && owner.pages->valid(owner.page) &&
                              owner.pages->spilled(owner.page) &&
                              owner.pages->host_replica(owner.page).spill_slot.has_value() &&
                              *owner.pages->host_replica(owner.page).spill_slot == it->first;
            if (!live) {
                it = spilled_owners_.erase(it);
                continue;
            }
            if (!owner.pages->device_resident(owner.page) ||
                owner.pages->source_pins(owner.page) != 0) {
                ++it;
                continue;
            }
            const std::uint32_t slot = it->first;
            if (owner.pages->detach_spilled_replica(owner.page, slot)) {
                if (spill_file_) { spill_file_->release(slot); }
                it = spilled_owners_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // The Host budget is a cap, so it can be spent while the plan still has logical pages to place.
    // With a file tier the cold group goes there; without one there is nowhere for the bytes, so the
    // page group is refused HERE - at the request, never at startup - and said out loud (a bounded
    // number of times) instead of looking like a silent success.
    void note_host_tier_refusal(std::size_t needed_bytes) noexcept {
        if (refusal_reports_ >= 3) { return; }
        ++refusal_reports_;
        constexpr double kMib = 1024.0 * 1024.0;
        const double needed   = static_cast<double>(needed_bytes) / kMib;
        if (!spill_file_) {
            std::fprintf(stderr,
                         "[host-kv] budget exhausted (%.0f MiB page group) and no spill file is "
                         "configured (automatic spill or NINFER_KV_SPILL_MB); refusing this group, "
                         "startup is unaffected\n",
                         needed);
        } else {
            std::fprintf(stderr,
                         "[host-kv] budget exhausted (%.0f MiB page group) and the spill file gave "
                         "nothing back; refusing this group, startup is unaffected\n",
                         needed);
        }
        std::fflush(stderr);
    }

    enum class ExtentState : std::uint8_t {
        Free,
        Reserved,
        Published,
    };

    struct Extent {
        ExtentState state              = ExtentState::Free;
        std::uint32_t generation       = 1;
        LogicalKVPageStore* page_store = nullptr;
        std::optional<HostKVAllocation> allocation;
        std::uint32_t head       = kInvalidIndex;
        std::uint32_t tail       = kInvalidIndex;
        std::uint32_t page_count = 0;
    };

    struct Membership {
        LogicalKVPageHandle page;
        std::uint64_t epoch    = 0;
        std::uint32_t coverage = 0;
        std::uint32_t extent   = kInvalidIndex;
        std::uint32_t offset   = 0;
        std::uint32_t next     = kInvalidIndex;
    };

    struct PartitionRun {
        std::uint32_t begin = 0;
        std::uint32_t head  = kInvalidIndex;
        std::uint32_t tail  = kInvalidIndex;
        std::uint32_t count = 0;
        bool release        = false;
    };

    struct SpilledOwner {
        LogicalKVPageStore* pages = nullptr;
        LogicalKVPageHandle page;
    };

    [[nodiscard]] bool valid(const HostKVExtentReservation& reservation) const noexcept {
        if (reservation.owner_ != this || reservation.descriptor_ >= extents_.size() ||
            reservation.page_store_ == nullptr) {
            return false;
        }
        const Extent& extent = extents_[reservation.descriptor_];
        return extent.state == ExtentState::Reserved &&
               extent.generation == reservation.generation_ &&
               extent.page_store == reservation.page_store_ && extent.allocation &&
               extent.page_count != 0 && extent.head != kInvalidIndex &&
               extent.tail != kInvalidIndex;
    }

    void validate(const HostKVExtentReservation& reservation) const {
        if (!valid(reservation)) { throw std::logic_error("Host KV extent reservation is stale"); }
    }

    [[nodiscard]] Extent& require(HostKVExtentCapability capability) {
        if (!valid(capability)) { throw std::invalid_argument("Host KV extent is stale"); }
        return extents_[capability.index_];
    }

    [[nodiscard]] const Extent& require(HostKVExtentCapability capability) const {
        if (!valid(capability)) { throw std::invalid_argument("Host KV extent is stale"); }
        return extents_[capability.index_];
    }

    static void increment_generation(std::uint32_t& generation) noexcept {
        ++generation;
        if (generation == 0) { ++generation; }
    }

    [[nodiscard]] std::uint32_t take_membership() noexcept {
        if (free_membership_count_ == 0) { return kInvalidIndex; }
        return free_memberships_[--free_membership_count_];
    }

    void begin_release_marks() const noexcept {
        affected_extents_.clear();
        ++release_stamp_;
        if (release_stamp_ == 0) {
            std::fill(release_marks_.begin(), release_marks_.end(), 0);
            std::fill(extent_marks_.begin(), extent_marks_.end(), 0);
            release_stamp_ = 1;
        }
    }

    [[nodiscard]] bool mark_release(LogicalKVPageStore& pages,
                                    LogicalKVPageHandle page) const noexcept {
        if (!can_release_page_replica(pages, page)) { return false; }
        const HostKVPageReplica replica = pages.host_replica(page);
        if (!valid(replica.extent) || replica.membership_node >= memberships_.size()) {
            return false;
        }
        const Membership& membership = memberships_[replica.membership_node];
        if (membership.page != page || membership.extent != replica.extent.index_ ||
            membership.offset != replica.page_offset ||
            replica.page_offset >= extents_[replica.extent.index_].page_count ||
            extents_[replica.extent.index_].page_store != &pages) {
            return false;
        }
        if (release_marks_[replica.membership_node] == release_stamp_) { return false; }
        release_marks_[replica.membership_node] = release_stamp_;
        if (extent_marks_[replica.extent.index_] != release_stamp_) {
            extent_marks_[replica.extent.index_] = release_stamp_;
            affected_extents_.push_back(replica.extent.index_);
        }
        return true;
    }

    void release_marked_extents() {
        for (const std::uint32_t index : affected_extents_) {
            (void)partition_extent(
                index, [&](const LogicalKVPageStore&, LogicalKVPageHandle, std::uint32_t node) {
                    return release_marks_[node] == release_stamp_;
                });
        }
    }

    template <typename Predicate>
    [[nodiscard]] std::size_t partition_extent(std::uint32_t index, Predicate&& should_release) {
        if (index >= extents_.size()) {
            throw std::logic_error("Host KV partition extent index is out of range");
        }
        Extent& original = extents_[index];
        if (original.state != ExtentState::Published || original.page_store == nullptr ||
            !original.allocation || original.page_count == 0 ||
            original.allocation->page_count() != original.page_count) {
            throw std::logic_error("Host KV extent is not partitionable");
        }
        LogicalKVPageStore* const pages = original.page_store;
        const HostKVExtentCapability old(this, index, original.generation);

        partition_runs_.clear();
        std::uint32_t node           = original.head;
        bool any_release             = false;
        std::uint32_t retained_runs  = 0;
        std::uint32_t released_pages = 0;
        for (std::uint32_t offset = 0; offset < original.page_count; ++offset) {
            if (node == kInvalidIndex || node >= memberships_.size()) {
                throw std::logic_error("Host KV extent membership is truncated");
            }
            const Membership& entry = memberships_[node];
            if (!pages->valid(entry.page) || !pages->host_resident(entry.page)) {
                throw std::logic_error("Host KV extent membership is stale");
            }
            const HostKVPageReplica replica = pages->host_replica(entry.page);
            if (entry.extent != index || entry.offset != offset || replica.extent != old ||
                replica.page_offset != offset || replica.membership_node != node ||
                replica.content_epoch != entry.epoch ||
                replica.committed_columns != entry.coverage) {
                throw std::logic_error("Host KV extent membership disagrees with its replica");
            }
            const bool release = should_release(*pages, entry.page, node);
            if (release && (pages->source_pins(entry.page) != 0 ||
                            (!pages->device_resident(entry.page) &&
                             pages->address_references(entry.page) != 0))) {
                throw std::logic_error("Host KV partition contains an unreleasable page");
            }
            if (partition_runs_.empty() || partition_runs_.back().release != release) {
                partition_runs_.push_back(PartitionRun{
                    .begin = offset, .head = node, .tail = node, .count = 1, .release = release});
                if (!release) { ++retained_runs; }
            } else {
                PartitionRun& run = partition_runs_.back();
                run.tail          = node;
                ++run.count;
            }
            if (release) {
                any_release = true;
                ++released_pages;
            }
            node = entry.next;
        }
        if (node != kInvalidIndex) {
            throw std::logic_error("Host KV extent membership exceeds its page count");
        }
        if (!any_release) { return 0; }
        const std::uint32_t additional_extents = retained_runs == 0 ? 0U : retained_runs - 1U;
        if (additional_extents > free_count_) {
            throw std::logic_error("Host KV partition descriptor capacity is exhausted");
        }
        const std::size_t stride = page_layout(*pages).page_stride;
        if (released_pages > std::numeric_limits<std::size_t>::max() / stride) {
            throw std::overflow_error("Host KV released byte count overflow");
        }
        const std::size_t released_bytes = stride * static_cast<std::size_t>(released_pages);

        HostKVAllocation remaining = std::move(*original.allocation);
        original.allocation.reset();
        increment_generation(original.generation);
        bool original_assigned = false;
        for (std::size_t run_index = 0; run_index < partition_runs_.size(); ++run_index) {
            const PartitionRun& run = partition_runs_[run_index];
            HostKVAllocation allocation;
            if (run_index + 1U == partition_runs_.size()) {
                allocation = std::move(remaining);
            } else {
                auto split = arena_->split(std::move(remaining), run.count);
                allocation = std::move(split.first);
                remaining  = std::move(split.second);
            }
            memberships_[run.tail].next = kInvalidIndex;

            if (run.release) {
                std::uint32_t release_node = run.head;
                for (std::uint32_t offset = 0; offset < run.count; ++offset) {
                    if (release_node == kInvalidIndex) { std::terminate(); }
                    Membership& entry        = memberships_[release_node];
                    const std::uint32_t next = entry.next;
                    if (!pages->detach_host_replica(entry.page, old)) { std::terminate(); }
                    entry                                       = {};
                    free_memberships_[free_membership_count_++] = release_node;
                    release_node                                = next;
                }
                if (release_node != kInvalidIndex || !allocation.release()) { std::terminate(); }
                continue;
            }

            const std::uint32_t target_index = !original_assigned ? index : free_[--free_count_];
            Extent& target                   = extents_[target_index];
            if (target_index != index && target.state != ExtentState::Free) { std::terminate(); }
            original_assigned = true;
            target.state      = ExtentState::Published;
            target.page_store = pages;
            target.allocation.emplace(std::move(allocation));
            target.head       = run.head;
            target.tail       = run.tail;
            target.page_count = run.count;
            const HostKVExtentCapability replacement(this, target_index, target.generation);
            std::uint32_t retained_node = run.head;
            for (std::uint32_t offset = 0; offset < run.count; ++offset) {
                if (retained_node == kInvalidIndex) { std::terminate(); }
                Membership& entry        = memberships_[retained_node];
                const std::uint32_t next = entry.next;
                pages->rebind_host_replica(entry.page,
                                           HostKVPageReplica{.extent          = old,
                                                             .page_offset     = run.begin + offset,
                                                             .membership_node = retained_node,
                                                             .content_epoch   = entry.epoch,
                                                             .committed_columns = entry.coverage},
                                           HostKVPageReplica{.extent            = replacement,
                                                             .page_offset       = offset,
                                                             .membership_node   = retained_node,
                                                             .content_epoch     = entry.epoch,
                                                             .committed_columns = entry.coverage});
                entry.extent  = target_index;
                entry.offset  = offset;
                retained_node = next;
            }
            if (retained_node != kInvalidIndex) { std::terminate(); }
        }

        if (!original_assigned) {
            original.state      = ExtentState::Free;
            original.page_store = nullptr;
            original.allocation.reset();
            original.head        = kInvalidIndex;
            original.tail        = kInvalidIndex;
            original.page_count  = 0;
            free_[free_count_++] = index;
        }
        return released_bytes;
    }

    void release_descriptor(std::uint32_t index, Extent& extent) noexcept {
        std::uint32_t node = extent.head;
        for (std::uint32_t offset = 0; offset < extent.page_count; ++offset) {
            if (node == kInvalidIndex) { std::terminate(); }
            const std::uint32_t next                    = memberships_[node].next;
            memberships_[node]                          = {};
            free_memberships_[free_membership_count_++] = node;
            node                                        = next;
        }
        if (node != kInvalidIndex) { std::terminate(); }
        extent.state      = ExtentState::Free;
        extent.page_store = nullptr;
        extent.allocation.reset();
        extent.head       = kInvalidIndex;
        extent.tail       = kInvalidIndex;
        extent.page_count = 0;
        increment_generation(extent.generation);
        free_[free_count_++] = index;
    }

    static void consume(HostKVExtentReservation& reservation) noexcept {
        reservation.owner_      = nullptr;
        reservation.page_store_ = nullptr;
    }

    HostKVArena* arena_ = nullptr;
    std::vector<Extent> extents_;
    std::vector<std::uint32_t> free_;
    std::uint32_t free_count_ = 0;
    std::vector<Membership> memberships_;
    std::vector<std::uint32_t> free_memberships_;
    std::uint32_t free_membership_count_ = 0;
    mutable std::vector<std::uint32_t> release_marks_;
    mutable std::vector<std::uint32_t> extent_marks_;
    mutable std::vector<std::uint32_t> affected_extents_;
    mutable std::uint32_t release_stamp_ = 0;
    std::vector<std::uint32_t> extent_scan_scratch_;
    std::vector<PartitionRun> partition_runs_;
    std::unique_ptr<KVSpillFile> spill_file_;
    std::filesystem::path auto_spill_path_;
    std::size_t auto_spill_capacity_bytes_ = 0;
    std::size_t auto_spill_extent_bytes_   = 0;
    bool auto_spill_requested_             = false;
    bool auto_spill_failed_                = false;
    std::unordered_map<std::uint32_t, SpilledOwner> spilled_owners_;
    std::uint64_t spill_epoch_    = 0;
    std::uint64_t spill_need_count_ = 0;
    std::uint32_t refusal_reports_ = 0;
    std::uint32_t spill_failure_reports_ = 0;
};

inline HostKVExtentReservation::~HostKVExtentReservation() {
    if (owner_ != nullptr) { owner_->abort(*this); }
}

} // namespace ninfer::models::text_arch::detail
