#pragma once

#include "models/common/text_arch/state/state_image.h"
#include "models/common/text_arch/program/storage/state_replica_counts.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::detail {

class StateImageStore;

class StateImageHandle {
public:
    StateImageHandle() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] friend bool operator==(StateImageHandle, StateImageHandle) noexcept = default;

private:
    StateImageHandle(const StateImageStore* owner, std::uint32_t index,
                     std::uint32_t generation) noexcept
        : owner_(owner), index_(index), generation_(generation) {}

    const StateImageStore* owner_ = nullptr;
    std::uint32_t index_          = 0;
    std::uint32_t generation_     = 0;

    friend class StateImageStore;
};

enum class StateReplicaResidency : std::uint8_t {
    None,
    DeviceOnly,
    HostOnly,
    Both,
};

enum class StateTransferDirection : std::uint8_t {
    DeviceToHost,
    HostToDevice,
    HostToFork,
};

struct StateImageSelectors {
    std::int32_t source      = -1;
    std::int32_t destination = -1;
};

// task-78: diagnosis for an active-safe shrink whose tail slot is not free. A tail slot can be
// held by a live resident lane (must never be moved/unmapped), by a host-backed checkpoint
// Device replica (droppable, Host stays authoritative), or by an unreferenced DeviceOnly
// retained checkpoint (droppable only as a whole checkpoint record; prefix cache may lose it).
struct StateImageTailOccupancy {
    std::uint32_t active_state_slots                  = 0;
    std::uint32_t host_backed_checkpoints             = 0;
    std::uint32_t host_backed_droppable               = 0;
    std::uint32_t device_only_checkpoints             = 0;
    std::uint32_t device_only_unreferenced_checkpoints = 0;
    std::uint32_t reserved_or_other                   = 0;
};

class StateImageTransfer {
public:
    StateImageTransfer() noexcept = default;
    ~StateImageTransfer();

    StateImageTransfer(StateImageTransfer&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), id_(std::exchange(other.id_, 0)),
          direction_(other.direction_), source_(other.source_), destination_(other.destination_) {}

    StateImageTransfer& operator=(StateImageTransfer&&)      = delete;
    StateImageTransfer(const StateImageTransfer&)            = delete;
    StateImageTransfer& operator=(const StateImageTransfer&) = delete;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] StateTransferDirection direction() const noexcept { return direction_; }

private:
    StateImageTransfer(StateImageStore& owner, std::uint64_t id, StateTransferDirection direction,
                       StateImageHandle source, StateImageHandle destination) noexcept
        : owner_(&owner), id_(id), direction_(direction), source_(source),
          destination_(destination) {}

    StateImageStore* owner_           = nullptr;
    std::uint64_t id_                 = 0;
    StateTransferDirection direction_ = StateTransferDirection::DeviceToHost;
    StateImageHandle source_;
    StateImageHandle destination_;

    friend class StateImageStore;
};

// Program-private logical StateImage ownership. Logical identity is independent from Device and
// Host replicas; published raw Tensor views are reconstructed only from an active Device binding.
class StateImageStore {
public:
    // device_capacity: how many of the device pool's slots this store may allocate (0 = all). The
    // loop adapter (opt-in, T>=2) appends (T-1) extra pass-slot sets after the base range in the
    // same StateImageDevicePool; those extra slots belong to the recurrent passes, not to the
    // state store, so the store is given only the base image count and can never hand out (or
    // overwrite) a pass slot as a lane/checkpoint image.
    StateImageStore(text_arch::StateImageDevicePool& device, text_arch::HostStatePool* host,
                    std::uint32_t logical_capacity, std::uint32_t device_capacity = 0,
                    std::uint32_t max_device_capacity = 0)
        : device_(&device), host_(host), objects_(logical_capacity),
          free_objects_(logical_capacity),
          free_device_slots_(static_cast<std::size_t>(
              device_capacity == 0 ? device.slot_count() : device_capacity)),
          free_object_count_(logical_capacity),
          free_device_count_(static_cast<std::uint32_t>(free_device_slots_.size())),
          max_device_capacity_(max_device_capacity == 0
                                   ? static_cast<std::uint32_t>(free_device_slots_.size())
                                   : max_device_capacity) {
        if (logical_capacity == 0 || free_device_slots_.empty() ||
            free_device_slots_.size() > static_cast<std::size_t>(device.slot_count()) ||
            max_device_capacity_ < free_device_slots_.size() ||
            logical_capacity < static_cast<std::uint32_t>(free_device_slots_.size()) ||
            (host != nullptr &&
             logical_capacity < static_cast<std::uint32_t>(free_device_slots_.size()) +
                                    host->capacity())) {
            throw std::invalid_argument("StateImageStore capacity is inconsistent");
        }
        for (std::uint32_t index = 0; index < logical_capacity; ++index) {
            free_objects_[index] = logical_capacity - 1U - index;
        }
        for (std::uint32_t index = 0; index < free_device_slots_.size(); ++index) {
            free_device_slots_[index] =
                static_cast<std::int32_t>(free_device_slots_.size() - 1U - index);
        }
    }

    StateImageStore(const StateImageStore&)            = delete;
    StateImageStore& operator=(const StateImageStore&) = delete;
    StateImageStore(StateImageStore&&)                 = delete;
    StateImageStore& operator=(StateImageStore&&)      = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept {
        return static_cast<std::uint32_t>(objects_.size());
    }

    // One slot's byte size, straight from the device pool's layout. The transport needs it before any
    // image exists, so it has to come from the layout and not from an export.
    [[nodiscard]] std::size_t image_bytes() const noexcept {
        return device_->host_layout().image_bytes;
    }

    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return capacity() - free_object_count_;
    }

    [[nodiscard]] std::uint32_t device_occupied() const noexcept {
        return static_cast<std::uint32_t>(free_device_slots_.size()) - free_device_count_;
    }

    [[nodiscard]] std::uint32_t device_capacity() const noexcept {
        return static_cast<std::uint32_t>(free_device_slots_.size());
    }

    [[nodiscard]] std::uint32_t max_device_capacity() const noexcept {
        return max_device_capacity_;
    }

    // task-39: grow the Device-slot budget by appending tail slot ids. Slot ids are stable and
    // monotonic; an active slot is never moved or renumbered. The physical pool maps the matching
    // tail blocks before calling this (manual-target / idle executor order).
    [[nodiscard]] bool grow_device_slots(std::uint32_t target_capacity) noexcept {
        const auto current = static_cast<std::uint32_t>(free_device_slots_.size());
        if (target_capacity <= current) { return target_capacity == current; }
        if (target_capacity > max_device_capacity_) { return false; }
        // task-64: only [0, free_device_count_) is the free list. If some low slots are occupied
        // (a retained checkpoint, etc.) then [free_device_count_, current) holds stale ids from
        // before the capacity shrank; appending at `current` and adding the count left those
        // stale ids counted as free. That handed out same Device slot twice (C8 4->8 after a
        // state4 phase) -> aliased StateImage bindings and gdn_replay_fold overlap. Resize to the
        // new capacity and write the new tail ids starting at free_device_count_, overwriting the
        // stale entries; all previously-free ids [0, free_device_count_) stay intact.
        const std::uint32_t free_before = free_device_count_;
        try {
            free_device_slots_.resize(target_capacity);
            for (std::uint32_t slot = current; slot < target_capacity; ++slot) {
                free_device_slots_[free_device_count_++] = static_cast<std::int32_t>(slot);
            }
        } catch (...) {
            // resize() is the only throwing step; if it fails nothing was changed.
            free_device_count_ = free_before;
            return false;
        }
        return true;
    }

    // task-74: shrink only tail slots that are entirely free. Active objects, pending transfers
    // and pinned checkpoints in LOW slots stay valid and are never moved or unmapped; a resident
    // lane may keep its low base slot while unused tail slots are returned. Only device slots
    // >= target must all be free (a pin on any of them still blocks the shrink). The old
    // `all slots below target free` rule was the idle-only assumption that made continuous
    // low-concurrency shrink impossible.
    [[nodiscard]] bool can_shrink_device_slots(std::uint32_t target_capacity) const noexcept {
        const auto current = static_cast<std::uint32_t>(free_device_slots_.size());
        if (target_capacity >= current) { return true; }
        if (target_capacity == 0) { return false; }
        std::uint32_t free_tail = 0;
        for (std::uint32_t i = 0; i < free_device_count_; ++i) {
            if (free_device_slots_[i] >= static_cast<std::int32_t>(target_capacity)) {
                ++free_tail;
            }
        }
        return free_tail == current - target_capacity;
    }

    [[nodiscard]] bool shrink_device_slots(std::uint32_t target_capacity) noexcept {
        if (!can_shrink_device_slots(target_capacity)) { return false; }
        const auto current = static_cast<std::uint32_t>(free_device_slots_.size());
        if (target_capacity >= current) { return true; }
        std::size_t kept = 0;
        for (std::uint32_t i = 0; i < free_device_count_; ++i) {
            if (free_device_slots_[i] < static_cast<std::int32_t>(target_capacity)) {
                free_device_slots_[kept++] = free_device_slots_[i];
            }
        }
        free_device_slots_.resize(target_capacity);
        free_device_count_ = static_cast<std::uint32_t>(kept);
        return true;
    }

    [[nodiscard]] std::uint32_t host_occupied() const noexcept {
        return host_ == nullptr ? 0U : host_->occupied();
    }

    [[nodiscard]] std::optional<StateImageHandle> reserve_destination() noexcept {
        return allocate(StateImageRole::ReservedDestination, true);
    }

    [[nodiscard]] std::optional<StateImageHandle> reserve_logical_destination() noexcept {
        return allocate(StateImageRole::ReservedDestination, false);
    }

    [[nodiscard]] std::optional<StateImageHandle> reserve_reset(cudaStream_t stream = nullptr) {
        std::optional<StateImageHandle> handle = allocate(StateImageRole::ActiveMutable, true);
        if (!handle) { return std::nullopt; }
        try {
            Object& object = require(*handle);
            device_->zero_slot(*object.device_slot, stream);
            object.content_epoch = next_epoch();
        } catch (...) {
            (void)release(*handle);
            throw;
        }
        return handle;
    }

    void activate_reset(StateImageHandle handle, cudaStream_t stream = nullptr) {
        Object& object = require(handle);
        if (object.role != StateImageRole::ReservedDestination || !object.device_slot ||
            object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage reset reservation is not activatable");
        }
        device_->zero_slot(*object.device_slot, stream);
        object.content_epoch = next_epoch();
        object.role          = StateImageRole::ActiveMutable;
    }

    [[nodiscard]] bool valid(StateImageHandle handle) const noexcept {
        return handle.owner_ == this && handle.index_ < objects_.size() &&
               objects_[handle.index_].role != StateImageRole::Free &&
               objects_[handle.index_].generation == handle.generation_;
    }

    [[nodiscard]] std::uint32_t descriptor_index(StateImageHandle handle) const {
        (void)require(handle);
        return handle.index_;
    }

    [[nodiscard]] StateImageRole role(StateImageHandle handle) const {
        return require(handle).role;
    }

    [[nodiscard]] StateReplicaResidency residency(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (object.device_slot && object.host_slot) { return StateReplicaResidency::Both; }
        if (object.device_slot) { return StateReplicaResidency::DeviceOnly; }
        if (object.host_slot) { return StateReplicaResidency::HostOnly; }
        return StateReplicaResidency::None;
    }

    [[nodiscard]] bool device_resident(StateImageHandle handle) const {
        return require(handle).device_slot.has_value();
    }

    [[nodiscard]] bool host_resident(StateImageHandle handle) const {
        return require(handle).host_slot.has_value();
    }

    [[nodiscard]] std::uint64_t content_epoch(StateImageHandle handle) const {
        return require(handle).content_epoch;
    }

    [[nodiscard]] std::uint32_t source_pins(StateImageHandle handle) const {
        return require(handle).source_pins;
    }

    [[nodiscard]] std::uint32_t checkpoint_references(StateImageHandle handle) const {
        return require(handle).checkpoint_references;
    }

    void retain_checkpoint_reference(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable ||
            object.checkpoint_references == std::numeric_limits<std::uint32_t>::max()) {
            throw std::logic_error("StateImage checkpoint reference is not retainable");
        }
        ++object.checkpoint_references;
        object.release_pending = false;
    }

    [[nodiscard]] bool can_release_checkpoint_owner(StateImageHandle handle) const noexcept {
        if (!valid(handle)) { return false; }
        const Object& object = objects_[handle.index_];
        return object.role == StateImageRole::CheckpointImmutable &&
               object.checkpoint_references != 0;
    }

    // Content owners and readers retire independently. A last checkpoint can disappear while
    // another request still reads this immutable image; that read lease keeps its replicas alive.
    [[nodiscard]] bool release_checkpoint_owner(StateImageHandle handle) noexcept {
        if (!can_release_checkpoint_owner(handle)) { return false; }
        Object& object = objects_[handle.index_];
        // task-35: a DeviceOnly checkpoint record being given up (no Host replica to fall back
        // to) is the "unreferenced DeviceOnly checkpoint dropped" lifecycle event the cleanup
        // logs report per call. Count per record owner released; a shared state counts each.
        if (object.role == StateImageRole::CheckpointImmutable && object.device_slot &&
            !object.host_slot) {
            ++device_only_checkpoint_records_dropped_;
        }
        if (--object.checkpoint_references == 0) {
            object.release_pending = true;
            retire_released_owner(handle);
        }
        return true;
    }

    void release_checkpoint_reference(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable ||
            object.checkpoint_references == 0) {
            throw std::logic_error("StateImage checkpoint reference is not releasable");
        }
        --object.checkpoint_references;
    }

    [[nodiscard]] std::int32_t physical_slot(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (!object.device_slot) {
            throw std::logic_error("StateImage has no published Device replica");
        }
        return *object.device_slot;
    }

    // The slot an in-flight Host->Device restore is copying INTO. `device_slot` is only published
    // when the transfer commits; a side state keyed by the state slot (the QSA per-slot tail) has
    // to target the pending slot while the state transfer is still in flight. Returns the
    // published slot when there is one, otherwise the pending one; throws when neither exists.
    [[nodiscard]] std::int32_t pending_physical_slot(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (object.device_slot) { return *object.device_slot; }
        if (object.pending_device_slot) { return *object.pending_device_slot; }
        throw std::logic_error("StateImage has no published or pending Device replica");
    }

    // The Host-side mirror of physical_slot: it names the Host replica so a caller outside this
    // class can reach the bytes. Everything needed to export a state image already existed --
    // HostStatePool::view() has been there all along -- but nothing could hand out the slot, which
    // is why the image looked unexportable.
    [[nodiscard]] text_arch::HostStateSlotHandle host_slot(StateImageHandle handle) const {
        const Object& object = require(handle);
        if (!object.host_slot.has_value()) {
            throw std::logic_error("StateImage has no published Host replica");
        }
        return *object.host_slot;
    }
    // The import-side mirror of host_slot(): it hands an already-filled Host slot to a freshly
    // reserved object, so a restored image has somewhere to live. Without this, import could fill a
    // Host slot but never attach it to anything the rest of the program can name.
    //
    // Only a ReservationDestination with no replicas may adopt: adopting into a live object would
    // orphan whatever it already held.
    [[nodiscard]] bool adopt_host_replica(StateImageHandle handle,
                                          text_arch::HostStateSlotHandle slot) noexcept {
        if (!valid(handle) || host_ == nullptr || slot.owner != host_) { return false; }
        Object& object = objects_[handle.index_];
        if (object.role != StateImageRole::ReservedDestination || object.device_slot ||
            object.host_slot || has_pending_replica(object) || object.source_pins != 0 ||
            object.destination_pinned) {
            return false;
        }
        object.host_slot     = slot;
        object.content_epoch = next_epoch();
        // A restored image is a checkpoint by construction: freeze() cannot be used afterwards
        // because it demands a Device slot, and a checkpoint reference cannot be taken unless the
        // role is already CheckpointImmutable.
        object.role = StateImageRole::CheckpointImmutable;
        return true;
    }
    void move_checkpoint_to_active(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
            object.checkpoint_references != 0 || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage checkpoint is not movable");
        }
        if (object.host_slot) {
            if (host_ == nullptr || !host_->release(*object.host_slot)) {
                throw std::logic_error("StateImage Host replica could not be consumed by Move");
            }
            object.host_slot.reset();
        }
        object.role = StateImageRole::ActiveMutable;
    }

    [[nodiscard]] bool drop_device_replica(StateImageHandle handle) noexcept {
        if (!valid(handle)) { return false; }
        Object& object = objects_[handle.index_];
        if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
            !object.host_slot || object.source_pins != 0 || object.destination_pinned ||
            has_pending_replica(object)) {
            return false;
        }
        return_device_slot(*object.device_slot);
        object.device_slot.reset();
        // task-35: the Host replica stays authoritative; this is the "host-backed checkpoint
        // device replica dropped" lifecycle event (active low-slot cleanup, state grow, shrink,
        // graph recapture all funnel through here).
        ++host_backed_device_replicas_dropped_;
        return true;
    }

    // Graph recapture needs at least one free Device StateImage slot for its capture dry run.
    // Retained prefix checkpoints may occupy all of them while their Host replica stays
    // authoritative. Drop up to `wanted` redundant Device replicas (the next restore re-uploads
    // from Host) so capture can proceed without discarding the retained checkpoint itself.
    // Caller holds the idle contract: no live source pin, destination pin or pending replica.
    // Returns the number of slots released.
    [[nodiscard]] std::uint32_t drop_checkpoint_device_replicas(std::uint32_t wanted) noexcept {
        std::uint32_t freed = 0;
        for (std::uint32_t index = 0; index < objects_.size() && freed < wanted; ++index) {
            Object& object = objects_[index];
            if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
                !object.host_slot || object.source_pins != 0 || object.destination_pinned ||
                has_pending_replica(object)) {
                continue;
            }
            if (drop_device_replica(StateImageHandle(this, index, object.generation))) { ++freed; }
        }
        return freed;
    }

    // task-62: how many Device replicas of host-backed checkpoints can be dropped while their
    // Host replica remains authoritative. Same predicate as drop_checkpoint_device_replicas, so
    // the idle state-tail cleanup can choose its next step without mutating first.
    [[nodiscard]] std::uint32_t
    droppable_checkpoint_device_replicas() const noexcept {
        std::uint32_t count = 0;
        for (const auto& object : objects_) {
            if (object.role == StateImageRole::CheckpointImmutable && object.device_slot &&
                object.host_slot && object.source_pins == 0 && !object.destination_pinned &&
                !has_pending_replica(object)) {
                ++count;
            }
        }
        return count;
    }

    // task-78: only the Host-backed replicas below the first genuinely free slot need to be
    // evicted for low-slot admission placement. Host remains authoritative; this is not a
    // checkpoint-record drop. Used at the same quiescent worker point as active-safe resize.
    [[nodiscard]] std::uint32_t
    drop_checkpoint_device_replicas_below(std::uint32_t slot_limit,
                                          std::uint32_t wanted) noexcept {
        if (slot_limit == 0) { return 0; }
        std::uint32_t freed = 0;
        for (std::uint32_t index = 0; index < objects_.size() && freed < wanted; ++index) {
            Object& object = objects_[index];
            if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
                !object.host_slot ||
                static_cast<std::uint32_t>(*object.device_slot) >= slot_limit ||
                object.source_pins != 0 || object.destination_pinned ||
                has_pending_replica(object)) {
                continue;
            }
            if (drop_device_replica(StateImageHandle(this, index, object.generation))) {
                ++freed;
            }
        }
        return freed;
    }

    // task-78: a DeviceOnly retained checkpoint has no Host replica. It is safe to drop the
    // whole checkpoint record only when it is unreferenced: exactly the checkpoint record's own
    // owner reference remains (no live reader), no source/destination pins and no pending
    // replica. The Program removes the record and releases this owner reference atomically at
    // the quiescent point; the prefix cache entry may be lost.
    [[nodiscard]] bool
    unreferenced_device_only_checkpoint(
        StateImageHandle handle,
        std::uint32_t expected_owner_references = 1U) const noexcept {
        if (!valid(handle)) { return false; }
        const Object& object = objects_[handle.index_];
        return object.role == StateImageRole::CheckpointImmutable && object.device_slot.has_value() &&
               !object.host_slot.has_value() &&
               object.checkpoint_references == expected_owner_references &&
               object.source_pins == 0 && !object.destination_pinned &&
               !has_pending_replica(object);
    }

    [[nodiscard]] std::optional<std::uint32_t> lowest_free_device_slot() const noexcept {
        if (free_device_count_ == 0) { return std::nullopt; }
        std::uint32_t lowest = std::numeric_limits<std::uint32_t>::max();
        for (std::uint32_t index = 0; index < free_device_count_; ++index) {
            const auto slot = free_device_slots_[index];
            if (slot >= 0 && static_cast<std::uint32_t>(slot) < lowest) {
                lowest = static_cast<std::uint32_t>(slot);
            }
        }
        if (lowest == std::numeric_limits<std::uint32_t>::max()) { return std::nullopt; }
        return lowest;
    }

    [[nodiscard]] StateImageTailOccupancy
    tail_occupancy_at_or_above(std::uint32_t target_base_slots) const noexcept {
        StateImageTailOccupancy occupancy;
        for (const auto& object : objects_) {
            if (!object.device_slot ||
                static_cast<std::uint32_t>(*object.device_slot) < target_base_slots) {
                continue;
            }
            if (object.role == StateImageRole::ActiveMutable) {
                ++occupancy.active_state_slots;
                continue;
            }
            if (object.role != StateImageRole::CheckpointImmutable) {
                ++occupancy.reserved_or_other;
                continue;
            }
            if (object.host_slot.has_value()) {
                ++occupancy.host_backed_checkpoints;
                if (object.source_pins == 0 && !object.destination_pinned &&
                    !has_pending_replica(object)) {
                    ++occupancy.host_backed_droppable;
                }
                continue;
            }
            ++occupancy.device_only_checkpoints;
            if (object.checkpoint_references == 1U && object.source_pins == 0 &&
                !object.destination_pinned && !has_pending_replica(object)) {
                ++occupancy.device_only_unreferenced_checkpoints;
            }
        }
        return occupancy;
    }

    // task-35: whole-pool lifecycle snapshot (current occupancy by replica set + cumulative
    // drop counters). Same predicates as drop_device_replica()/unreferenced_device_only_checkpoint(),
    // so `droppable_host_backed_checkpoints` is exactly what a cleanup call would consider.
    [[nodiscard]] StateReplicaCounts replica_counts() const noexcept {
        StateReplicaCounts out;
        out.logical_capacity = capacity();
        out.device_capacity  = device_capacity();
        out.device_occupied  = device_occupied();
        for (const auto& object : objects_) {
            const bool device = object.device_slot.has_value();
            const bool host   = object.host_slot.has_value();
            bool droppable_host_backed      = false;
            bool unreferenced_device_only   = false;
            if (object.role == StateImageRole::CheckpointImmutable) {
                const bool clean = object.source_pins == 0 && !object.destination_pinned &&
                                   !has_pending_replica(object);
                droppable_host_backed    = device && host && clean;
                unreferenced_device_only = device && !host && clean &&
                                           object.checkpoint_references == 1U;
            }
            tally_state_replica(out, object.role, device, host, droppable_host_backed,
                                unreferenced_device_only);
        }
        out.host_backed_device_replicas_dropped    = host_backed_device_replicas_dropped_;
        out.device_only_checkpoint_records_dropped = device_only_checkpoint_records_dropped_;
        return out;
    }

    [[nodiscard]] bool drop_host_replica(StateImageHandle handle) noexcept {
        if (!valid(handle)) { return false; }
        Object& object = objects_[handle.index_];
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.device_slot || !object.host_slot || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object) ||
            !host_->release(*object.host_slot)) {
            return false;
        }
        object.host_slot.reset();
        return true;
    }

    // Transfers the Device replica to a new logical identity while the old immutable identity
    // keeps its Host replica. This is the zero-copy preserving branch for a Both source.
    void split_device_replica_identity(StateImageHandle source, StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source == destination || source_object.role != StateImageRole::CheckpointImmutable ||
            !source_object.device_slot || !source_object.host_slot ||
            source_object.source_pins != 0 || source_object.destination_pinned ||
            has_pending_replica(source_object) ||
            destination_object.role != StateImageRole::ReservedDestination ||
            destination_object.device_slot || destination_object.host_slot ||
            has_pending_replica(destination_object) || destination_object.source_pins != 0 ||
            destination_object.destination_pinned) {
            throw std::logic_error("StateImage replica identity split is invalid");
        }
        destination_object.device_slot   = source_object.device_slot;
        destination_object.content_epoch = source_object.content_epoch;
        destination_object.role          = StateImageRole::ActiveMutable;
        source_object.device_slot.reset();
    }

    void freeze(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::ActiveMutable || !object.device_slot ||
            object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage active image is not freezable");
        }
        object.content_epoch = next_epoch();
        object.role          = StateImageRole::CheckpointImmutable;
    }

    void thaw(StateImageHandle handle) {
        Object& object = require(handle);
        if (object.role != StateImageRole::CheckpointImmutable || !object.device_slot ||
            object.checkpoint_references != 0 || object.source_pins != 0 ||
            object.destination_pinned || has_pending_replica(object)) {
            throw std::logic_error("StateImage checkpoint is not thawable");
        }
        object.role = StateImageRole::ActiveMutable;
    }

    [[nodiscard]] StateImageSelectors begin_fork(StateImageHandle source,
                                                 StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source == destination || source_object.role != StateImageRole::CheckpointImmutable ||
            !source_object.device_slot ||
            source_object.source_pins == std::numeric_limits<std::uint32_t>::max() ||
            destination_object.role != StateImageRole::ReservedDestination ||
            !destination_object.device_slot || destination_object.source_pins != 0 ||
            destination_object.destination_pinned || has_pending_replica(destination_object)) {
            throw std::logic_error("StateImage fork binding is invalid");
        }
        ++source_object.source_pins;
        destination_object.destination_pinned = true;
        destination_object.role               = StateImageRole::ActiveMutable;
        destination_object.content_epoch      = source_object.content_epoch;
        return {.source      = *source_object.device_slot,
                .destination = *destination_object.device_slot};
    }

    void commit_fork(StateImageHandle source, StateImageHandle destination) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (source_object.role != StateImageRole::CheckpointImmutable ||
            source_object.source_pins == 0 ||
            destination_object.role != StateImageRole::ActiveMutable ||
            !destination_object.device_slot || !destination_object.destination_pinned) {
            throw std::logic_error("StateImage fork commit is invalid");
        }
        --source_object.source_pins;
        destination_object.destination_pinned = false;
        retire_released_owner(source);
    }

    void abort_fork(StateImageHandle source, StateImageHandle destination) {
        if (!can_abort_fork(source, destination)) {
            throw std::logic_error("StateImage fork abort is invalid");
        }
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        --source_object.source_pins;
        destination_object.destination_pinned = false;
        destination_object.role               = StateImageRole::ReservedDestination;
        destination_object.content_epoch      = 0;
        retire_released_owner(source);
    }

    [[nodiscard]] bool can_abort_fork(StateImageHandle source,
                                      StateImageHandle destination) const noexcept {
        if (!valid(source) || !valid(destination)) { return false; }
        const Object& source_object      = objects_[source.index_];
        const Object& destination_object = objects_[destination.index_];
        return source != destination && source_object.role == StateImageRole::CheckpointImmutable &&
               source_object.source_pins != 0 &&
               destination_object.role == StateImageRole::ActiveMutable &&
               destination_object.device_slot.has_value() && destination_object.destination_pinned;
    }

    [[nodiscard]] StateImageSelectors selectors(StateImageHandle source,
                                                StateImageHandle destination) const {
        const Object& source_object      = require(source);
        const Object& destination_object = require(destination);
        const bool inplace               = source == destination;
        if (!source_object.device_slot || !destination_object.device_slot ||
            (inplace && (source_object.role != StateImageRole::ActiveMutable ||
                         source_object.source_pins != 0 || source_object.destination_pinned)) ||
            (!inplace && (source_object.role != StateImageRole::CheckpointImmutable ||
                          source_object.source_pins == 0 ||
                          destination_object.role != StateImageRole::ActiveMutable ||
                          !destination_object.destination_pinned))) {
            throw std::logic_error("StateImage execution binding is invalid");
        }
        return {.source      = *source_object.device_slot,
                .destination = *destination_object.device_slot};
    }

    [[nodiscard]] std::optional<StateImageTransfer>
    reserve_device_to_host(StateImageHandle source) {
        Object& object = require(source);
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.device_slot || object.host_slot || has_pending_replica(object) ||
            object.source_pins == std::numeric_limits<std::uint32_t>::max()) {
            return std::nullopt;
        }
        std::optional<text_arch::HostStateSlotHandle> target = host_->allocate();
        if (!target) { return std::nullopt; }
        const std::uint64_t transfer = next_transfer();
        object.pending_host_slot     = *target;
        object.transfer_id           = transfer;
        object.destination_pinned    = true;
        ++object.source_pins;
        return StateImageTransfer(*this, transfer, StateTransferDirection::DeviceToHost, source,
                                  source);
    }

    void enqueue_device_to_host(const StateImageTransfer& transfer, cudaStream_t stream = nullptr) {
        validate_transfer(transfer);
        Object& object = require(transfer.source_);
        if (transfer.direction_ != StateTransferDirection::DeviceToHost || host_ == nullptr ||
            !object.device_slot || !object.pending_host_slot) {
            throw std::logic_error("StateImage Device-to-Host transfer is not enqueueable");
        }
        device_->copy_to_host(*object.device_slot, host_->writable_view(*object.pending_host_slot),
                              stream);
    }

    [[nodiscard]] std::optional<StateImageTransfer>
    begin_device_to_host(StateImageHandle source, cudaStream_t stream = nullptr) {
        std::optional<StateImageTransfer> transfer = reserve_device_to_host(source);
        if (!transfer) { return std::nullopt; }
        try {
            enqueue_device_to_host(*transfer, stream);
        } catch (...) {
            abort_transfer(std::move(*transfer));
            throw;
        }
        return transfer;
    }

    [[nodiscard]] std::optional<StateImageTransfer>
    begin_host_to_device(StateImageHandle source, cudaStream_t stream = nullptr) {
        Object& object = require(source);
        if (host_ == nullptr || object.role != StateImageRole::CheckpointImmutable ||
            !object.host_slot || object.device_slot || has_pending_replica(object) ||
            object.source_pins == std::numeric_limits<std::uint32_t>::max()) {
            return std::nullopt;
        }
        const std::optional<std::int32_t> target = take_device_slot();
        if (!target) { return std::nullopt; }
        const std::uint64_t transfer = next_transfer();
        object.pending_device_slot   = *target;
        object.transfer_id           = transfer;
        object.destination_pinned    = true;
        ++object.source_pins;
        try {
            device_->copy_from_host(host_->view(*object.host_slot), *target, stream);
        } catch (...) {
            --object.source_pins;
            object.destination_pinned = false;
            object.transfer_id        = 0;
            object.pending_device_slot.reset();
            return_device_slot(*target);
            throw;
        }
        return StateImageTransfer(*this, transfer, StateTransferDirection::HostToDevice, source,
                                  source);
    }

    [[nodiscard]] std::optional<StateImageTransfer> begin_host_fork(StateImageHandle source,
                                                                    StateImageHandle destination,
                                                                    cudaStream_t stream = nullptr) {
        Object& source_object      = require(source);
        Object& destination_object = require(destination);
        if (host_ == nullptr || source == destination ||
            source_object.role != StateImageRole::CheckpointImmutable || !source_object.host_slot ||
            source_object.source_pins == std::numeric_limits<std::uint32_t>::max() ||
            destination_object.role != StateImageRole::ReservedDestination ||
            destination_object.device_slot || destination_object.host_slot ||
            has_pending_replica(destination_object) || destination_object.source_pins != 0 ||
            destination_object.destination_pinned) {
            return std::nullopt;
        }
        const std::optional<std::int32_t> target = take_device_slot();
        if (!target) { return std::nullopt; }
        const std::uint64_t transfer           = next_transfer();
        destination_object.pending_device_slot = *target;
        destination_object.transfer_id         = transfer;
        destination_object.destination_pinned  = true;
        destination_object.role                = StateImageRole::ActiveMutable;
        destination_object.content_epoch       = source_object.content_epoch;
        ++source_object.source_pins;
        try {
            device_->copy_from_host(host_->view(*source_object.host_slot), *target, stream);
        } catch (...) {
            --source_object.source_pins;
            destination_object.pending_device_slot.reset();
            destination_object.transfer_id        = 0;
            destination_object.destination_pinned = false;
            destination_object.role               = StateImageRole::ReservedDestination;
            destination_object.content_epoch      = 0;
            return_device_slot(*target);
            throw;
        }
        return StateImageTransfer(*this, transfer, StateTransferDirection::HostToFork, source,
                                  destination);
    }

    void publish_transfer(StateImageTransfer&& transfer, bool keep_source_replica) {
        validate_transfer(transfer);
        const StateImageHandle source_handle = transfer.source_;
        Object& source                       = require(transfer.source_);
        Object& destination                  = require(transfer.destination_);
        switch (transfer.direction_) {
        case StateTransferDirection::DeviceToHost:
            if (host_ == nullptr || !source.pending_host_slot ||
                !host_->publish(*source.pending_host_slot)) {
                throw std::logic_error("StateImage Host destination publication failed");
            }
            source.host_slot = source.pending_host_slot;
            source.pending_host_slot.reset();
            if (!keep_source_replica) {
                return_device_slot(*source.device_slot);
                source.device_slot.reset();
            }
            --source.source_pins;
            source.destination_pinned = false;
            source.transfer_id        = 0;
            break;
        case StateTransferDirection::HostToDevice:
            source.device_slot = source.pending_device_slot;
            source.pending_device_slot.reset();
            if (!keep_source_replica) {
                if (host_ == nullptr || !host_->release(*source.host_slot)) {
                    throw std::logic_error("StateImage Host replica release failed at publication");
                }
                source.host_slot.reset();
            }
            --source.source_pins;
            source.destination_pinned = false;
            source.transfer_id        = 0;
            break;
        case StateTransferDirection::HostToFork:
            destination.device_slot = destination.pending_device_slot;
            destination.pending_device_slot.reset();
            --source.source_pins;
            destination.destination_pinned = false;
            destination.transfer_id        = 0;
            break;
        }
        consume(transfer);
        retire_released_owner(source_handle);
    }

    void abort_transfer(StateImageTransfer&& transfer) noexcept {
        if (!valid_transfer(transfer)) {
            consume(transfer);
            return;
        }
        const StateImageHandle source_handle = transfer.source_;
        Object& source                       = objects_[transfer.source_.index_];
        Object& destination                  = objects_[transfer.destination_.index_];
        if (source.source_pins != 0) { --source.source_pins; }
        if (transfer.direction_ == StateTransferDirection::DeviceToHost) {
            if (host_ != nullptr && source.pending_host_slot) {
                (void)host_->release(*source.pending_host_slot);
            }
            source.pending_host_slot.reset();
            source.destination_pinned = false;
            source.transfer_id        = 0;
        } else {
            if (destination.pending_device_slot) {
                return_device_slot(*destination.pending_device_slot);
            }
            destination.pending_device_slot.reset();
            destination.destination_pinned = false;
            destination.transfer_id        = 0;
            if (transfer.direction_ == StateTransferDirection::HostToFork) {
                destination.role          = StateImageRole::ReservedDestination;
                destination.content_epoch = 0;
            }
        }
        consume(transfer);
        retire_released_owner(source_handle);
    }

    [[nodiscard]] bool release(StateImageHandle handle) noexcept {
        if (!can_release(handle)) { return false; }
        Object& object = objects_[handle.index_];
        if (object.host_slot) {
            if (host_ == nullptr || !host_->release(*object.host_slot)) { return false; }
            object.host_slot.reset();
        }
        if (object.device_slot) {
            return_device_slot(*object.device_slot);
            object.device_slot.reset();
        }
        object.role          = StateImageRole::Free;
        object.content_epoch = 0;
        if (++object.generation == 0) { ++object.generation; }
        free_objects_[free_object_count_++] = handle.index_;
        return true;
    }

    [[nodiscard]] bool can_release(StateImageHandle handle) const noexcept {
        if (!valid(handle)) { return false; }
        const Object& object = objects_[handle.index_];
        return object.checkpoint_references == 0 && object.source_pins == 0 &&
               !object.destination_pinned && !has_pending_replica(object);
    }

    [[nodiscard]] bool
    can_release_after_checkpoint_references(StateImageHandle handle,
                                            std::uint32_t released_references) const {
        const Object& object = require(handle);
        if (released_references > object.checkpoint_references) { return false; }
        if (object.checkpoint_references != released_references) { return true; }
        if (object.source_pins != 0 || object.destination_pinned || has_pending_replica(object)) {
            return false;
        }
        if (object.host_slot) {
            if (host_ == nullptr) { return false; }
            (void)host_->view(*object.host_slot);
        }
        return true;
    }

private:
    struct Object {
        std::uint32_t generation    = 1;
        std::uint64_t content_epoch = 0;
        std::optional<std::int32_t> device_slot;
        std::optional<text_arch::HostStateSlotHandle> host_slot;
        std::optional<std::int32_t> pending_device_slot;
        std::optional<text_arch::HostStateSlotHandle> pending_host_slot;
        std::uint64_t transfer_id           = 0;
        std::uint32_t checkpoint_references = 0;
        std::uint32_t source_pins           = 0;
        bool destination_pinned             = false;
        bool release_pending                = false;
        StateImageRole role                 = StateImageRole::Free;
    };

    void retire_released_owner(StateImageHandle handle) noexcept {
        if (valid(handle) && objects_[handle.index_].release_pending && can_release(handle) &&
            !release(handle)) {
            std::terminate();
        }
    }

    [[nodiscard]] static bool has_pending_replica(const Object& object) noexcept {
        return object.pending_device_slot.has_value() || object.pending_host_slot.has_value() ||
               object.transfer_id != 0;
    }

    [[nodiscard]] std::optional<StateImageHandle> allocate(StateImageRole role,
                                                           bool with_device) noexcept {
        if (free_object_count_ == 0 || role == StateImageRole::Free ||
            (with_device && free_device_count_ == 0)) {
            return std::nullopt;
        }
        const std::uint32_t index = free_objects_[--free_object_count_];
        Object& object            = objects_[index];
        object                    = Object{.generation = object.generation, .role = role};
        if (with_device) { object.device_slot = take_lowest_device_slot(); }
        return StateImageHandle(this, index, object.generation);
    }

    // task-74: active-safe shrink releases only tail base slots without moving a live state.
    // Allocate new base-slot handles lowest-free-first so resident lanes naturally occupy the
    // low slots while unused tail slots stay free (LIFO allocation tended to hand out the tail
    // first, which made continuous 6-lane traffic look unshrinkable even though two slots were
    // logically unused). Existing handles are never renumbered or moved.
    [[nodiscard]] std::int32_t take_lowest_device_slot() noexcept {
        std::uint32_t best = 0;
        for (std::uint32_t index = 1; index < free_device_count_; ++index) {
            if (free_device_slots_[index] < free_device_slots_[best]) { best = index; }
        }
        const std::int32_t slot = free_device_slots_[best];
        free_device_slots_[best] = free_device_slots_[free_device_count_ - 1];
        --free_device_count_;
        return slot;
    }

    [[nodiscard]] std::optional<std::int32_t> take_device_slot() noexcept {
        if (free_device_count_ == 0) { return std::nullopt; }
        return take_lowest_device_slot();
    }

    void return_device_slot(std::int32_t slot) noexcept {
        free_device_slots_[free_device_count_++] = slot;
    }

    [[nodiscard]] std::uint64_t next_epoch() noexcept {
        if (++next_content_epoch_ == 0) { ++next_content_epoch_; }
        return next_content_epoch_;
    }

    [[nodiscard]] std::uint64_t next_transfer() noexcept {
        if (++next_transfer_id_ == 0) { ++next_transfer_id_; }
        return next_transfer_id_;
    }

    [[nodiscard]] Object& require(StateImageHandle handle) {
        if (!valid(handle)) { throw std::invalid_argument("StateImage handle is stale"); }
        return objects_[handle.index_];
    }

    [[nodiscard]] const Object& require(StateImageHandle handle) const {
        if (!valid(handle)) { throw std::invalid_argument("StateImage handle is stale"); }
        return objects_[handle.index_];
    }

    [[nodiscard]] bool valid_transfer(const StateImageTransfer& transfer) const noexcept {
        if (transfer.owner_ != this || transfer.id_ == 0 || !valid(transfer.source_) ||
            !valid(transfer.destination_)) {
            return false;
        }
        const Object& destination = objects_[transfer.destination_.index_];
        return destination.transfer_id == transfer.id_;
    }

    void validate_transfer(const StateImageTransfer& transfer) const {
        if (!valid_transfer(transfer)) {
            throw std::logic_error("StateImage transfer capability is stale");
        }
    }

    static void consume(StateImageTransfer& transfer) noexcept {
        transfer.owner_ = nullptr;
        transfer.id_    = 0;
    }

    text_arch::StateImageDevicePool* device_ = nullptr;
    text_arch::HostStatePool* host_          = nullptr;
    std::vector<Object> objects_;
    std::vector<std::uint32_t> free_objects_;
    std::vector<std::int32_t> free_device_slots_;
    std::uint32_t free_object_count_  = 0;
    std::uint32_t free_device_count_  = 0;
    std::uint32_t max_device_capacity_ = 0;
    std::uint64_t next_content_epoch_ = 0;
    std::uint64_t next_transfer_id_   = 0;
    // task-35: cumulative lifecycle counters (see StateReplicaCounts). Monotone; never reset by
    // allocation/release.
    std::uint64_t host_backed_device_replicas_dropped_    = 0;
    std::uint64_t device_only_checkpoint_records_dropped_ = 0;
};

inline StateImageTransfer::~StateImageTransfer() {
    if (owner_ != nullptr) { owner_->abort_transfer(std::move(*this)); }
}

struct ActiveStateBinding {
    StateImageHandle read;
    StateImageHandle write;
    bool fork_pending = false;
};

} // namespace ninfer::models::text_arch::detail
