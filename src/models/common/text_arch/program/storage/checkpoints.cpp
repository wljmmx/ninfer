#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/storage/checkpoint_accounting.h"
#include "models/common/text_arch/program/storage/checkpoint_backend_requirement.h"
#include "models/common/text_arch/program/storage/checkpoint_mapping_bounds.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::models::text_arch::detail {
namespace {

bool checkpoint_releasable(const ProgramImpl& program, CheckpointHandle handle) {
    if (!program.valid_checkpoint(handle) || program.checkpoints[handle.index].pins) {
        return false;
    }
    const auto& record      = program.checkpoint(handle);
    const bool last_history = record.kv.use_count() == 1;
    bool kv_releasable = !last_history ||
                         (program.text_kv_addresses->can_release(record.kv->text) &&
                          (!record.kv->backend ||
                           program.backend_kv_addresses->can_release(*record.kv->backend)));
    if (kv_releasable && last_history) {
        for (const auto pass_handle : record.kv->loop_passes) {
            if (!program.text_kv_addresses->valid(pass_handle) ||
                !program.text_kv_addresses->can_release(pass_handle)) {
                kv_releasable = false;
                break;
            }
        }
    }
    return kv_releasable &&
           program.state_store->can_release_checkpoint_owner(record.state);
}

bool state_evictable(const StateImageStore& states, StateImageHandle state) {
    return states.role(state) == StateImageRole::CheckpointImmutable &&
           states.can_release_after_checkpoint_references(state,
                                                          states.checkpoint_references(state));
}

bool page_evictable(const LogicalKVPageStore& pages, LogicalKVPageHandle page) {
    return pages.device_resident(page) && pages.active_address_references(page) == 0 &&
           pages.source_pins(page) == 0 && pages.can_pin_source(page);
}

} // namespace

KVHistory::~KVHistory() {
    if (!owner) { return; }
    // Steps 1-5: ending a history MARKS its addresses Retired; it never kills the process. The old
    // body called release_after_deactivate() and std::terminate() when that refused, which is the
    // ucrtbase 0xc0000409: one pinned page (a live Host extent, an in-flight transfer) made the
    // destructor abort. A refusal now means "not now" -- the address keeps no bindable owner and
    // the engine's per-pass reclaim_retired() returns the pages once the pin is gone.
    const auto end_address = [](auto& addresses, const auto& address) {
        if (!addresses.valid(address)) { return; }
        if (addresses.release_after_deactivate(address)) { return; }
        if (addresses.active(address)) {
            try {
                addresses.deactivate(address);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[kv] history end: deactivate refused (%s)\n", error.what());
                return;
            }
        }
        if (!addresses.retire(address)) {
            // Reported once: a history that ends with a surviving holder is a planning miss, not a
            // per-request event, and printing it every request would bury the line that matters.
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr, "[kv] history end: address still held, reclaim deferred\n");
            }
        }
    };
    if (backend) { end_address(*owner->backend_kv_addresses, *backend); }
    end_address(*owner->text_kv_addresses, text);
    // The recurrent-pass KV addresses live in the same history. Without this an aborted binding (or
    // any history that ends without release_sequence_kv) leaves their execution rows leased and the
    // next request binding fails with "Paged KV execution row is already bound".
    for (auto it = loop_passes.rbegin(); it != loop_passes.rend(); ++it) {
        end_address(*owner->text_kv_addresses, *it);
    }
    if (owner->host_kv_extents) { (void)owner->host_kv_extents->release_unreferenced(); }
}

void ProgramImpl::refresh_history_requirements(const std::shared_ptr<KVHistory>& history,
                                               bool trim_unused) {
    if (!history) { return; }
    std::uint32_t main = 0, backend = 0;
    const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
    for (const auto& slot : checkpoints) {
        if (!slot.value || slot.value->kv != history) { continue; }
        main    = std::max(main, slot.value->frontier);
        // MTP binds through frontier - 1 whatever the record stored: a record imported without
        // a backend keeps backend_frontier == 0 after its history gains one. Truncating the
        // backend address to that stale value left the next binding's activation frontier above
        // its committed frontier ("KV address space is not reservable for activation").
        backend = std::max(backend,
                           checkpoint_backend_requirement(mtp, slot.value->frontier,
                                                          slot.value->backend_frontier));
    }
    text_kv_addresses->set_checkpoint_requirement(history->text, main);
    if (trim_unused && main && !text_kv_addresses->active(history->text) &&
        main < text_kv_addresses->committed_frontier(history->text)) {
        text_kv_addresses->truncate_inactive_prefix(history->text, main);
    }
    for (const auto pass_handle : history->loop_passes) {
        if (!text_kv_addresses->valid(pass_handle)) { continue; }
        text_kv_addresses->set_checkpoint_requirement(pass_handle, main);
        if (trim_unused && main &&
            !text_kv_addresses->active(pass_handle) &&
            main < text_kv_addresses->committed_frontier(pass_handle)) {
            text_kv_addresses->truncate_inactive_prefix(pass_handle, main);
        }
    }
    if (history->backend) {
        // Never register more backend coverage than the address has committed. A history that
        // just gained its backend in this binding reports frontier - 1 while the address is
        // still at committed 0 (the prefill has not written it yet); registering 651 there threw
        // "KV checkpoint requirement exceeds committed frontier" for the first restored request.
        // The computed value is what a future reuse will ask for, so it is clamped — not
        // dropped — and once prefill/decode has committed the draft KV the next refresh keeps
        // frontier - 1 and the trim below stops cutting the address below it.
        const std::uint32_t committed =
            backend_kv_addresses->committed_frontier(*history->backend);
        const std::uint32_t requirement =
            clamp_checkpoint_backend_requirement(backend, committed);
        backend_kv_addresses->set_checkpoint_requirement(*history->backend, requirement);
        // `requirement == 0` means nothing is protected yet (or no surviving checkpoint declares
        // backend coverage) — not that the history's backend address holds nothing. Truncating
        // to 0 freed every backend page a retained checkpoint still needs (the text side has
        // always guarded `main &&`).
        if (trim_unused && requirement && !backend_kv_addresses->active(*history->backend) &&
            requirement < committed) {
            backend_kv_addresses->truncate_inactive_prefix(*history->backend, requirement);
        }
    }
    if (trim_unused && host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

bool ProgramImpl::valid_checkpoint(CheckpointHandle handle) const noexcept {
    return handle.owner == this && handle.index < checkpoints.size() &&
           checkpoints[handle.index].generation == handle.generation &&
           checkpoints[handle.index].value.has_value();
}

CheckpointState& ProgramImpl::checkpoint(CheckpointHandle handle) {
    if (!valid_checkpoint(handle)) { throw std::logic_error("checkpoint handle is stale"); }
    return *checkpoints[handle.index].value;
}

const CheckpointState& ProgramImpl::checkpoint(CheckpointHandle handle) const {
    if (!valid_checkpoint(handle)) { throw std::logic_error("checkpoint handle is stale"); }
    return *checkpoints[handle.index].value;
}

std::optional<CheckpointHandle> ProgramImpl::reserve_checkpoint() {
    for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
        auto& slot = checkpoints[i];
        if (!slot.value && !slot.reserved) {
            slot.reserved = true;
            slot.last_used = ++checkpoint_clock_;  // appendix FF: the recency the retention rule needs
            return CheckpointHandle{this, i, slot.generation};
        }
    }
    return std::nullopt;
}

// appendix FF (M3 3.2c): give up the least recent checkpoints, keeping `keep` of them. Their Host
// KV goes back through KVHistory's destructor, so this is the only lever that can free Host room while
// a live sequence still holds its demoted pages (those extents cannot be released at all).
std::uint32_t ProgramImpl::release_stale_checkpoints(std::uint32_t keep) noexcept {
    std::vector<std::pair<std::uint64_t, CheckpointHandle>> live;
    for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
        const CheckpointSlot& slot = checkpoints[i];
        if (!slot.value) { continue; }
        live.emplace_back(slot.last_used, CheckpointHandle{this, i, slot.generation});
    }
    if (live.size() <= keep) { return 0; }
    std::sort(live.begin(), live.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });  // newest first
    std::uint32_t released = 0;
    for (std::size_t index = keep; index < live.size(); ++index) {
        if (release_checkpoint(live[index].second)) { ++released; }
    }
    return released;
}

bool ProgramImpl::release_checkpoint(CheckpointHandle handle) noexcept {
    // Steps 1-5: dropping a checkpoint asks only whether the checkpoint itself can go. Whether its
    // KV address can be given back *right now* is no longer this function's question: the last
    // holder retires the address, and reclaim_retired() returns the pages when the pins are gone.
    // Keeping the strict "releasable now" predicate here is what made a pinned page refuse a drop,
    // and every caller of a refusal terminates -- the same crash through another door.
    if (!valid_checkpoint(handle) || checkpoints[handle.index].pins) { return false; }
    if (!state_store->can_release_checkpoint_owner(checkpoint(handle).state)) { return false; }
    auto& slot   = checkpoints[handle.index];
    auto& record = *slot.value;
    try {
        // Dropping the whole record precedes releasing any last physical replica.
        const auto state = record.state;
        const auto kv    = record.kv;
        slot.value.reset();
        slot.reserved = false;
        if (++slot.generation == 0) { ++slot.generation; }
        if (!state_store->release_checkpoint_owner(state)) { std::terminate(); }
        refresh_history_requirements(kv, true);
        if (std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr) {
            // After the slot is gone, use_count()==1 means this local handle is the last owner and the
            // destructor will run on the way out; anything higher names a live holder that keeps the
            // address (and its pages) allocated.
            static int printed = 0;
            if (printed < 12) {
                ++printed;
                std::fprintf(stderr,
                             "[kv-probe] released ckpt %u: history use_count=%ld text_pages=%u\n",
                             handle.index, static_cast<long>(kv.use_count()),
                             text_kv_addresses ? text_kv_addresses->page_count(kv->text) : 0U);
                std::fflush(stderr);
            }
        }
        // The address is not released here. `slot.value` is gone, so if this local `kv` is the last
        // holder its destructor retires the address on the way out; any other checkpoint, paused
        // snapshot or live sequence of the same history keeps it untouched.
        return true;
    } catch (...) { std::terminate(); }
}

// Checkpoints on the same KV history, `handle` first. A history's pages can only be given back when
// every checkpoint covering them is released together: one alone leaves the others' frontier in place,
// and the quote then reaches only the pages above it (measured on a restored 163k prefix: 1 of 2558).
std::vector<CheckpointHandle>
ProgramImpl::checkpoints_sharing_history(CheckpointHandle handle) const {
    std::vector<CheckpointHandle> out;
    if (!valid_checkpoint(handle)) { return out; }
    const auto history = checkpoint(handle).kv;
    if (!history) { return out; }
    out.push_back(handle);
    for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
        const auto& slot = checkpoints[index];
        if (!slot.value || slot.value->kv != history) { continue; }
        const CheckpointHandle other{this, index, slot.generation};
        if (other == handle) { continue; }
        out.push_back(other);
    }
    return out;
}

std::vector<CheckpointHandle>
ProgramImpl::checkpoints_sharing_pages(CheckpointHandle handle) const {
    std::vector<CheckpointHandle> out;
    if (!valid_checkpoint(handle)) { return out; }
    const auto& base = checkpoint(handle).kv;
    if (!base || !text_kv_pages || !text_kv_addresses) { return out; }
    if (!text_kv_addresses->valid(base->text) || text_kv_addresses->page_count(base->text) == 0) {
        return out;
    }
    const auto needle = text_kv_addresses->logical_page(base->text, 0);
    out.push_back(handle);
    for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
        const auto& slot = checkpoints[index];
        if (!slot.value || slot.value->kv == base) { continue; }  // same history: the other helper
        const auto& other = slot.value->kv;
        if (!other || !text_kv_addresses->valid(other->text) ||
            text_kv_addresses->page_count(other->text) == 0) {
            continue;
        }
        // A fork copies the directory verbatim, so comparing the first page identifies the run. Both
        // sides are already inactive by the time reclaim asks.
        if (text_kv_addresses->logical_page(other->text, 0) != needle) { continue; }
        out.push_back(CheckpointHandle{this, index, slot.generation});
    }
    return out;
}

void ProgramImpl::debug_checkpoint_table(const char* tag) const {
    for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
        const auto& slot = checkpoints[index];
        if (!slot.value) { continue; }
        const auto& record = *slot.value;
        const bool has_text = text_kv_addresses && text_kv_addresses->valid(record.kv->text);
        std::fprintf(stderr,
                     "[ckpt-table] %s slot=%u frontier=%u use=%ld pins=%u pages=%u active=%d "
                     "releasable=%d\n",
                     tag, index, record.frontier, static_cast<long>(record.kv.use_count()),
                     slot.pins, has_text ? text_kv_addresses->page_count(record.kv->text) : 0U,
                     has_text && text_kv_addresses->active(record.kv->text) ? 1 : 0,
                     has_text && text_kv_addresses->can_release(record.kv->text) ? 1 : 0);
    }
    std::fflush(stderr);
}

std::uint32_t ProgramImpl::retire_checkpoint_group(std::span<const CheckpointHandle> handles) {
    const auto before = physical_usage().occupied.main_kv_pages;
    for (const auto handle : handles) {
        if (valid_checkpoint(handle)) { (void)release_checkpoint(handle); }
    }
    // The released slots took their references with them; whatever address is now unreachable is
    // Retired (or gets retired here) and this pass hands its pages back.
    reclaim_retired();
    const auto after = physical_usage().occupied.main_kv_pages;
    return before > after ? before - after : 0U;
}

bool ProgramImpl::can_release_checkpoint(CheckpointHandle handle) const noexcept {
    const bool releasable = checkpoint_releasable(*this, handle);
    if (releasable || std::getenv("NINFER_KV_LIFECYCLE_PROBE") == nullptr ||
        !valid_checkpoint(handle)) {
        return releasable;
    }
    // Diagnostics only: the reclaim planner asks this repeatedly in one attempt, so each checkpoint
    // slot explains itself once. Everything printed here is read-only.
    static std::array<bool, 256> reported{};
    if (handle.index >= reported.size() || reported[handle.index]) { return releasable; }
    reported[handle.index] = true;
    const auto& record = checkpoint(handle);
    struct Half {
        bool valid = false;
        std::uint32_t pages = 0;
        int active = 0;
        int retired = 0;
        std::uint32_t no_reference = 0;   // references == 0
        std::uint32_t active_holds = 0;   // active_references >= references
        std::uint32_t source_pins = 0;    // pinned while this is the last reference
        std::uint32_t destination = 0;    // destination pinned
        bool releasable = false;
    };
    const auto inspect = [](const auto& addresses, const auto& pages,
                            const KVAddressSpaceHandle address) -> Half {
        Half out;
        if (!addresses || !pages || !addresses->valid(address)) { return out; }
        out.valid     = true;
        out.pages     = addresses->page_count(address);
        out.active    = addresses->active(address) ? 1 : 0;
        out.retired   = addresses->retired(address) ? 1 : 0;
        out.releasable = addresses->can_release(address);
        for (std::uint32_t index = 0; index < out.pages; ++index) {
            const std::uint32_t mask =
                pages->release_block_mask(addresses->logical_page(address, index));
            if (mask & 1u) { ++out.no_reference; }
            if (mask & 2u) { ++out.active_holds; }
            if (mask & 4u) { ++out.source_pins; }
            if (mask & 8u) { ++out.destination; }
        }
        return out;
    };
    const Half text    = inspect(text_kv_addresses, text_kv_pages, record.kv->text);
    const Half backend = record.kv->backend
                             ? inspect(backend_kv_addresses, backend_kv_pages, *record.kv->backend)
                             : Half{};
    const auto print = [](const char* name, const Half& half) {
        if (!half.valid) {
            std::fprintf(stderr, " %s{none}", name);
            return;
        }
        std::fprintf(stderr,
                     " %s{pages=%u active=%d retired=%d rel=%d zero_ref=%u active_hold=%u "
                     "src_pin=%u dest_pin=%u}",
                     name, half.pages, half.active, half.retired, half.releasable ? 1 : 0,
                     half.no_reference, half.active_holds, half.source_pins, half.destination);
    };
    std::fprintf(stderr, "[kv-probe] ckpt %u not releasable: pins=%d use_count=%ld state_ok=%d",
                 handle.index, checkpoints[handle.index].pins,
                 static_cast<long>(record.kv.use_count()),
                 state_store->can_release_checkpoint_owner(record.state) ? 1 : 0);
    print("text", text);
    print("backend", backend);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    return releasable;
}

bool ProgramImpl::kv_address_named(const KVAddressSpaceHandle& handle) const noexcept {
    if (!handle.valid()) { return false; }
    if (kv_address_named_by_sequence(handle)) { return true; }
    if (kv_address_named_by_checkpoint(handle)) { return true; }
    return kv_address_named_by_transaction(handle);
}

// The three accounts, separately: reclaim_retired()'s veto is "any of them names it", but when a
// freed address turns out to have been in use, the useful question is WHICH account missed it.
// Measured 2026-11-24: a lane was stepping over its own prompt when the address it held was freed,
// and the combined answer could not say whether the sequence list, the checkpoint table or a binding
// in flight was the one that should have withheld it.
bool ProgramImpl::kv_address_named_by_sequence(const KVAddressSpaceHandle& handle) const noexcept {
    if (!handle.valid()) { return false; }
    for (const auto& sequence : sequences) {
        if (!sequence.kv) { continue; }
        if (sequence.kv->text == handle) { return true; }
        if (sequence.kv->backend.has_value() && *sequence.kv->backend == handle) { return true; }
        for (const auto pass_handle : sequence.kv->loop_passes) {
            if (pass_handle == handle) { return true; }
        }
    }
    return false;
}

bool ProgramImpl::kv_address_named_by_checkpoint(const KVAddressSpaceHandle& handle) const noexcept {
    if (!handle.valid()) { return false; }
    for (const auto& slot : checkpoints) {
        if (!slot.value || !slot.value->kv) { continue; }
        if (slot.value->kv->text == handle) { return true; }
        if (slot.value->kv->backend.has_value() && *slot.value->kv->backend == handle) { return true; }
        for (const auto pass_handle : slot.value->kv->loop_passes) {
            if (pass_handle == handle) { return true; }
        }
    }
    return false;
}

bool ProgramImpl::kv_address_named_by_transaction(const KVAddressSpaceHandle& handle) const noexcept {
    if (!handle.valid() || !context_transaction_) { return false; }
    const auto& tx   = *context_transaction_;
    const auto names = [&handle](const std::shared_ptr<KVHistory>& history) {
        if (!history) { return false; }
        if (history->text == handle) { return true; }
        if (history->backend.has_value() && *history->backend == handle) { return true; }
        return std::find(history->loop_passes.begin(), history->loop_passes.end(), handle) !=
               history->loop_passes.end();
    };
    if (tx.reserved_kv) {
        if (tx.reserved_kv->text == handle) { return true; }
        if (tx.reserved_kv->backend && *tx.reserved_kv->backend == handle) { return true; }
        if (std::find(tx.reserved_kv->loop_passes.begin(), tx.reserved_kv->loop_passes.end(),
                      handle) != tx.reserved_kv->loop_passes.end()) {
            return true;
        }
    }
    if (tx.tier && tx.tier->text && *tx.tier->text == handle) { return true; }
    if (tx.tier && tx.tier->backend && *tx.tier->backend == handle) { return true; }
    // The binding's own two names: the history being bound and the one it came from.
    return names(tx.binding_history) || names(tx.source_history);
}

void ProgramImpl::reclaim_retired() noexcept {
    // docs/design-kv-address-lifecycle.md step 3: the two KV halves retire independently, and each
    // reclaim is an all-or-nothing walk over its own Retired slots - but only over slots nothing
    // names any more. "Retire" is a mark; "reclaim" is the only step that invalidates handles, so it
    // is the one that must ask whether anyone still holds the name.
    const bool probe = std::getenv("NINFER_KV_LIFECYCLE_PROBE") != nullptr;
    const auto keep  = [this, probe](const KVAddressSpaceHandle& handle) {
        const bool seq  = kv_address_named_by_sequence(handle);
        const bool ckpt = kv_address_named_by_checkpoint(handle);
        const bool tx   = kv_address_named_by_transaction(handle);
        if (probe && !seq && !ckpt && !tx) {
            // About to free: name the slot so a later stale-handle failure can be matched to it.
            static int printed = 0;
            if (printed < 24) {
                ++printed;
                std::fprintf(stderr,
                             "[reclaim] free slot=%u gen=%u named(seq=%d ckpt=%d tx=%d)\n",
                             handle.index(), handle.generation(), seq ? 1 : 0, ckpt ? 1 : 0,
                             tx ? 1 : 0);
                std::fflush(stderr);
            }
        }
        return !(seq || ckpt || tx);
    };
    if (text_kv_addresses) { (void)text_kv_addresses->reclaim_retired(keep); }
    if (backend_kv_addresses) { (void)backend_kv_addresses->reclaim_retired(keep); }
}

ResumeStateImpl::~ResumeStateImpl() {
    if (snapshot && owner && !owner->release_checkpoint(*snapshot)) { std::terminate(); }
}

bool ProgramImpl::revoke_snapshot(ResumeState& paused) noexcept {
    if (!paused.impl_ || !paused.impl_->snapshot) { return false; }
    if (!release_checkpoint(*paused.impl_->snapshot)) { return false; }
    paused.impl_->snapshot.reset();
    return true;
}

PhysicalUsageSnapshot ProgramImpl::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    if (state_store) {
        out.occupied.state_slots = state_store->device_occupied();
        out.capacity.state_slots = state_store->device_capacity();
    }
    if (text_kv_pages) {
        const auto& pool           = text_kv_pages->physical_pool();
        out.occupied.main_kv_pages = pool.allocated_pages() + pool.reserved_pages();
        out.capacity.main_kv_pages = pool.capacity_pages();
    }
    if (backend_kv_pages) {
        const auto& pool              = backend_kv_pages->physical_pool();
        out.occupied.backend_kv_pages = pool.allocated_pages() + pool.reserved_pages();
        out.capacity.backend_kv_pages = pool.capacity_pages();
    }
    out.host_state_slots = state_store ? state_store->host_occupied() : 0;
    out.host_kv_bytes    = host_kv_arena ? host_kv_arena->occupied_bytes() : 0;
    if (host_context_arena) {
        out.occupied.host_bytes      = host_context_arena->occupied_bytes();
        out.capacity.host_bytes      = host_context_arena->capacity_bytes();
        out.host_reserved_bytes      = host_context_arena->reserved_bytes();
        out.host_peak_occupied_bytes = host_context_arena->peak_occupied_bytes();
    }
    return out;
}

std::uint32_t ProgramImpl::resize_kv_capacity(std::uint32_t target_pages) {
    if (!text_kv_pages || !text_kv_addresses) { return 0; }
    if (context_transaction_ || pending_transaction_) {
        throw std::logic_error("KV capacity cannot change during a context transaction");
    }
    for (const auto& sequence : sequences) {
        if (sequence.kv) {
            throw std::logic_error("KV capacity cannot change while a sequence holds an address");
        }
    }
    DeviceKVPagePool& pool = text_kv_pages->physical_pool();
    const std::uint32_t current = pool.capacity_pages();
    if (target_pages == 0) {
        throw std::invalid_argument("KV capacity target must be positive");
    }
    if (target_pages > current) {
        // Grow back towards the construction edge. The physical backing was never returned, so
        // this is the exact inverse of the shrink - bounded by what the layout was built for and
        // by what the execution tables can address.
        const std::uint32_t target =
            std::min(target_pages, pool.construction_capacity_pages());
        const std::uint32_t after = pool.grow_capacity(target);
        // The per-address page bound follows the pool edge it was shrunk away from. grow_page_
        // capacity() caps at the execution table's width and refuses anything wider, which is the
        // one way this could disagree with the geometry.
        text_kv_addresses->grow_page_capacity(after);
        if (const char* debug = std::getenv("NINFER_KV_DEBUG"); debug != nullptr && *debug) {
            std::fprintf(stderr,
                         "[kv-pool] grow %u -> %u page(s) (target %u, construction %u, "
                         "allocated %u reserved %u)\n",
                         current, after, target_pages, pool.construction_capacity_pages(),
                         pool.allocated_pages(), pool.reserved_pages());
            std::fflush(stderr);
        }
        return after;
    }
    if (target_pages == current) { return current; }
    // Validate the address-space half before the pool changes: a retained checkpoint whose
    // directory reaches above the new edge is an owner, and truncating the pool under it would turn
    // that checkpoint into an address with missing pages.
    const std::uint32_t address_target =
        std::min(target_pages, text_kv_addresses->page_capacity());
    if (!text_kv_addresses->can_shrink_page_capacity(address_target)) {
        throw std::logic_error(
            "KV capacity shrink refused: a retained checkpoint owns pages above the target");
    }
    const std::uint32_t after = pool.shrink_capacity(target_pages);
    text_kv_addresses->shrink_page_capacity(address_target);
    if (const char* debug = std::getenv("NINFER_KV_DEBUG"); debug != nullptr && *debug) {
        std::fprintf(stderr,
                     "[kv-pool] shrink %u -> %u page(s) (address edge %u, allocated %u reserved "
                     "%u, free %u)\n",
                     current, after, address_target, pool.allocated_pages(), pool.reserved_pages(),
                     pool.available_pages());
        std::fflush(stderr);
    }
    return after;
}

PrefixShortlistKey ProgramImpl::checkpoint_key(CheckpointHandle handle,
                                               std::uint32_t frontier) const {
    const auto& record = checkpoint(handle);
    if (!frontier || frontier > record.frontier) {
        throw std::logic_error("checkpoint key is outside coverage");
    }
    return {record.identity->digests.at(frontier), frontier, record.key.identity_tag,
            record.key.loop_key};
}

runtime::ContextResourceUsage
ProgramImpl::checkpoint_footprint(std::span<const CheckpointHandle> handles) const {
    runtime::ContextResourceUsage usage;
    std::vector<std::uint8_t> states(state_store->capacity());
    std::vector<std::uint8_t> main(text_kv_pages->capacity());
    std::vector<std::uint8_t> backend(backend_kv_pages ? backend_kv_pages->capacity() : 0);

    struct Coverage {
        std::uint32_t main    = 0;
        std::uint32_t backend = 0;
    };

    std::unordered_map<const KVHistory*, Coverage> histories;
    const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
    const auto count = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                           KVAddressSpaceHandle address, std::uint32_t frontier,
                           std::vector<std::uint8_t>& seen, std::uint32_t& device_pages) {
        // task-60: an imported (LMCache) record's history gains a backend address on its first
        // binding; that address is only reserved at commit and its pages are materialized at
        // the first prefill step, so before that step the implied coverage (frontier - 1) names
        // pages the address has not mapped. A page that is not mapped has no replica to count,
        // and logical_page() past the mapping would throw out_of_range.
        const std::uint32_t count =
            bounded_page_count(kv_pages_for_frontier(frontier), addresses.mapped_pages(address));
        for (std::uint32_t index = 0; index < count; ++index) {
            const auto page = addresses.logical_page(address, index);
            auto& visited   = seen[pages.descriptor_index(page)];
            if (visited) { continue; }
            visited = 1;
            device_pages += pages.device_resident(page) ? 1U : 0U;
            // task-35: a spilled page reports host_resident() through its spill marker but holds
            // no Host arena bytes; do not count it as releasable RAM.
            usage.host_bytes +=
                host_arena_page_bytes(pages.host_resident(page), pages.spilled(page),
                                      &pages == text_kv_pages.get() ? text_host_kv_page_stride
                                                                    : backend_host_kv_page_stride);
        }
    };
    for (const auto handle : handles) {
        const auto& record = checkpoint(handle);
        auto& visited      = states[state_store->descriptor_index(record.state)];
        if (!visited) {
            visited = 1;
            usage.state_slots += state_store->device_resident(record.state) ? 1U : 0U;
            if (state_store->host_resident(record.state)) {
                usage.host_bytes += state_images->host_layout().image_bytes;
            }
        }
        auto& coverage   = histories[record.kv.get()];
        coverage.main    = std::max(coverage.main, record.frontier);
        // task-44: implied backend coverage, not the raw stored backend_frontier (an imported
        // record keeps 0 after its history gains a backend; see checkpoint_backend_coverage).
        coverage.backend = std::max(
            coverage.backend,
            checkpoint_backend_coverage(mtp, record.frontier, record.backend_frontier));
    }
    for (const auto& [history, coverage] : histories) {
        count(*text_kv_addresses, *text_kv_pages, history->text, coverage.main, main,
              usage.main_kv_pages);
        if (history->backend) {
            count(*backend_kv_addresses, *backend_kv_pages, *history->backend, coverage.backend,
                  backend, usage.backend_kv_pages);
        }
    }
    return usage;
}

CheckpointMetadata ProgramImpl::checkpoint_metadata(CheckpointHandle handle) const {
    const auto& record = checkpoint(handle);
    return {.frontier = record.frontier,
            .role     = record.role,
            .leased =
                checkpoints[handle.index].pins != 0 || state_store->source_pins(record.state) != 0};
}

CheckpointSummary ProgramImpl::checkpoint_summary(CheckpointHandle handle) const {
    const auto& record = checkpoint(handle);
    const bool mtp     = speculative_backend == SpeculativeBackend::Mtp;
    CheckpointSummary out{.key = record.key, .frontier = record.frontier, .role = record.role};
    const bool unpinned   = checkpoints[handle.index].pins == 0;
    out.leased            = checkpoint_metadata(handle).leased;
    const bool releasable = checkpoint_releasable(*this, handle);
    if (unpinned && state_evictable(*state_store, record.state)) {
        out.evictable_resources.state_slots = state_store->device_resident(record.state) ? 1U : 0U;
    }
    if (releasable && state_store->host_resident(record.state) &&
        state_evictable(*state_store, record.state)) {
        out.evictable_resources.host_bytes += state_images->host_layout().image_bytes;
    }
    const auto scan = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                          KVAddressSpaceHandle address, std::uint32_t frontier,
                          std::uint32_t& evictable, std::uint32_t& spilled_pages) {
        const std::size_t stride = &pages == text_kv_pages.get() ? text_host_kv_page_stride
                                                                 : backend_host_kv_page_stride;
        // task-60: see checkpoint_footprint(); bound the walk by the address's mapped pages.
        const std::uint32_t count =
            bounded_page_count(kv_pages_for_frontier(frontier), addresses.mapped_pages(address));
        for (std::uint32_t index = 0; index < count; ++index) {
            const auto page = addresses.logical_page(address, index);
            if (unpinned && page_evictable(pages, page)) { ++evictable; }
            const bool spilled = pages.spilled(page);
            if (spilled) {
                // task-35: spilled bytes live in the SSD file, not in the Host arena. Report
                // them in their own fields and keep them out of evictable host_bytes.
                ++spilled_pages;
                out.spilled_kv_bytes += stride;
            }
            if (releasable && pages.source_pins(page) == 0) {
                out.evictable_resources.host_bytes +=
                    host_arena_page_bytes(pages.host_resident(page), spilled, stride);
            }
        }
    };
    scan(*text_kv_addresses, *text_kv_pages, record.kv->text, record.frontier,
         out.evictable_resources.main_kv_pages, out.spilled_main_kv_pages);
    if (record.kv->backend) {
        // task-44: the backend prefix this record really covers (imported stale 0 -> frontier - 1).
        scan(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend,
             checkpoint_backend_coverage(mtp, record.frontier, record.backend_frontier),
             out.evictable_resources.backend_kv_pages, out.spilled_backend_kv_pages);
    }
    return out;
}

runtime::ContextResourceUsage ProgramImpl::snapshot_resources(const ResumeState& paused) const {
    if (!paused.impl_ || paused.impl_->owner != this || !paused.impl_->snapshot ||
        !valid_checkpoint(*paused.impl_->snapshot)) {
        return {};
    }
    return checkpoint_summary(*paused.impl_->snapshot).evictable_resources;
}

std::size_t ProgramImpl::host_bytes_released(std::span<const CheckpointHandle> handles) const {
    const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
    struct StateReferences {
        StateImageHandle state;
        std::uint32_t references = 0;
    };

    struct PageReferences {
        LogicalKVPageHandle page;
        std::uint32_t references = 0;
    };

    std::unordered_set<std::uint32_t> records;
    std::unordered_map<const KVHistory*, std::uint32_t> histories;
    std::unordered_map<std::uint32_t, StateReferences> states;
    std::unordered_map<std::uint32_t, PageReferences> main, backend;
    const auto collect = [](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                            KVAddressSpaceHandle address, std::uint32_t retained_frontier,
                            auto& references) {
        for (std::uint32_t i = kv_pages_for_frontier(retained_frontier);
             i < addresses.mapped_pages(address); ++i) {
            const auto page = addresses.logical_page(address, i);
            auto& entry     = references[pages.descriptor_index(page)];
            entry.page      = page;
            ++entry.references;
        }
    };
    for (const auto handle : handles) {
        if (!checkpoint_releasable(*this, handle)) { return 0; }
        if (!records.insert(handle.index).second) { continue; }
        const auto& record = checkpoint(handle);
        auto& state        = states[state_store->descriptor_index(record.state)];
        state.state        = record.state;
        ++state.references;
        ++histories[record.kv.get()];
    }
    for (const auto& [history, selected] : histories) {
        std::uint32_t owners = 0, retained_main = 0, retained_backend = 0;
        long references = 0;
        for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
            const auto& slot = checkpoints[index];
            if (!slot.value || slot.value->kv.get() != history) { continue; }
            ++owners;
            references = slot.value->kv.use_count();
            if (!records.contains(index)) {
                retained_main    = std::max(retained_main, slot.value->frontier);
                // task-44: a surviving imported record retains frontier - 1 backend coverage, not
                // the raw stored 0; otherwise a release over-credits pages it still needs.
                retained_backend = std::max(
                    retained_backend,
                    checkpoint_backend_coverage(mtp, slot.value->frontier,
                                                slot.value->backend_frontier));
            }
        }
        // Active sequences and in-flight history holders keep their directories independently
        // of optional points. Otherwise deletion also trims the unneeded inactive suffix.
        if (references != owners) { continue; }
        collect(*text_kv_addresses, *text_kv_pages, history->text, retained_main, main);
        if (history->backend) {
            collect(*backend_kv_addresses, *backend_kv_pages, *history->backend, retained_backend,
                    backend);
        }
    }
    std::size_t bytes = 0;
    for (const auto& [index, entry] : states) {
        if (entry.references > state_store->checkpoint_references(entry.state)) { return 0; }
        if (entry.references == state_store->checkpoint_references(entry.state) &&
            state_store->can_release_after_checkpoint_references(entry.state, entry.references) &&
            state_store->host_resident(entry.state)) {
            bytes += state_images->host_layout().image_bytes;
        }
    }
    const auto count = [&](const LogicalKVPageStore& pages, const auto& references) {
        for (const auto& [index, entry] : references) {
            if (entry.references != pages.address_references(entry.page)) { continue; }
            // A nonlast reference may retire during a copy; the complete set cannot release
            // its last source until that copy has finished.
            if (pages.source_pins(entry.page) || pages.active_address_references(entry.page)) {
                return false;
            }
            // task-35: a spilled page has its Host replica marker but no arena extent, so
            // releasing the checkpoint returns no Host arena bytes for it.
            bytes += host_arena_page_bytes(
                pages.host_resident(entry.page), pages.spilled(entry.page),
                &pages == text_kv_pages.get() ? text_host_kv_page_stride
                                              : backend_host_kv_page_stride);
        }
        return true;
    };
    if (!count(*text_kv_pages, main) || (backend_kv_pages && !count(*backend_kv_pages, backend))) {
        return 0;
    }
    return bytes;
}

std::optional<std::size_t> ProgramImpl::pause_host_bytes(SequenceHandle handle) const {
    if (context_transaction_ || pending_transaction_ || !valid_sequence(handle) ||
        !host_context_arena) {
        return std::nullopt;
    }
    const auto lane      = ContractAccess::lane(handle).value;
    const auto& control  = requests[lane];
    const auto& sequence = sequences[lane];
    if ((control.lifecycle != Lifecycle::Active && control.lifecycle != Lifecycle::Prefilling) ||
        !sequence.kv || !state_store->valid(sequence.state.read)) {
        return std::nullopt;
    }
    const auto frontier = control.lifecycle == Lifecycle::Prefilling ? control.prefill->cursor
                                                                     : sequence.execution_frontier;
    if (!frontier) { return std::nullopt; }
    if (control.base->vision_control_plan) {
        for (const auto& item : control.base->vision_control_plan->items) {
            if (item.token_begin < frontier && frontier < item.token_end) { return std::nullopt; }
        }
    }
    std::size_t bytes = state_store->host_resident(sequence.state.read)
                            ? 0
                            : state_images->host_layout().image_bytes;
    const auto count  = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                           KVAddressSpaceHandle address, std::uint32_t target) {
        const auto mapped   = addresses.mapped_pages(address);
        const auto required = kv_pages_for_frontier(target);
        const auto stride   = (&pages == text_kv_pages.get() ? text_host_kv_page_stride
                                                              : backend_host_kv_page_stride);
        for (std::uint32_t i = 0; i < std::min<std::uint32_t>(mapped, required); ++i) {
            const auto page = addresses.logical_page(address, i);
            // Deactivation removes this request's active reference. Other resident readers
            // keep their Device replica, so those pages need no new Host allocation.
            if (!pages.host_resident(page) && pages.active_address_references(page) <= 1) {
                bytes += stride;
            }
        }
        // Masked-draft normalization can append accepted features before snapshot capture.
        if (required > mapped) { bytes += static_cast<std::size_t>(required - mapped) * stride; }
    };
    count(*text_kv_addresses, *text_kv_pages, sequence.kv->text, sequence.text_kv_valid);
    if (sequence.kv->backend) {
        const auto backend = is_masked_draft_backend(speculative_backend)
                                 ? std::max(sequence.execution_frontier, backend_kv_valid(sequence))
                                 : backend_kv_valid(sequence);
        count(*backend_kv_addresses, *backend_kv_pages, *sequence.kv->backend, backend);
    }
    return bytes;
}

std::size_t ProgramImpl::release_redundant_host(std::span<const CheckpointHandle> excluded,
                                                std::optional<SequenceHandle> pending_backup) {
    if (!host_context_arena) { return 0; }
    std::unordered_set<std::uint32_t> states, main, backend;
    const auto collect = [](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                            KVAddressSpaceHandle address, auto& seen) {
        for (std::uint32_t i = 0; i < addresses.mapped_pages(address); ++i) {
            seen.insert(pages.descriptor_index(addresses.logical_page(address, i)));
        }
    };
    const auto protect = [&](const CheckpointState& record) {
        states.insert(state_store->descriptor_index(record.state));
        collect(*text_kv_addresses, *text_kv_pages, record.kv->text, main);
        if (record.kv->backend) {
            collect(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend, backend);
        }
    };
    if (pending_backup && valid_sequence(*pending_backup)) {
        const auto& sequence = sequences[ContractAccess::lane(*pending_backup).value];
        states.insert(state_store->descriptor_index(sequence.state.read));
        if (sequence.kv) {
            collect(*text_kv_addresses, *text_kv_pages, sequence.kv->text, main);
            if (sequence.kv->backend) {
                collect(*backend_kv_addresses, *backend_kv_pages, *sequence.kv->backend, backend);
            }
        }
    }
    for (const auto handle : excluded) {
        if (valid_checkpoint(handle)) { protect(checkpoint(handle)); }
    }
    for (const auto& slot : checkpoints) {
        if (slot.value && slot.pins) { protect(*slot.value); }
    }
    std::vector<HostKVPageReplicaRelease> releases;
    const auto select = [&](LogicalKVPageStore& pages, const KVAddressSpaceStore& addresses,
                            KVAddressSpaceHandle address, auto& seen) {
        for (std::uint32_t i = 0; i < addresses.mapped_pages(address); ++i) {
            const auto page = addresses.logical_page(address, i);
            if (seen.insert(pages.descriptor_index(page)).second && pages.device_resident(page) &&
                host_kv_extents && host_kv_extents->can_release_page_replica(pages, page)) {
                releases.push_back({&pages, page});
            }
        }
    };
    const auto before = host_context_arena->occupied_bytes();
    for (const auto& slot : checkpoints) {
        if (!slot.value) { continue; }
        const auto& record = *slot.value;
        if (states.insert(state_store->descriptor_index(record.state)).second) {
            (void)state_store->drop_host_replica(record.state);
        }
        select(*text_kv_pages, *text_kv_addresses, record.kv->text, main);
        if (record.kv->backend) {
            select(*backend_kv_pages, *backend_kv_addresses, *record.kv->backend, backend);
        }
    }
    if (!releases.empty() && !host_kv_extents->release_page_replicas(releases)) {
        throw std::logic_error("redundant Host replicas changed during release");
    }
    return before - host_context_arena->occupied_bytes();
}

} // namespace ninfer::models::text_arch::detail
