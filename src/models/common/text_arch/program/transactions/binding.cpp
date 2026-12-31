#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/text_arch/program/context_work.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace ninfer::models::text_arch::detail {

namespace {

// Loop adapter (opt-in, T>=2): a fresh request owns one base state image slot; its recurrent passes
// read/write the extra slots appended after the base range (base + pass * base_slots), which the
// state store does not own or allocate. A cold request therefore has to clear those extra slots
// itself, or pass p would start from whatever an earlier request on this base slot left behind
// (the observed same-process T=2 hash drift).
void loop_reset_extra_pass_state(StateImageStore& store, text_arch::StateImageDevicePool& images,
                                 StateImageHandle state, cudaStream_t stream) {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || adapter.num_passes < 2) { return; }
    const auto passes = static_cast<std::uint64_t>(adapter.num_passes);
    const auto total_slots = static_cast<std::uint64_t>(images.slot_count());
    if (total_slots == 0 || total_slots % passes != 0) {
        throw std::logic_error("loop: state image slots are not divisible by the pass count");
    }
    const auto base_slots = total_slots / passes;
    const auto base = static_cast<std::uint64_t>(store.physical_slot(state));
    if (base >= base_slots) {
        throw std::logic_error("loop: state image slot is outside the base range");
    }
    if (std::getenv("NINFER_LOOP_STATE_TRACE") != nullptr) {
        std::fprintf(stderr,
                     "[loop-state] fresh reset base=%llu base_slots=%llu passes=%llu -> zero %llu..%llu\n",
                     static_cast<unsigned long long>(base),
                     static_cast<unsigned long long>(base_slots),
                     static_cast<unsigned long long>(passes),
                     static_cast<unsigned long long>(base + base_slots),
                     static_cast<unsigned long long>(base_slots * passes - 1));
        std::fflush(stderr);
    }
    for (std::uint64_t pass = 1; pass < passes; ++pass) {
        images.zero_slot(static_cast<std::int32_t>(base + pass * base_slots), stream);
    }
}

} // namespace

void ProgramImpl::restore_local_loop_state(ContextTransaction& tx, std::int32_t base_slot,
                                           cudaStream_t stream) {
    if (decoder == nullptr) { return; }
    std::shared_ptr<const LocalLoopStateSidecar> sidecar;
    if (tx.tier) {
        sidecar = tx.tier->loop_state;
    } else if (tx.source) {
        sidecar = checkpoint(*tx.source).local_loop_state;
    }
    if (!sidecar || sidecar->passes.empty()) { return; }
    const std::size_t passes = 1U + sidecar->passes.size();
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || static_cast<std::size_t>(adapter.active_passes) != passes) {
        throw std::logic_error("checkpoint loop StateImage pass count does not match the adapter");
    }
    const std::size_t total_slots = static_cast<std::size_t>(state_images->slot_count());
    const std::size_t layout_passes = static_cast<std::size_t>(adapter.num_passes);
    if (total_slots == 0 || layout_passes == 0 || total_slots % layout_passes != 0) {
        throw std::logic_error("loop: state image slots are not divisible by the pass count");
    }
    const std::size_t base_slots = total_slots / layout_passes;
    if (base_slot < 0 || static_cast<std::size_t>(base_slot) >= base_slots) {
        throw std::logic_error("loop: destination state image slot is outside the base range");
    }
    if (sidecar->qsa_tails.size() != sidecar->passes.size()) {
        throw std::logic_error("checkpoint loop StateImage sidecar is malformed");
    }
    const auto& layout = state_images->host_layout();
    const std::size_t qsa_bytes = decoder->text_kv.qsa_tail_slot_bytes();
    for (std::size_t pass = 1; pass < passes; ++pass) {
        const std::int32_t slot =
            static_cast<std::int32_t>(static_cast<std::size_t>(base_slot) + pass * base_slots);
        const auto& bytes = sidecar->passes[pass - 1U];
        if (bytes.size() != layout.image_bytes) {
            throw std::logic_error("checkpoint loop StateImage sidecar size mismatch");
        }
        state_images->copy_from_host(
            text_arch::HostStateImageConstView{bytes.data(), &layout}, slot, stream);
        const auto& tail = sidecar->qsa_tails[pass - 1U];
        if (!tail.empty()) {
            if (tail.size() != qsa_bytes) {
                throw std::logic_error("checkpoint loop QSA tail sidecar size mismatch");
            }
            decoder->text_kv.copy_qsa_tail_slot_from(slot, tail.data(), stream);
        }
        if (std::getenv("NINFER_LOOP_STATE_HASH") != nullptr) {
            const auto hash_bytes = [](const std::vector<std::byte>& data) {
                std::uint64_t hash = 1469598103934665603ULL;
                for (const auto byte : data) {
                    hash ^= static_cast<unsigned char>(byte);
                    hash *= 1099511628211ULL;
                }
                return hash;
            };
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                throw std::runtime_error("loop StateImage hash readback sync failed");
            }
            std::vector<std::byte> readback(layout.image_bytes);
            state_images->copy_to_host(
                slot, text_arch::HostStateImageView{readback.data(), &layout}, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                throw std::runtime_error("loop StateImage hash readback failed");
            }
            std::fprintf(stderr,
                         "[loop-tail] extra state hash sidecar=%016llx readback=%016llx slot=%d\n",
                         static_cast<unsigned long long>(hash_bytes(bytes)),
                         static_cast<unsigned long long>(hash_bytes(readback)), int(slot));
            std::fflush(stderr);
        }
    }
    if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
        std::fprintf(stderr,
                     "[loop-tail] restore extra loop state lane=%u base_slot=%d base_slots=%zu "
                     "passes=%zu qsa_bytes=%zu\n",
                     unsigned(tx.lane), int(base_slot), base_slots, passes, qsa_bytes);
        std::fflush(stderr);
    }
}

void ProgramImpl::initialize_captures(std::uint32_t lane, std::uint32_t from,
                                      std::uint32_t through) {
    auto& request = requests[lane];
    request.capture_groups.clear();
    request.next_capture    = 0;
    request.capture_pending = false;
    for (const auto& group : request.base->capture_groups) {
        if (group.frontier > from && group.frontier <= through) {
            request.capture_groups.push_back(group);
        }
    }
}

void ProgramImpl::initialize_prefill(std::uint32_t lane, std::uint32_t base) {
    auto& request    = requests[lane];
    const auto& plan = *request.base;
    auto& staged     = request.prefill.emplace();
    staged.prompt    = *plan.prompt;
    staged.base = staged.cursor = base;
    staged.prompt_tokens        = plan.summary.prompt_tokens;
    staged.prepare_mtp          = speculative_backend == SpeculativeBackend::Mtp;
    staged.initial_mtp_extent   = initial_mtp_extent(plan);
    staged.reuse                = base ? PrefixReusePath::Checkpoint : PrefixReusePath::Root;
    staged.mtp_bridge           = !staged.prepare_mtp || !base   ? MtpBridgeMode::None
                                  : base == staged.prompt_tokens ? MtpBridgeMode::AfterExactHit
                                                                 : MtpBridgeMode::BeforeSuffix;
    initialize_captures(lane, base, plan.summary.prompt_tokens);
    if (plan.vision_control_plan) {
        auto& vision        = staged.vision_plan.emplace();
        vision.control_plan = plan.vision_control_plan;
        vision.control      = std::make_shared<VisionControl>(
            build_vision_control(staged.prompt, *vision.control_plan, 0));
        for (std::uint32_t i = 0; i < vision.control_plan->items.size(); ++i) {
            const auto& item = vision.control_plan->items[i];
            if (item.token_end <= base) { continue; }
            const auto begin =
                staged.prepare_mtp && item.token_begin ? item.token_begin - 1U : item.token_begin;
            vision.uses.push_back({begin, item.token_end, i, i});
            vision.max_merged_count = std::max(vision.max_merged_count, item.merged_count);
        }
        if (!vision.uses.empty()) {
            staged.vision = std::make_unique<execution::VisionPrefillSession>(
                device, parameters,
                DeviceSpan{workspace_storage.base(), workspace_storage.capacity()},
                *workspace_plan.vision, staged.prompt, vision, vision_handoff,
                vision_handoff_peak_bytes);
        }
    }
}

BindingReservation ProgramImpl::start_binding(const RequestBasePlan& base, runtime::LaneId lane_id,
                                              const SourceCandidate& candidate, ResumeState* resume,
                                              ExecutionUnitKind resume_kind,
                                              std::uint32_t resume_tokens) {
    const auto lane = lane_id.value;
    if (context_transaction_ || lane >= max_concurrency ||
        requests[lane].lifecycle != Lifecycle::Empty || !base.impl_) {
        throw std::logic_error("binding requires a free lane and context transaction slot");
    }
    const bool own_snapshot = resume && resume->has_snapshot();
    const auto source       = own_snapshot ? resume->impl_->snapshot : candidate.checkpoint;
    if (source &&
        (!valid_checkpoint(*source) ||
         (!own_snapshot && (!checkpoint_matches(*source, base) ||
                            (resume && checkpoint(*source).frontier > resume->frontier()))))) {
        return {.source_valid = false};
    }
    // A four-stream residual model stores its continuation frame as [count*hidden] in the state
    // image, while the zero-suffix reuse path samples that tail as if it were the head's
    // `hidden`-wide sample. With a loop adapter (T>=2) the two widths differ (4*2048 vs 2048), and
    // an exact-frontier checkpoint (e.g. a repeated max_tokens=1 request) dies in sample_from_hidden
    // and poisons the worker. Decline the exact-frontier source here so admission falls back to
    // the next candidate or an ordinary prefill; single-stream models keep zero-suffix reuse.
    if (!own_snapshot && !resume && source &&
        checkpoint(*source).frontier == base.summary().prompt_tokens && state_images != nullptr &&
        state_images->host_layout().spec.hidden !=
            execution::dimension(parameters.model.config().text.hidden_size)) {
        return {.source_valid = false};
    }
    // port (sm_89): Q54. With no in-process source and no resumable state, the prompt may still be in
    // the third tier. The import enters HERE and not as a checkpoint candidate: the caller never sees
    // it, the resource manager never counts it, and nothing about it has to look like a record to be
    // bound -- which is exactly what the record-shaped version could not manage.
    //
    // A refusal is not a miss, and the difference is printed for the same reason the cache restore
    // prints it: "the tier had it and the import declined" must not read as "nothing to reuse".
    std::optional<TierSource> tier;
    if (!source && !resume) {
        std::string why;
        tier = tier_open(base, &why);
        if (tier) {
            std::fprintf(stderr, "[kvt] open frontier=%u for %u token(s)\n", tier->frontier,
                         base.summary().prompt_tokens);
            std::fflush(stderr);
        } else if (!why.empty()) {
            std::fprintf(stderr, "[kvt] declined: %s\n", why.c_str());
            std::fflush(stderr);
        }
    }
    // Until a transaction owns the import, this is the only thing that gives it back. TierSource has
    // no destructor on purpose -- two paths hand it on, and a destructor would release what a
    // committed transaction already owns -- so every early return below has to do it, once.
    struct TierGuard {
        ProgramImpl* self;
        std::optional<TierSource>* held;
        ~TierGuard() {
            if (self != nullptr && held != nullptr && *held) { self->discard_tier_source(**held); }
        }
    } tier_guard{this, &tier};

    ContextTransaction transaction;
    transaction.kind               = ContextOperationKind::Bind;
    transaction.lane               = lane;
    transaction.epoch              = lane_epochs[lane];
    transaction.base               = base.impl_;
    transaction.resume             = resume;
    transaction.source             = source;
    transaction.reuse_frontier     = source   ? checkpoint(*source).frontier
                                     : tier   ? tier->frontier
                                              : 0;
    transaction.backend_frontier   = source   ? checkpoint(*source).backend_frontier
                                     : tier   ? tier->backend_frontier
                                              : 0;
    transaction.source_tail_hidden = source && checkpoint(*source).tail_hidden_valid;
    // Root at frontier zero already covers a request paused before its first chunk, and a snapshot
    // restore covers the rest: in both cases the reuse frontier equals the saved one, so there is no
    // missing committed history and Replay must not be entered. Only a shorter reuse frontier does.
    transaction.resume_without_replay = resume && transaction.reuse_frontier == resume->frontier();
    transaction.retired_points.reserve(candidate.retired_points.size() + 1);
    const auto select_source = [&](const SourceCandidate& actual) {
        transaction.take_private   = candidate.take_private;
        transaction.carried_points = actual.private_points;
        // Keep semantic carry intent in the query, so space released by retirement can
        // still preserve the selected input point. An actual Move consumes that point.
        if (actual.move_state) { std::erase(transaction.carried_points, *source); }
        transaction.consume_source =
            actual.consume_source &&
            std::find(transaction.carried_points.begin(), transaction.carried_points.end(),
                      *source) == transaction.carried_points.end();
        transaction.borrow_state = actual.move_state;
        transaction.split_state  = actual.split_state;
        transaction.backup_state = actual.backup_state;
        transaction.borrow_text  = actual.move_history;
        transaction.borrow_backend =
            actual.move_history && checkpoint(*source).kv->backend.has_value();
    };
    if (!own_snapshot && source) {
        const auto actual = inspect_source(base, source, candidate.consume_source,
                                           candidate.private_points, candidate.retired_points);
        if (!actual) { return {.source_valid = false}; }
        select_source(*actual);
    } else if (own_snapshot) {
        transaction.consume_source = true;
        transaction.take_private   = candidate.take_private;
        for (const auto point : candidate.private_points) {
            if (valid_checkpoint(point) &&
                checkpoint(point).frontier <= checkpoint(*source).frontier) {
                transaction.carried_points.push_back(point);
            }
        }
        transaction.borrow_state =
            checkpoints[source->index].pins == 0 &&
            state_store->checkpoint_references(checkpoint(*source).state) == 1 &&
            state_store->source_pins(checkpoint(*source).state) == 0;
        transaction.split_state = !transaction.borrow_state &&
                                  state_store->device_resident(checkpoint(*source).state) &&
                                  state_store->host_resident(checkpoint(*source).state) &&
                                  state_store->source_pins(checkpoint(*source).state) == 0 &&
                                  state_store->device_occupied() == state_store->device_capacity();
        const auto& record = checkpoint(*source);
        const auto movable = [&](const KVAddressSpaceStore& addresses,
                                 const LogicalKVPageStore& pages, KVAddressSpaceHandle address,
                                 std::uint32_t frontier) {
            if (addresses.active(address) ||
                !addresses.can_destructive_truncate_inactive(address, frontier, true)) {
                return false;
            }
            if (frontier % kPagedKVPageSize) {
                const auto tail =
                    addresses.logical_page(address, kv_pages_for_frontier(frontier) - 1U);
                return pages.address_references(tail) == 1 && pages.source_pins(tail) == 0;
            }
            return true;
        };
        transaction.borrow_text =
            movable(*text_kv_addresses, *text_kv_pages, record.kv->text, record.frontier) &&
            (!record.kv->backend || movable(*backend_kv_addresses, *backend_kv_pages,
                                            *record.kv->backend, record.backend_frontier));
        transaction.borrow_backend = transaction.borrow_text && record.kv->backend.has_value();
    }
    // MTP's draft KV is a second address space that also has to cover the reused prefix, and
    // `reuse_frontier - 1` is what an in-process capture carries: its export includes the backend
    // half. A record that arrived as bytes (a checkpoint-cache restore) carries the main KV and the
    // state image only, so `record.kv->backend` is empty and this claim would describe coverage the
    // request has no pages for. It has to be gated on the source actually having a backend history,
    // otherwise the first decode step asks `ensure_mapped_to_tokens` for the whole prefix on an
    // address holding nothing and the round dies with "KV coverage exceeds reserved unit growth".
    const bool source_has_backend = source && checkpoint(*source).kv->backend.has_value();
    if (!own_snapshot && speculative_backend == SpeculativeBackend::Mtp &&
        transaction.reuse_frontier && source_has_backend) {
        transaction.backend_frontier = transaction.reuse_frontier - 1U;
    }
    auto& request = requests[lane];
    UnitDemand first;
    if (!resume) {
        first = prefill_unit(base.summary().prompt_tokens, transaction.reuse_frontier,
                             initial_mtp_extent(*base.impl_));
    } else if (!transaction.resume_without_replay) {
        first                  = {.kind = ExecutionUnitKind::Replay,
                                  .main_frontier =
                                      std::min(transaction.reuse_frontier + prefill_chunk, resume->frontier())};
        first.backend_frontier = backend_kv_cache() ? first.main_frontier : 0;
    } else {
        first =
            next_unit(resume->impl_->sequence, resume->impl_->control, resume_kind, resume_tokens);
    }
    transaction.first_unit         = first;
    transaction.reservation_demand = first;
    if (resume) {
        const auto& resumed_sequence = resume->impl_->sequence;
        auto coverage =
            next_unit(resumed_sequence, resume->impl_->control, resume_kind, resume_tokens);
        coverage.main_frontier = std::max(coverage.main_frontier, resume->frontier());
        if (backend_kv_cache()) {
            coverage.backend_frontier = std::max(coverage.backend_frontier, resume->frontier());
        }
        transaction.recovery           = RecoveryPermit{.coverage      = coverage,
                                                        .frontier      = resume->frontier(),
                                                        .ledger_tokens = resumed_sequence.ledger.size()};
        transaction.reservation_demand = coverage;
    }
    const auto& coverage      = transaction.reservation_demand;
    const auto& loop_adapter_now = ninfer::loop::loop_adapter();
    const std::size_t loop_extra_count =
        loop_adapter_now.loaded() && loop_adapter_now.active_passes >= 2 &&
                !ninfer::loop::loop_adapter_bypass()
            ? static_cast<std::size_t>(loop_adapter_now.active_passes - 1)
            : 0U;
    const auto main_prefix    = kv_pages_for_frontier(transaction.reuse_frontier);
    const auto backend_prefix = kv_pages_for_frontier(transaction.backend_frontier);
    const auto main_growth    = kv_pages_for_frontier(coverage.main_frontier) > main_prefix
                                    ? kv_pages_for_frontier(coverage.main_frontier) - main_prefix
                                    : 0U;
    const auto backend_growth =
        kv_pages_for_frontier(coverage.backend_frontier) > backend_prefix
            ? kv_pages_for_frontier(coverage.backend_frontier) - backend_prefix
            : 0U;
    const auto collect = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                             KVAddressSpaceHandle address, std::uint32_t count,
                             runtime::ContextResourceClass resource) {
        KVTransfer transfer;
        transfer.pages    = &pages;
        transfer.resource = resource;
        transfer.restore  = true;
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto page = addresses.logical_page(address, i);
            if (!pages.device_resident(page)) { transfer.logical.push_back(page); }
        }
        return transfer;
    };
    std::uint32_t main_missing = 0, backend_missing = 0;
    if (source) {
        const auto& record = checkpoint(*source);
        auto main    = collect(*text_kv_addresses, *text_kv_pages, record.kv->text, main_prefix,
                               runtime::ContextResourceClass::MainKV);
        main_missing = main.logical.size();
        transaction.kv_transfers.push_back(std::move(main));
        if (record.kv->backend) {
            auto backend    = collect(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend,
                                      backend_prefix, runtime::ContextResourceClass::BackendKV);
            backend_missing = backend.logical.size();
            transaction.kv_transfers.push_back(std::move(backend));
        }
        // Loop: the pass>=1 KV runs are part of the checkpoint history (A). A prefix restored from
        // a record without them would silently resume pass0 only, so such a record is not reusable.
        if (loop_extra_count > 0) {
            if (record.kv->loop_passes.size() < loop_extra_count) {
                return {.source_valid = false};
            }
            for (std::size_t pass = 0; pass < loop_extra_count; ++pass) {
                auto extra = collect(*text_kv_addresses, *text_kv_pages,
                                     record.kv->loop_passes[pass], main_prefix,
                                     runtime::ContextResourceClass::MainKV);
                main_missing += static_cast<std::uint32_t>(extra.logical.size());
                transaction.kv_transfers.push_back(std::move(extra));
            }
        }
    }
    const auto main_tail =
        source && !transaction.borrow_text && transaction.reuse_frontier % kPagedKVPageSize ? 1U
                                                                                            : 0U;
    const auto backend_tail =
        source && !transaction.borrow_backend && transaction.backend_frontier % kPagedKVPageSize
            ? 1U
            : 0U;
    const auto usage = physical_usage();
    runtime::ContextResourceUsage shortage;
    // A tier source brings its own state image, and it is Host-only until the promotion below: what
    // the account has to cover is a Device slot for it, not a fresh destination.
    const bool needs_state_slot =
        tier ? !state_store->device_resident(*tier->state)
             : (!transaction.borrow_state && !transaction.split_state) ||
                   (transaction.borrow_state &&
                    !state_store->device_resident(checkpoint(*source).state));
    shortage.state_slots =
        needs_state_slot && usage.occupied.state_slots == usage.capacity.state_slots ? 1U : 0U;
    const auto difference = [](std::uint32_t required, std::uint32_t available) {
        return required > available ? required - available : 0U;
    };
    // Every active pass owns a full KV address with the same prefix/growth/residency shape as
    // pass 0 (they were forked/borrowed from the checkpoint's pass address). Account all of them.
    const std::uint64_t loop_mult = 1ULL + loop_extra_count;
    const auto main_need = static_cast<std::uint64_t>(main_missing + main_growth + main_tail) * loop_mult;
    shortage.main_kv_pages = difference(static_cast<std::uint32_t>(
                                            std::min<std::uint64_t>(main_need, UINT32_MAX)),
                                        text_kv_pages->physical_pool().available_pages());
    if (backend_kv_pages) {
        shortage.backend_kv_pages = difference(backend_missing + backend_growth + backend_tail,
                                               backend_kv_pages->physical_pool().available_pages());
    }
    if (!candidate.retired_points.empty() &&
        (shortage.state_slots || shortage.main_kv_pages || shortage.backend_kv_pages)) {
        const auto credit = checkpoint_release_resources(candidate.retired_points, shortage);
        if (!credit) { return {.source_valid = false}; }
        shortage.state_slots      = difference(shortage.state_slots, credit->state_slots);
        shortage.main_kv_pages    = difference(shortage.main_kv_pages, credit->main_kv_pages);
        shortage.backend_kv_pages = difference(shortage.backend_kv_pages, credit->backend_kv_pages);
    }
    if (shortage.state_slots || shortage.main_kv_pages || shortage.backend_kv_pages) {
        const bool capacity_possible =
            static_cast<std::uint64_t>(main_prefix + main_growth + main_tail) * loop_mult <=
                usage.capacity.main_kv_pages &&
            (!backend_kv_pages ||
             backend_prefix + backend_growth + backend_tail <= usage.capacity.backend_kv_pages);
        if (tier) {
            // The import is about to be given back and the request will be re-bound after a reclaim,
            // so this costs a second disk read and a second Device copy. Said out loud because the
            // numbers are the only way to tell which pool refused it.
            std::fprintf(stderr,
                         "[kvt] import discarded: shortage state=%u main=%u backend=%u "
                         "(occupied state=%u/%u, pages %u free)\n",
                         shortage.state_slots, shortage.main_kv_pages, shortage.backend_kv_pages,
                         usage.occupied.state_slots, usage.capacity.state_slots,
                         text_kv_pages->physical_pool().available_pages());
            std::fflush(stderr);
        }
        return {.capacity_possible = capacity_possible, .shortage = shortage};
    }
    // No ordinary capacity failure follows this point. Prepare allocating request metadata
    // before the retirement/ownership handoff; failed attempts above have no side effects.
    BindingReservation result{.reserved       = true,
                              .retired_points = candidate.retired_points,
                              .consumed_source =
                                  transaction.consume_source ? source : std::nullopt,
                              .reused_tokens = tier ? transaction.reuse_frontier : 0U};
    request.base      = base.impl_;
    request.lifecycle = Lifecycle::Prefilling;
    try {
        initialize_prefill(lane, transaction.reuse_frontier);
    } catch (...) {
        // initialize_prefill can stop in its first-image vision constructor (task-60 upload-space
        // guard throws before allocating). The transaction has not opened yet; roll the lane back
        // to Empty so the caller can fail only this request instead of leaving a half-bound lane.
        request.prefill.reset();
        request.capture_groups.clear();
        request.next_capture    = 0;
        request.capture_pending = false;
        request.base.reset();
        request.lifecycle = Lifecycle::Empty;
        throw;
    }
    sequences[lane].lane = lane;
    for (const auto point : candidate.retired_points) {
        if (!release_checkpoint(point)) {
            throw std::logic_error("binding retirement changed after capacity check");
        }
        transaction.retired_points.push_back(point);
    }
    if (source && !own_snapshot && transaction.borrow_state && !candidate.retired_points.empty() &&
        std::find(candidate.private_points.begin(), candidate.private_points.end(), *source) !=
            candidate.private_points.end()) {
        // Retirement may create a contiguous Host destination. Preserve the input image
        // when that now permits a backup/split instead of consuming it for its Device slot.
        const auto actual =
            inspect_source(base, source, candidate.consume_source, candidate.private_points);
        if (!actual) { throw std::logic_error("accepted binding lost its selected source"); }
        select_source(*actual);
        result.consumed_source = transaction.consume_source ? source : std::nullopt;
    }
    transaction.source_history = source ? checkpoint(*source).kv : nullptr;
    if (tier) {
        // The transaction is the owner from here. The optional is cleared by hand: moving an optional
        // leaves the source engaged, and a guard that then "gave back" a moved-from source would
        // release the very handles the transaction is about to bind.
        transaction.tier = std::move(tier);
        tier.reset();
    }
    note_transaction_open(ContextOperationKind::Bind);
    context_transaction_.emplace(std::move(transaction));
    auto& tx = *context_transaction_;
    if (source) { ++checkpoints[source->index].pins; }
    try {
        tx.carried_pins.reserve(tx.carried_points.size());
        tx.carried_clones.reserve(tx.carried_points.size());
        for (const auto point : tx.carried_points) {
            if (point != source) {
                ++checkpoints[point.index].pins;
                tx.carried_pins.push_back(point);
            }
            if (!tx.take_private) {
                const auto clone = reserve_checkpoint();
                if (!clone) { continue; }
                tx.carried_clones.emplace_back(point, *clone);
            }
        }
        tx.main_growth = text_kv_pages->physical_pool().reserve(main_growth + main_tail);
        if (backend_kv_pages) {
            tx.backend_growth =
                backend_kv_pages->physical_pool().reserve(backend_growth + backend_tail);
        }
        for (auto& transfer : tx.kv_transfers) {
            transfer.device_reservation =
                transfer.pages->physical_pool().reserve(transfer.logical.size());
            for (const auto page : transfer.logical) {
                transfer.physical.push_back(
                    transfer.pages->reserve_device_replica(page, *transfer.device_reservation));
            }
        }
        // Three ways an address arrives: owned by a checkpoint this request is taking over, handed
        // over by the third tier, or brand new for a cold prefix.
        auto main = tx.borrow_text ? std::optional(checkpoint(*source).kv->text)
                    : tx.tier      ? std::optional(*tx.tier->text)
                                   : text_kv_addresses->create_inactive();
        if (!main) { throw std::logic_error("binding exhausted bounded KV descriptors"); }
        tx.reserved_kv = SequenceKVBundle{.text = *main};
        if (tx.tier) {
            // Exactly one owner from here on: reserved_kv. The tier source is a carrier, not a
            // holder (its destructor releases nothing), so the handle has to live in one place or
            // abort and commit could both give it back.
            tx.tier->text.reset();
        }
        if (backend_kv_addresses) {
            auto backend = tx.borrow_backend ? checkpoint(*source).kv->backend
                                             : backend_kv_addresses->create_inactive();
            if (!backend) { throw std::logic_error("binding exhausted backend descriptors"); }
            tx.reserved_kv->backend = *backend;
        }
        if (loop_extra_count > 0) {
            if (tx.tier) {
                // Imported pass>=1 KV runs arrive in the same order as KVHistory::loop_passes.
                // Ownership moves from TierSource to reserved_kv here; discard_tier_source must
                // only see what was not consumed.
                if (tx.tier->loop_passes.size() != loop_extra_count) {
                    throw std::logic_error(
                        "loop: T>=2 third-tier source has an incomplete per-pass KV payload");
                }
                tx.reserved_kv->loop_passes = tx.tier->loop_passes;
                tx.tier->loop_passes.clear();
            }
            else if (tx.borrow_text) {
                const auto& source_passes = checkpoint(*source).kv->loop_passes;
                if (source_passes.size() < loop_extra_count) {
                    throw std::logic_error(
                        "loop: prefix checkpoint carries no per-pass KV (cannot resume T>=2)");
                }
                tx.reserved_kv->loop_passes.assign(
                    source_passes.begin(),
                    source_passes.begin() + static_cast<std::ptrdiff_t>(loop_extra_count));
            } else {
                for (std::size_t pass = 0; pass < loop_extra_count; ++pass) {
                    auto extra = text_kv_addresses->create_inactive();
                    if (!extra) {
                        throw std::logic_error("binding exhausted bounded KV descriptors");
                    }
                    tx.reserved_kv->loop_passes.push_back(*extra);
                }
            }
        }
        if (tx.borrow_text) {
            tx.binding_history = checkpoint(*source).kv;
            // A restored (imported) checkpoint carries text KV only - the backend half is not in the
            // cache - so this history has no backend address while the binding just allocated one
            // above. Leaving it unattached lost that address and gave the lane a history with no
            // draft storage, which the MTP view then dereferenced as an empty handle: production
            // 2026-11-24, right after "[lmcache] restore ... [ckpt] adopt ... [kvt] import refs:
            // addr_refs=1", the worker died in advance_prefill and every later request answered 503.
            // The prefill is about to rebuild this KV anyway; it needs somewhere to write it.
            if (tx.reserved_kv->backend && !tx.binding_history->backend) {
                tx.binding_history->backend = tx.reserved_kv->backend;
            }
        } else {
            tx.binding_history          = std::make_shared<KVHistory>();
            tx.binding_history->text    = tx.reserved_kv->text;
            tx.binding_history->backend = tx.reserved_kv->backend;
            tx.binding_history->loop_passes = tx.reserved_kv->loop_passes;
        }
        const bool host_state = source   ? !state_store->device_resident(checkpoint(*source).state)
                                : tx.tier ? !state_store->device_resident(*tx.tier->state)
                                          : false;
        if (std::getenv("NINFER_LOOP_PROBE") != nullptr && source) {
            std::fprintf(stderr,
                         "[loop-tail] source lane=%u ckpt=%u frontier=%u loop_key=%llu use=%ld "
                         "state_slot=%d state_device=%d state_host=%d borrow_text=%d borrow_state=%d "
                         "split_state=%d host_state=%d qsa_bytes=%zu\n",
                         unsigned(tx.lane),
                         unsigned(source->index), checkpoint(*source).frontier,
                         static_cast<unsigned long long>(checkpoint(*source).key.loop_key),
                         static_cast<long>(checkpoint(*source).kv.use_count()),
                         tx.borrow_text ? 1 : 0,
                         state_store->device_resident(checkpoint(*source).state)
                             ? state_store->physical_slot(checkpoint(*source).state) : -1,
                         state_store->device_resident(checkpoint(*source).state) ? 1 : 0,
                         state_store->host_resident(checkpoint(*source).state) ? 1 : 0,
                         tx.borrow_state ? 1 : 0, tx.split_state ? 1 : 0, host_state ? 1 : 0,
                         checkpoint(*source).qsa_tail.size());
            std::fflush(stderr);
            if (std::getenv("NINFER_LOOP_STATE_HASH") != nullptr &&
                state_store->device_resident(checkpoint(*source).state) && state_images) {
                const auto& layout = state_images->host_layout();
                std::vector<std::byte> bytes(layout.image_bytes);
                state_images->copy_to_host(
                    state_store->physical_slot(checkpoint(*source).state),
                    text_arch::HostStateImageView{bytes.data(), &layout},
                    device.transfer_stream);
                if (cudaStreamSynchronize(device.transfer_stream) == cudaSuccess) {
                    std::uint64_t state_hash = 1469598103934665603ULL;
                    for (const auto byte : bytes) {
                        state_hash ^= static_cast<unsigned char>(byte);
                        state_hash *= 1099511628211ULL;
                    }
                    std::fprintf(stderr, "[loop-tail] source state hash=%016llx slot=%d\n",
                                 static_cast<unsigned long long>(state_hash),
                                 state_store->physical_slot(checkpoint(*source).state));
                    std::fflush(stderr);
                }
            }
            if (host_kv_extents) {
                const auto& history = checkpoint(*source).kv;
                const std::uint32_t pages = kv_pages_for_frontier(
                    std::min(checkpoint(*source).frontier, tx.reuse_frontier));
                std::uint64_t kv_hash = 1469598103934665603ULL;
                std::uint32_t host_pages = 0, device_pages = 0, spilled_pages = 0;
                for (std::uint32_t i = 0; i < pages; ++i) {
                    const auto page = text_kv_addresses->logical_page(history->text, i);
                    if (text_kv_pages->host_resident(page)) {
                        ++host_pages;
                        const auto view = host_kv_extents->page_view(*text_kv_pages, page);
                        if (view) {
                            for (std::size_t b = 0; b < text_host_kv_page_stride; ++b) {
                                kv_hash ^= static_cast<unsigned char>(view->data()[b]);
                                kv_hash *= 1099511628211ULL;
                            }
                        }
                    } else if (text_kv_pages->device_resident(page)) {
                        ++device_pages;
                    } else if (text_kv_pages->spilled(page)) {
                        ++spilled_pages;
                    }
                }
                std::fprintf(stderr,
                             "[loop-tail] kv pages=%u host=%u device=%u spilled=%u hash=%016llx\n",
                             pages, host_pages, device_pages, spilled_pages,
                             static_cast<unsigned long long>(kv_hash));
                if (device_pages != 0 && std::getenv("NINFER_LOOP_KV_HASH") != nullptr) {
                    std::vector<LogicalKVPageHandle> logicals;
                    std::vector<DeviceKVPageHandle> devices;
                    logicals.reserve(device_pages);
                    devices.reserve(device_pages);
                    for (std::uint32_t i = 0; i < pages; ++i) {
                        const auto page = text_kv_addresses->logical_page(history->text, i);
                        if (text_kv_pages->device_resident(page)) {
                            logicals.push_back(page);
                            devices.push_back(text_kv_pages->physical(page));
                        }
                    }
                    auto reservation = host_kv_extents->prepare(*text_kv_pages, logicals);
                    if (reservation) {
                        const auto view = host_kv_extents->writable_view(*reservation);
                        (void)text_kv_pages->physical_pool().copy_to_host(
                            std::span<const DeviceKVPageHandle>(devices), view,
                            device.transfer_stream);
                        if (cudaStreamSynchronize(device.transfer_stream) == cudaSuccess) {
                            std::uint64_t dev_hash = 1469598103934665603ULL;
                            const std::size_t bytes =
                                static_cast<std::size_t>(devices.size()) * text_host_kv_page_stride;
                            for (std::size_t b = 0; b < bytes; ++b) {
                                dev_hash ^= static_cast<unsigned char>(view.data()[b]);
                                dev_hash *= 1099511628211ULL;
                            }
                            std::fprintf(stderr,
                                         "[loop-tail] kv device hash=%016llx bytes=%zu\n",
                                         static_cast<unsigned long long>(dev_hash), bytes);
                            std::fflush(stderr);
                        }
                        host_kv_extents->abort(*reservation);
                    }
                }
                std::fflush(stderr);
            }
        }
        // Qwen4Exp's n-gram history is not part of a StateImage: the nine normalized columns and
        // the two-token hash tail live in the Program's PLE pool, keyed by lane. Local checkpoints
        // carry a PLE slot snapshot, and a third-tier source carries the optional PleState span
        // (tier_open only admits it under NINFER_TIER_PLE with a valid snapshot). Import it into
        // the destination lane before any forward runs; a missing snapshot is still refused.
        std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple_snapshot;
        if (ple != nullptr && ple->present() &&
            (source.has_value() || tx.borrow_state || tx.tier)) {
            if (source.has_value()) { ple_snapshot = checkpoint(*source).ple; }
            else if (tx.tier) { ple_snapshot = tx.tier->ple; }
            if (!ple_snapshot) {
                throw std::invalid_argument(
                    "text: PLE cannot resume this restored context; the checkpoint carries no PLE "
                    "n-gram history snapshot");
            }
            ple->stage().import_slot(static_cast<std::int32_t>(lane), *ple_snapshot,
                                     device.execution_view());
            if (std::getenv("NINFER_TIER_PLE_PROBE") != nullptr) {
                // Read the lane's PLE slot back after the import: the only way to tell "the
                // snapshot was imported" from "binding skipped the import and the model reused a
                // stale slot". Diagnostic only; synchronises the transfer stream.
                const auto readback = ple->stage().export_slot(static_cast<std::int32_t>(lane),
                                                               device.execution_view());
                const bool equal = readback.history == ple_snapshot->history &&
                                   readback.tail == ple_snapshot->tail &&
                                   readback.started == ple_snapshot->started &&
                                   readback.valid == ple_snapshot->valid;
                std::fprintf(stderr,
                             "[tier-ple] import lane=%u from_tier=%d bytes=%zu tail=%d,%d "
                             "started=%d valid=%d readback_equal=%d\n",
                             lane, tx.tier ? 1 : 0, ple_snapshot->history.size(),
                             ple_snapshot->tail[0], ple_snapshot->tail[1],
                             ple_snapshot->started ? 1 : 0, ple_snapshot->valid ? 1 : 0,
                             equal ? 1 : 0);
                std::fflush(stderr);
            }
        }
        tx.reserved_state     = tx.borrow_state ? std::optional(checkpoint(*source).state)
                                // The import's own image is the destination. It is already published
                                // as a Host replica and promoting it is the whole restore; reserving
                                // a fresh slot here would copy a whole state image to say the same
                                // thing and then release the original.
                                : tx.tier     ? tx.tier->state
                                : (host_state || tx.split_state)
                                    ? state_store->reserve_logical_destination()
                                    : state_store->reserve_destination();
        if (!tx.reserved_state) { throw std::logic_error("binding lost its state capacity"); }
        if (tx.tier) { tx.tier->state.reset(); }
        note_transaction_mark(1);
        context_source_ready_.record(device.stream);
        context_source_ready_.wait(device.transfer_stream);
        note_transaction_mark(2);
        if (tx.backup_state) {
            auto backup = state_store->reserve_device_to_host(checkpoint(*source).state);
            if (!backup) {
                throw std::logic_error("source backup lost its checked Host destination");
            }
            tx.state_transfer.emplace(std::move(*backup));
            enqueue_state_backup(tx);
        }
        if (host_state) {
            if (std::getenv("NINFER_LOOP_PROBE") != nullptr && source && host_state_images) {
                const auto slot   = state_store->host_slot(checkpoint(*source).state);
                const auto view   = host_state_images->view(slot);
                std::uint64_t hash = 1469598103934665603ULL;
                if (view.data != nullptr) {
                    for (std::size_t i = 0; i < view.layout->image_bytes; ++i) {
                        hash ^= static_cast<unsigned char>(view.data[i]);
                        hash *= 1099511628211ULL;
                    }
                }
                std::uint64_t tail_hash = 1469598103934665603ULL;
                for (const auto byte : checkpoint(*source).qsa_tail) {
                    tail_hash ^= static_cast<unsigned char>(byte);
                    tail_hash *= 1099511628211ULL;
                }
                std::fprintf(stderr,
                             "[loop-tail] host state hash=%016llx bytes=%zu qsa_hash=%016llx\n",
                             static_cast<unsigned long long>(hash),
                             view.layout ? view.layout->image_bytes : 0,
                             static_cast<unsigned long long>(tail_hash));
                std::fflush(stderr);
            }
            tx.transfers.push_back(state_transfer_requirement(
                state_images->host_layout(), runtime::ContextTransferDirection::HostToDevice));
            start_context_transfer_timer(runtime::ContextResourceClass::State);
            // A tier image is not a source to fork from -- nothing else reads it and no record keeps
            // it alive -- so its own image is promoted in place rather than copied into a new one.
            auto transfer =
                tx.tier || tx.borrow_state
                    ? state_store->begin_host_to_device(*tx.reserved_state, device.transfer_stream)
                    : state_store->begin_host_fork(checkpoint(*source).state, *tx.reserved_state,
                                                   device.transfer_stream);
            if (transfer) { tx.state_transfer.emplace(std::move(*transfer)); }
            if (!tx.state_transfer) {
                throw std::logic_error("binding could not reserve its Host state fork");
            }
            // QSA's per-state-slot tail is not in the StateImage. It comes from the third tier
            // (tx.tier) or from an LMCache-imported checkpoint record (tx.source). The imported
            // image is being copied into its (pending) physical slot on transfer_stream right now;
            // write the captured tail into THAT slot on the same stream, so it is complete when
            // the context's completion event (recorded after this binding) fires.
            const std::vector<std::byte>* qsa_tail = nullptr;
            if (tx.tier && !tx.tier->qsa_tail.empty()) {
                qsa_tail = &tx.tier->qsa_tail;
            } else if (tx.source && !checkpoint(*tx.source).qsa_tail.empty()) {
                qsa_tail = &checkpoint(*tx.source).qsa_tail;
            }
            if (qsa_tail != nullptr) {
                const std::int32_t slot =
                    state_store->pending_physical_slot(*tx.reserved_state);
                const std::size_t expected = decoder->text_kv.qsa_tail_slot_bytes();
                if (qsa_tail->size() != expected) {
                    throw std::logic_error("tier/imported QSA tail size does not match this model");
                }
                decoder->text_kv.copy_qsa_tail_slot_from(slot, qsa_tail->data(),
                                                         device.transfer_stream);
                if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
                    std::fprintf(stderr,
                                 "[loop-tail] restore host path lane=%u slot=%d bytes=%zu\n",
                                 unsigned(tx.lane), int(slot), qsa_tail->size());
                    std::fflush(stderr);
                }
                if (std::getenv("NINFER_TIER_PLE_PROBE") != nullptr) {
                    std::vector<std::byte> readback(qsa_tail->size());
                    decoder->text_kv.copy_qsa_tail_slot_to(slot, readback.data(),
                                                           device.transfer_stream);
                    if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                        throw std::runtime_error("[tier-qsa] readback sync failed");
                    }
                    std::fprintf(stderr,
                                 "[tier-qsa] restore lane=%u state_slot=%d bytes=%zu "
                                 "readback_equal=%d\n",
                                 lane, slot, readback.size(), readback == *qsa_tail ? 1 : 0);
                    std::fflush(stderr);
                }
            }
            restore_local_loop_state(
                tx, state_store->pending_physical_slot(*tx.reserved_state),
                device.transfer_stream);
            stop_context_transfer_timer(runtime::ContextResourceClass::State);
            ++tx.operations.state_restores;
        }
        note_transaction_mark(3);
        enqueue_context_transfers(tx);
        request.lifecycle = Lifecycle::Binding;
        return result;
    } catch (...) {
        abort_context();
        throw;
    }
}

void ProgramImpl::install_binding(ContextTransaction& tx) {
    auto& state        = sequences[tx.lane];
    auto& request      = requests[tx.lane];
    const auto binding = state.state;
    const auto kv      = state.kv;
    if (tx.resume) {
        auto& saved           = *tx.resume->impl_;
        request               = std::move(saved.control);
        state                 = std::move(saved.sequence);
        state.kv              = kv;
        state.state           = binding;
        state.lane            = tx.lane;
        state.mtp_draft_count = 0;
        if (!tx.resume_without_replay) {
            if (tx.reuse_frontier >= saved.frontier) {
                throw std::logic_error("replay binding has no missing committed history");
            }
            request.resume_lifecycle      = request.lifecycle;
            request.lifecycle             = Lifecycle::Replaying;
            request.replay_target         = saved.frontier;
            request.replay_cursor         = tx.reuse_frontier;
            state.text_kv_valid           = tx.reuse_frontier;
            state.mtp_kv_valid            = tx.backend_frontier;
            state.dflash_context_frontier = tx.reuse_frontier;
            initialize_captures(tx.lane, tx.reuse_frontier, request.replay_target);
        } else {
            // A resume without replay keeps the live sequence and its old CaptureGroup vector
            // from `saved.control`. That vector was built from the previous loop generation's
            // request plan (and may already have advanced next_capture). Rebuild it from the
            // fresh plan so checkpoint publication/capture metadata can never pair a new
            // loop_key with an old generation's capture frontier state.
            initialize_captures(tx.lane, tx.reuse_frontier, request.base->summary.prompt_tokens);
        }
        // Reconstruct references into the moved durable prefill object.
        if (request.prefill && request.prefill->vision_plan &&
            !request.prefill->vision_plan->uses.empty()) {
            request.prefill->vision = std::make_unique<execution::VisionPrefillSession>(
                device, parameters,
                DeviceSpan{workspace_storage.base(), workspace_storage.capacity()},
                *workspace_plan.vision, request.prefill->prompt, *request.prefill->vision_plan,
                vision_handoff, vision_handoff_peak_bytes);
        }
        install_resume_sampling(state, request);
    } else {
        state.ledger = tx.base->prompt->token_ids;
        state.prefix_identity.assign(*tx.base->prompt);
        state.prefix_digests          = tx.base->prefix_digests;
        state.rope_delta              = tx.base->prompt->rope_delta;
        state.text_kv_valid           = tx.reuse_frontier;
        state.mtp_kv_valid            = tx.backend_frontier;
        state.dflash_context_frontier = tx.reuse_frontier;
        state.tail_hidden_valid       = tx.source_tail_hidden;
        request.lifecycle             = Lifecycle::Prefilling;
        request.publish_continuation  = tx.base->summary.publish_continuation;
        install_sampling(state, request, tx.base->sampling);
    }
    refresh_state_views(state);
    request.permit   = tx.first_unit;
    request.recovery = tx.recovery;
}

void ProgramImpl::prepare_binding(ContextTransaction& tx) {
    // The source checkpoint's shared KV history may have gained committed coverage since its
    // checkpoint requirement was last computed (task-60: an LMCache-imported record gains its
    // backend address on the first binding; once that active backend looks like a target/active
    // prefix source, its checkpoint requirement must reflect the committed coverage or
    // prepare_active_prefix_view refuses the prefix as unprotected). refresh_history_requirements
    // clamps the implied MTP backend coverage to the current committed frontier and is the same
    // invariant maintainer used after publish/capture.
    if (tx.source) { refresh_history_requirements(checkpoint(*tx.source).kv); }
    const auto prepare = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                             KVAddressSpaceHandle destination,
                             std::optional<KVAddressSpaceHandle> source, std::uint32_t prefix,
                             std::uint32_t target, bool borrowed, std::int32_t row,
                             std::optional<DeviceKVPageReservation>& hold,
                             std::optional<KVPrefixForkReservation>& fork,
                             std::optional<KVActivationReservation>& activation,
                             std::optional<KVActivePrefixViewReservation>& view) {
        const auto count = kv_pages_for_frontier(target), prior = kv_pages_for_frontier(prefix);
        const auto growth = count > prior ? count - prior : 0U;
        hold.reset();
        if (borrowed) {
            activation.emplace(addresses.prepare_activation(destination, growth, row, prefix));
        } else if (source && prefix && addresses.active(*source)) {
            hold = pages.physical_pool().reserve(growth);
            if (growth && !hold) { throw std::logic_error("active prefix lost reserved growth"); }
            view.emplace(addresses.prepare_active_prefix_view(*source, destination, prefix));
            if (view->needs_tail_copy()) {
                copy_context_tail(tx, pages, addresses.active_prefix_view_tail_source(*view),
                                  addresses.active_prefix_view_tail_destination(*view),
                                  &pages == text_kv_pages.get()
                                      ? runtime::ContextResourceClass::MainKV
                                      : runtime::ContextResourceClass::BackendKV);
            }
        } else if (source && prefix) {
            fork.emplace(
                addresses.prepare_prefix_fork(*source, destination, prefix, growth, row));
            if (prefix % kPagedKVPageSize) {
                copy_context_tail(tx, pages, addresses.prefix_fork_tail_source(*fork),
                                  addresses.prefix_fork_tail_destination(*fork),
                                  &pages == text_kv_pages.get()
                                      ? runtime::ContextResourceClass::MainKV
                                      : runtime::ContextResourceClass::BackendKV);
            }
        } else {
            activation.emplace(addresses.prepare_activation(destination, growth, row));
        }
        if (std::getenv("NINFER_BIND_PROBE") != nullptr) {
            // Which door the prefix came through, and what the destination address holds afterwards.
            const char* branch = borrowed ? "activation(borrowed)"
                                 : (source && prefix && addresses.active(*source))
                                     ? "active-prefix-view"
                                 : (source && prefix) ? "prefix-fork" : "cold";
            std::fprintf(stderr,
                         "[bind] lane=%d prefix=%u target=%u growth=%u branch=%s dest_pages=%u "
                         "source=%d row=%d\n",
                         tx.lane, prefix, target, growth, branch, addresses.page_count(destination),
                         source ? 1 : 0, row);
            std::fflush(stderr);
        }
    };
    prepare(*text_kv_addresses, *text_kv_pages, tx.reserved_kv->text,
            tx.source ? std::optional(checkpoint(*tx.source).kv->text) : std::nullopt,
            tx.reuse_frontier, tx.reservation_demand.main_frontier, tx.borrow_text, tx.lane,
            tx.main_growth,
            tx.text_fork, tx.text_activation, tx.text_view);
    if (tx.reserved_kv->backend) {
        prepare(*backend_kv_addresses, *backend_kv_pages, *tx.reserved_kv->backend,
                tx.source ? checkpoint(*tx.source).kv->backend : std::nullopt, tx.backend_frontier,
                tx.reservation_demand.backend_frontier, tx.borrow_backend, tx.lane, tx.backend_growth,
                tx.backend_fork, tx.backend_activation, tx.backend_view);
    }
    const std::size_t loop_passes = tx.reserved_kv->loop_passes.size();
    tx.loop_growths.resize(loop_passes);
    tx.loop_forks.resize(loop_passes);
    tx.loop_activations.resize(loop_passes);
    tx.loop_views.resize(loop_passes);
    for (std::size_t pass = 0; pass < loop_passes; ++pass) {
        const auto& source_pass =
            tx.source && checkpoint(*tx.source).kv->loop_passes.size() > pass
                ? std::optional(checkpoint(*tx.source).kv->loop_passes[pass])
                : std::nullopt;
        prepare(*text_kv_addresses, *text_kv_pages, tx.reserved_kv->loop_passes[pass], source_pass,
                (tx.source || tx.tier) ? tx.reuse_frontier : 0U,
                tx.reservation_demand.main_frontier,
                tx.borrow_text, tx.lane + static_cast<std::int32_t>((pass + 1) * max_concurrency),
                tx.loop_growths[pass], tx.loop_forks[pass], tx.loop_activations[pass],
                tx.loop_views[pass]);
    }
    auto& state = sequences[tx.lane];
    state.state = {.read  = tx.split_state ? checkpoint(*tx.source).state : *tx.reserved_state,
                   .write = *tx.reserved_state};
    if (tx.source && !tx.borrow_state && !tx.split_state &&
        state_store->device_resident(checkpoint(*tx.source).state)) {
        const auto from      = checkpoint(*tx.source).state;
        const auto selectors = state_store->begin_fork(from, *tx.reserved_state);
        ++tx.operations.state_forks;
        state.state = {
            .read         = from,
            .write        = *tx.reserved_state,
            .fork_pending = true,
        };
        if (is_masked_draft_backend(speculative_backend)) {
            copy_local_for_context(tx, selectors.source, selectors.destination);
        }
    } else if (!tx.source && !tx.tier) {
        state_store->activate_reset(*tx.reserved_state, device.transfer_stream);
        loop_reset_extra_pass_state(*state_store, *state_images, *tx.reserved_state,
                                    device.transfer_stream);
    } else if (tx.tier) {
        // The image arrived as a checkpoint (adopt_host_replica makes every restored image one) and
        // this request is about to own it. That is the transition a borrowed state makes in
        // retire_source -- move_checkpoint_to_active -- minus the record that no longer exists.
        if (!state_store->device_resident(*tx.reserved_state)) {
            throw std::logic_error("third-tier state was not promoted before binding");
        }
        state_store->move_checkpoint_to_active(*tx.reserved_state);
    }
    // Local checkpoint QSA tail restore: the per-slot tail lives outside StateImage (and outside
    // the state-store fork copy). For a device-resident source the destination/pending slot is
    // already known here; host-resident sources were handled with the host transfer above. The
    // imported/tier records use the same field, so this also covers them when they land here.
    if (decoder != nullptr && tx.source && !tx.split_state &&
        state_store->device_resident(checkpoint(*tx.source).state)) {
        const std::int32_t source_state_slot =
            state_store->physical_slot(checkpoint(*tx.source).state);
        const std::int32_t destination_slot =
            state_store->pending_physical_slot(*tx.reserved_state);
        const auto& qsa_tail = checkpoint(*tx.source).qsa_tail;
        const std::size_t expected = decoder->text_kv.qsa_tail_slot_bytes();
        if (!qsa_tail.empty()) {
            if (qsa_tail.size() != expected) {
                throw std::logic_error("checkpoint QSA tail size does not match this model");
            }
            decoder->text_kv.copy_qsa_tail_slot_from(destination_slot, qsa_tail.data(),
                                                     device.transfer_stream);
            if (source_state_slot != destination_slot) {
                decoder->text_kv.copy_qsa_tail_slot_from(source_state_slot, qsa_tail.data(),
                                                         device.transfer_stream);
            }
            if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
                std::fprintf(stderr,
                             "[loop-tail] restore local lane=%u slot=%d source_slot=%d bytes=%zu\n",
                             unsigned(tx.lane), int(destination_slot), int(source_state_slot),
                             qsa_tail.size());
                std::fflush(stderr);
            }
        }
        restore_local_loop_state(tx, destination_slot, device.transfer_stream);
        // A device-resident checkpoint's fork-pending prefill reads pass>=1 state from the
        // *source* base slot's extra slots (base_src + pass*base_slots) and writes the destination
        // ones. Those source extras are outside the state store and are not moved when the
        // checkpoint state changes slot; restore them from the same sidecar too. Measured at
        // lanes8: destination-only restore left hit1=cold, hit2=c32a6b5b.
        if (source_state_slot != destination_slot) {
            restore_local_loop_state(tx, source_state_slot, device.transfer_stream);
        }
        // A device-resident source may have no host KV/state transfer at all (tx.transfers empty,
        // tx.submitted false), so the completion event that normally orders transfer_stream before
        // the compute stream is not recorded. The QSA-tail and extra-pass StateImage copies above
        // run on transfer_stream; make them complete here before the suffix prefill can read them
        // (observed at lanes8: hit1=cold, hit2 drifted to c32a6b5b with the copies unordered).
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("loop local checkpoint tail/StateImage restore failed");
        }
    }
    tx.submitted = !tx.source || !tx.transfers.empty();
    if (tx.submitted) { context_completion_.record(device.transfer_stream); }
}

void ProgramImpl::ensure_loop_kv_pass_addresses() {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || adapter.num_passes < 2) { return; }
    const std::size_t passes = static_cast<std::size_t>(adapter.num_passes - 1);
    const std::size_t lanes  = static_cast<std::size_t>(max_concurrency);
    const std::size_t want   = lanes * passes;
    if (loop_kv_pass_rows_.size() >= want) { return; }
    loop_kv_pass_rows_.resize(want);
    for (auto& handle : loop_kv_pass_rows_) {
        if (handle.valid()) { continue; }
        auto extra = text_kv_addresses->create_inactive();
        if (!extra) {
            throw std::runtime_error("loop: no KV address descriptor is left for a recurrent pass");
        }
        handle = *extra;
    }
}

KVAddressSpaceHandle ProgramImpl::loop_kv_pass_address(std::int32_t lane, int pass) const {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || adapter.num_passes < 2 || pass < 1) { return {}; }
    const std::size_t passes = static_cast<std::size_t>(adapter.num_passes - 1);
    const std::size_t index  = static_cast<std::size_t>(lane) * passes +
                              static_cast<std::size_t>(pass - 1);
    if (index >= loop_kv_pass_rows_.size()) { return {}; }
    return loop_kv_pass_rows_[index];
}

const std::vector<KVAddressSpaceHandle>& ProgramImpl::loop_kv_pass_addresses() const noexcept {
    return loop_kv_pass_rows_;
}

void ProgramImpl::deactivate_loop_kv_pass_addresses(std::int32_t lane) noexcept {
    const auto& adapter = ninfer::loop::loop_adapter();
    if (!adapter.loaded() || adapter.num_passes < 2) { return; }
    for (int pass = 1; pass < adapter.num_passes; ++pass) {
        const KVAddressSpaceHandle handle = loop_kv_pass_address(lane, pass);
        if (!text_kv_addresses->valid(handle)) { continue; }
        if (!text_kv_addresses->active(handle)) { continue; }
        try {
            text_kv_addresses->deactivate(handle);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[loop-kv] deactivate lane=%d pass=%d refused: %s\n",
                         int(lane), pass, error.what());
        }
    }
}

void ProgramImpl::complete_binding(ContextTransaction& tx, ContextProgress& out) {
    // The route is decided by the binding plan, before any state moves: a snapshot restore and a
    // zero-history resume both skip replay, and only the source tells them apart.
    if (tx.resume) {
        out.recovery = {
            .route = !tx.resume_without_replay ? GenerationRecoveryRoute::Replay
                     : tx.source               ? GenerationRecoveryRoute::Snapshot
                                               : GenerationRecoveryRoute::Direct,
            .begin_frontier  = tx.reuse_frontier,
            .frontier        = tx.reuse_frontier,
            .target_frontier = tx.resume->frontier(),
        };
    }
    // All allocating request installation happens before the irreversible ownership handoff.
    sequences[tx.lane].kv = tx.binding_history;
    install_binding(tx);
    // Q54: an imported (LMCache) checkpoint record carries the streamed-QSA sidecar; retire_source
    // may free the record, so copy it out before the ownership handoff below.
    std::vector<std::byte> source_qsa_stream_kv;
    std::vector<std::byte> source_qsa_stream_index;
    std::uint32_t source_qsa_stream_blocks = 0;
    std::shared_ptr<const LocalQsaStreamSidecar> local_qsa_stream;
    if (tx.source && !tx.tier) {
        const auto& record = checkpoint(*tx.source);
        if (record.qsa_stream_blocks != 0) {
            source_qsa_stream_kv     = record.qsa_stream_kv;
            source_qsa_stream_index  = record.qsa_stream_index;
            source_qsa_stream_blocks = record.qsa_stream_blocks;
        }
        local_qsa_stream = record.local_qsa_stream;
    }
    const auto retire_source = [&] {
        if (!tx.consume_source) { return; }
        const auto old = *tx.source;
        auto& slot     = checkpoints[old.index];
        if (slot.pins != 1) {
            throw std::logic_error("consumed checkpoint acquired another lease");
        }
        const auto old_state = slot.value->state;
        if (tx.borrow_state) {
            state_store->release_checkpoint_reference(old_state);
            state_store->move_checkpoint_to_active(old_state);
            ++tx.operations.state_moves;
        } else if (!state_store->release_checkpoint_owner(old_state)) {
            throw std::logic_error("consumed checkpoint state ownership is invalid");
        }
        slot.value.reset();
        slot.reserved = false;
        slot.pins     = 0;
        if (++slot.generation == 0) { ++slot.generation; }
        tx.retired_points.push_back(old);
        tx.source.reset();
        if (tx.resume) { tx.resume->impl_->snapshot.reset(); }
        tx.borrow_state = false;
    };
    if (tx.split_state) {
        state_store->split_device_replica_identity(checkpoint(*tx.source).state,
                                                   *tx.reserved_state);
        sequences[tx.lane].state = {.read = *tx.reserved_state, .write = *tx.reserved_state};
        ++tx.operations.state_moves;
        if (decoder != nullptr && !checkpoint(*tx.source).qsa_tail.empty()) {
            const auto& qsa_tail       = checkpoint(*tx.source).qsa_tail;
            const std::size_t expected = decoder->text_kv.qsa_tail_slot_bytes();
            if (qsa_tail.size() != expected) {
                throw std::logic_error("checkpoint QSA tail size does not match this model");
            }
            const std::int32_t slot = state_store->pending_physical_slot(*tx.reserved_state);
            decoder->text_kv.copy_qsa_tail_slot_from(slot, qsa_tail.data(),
                                                     device.transfer_stream);
            if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
                std::fprintf(stderr, "[loop-tail] restore split lane=%u slot=%d bytes=%zu\n",
                             unsigned(tx.lane), int(slot), qsa_tail.size());
                std::fflush(stderr);
            }
        }
        restore_local_loop_state(tx, state_store->pending_physical_slot(*tx.reserved_state),
                                 device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("loop split StateImage sidecar restore failed");
        }
    }
    // Source metadata has been copied; after this point a failure terminates the adopted
    // request.
    tx.adopted = true;
    retire_source();
    if (tx.borrow_text) { refresh_history_requirements(tx.binding_history); }
    const auto prepare_writable = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                                      KVAddressSpaceHandle address, std::uint32_t frontier) {
        if (frontier && frontier % kPagedKVPageSize) {
            const auto tail = addresses.logical_page(address, kv_pages_for_frontier(frontier) - 1U);
            if (pages.host_resident(tail)) {
                if (pages.spilled(tail)) {
                    // A spilled replica has no Host extent to release; drop the marker (the
                    // Device tail is about to be rewritten) and give its file slot back.
                    if (!host_kv_extents->drop_spilled_replica(pages, tail)) {
                        throw std::logic_error("private tail spilled Host replica is still in use");
                    }
                } else {
                    const std::array<LogicalKVPageHandle, 1> tails{tail};
                    if (!host_kv_extents->release_page_replicas(pages, tails)) {
                        throw std::logic_error("private tail Host replica is still in use");
                    }
                }
            }
        }
        addresses.destructive_truncate_inactive(address, frontier);
    };
    if (tx.borrow_text) {
        prepare_writable(*text_kv_addresses, *text_kv_pages, tx.binding_history->text,
                         tx.reuse_frontier);
        for (const auto pass_handle : tx.binding_history->loop_passes) {
            if (text_kv_addresses->valid(pass_handle)) {
                prepare_writable(*text_kv_addresses, *text_kv_pages, pass_handle,
                                 tx.reuse_frontier);
            }
        }
    }
    if (tx.borrow_backend) {
        prepare_writable(*backend_kv_addresses, *backend_kv_pages, *tx.binding_history->backend,
                         tx.backend_frontier);
    }
    const auto activate_view = [&](KVAddressSpaceStore& addresses,
                                   std::optional<KVActivePrefixViewReservation>& view,
                                   KVAddressSpaceHandle destination, std::uint32_t target,
                                   std::optional<DeviceKVPageReservation>& hold,
                                   std::optional<KVActivationReservation>& activation,
                                   std::int32_t row) {
        if (!view) { return; }
        addresses.commit_active_prefix_view(std::move(*view));
        view.reset();
        const auto growth = addresses.growth_pages_for_tokens(destination, target);
        hold.reset();
        activation.emplace(addresses.prepare_activation(destination, growth, row));
    };
    activate_view(*text_kv_addresses, tx.text_view, tx.binding_history->text,
                  tx.reservation_demand.main_frontier, tx.main_growth, tx.text_activation,
                  tx.lane);
    if (tx.binding_history->backend) {
        activate_view(*backend_kv_addresses, tx.backend_view, *tx.binding_history->backend,
                      tx.reservation_demand.backend_frontier, tx.backend_growth,
                      tx.backend_activation, tx.lane);
    }
    if (tx.text_fork) {
        text_kv_addresses->commit_prefix_fork(std::move(*tx.text_fork), device.stream);
    } else {
        text_kv_addresses->commit_activation(std::move(*tx.text_activation), device.stream);
    }
    if (tx.backend_fork) {
        backend_kv_addresses->commit_prefix_fork(std::move(*tx.backend_fork), device.stream);
    } else if (tx.backend_activation) {
        backend_kv_addresses->commit_activation(std::move(*tx.backend_activation), device.stream);
    }
    // Loop: the pass>=1 KV addresses are owned by the request's KVHistory (A). Commit their
    // prefix-view / fork / activation exactly like the main address, each bound to its fixed
    // execution row (lane + pass * max_concurrency). T=1 bypass requests have none.
    for (std::size_t pass = 0; pass < tx.reserved_kv->loop_passes.size(); ++pass) {
        const std::int32_t row = tx.lane + static_cast<std::int32_t>((pass + 1) * max_concurrency);
        activate_view(*text_kv_addresses, tx.loop_views[pass], tx.reserved_kv->loop_passes[pass],
                      tx.reservation_demand.main_frontier, tx.loop_growths[pass],
                      tx.loop_activations[pass], row);
        if (tx.loop_forks[pass]) {
            text_kv_addresses->commit_prefix_fork(std::move(*tx.loop_forks[pass]), device.stream);
        } else {
            text_kv_addresses->commit_activation(std::move(*tx.loop_activations[pass]),
                                                 device.stream);
        }
        if (std::getenv("NINFER_LOOP_KV_TRACE") != nullptr) {
            std::fprintf(stderr, "[loop-kv] activate lane=%d pass=%zu row=%d handle_gen=%u\n",
                         int(tx.lane), pass + 1, row,
                         tx.reserved_kv->loop_passes[pass].generation());
            std::fflush(stderr);
        }
    }
    // Streamed-QSA tier restore: the imported address now has its execution row (commit_activation
    // above bound it; row = lane). Put the checkpoint's host K/V blocks and page-major index
    // slices into THAT row. The device residency map is left as it is - the suffix prefill's
    // resolver sees misses for these blocks and uploads them from the host authority, which is the
    // same cold-map behaviour the O1 replay experiments verified. Nothing is written before the
    // row is bound, because a new request may land on a different lane than the exporter's.
    const std::vector<std::byte>* stream_kv    = nullptr;
    const std::vector<std::byte>* stream_index = nullptr;
    std::uint32_t stream_blocks                = 0;
    if (tx.tier && tx.tier->qsa_stream_blocks != 0) {
        stream_kv    = &tx.tier->qsa_stream_kv;
        stream_index = &tx.tier->qsa_stream_index;
        stream_blocks = tx.tier->qsa_stream_blocks;
    } else if (source_qsa_stream_blocks != 0) {
        stream_kv    = &source_qsa_stream_kv;
        stream_index = &source_qsa_stream_index;
        stream_blocks = source_qsa_stream_blocks;
    }
    if (stream_blocks != 0) {
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream == nullptr || !stream->enabled()) {
            throw std::logic_error("tier streamed-QSA state on a non-streamed cache");
        }
        const std::int32_t row = text_kv_addresses->bound_row(tx.binding_history->text);
        if (row < 0) {
            throw std::logic_error("tier streamed-QSA state: imported address has no row");
        }
        const std::uint32_t blocks = stream_blocks;
        if (stream_kv->size() != stream->checkpoint_row_kv_bytes(blocks) ||
            stream_index->size() != stream->checkpoint_row_index_bytes(blocks)) {
            throw std::logic_error("tier streamed-QSA state size does not match this model");
        }
        stream->copy_checkpoint_row_kv_from(static_cast<std::uint32_t>(row), blocks,
                                            stream_kv->data());
        stream->copy_checkpoint_row_index_from(static_cast<std::uint32_t>(row), blocks,
                                               stream_index->data(), device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("tier streamed-QSA index restore copy failed");
        }
        // task-92: the host row (K/V blocks + index planes) was just overwritten from the
        // checkpoint, but the device residency map may still contain hits for this row from a
        // previous request on the same lane (state-profile/tier restore binds whatever lane is
        // free). A hit would read the old device-slot payload instead of the restored host blocks
        // and produce repeated output / repeated thinking / garbled tokens. Put the map cold and
        // synchronise exactly like the local-loop and tier-loop restore branches below, so the
        // suffix prefill re-uploads the restored host authority. This path covers both imported
        // tier/LMCache single-row records and the local `source_qsa_stream_blocks` fallback.
        stream->reset_replay_state(device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("tier streamed-QSA replay reset failed");
        }
        if (std::getenv("NINFER_TIER_PLE_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[tier-stream] restore lane=%u row=%d blocks=%u kv=%zu index=%zu\n",
                         tx.lane, row, blocks, stream_kv->size(), stream_index->size());
            std::fflush(stderr);
        }
    }
    // Loop A: a local checkpoint carries the streamed-QSA rows (K/V host blocks + index planes)
    // of every active pass. Restore them into the freshly bound rows before the suffix prefill;
    // tier/import records keep using the single-row block above. This is what keeps a T1 hit
    // exact after a T2 request overwrote row 0 with loop-modified coda values.
    if (local_qsa_stream && !local_qsa_stream->kv.empty()) {
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream == nullptr || !stream->enabled()) {
            throw std::logic_error("local loop checkpoint streamed-QSA state on a non-streamed cache");
        }
        const std::uint32_t blocks = local_qsa_stream->blocks;
        const std::size_t passes = local_qsa_stream->kv.size();
        if (passes != 1U + tx.binding_history->loop_passes.size() ||
            local_qsa_stream->index.size() != passes) {
            throw std::logic_error("local loop checkpoint streamed-QSA pass count mismatch");
        }
        for (std::size_t pass = 0; pass < passes; ++pass) {
            const KVAddressSpaceHandle address = pass == 0
                                                     ? tx.binding_history->text
                                                     : tx.binding_history->loop_passes[pass - 1];
            const std::int32_t row = text_kv_addresses->bound_row(address);
            if (row < 0) {
                throw std::logic_error("local loop checkpoint streamed-QSA row is not bound");
            }
            if (local_qsa_stream->kv[pass].size() !=
                    stream->checkpoint_row_kv_bytes(blocks) ||
                local_qsa_stream->index[pass].size() !=
                    stream->checkpoint_row_index_bytes(blocks)) {
                throw std::logic_error("local loop checkpoint streamed-QSA size mismatch");
            }
            stream->copy_checkpoint_row_kv_from(static_cast<std::uint32_t>(row), blocks,
                                                local_qsa_stream->kv[pass].data());
            stream->copy_checkpoint_row_index_from(static_cast<std::uint32_t>(row), blocks,
                                                   local_qsa_stream->index[pass].data(),
                                                   device.transfer_stream);
        }
        // The device residency map still names slots filled by whichever request last used these
        // rows (a T2 loop request overwrites row 0's coda values). The restored host blocks are
        // authoritative, so make the map cold and let the resolver upload them again; otherwise
        // the suffix prefill reads the stale T2 slot payloads and T1-after-T2 changed 4a66->8334.
        stream->reset_replay_state(device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("local loop checkpoint streamed-QSA restore failed");
        }
        if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[loop-tail] restore local qsa stream lane=%u rows=%zu blocks=%u\n",
                         unsigned(tx.lane), passes, blocks);
            std::fflush(stderr);
        }
    }
    // Imported tier/LMCache loop records carry the same all-pass streamed-QSA rows. Restore
    // pass 0 plus every extra pass row into the rows the newly bound KV addresses own, and reset
    // the device residency map cold exactly like the local path (rows may have been used by a
    // previous request before import).
    const LoopQsaStreamSidecar* tier_qsa_stream =
        (tx.tier && tx.tier->qsa_stream_rows) ? tx.tier->qsa_stream_rows.get() : nullptr;
    if (tier_qsa_stream && !tier_qsa_stream->kv.empty()) {
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream == nullptr || !stream->enabled()) {
            throw std::logic_error("tier loop streamed-QSA state on a non-streamed cache");
        }
        const std::uint32_t blocks = tier_qsa_stream->blocks;
        const std::size_t passes = tier_qsa_stream->kv.size();
        if (passes != 1U + tx.binding_history->loop_passes.size() ||
            tier_qsa_stream->index.size() != passes) {
            throw std::logic_error("tier loop streamed-QSA pass count mismatch");
        }
        for (std::size_t pass = 0; pass < passes; ++pass) {
            const KVAddressSpaceHandle address = pass == 0
                                                     ? tx.binding_history->text
                                                     : tx.binding_history->loop_passes[pass - 1];
            const std::int32_t row = text_kv_addresses->bound_row(address);
            if (row < 0) {
                throw std::logic_error("tier loop streamed-QSA row is not bound");
            }
            if (tier_qsa_stream->kv[pass].size() != stream->checkpoint_row_kv_bytes(blocks) ||
                tier_qsa_stream->index[pass].size() !=
                    stream->checkpoint_row_index_bytes(blocks)) {
                throw std::logic_error("tier loop streamed-QSA size mismatch");
            }
            stream->copy_checkpoint_row_kv_from(static_cast<std::uint32_t>(row), blocks,
                                                tier_qsa_stream->kv[pass].data());
            stream->copy_checkpoint_row_index_from(static_cast<std::uint32_t>(row), blocks,
                                                   tier_qsa_stream->index[pass].data(),
                                                   device.transfer_stream);
        }
        stream->reset_replay_state(device.transfer_stream);
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
            throw std::runtime_error("tier loop streamed-QSA restore failed");
        }
        if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
            std::fprintf(stderr,
                         "[loop-tail] restore tier qsa stream lane=%u rows=%zu blocks=%u\n",
                         unsigned(tx.lane), passes, blocks);
            std::fflush(stderr);
        }
    }
    tx.binding_history->owner = this;
    tx.reserved_kv.reset();
    // A point follows the new view only when it belongs to the selected computation's
    // history. Equal token prefixes do not permit combining independent state and KV.
    for (const auto& [from, to] : tx.carried_clones) {
        auto point = checkpoint(from);
        if (point.kv == tx.source_history) { point.kv = tx.binding_history; }
        state_store->retain_checkpoint_reference(point.state);
        checkpoints[to.index].value    = std::move(point);
        checkpoints[to.index].reserved = false;
    }
    if (!tx.take_private) {
        tx.carried_points.clear();
        for (const auto& [from, to] : tx.carried_clones) { tx.carried_points.push_back(to); }
    } else {
        for (const auto point : tx.carried_points) {
            auto& kept = checkpoint(point);
            if (kept.kv == tx.source_history) { kept.kv = tx.binding_history; }
        }
    }
    tx.reserved_kv.reset();
    refresh_history_requirements(sequences[tx.lane].kv);
    refresh_state_views(sequences[tx.lane]);
    tx.reserved_state.reset();
    out.private_points      = std::move(tx.carried_points);
    out.retired_checkpoints = std::move(tx.retired_points);
    out.sequence            = sequence_handle(tx.lane);
}

} // namespace ninfer::models::text_arch::detail
