#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "core/device.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/text_arch/state/qsa_stream_runtime.h"

#include <array>
#include <stdexcept>

namespace ninfer::models::text_arch::detail {

void ProgramImpl::rebase_resume_request(ResumeState& resume, const RequestBasePlan& base) {
    if (!resume.impl_ || !base.impl_) {
        throw std::logic_error("rebase resume: missing resume state or request plan");
    }
    resume.impl_->control.base = base.impl_;
}

std::optional<CheckpointHandle> ProgramImpl::detach_checkpoint(SequenceState& state) {
    const auto frontier = state.text_kv_valid;
    if (!frontier || !state.kv) {
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::fprintf(stderr, "[publish] detach refused: frontier=%u has_kv=%d\n", frontier,
                         state.kv ? 1 : 0);
            std::fflush(stderr);
        }
        return std::nullopt;
    }
    // task-47: the streamed-QSA sidecar is the only step here that can grow the sparse SSD
    // backing (flush_block) and throw KvStreamHostSsdRefused. Build it BEFORE
    // reserve_checkpoint()/freeze()/retain_checkpoint_reference()/fork cleanup/deactivation so a
    // refusal leaves the lane, the state store and the checkpoint directory untouched; the Engine
    // then fails this one request and keeps serving. A full directory still declines without
    // touching the stream (no free slot -> no sidecar flush).
    bool has_free_slot = false;
    for (const auto& slot : checkpoints) {
        if (!slot.value && !slot.reserved) {
            has_free_slot = true;
            break;
        }
    }
    if (!has_free_slot) {
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            // The directory is finite and a prompt-frontier capture already holds a slot for this
            // request, so "no checkpoint to publish" can simply mean "no free slot".
            std::uint32_t live = 0;
            for (const auto& slot : checkpoints) {
                if (slot.value) { ++live; }
            }
            std::fprintf(stderr, "[publish] detach refused: no slot (live %u of %zu), frontier=%u\n",
                         live, checkpoints.size(), frontier);
            std::fflush(stderr);
        }
        return std::nullopt;
    }
    std::shared_ptr<const LocalQsaStreamSidecar> local_qsa_stream;
    if (decoder != nullptr) {
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream != nullptr && stream->enabled() && frontier != 0) {
            const std::uint32_t blocks = (frontier + 3U) / 4U;
            if (blocks <= static_cast<std::uint32_t>(stream->blocks_per_row())) {
                const std::size_t passes = 1U + state.kv->loop_passes.size();
                auto sidecar = std::make_shared<LocalQsaStreamSidecar>();
                sidecar->blocks = blocks;
                sidecar->kv.resize(passes);
                sidecar->index.resize(passes);
                for (std::size_t pass = 0; pass < passes; ++pass) {
                    const std::uint32_t row =
                        static_cast<std::uint32_t>(state.lane) +
                        static_cast<std::uint32_t>(pass * max_concurrency);
                    sidecar->kv[pass].resize(stream->checkpoint_row_kv_bytes(blocks));
                    stream->copy_checkpoint_row_kv_to(row, blocks, sidecar->kv[pass].data());
                    sidecar->index[pass].resize(stream->checkpoint_row_index_bytes(blocks));
                    stream->copy_checkpoint_row_index_to(row, blocks,
                                                          sidecar->index[pass].data(),
                                                          device.transfer_stream);
                }
                if (cudaStreamSynchronize(device.transfer_stream) == cudaSuccess) {
                    local_qsa_stream = std::move(sidecar);
                }
            }
        }
    }
    auto backing     = std::make_shared<PreparedCaptureBacking>();
    backing->digests = state.prefix_digests;
    backing->digests.truncate(frontier);
    backing->ledger.assign(state.ledger.begin(), state.ledger.begin() + frontier);
    backing->prefix_identity = state.prefix_identity;
    backing->prefix_identity.truncate(frontier);
    auto handle = reserve_checkpoint();
    if (!handle) {
        if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
            std::uint32_t live = 0;
            for (const auto& slot : checkpoints) {
                if (slot.value) { ++live; }
            }
            std::fprintf(stderr, "[publish] detach refused: no slot (live %u of %zu), frontier=%u\n",
                         live, checkpoints.size(), frontier);
            std::fflush(stderr);
        }
        return std::nullopt;
    }
    if (state_store->role(state.state.read) == StateImageRole::ActiveMutable) {
        state_store->freeze(state.state.read);
    }
    // Acquire the new content owner before dropping this request's read lease. That lease may
    // be the only remaining owner after the original cache checkpoint has been evicted.
    state_store->retain_checkpoint_reference(state.state.read);
    if (state.state.fork_pending) {
        const auto source = state.state.read;
        state_store->abort_fork(source, state.state.write);
        if (!state_store->release(state.state.write)) {
            throw std::logic_error("unused fork could not be released");
        }
        state.state = {.read = source, .write = source};
    }
    std::shared_ptr<const LocalLoopStateSidecar> local_loop_state;
    const auto& loop_now = ninfer::loop::loop_adapter();
    if (loop_now.loaded() && loop_now.active_passes >= 2 && decoder != nullptr &&
        !state.kv->loop_passes.empty() && state_store->device_resident(state.state.read)) {
        const std::size_t passes = 1U + state.kv->loop_passes.size();
        const std::size_t total_slots = static_cast<std::size_t>(state_images->slot_count());
        const std::size_t layout_passes = static_cast<std::size_t>(loop_now.num_passes);
        if (passes == static_cast<std::size_t>(loop_now.active_passes) && total_slots != 0 &&
            layout_passes != 0 && total_slots % layout_passes == 0) {
            const std::size_t base_slots = total_slots / layout_passes;
            const std::size_t base =
                static_cast<std::size_t>(state_store->physical_slot(state.state.read));
            if (base < base_slots) {
                auto sidecar = std::make_shared<LocalLoopStateSidecar>();
                sidecar->base_slots = base_slots;
                sidecar->passes.resize(passes - 1U);
                sidecar->qsa_tails.resize(passes - 1U);
                const auto& layout = state_images->host_layout();
                const std::size_t qsa_bytes = decoder->text_kv.qsa_tail_slot_bytes();
                for (std::size_t pass = 1; pass < passes; ++pass) {
                    const std::int32_t slot =
                        static_cast<std::int32_t>(base + pass * base_slots);
                    sidecar->passes[pass - 1U].resize(layout.image_bytes);
                    state_images->copy_to_host(
                        slot,
                        text_arch::HostStateImageView{sidecar->passes[pass - 1U].data(), &layout},
                        device.transfer_stream);
                    if (qsa_bytes != 0) {
                        sidecar->qsa_tails[pass - 1U].resize(qsa_bytes);
                        decoder->text_kv.copy_qsa_tail_slot_to(
                            slot, sidecar->qsa_tails[pass - 1U].data(), device.transfer_stream);
                    }
                }
                if (cudaStreamSynchronize(device.transfer_stream) == cudaSuccess) {
                    local_loop_state = std::move(sidecar);
                }
            }
        }
    }
    text_kv_addresses->release_growth(state.kv->text);
    text_kv_addresses->set_checkpoint_requirement(state.kv->text, frontier);
    text_kv_addresses->deactivate(state.kv->text);
    for (const auto pass_handle : state.kv->loop_passes) {
        if (!text_kv_addresses->valid(pass_handle)) { continue; }
        text_kv_addresses->release_growth(pass_handle);
        text_kv_addresses->set_checkpoint_requirement(pass_handle, frontier);
        if (text_kv_addresses->active(pass_handle)) {
            text_kv_addresses->deactivate(pass_handle);
        }
    }
    if (state.kv->backend) {
        backend_kv_addresses->release_growth(*state.kv->backend);
        backend_kv_addresses->set_checkpoint_requirement(*state.kv->backend,
                                                         backend_kv_valid(state));
        backend_kv_addresses->deactivate(*state.kv->backend);
    }
    std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple_snapshot;
    if (ple != nullptr && ple->present()) {
        ple_snapshot = std::make_shared<::ninfer::models::ple::PleSlotSnapshot>(
            ple->stage().export_slot(static_cast<std::int32_t>(state.lane),
                                     device.execution_view()));
    }
    checkpoints[handle->index].value =
        CheckpointState{.kv                = state.kv,
                        .state             = state.state.read,
                        .identity          = std::move(backing),
                        .key               = {state.prefix_digests.at(frontier), frontier,
                                              requests[state.lane].base->prefix_identity_tag,
                                              requests[state.lane].base->loop_key},
                        .frontier          = frontier,
                        .backend_frontier  = backend_kv_valid(state),
                        .rope_delta        = state.rope_delta,
                        .tail_hidden_valid = state.tail_hidden_valid,
                        .ple               = ple_snapshot};
    if (decoder != nullptr && state_store->device_resident(checkpoints[handle->index].value->state)) {
        const std::size_t qsa_bytes = decoder->text_kv.qsa_tail_slot_bytes();
        if (qsa_bytes != 0) {
            checkpoints[handle->index].value->qsa_tail.resize(qsa_bytes);
            decoder->text_kv.copy_qsa_tail_slot_to(
                state_store->physical_slot(checkpoints[handle->index].value->state),
                checkpoints[handle->index].value->qsa_tail.data(), device.transfer_stream);
            if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                checkpoints[handle->index].value->qsa_tail.clear();
            }
        }
    }
    checkpoints[handle->index].value->local_qsa_stream = local_qsa_stream;
    checkpoints[handle->index].value->local_loop_state = local_loop_state;
    checkpoints[handle->index].reserved = false;
    state.kv.reset();
    state.state       = {};
    state.tail_hidden = {};
    return handle;
}

bool ProgramImpl::prepare_backup(ContextTransaction& tx, CheckpointState& record,
                                 bool shared_device) {
    if (!host_context_arena) { return false; }
    // Both copies already present cost no transfer. A source still read by another resident stays
    // resident; the paused record is an evictable reference, never a permanent Device pin.
    tx.preserve_state_device = shared_device && state_store->source_pins(record.state) != 0;
    if (!state_store->host_resident(record.state)) {
        auto transfer = state_store->reserve_device_to_host(record.state);
        if (transfer) { tx.state_transfer.emplace(std::move(*transfer)); }
        if (!tx.state_transfer) { return false; }
    }
    const auto collect = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                             KVAddressSpaceHandle address, runtime::ContextResourceClass resource) {
        KVTransfer transfer;
        transfer.pages       = &pages;
        transfer.resource    = resource;
        transfer.drop_device = true;
        for (std::uint32_t i = 0; i < addresses.mapped_pages(address); ++i) {
            const auto page = addresses.logical_page(address, i);
            if (!pages.device_resident(page) ||
                (shared_device && pages.active_address_references(page))) {
                continue;
            }
            if (pages.host_resident(page)) {
                if (!pages.drop_device_replica(page)) { return false; }
            } else {
                transfer.logical.push_back(page);
            }
        }
        if (!transfer.logical.empty()) {
            auto destination =
                host_kv_extents ? host_kv_extents->prepare(pages, transfer.logical) : std::nullopt;
            if (destination) { transfer.host_destination.emplace(std::move(*destination)); }
            if (!transfer.host_destination) { return false; }
            transfer.physical = host_kv_extents->device_sources(*transfer.host_destination);
        }
        tx.kv_transfers.push_back(std::move(transfer));
        return true;
    };
    if (!collect(*text_kv_addresses, *text_kv_pages, record.kv->text,
                 runtime::ContextResourceClass::MainKV)) {
        return false;
    }
    for (const auto pass_handle : record.kv->loop_passes) {
        if (!text_kv_addresses->valid(pass_handle)) { continue; }
        if (!collect(*text_kv_addresses, *text_kv_pages, pass_handle,
                     runtime::ContextResourceClass::MainKV)) {
            return false;
        }
    }
    return !record.kv->backend ||
           collect(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend,
                   runtime::ContextResourceClass::BackendKV);
}

bool ProgramImpl::start_pause(SequenceHandle handle, bool save_snapshot,
                              runtime::ExecutionTiming* observation) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, observation);
    if (context_transaction_ || pending_transaction_) { return false; }
    if (!valid_sequence(handle)) { throw std::logic_error("pause has a stale sequence"); }
    const auto lane = ContractAccess::lane(handle).value;
    auto& state     = sequences[lane];
    auto& control   = requests[lane];
    if (control.lifecycle != Lifecycle::Active && control.lifecycle != Lifecycle::Prefilling &&
        control.lifecycle != Lifecycle::Replaying) {
        throw std::logic_error("pause requires a committed boundary");
    }
    timing.begin_wait();
    device.synchronize();
    timing.end_wait();
    control.capture_reservation.reset();
    if (control.capture_pending) { skip_capture(handle); }
    control.recovery.reset();
    if (control.permit) { settle_unit(lane); }
    if (control.lifecycle == Lifecycle::Replaying) { save_snapshot = false; }
    if (save_snapshot && is_masked_draft_backend(speculative_backend) &&
        state.dflash_context_frontier < state.execution_frontier) {
        const std::array<ExecutionUnit, 1> units{{handle, ExecutionUnitKind::Normalize, 0}};
        const auto reservation = reserve_units(units);
        if (!reservation) {
            save_snapshot = false;
        } else {
            const std::array<std::uint32_t, 1> lanes{lane};
            const std::array<std::uint32_t, 1> begin{state.dflash_context_frontier};
            const std::array<std::uint32_t, 1> count{state.execution_frontier -
                                                     state.dflash_context_frontier};
            ensure_sequence_kv_mapped(state, state.execution_frontier,
                                      backend_kv_cache() ? state.execution_frontier : 0);
            enqueue_dflash_context_append(lanes, begin, count);
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
            state.dflash_context_frontier = state.execution_frontier;
            commit_sequence_kv(state, state.text_kv_valid, backend_kv_valid(state));
            settle_unit(lane);
        }
    }
    control.capture_reservation.reset();
    if (control.prefill && control.prefill->vision) {
        control.prefill->retired_vision_seconds += control.prefill->vision->elapsed_seconds();
        control.prefill->vision.reset();
    }
    if (control.replay) { control.replay->vision.reset(); }
    auto saved      = std::make_unique<ResumeStateImpl>();
    saved->owner    = this;
    saved->frontier = control.lifecycle == Lifecycle::Prefilling  ? control.prefill->cursor
                      : control.lifecycle == Lifecycle::Replaying ? control.replay_target
                                                                  : state.execution_frontier;
    if (control.lifecycle == Lifecycle::Replaying) {
        control.lifecycle = control.resume_lifecycle;
        control.replay.reset();
    }
    if (save_snapshot && control.base->vision_control_plan) {
        for (const auto& item : control.base->vision_control_plan->items) {
            if (item.token_begin < saved->frontier && saved->frontier < item.token_end) {
                save_snapshot = false;
                break;
            }
        }
    }
    if (save_snapshot && saved->frontier) { saved->snapshot = detach_checkpoint(state); }
    if (!saved->snapshot) {
        release_sequence_kv(state);
        release_sequence_state(state);
    }
    state.mtp_draft_count = 0;
    saved->sequence       = std::move(state);
    saved->control        = std::move(control);
    state                 = {};
    state.lane            = lane;
    control               = {};
    control.lifecycle     = Lifecycle::Pausing;
    ContextTransaction tx;
    tx.kind  = ContextOperationKind::Pause;
    tx.lane  = lane;
    tx.epoch = lane_epochs[lane];
    tx.paused.emplace(ResumeState(std::move(saved)));
    if (tx.paused->has_snapshot()) {
        auto& snapshot = checkpoint(*tx.paused->impl_->snapshot);
        if (!prepare_backup(tx, snapshot, true)) {
            tx.state_transfer.reset();
            tx.kv_transfers.clear();
            if (!revoke_snapshot(*tx.paused)) {
                throw std::logic_error("failed pause snapshot could not be released");
            }
        }
    }
    note_transaction_open(ContextOperationKind::Pause);
    context_transaction_.emplace(std::move(tx));
    auto& active = *context_transaction_;
    if (active.state_transfer) { enqueue_state_backup(active); }
    enqueue_context_transfers(active);
    return true;
}

ResumeState ProgramImpl::complete_pause(ContextTransaction& tx) {
    if (!tx.paused) { throw std::logic_error("pause operation lost its durable request"); }
    if (tx.paused->has_snapshot()) {
        const auto& record = checkpoint(*tx.paused->impl_->snapshot);
        if (!tx.preserve_state_device && state_store->device_resident(record.state) &&
            !state_store->drop_device_replica(record.state)) {
            throw std::logic_error("paused state is still Device-pinned");
        }
    }
    requests[tx.lane]       = {};
    sequences[tx.lane]      = {};
    sequences[tx.lane].lane = tx.lane;
    invalidate_lane(tx.lane);
    return std::move(*tx.paused);
}
} // namespace ninfer::models::text_arch::detail
