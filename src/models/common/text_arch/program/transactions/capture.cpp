#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/storage/checkpoint_tier_adapter.h"
#include "core/device.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/text_arch/state/qsa_stream_runtime.h"

#include <algorithm>
#include <span>
#include <stdexcept>

namespace ninfer::models::text_arch::detail {
namespace {
bool has_role(const CaptureGroup& group, runtime::CheckpointRole role) {
    return std::find(group.roles.begin(), group.roles.end(), role) != group.roles.end();
}
// NINFER_CAPTURE_SKIP_PROBE: say why an optional capture was NOT made. Every skip below is silent
// unless this is set (the default path is unchanged and prints nothing); a missing checkpoint is
// otherwise indistinguishable from a request that never asked for one.
bool capture_skip_probe_on() noexcept {
    static const bool on = std::getenv("NINFER_CAPTURE_SKIP_PROBE") != nullptr;
    return on;
}
} // namespace

CaptureReservation::~CaptureReservation() {
    if (!owner) { return; }
    if (owner->state_store->valid(state) && !owner->state_store->release(state)) {
        std::terminate();
    }
    for (const auto& [handle, role] : points) { owner->checkpoints[handle.index].reserved = false; }
}

bool ProgramImpl::reclaim_capture_reservation(runtime::ContextResourceUsage shortage) {
    for (auto& request : requests) {
        const auto& ticket = request.capture_reservation;
        if (!ticket) { continue; }
        const bool relevant =
            (shortage.state_slots && state_store->device_resident(ticket->state)) ||
            (shortage.host_bytes && ticket->host) ||
            (shortage.main_kv_pages && ticket->main_tail && ticket->main_tail->pages()) ||
            (shortage.backend_kv_pages && ticket->backend_tail && ticket->backend_tail->pages());
        if (relevant) {
            request.capture_reservation.reset();
            return true;
        }
    }
    return false;
}

bool ProgramImpl::reserve_capture_destination(std::uint32_t lane, std::uint32_t frontier) {
    auto& request = requests[lane];
    if (request.capture_reservation) { return request.capture_reservation->frontier == frontier; }
    if (request.next_capture >= request.capture_groups.size()) { return false; }
    const auto& group = request.capture_groups[request.next_capture];
    if (group.frontier != frontier) { return false; }
    auto ticket      = std::make_unique<CaptureReservation>();
    ticket->owner    = this;
    ticket->frontier = frontier;
    ticket->points.reserve(group.roles.size());
    for (const auto role : group.roles) {
        const auto point = reserve_checkpoint();
        if (!point) {
            if (capture_skip_probe_on()) {
                std::fprintf(stderr,
                             "[capture-skip] reserve_checkpoint failed | lane=%u frontier=%u "
                             "role=%d points=%zu\n",
                             lane, frontier, static_cast<int>(role), ticket->points.size());
                std::fflush(stderr);
            }
            if (role == runtime::CheckpointRole::SharedPrefix && !ticket->points.empty()) {
                continue;
            }
            return false;
        }
        ticket->points.emplace_back(*point, role);
    }
    auto destination = state_store->reserve_destination();
    if (!destination && host_context_arena) {
        ticket->host = host_context_arena->allocate(state_images->host_layout().image_bytes);
        if (ticket->host) { destination = state_store->reserve_logical_destination(); }
    }
    if (!destination) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] no state destination | lane=%u frontier=%u device=%u/%u "
                         "logical=%u host_arena=%d\n",
                         lane, frontier, state_store->device_occupied(),
                         state_store->device_capacity(), state_store->capacity(),
                         host_context_arena ? 1 : 0);
            std::fflush(stderr);
        }
        return false;
    }
    ticket->state = *destination;
    const auto shared =
        std::find_if(ticket->points.begin(), ticket->points.end(), [](const auto& point) {
            return point.second == runtime::CheckpointRole::SharedPrefix;
        });
    if (shared != ticket->points.end()) {
        const auto main_tail_pages = frontier % kPagedKVPageSize ? 1U : 0U;
        const auto backend_frontier =
            speculative_backend == SpeculativeBackend::Mtp ? frontier - 1U : frontier;
        const auto backend_tail_pages =
            backend_kv_pages && backend_frontier % kPagedKVPageSize ? 1U : 0U;
        if (main_tail_pages) {
            ticket->main_tail = text_kv_pages->physical_pool().reserve(main_tail_pages);
        }
        if (backend_tail_pages) {
            ticket->backend_tail = backend_kv_pages->physical_pool().reserve(backend_tail_pages);
        }
        if ((main_tail_pages && !ticket->main_tail) ||
            (backend_tail_pages && !ticket->backend_tail)) {
            if (capture_skip_probe_on()) {
                std::fprintf(stderr,
                             "[capture-skip] shard tail reserve failed, SharedPrefix dropped | "
                             "lane=%u frontier=%u main_tail=%d backend_tail=%d\n",
                             lane, frontier, ticket->main_tail ? 1 : 0,
                             ticket->backend_tail ? 1 : 0);
                std::fflush(stderr);
            }
            // The private recovery point has no independent KV snapshot requirement.
            checkpoints[shared->first.index].reserved = false;
            ticket->points.erase(shared);
            ticket->main_tail.reset();
            ticket->backend_tail.reset();
            if (ticket->points.empty()) { return false; }
        }
    }
    if (capture_skip_probe_on()) {
        std::fprintf(stderr,
                     "[capture-plan] reserved | lane=%u frontier=%u points=%zu host_state=%d "
                     "device=%u/%u\n",
                     lane, frontier, ticket->points.size(), ticket->host.has_value() ? 1 : 0,
                     state_store->device_occupied(), state_store->device_capacity());
        std::fflush(stderr);
    }
    request.capture_reservation = std::move(ticket);
    return true;
}

std::optional<CapturePreparation> ProgramImpl::prepare_capture(SequenceHandle handle) {
    if (!valid_sequence(handle)) { throw std::logic_error("capture has a stale lane"); }
    const auto lane = ContractAccess::lane(handle).value;
    auto& request   = requests[lane];
    if (!request.base->capture_backing || !request.permit) { return std::nullopt; }
    if (request.recovery) {
        // Recovery owns enough resources to regain old progress and execute new work.
        // Optional saves cannot add a State/COW requirement to that finite guarantee.
        request.capture_reservation.reset();
        while (request.next_capture < request.capture_groups.size() &&
               request.capture_groups[request.next_capture].frontier <=
                   request.permit->main_frontier) {
            ++request.next_capture;
        }
        return std::nullopt;
    }
    if (request.capture_reservation) {
        return CapturePreparation{.frontier = request.capture_reservation->frontier,
                                  .reserved = true};
    }
    const auto cursor =
        request.lifecycle == Lifecycle::Replaying ? request.replay_cursor : request.prefill->cursor;
    while (request.next_capture < request.capture_groups.size()) {
        const auto frontier = request.capture_groups[request.next_capture].frontier;
        if (frontier <= cursor) {
            ++request.next_capture;
            continue;
        }
        if (frontier > request.permit->main_frontier) { return std::nullopt; }
        if (reserve_capture_destination(lane, frontier)) {
            return CapturePreparation{.frontier = frontier, .reserved = true};
        }
        CapturePreparation result{.frontier = frontier};
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] prepare_capture could not reserve | lane=%u cursor=%u "
                         "frontier=%u permit_frontier=%u device=%u/%u\n",
                         lane, cursor, frontier, request.permit->main_frontier,
                         state_store->device_occupied(), state_store->device_capacity());
            std::fflush(stderr);
        }
        if (state_store->device_occupied() == state_store->device_capacity()) {
            result.shortage.state_slots = 1;
            result.host_bytes           = state_images->host_layout().image_bytes;
        }
        const auto& group = request.capture_groups[request.next_capture];
        const bool private_point =
            std::any_of(group.roles.begin(), group.roles.end(),
                        [](auto role) { return role != runtime::CheckpointRole::SharedPrefix; });
        if (!private_point) {
            result.shortage.main_kv_pages =
                frontier % kPagedKVPageSize && !text_kv_pages->physical_pool().available_pages()
                    ? 1U
                    : 0U;
            const auto backend =
                speculative_backend == SpeculativeBackend::Mtp ? frontier - 1U : frontier;
            if (backend_kv_pages) {
                result.shortage.backend_kv_pages =
                    backend % kPagedKVPageSize &&
                            !backend_kv_pages->physical_pool().available_pages()
                        ? 1U
                        : 0U;
            }
        }
        return result;
    }
    return std::nullopt;
}

void ProgramImpl::prepare_capture_boundary(std::uint32_t lane) {
    while (const auto prepared = prepare_capture(sequence_handle(lane))) {
        if (prepared->reserved) { return; }
        if (capture_skip_probe_on()) {
            auto& request = requests[lane];
            std::fprintf(stderr,
                         "[capture-skip] boundary skipped frontier=%u | lane=%u cursor=%zu "
                         "next=%zu groups=%zu\n",
                         prepared->frontier, lane,
                         request.prefill ? request.prefill->cursor : std::size_t{0},
                         request.next_capture, request.capture_groups.size());
            std::fflush(stderr);
        }
        // Direct Native callers can omit optional saving; Engine handles admission before
        // advancing. Unavailable optional splits never change required identity boundaries.
        skip_capture(sequence_handle(lane));
    }
}

void ProgramImpl::skip_capture(SequenceHandle handle) {
    if (!valid_sequence(handle)) { throw std::logic_error("capture has a stale lane"); }
    auto& request = requests[ContractAccess::lane(handle).value];
    request.capture_reservation.reset();
    if (!request.capture_pending) {
        if (request.next_capture < request.capture_groups.size()) { ++request.next_capture; }
        return;
    }
    request.capture_pending = false;
    ++request.next_capture;
    if (request.lifecycle != Lifecycle::Replaying && request.prefill &&
        request.prefill->cursor == request.prefill->prompt_tokens) {
        request.prefill.reset();
    }
}

bool ProgramImpl::capture_is_input(SequenceHandle handle) const {
    if (!valid_sequence(handle)) { throw std::logic_error("capture has a stale lane"); }
    const auto& request = requests[ContractAccess::lane(handle).value];
    if (request.next_capture >= request.capture_groups.size()) { return false; }
    const auto& group = request.capture_groups[request.next_capture];
    return has_role(group, runtime::CheckpointRole::InputReplay) &&
           (request.capture_pending ||
            (request.permit && group.frontier <= request.permit->main_frontier));
}

bool ProgramImpl::start_capture(SequenceHandle handle) {
    if (context_transaction_ || pending_transaction_) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr, "[capture-skip] start_capture busy transaction\n");
            std::fflush(stderr);
        }
        return false;
    }
    if (!valid_sequence(handle)) { throw std::logic_error("capture has a stale lane"); }
    const auto lane = ContractAccess::lane(handle).value;
    auto& request   = requests[lane];
    auto& state     = sequences[lane];
    if (!request.capture_pending || request.next_capture >= request.capture_groups.size()) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] start_capture not pending | lane=%u pending=%d "
                         "next=%zu groups=%zu\n",
                         lane, request.capture_pending ? 1 : 0, request.next_capture,
                         request.capture_groups.size());
            std::fflush(stderr);
        }
        return false;
    }
    if (state.state.fork_pending || state.state.read != state.state.write) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] start_capture state busy/aliased | lane=%u fork_pending=%d "
                         "read_eq_write=%d\n",
                         lane, state.state.fork_pending ? 1 : 0,
                         state.state.read == state.state.write ? 1 : 0);
            std::fflush(stderr);
        }
        return false;
    }
    const auto frontier = request.capture_groups[request.next_capture].frontier;
    if (frontier != state.text_kv_valid || !state.tail_hidden_valid) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] start_capture frontier mismatch | lane=%u frontier=%u "
                         "text_kv_valid=%u tail_hidden_valid=%d\n",
                         lane, frontier, state.text_kv_valid, state.tail_hidden_valid ? 1 : 0);
            std::fflush(stderr);
        }
        return false;
    }
    // appendix FO: a SharedPrefix checkpoint is made by forking the WHOLE prompt into a fresh
    // address, so it needs every prefix page resident. On a long prompt the eviction contract has
    // already given those pages back, so the capture cannot be made at all: decline it through the
    // engine's own path instead of letting the view guard throw and fail the request. The request
    // keeps its own KV, and a later request that extends it re-prefills - the contract's cost, paid
    // per request, not an error. Checked BEFORE anything is reserved, so the decline is clean.
    // appendix HT: decided BEFORE the protection exists (it is established at :261/266, immediately
    // before the view is exported), so the checkpoint requirement cannot be part of this test -
    // requiring it here declined every first SharedPrefix capture (appendix HS). `forkable` keeps the
    // committed frontier and every per-page condition, so a prefix whose pages the contract gave back
    // still declines cleanly, which is the behaviour appendix FO asks for.
    const bool shared_prefix = has_role(request.capture_groups[request.next_capture],
                                        runtime::CheckpointRole::SharedPrefix);
    const bool text_forkable =
        text_kv_addresses->active_prefix_view_forkable(state.kv->text, frontier);
    const bool backend_forkable =
        !state.kv->backend || backend_kv_valid(state) == 0 ||
        backend_kv_addresses->active_prefix_view_forkable(*state.kv->backend,
                                                          backend_kv_valid(state));
    if (shared_prefix && (!text_forkable || !backend_forkable)) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] start_capture not forkable | lane=%u frontier=%u "
                         "text=%d backend=%d text_committed=%u text_active=%d text_valid=%u\n",
                         lane, frontier, text_forkable ? 1 : 0, backend_forkable ? 1 : 0,
                         text_kv_addresses->committed_frontier(state.kv->text),
                         text_kv_addresses->active(state.kv->text) ? 1 : 0, state.text_kv_valid);
            if (!text_forkable) {
                const std::uint32_t pages =
                    static_cast<std::uint32_t>((frontier + kPagedKVPageSize - 1) / kPagedKVPageSize);
                for (std::uint32_t i = 0; i < pages; ++i) {
                    const auto page = text_kv_addresses->logical_page(state.kv->text, i);
                    const std::uint32_t required =
                        i < frontier / kPagedKVPageSize ? kPagedKVPageSize
                                                         : frontier % kPagedKVPageSize;
                    const bool dev      = text_kv_pages->device_resident(page);
                    const auto columns  = text_kv_pages->committed_columns(page);
                    const bool pin      = text_kv_pages->can_pin_source(page);
                    const bool act      = text_kv_pages->can_pin_active_source(page);
                    const bool retain   = text_kv_pages->can_retain_reference(page, false);
                    if (!dev || columns < required || (!pin && !act) || (required == kPagedKVPageSize && !retain)) {
                        std::fprintf(stderr,
                                     "[capture-skip]   page %u: device=%d committed=%u want=%u "
                                     "pin_source=%d pin_active=%d retain=%d\n",
                                     i, dev ? 1 : 0, columns, required, pin ? 1 : 0,
                                     act ? 1 : 0, retain ? 1 : 0);
                    }
                }
            }
            std::fflush(stderr);
        }
        // C2 262k (auto eviction on): the eviction contract has demoted the prefix pages outside
        // its 4-page window to Host, so the SharedPrefix fork (which needs every page Device
        // resident) is refused. With the external tier sidecars enabled (NINFER_TIER_PLE=1)
        // degrade the group to its private InputReplay point instead of dropping the whole
        // capture: that point reuses the request's own KV address (no fork), and the external
        // cache can still be published from it. This mirrors the existing degradations above
        // (reserve_checkpoint / tail reserve failures). Env off keeps the historical skip.
        if (!tier_ple_payload_enabled()) {
            skip_capture(handle);
            return false;
        }
        auto& reservation = *request.capture_reservation;
        const auto shared_point =
            std::find_if(reservation.points.begin(), reservation.points.end(), [](const auto& p) {
                return p.second == runtime::CheckpointRole::SharedPrefix;
            });
        if (shared_point != reservation.points.end()) {
            checkpoints[shared_point->first.index].reserved = false;
            reservation.points.erase(shared_point);
            reservation.main_tail.reset();
            reservation.backend_tail.reset();
            if (capture_skip_probe_on()) {
                std::fprintf(stderr,
                             "[capture-skip] SharedPrefix dropped (not forkable) | lane=%u "
                             "frontier=%u remaining_points=%zu\n",
                             lane, frontier, reservation.points.size());
            }
            if (reservation.points.empty()) {
                skip_capture(handle);
                return false;
            }
            // Continue below without the shared role: its capture path is selected from the
            // points actually carried, not from the plan's role list.
        } else {
            skip_capture(handle);
            return false;
        }
    }
    if (!reserve_capture_destination(lane, frontier)) {
        if (capture_skip_probe_on()) {
            std::fprintf(stderr,
                         "[capture-skip] start_capture destination reserve failed | lane=%u "
                         "frontier=%u\n",
                         lane, frontier);
            std::fflush(stderr);
        }
        return false;
    }
    auto ticket = std::move(request.capture_reservation);
    ContextTransaction tx;
    tx.kind           = ContextOperationKind::Capture;
    tx.lane           = lane;
    tx.epoch          = lane_epochs[lane];
    tx.capture_points = std::move(ticket->points);
    tx.reuse_frontier = frontier;
    tx.backend_frontier =
        speculative_backend == SpeculativeBackend::Mtp ? frontier - 1U : backend_kv_valid(state);
    tx.reserved_state     = ticket->state;
    const bool host_state = ticket->host.has_value();
    ticket->owner         = nullptr;
    note_transaction_open(ContextOperationKind::Capture);
    context_transaction_.emplace(std::move(tx));
    auto& operation = *context_transaction_;
    try {
        const bool shared =
            std::any_of(operation.capture_points.begin(), operation.capture_points.end(),
                        [](const auto& point) {
                            return point.second == runtime::CheckpointRole::SharedPrefix;
                        });
        if (shared) {
            auto main = text_kv_addresses->create_inactive();
            if (!main) {
                abort_context();
                return false;
            }
            operation.reserved_kv = SequenceKVBundle{.text = *main};
            if (state.kv->backend) {
                const auto backend = backend_kv_addresses->create_inactive();
                if (!backend) {
                    abort_context();
                    return false;
                }
                operation.reserved_kv->backend = *backend;
            }
            operation.binding_history          = std::make_shared<KVHistory>();
            operation.binding_history->text    = *main;
            operation.binding_history->backend = operation.reserved_kv->backend;
            // Reserve the protected range before exporting an external view. Abort restores
            // the surviving private requirements; the directory and writer remain in place.
            text_kv_addresses->set_checkpoint_requirement(state.kv->text, frontier);
            ticket->main_tail.reset();
            operation.text_view.emplace(
                text_kv_addresses->prepare_active_prefix_view(state.kv->text, *main, frontier));
            // Loop: the shared-prefix checkpoint owns its own pass>=1 KV runs, fed by the same
            // active-prefix-view machinery as pass 0. Without them a shorter T>=2 request could
            // never see the recurrent-pass KV of its cached prefix.
            operation.loop_views.resize(state.kv->loop_passes.size());
            operation.binding_history->loop_passes.reserve(state.kv->loop_passes.size());
            for (std::size_t pass = 0; pass < state.kv->loop_passes.size(); ++pass) {
                auto extra = text_kv_addresses->create_inactive();
                if (!extra) {
                    abort_context();
                    return false;
                }
                operation.binding_history->loop_passes.push_back(*extra);
                text_kv_addresses->set_checkpoint_requirement(state.kv->loop_passes[pass],
                                                              frontier);
                operation.loop_views[pass].emplace(text_kv_addresses->prepare_active_prefix_view(
                    state.kv->loop_passes[pass], *extra, frontier));
            }
            if (state.kv->backend && operation.backend_frontier) {
                backend_kv_addresses->set_checkpoint_requirement(*state.kv->backend,
                                                                 operation.backend_frontier);
                ticket->backend_tail.reset();
                operation.backend_view.emplace(backend_kv_addresses->prepare_active_prefix_view(
                    *state.kv->backend, *operation.reserved_kv->backend,
                    operation.backend_frontier));
            }
        }
        state_store->freeze(state.state.read);
        if (host_state) {
            ticket->host.reset();
            auto transfer = state_store->reserve_device_to_host(state.state.read);
            if (!transfer) { throw std::logic_error("capture lost its reserved Host state space"); }
            operation.state_transfer.emplace(std::move(*transfer));
        }
        context_source_ready_.record(device.stream);
        context_source_ready_.wait(device.transfer_stream);
        if (operation.state_transfer) {
            enqueue_state_backup(operation);
        } else if (is_masked_draft_backend(speculative_backend)) {
            copy_local_for_context(operation, state_store->physical_slot(state.state.read),
                                   state_store->physical_slot(*operation.reserved_state));
        }
        const auto copy = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                              const auto& view, runtime::ContextResourceClass resource) {
            if (view && view->needs_tail_copy()) {
                copy_context_tail(operation, pages, addresses.active_prefix_view_tail_source(*view),
                                  addresses.active_prefix_view_tail_destination(*view), resource);
            }
        };
        copy(*text_kv_addresses, *text_kv_pages, operation.text_view,
             runtime::ContextResourceClass::MainKV);
        for (std::size_t pass = 0; pass < operation.loop_views.size(); ++pass) {
            copy(*text_kv_addresses, *text_kv_pages, operation.loop_views[pass],
                 runtime::ContextResourceClass::MainKV);
        }
        if (backend_kv_pages) {
            copy(*backend_kv_addresses, *backend_kv_pages, operation.backend_view,
                 runtime::ContextResourceClass::BackendKV);
        }
        enqueue_context_transfers(operation);
        return true;
    } catch (...) {
        abort_context();
        throw;
    }
}

void ProgramImpl::publish_capture(ContextTransaction& tx) {
    auto& state             = sequences[tx.lane];
    auto& request           = requests[tx.lane];
    const auto& group       = request.capture_groups[request.next_capture];
    const auto source_state = state.state.read;
    if (tx.text_view) {
        text_kv_addresses->commit_active_prefix_view(std::move(*tx.text_view));
        for (auto& view : tx.loop_views) {
            if (view) { text_kv_addresses->commit_active_prefix_view(std::move(*view)); }
        }
        if (tx.backend_view) {
            backend_kv_addresses->commit_active_prefix_view(std::move(*tx.backend_view));
        }
        tx.binding_history->owner = this;
        tx.reserved_kv.reset();
    }
    std::shared_ptr<const ::ninfer::models::ple::PleSlotSnapshot> ple_snapshot;
    if (ple != nullptr && ple->present()) {
        ple_snapshot = std::make_shared<::ninfer::models::ple::PleSlotSnapshot>(
            ple->stage().export_slot(static_cast<std::int32_t>(tx.lane), device.execution_view()));
    }
    // Local checkpoints also carry the QSA per-slot tail (outside StateImage). Without it a T1
    // cache hit whose base slot was reused by an intervening T2 request resumed a stale tail and
    // produced 83349930 instead of the stock 4a66... hit output.
    std::vector<std::byte> local_qsa_tail;
    if (decoder != nullptr && state_store->device_resident(source_state)) {
        const std::size_t bytes = decoder->text_kv.qsa_tail_slot_bytes();
        if (bytes != 0) {
            local_qsa_tail.resize(bytes);
            decoder->text_kv.copy_qsa_tail_slot_to(state_store->physical_slot(source_state),
                                                   local_qsa_tail.data(), device.transfer_stream);
            if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                local_qsa_tail.clear();
            }
        }
    }
    if (std::getenv("NINFER_LOOP_PROBE") != nullptr) {
        std::fprintf(stderr,
                     "[loop-tail] capture lane=%u frontier=%u state_device=%d qsa_bytes=%zu\n",
                     unsigned(tx.lane), tx.reuse_frontier,
                     state_store->device_resident(source_state) ? 1 : 0, local_qsa_tail.size());
        std::fflush(stderr);
    }
    const auto capture_local_stream =
        [&](std::uint32_t frontier,
            const std::shared_ptr<KVHistory>& history) -> std::shared_ptr<const LocalQsaStreamSidecar> {
        if (!ninfer::loop::loop_adapter().loaded() || decoder == nullptr || !history) {
            return nullptr;
        }
        auto* stream = decoder->text_kv.qsa_stream_runtime();
        if (stream == nullptr || !stream->enabled() || frontier == 0) { return nullptr; }
        const std::uint32_t blocks = (frontier + 3U) / 4U;
        if (blocks > static_cast<std::uint32_t>(stream->blocks_per_row())) { return nullptr; }
        const std::size_t passes = 1U + history->loop_passes.size();
        auto sidecar = std::make_shared<LocalQsaStreamSidecar>();
        sidecar->blocks = blocks;
        sidecar->kv.resize(passes);
        sidecar->index.resize(passes);
        for (std::size_t pass = 0; pass < passes; ++pass) {
            const std::uint32_t row =
                static_cast<std::uint32_t>(tx.lane) +
                static_cast<std::uint32_t>(pass * max_concurrency);
            sidecar->kv[pass].resize(stream->checkpoint_row_kv_bytes(blocks));
            stream->copy_checkpoint_row_kv_to(row, blocks, sidecar->kv[pass].data());
            sidecar->index[pass].resize(stream->checkpoint_row_index_bytes(blocks));
            stream->copy_checkpoint_row_index_to(row, blocks, sidecar->index[pass].data(),
                                                  device.transfer_stream);
        }
        if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) { return nullptr; }
        return sidecar;
    };
    std::shared_ptr<const LocalLoopStateSidecar> local_loop_state;
    const auto& loop_now = ninfer::loop::loop_adapter();
    if (loop_now.loaded() && loop_now.active_passes >= 2 && decoder != nullptr && state.kv &&
        !state.kv->loop_passes.empty() && state_store->device_resident(source_state)) {
        const std::size_t passes = 1U + state.kv->loop_passes.size();
        const std::size_t total_slots = static_cast<std::size_t>(state_images->slot_count());
        const std::size_t layout_passes = static_cast<std::size_t>(loop_now.num_passes);
        if (passes == static_cast<std::size_t>(loop_now.active_passes) && total_slots != 0 &&
            layout_passes != 0 && total_slots % layout_passes == 0) {
            const std::size_t base_slots = total_slots / layout_passes;
            const std::size_t base =
                static_cast<std::size_t>(state_store->physical_slot(source_state));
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
                        slot, text_arch::HostStateImageView{sidecar->passes[pass - 1U].data(), &layout},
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
    for (const auto& [handle, role] : tx.capture_points) {
        state_store->retain_checkpoint_reference(source_state);
        checkpoints[handle.index].value = CheckpointState{
            .kv    = role == runtime::CheckpointRole::SharedPrefix ? tx.binding_history : state.kv,
            .role  = role,
            .state = source_state,
            .identity          = group.identity,
            .key               = group.key,
            .frontier          = tx.reuse_frontier,
            .backend_frontier  = tx.backend_frontier,
            .rope_delta        = state.rope_delta,
            .tail_hidden_valid = true,
            .ple               = ple_snapshot};
        checkpoints[handle.index].value->qsa_tail = local_qsa_tail;
        checkpoints[handle.index].value->local_qsa_stream =
            capture_local_stream(checkpoints[handle.index].value->frontier,
                                 checkpoints[handle.index].value->kv);
        checkpoints[handle.index].value->local_loop_state = local_loop_state;
        checkpoints[handle.index].reserved = false;
    }
    // port (sm_89): Q54. This is the moment the content is in place - the loop above gave every
    // point its KV reference, its state slot and its frontier - so it is the only correct place to
    // hand a finished checkpoint to the third tier. Doing it earlier would store a record whose
    // pages are not yet committed; doing it later would store one that a later request may have
    // already replaced.
    //
    // Once per capture, not once per point: the points of a group share one KV run and one state
    // image, so writing each of them would store the same bytes two or three times.
    // Same PLE contract as tier_open: a block whose state image cannot carry the n-gram history must
    // never be written, or a later process reopens it and refuses the request. The store is the only
    // writer, so skipping it here keeps a shared tier directory clean for the models that can use it.
    const bool ple_history = ple != nullptr && ple->present();
    // NINFER_TIER_PLE=1: the payload now carries the PLE n-gram history (optional third span), so
    // the third tier may store a Qwen4Exp checkpoint. Default off keeps the measured behaviour:
    // a PLE model does not write a block a reader would have to refuse.
    const bool tier_ple_ok = !ple_history || tier_ple_payload_enabled();
    if (kv_tier != nullptr && tier_ple_ok && !tx.capture_points.empty() && tx.reuse_frontier > 0 &&
        request.base && request.base->prompt && !request.base->prompt->token_ids.empty()) {
        const auto handle = tx.capture_points.front().first;
        // port (sm_89): keyed by the whole prompt, not by the frontier. A reader only has a prompt,
        // so a key that encodes the capture point is unfindable from it - measured as a store at
        // frontier=296 next to a lookup over 303 tokens, which is a miss by construction. The
        // frontier still travels inside the payload, where it says how much of that prompt the KV
        // run actually covers.
        const auto& prompt_ids = request.base->prompt->token_ids;
        const auto key         = core::KvBlockKey{core::kv_hash_tokens_loop(
                                                       prompt_ids, request.base->loop_key),
                                          static_cast<std::uint32_t>(prompt_ids.size())};
        if (const auto kv = export_checkpoint(handle)) {
            if (const auto state_export = export_state(handle)) {
                if (std::getenv("NINFER_KVT_DEBUG") != nullptr) {
                    std::fprintf(stderr,
                                 "[kvt-debug] store request_frontier=%u kv_frontier=%u pages=%u "
                                 "state_valid=%u state_bytes=%llu prompt=%zu\n",
                                 tx.reuse_frontier, kv->frontier, kv->page_count,
                                 state_export->valid_tokens,
                                 static_cast<unsigned long long>(state_export->image_bytes),
                                 request.base->prompt->token_ids.size());
                    std::fflush(stderr);
                }
                if (std::getenv("NINFER_TIER_HASH_PROBE") != nullptr) {
                    const auto hash_of = [](const std::vector<std::byte>& bytes) {
                        return core::tier_hash_bytes(
                            std::span<const std::byte>(bytes.data(), bytes.size()));
                    };
                    const std::uint64_t ple_hash =
                        state_export->ple ? hash_of(state_export->ple->history) : 0ULL;
                    std::fprintf(stderr,
                                 "[tier-hash] store frontier=%u kv=%016llx state=%016llx "
                                 "qsa=%016llx/%zu qsa_index=%016llx/%zu ple=%016llx/%zu "
                                 "stream_kv=%016llx/%zu stream_index=%016llx/%zu\n",
                                 kv->frontier, hash_of(kv->kv_bytes), hash_of(state_export->bytes),
                                 hash_of(state_export->qsa_tail), state_export->qsa_tail.size(),
                                 hash_of(kv->qsa_index), kv->qsa_index.size(), ple_hash,
                                 state_export->ple ? state_export->ple->history.size() : 0U,
                                 hash_of(kv->qsa_stream_kv), kv->qsa_stream_kv.size(),
                                 hash_of(kv->qsa_stream_index), kv->qsa_stream_index.size());
                    std::fflush(stderr);
                }
                if (tier_store_export(*kv_tier, key, *kv, *state_export)) {
                    std::fprintf(stderr,
                                 "[kvt] stored key=%016llx/%u frontier=%u pages=%u bytes=%zu\n",
                                 static_cast<unsigned long long>(key.hash), key.tokens,
                                 kv->frontier, kv->page_count, kv->kv_bytes.size());
                    std::fflush(stderr);
                    // port (sm_89): Q54's prefix index. The block above is named by the whole
                    // prompt, so only a request with this exact prompt can name it. The note
                    // records the identity digest at the frontier the payload actually covers,
                    // which is what a LONGER request with the same prefix needs: it walks its own
                    // digests against the notes and finds this block through block_hash/tokens.
                    // The digest already exists - plan_request computed one per frontier - so
                    // this costs no hashing. Same block key means the sidecar is rewritten with
                    // each store, never accumulated against stale bytes.
                    if (kv->frontier != 0 && kv->frontier <= request.base->prefix_digests.size()) {
                        core::KvTierPrefixNote note;
                        note.block_hash    = key.hash;
                        note.block_tokens  = key.tokens;
                        note.frontier      = kv->frontier;
                        note.identity_tag  = request.base->prefix_identity_tag;
                        note.loop_key      = request.base->loop_key;
                        const auto digest  = request.base->prefix_digests.at(kv->frontier);
                        note.digest_a      = digest[0];
                        note.digest_b      = digest[1];
                        ninfer::core::fingerprint::CheckpointFingerprint print;
                        host_state_fingerprint(print);
                        const auto encoded = ninfer::core::fingerprint::encode(print);
                        std::copy(encoded.begin(), encoded.end(), note.fingerprint.begin());
                        if (kv_tier->note_prefix(note)) {
                            std::fprintf(stderr,
                                         "[kvt] indexed block=%016llx/%u frontier=%u "
                                         "digest=%016llx%016llx\n",
                                         static_cast<unsigned long long>(note.block_hash),
                                         note.block_tokens, note.frontier,
                                         static_cast<unsigned long long>(note.digest_a),
                                         static_cast<unsigned long long>(note.digest_b));
                            std::fflush(stderr);
                        }
                    }
                }
            }
        }
    }
    if (state_store->residency(*tx.reserved_state) == StateReplicaResidency::None) {
        state_store->split_device_replica_identity(source_state, *tx.reserved_state);
        state.state = {.read = *tx.reserved_state, .write = *tx.reserved_state};
    } else {
        ++tx.operations.state_forks;
        (void)state_store->begin_fork(source_state, *tx.reserved_state);
        state.state = {
            .read         = source_state,
            .write        = *tx.reserved_state,
            .fork_pending = true,
        };
    }
    tx.reserved_state.reset();
    refresh_history_requirements(state.kv);
    refresh_state_views(state);
    skip_capture(sequence_handle(tx.lane));
}

} // namespace ninfer::models::text_arch::detail
