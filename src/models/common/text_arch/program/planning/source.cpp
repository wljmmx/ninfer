#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/storage/kv_restore_estimate.h"
#include "models/common/text_arch/program/storage/checkpoint_mapping_bounds.h"
#include "ops/loop/loop_adapter.hpp"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::text_arch::detail {

bool ProgramImpl::checkpoint_matches(CheckpointHandle handle, const RequestBasePlan& base) const {
    if (!valid_checkpoint(handle) || !base.impl_ || !base.impl_->allow_prefix_reuse) {
        return false;
    }
    const auto& record = checkpoint(handle);
    // Task-65: media-span checkpoints used to resume another request's state because local
    // streamed-QSA rows were snapshotted only when the loop adapter was loaded. capture_local_stream
    // now copies the row blocks for every enabled streamed-QSA mode, so the same media-prefix
    // checkpoint restores its exact state and can be reused (verified White/cache96 after an
    // intervening text request). Keep the old task-64 rejection as an explicit opt-out for a
    // conservative deployment or a fast A/B: NINFER_VISION_PREFIX_REUSE=0 refuses checkpoints
    // whose frontier includes vision tokens (text-only prefixes remain reusable).
    bool reject_vision_span = false;
    if (const char* value = std::getenv("NINFER_VISION_PREFIX_REUSE");
        value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) == 0) {
        reject_vision_span = true;
    }
    if (base.impl_->prompt->has_media() && reject_vision_span) {
        for (const auto& item : base.impl_->prompt->vision_items) {
            if (item.token_spans.empty() ||
                record.frontier > item.token_spans.front().begin) {
                if (std::getenv("NINFER_PREFIX_MATCH_DEBUG") != nullptr) {
                    std::fprintf(stderr,
                                 "[prefix-match] refusing vision-span checkpoint frontier=%u "
                                 "first_vision_begin=%zu prompt=%zu\n",
                                 record.frontier,
                                 item.token_spans.empty()
                                     ? std::size_t{0}
                                     : static_cast<std::size_t>(item.token_spans.front().begin),
                                 base.impl_->prompt->token_ids.size());
                    std::fflush(stderr);
                }
                return false;
            }
        }
    } else if (base.impl_->prompt->has_media() &&
               std::getenv("NINFER_PREFIX_MATCH_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[prefix-match] vision-span checkpoint reuse enabled frontier=%u prompt=%zu\n",
                     record.frontier, base.impl_->prompt->token_ids.size());
        std::fflush(stderr);
    }
    if (record.frontier > base.summary().prompt_tokens ||
        record.key.identity_tag != base.impl_->prefix_identity_tag || !record.identity ||
        record.key.loop_key != base.impl_->loop_key ||
        base.impl_->prefix_digests.at(record.frontier) != record.key.digests) {
        return false;
    }
    if (base.impl_->loop_key >= 2) {
        // A T>=2 checkpoint without per-pass KV addresses cannot resume the recurrent passes;
        // refuse it as a miss rather than silently restoring pass 0 only (A).
        const auto& adapter       = ninfer::loop::loop_adapter();
        const std::size_t needed  = adapter.loaded() && adapter.active_passes >= 2
                                        ? static_cast<std::size_t>(adapter.active_passes - 1)
                                        : 0U;
        if (!record.kv || record.kv->loop_passes.size() < needed) { return false; }
    }
    const bool matched = prefix_matches(*base.impl_->prompt, record.identity->ledger,
                                        record.identity->prefix_identity, record.frontier);
    if (matched && std::getenv("NINFER_PREFIX_MATCH_DEBUG") != nullptr &&
        base.impl_->prompt->has_media()) {
        const auto& prompt = *base.impl_->prompt;
        std::fprintf(stderr,
                     "[prefix-match] prompt=%zu frontier=%u vision_items=%zu digest=%016llx%016llx "
                     "record_frontier=%u record_tokens=%zu\n",
                     prompt.token_ids.size(), record.frontier, prompt.vision_items.size(),
                     static_cast<unsigned long long>(record.key.digests[0]),
                     static_cast<unsigned long long>(record.key.digests[1]), record.frontier,
                     record.identity->ledger.size());
        for (const auto& item : prompt.vision_items) {
            std::fprintf(stderr,
                         "[prefix-match] item spans=%zu first=%zu+%zu last=%zu+%zu patches=%zu\n",
                         item.token_spans.size(),
                         item.token_spans.empty()
                             ? std::size_t{0}
                             : static_cast<std::size_t>(item.token_spans.front().begin),
                         item.token_spans.empty()
                             ? std::size_t{0}
                             : static_cast<std::size_t>(item.token_spans.front().count),
                         item.token_spans.empty()
                             ? std::size_t{0}
                             : static_cast<std::size_t>(item.token_spans.back().begin),
                         item.token_spans.empty()
                             ? std::size_t{0}
                             : static_cast<std::size_t>(item.token_spans.back().count),
                         item.patch_count);
        }
        std::fflush(stderr);
    }
    return matched;
}

std::optional<SourceCandidate>
ProgramImpl::inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> handle,
                            bool consume_source, std::span<const CheckpointHandle> private_points,
                            std::span<const CheckpointHandle> retired_points) {
    // port (sm_89): Q54. A prefix this process has never seen can still be on disk. This runs before
    // anything else because everything below is written in terms of a handle: with one, the
    // existing candidate construction, transfer planning and identity checks all apply unchanged,
    // and the disk source is indistinguishable from an in-process capture.
    //
    // A refusal is not a miss: if the tier had the block and the import declined it (a shape that
    // does not match this model, a page count that does not cover the frontier), the reason is
    // printed rather than silently treated as a cold prefix. That distinction is what separates
    // "nothing to reuse" from "reuse is broken here".
    // port (sm_89): Q54 no longer imports into a checkpoint record here.
    //
    // A record is a REFERENCE to an address space some sequence owns; an import is an OWNERSHIP
    // transfer of bytes that nothing owns yet. Expressing the second as the first required the
    // record to have no identity (so checkpoint_matches refuses it), to be unpinned (so movable
    // accepts it), and to give back a page reference it never took - three contradictions that
    // showed up one at a time as a request failing with every resource reading zero.
    //
    // The tier path now produces a TierSource and enters binding through its own door; this
    // function stays exactly what its name says, an inspection of in-process sources.
    if (!base.impl_ || (handle && !checkpoint_matches(*handle, base))) { return std::nullopt; }
    SourceCandidate candidate{.checkpoint    = handle,
                              .reused_tokens = handle ? checkpoint(*handle).frontier : 0};
    const auto& prompt       = *base.impl_->prompt;
    candidate.remaining_work = runtime::make_prefill_work(
        candidate.reused_tokens, base.summary().prompt_tokens - candidate.reused_tokens, 0, 0,
        prefill_chunk);
    for (const auto& item : prompt.vision_items) {
        if (std::any_of(item.token_spans.begin(), item.token_spans.end(), [&](const auto& span) {
                return span.begin + span.count > candidate.reused_tokens;
            })) {
            ++candidate.remaining_work.vision_items;
            candidate.remaining_work.vision_patches += item.patch_count;
        }
    }
    if (!handle) { return candidate; }
    const auto& record       = checkpoint(*handle);
    // task-60: an imported (LMCache) record's history gains a backend address on its first
    // binding, and that address is only materialized at the first prefill step. A record whose
    // address has not mapped the pages its frontier claims cannot be inspected or bound; decline
    // it as a miss instead of indexing logical_page() past the mapping (out_of_range).
    if (text_kv_addresses->mapped_pages(record.kv->text) <
        kv_pages_for_frontier(record.frontier)) {
        return std::nullopt;
    }
    if (record.kv->backend) {
        const std::uint32_t backend_frontier =
            speculative_backend == SpeculativeBackend::Mtp && record.frontier
                ? record.frontier - 1U
                : record.backend_frontier;
        if (backend_kv_addresses->mapped_pages(*record.kv->backend) <
            kv_pages_for_frontier(backend_frontier)) {
            return std::nullopt;
        }
    }
    candidate.consume_source = consume_source;
    candidate.take_private   = consume_source;
    for (const auto point : retired_points) {
        if (point == handle || !can_release_checkpoint(point)) { return std::nullopt; }
        if (std::find(candidate.retired_points.begin(), candidate.retired_points.end(), point) ==
            candidate.retired_points.end()) {
            candidate.retired_points.push_back(point);
        }
    }
    const auto retires = [&](CheckpointHandle point) {
        return std::find(candidate.retired_points.begin(), candidate.retired_points.end(), point) !=
               candidate.retired_points.end();
    };
    auto state_references = state_store->checkpoint_references(record.state);
    for (const auto point : candidate.retired_points) {
        if (checkpoint(point).state == record.state) { --state_references; }
    }
    auto occupied_states = state_store->device_occupied();
    for (std::size_t i = 0; i < candidate.retired_points.size(); ++i) {
        const auto state = checkpoint(candidate.retired_points[i]).state;
        if (std::any_of(candidate.retired_points.begin(), candidate.retired_points.begin() + i,
                        [&](auto point) { return checkpoint(point).state == state; })) {
            continue;
        }
        const auto references = static_cast<std::uint32_t>(
            std::count_if(candidate.retired_points.begin(), candidate.retired_points.end(),
                          [&](auto point) { return checkpoint(point).state == state; }));
        if (references == state_store->checkpoint_references(state) &&
            state_store->device_resident(state) &&
            state_store->can_release_after_checkpoint_references(state, references)) {
            --occupied_states;
        }
    }
    const auto& rewrite = prompt.identity.rewrite_checkpoint;
    const auto desired  = rewrite ? rewrite->recovery_frontier : base.summary().prompt_tokens;
    for (const auto point : private_points) {
        if (!valid_checkpoint(point) || retires(point) || !checkpoint_matches(point, base)) {
            continue;
        }
        const auto& kept = checkpoint(point);
        if (kept.frontier > record.frontier) { continue; }
        const bool input =
            kept.role == runtime::CheckpointRole::InputReplay &&
            (kept.frontier == desired || (point == *handle && kept.frontier >= desired));
        if (input || kept.role == runtime::CheckpointRole::LongAnchor) {
            candidate.private_points.push_back(point);
        }
    }
    const bool keep_source =
        std::find(candidate.private_points.begin(), candidate.private_points.end(), *handle) !=
        candidate.private_points.end();
    const bool consuming = candidate.consume_source;
    candidate.move_state = consuming && !keep_source && checkpoints[handle->index].pins == 0 &&
                           state_references == 1 && state_store->source_pins(record.state) == 0;
    candidate.split_state =
        !candidate.move_state && occupied_states == state_store->device_capacity() &&
        state_store->device_resident(record.state) && state_store->host_resident(record.state) &&
        state_store->source_pins(record.state) == 0;
    if (!candidate.move_state && !candidate.split_state &&
        occupied_states == state_store->device_capacity() &&
        state_store->device_resident(record.state) && state_store->source_pins(record.state) == 0 &&
        checkpoints[handle->index].pins == 0) {
        if (host_context_arena &&
            host_context_arena->can_allocate(state_images->host_layout().image_bytes)) {
            candidate.backup_state = candidate.split_state = true;
            candidate.transfers.push_back(state_transfer_requirement(
                state_images->host_layout(), runtime::ContextTransferDirection::DeviceToHost));
        } else if (consuming && state_references == 1) {
            // One physical slot cannot retain its immutable recovery image and a writer.
            // Consume this optional point while preserving its already computed execution input.
            candidate.move_state = true;
        }
    }
    const auto movable = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                             KVAddressSpaceHandle address, std::uint32_t frontier) {
        if (addresses.active(address) || checkpoints[handle->index].pins) { return false; }
        if (!addresses.can_destructive_truncate_inactive(address, frontier, true)) { return false; }
        if (frontier % kPagedKVPageSize) {
            const auto tail = addresses.logical_page(address, kv_pages_for_frontier(frontier) - 1U);
            if (pages.address_references(tail) != 1 || pages.source_pins(tail)) { return false; }
        }
        return true;
    };
    const auto backend_frontier = speculative_backend == SpeculativeBackend::Mtp
                                      ? record.frontier - 1U
                                      : record.backend_frontier;
    candidate.move_history =
        consuming &&
        movable(*text_kv_addresses, *text_kv_pages, record.kv->text, record.frontier) &&
        (!record.kv->backend ||
         movable(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend, backend_frontier));
    if (candidate.move_history) {
        for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
            const auto& slot = checkpoints[index];
            if (!slot.value || index == handle->index || slot.value->kv != record.kv ||
                retires({this, index, slot.generation})) {
                continue;
            }
            if (slot.value->frontier > record.frontier ||
                slot.value->backend_frontier > backend_frontier) {
                candidate.move_history = false;
                break;
            }
        }
    }
    if (!state_store->device_resident(record.state)) {
        candidate.transfers.push_back(state_transfer_requirement(
            state_images->host_layout(), runtime::ContextTransferDirection::HostToDevice));
    } else if (!candidate.move_state && !candidate.split_state &&
               is_masked_draft_backend(speculative_backend)) {
        candidate.transfers.push_back(state_transfer_requirement(
            state_images->host_layout(), runtime::ContextTransferDirection::DeviceToDevice, true));
    }
    // task-35: a page without a Device replica is restored either from an arena-resident Host
    // extent (contiguous extent/offset pages form one H2D run) or, when its Host replica is only
    // the spill marker, through ensure_host_resident() first: a file read into a fresh
    // single-page Host extent, then its own one-page H2D copy. plan_kv_restore_runs() segments
    // exactly like the copy path; the spilled restore leg is folded into the same HostToDevice
    // requirement as one extra page payload + one extra copy operation (TransferWork has no SSD
    // account). The restore path itself is unchanged.
    struct MissingPageFact {
        bool spilled = false;
        HostKVExtentCapability extent;
        std::uint32_t page_offset = 0;
    };
    const auto scan = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                          KVAddressSpaceHandle address, std::uint32_t frontier,
                          runtime::ContextResourceClass resource) {
        // task-60: bounded by the address's mapped pages (the guard above declines a record
        // whose address has not mapped its claimed frontier; the import tail may add a backend
        // that is still unmaterialized when the first binding happens).
        const auto count =
            bounded_page_count(kv_pages_for_frontier(frontier), addresses.mapped_pages(address));
        const auto& physical  = pages.physical_pool();
        std::uint32_t missing = 0;
        std::vector<MissingPageFact> missing_pages;
        missing_pages.reserve(count);
        TransferWork restore_work;
        for (std::uint32_t index = 0; index < count; ++index) {
            const auto page = addresses.logical_page(address, index);
            if (pages.device_resident(page)) { continue; }
            ++missing;
            if (pages.spilled(page)) {
                missing_pages.push_back(MissingPageFact{.spilled = true});
                continue;
            }
            const auto replica = pages.host_replica(page);
            missing_pages.push_back(MissingPageFact{.spilled   = false,
                                                    .extent   = replica.extent,
                                                    .page_offset = replica.page_offset});
        }
        for (const KVRestoreRun& run :
             plan_kv_restore_runs(std::span<const MissingPageFact>(missing_pages))) {
            const TransferWork work =
                kv_restore_run_work(run, physical.host_transfer_run_work(run.pages));
            restore_work.payload_bytes += work.payload_bytes;
            restore_work.copy_operations += work.copy_operations;
        }
        if (missing) {
            candidate.transfers.push_back(kv_transfer_requirement(
                resource, runtime::ContextTransferDirection::HostToDevice, missing, restore_work));
        }
        if (!candidate.move_history && frontier % kPagedKVPageSize) {
            candidate.transfers.push_back(
                kv_transfer_requirement(resource, runtime::ContextTransferDirection::DeviceToDevice,
                                        1, physical.device_copy_work(1)));
        }
    };
    scan(*text_kv_addresses, *text_kv_pages, record.kv->text, record.frontier,
         runtime::ContextResourceClass::MainKV);
    if (record.kv->backend) {
        const auto frontier = speculative_backend == SpeculativeBackend::Mtp && record.frontier
                                  ? record.frontier - 1U
                                  : record.backend_frontier;
        scan(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend, frontier,
             runtime::ContextResourceClass::BackendKV);
    }
    return candidate;
}
} // namespace ninfer::models::text_arch::detail
