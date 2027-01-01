#include "core/lmcache_spec_records.h"
#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"
#include "models/common/text_arch/program/planning/startup.h"
#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/state/decoder_state.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/tier0_vocab.h"
#include "runtime/engine/recapture_host_gate.h"
#include "ops/loop/loop_adapter.hpp"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ninfer::models::text_arch {

namespace {

thread_local std::uint64_t pending_tree16_scratch_headroom_bytes = 0;

// task-70: CUDA keeps freed blocks from graph capture in a graph memory pool. Repeated
// StateImage shrink/grow recaptures in the first C8 cycle left ~87 MiB of unused pooled graph
// memory, making the second grow4->8 miss its free-memory budget. Trim only blocks not in use by
// a live graph; this never releases a executing/scheduled graph allocation.
void trim_cuda_graph_memory_and_log(int device, const char* where) noexcept {
    std::uint64_t reserved_before = 0;
    std::uint64_t used_before = 0;
    std::uint64_t reserved_after = 0;
    std::uint64_t used_after = 0;
    const cudaError_t attr_before = cudaDeviceGetGraphMemAttribute(
        device, cudaGraphMemAttrReservedMemCurrent, &reserved_before);
    if (attr_before == cudaSuccess) {
        (void)cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrUsedMemCurrent, &used_before);
    }
    const cudaError_t trimmed = cudaDeviceGraphMemTrim(device);
    const cudaError_t attr_after = cudaDeviceGetGraphMemAttribute(
        device, cudaGraphMemAttrReservedMemCurrent, &reserved_after);
    if (attr_after == cudaSuccess) {
        (void)cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrUsedMemCurrent, &used_after);
    }
    if (trimmed == cudaSuccess) {
        std::fprintf(stderr,
                     "[cuda-graph-mem] trim (%s): reserved %.1f -> %.1f MiB, used %.1f -> %.1f MiB\n",
                     where, static_cast<double>(reserved_before) / 1048576.0,
                     static_cast<double>(reserved_after) / 1048576.0,
                     static_cast<double>(used_before) / 1048576.0,
                     static_cast<double>(used_after) / 1048576.0);
    } else if (trimmed != cudaSuccess) {
        std::fprintf(stderr, "[cuda-graph-mem] trim (%s) unavailable/failed: %s\n", where,
                     cudaGetErrorName(trimmed));
    }
    if (trimmed != cudaSuccess || attr_before != cudaSuccess || attr_after != cudaSuccess) {
        (void)cudaGetLastError();
    }
    std::fflush(stderr);
}

} // namespace


SequencePlan::SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlan::SequencePlan(SequencePlan&&) noexcept = default;

SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;

SequencePlan::~SequencePlan() = default;

std::uint32_t SequencePlan::capacity() const noexcept {
    return impl_ != nullptr ? impl_->capacity : 0;
}

std::uint32_t SequencePlan::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

std::uint32_t SequencePlan::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->max_concurrency : 0;
}

std::size_t SequencePlan::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

std::size_t SequencePlan::kv_payload_bytes() const noexcept {
    return impl_ != nullptr ? impl_->persistent.kv_payload_bytes : 0;
}

std::size_t SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->workspace.capacity : 0;
}

std::size_t SequencePlan::host_capacity_bytes() const noexcept {
    return impl_ ? impl_->context_cache.host_capacity_bytes.value_or(0) : 0;
}

SequencePlanner::SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept = default;

SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;

SequencePlanner::~SequencePlanner() = default;

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

const runtime::KvResidencyStrides& SequencePlanner::residency_strides() const noexcept {
    static const runtime::KvResidencyStrides empty;
    return impl_ != nullptr ? impl_->residency_strides : empty;
}

std::size_t SequencePlanner::state_image_bytes() const noexcept {
    return impl_ != nullptr && impl_->minimum != nullptr
               ? impl_->minimum->persistent.state_images.host.image_bytes
               : 0;
}

void SequencePlanner::set_use_cuda_graph(bool enabled) noexcept {
    if (impl_ == nullptr || impl_->minimum == nullptr) { return; }
    impl_->inputs.use_cuda_graph   = enabled;
    impl_->minimum->use_cuda_graph = enabled;
}

std::size_t SequencePlanner::reprice_graph_allowance(bool capture_graphs) {
    if (impl_ == nullptr) { return 0; }
    return detail::reprice_graph_allowance(*impl_, capture_graphs);
}

SequencePlan SequencePlanner::finalize(std::uint32_t main_page_groups,
                                      std::uint32_t resident_page_groups,
                                      std::size_t host_kv_payload_bytes) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    return SequencePlan(detail::finalize_sequence_plan_impl(
        std::move(impl_), main_page_groups, resident_page_groups, host_kv_payload_bytes));
}

RequestBasePlan::RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept = default;

RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;

RequestBasePlan::~RequestBasePlan() = default;

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PreparedContextCache& RequestBasePlan::context_cache() const noexcept {
    static const PreparedContextCache empty;
    return impl_ != nullptr ? impl_->context_cache : empty;
}

std::span<const TokenId> RequestBasePlan::prompt_tokens() const noexcept {
    if (impl_ == nullptr || impl_->prompt == nullptr) { return {}; }
    return impl_->prompt->token_ids;
}

std::shared_ptr<const detail::PreparedCaptureBacking> RequestBasePlan::capture_backing() const
    noexcept {
    return impl_ != nullptr ? impl_->capture_backing : nullptr;
}

std::vector<std::uint32_t> RequestBasePlan::capture_frontiers() const {
    std::vector<std::uint32_t> frontiers;
    if (impl_) {
        frontiers.reserve(impl_->capture_groups.size());
        for (const auto& group : impl_->capture_groups) { frontiers.push_back(group.frontier); }
    }
    return frontiers;
}

std::optional<PrefixShortlistKey>
RequestBasePlan::prefix_shortlist_key(std::uint32_t frontier) const noexcept {
    if (impl_ == nullptr || frontier == 0 || frontier > impl_->prefix_digests.size()) {
        return std::nullopt;
    }
    return PrefixShortlistKey{
        .digests      = impl_->prefix_digests.at(frontier),
        .frontier     = frontier,
        .identity_tag = impl_->prefix_identity_tag,
        .loop_key     = impl_->loop_key,
    };
}

std::uint64_t RequestBasePlan::loop_key() const noexcept {
    return impl_ == nullptr ? 0 : impl_->loop_key;
}

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl) noexcept
    : impl_(std::move(impl)) {}

ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

bool ResumeState::has_snapshot() const noexcept { return impl_ && impl_->snapshot.has_value(); }

std::optional<CheckpointHandle> ResumeState::snapshot_handle() const noexcept {
    return impl_ ? impl_->snapshot : std::nullopt;
}

std::uint32_t ResumeState::frontier() const noexcept { return impl_ ? impl_->frontier : 0; }

void set_pending_tree16_scratch_headroom_bytes(std::uint64_t bytes) noexcept {
    pending_tree16_scratch_headroom_bytes = bytes;
}

Program::Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept
    : impl_(std::move(impl)),
      tree16_scratch_headroom_bytes_(pending_tree16_scratch_headroom_bytes) {
    if (impl_ != nullptr) {
        impl_->tree16_scratch_headroom_bytes = tree16_scratch_headroom_bytes_;
    }
    pending_tree16_scratch_headroom_bytes = 0;
}

std::uint64_t Program::tree16_scratch_headroom_bytes() const noexcept {
    return tree16_scratch_headroom_bytes_;
}

Program::~Program() noexcept = default;

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(PreparedPromptAccess::take(std::move(prompt)), options);
}

RequestBasePlan Program::replan_request(const RequestBasePlan& base,
                                        const runtime::ResolvedExecutionOptions& options) {
    return impl_->replan_request_for_loop(base, options);
}

void Program::rebase_resume(ResumeState& resume, const RequestBasePlan& base) {
    impl_->rebase_resume_request(resume, base);
}

std::vector<float> Program::causal_score(PreparedPrompt&& prompt, std::uint32_t target) {
    return impl_->causal_score(PreparedPromptAccess::take(std::move(prompt)), target);
}

ScoreTopK Program::causal_score_topk(PreparedPrompt&& prompt, std::uint32_t target,
                                     std::uint32_t k) {
    return impl_->causal_score_topk(PreparedPromptAccess::take(std::move(prompt)), target, k);
}

std::optional<SourceCandidate>
Program::inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint,
                        bool consume_source, std::span<const CheckpointHandle> private_points,
                        std::span<const CheckpointHandle> retired_points) const {
    return impl_->inspect_source(base, checkpoint, consume_source, private_points, retired_points);
}

PrefixShortlistKey Program::checkpoint_key(CheckpointHandle h, std::uint32_t f) const {
    return impl_->checkpoint_key(h, f);
}

runtime::ContextResourceUsage
Program::checkpoint_footprint(std::span<const CheckpointHandle> handles) const {
    return impl_->checkpoint_footprint(handles);
}

std::uint32_t Program::resize_kv_capacity(std::uint32_t target_pages) {
    return impl_->resize_kv_capacity(target_pages);
}

std::uint32_t Program::prefill_remaining(std::uint32_t lane) const {
    return impl_->prefill_remaining(lane);
}

std::uint32_t Program::prefill_merged_row_cap() const {
    return impl_->prefill_merged_row_cap();
}

std::size_t Program::prefill_merge_candidate_counts(std::span<std::uint32_t> out) const {
    return impl_->prefill_merge_candidate_counts(out);
}

bool Program::prefill_merge_needs_single_lane_turn() const {
    return impl_->prefill_merge_needs_single_lane_turn();
}

std::uint32_t Program::kv_residency_token_limit() const noexcept {
    return impl_->kv_residency_token_limit();
}

std::uint32_t Program::sequence_execution_frontier(SequenceHandle sequence) const noexcept {
    return impl_->sequence_execution_frontier(sequence);
}

std::uint32_t Program::kv_residency_step_growth() const noexcept {
    return impl_->kv_residency_step_growth();
}

Program::KvResidencyBudget Program::kv_residency_budget() const noexcept {
    return impl_->kv_residency_budget();
}

std::uint32_t Program::kv_residency_request_tokens(std::uint32_t prompt_tokens) const noexcept {
    return impl_->kv_residency_request_tokens(prompt_tokens);
}

bool Program::kv_read_priced() const noexcept { return impl_->read_set_fixed_pages() != 0; }

bool Program::kv_streamed_qsa() const noexcept { return impl_->kv_streamed_qsa(); }

std::uint32_t Program::kv_read_set_lane_tokens(std::uint32_t lane) const noexcept {
    return impl_->read_set_lane_tokens(lane);
}

std::size_t Program::prefill_batch_rows(std::span<const std::uint32_t> lanes,
                                        std::span<execution::PrefillRow> out) {
    return impl_->prefill_batch_rows(lanes, out);
}

std::optional<Program::MergedPrefillResult> Program::advance_prefill_batch() { return impl_->advance_prefill_batch(); }

void Program::report_prefill_rows(std::span<const std::uint32_t> lanes) {
    impl_->report_prefill_rows(lanes);
}

CheckpointSummary Program::checkpoint_summary(CheckpointHandle h) const {
    return impl_->checkpoint_summary(h);
}

std::optional<CheckpointExport> Program::export_checkpoint(CheckpointHandle h) {
    // Pass the whole export through. This wrapper used to copy a hand-written list of fields, and
    // that list silently dropped every field added later (the QSA index planes, the streamed-QSA
    // blocks) -- the third tier used the impl_ export directly and saw them, while the LMCache
    // publish path through here saw zero-sized sidecars. One type, one value, no field list.
    return impl_->export_checkpoint(h);
}

// Unlike CheckpointExport there is only one CheckpointStateExport, so this forwards instead of
// copying field by field.
std::optional<CheckpointStateExport> Program::export_state(CheckpointHandle h) {
    return impl_->export_state(h);
}

CheckpointTierGeometry Program::checkpoint_geometry() const { return impl_->checkpoint_geometry(); }

KvSpillStatus Program::kv_spill_status() const { return impl_->kv_spill_status(); }

// task-43: the spill-need event counter lives on HostKVExtentStore::spill_redundant(); the
// ProgramImpl aggregate has no access to it, so overlay it (and the KVSpillFile spilled-byte
// counter, which is the same value kv_spill_status().spilled_bytes reports) here.
ninfer::runtime::SsdTierStats Program::ssd_tier_stats() const {
    ninfer::runtime::SsdTierStats out = impl_->ssd_tier_stats();
    if (impl_->host_kv_extents != nullptr) {
        out.counters.spill_need = impl_->host_kv_extents->spill_need_count();
        if (KVSpillFile* file = impl_->host_kv_extents->spill_file()) {
            out.counters.spill_freed = file->spilled_bytes();
        }
    }
    return out;
}

CheckpointPoolHeadroom Program::checkpoint_pool_headroom() const {
    return impl_->checkpoint_pool_headroom();
}

bool Program::accepts_byte_records() const {
    if (impl_->speculative_backend == SpeculativeBackend::None) { return true; }
    // A byte record carries the main KV run and the state image, not the draft/backend KV. That is
    // survivable because the draft path only proposes: the target verifies every token, so a draft
    // cache without the restored prefix can cost acceptance, never correctness. Measured on this
    // port -- MTP 35.2% cold vs 35.5% restored, DFlash2 24.5% both, output identical. See
    // core/lmcache_spec_records.h for the numbers and for the opt-out.
    return core::lmcache_accepts_spec_records();
}

bool Program::has_ple_history() const {
    return impl_->ple != nullptr && impl_->ple->present();
}

std::optional<CheckpointHandle> Program::import_checkpoint_current_layout(
    const CheckpointExport& kv, const std::vector<std::string>& state_shards,
    std::shared_ptr<const detail::PreparedCaptureBacking> identity, const PrefixShortlistKey* key,
    std::string* error, bool pin_pages, const CheckpointStateExport* sidecar,
    runtime::CheckpointRole role) {
    // One type now, so it passes straight through. This used to rebuild a detail::CheckpointExport
    // field by field because the two were separate types -- and that hand-written list is exactly
    // what dropped `fill`: a streamed record arrived at the importer with its payload source empty,
    // so the engine rejected a record the cache had already downloaded.
    return impl_->import_checkpoint_current_layout(kv, state_shards, std::move(identity), key,
                                                   error, pin_pages, sidecar, role);
}

bool Program::has_checkpoint_sidecars() const {
    return impl_->has_checkpoint_sidecars();
}

CheckpointMetadata Program::checkpoint_metadata(CheckpointHandle h) const {
    return impl_->checkpoint_metadata(h);
}

std::vector<CheckpointHandle>
Program::checkpoints_sharing_history(CheckpointHandle h) const {
    return impl_->checkpoints_sharing_history(h);
}

void Program::debug_checkpoint_table(const char* tag) const {
    impl_->debug_checkpoint_table(tag);
}

std::vector<CheckpointHandle>
Program::checkpoints_sharing_pages(CheckpointHandle h) const {
    return impl_->checkpoints_sharing_pages(h);
}

std::uint32_t Program::retire_checkpoint_group(std::span<const CheckpointHandle> handles) {
    return impl_->retire_checkpoint_group(handles);
}

bool Program::checkpoint_matches(CheckpointHandle h, const RequestBasePlan& b) const {
    return impl_->checkpoint_matches(h, b);
}

std::uint32_t Program::checkpoint_recovery_frontier(CheckpointHandle retained,
                                                    const RequestBasePlan& base,
                                                    std::uint32_t target) const {
    return impl_->checkpoint_recovery_frontier(retained, base, target);
}

std::uint64_t Program::checkpoint_recovery_loss(std::span<const CheckpointHandle> removed,
                                                std::span<const CheckpointHandle> surviving) const {
    return impl_->checkpoint_recovery_loss(removed, surviving);
}

bool Program::valid_checkpoint(CheckpointHandle h) const noexcept {
    return impl_->valid_checkpoint(h);
}

bool Program::release_checkpoint(CheckpointHandle h) noexcept {
    return impl_->release_checkpoint(h);
}

void Program::reclaim_retired() noexcept { impl_->reclaim_retired(); }

bool Program::revoke_snapshot(ResumeState& paused) noexcept {
    return impl_->revoke_snapshot(paused);
}

runtime::ContextResourceUsage Program::snapshot_resources(const ResumeState& paused) const {
    return impl_->snapshot_resources(paused);
}

std::size_t Program::host_bytes_released(std::span<const CheckpointHandle> checkpoints) const {
    return impl_->host_bytes_released(checkpoints);
}

std::optional<std::size_t> Program::pause_host_bytes(SequenceHandle sequence) const {
    return impl_->pause_host_bytes(sequence);
}

std::size_t Program::release_redundant_host(std::span<const CheckpointHandle> excluded,
                                            std::optional<SequenceHandle> pending_backup) {
    return impl_->release_redundant_host(excluded, pending_backup);
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}

bool Program::reclaim_capture_reservation(runtime::ContextResourceUsage shortage) {
    return impl_->reclaim_capture_reservation(shortage);
}

void Program::release_units(std::span<const SequenceHandle> units) noexcept {
    impl_->release_units(units);
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState* resume,
                                          ExecutionUnitKind kind, std::uint32_t tokens) {
    return impl_->start_binding(base, lane, source, resume, kind, tokens);
}

bool Program::start_capture(SequenceHandle h) { return impl_->start_capture(h); }

bool Program::capture_is_input(SequenceHandle h) const { return impl_->capture_is_input(h); }

std::optional<CapturePreparation> Program::prepare_capture(SequenceHandle h) {
    return impl_->prepare_capture(h);
}

void Program::skip_capture(SequenceHandle h) { impl_->skip_capture(h); }

bool Program::start_demote(const ContextDemotion& plan) { return impl_->start_demote(plan); }

ContextReclaimPlan Program::plan_reclaim(std::span<const CheckpointHandle> allowed,
                                         std::span<const CheckpointHandle> excluded,
                                         runtime::ContextResourceUsage shortage) const {
    return impl_->plan_reclaim(allowed, excluded, shortage);
}

std::vector<ContextRelease> Program::plan_releases(std::span<const CheckpointHandle> allowed,
                                                   std::span<const CheckpointHandle> excluded,
                                                   runtime::ContextResourceUsage shortage) const {
    return impl_->plan_releases(allowed, excluded, shortage);
}

bool Program::start_pause(SequenceHandle h, bool save, runtime::ExecutionTiming* timing) {
    return impl_->start_pause(h, save, timing);
}

ContextProgress Program::poll_context(runtime::CancellationFlagView c) {
    return impl_->poll_context(c);
}

bool Program::context_blocks(SequenceHandle sequence) const noexcept {
    return impl_->context_blocks(sequence);
}

bool Program::recovery_pending(SequenceHandle sequence) const noexcept {
    return impl_->recovery_pending(sequence);
}

bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }

bool Program::has_pending_transaction() const noexcept {
    return impl_->has_pending_transaction();
}

bool Program::context_transaction_lane(std::uint32_t* lane) const noexcept {
    return impl_->context_transaction_lane(lane);
}

bool Program::abort_context_transaction() noexcept {
    return impl_->abort_context_transaction();
}

bool Program::abort_active_capture_transaction() noexcept {
    return impl_->abort_active_capture_transaction();
}

void Program::context_transaction_timing(std::uint64_t counts[4], double total_ms[4],
                                         double max_ms[4]) const noexcept {
    const auto* timing = impl_->transaction_timing();
    for (int kind = 0; kind < 4; ++kind) {
        counts[kind]   = timing[kind].count;
        total_ms[kind] = timing[kind].total_ms;
        max_ms[kind]   = timing[kind].max_ms;
    }
}

void Program::context_transaction_state(int& kind, double& age_ms, std::uint64_t& opens,
                                        std::uint64_t& replaces) const noexcept {
    impl_->transaction_state(kind, age_ms, opens, replaces);
}

void Program::context_transaction_phases(double out[8]) const noexcept {
    const auto* phases = impl_->transaction_phase_ms();
    for (int i = 0; i < 8; ++i) { out[i] = phases[i]; }
}

PrefillProgress Program::advance_prefill(SequenceHandle h, runtime::ExecutionTiming* t,
                                         runtime::TokenMaskProvider* m) {
    return impl_->advance_prefill(h, t, m);
}

ReplayProgress Program::advance_replay(SequenceHandle h, runtime::ExecutionTiming* t) {
    return impl_->advance_replay(h, t);
}

PendingBatch Program::decode(std::span<const SequenceHandle> s,
                             std::span<const runtime::RoundBudget> b, runtime::ExecutionTiming* t,
                             runtime::TokenMaskProvider* m) {
    return impl_->decode(s, b, t, m);
}

runtime::ExecutionTiming Program::append_forced_tokens(
    std::span<const SequenceHandle> s, std::span<const TokenId> ids, std::uint32_t stride,
    std::span<const std::optional<std::uint32_t>> splits, runtime::ExecutionTiming* t) {
    return impl_->append_forced_tokens(s, ids, stride, splits, t);
}

CommitResult Program::commit(PendingBatch&& p, std::span<const runtime::CommitDecision> d,
                             runtime::CommitObservation o, runtime::ExecutionTiming* t) {
    return impl_->commit(std::move(p), d, o, t);
}

DiscardResult Program::abort_pending(PendingBatch&& p) noexcept {
    return impl_->abort_pending(std::move(p));
}

DiscardResult Program::discard_pending_transaction() noexcept {
    return impl_->discard_pending_transaction();
}

FinishResult Program::finish(SequenceHandle s) noexcept { return impl_->finish(s); }

AbortResult Program::abort(SequenceHandle s) noexcept { return impl_->abort(s); }

void Program::fail_all_cleanup() noexcept { impl_->fail_all_cleanup(); }

PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }

MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

void Program::reset_memory_peaks() noexcept { impl_->reset_memory_peaks(); }

bool Program::release_decode_graphs_for_memory(const char* reason) noexcept {
    if (!impl_ || !impl_->use_cuda_graph || impl_->decode_graphs_released) { return true; }
    // The caller (EngineCore's idle resize contract) already synchronized the Device and holds the
    // execution/queue locks; this guard is belt-and-braces for the noexcept contract.
    if (cudaDeviceSynchronize() != cudaSuccess) { return false; }
    const auto release_family = [&](detail::DecodeGraphFamily& family) {
        family.topologies.clear(); // DecodeGraphExecutable destructors destroy the execs
        for (auto& profile : family.profiles) { profile.definition.reset(); }
        family.profiles.clear();
    };
    release_family(impl_->ordinary_graphs);
    release_family(impl_->speculative_forward_graphs);
    release_family(impl_->speculative_finish_graphs);
    release_family(impl_->speculative_round_graphs);
    release_family(impl_->speculative_round_tier0_graphs);
    impl_->speculative_round_tier0_source = nullptr;
    impl_->speculative_round_tier0_rows = 0;
    impl_->decode_graphs_released = true;
    if (reason != nullptr) {
        std::fprintf(stderr,
                     "[ctl] released whole-step decode graphs for %s "
                     "(controller will recapture them under the new plan)\n",
                     reason);
    } else {
        std::fprintf(stderr,
                     "[wddm-governor] released whole-step decode graphs for the idle pool resize "
                     "(controller will recapture them under the new plan)\n");
    }
    std::fflush(stderr);
    trim_cuda_graph_memory_and_log(impl_->device.device, "after graph release");
    return true;
}

void Program::trim_cuda_graph_memory_for_idle() noexcept {
    if (!impl_ || !impl_->use_cuda_graph) { return; }
    trim_cuda_graph_memory_and_log(impl_->device.device, "state-grow precheck");
}

bool Program::decode_graphs_released() const noexcept {
    return impl_ && impl_->decode_graphs_released;
}

bool Program::decode_graphs_enabled() const noexcept {
    return impl_ && impl_->use_cuda_graph && !impl_->graph_recapture_disabled;
}

bool Program::has_captured_decode_graphs() const noexcept {
    return impl_ &&
           (!impl_->ordinary_graphs.profiles.empty() ||
            !impl_->speculative_forward_graphs.profiles.empty() ||
            !impl_->speculative_finish_graphs.profiles.empty() ||
            !impl_->speculative_round_graphs.profiles.empty() ||
            !impl_->speculative_round_tier0_graphs.profiles.empty());
}

void Program::disable_decode_graph_recapture() noexcept {
    if (impl_) impl_->graph_recapture_disabled = true;
}

bool Program::decode_graph_recapture_disabled() const noexcept {
    return impl_ && impl_->graph_recapture_disabled;
}

bool Program::recapture_decode_graphs_for_memory() noexcept {
    return recapture_decode_graphs_impl("wddm-governor");
}

bool Program::recapture_decode_graphs_impl(const char* owner_tag) noexcept {
    if (owner_tag == nullptr) { owner_tag = "decode-graphs"; }
    if (!impl_ || !impl_->use_cuda_graph) return false;
    if (impl_->graph_recapture_disabled) return false;
    const bool has_captured_family = !impl_->ordinary_graphs.profiles.empty() ||
                                     !impl_->speculative_forward_graphs.profiles.empty() ||
                                     !impl_->speculative_finish_graphs.profiles.empty() ||
                                     !impl_->speculative_round_graphs.profiles.empty() ||
                                     !impl_->speculative_round_tier0_graphs.profiles.empty();
    if (!impl_->decode_graphs_released && has_captured_family) {
        return true; // already captured for the current plan
    }
    // task-91: host availability is diagnostic only, never a refusal. The task-90 4 GiB reserve
    // gate was too strict: normal host arena/pinned-context usage leaves ~1.8-2.1 GiB available,
    // so it deferred every recapture and left the engine permanently eager. The task-89 bad
    // allocation was StateImage capture-slot exhaustion (reserve_reset -> explicit bad_alloc),
    // handled by EngineCore::try_recapture_deferred_pool_graphs_idle's slot gate/cleanup. Keep
    // the real host available value visible here and on the engine's deferred-retry logs.
    std::uint64_t host_available = ::ninfer::runtime::host_available_physical_bytes();
    std::fprintf(stderr,
                 "[%s] decode graph recapture host available %.0f MiB (diagnostic; "
                 "StateImage capture-slot gate owns deferral)\n",
                 owner_tag,
                 static_cast<double>(host_available) / 1048576.0);
    std::fflush(stderr);
    // task-90: the eager warm/capture dry run below executes the host split path and reaches
    // slow_pool_step()/slow_kv_step() through split_path_window(). Those are synthetic shapes,
    // not traffic: suspend the policy dials so they neither judge/ledger/park EC/KV targets nor
    // re-enter the engine queue lock while this recapture runs inside the idle-resize contract.
    const execution::ScopedPolicyDialsSuspend dials_suspend(execution::policy_controller());
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    const auto clear_family = [&](detail::DecodeGraphFamily& family) {
        family.topologies.clear();
        for (auto& profile : family.profiles) { profile.definition.reset(); }
        family.profiles.clear();
    };
    const auto clear_all = [&] {
        clear_family(impl_->ordinary_graphs);
        clear_family(impl_->speculative_forward_graphs);
        clear_family(impl_->speculative_finish_graphs);
        clear_family(impl_->speculative_round_graphs);
        clear_family(impl_->speculative_round_tier0_graphs);
        impl_->speculative_round_tier0_source = nullptr;
        impl_->speculative_round_tier0_rows = 0;
    };
    clear_all();
    impl_->decode_graphs_released = false;
    std::fprintf(stderr,
                 "[%s] recapturing whole-step decode graphs under the current pool/capacity plan "
                 "(idle contract)...\n",
                 owner_tag);
    std::fflush(stderr);
    // Capture exactly the families the live schedule had captured before the resize. Do NOT turn
    // the loop bypass off here to "also build" the T>=2 ordinary family: the startup capture runs
    // under the same bypass, and a batched recurrent pass has no loop-pass bindings outside a real
    // request ("loop: a batched recurrent pass is missing active bindings" while recording the dry
    // run). A later explicit T>=2 loop switch releases these families itself, by design.
    try {
        // A served request leaves the QSA host tier with its KV blocks pinned in the working
        // window. The capture dry run pins the representative verify prefixes through that tier;
        // once the window is full, pinning needs an eviction and that eviction waits on a stream
        // event / synchronises the stream INSIDE capture, invalidating it
        // (cudaErrorStreamCaptureInvalidated). At this idle point (device already synchronized)
        // flush those blocks to the host backing store and drop the window mappings, so capture
        // sees the same empty window as at startup. The next request re-pins on demand.
        if (impl_->decoder != nullptr) {
            auto* qsa = impl_->decoder->text_kv.qsa_stream_runtime();
            if (qsa != nullptr && qsa->enabled()) {
                // Dropping the pinned window mappings is not enough on its own: the device
                // residency map left by the previous warm-up or request still names those
                // blocks. A QSA resize replaces that map with a cold one; a tier-0 refresh
                // does not resize QSA, so make the map cold explicitly before the eager warm
                // walks the resolver again.
                if (!qsa->drop_host_tier_window_mappings()) {
                    // task-57: sparse SSD backing refused to flush some layer's mapped window
                    // blocks. Keep the mappings (dirty data stays in the window), clear the graph
                    // families and stay eager; the idle recapture path retries when headroom
                    // returns. Never fail the worker for this.
                    clear_all();
                    impl_->decode_graphs_released = true;
                    (void)cudaGetLastError();
                    std::fprintf(stderr,
                                 "[%s] decode graph recapture deferred: QSA host-tier flush "
                                 "refused (sparse SSD backing growth); window mappings kept (eager "
                                 "until headroom returns)\n",
                                 owner_tag);
                    std::fflush(stderr);
                    trim_cuda_graph_memory_and_log(impl_->device.device,
                                                   "after recapture defer (QSA flush refused)");
                    return false;
                }
                qsa->reset_replay_state(impl_->device.stream);
                if (cudaStreamSynchronize(impl_->device.stream) != cudaSuccess) {
                    throw std::runtime_error("QSA replay-state reset before graph recapture failed");
                }
            }
        }
        // The permanent host-leg partition is installed once by the startup pivot and does not
        // survive the seat churn of a graph dry run, nor every runtime QSA/StateImage resize that
        // released these families. Rebuild it before recording: the captured bodies must take the
        // resident host-leg form, not fall back to the dynamic split path whose route read-back
        // synchronises the stream inside capture (cudaErrorStreamCaptureUnsupported). The families
        // were cleared above, so no stale executable still names the old partition.
        // The host-leg recipe is chosen from environment flags at construction time, while
        // whether a static host-leg partition can exist is a RUNTIME property: a WDDM pool
        // shrink can make the host complement larger than the pinned arena and disable the
        // static seat plan. Recording the host-leg recipe without that partition silently
        // falls back to the dynamic split path, whose route read-back synchronises the stream
        // inside capture (CUDA_CHECK aborts the process). Decide capture from the real state.
        const auto env_enabled = [](const char* name) {
            const char* const value = std::getenv(name);
            return value != nullptr && std::strcmp(value, "0") != 0;
        };
        const bool host_leg_graph_mode =
            env_enabled("NINFER_HOST_LEG_GRAPH") &&
            env_enabled("NINFER_STATIC_PLACEMENT") &&
            env_enabled("NINFER_HOST_STATIC_SEATS") &&
            env_enabled("NINFER_HOST_FULL_PIN");
        const bool repivoted = execution::repivot_experts_for_decode(impl_->device.stream);
        if (host_leg_graph_mode && !repivoted) {
            clear_all();
            impl_->decode_graphs_released = true;
            // Permanent skip: the static host-leg partition cannot exist for this pool geometry,
            // so every retry would take this same branch. Latch the one-way "eager until restart"
            // flag; EngineCore's deferred recapture stops instead of retrying every 5 s forever.
            impl_->graph_recapture_disabled = true;
            (void)cudaGetLastError();
            std::fprintf(stderr,
                         "[%s] decode graph recapture skipped: static host-leg partition "
                         "unavailable after pool resize (eager until restart)\n",
                         owner_tag);
            std::fflush(stderr);
            trim_cuda_graph_memory_and_log(impl_->device.device, "after recapture skip");
            return false;
        }
        impl_->prepare_graphs();
        // prepare_graphs() may decline capture because the permanent host-leg partition is not
        // available. That is an eager fallback, not a successful recapture: report false so the
        // caller clears expert_pool_pinned and defers instead of pinning the pool with no graphs.
        if (!has_captured_decode_graphs()) {
            clear_all();
            impl_->decode_graphs_released = true;
            // prepare_graphs() declined capture (the permanent host-leg partition is unavailable),
            // not a transient capture failure. There is no family to retry for: mark recapture
            // permanently disabled so the deferred idle loop stops (eager until restart).
            impl_->graph_recapture_disabled = true;
            std::fprintf(stderr,
                         "[%s] decode graph recapture skipped: no decode graph family captured "
                         "(eager until restart)\n",
                         owner_tag);
            std::fflush(stderr);
            trim_cuda_graph_memory_and_log(impl_->device.device, "after recapture skip");
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            throw std::runtime_error("cudaDeviceSynchronize after graph recapture failed");
        }
        // The capture dry runs churn the device-seat list (verify admission), so the permanent
        // partition installed before capture is no longer the seat-plan complement. Rebuild it now:
        // a later small prefill tail (<= the host-leg graph batch width) takes the host-leg fast
        // path without resetting the pivot, and its intactness check must see the real installed
        // partition, not the capture-churned list.
        const bool repivoted_after =
            execution::repivot_experts_for_decode(impl_->device.stream);
        if (host_leg_graph_mode && !repivoted_after) {
            clear_all();
            impl_->decode_graphs_released = true;
            (void)cudaGetLastError();
            std::fprintf(stderr,
                         "[%s] decode graph recapture discarded: static host-leg partition not "
                         "restored after recapture (eager until restart)\n",
                         owner_tag);
            std::fflush(stderr);
            trim_cuda_graph_memory_and_log(impl_->device.device, "after recapture discard");
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            throw std::runtime_error("cudaDeviceSynchronize after recapture repivot failed");
        }
        std::fprintf(stderr,
                     "[%s] decode graphs recaptured under the current pool/capacity plan "
                     "(ordinary graph families=%zu, speculative families=%zu, tier0 rows=%u)\n",
                     owner_tag,
                     impl_->ordinary_graphs.profiles.size(),
                     impl_->speculative_forward_graphs.profiles.size() +
                         impl_->speculative_finish_graphs.profiles.size() +
                         impl_->speculative_round_graphs.profiles.size() +
                         impl_->speculative_round_tier0_graphs.profiles.size(),
                     impl_->speculative_round_tier0_rows);
        std::fflush(stderr);
        trim_cuda_graph_memory_and_log(impl_->device.device, "after graph recapture");
        return true;
    } catch (const std::exception& error) {
        clear_all();
        impl_->decode_graphs_released = true;
        // A failed capture leaves the CUDA last-error set (cudaErrorStreamCaptureUnsupported /
        // cudaErrorStreamCaptureInvalidated). Clear it so the next eager request's first
        // CUDA_CHECK does not observe the stale capture error and take the worker down.
        (void)cudaGetLastError();
        std::fprintf(stderr,
                     "[%s] decode graph recapture failed: %s (eager until restart)\n", owner_tag,
                     error.what());
        std::fflush(stderr);
        trim_cuda_graph_memory_and_log(impl_->device.device, "after recapture failure");
        return false;
    } catch (...) {
        clear_all();
        impl_->decode_graphs_released = true;
        (void)cudaGetLastError();
        std::fprintf(stderr,
                     "[%s] decode graph recapture failed (unknown exception; eager until "
                     "restart)\n",
                     owner_tag);
        std::fflush(stderr);
        trim_cuda_graph_memory_and_log(impl_->device.device, "after recapture failure");
        return false;
    }
}

bool Program::mtp_tier0_decode_graph_refresh_due() const noexcept {
    if (!impl_ || !impl_->use_cuda_graph || impl_->graph_recapture_disabled ||
        impl_->decode_graphs_released) {
        return false;
    }
    if (!execution::mtp_round_graph_enabled() || !execution::mtp_tier0_vocab_enabled() ||
        !impl_->parameters.mtp.has_value()) {
        return false;
    }
    const execution::LinearParameters* const head =
        execution::mtp_tier0_proposal_head(impl_->parameters);
    const std::uint32_t rows = execution::mtp_tier0_vocab_rows();
    if (head == nullptr || head->weight.qdata == nullptr || rows == 0 ||
        static_cast<std::uint64_t>(rows) >= static_cast<std::uint64_t>(head->weight.n)) {
        return false;
    }
    return !(impl_->speculative_round_tier0_source == head->weight.qdata &&
             impl_->speculative_round_tier0_rows == rows);
}

bool Program::refresh_tier0_decode_graphs_idle() noexcept {
    if (!mtp_tier0_decode_graph_refresh_due()) { return false; }
    const execution::LinearParameters* const head =
        execution::mtp_tier0_proposal_head(impl_->parameters);
    const std::uint32_t rows = execution::mtp_tier0_vocab_rows();
    int built_rows = 0;
    const execution::LinearParameters* built = execution::tier0_vocab_prefix_head(
        *head, static_cast<int>(rows), impl_->device.stream, &built_rows);
    if (built == nullptr || built->weight.qdata == nullptr ||
        static_cast<std::uint32_t>(built_rows) != rows) {
        std::fprintf(stderr,
                     "[mtp-tier0] idle refresh deferred: prefix cache build failed rows=%u\n",
                     rows);
        std::fflush(stderr);
        return false;
    }
    // Readiness is keyed by the full proposal head's source pointer (what prepare_graphs() and
    // decode_mtp_batch() inspect), not by the cached prefix copy's own qdata pointer.
    execution::note_mtp_tier0_head_ready(head->weight.qdata, rows);
    // Match every other idle recapture: release the installed families synchronously and trim
    // graph memory before rebuilding. Merely latching decode_graphs_released skips that cleanup
    // and leaves the warm-up running against the previous capture state.
    if (!release_decode_graphs_for_memory("the tier0 idle refresh")) {
        std::fprintf(stderr, "[mtp-tier0] idle refresh deferred: decode graph release failed\n");
        std::fflush(stderr);
        return false;
    }
    return recapture_decode_graphs_impl("mtp-tier0");
}

void Program::repivot_experts_for_pool_resize() noexcept {
    if (!impl_) return;
    (void)execution::repivot_experts_for_decode(impl_->device.stream);
}

QsaStreamResizeReport Program::qsa_stream_capacity() const noexcept {
    QsaStreamResizeReport out;
    if (!impl_ || !impl_->decoder) return out;
    const auto* runtime = impl_->decoder->text_kv.qsa_stream_runtime();
    if (runtime == nullptr || !runtime->enabled()) return out;
    const auto& loop_now = ninfer::loop::loop_adapter();
    const std::uint32_t loop_passes =
        loop_now.loaded() && loop_now.num_passes > 0
            ? static_cast<std::uint32_t>(loop_now.num_passes)
            : 1U;
    const auto snapshot = runtime->qsa_stream_capacity(state_image_active_base_slots(),
                                                       loop_passes);
    out.enabled = true;
    out.slots_before = out.slots_after = snapshot.slots;
    out.window_blocks_before_min = out.window_blocks_after_min = snapshot.window_blocks_min;
    out.window_blocks_before_max = out.window_blocks_after_max = snapshot.window_blocks_max;
    out.table_rows = snapshot.table_rows;
    out.n_blocks = snapshot.n_blocks;
    out.block_bytes = snapshot.block_bytes;
    out.layers = snapshot.layers;
    out.slot_bytes_before = out.slot_bytes_after =
        static_cast<std::uint64_t>(snapshot.slots) * snapshot.block_bytes * snapshot.layers;
    out.active_table_rows = snapshot.active_table_rows;
    out.index_leaf_bytes = snapshot.index_leaf_bytes;
    out.index_coarse_bytes = snapshot.index_coarse_bytes;
    out.index_device_bytes = snapshot.index_device_bytes;
    out.index_host_bytes = snapshot.index_host_bytes;
    out.index_rows_before = out.index_rows_after = snapshot.index_rows;
    out.index_active_lanes_before = out.index_active_lanes_after = snapshot.index_active_lanes;
    out.index_max_concurrency = snapshot.index_max_concurrency;
    out.index_loop_passes = snapshot.index_loop_passes;
    return out;
}

QsaHostTierBytes Program::qsa_host_tier_bytes() const noexcept {
    QsaHostTierBytes out;
    if (!impl_ || !impl_->decoder) return out;
    const auto* runtime = impl_->decoder->text_kv.qsa_stream_runtime();
    if (runtime == nullptr || !runtime->enabled()) return out;
    const std::uint64_t index_blocks = runtime->index_blocks();
    for (std::uint32_t index = 0; index < runtime->layers(); ++index) {
        const QsaStreamLayerRuntime& layer = runtime->layer(index);
        // The mapped window->global slot table is one int32 per logical block per tiered layer;
        // a device-resident layer or the legacy full-pinned host pool owns no slot table.
        if (layer.host_tier != nullptr) {
            out.slot_table_bytes +=
                layer.host_tier->n_blocks() * static_cast<std::uint64_t>(sizeof(std::int32_t));
        }
        // Index planes that live in mapped pinned host memory. Geometry mirrors
        // QsaStreamLayerRuntime's constructor: BF16 keys 256 B/block, int8 128 B/block, int4
        // 64 B/block; int8/int4 carry 1/4 scale floats per block; coarse superblocks are
        // index_blocks/4 at 128 B keys + 4 B scales each. R4b: index planes are sized from the
        // ACTUAL compact allocation; the slot table above remains logical n_blocks.
        if (layer.index_keys_host) {
            const std::uint64_t per_block = layer.index_key_bits == 0
                                                ? 256ULL
                                                : (layer.index_key_bits == 4 ? 64ULL : 128ULL);
            out.host_index_bytes += index_blocks * per_block;
        }
        if (layer.index_key_scales_host) {
            const std::uint64_t scales_per_block = layer.index_key_bits == 4 ? 4ULL : 1ULL;
            out.host_index_bytes += index_blocks * scales_per_block * sizeof(float);
        }
        if (layer.index_coarse_host) {
            const std::uint64_t coarse_blocks = index_blocks / 4ULL;
            out.host_index_bytes += coarse_blocks * (128ULL + sizeof(float));
        }
    }
    return out;
}

QsaStreamResizeReport Program::resize_qsa_stream_capacity(std::int32_t slots,
                                                           std::uint64_t window_blocks,
                                                           std::uint32_t index_active_lanes) {
    QsaStreamResizeReport out;
    if (!impl_ || !impl_->decoder) return out;
    auto* runtime = impl_->decoder->text_kv.qsa_stream_runtime();
    if (runtime == nullptr || !runtime->enabled()) return out;
    const auto& loop_now = ninfer::loop::loop_adapter();
    const std::uint32_t loop_passes =
        loop_now.loaded() && loop_now.num_passes > 0
            ? static_cast<std::uint32_t>(loop_now.num_passes)
            : 1U;
    const std::uint32_t active_base_slots = state_image_active_base_slots();
    const auto before = runtime->qsa_stream_capacity(active_base_slots, loop_passes);
    bool capacity_touched = false;
    try {
        if (slots != 0 || window_blocks != 0) {
            (void)runtime->resize_capacity(slots, window_blocks);
            capacity_touched = true;
        }
        if (index_active_lanes != 0) {
            (void)runtime->resize_index_rows(index_active_lanes);
        }
    } catch (...) {
        // R4b: if the index migration failed after a successful slots/window rebuild, restore the
        // previous capacity so the runtime does not settle at a mixed geometry. The index resize
        // itself already restored every swapped layer to the old layout before rethrowing.
        if (capacity_touched) {
            try {
                (void)runtime->resize_capacity(before.slots, before.window_blocks_min);
            } catch (const std::exception& rollback_error) {
                std::fprintf(stderr,
                             "[qsa-stream] capacity rollback after index resize failure failed: "
                             "%s\n",
                             rollback_error.what());
            } catch (...) {
                std::fprintf(stderr,
                             "[qsa-stream] capacity rollback after index resize failure failed\n");
            }
            std::fflush(stderr);
        }
        throw;
    }
    const auto after = runtime->qsa_stream_capacity(active_base_slots, loop_passes);
    out.enabled = true;
    out.slots_before = before.slots;
    out.slots_after = after.slots;
    out.window_blocks_before_min = before.window_blocks_min;
    out.window_blocks_before_max = before.window_blocks_max;
    out.window_blocks_after_min = after.window_blocks_min;
    out.window_blocks_after_max = after.window_blocks_max;
    out.table_rows = after.table_rows;
    out.n_blocks = after.n_blocks;
    out.block_bytes = after.block_bytes;
    out.layers = after.layers;
    out.slot_bytes_before =
        static_cast<std::uint64_t>(before.slots) * before.block_bytes * before.layers;
    out.slot_bytes_after =
        static_cast<std::uint64_t>(after.slots) * after.block_bytes * after.layers;
    out.active_table_rows = after.active_table_rows;
    out.index_leaf_bytes = after.index_leaf_bytes;
    out.index_coarse_bytes = after.index_coarse_bytes;
    out.index_device_bytes = after.index_device_bytes;
    out.index_host_bytes = after.index_host_bytes;
    out.index_rows_before = before.index_rows;
    out.index_rows_after = after.index_rows;
    out.index_active_lanes_before = before.index_active_lanes;
    out.index_active_lanes_after = after.index_active_lanes;
    out.index_max_concurrency = after.index_max_concurrency;
    out.index_loop_passes = after.index_loop_passes;
    return out;
}

bool Program::resize_state_image_slots(std::uint32_t target_base_slots) {
    if (!impl_) { return false; }
    auto* runtime = impl_->decoder != nullptr ? impl_->decoder->text_kv.qsa_stream_runtime() : nullptr;
    const std::uint32_t previous_active = state_image_active_base_slots();
    const bool resized = impl_->resize_state_image_slots(target_base_slots);
    if (!resized) { return false; }
    // R4b: StateImage lane changes own the streamed-QSA compact index geometry. The bucket
    // mapping is recomputed from the new active lane count; rows in the same bucket are a no-op
    // (the O(1) common case for one-lane StateImage steps), while a bucket crossing migrates the
    // overlapping active rows once. Callers must have released captured graphs when
    // qsa_index_rows_would_change_for_lanes(target) was true.
    if (runtime != nullptr && runtime->enabled() && runtime->index_compact_enabled()) {
        try {
            (void)runtime->resize_index_rows(target_base_slots);
        } catch (...) {
            // The StateImage resize already happened; restore it so the lane geometry and the
            // index plane never disagree. The caller still has the graphs released.
            try {
                (void)impl_->resize_state_image_slots(previous_active);
            } catch (const std::exception& rollback_error) {
                std::fprintf(stderr,
                             "[qsa-stream] state image rollback after index resize failure "
                             "failed: %s\n",
                             rollback_error.what());
            } catch (...) {
                std::fprintf(stderr,
                             "[qsa-stream] state image rollback after index resize failure "
                             "failed\n");
            }
            std::fflush(stderr);
            throw;
        }
    }
    return true;
}

bool Program::qsa_index_rows_would_change_for_lanes(std::uint32_t active_lanes) const noexcept {
    if (!impl_ || !impl_->decoder) return false;
    const auto* runtime = impl_->decoder->text_kv.qsa_stream_runtime();
    if (runtime == nullptr || !runtime->enabled() || !runtime->index_compact_enabled())
        return false;
    const std::uint32_t max_concurrency = runtime->index_max_concurrency();
    if (max_concurrency == 0 || active_lanes == 0) return false;
    const std::uint32_t bucket =
        ops::detail::qsa::qsa_index_bucket_lanes(active_lanes, max_concurrency);
    return bucket != runtime->index_active_lanes();
}

bool Program::state_image_elastic_enabled() const noexcept {
    return impl_ && impl_->state_image_elastic_enabled();
}

std::uint32_t Program::state_image_active_base_slots() const noexcept {
    return impl_ ? impl_->state_image_active_base_slots() : 0U;
}

std::uint32_t Program::state_image_max_base_slots() const noexcept {
    return impl_ ? impl_->state_image_max_base_slots() : 0U;
}

std::uint64_t Program::state_image_bytes_per_base_slot() const noexcept {
    return impl_ ? impl_->state_image_bytes_per_base_slot() : 0U;
}

std::uint64_t Program::state_image_shard_staging_bytes() const noexcept {
    return impl_ ? impl_->state_image_shard_staging_bytes() : 0U;
}

bool Program::state_image_slots_shrinkable(std::uint32_t target_base_slots) const noexcept {
    return impl_ && impl_->state_image_slots_shrinkable(target_base_slots);
}

std::uint32_t Program::drop_checkpoint_state_image_device_replicas(
    std::uint32_t wanted) noexcept {
    return impl_ ? impl_->drop_checkpoint_state_image_device_replicas(wanted) : 0U;
}

std::uint32_t Program::state_image_droppable_checkpoint_device_replicas() const noexcept {
    return impl_ ? impl_->state_image_droppable_checkpoint_device_replicas() : 0U;
}

std::uint32_t Program::drop_unreferenced_device_only_state_checkpoints(
    std::uint32_t wanted) noexcept {
    return impl_ ? impl_->drop_unreferenced_device_only_state_checkpoints(wanted) : 0U;
}

std::uint32_t Program::evict_unreferenced_state_checkpoints_for_lowest_slot() noexcept {
    return impl_ ? impl_->evict_unreferenced_state_checkpoints_for_lowest_slot() : 0U;
}

std::string Program::state_image_tail_occupancy_text(
    std::uint32_t target_base_slots) const {
    return impl_ ? impl_->state_image_tail_occupancy_text(target_base_slots) : std::string{};
}

bool Program::state_image_recapture_slot_available() const noexcept {
    return impl_ ? impl_->state_image_recapture_slot_available() : false;
}

std::uint32_t Program::state_image_device_occupied_base_slots() const noexcept {
    return impl_ ? impl_->state_image_device_occupied_base_slots() : 0U;
}

bool Program::state_image_active_resize_preserves_decode_graphs() const noexcept {
    return impl_ ? impl_->state_image_active_resize_preserves_decode_graphs() : true;
}

StateReplicaCounts Program::state_replica_counts() const noexcept {
    return impl_ ? impl_->state_replica_counts() : StateReplicaCounts{};
}

SequencePlanner make_sequence_planner(const execution::Parameters& parameters,
                                      DeviceContext& device, const EngineOptions& options) {
    return SequencePlanner(detail::make_sequence_planner_impl(parameters, device, options));
}

std::unique_ptr<Program> create_program(const execution::Parameters& parameters,
                                        SequencePlan&& plan, DeviceContext& device,
                                        const StartupObserver& startup_observer) {
    // task-48: the pending Tree-16 scratch grant is consumed by Program's constructor below; clear
    // it on every exit so a failed construction cannot leak the grant into a later Program.
    struct PendingTree16HeadroomReset {
        ~PendingTree16HeadroomReset() { pending_tree16_scratch_headroom_bytes = 0; }
    } pending_tree16_headroom_reset;
    if (plan.impl_ == nullptr) { throw std::invalid_argument("sequence plan is empty"); }
    if (plan.impl_->parameters != &parameters) {
        throw std::invalid_argument("sequence plan belongs to another model instance");
    }
    if (plan.impl_->multiprocessor_count != device.multiprocessor_count()) {
        throw std::invalid_argument("sequence plan device capacity does not match execution");
    }
    auto impl =
        std::make_unique<detail::ProgramImpl>(parameters, *plan.impl_, device, startup_observer);
    plan.impl_.reset();
    return std::unique_ptr<Program>(new Program(std::move(impl)));
}

} // namespace ninfer::models::text_arch
