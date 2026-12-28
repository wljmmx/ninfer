#pragma once

namespace ninfer::runtime {

template <class Instance>
nvtx::Name EngineCore<Instance>::phase_range_name(EngineHostPhase phase) noexcept {
    switch (phase) {
    case EngineHostPhase::Boundary:
        return nvtx::Name::EngineBoundary;
    case EngineHostPhase::CommitOutput:
        return nvtx::Name::EngineCommitOutput;
    case EngineHostPhase::Maintenance:
        return nvtx::Name::EngineMaintenance;
    }
    return nvtx::Name::EngineBoundary;
}

template <class Instance>
std::uint64_t EngineCore<Instance>::elapsed_ns(Clock::time_point started,
                                               Clock::time_point finished) noexcept {
    const auto count =
        std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
    return count > 0 ? static_cast<std::uint64_t>(count) : 0;
}

template <class Instance>
typename EngineCore<Instance>::ActiveExposureSet EngineCore<Instance>::active_exposure_set() const {
    ActiveExposureSet result;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] == nullptr) { continue; }
        result.entries[result.size++] = ActiveExposure{.request = slots_[lane], .lane = lane};
    }
    return result;
}

template <class Instance>
typename EngineCore<Instance>::HostPhaseMeasurement EngineCore<Instance>::begin_host_phase() const {
    return HostPhaseMeasurement{
        .started          = Clock::now(),
        .accounted_before = worker_accounted_elapsed_ns_,
        .exposed          = active_exposure_set(),
    };
}

template <class Instance>
void EngineCore<Instance>::set_host_work_class(
    HostWorkClass work_class, std::span<const std::uint32_t> decode_lanes) noexcept {
    current_host_work_class_   = work_class;
    current_decode_lane_count_ = decode_lanes.size();
    for (std::size_t i = 0; i < decode_lanes.size(); ++i) {
        current_decode_lanes_[i] = decode_lanes[i];
    }
}

template <class Instance>
bool EngineCore<Instance>::current_decode_contains(std::uint32_t lane) const noexcept {
    return std::find(current_decode_lanes_.begin(),
                     current_decode_lanes_.begin() +
                         static_cast<std::ptrdiff_t>(current_decode_lane_count_),
                     lane) !=
           current_decode_lanes_.begin() + static_cast<std::ptrdiff_t>(current_decode_lane_count_);
}

template <class Instance>
void EngineCore<Instance>::add_class_host_time(std::uint64_t host_ns,
                                               std::uint64_t device_wait_ns) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    switch (current_host_work_class_) {
    case HostWorkClass::Decode:
        stats.decode_host_ns += host_ns;
        stats.decode_device_wait_ns += device_wait_ns;
        break;
    case HostWorkClass::Prefill:
        stats.prefill_host_ns += host_ns;
        stats.prefill_device_wait_ns += device_wait_ns;
        break;
    case HostWorkClass::Control:
        stats.control_host_ns += host_ns;
        stats.control_device_wait_ns += device_wait_ns;
        break;
    }
}

template <class Instance>
void EngineCore<Instance>::expose_engine_phase(const ActiveExposureSet& exposed,
                                               EngineHostPhase phase,
                                               std::uint64_t elapsed) noexcept {
    for (std::size_t i = 0; i < exposed.size; ++i) {
        const ActiveExposure& exposure = exposed.entries[i];
        RequestHostTiming& timing      = exposure.request->host_timing;
        timing.expose_engine(phase, elapsed,
                             current_host_work_class_ == HostWorkClass::Decode &&
                                 current_decode_contains(exposure.lane));
    }
}

template <class Instance>
void EngineCore<Instance>::finish_engine_phase(const HostPhaseMeasurement& measurement,
                                               EngineHostPhase phase) noexcept {
    const std::uint64_t wall    = elapsed_ns(measurement.started, Clock::now());
    const std::uint64_t nested  = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    const std::uint64_t own     = wall > nested ? wall - nested : 0;
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    switch (phase) {
    case EngineHostPhase::Boundary:
        stats.engine_boundary_ns += own;
        break;
    case EngineHostPhase::CommitOutput:
        stats.engine_commit_output_ns += own;
        break;
    case EngineHostPhase::Maintenance:
        stats.engine_maintenance_ns += own;
        break;
    }
    add_class_host_time(own, 0);
    expose_engine_phase(measurement.exposed, phase, own);
    worker_accounted_elapsed_ns_ += own;
}

template <class Instance>
void EngineCore<Instance>::record_program_timing(runtime::ExecutionTiming timing,
                                                 const ActiveExposureSet& exposed) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    stats.program_submit_ns += timing.submit_host_ns;
    stats.program_post_ns += timing.post_host_ns;
    stats.device_wait_ns += timing.device_wait_ns;
    stats.constraint_draft_wait_ns += timing.constraint_draft_wait_ns;
    add_class_host_time(timing.host_ns(), timing.device_wait_ns);
    for (std::size_t i = 0; i < exposed.size; ++i) {
        const ActiveExposure& exposure = exposed.entries[i];
        RequestHostTiming& request     = exposure.request->host_timing;
        request.expose_program(timing, current_host_work_class_ == HostWorkClass::Decode &&
                                           current_decode_contains(exposure.lane));
    }
    worker_accounted_elapsed_ns_ += timing.elapsed_ns();
}

template <class Instance>
void EngineCore<Instance>::finish_program_call(const HostPhaseMeasurement& measurement,
                                               runtime::ExecutionTiming timing) noexcept {
    const std::uint64_t wall     = elapsed_ns(measurement.started, Clock::now());
    const std::uint64_t nested   = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    const std::uint64_t observed = timing.elapsed_ns() + nested;
    if (wall > observed) { timing.submit_host_ns += wall - observed; }
    record_program_timing(timing, measurement.exposed);
}

template <class Instance>
void EngineCore<Instance>::record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                                         std::uint64_t RuntimeHostWorkStats::*invocation_member,
                                         Clock::time_point started) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    stats.*elapsed_member += elapsed_ns(started, Clock::now());
    ++(stats.*invocation_member);
}

template <class Instance>
void EngineCore<Instance>::publish_runtime_stats() {
    HostPhaseMeasurement measurement = begin_host_phase();
    std::optional<nvtx::ScopedRange> phase_range;
    phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
    const Clock::time_point detail_started = Clock::now();
    std::optional<nvtx::ScopedRange> detail_range;
    detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
    RuntimeStats snapshot                     = cumulative_stats_;
    // V10-85: the expert fill's own timers. They live in a process-wide counter rather than on the
    // engine (core/expert_stage_stats.h says why: the two writers, the Host tier and the pool,
    // share no other object), so they are copied in at publication instead of accumulated here.
    // The number is monotonic like every other field in this struct, which is what lets a reader
    // take an interval by subtraction.
    const auto& expert_stage                  = ninfer::core::expert_stage_stats();
    snapshot.expert_stage_read_seconds        = expert_stage.read_seconds;
    snapshot.expert_stage_copy_seconds        = expert_stage.copy_seconds;
    snapshot.expert_stage_layer_seconds       = expert_stage.stage_seconds;
    snapshot.expert_stage_layers              = expert_stage.layers;
    const auto physical                       = instance_.program->physical_usage();
    snapshot.device_state_occupied_slots      = physical.occupied.state_slots;
    snapshot.device_main_kv_occupied_pages    = physical.occupied.main_kv_pages;
    snapshot.device_backend_kv_occupied_pages = physical.occupied.backend_kv_pages;
    // 13.4: the KV slow dial's window input - the highest edge occupancy sampled this window.
    // Sampled here because this is the one place the engine already reads the pool's own counters,
    // and a snapshot taken at publication time is what the dial would see anyway; the window
    // maximum is kept so a step is not judged on the moment right after a batch released its
    // pages.
    if (physical.capacity.main_kv_pages != 0) {
        const double occupancy = static_cast<double>(physical.occupied.main_kv_pages) /
                                 static_cast<double>(physical.capacity.main_kv_pages);
        if (occupancy > kv_window_peak_) { kv_window_peak_ = occupancy; }
    }

    // Per-request projection: gathered at the gauge moment so one reader sees one consistent set.
    std::vector<RequestSnapshot> rows;
    rows.reserve(pending_.size() + paused_.size() + max_concurrency_);
    const auto row_for = [](const std::shared_ptr<Request>& request, bool resident,
                            const char* state) {
        RequestSnapshot row;
        row.id                   = request->id;
        row.prompt_tokens        = request->prompt_summary.prompt_tokens;
        row.generated_tokens     = static_cast<std::uint32_t>(request->generated.size());
        row.preemptions          = request->preemption_count;
        row.snapshot_restores    = request->snapshot_restores;
        row.direct_restores      = request->direct_restores;
        row.replay_restores      = request->replay_restores;
        row.replayed_tokens      = request->replayed_tokens;
        row.recovery             = request->recovery;
        row.recovery_pending     = request->recovery_pending;
        row.resident             = resident;
        row.state                = state;
        row.owner                = "generation";
        if (request->last_token) {
            row.last_progress_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    request->last_token->time_since_epoch())
                    .count());
        }
        return row;
    };
    const auto state_name = [](EngineRequestState state) -> const char* {
        switch (state) {
        case EngineRequestState::Waiting: return "waiting";
        case EngineRequestState::Materializing: return "materializing";
        case EngineRequestState::Prefill: return "prefill";
        case EngineRequestState::Replay: return "replay";
        case EngineRequestState::Pausing: return "pausing";
        case EngineRequestState::Paused: return "paused";
        case EngineRequestState::DecodeReady: return "decode";
        case EngineRequestState::ControlReady: return "control";
        case EngineRequestState::ModelFinished: return "finishing";
        }
        return "waiting";
    };

    {
        std::lock_guard lock(queue_mutex_);
        snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
        for (const auto& request : pending_) {
            if (request != nullptr) { rows.push_back(row_for(request, false, "waiting")); }
        }
    }
    snapshot.prefilling_requests              = 0;
    snapshot.paused_requests                  = static_cast<std::uint32_t>(paused_.size());
    snapshot.replaying_requests               = 0;
    snapshot.host_context_occupied_bytes      = physical.occupied.host_bytes;
    snapshot.host_state_occupied_slots        = physical.host_state_slots;
    snapshot.host_kv_occupied_bytes           = physical.host_kv_bytes;
    snapshot.host_context_reserved_bytes      = physical.host_reserved_bytes;
    snapshot.host_context_peak_occupied_bytes = physical.host_peak_occupied_bytes;
    snapshot.materializing_requests           = materializing_.has_value() ? 1U : 0U;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] == nullptr) { continue; }
        ++snapshot.running_requests;
        if (slots_[lane]->is_prefilling()) { ++snapshot.prefilling_requests; }
        if (slots_[lane]->is_replaying()) { ++snapshot.replaying_requests; }
        if (slots_[lane]->is_decode_ready()) { ++snapshot.decode_ready_requests; }
        if (slots_[lane]->capture_pending) { ++snapshot.capture_pending_requests; }
        if (slots_[lane]->terminal_reason) { ++snapshot.terminal_pending_requests; }
        rows.push_back(row_for(slots_[lane], true, state_name(slots_[lane]->model_state)));
    }
    // R2: the active-lane count that sizes the smooth swap budget. The idle state machine runs when
    // this gauge is back at zero, so the window's high-water mark is the active batch width the
    // previous round actually served (C1 vs C4 vs C8). Worker-thread single writer; the idle
    // boundary exchanges it back to zero after consuming.
    if (snapshot.running_requests > 0) {
        std::uint32_t peak = adaptive_active_lane_peak_.load(std::memory_order_relaxed);
        while (snapshot.running_requests > peak &&
               !adaptive_active_lane_peak_.compare_exchange_weak(
                   peak, snapshot.running_requests, std::memory_order_relaxed)) {
        }
    }
    for (const auto& request : paused_) {
        if (request != nullptr) { rows.push_back(row_for(request, false, "paused")); }
    }
    detail_range.reset();
    record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                  &RuntimeHostWorkStats::stats_publication_invocations, detail_started);
    phase_range.reset();
    finish_engine_phase(measurement, EngineHostPhase::Maintenance);
    snapshot.host_work = cumulative_stats_.host_work;
    // The monitor's memory gauges ride the same publication. Taken on the worker, where
    // program::memory_summary is a plain struct copy of single-writer state, so /monitor/snapshot
    // never has to queue behind an execution round (see EngineCore::memory_summary).
    const MemorySummary memory = instance_.program->memory_summary();
    std::lock_guard lock(stats_mutex_);
    published_stats_    = snapshot;
    published_requests_ = std::move(rows);
    published_memory_   = memory;
    memory_published_   = true;
}

template <class Instance>
void EngineCore<Instance>::record_context_work(
    const typename ModelContract::ContextProgress& progress,
    const std::shared_ptr<Request>& owner) {
    const auto& op = progress.operations;
    cumulative_stats_.state_moves += op.state_moves;
    cumulative_stats_.state_forks += op.state_forks;
    if (progress.kind == decltype(progress.kind)::Bind) {
        cumulative_stats_.materialization_state_forks += op.state_forks;
    }
    cumulative_stats_.state_restores += op.state_restores;
    cumulative_stats_.pressure_spill_pages += op.pressure_spill_pages;
    cumulative_stats_.partial_tail_cow_pages += op.partial_tail_cow_pages;
    std::uint64_t longest_transfer_ns = 0;
    for (const auto& transfer : progress.transfers) {
        const auto direction = static_cast<std::size_t>(transfer.direction);
        std::array<std::uint64_t*, 3> bytes{}, units{};
        std::array<double*, 3> seconds{};
        switch (transfer.resource) {
        case ContextResourceClass::State:
            bytes   = {&cumulative_stats_.state_d2h_bytes, &cumulative_stats_.state_h2d_bytes,
                       &cumulative_stats_.state_d2d_bytes};
            units   = {&cumulative_stats_.state_d2h_count, &cumulative_stats_.state_h2d_count,
                       &cumulative_stats_.state_d2d_count};
            seconds = {&cumulative_stats_.state_d2h_seconds, &cumulative_stats_.state_h2d_seconds,
                       &cumulative_stats_.state_d2d_seconds};
            break;
        case ContextResourceClass::MainKV:
            bytes   = {&cumulative_stats_.main_kv_d2h_bytes, &cumulative_stats_.main_kv_h2d_bytes,
                       &cumulative_stats_.main_kv_d2d_bytes};
            units   = {&cumulative_stats_.main_kv_d2h_pages, &cumulative_stats_.main_kv_h2d_pages,
                       &cumulative_stats_.main_kv_d2d_pages};
            seconds = {&cumulative_stats_.main_kv_d2h_seconds,
                       &cumulative_stats_.main_kv_h2d_seconds,
                       &cumulative_stats_.main_kv_d2d_seconds};
            break;
        case ContextResourceClass::BackendKV:
            bytes   = {&cumulative_stats_.backend_kv_d2h_bytes,
                       &cumulative_stats_.backend_kv_h2d_bytes,
                       &cumulative_stats_.backend_kv_d2d_bytes};
            units   = {&cumulative_stats_.backend_kv_d2h_pages,
                       &cumulative_stats_.backend_kv_h2d_pages,
                       &cumulative_stats_.backend_kv_d2d_pages};
            seconds = {&cumulative_stats_.backend_kv_d2h_seconds,
                       &cumulative_stats_.backend_kv_h2d_seconds,
                       &cumulative_stats_.backend_kv_d2d_seconds};
            break;
        }
        *bytes.at(direction) += transfer.work.payload_bytes;
        longest_transfer_ns = std::max(longest_transfer_ns, transfer.elapsed_ns);
        *units.at(direction) +=
            transfer.resource == ContextResourceClass::State ? transfer.units : transfer.page_count;
        *seconds.at(direction) += transfer.elapsed_ns * 1.0e-9;
        cumulative_stats_.actual_context_transfer_seconds += transfer.elapsed_ns * 1.0e-9;
        if (owner) {
            if (!owner->first_output_timing) {
                auto& observed =
                    owner->context_transfers.at(static_cast<std::size_t>(transfer.resource))
                        .at(direction);
                observed.bytes += transfer.work.payload_bytes;
                observed.seconds += transfer.elapsed_ns * 1.0e-9;
            }
            if (transfer.direction == ContextTransferDirection::DeviceToHost) {
                owner->device_to_host_bytes += transfer.work.payload_bytes;
            }
            if (transfer.direction == ContextTransferDirection::HostToDevice) {
                owner->host_to_device_bytes += transfer.work.payload_bytes;
            }
        }
    }
    // upstream a754fcf3: an expensive restore (bind after a pause) earns a longer service
    // slice. The longest transfer of the bind is this engine's recovery-cost proxy; the
    // turn is still bounded by the scheduler's maximum service allowance.
    if (owner && materializing_ && materializing_->resumed &&
        progress.kind == decltype(progress.kind)::Bind) {
        scheduler_.recovery_work(owner->id, longest_transfer_ns);
    }
}

template <class Instance>
void EngineCore<Instance>::record_first_output(const std::shared_ptr<Request>& request) {
    const auto now                   = Clock::now();
    auto& snapshot                   = request->first_output_timing.emplace();
    snapshot.elapsed_seconds         = elapsed_ns(request->submitted, now) * 1.0e-9;
    snapshot.initial_binding_seconds = request->initial_binding_ns * 1.0e-9;
    snapshot.engine                  = request->host_timing.public_snapshot();
    snapshot.prefill                 = request->prefill_work;
    snapshot.replay                  = request->replay_work;
    snapshot.scheduling              = {
                     .preemptions       = request->preemption_count,
                     .snapshot_restores = request->snapshot_restores,
                     .replay_restores   = request->replay_restores,
                     .replayed_tokens   = request->replayed_tokens,
                     .paused_ns =
            request->paused_ns + (request->paused_at ? elapsed_ns(*request->paused_at, now) : 0),
                     .device_to_host_bytes = request->device_to_host_bytes,
                     .host_to_device_bytes = request->host_to_device_bytes,
    };
    snapshot.computed_prefill_tokens = request->computed_prompt_tokens;
    snapshot.context_transfers       = request->context_transfers;
}

template <class Instance>
void EngineCore<Instance>::record_execution_work(GenerationWorkTiming& work,
                                                 ExecutionTiming timing) noexcept {
    work.submit_seconds += timing.submit_host_ns * 1.0e-9;
    work.wait_seconds += timing.device_wait_ns * 1.0e-9;
    work.post_seconds += timing.post_host_ns * 1.0e-9;
    work.gpu_seconds += timing.gpu_elapsed_ns * 1.0e-9;
}

} // namespace ninfer::runtime
