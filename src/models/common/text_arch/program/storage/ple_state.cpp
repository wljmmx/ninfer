#include "models/common/text_arch/program/storage/ple_state.h"

#include "models/common/text_arch/execution/parameters.h"
#include "core/transfer.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::detail {
std::unique_ptr<ple::Stage>
make_ple_stage(const execution::Parameters& parameters, const DeviceContext& context,
               std::uint32_t prefill_chunk) {
    return ple::make_stage(parameters, context, prefill_chunk);
}

PleProgramState::PleProgramState(std::unique_ptr<ple::Stage> stage) noexcept
    : stage_(std::move(stage)) {}

PleProgramState::~PleProgramState() = default;

void PleProgramState::window_opened(std::int32_t tokens, bool deferred) noexcept {
    open_     = true;
    deferred_ = deferred;
    tokens_   = tokens;
}

void PleProgramState::window_closed() noexcept {
    open_     = false;
    deferred_ = false;
    tokens_   = 0;
}

bool PleProgramState::commit_verify(const Tensor& accepted, std::size_t layers,
                                    CudaExecutionView execution) {
    if (!stage_ || !open_ || !deferred_) { return false; }
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        if (stage_->has_layer(layer)) stage_->commit(layer, accepted, execution);
    }
    // The hash is a Host computation, so the tail it continues from needs the accepted prefix on the
    // Host. The counts arrive from the verifier's Device tensor; the round already pays one readback
    // for its licensed tokens, and this one is [batch] ints behind the same stream.
    const auto batch = static_cast<std::size_t>(stage_->window_batch());
    std::array<std::uint32_t, kMaximumConcurrency> host{};
    core::copy_bytes(host.data(), accepted.data, batch * sizeof(std::int32_t),
                     core::TransferDirection::DeviceToHost, execution.stream);
    CUDA_CHECK(cudaStreamSynchronize(execution.stream));
    stage_->advance_tail(std::span<const std::uint32_t>(host.data(), batch));
    stage_->end(execution);
    window_closed();
    return true;
}

void PleProgramState::close_window(CudaExecutionView execution) {
    if (!stage_ || !open_) { return; }
    // Every PLE block was committed by run_layers as it applied, so only the hash tail is left: it
    // moves by the same live columns the pool did.
    stage_->advance_tail({});
    stage_->end(execution);
    window_closed();
}

void PleProgramState::abort_window(CudaExecutionView execution) noexcept {
    if (!stage_ || !open_) { return; }
    try {
        stage_->end(execution);
    } catch (...) {}
    window_closed();
}

void PleProgramState::reset_lane(std::int32_t lane, CudaExecutionView execution) {
    if (!stage_ || lane < 0 || std::uint32_t(lane) >= stage_->max_batch()) { return; }
    stage_->reset_slot(lane, execution);
}

} // namespace ninfer::models::text_arch::detail
