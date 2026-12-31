// Host wrapper for the wide BF16 Tensor-Core fused HC pair (default ON since task-62; explicit
// NINFER_HC_BF16TC*=0|false opts out). See wide_pair.h and kernel/fused_gr_wide.cu for the
// numerics, the Strata origins and the skipped parts.

#include "ops/gated_residual/wide_pair.h"

#include "core/device.h"
#include "ops/common/operand_checks.h"
#include "ops/gated_residual/kernel/fused_gr_wide.cuh"
#include "ops/gated_residual/mix/operands.h"
#include "ops/gated_residual/operands.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ninfer::ops::detail::hc {
namespace {

constexpr const char* kOp = "hc_fused_pair_wide";

// FUSE_RED needs one unsigned counter per down row group (rank/64 + 1 <= 6), one set per
// stream, zeroed before its first use. The last CTA of each row group resets its counter,
// so a completed launch leaves the set zero for the next launch on the same stream. A
// stream that is capturing and has no counter set yet falls back to the separate reduce
// kernel (never allocate during capture).
unsigned* fuse_counters(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    static std::mutex mutex;
    static std::unordered_map<cudaStream_t, unsigned*> counters;
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = counters.find(stream);
    if (found != counters.end()) { return found->second; }
    if (capturing) { return nullptr; }
    unsigned* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), 256U * sizeof(unsigned)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(p, 0, 256U * sizeof(unsigned), stream) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(p);
        return nullptr;
    }
    counters.emplace(stream, p);
    return p;
}

}  // namespace

bool hc_fused_pair_wide(const Tensor& residual, const Tensor& block_output,
                        const Tensor& injection, const Tensor& next_norm_weight, float epsilon,
                        const HcMixWeights& weights, WorkspaceArena& workspace,
                        Tensor& updated_residual, Tensor& normalized, Tensor& block_input,
                        Tensor& injection_out, DeviceExecutionView execution) {
    const auto& geometry = hc_geometry();
    const std::int32_t columns = residual.ne[2];
    if (!wide_policy::eligible(columns, geometry.width, geometry.rank)) { return false; }

    // Same operand contract as hc_combine_norm + hc_mix (Block form): the residual output
    // may alias the residual input exactly, everything else that is an output is disjoint
    // from the inputs; injection_out may alias the injection input exactly (the prep
    // kernel consumes the old coefficients before the reduce kernel writes the new ones).
    const Operands oh = validate(Form::CombineNorm, residual, &block_output, &injection,
                                 &next_norm_weight, epsilon, &updated_residual, &normalized,
                                 execution, kOp);
    if (oh.columns != columns) {
        throw std::invalid_argument(std::string(kOp) + ": column count changed during validation");
    }
    const mix::Weights mw{mix::Kind::Block, weights.down_injection, weights.up};
    const mix::Operands om = mix::validate(mw, normalized, block_input, &injection_out, execution);
    if (om.columns != columns) {
        throw std::invalid_argument(std::string(kOp) + ": column counts differ");
    }
    const std::size_t injection_bytes =
        static_cast<std::size_t>(columns) * 4U * sizeof(float);
    if (static_cast<const void*>(om.injection) != static_cast<const void*>(oh.injection)) {
        operand::disjoint(operand::range(oh.injection, injection_bytes, kOp),
                          operand::range(om.injection, injection_bytes, kOp), kOp);
    }

    const std::size_t bytes = wide_policy::workspace_bytes(columns, geometry.width, geometry.rank);
    if (bytes == 0) { return false; }
    const auto scope = workspace.scope();
    const DeviceSpan storage = workspace.alloc_bytes(bytes, 256);
    if (storage.bytes < bytes) {
        throw std::runtime_error(std::string(kOp) + ": workspace shorter than the layout");
    }
    // The arena is caller-owned scratch; it must not overlap any live operand of this call.
    mix::validate_scratch(mw, normalized, block_input, &injection_out, storage);
    const auto work = operand::range(storage.data, storage.bytes, kOp);
    const std::size_t W = static_cast<std::size_t>(geometry.width);
    const std::size_t D = W * 4U;
    const std::size_t M = static_cast<std::size_t>(columns);
    operand::disjoint(work,
                      operand::range(oh.input, D * M * sizeof(std::uint16_t), kOp), kOp);
    operand::disjoint(work,
                      operand::range(oh.residual, D * M * sizeof(std::uint16_t), kOp), kOp);
    operand::disjoint(work,
                      operand::range(oh.block, W * M * sizeof(std::uint16_t), kOp), kOp);
    operand::disjoint(work,
                      operand::range(oh.weight, W * 4U * sizeof(std::uint16_t), kOp), kOp);
    operand::disjoint(work, operand::range(oh.injection, injection_bytes, kOp), kOp);

    fused::wide::Args args{};
    args.norm  = static_cast<const __nv_bfloat16*>(oh.weight);
    args.pair  = static_cast<const __nv_bfloat16*>(weights.down_injection.qdata);
    args.up    = static_cast<const __nv_bfloat16*>(weights.up.qdata);
    args.eps   = epsilon;
    args.tokens = columns;
    args.width  = geometry.width;
    args.rank   = geometry.rank;
    const auto* residual_in   = static_cast<const __nv_bfloat16*>(oh.input);
    auto* residual_out        = static_cast<__nv_bfloat16*>(oh.residual);
    auto* normalized_out      = static_cast<__nv_bfloat16*>(oh.normalized);
    const auto* block_in      = static_cast<const __nv_bfloat16*>(oh.block);
    auto* block_input_out     = static_cast<__nv_bfloat16*>(om.output);
    for (int t = 0; t < columns; ++t) {
        auto& token = args.token[t];
        token.residual     = residual_in + static_cast<std::size_t>(t) * D;
        token.residual_out = residual_out + static_cast<std::size_t>(t) * D;
        token.normalized   = normalized_out + static_cast<std::size_t>(t) * D;
        token.block        = block_in + static_cast<std::size_t>(t) * W;
        token.injection    = oh.injection + static_cast<std::size_t>(t) * 4U;
        token.injection_out = om.injection + static_cast<std::size_t>(t) * 4U;
        token.block_input  = block_input_out + static_cast<std::size_t>(t) * W;
    }

    unsigned* fuse_done = nullptr;
    if (wide_policy::fuse_red_enabled()) { fuse_done = fuse_counters(execution.stream); }
    if (!fused::wide::launch(args, storage.data, fuse_done, execution.stream)) { return false; }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace ninfer::ops::detail::hc
