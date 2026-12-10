#include "ninfer/ops/gated_residual.h"

#include "ops/gated_residual/kernel/fused_gr.cuh"
#include "ops/gated_residual/launch.h"
#include "ops/gated_residual/mix/launch.h"
#include "ops/gated_residual/mix/operands.h"
#include "ops/gated_residual/mix/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops {
namespace hc = detail::hc;
namespace mix = detail::hc::mix;

namespace {

bool verify_enabled() {
    static const bool enabled = std::getenv("NINFER_HC_FUSED_VERIFY") != nullptr;
    return enabled;
}

// NINFER_HC_FUSED_VERIFY: run the un-fused ops into the same buffers first, keep their outputs,
// then run the fused pair and report the per-tensor max|d|. One report per process.
struct VerifyBuffers {
    void* residual_in = nullptr;
    void* block = nullptr;
    void* injection_in = nullptr;
    void* residual_old = nullptr;
    void* normalized_old = nullptr;
    void* block_input_old = nullptr;
    void* injection_old = nullptr;
};

VerifyBuffers& verify_buffers(std::size_t d_bytes, std::size_t w_bytes, std::size_t k_bytes) {
    static VerifyBuffers buffers;
    if (buffers.residual_in == nullptr) {
        cudaMalloc(&buffers.residual_in, d_bytes);
        cudaMalloc(&buffers.block, w_bytes);
        cudaMalloc(&buffers.injection_in, k_bytes);
        cudaMalloc(&buffers.residual_old, d_bytes);
        cudaMalloc(&buffers.normalized_old, d_bytes);
        cudaMalloc(&buffers.block_input_old, w_bytes);
        cudaMalloc(&buffers.injection_old, k_bytes);
    }
    return buffers;
}

void report(const char* name, const void* a, const void* b, std::size_t bytes, bool is_bf16) {
    static unsigned char host_a[1 << 16];
    static unsigned char host_b[1 << 16];
    const std::size_t n = std::min<std::size_t>(bytes, sizeof(host_a));
    cudaMemcpy(host_a, a, n, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_b, b, n, cudaMemcpyDeviceToHost);
    double max_diff = 0.0;
    std::size_t max_at = 0;
    const std::size_t elems = is_bf16 ? n / 2 : n / 4;
    for (std::size_t i = 0; i < elems; ++i) {
        const double va = is_bf16
                              ? double(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(host_a)[i]))
                              : double(reinterpret_cast<const float*>(host_a)[i]);
        const double vb = is_bf16
                              ? double(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(host_b)[i]))
                              : double(reinterpret_cast<const float*>(host_b)[i]);
        const double diff = std::fabs(va - vb);
        if (diff > max_diff) {
            max_diff = diff;
            max_at = i;
        }
    }
    std::fprintf(stderr, "[hc-verify] %-14s max|d|=%.3e at %zu", name, max_diff, max_at);
    for (std::size_t i = 0; i < 4 && i < elems; ++i) {
        const double va = is_bf16
                              ? double(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(host_a)[i]))
                              : double(reinterpret_cast<const float*>(host_a)[i]);
        const double vb = is_bf16
                              ? double(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(host_b)[i]))
                              : double(reinterpret_cast<const float*>(host_b)[i]);
        std::fprintf(stderr, " [%zu] fused=%.7g old=%.7g", i, va, vb);
    }
    std::fprintf(stderr, "\n");
}

} // namespace

void hc_fused_pair(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                   const Tensor& next_norm_weight, float epsilon, const HcMixWeights& weights,
                   WorkspaceArena& workspace, Tensor& updated_residual, Tensor& normalized,
                   Tensor& block_input, Tensor& injection_out, DeviceExecutionView execution) {
    // Deferred combine_norm + mix for the Block form: the update/norm half folds into the down
    // projection's launch, so this call is two kernels where the un-fused path is three.
    const auto oh = hc::validate(hc::Form::CombineNorm, residual, &block_output, &injection,
                                 &next_norm_weight, epsilon, &updated_residual, &normalized,
                                 execution, "hc_fused_pair");
    if (oh.columns != 1) {
        throw std::invalid_argument("hc_fused_pair: only single-column (decode) passes are fused");
    }
    if (reinterpret_cast<std::uintptr_t>(oh.residual) !=
        reinterpret_cast<std::uintptr_t>(updated_residual.data)) {
        throw std::invalid_argument("hc_fused_pair: the updated residual view is not the output");
    }
    const mix::Weights mw{mix::Kind::Block, weights.down_injection, weights.up};
    const auto om = mix::validate(mw, normalized, block_input, &injection_out, execution);
    const auto plan    = mix::plan(mix::Kind::Block, om.columns);
    const auto scope   = workspace.scope();
    const auto scratch =
        mix::allocate_workspace(workspace, mix::layout(mix::Kind::Block, plan, om.columns));
    mix::validate_scratch(mw, normalized, block_input, &injection_out, scratch.storage);

    static int reports = 0;
    const bool verify  = reports < 6 && verify_enabled();
    const auto D          = std::size_t(hc::hc_geometry().width) * hc::kStreams;
    const auto W          = std::size_t(hc::hc_geometry().width);
    VerifyBuffers* bufs   = nullptr;
    if (verify) {
        bufs = &verify_buffers(D * 2, W * 2, hc::kStreams * sizeof(float));
        cudaMemcpyAsync(bufs->residual_in, oh.input, D * 2, cudaMemcpyDeviceToDevice,
                        execution.stream);
        cudaMemcpyAsync(bufs->block, oh.block, W * 2, cudaMemcpyDeviceToDevice, execution.stream);
        cudaMemcpyAsync(bufs->injection_in, oh.injection, hc::kStreams * sizeof(float),
                        cudaMemcpyDeviceToDevice, execution.stream);
        // The un-fused sequence on the real outputs, then keep its results.
        hc::launch(hc::Form::CombineNorm, oh, execution);
        const auto plan2  = mix::plan(mix::Kind::Block, om.columns);
        const auto scope2 = workspace.scope();
        const auto scratch2 =
            mix::allocate_workspace(workspace, mix::layout(mix::Kind::Block, plan2, om.columns));
        mix::launch(mix::Kind::Block, om, plan2, scratch2, execution);
        cudaMemcpyAsync(bufs->residual_old, oh.residual, D * 2, cudaMemcpyDeviceToDevice,
                        execution.stream);
        cudaMemcpyAsync(bufs->normalized_old, oh.normalized, D * 2, cudaMemcpyDeviceToDevice,
                        execution.stream);
        cudaMemcpyAsync(bufs->block_input_old, om.output, W * 2, cudaMemcpyDeviceToDevice,
                        execution.stream);
        cudaMemcpyAsync(bufs->injection_old, om.injection, hc::kStreams * sizeof(float),
                        cudaMemcpyDeviceToDevice, execution.stream);
        cudaMemcpyAsync(const_cast<void*>(oh.input), bufs->residual_in, D * 2,
                        cudaMemcpyDeviceToDevice, execution.stream);
        cudaMemcpyAsync(om.injection, bufs->injection_in, hc::kStreams * sizeof(float),
                        cudaMemcpyDeviceToDevice, execution.stream);
    }

    hc::fused::Args args{};
    args.residual_in   = reinterpret_cast<const __nv_bfloat16*>(oh.input);
    args.residual_out  = reinterpret_cast<__nv_bfloat16*>(oh.residual);
    args.block         = reinterpret_cast<const __nv_bfloat16*>(oh.block);
    args.injection     = oh.injection;
    args.norm          = reinterpret_cast<const __nv_bfloat16*>(oh.weight);
    args.pair          = reinterpret_cast<const __nv_bfloat16*>(om.down);
    args.normalized    = reinterpret_cast<__nv_bfloat16*>(oh.normalized);
    args.lo            = reinterpret_cast<__nv_bfloat16*>(scratch.activation);
    args.injection_out = om.injection;
    args.width         = hc::hc_geometry().width;
    args.rank          = hc::hc_geometry().rank;
    args.eps           = oh.epsilon;
    hc::fused::launch_fused_gr_down(args, execution.stream);
    mix::launch_up_only(mix::Kind::Block, om, plan, scratch, execution);
    if (verify) {
        cudaStreamSynchronize(execution.stream);
        std::fprintf(stderr, "[hc-verify] call %d (width=%d rank=%d)\n", reports, args.width,
                     args.rank);
        report("residual", oh.residual, bufs->residual_old, D * 2, true);
        report("normalized", oh.normalized, bufs->normalized_old, D * 2, true);
        report("block_input", om.output, bufs->block_input_old, W * 2, true);
        report("injection", om.injection, bufs->injection_old, hc::kStreams * sizeof(float), false);
        ++reports;
    }
}

} // namespace ninfer::ops
