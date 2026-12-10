#include "ninfer/ops/gated_residual.h"

#include "ops/gated_residual/kernel/fused_gr.cuh"
#include "ops/gated_residual/operands.h"
#include "ops/gated_residual/mix/launch.h"
#include "ops/gated_residual/mix/operands.h"
#include "ops/gated_residual/mix/workspace.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace hc = detail::hc;
namespace mix = detail::hc::mix;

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
}

} // namespace ninfer::ops
