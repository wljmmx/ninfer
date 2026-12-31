#pragma once

// Module-internal entry point for the wide BF16 Tensor-Core fused pair (Strata v0.2.47 HC wide
// windows T=9..24 and, with NG4, T=25..32). task-62: default ON; an explicit
// NINFER_HC_BF16TC=0|false (or the per-feature NG4/FUSE_RED=0|false switches) opts out.
//
// This is the wide-window sibling of ops::hc_fused_pair (the one-column P1 SIMT pair):
// for every column m of the rectangle it computes
//   R' = residual + injection * block_output        (BF16 seam, FP32 FMA)
//   xn = GroupedOffsetNorm(R')                      (unit offset, BF16)
//   lo = SiLU((down * xn) / 4)                      (BF16)
//   injection_out = 2 * sigmoid((inject * xn) / 4)  (FP32)
//   block_input = sum_s sigmoid((up * lo)[s*W+d]) * xn[d,s] / 4   (BF16)
// with BF16 tensor-core down/up and a private FP32 accumulation order. The residual,
// normalized and weight layout follows ninfer's hc_combine_norm + hc_mix contract;
// the numeric ordering is this kernel's own and must be gated by PPL / greedy ids
// like any other kernel variant.
//
// Returns false without touching any output when the wide switch is off, the column count
// is outside the wide range, the geometry cannot tile, or (for T=25..32) the NG4
// dynamic shared-memory opt-in cannot be set up; the caller then runs the existing
// hc_combine_norm + hc_mix (or hc_fused_pair) route unchanged. Operand errors throw
// exactly like hc_mix / hc_combine_norm.
//
// The caller (currently the family's hc_combine / hc_mix_into in
// src/models/qwen3_8_flash/execution/hc.cpp) must gate on weights.compact(): the wide
// pair consumes the compact BF16 HcMixWeights form only.

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/wide_pair_policy.h"

namespace ninfer::ops::detail::hc {

// Workspace query matching the wide pair's own layout: n_tokens * bf_nkc * (rank + 4)
// FP32 down partials followed by n_tokens * rank BF16 low-rank activations. Returns 0
// when the geometry/token count is outside the tiled domain.
[[nodiscard]] inline std::size_t hc_fused_pair_wide_workspace_bytes(std::int32_t tokens) {
    const auto& geometry = hc_geometry();
    if (tokens < wide_policy::kMinTokens || tokens > wide_policy::kNg4MaxTokens) { return 0; }
    return wide_policy::workspace_bytes(tokens, geometry.width, geometry.rank);
}

bool hc_fused_pair_wide(const Tensor& residual, const Tensor& block_output,
                        const Tensor& injection, const Tensor& next_norm_weight, float epsilon,
                        const HcMixWeights& weights, WorkspaceArena& workspace,
                        Tensor& updated_residual, Tensor& normalized, Tensor& block_input,
                        Tensor& injection_out, DeviceExecutionView execution);

}  // namespace ninfer::ops::detail::hc
