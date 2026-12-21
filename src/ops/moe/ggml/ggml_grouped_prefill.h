#pragma once

#include "core/arena.h"
#include "ops/moe/ggml/ggml_experts.h"
#include "ninfer/ops/moe.h"

#include <cstddef>

// Resident, expert-major prefill for the GGML expert banks.
//
// The token form of this op runs one GEMV per route, so one expert's gate/up/down rows are read once
// per route that names it (~32 times at a 1024-token chunk) - about 15 GB of weight traffic a layer
// even when every expert is resident in VRAM. This form groups the routes by expert and reads an
// expert's rows once per tile, reusing them across all of that expert's routes. It is the first step
// of the Strata-style resident prefill: same address space (pool seats plus the pinned Host leg),
// a weight traffic of one expert-set per layer instead of one per route.
//
// NINFER_GGML_GROUPED=1 selects it from launch_routed_swiglu; the token form stays the default.
namespace ninfer::ops::detail::ggml {

// Scratch the grouped form needs for this shape (route lists, gated rows, down contributions).
[[nodiscard]] std::size_t grouped_prefill_workspace_bytes(int top_k, int intermediate, int hidden,
                                                          int experts, int tokens);

// True when these banks carry encodings the grouped kernels implement (Q4_K/Q5_K gate and up,
// Q5_K/Q6_K down) and every row width is a multiple of the 256-value block.
// Audit 232: with NINFER_GGML_GROUPED_IQ=1 the Flash-Next IQ expert banks are admitted as well -
// gate/up IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S (256-value blocks, mma16 family) and down Q2_0 /
// IQ4_NL (64-value stages in down_mma16_iq_kernel, I=640 is not a multiple of the 256 block).
// The gate is off by default, so the K-quant families' behaviour is unchanged.
[[nodiscard]] bool grouped_prefill_supported(const ExpertBanks& banks, int hidden,
                                             int intermediate, int experts, int top_k);

void launch_grouped_prefill(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                            int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                            const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                            cudaStream_t stream);

// Audit 235 (P1): Strata-style fused int8-IQ prompt-expert path for the Flash-Next geometry only
// (H=2560, I=640, E=512, top_k=10): gate/up IQ2_XXS..IQ3_S (5 types) + down Q2_0 / IQ4_NL.
// Enabled only by NINFER_GGML_GROUPED_IQINT8=1 (checked at the launch_routed_swiglu call site and
// in routed_swiglu_workspace_bytes); default off.  Separate workspace shape from the grouped
// prefill above (xa int8, H int8, sliced FP32 contributions).
[[nodiscard]] bool grouped_iq_int8_supported(const ExpertBanks& banks, int hidden,
                                             int intermediate, int experts, int top_k);
[[nodiscard]] std::size_t grouped_iq_int8_workspace_bytes(int top_k, int intermediate, int hidden,
                                                          int experts, int tokens);
void launch_grouped_iq_int8(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                            int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                            const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                            cudaStream_t stream);

} // namespace ninfer::ops::detail::ggml
