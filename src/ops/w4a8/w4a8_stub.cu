// sm_75 (Turing) stub for the W4A8 int8 tensor-core routes.
//
// The W4A8 kernels drive mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, an INT8 tensor-core
// instruction that requires sm_80 or higher. Turing (sm_75, the rtx2080ti target) has no INT8
// tensor core, so the real w4a8_gemm.cu cannot be compiled for this architecture. These stubs
// keep the ninfer_ops library linkable and keep every dispatcher honest: every *_supported()
// query returns false, so the planner falls back to the bf16 / q4 / q5 kernels that Turing
// supports natively. The *_linear_add / *_swiglu / *_proj entry points are unreachable because
// their *_supported() guards are false; they throw to make a misroute loud rather than silent.

#include "ninfer/ops/w4a8.h"

#include <stdexcept>

namespace ninfer::ops {

bool w4a8_enabled() { return false; }

bool w4a8_supported(const Weight&, std::int32_t) { return false; }
bool w4a8_swiglu_supported(const Weight&, std::int32_t) { return false; }
bool w4a8_attn_input_supported(const Weight&, const Weight&, std::int32_t) { return false; }
bool w4a8_gdn_input_supported(const Weight&, const Weight&, std::int32_t) { return false; }

std::size_t w4a8_linear_add_workspace_capacity_bytes(std::int32_t, std::int32_t, std::int32_t,
                                                     std::int32_t) {
  return 0;
}
std::size_t w4a8_swiglu_workspace_capacity_bytes(std::int32_t, std::int32_t, std::int32_t,
                                                  std::int32_t) {
  return 0;
}
std::size_t w4a8_attn_input_workspace_capacity_bytes(std::int32_t, std::int32_t, std::int32_t,
                                                     std::int32_t, std::int32_t) {
  return 0;
}
std::size_t w4a8_gdn_input_workspace_capacity_bytes(std::int32_t, std::int32_t, std::int32_t,
                                                    std::int32_t, std::int32_t) {
  return 0;
}

void w4a8_linear_add(const Tensor&, const Weight&, Tensor&, WorkspaceArena&, cudaStream_t) {
  throw std::runtime_error("w4a8_linear_add: W4A8 int8 tensor-core route is unavailable on sm_75");
}
void w4a8_swiglu(const Tensor&, const Weight&, Tensor&, WorkspaceArena&, cudaStream_t) {
  throw std::runtime_error("w4a8_swiglu: W4A8 int8 tensor-core route is unavailable on sm_75");
}
void w4a8_attn_input_proj(const Tensor&, const Weight&, const Weight&, Tensor&, Tensor&, Tensor&,
                          Tensor&, WorkspaceArena&, cudaStream_t) {
  throw std::runtime_error("w4a8_attn_input_proj: W4A8 int8 tensor-core route is unavailable on sm_75");
}
void w4a8_gdn_input_proj(const Tensor&, const Weight&, const Weight&, Tensor&, Tensor&,
                         WorkspaceArena&, cudaStream_t) {
  throw std::runtime_error("w4a8_gdn_input_proj: W4A8 int8 tensor-core route is unavailable on sm_75");
}

}  // namespace ninfer::ops
