#pragma once

// Device-facing description of the wide BF16 Tensor-Core fused HC pair (default ON since task-62;
// explicit NINFER_HC_BF16TC*=0|false opts out).
//
// Per-token pointers: ninfer's hyper-connection tensors are contiguous with ne[0] as
// the innermost axis, so the logical [width, 4, tokens] residual/normalized is laid
// out as [token][stream][feature] and each token owns a contiguous 4*width slice.
// block_input is [token][feature]. injection is [token][4] FP32. That is exactly the
// per-token contiguous layout Strata's wide BF16TC kernels (f85220444/9f99c1991) use,
// except the activations are BF16 here instead of FP32.

#include "ops/gated_residual/geometry.h"
#include "ops/gated_residual/wide_pair_policy.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::hc::fused::wide {

struct TokenArgs {
    const __nv_bfloat16* residual;    // [4 * width], stream-major [stream][feature]
    __nv_bfloat16* residual_out;      // [4 * width], may equal residual (in place)
    __nv_bfloat16* normalized;        // [4 * width]
    const __nv_bfloat16* block;       // [width]
    const float* injection;           // [4] previous (already activated) coefficients
    float* injection_out;             // [4] new coefficients; may equal injection
    __nv_bfloat16* block_input;       // [width]
};

struct Args {
    TokenArgs token[wide_policy::kNg4MaxTokens];
    const __nv_bfloat16* norm;   // [4, width] (ne[0] = width contiguous)
    const __nv_bfloat16* pair;   // [rank + 4, 4 * width], rows 0..rank-1 down, then four inject
    const __nv_bfloat16* up;     // [4 * width, rank], row = stream * width + feature
    float eps = 1.0e-6F;
    int tokens = 0;
    int width = 0;
    int rank = 0;
};

// Launch prep -> down -> (fused or separate reduce) -> up on `stream`. `workspace` is
// wide_policy::workspace_bytes(tokens, width, rank) bytes, 256-byte aligned. When
// `fuse_done` is non-null the down kernel's last CTA per row group performs the
// reduction instead of launching the separate reduce kernel (the counters must be
// zeroed on entry and self-reset; the caller owns them and must not share them across
// concurrent launches). Returns false before launching anything only when the NG=4
// dynamic shared-memory opt-in cannot be established on this device; in that case the
// caller falls back to the existing route without outputs having been touched.
bool launch(const Args& args, void* workspace, unsigned* fuse_done, cudaStream_t stream);

}  // namespace ninfer::ops::detail::hc::fused::wide
