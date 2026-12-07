#include "ops/moe/routed_swiglu/cuda/dispatch.h"

#include <array>

namespace ninfer::ops::detail::moe_routed {
namespace {

// The Qwen4-35B-A3B row with GGML-encoded experts: H=2048, I=512, E=256, K=8. Its scratch is one
// CTA's staging area (top_k x intermediate products plus the per-route coefficients) and does not
// grow with the token count, so the boundary list only keeps the pricer from quoting slices it never
// runs. The geometry never takes the blocked form (that form is gated on E=512/K=10), so the scalar
// per-route kernels are the whole plan.
constexpr int kGgmlFirst = 1;
constexpr std::array kAllocationBoundaries{kGgmlFirst};
constexpr int kTopK         = 8;
constexpr int kIntermediate = 512;
constexpr int kHidden       = 2048;
constexpr int kExperts      = 256;

Plan select_plan(int tokens, bool shared) {
    (void)tokens;
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::GgmlBlock;
    plan.ggml = {.top_k        = kTopK,
                 .intermediate = kIntermediate,
                 .hidden       = kHidden,
                 .experts      = kExperts,
                 .shared       = shared};
    return plan;
}

} // namespace

const ShapePolicy& ggml_h2048_i512_e256_k8() {
    static const ShapePolicy policy{.select                = select_plan,
                                    .allocation_boundaries = kAllocationBoundaries};
    return policy;
}

} // namespace ninfer::ops::detail::moe_routed
