#pragma once

#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_cuda::routing {

enum class RouterAlgorithm : std::uint8_t { Vector, TokenTile, Mma };

struct RouterPlan {
    RouterAlgorithm algorithm = RouterAlgorithm::Vector;
    bool programmatic         = false;
    bool count_assignments    = false;
};

struct RouteStorage {
    float* scores    = nullptr;
    int* local_ranks = nullptr;
    int* tile_counts = nullptr;
};

void launch_route(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                  const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                  const MoeExecutionHints& hints, CudaExecutionView execution);

// Two-phase form (loop adapter kMoeGate hook): write the router logits into an FP32 scores plane
// [score_rows, T] (token t at scores[t * score_rows + e], the layout the select expects), let the
// caller add a LoRA delta to rows [0, E), then select top-k from the same plane.
void launch_router_logits(const Tensor& x, const Weight& control, float* scores,
                          const RouterPlan& plan, CudaExecutionView execution);
void launch_route_select_from_scores(const float* scores, int experts, const ExpertRoutes& routes,
                                     const Tensor& shared, const RouterPlan& plan, int tokens,
                                     CudaExecutionView execution);

template <class Arena>
RouteStorage allocate_route(Arena& arena, const RouterPlan& plan, int tokens, int experts) {
    const int rows =
        plan.algorithm == RouterAlgorithm::TokenTile ? (experts + 1) * 4 : (experts + 4) / 4 * 4;
    auto scores = arena.alloc(DType::FP32, {rows, tokens});
    return {static_cast<float*>(scores.data)};
}

} // namespace ninfer::ops::detail::moe_cuda::routing
