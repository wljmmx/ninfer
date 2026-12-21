#include "core/nvtx.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/operands.h"
#include "ops/moe/topk_softmax_route/dispatch.h"
#include "ops/moe/workspace.h"

namespace ninfer::ops {
namespace {
detail::moe_cuda::routing::RouterPlan select(const RouteProfile& profile, int tokens) {
    return profile.hidden == 2560 ? detail::moe_route::select_h2560_e512_k10(tokens)
                                  : detail::moe_route::select_h2048_e256_k8(tokens);
}

std::size_t route_bytes(const RouteProfile& profile, int tokens) {
    WorkspaceLayoutBuilder layout;
    (void)detail::moe_cuda::routing::allocate_route(layout, select(profile, tokens), tokens,
                                                    profile.experts);
    return layout.peak_bytes(1);
}
} // namespace

std::size_t topk_softmax_route_workspace_capacity_bytes(const RouteProfile& profile, int first,
                                                        int last) {
    detail::validate_route_profile(profile);
    detail::validate_interval(first, last);
    return detail::interval_capacity(first, last, detail::moe_route::allocation_boundaries(),
                                     detail::moe_route::kSliceTokens,
                                     [&](int tokens) { return route_bytes(profile, tokens); });
}

void topk_softmax_route(const Tensor& x, const RouteProfile& profile, const Weight& control,
                        ExpertRoutes& routes, Tensor& shared_coefficients, MemoryArena& workspace,
                        CudaExecutionView execution) {
    detail::validate_route_profile(profile);
    detail::MoeOperands operands("topk_softmax_route", execution);
    const int tokens = operands.input(x, profile.hidden);
    operands.control(control, profile);
    operands.routes(routes, profile.top_k, tokens, true);
    operands.coefficient(shared_coefficients, tokens, true);
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(detail::aligned_scratch(
        workspace, topk_softmax_route_workspace_capacity_bytes(profile, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::TopkSoftmaxRoute, nvtx::Category::Moe, tokens);
    for (std::int64_t start = 0; start < tokens; start += detail::moe_route::kSliceTokens) {
        const int offset = static_cast<int>(start);
        const int count  = std::min(tokens - offset, detail::moe_route::kSliceTokens);
        auto scope       = scratch.scope();
        const auto plan  = select(profile, count);
        const auto storage =
            detail::moe_cuda::routing::allocate_route(scratch, plan, count, profile.experts);
        const ExpertRoutes result{routes.ids.slice(1, offset, count),
                                  routes.coefficients.slice(1, offset, count)};
        detail::moe_cuda::routing::launch_route(x.slice(1, offset, count), control, result,
                                                shared_coefficients.slice(0, offset, count), plan,
                                                storage, {}, execution);
    }
}

void moe_router_logits(const Tensor& x, const RouteProfile& profile, const Weight& control,
                       Tensor& logits, CudaExecutionView execution) {
    detail::validate_route_profile(profile);
    const int tokens     = x.ne[1];
    const int score_rows = (profile.experts + 4) / 4 * 4;
    if (logits.dtype != DType::FP32 || logits.ne[0] != score_rows || logits.ne[1] != tokens ||
        logits.nb[0] != static_cast<std::int64_t>(sizeof(float)) ||
        logits.nb[1] != static_cast<std::int64_t>(score_rows) * sizeof(float)) {
        throw std::invalid_argument("moe_router_logits: logits must be a contiguous FP32 [roundup(E,4),T] plane");
    }
    for (std::int64_t start = 0; start < tokens; start += detail::moe_route::kSliceTokens) {
        const int offset = static_cast<int>(start);
        const int count  = std::min(tokens - offset, detail::moe_route::kSliceTokens);
        const auto plan  = select(profile, count);
        const auto scores =
            static_cast<float*>(logits.data) + static_cast<std::size_t>(offset) * score_rows;
        detail::moe_cuda::routing::launch_router_logits(x.slice(1, offset, count), control, scores,
                                                       plan, execution);
    }
}

void moe_route_select_from_logits(const Tensor& logits, const RouteProfile& profile,
                                  ExpertRoutes& routes, Tensor& shared_coefficients,
                                  CudaExecutionView execution) {
    detail::validate_route_profile(profile);
    const int tokens     = logits.ne[1];
    const int score_rows = (profile.experts + 4) / 4 * 4;
    if (logits.dtype != DType::FP32 || logits.ne[0] != score_rows) {
        throw std::invalid_argument("moe_route_select_from_logits: logits are not the router score plane");
    }
    for (std::int64_t start = 0; start < tokens; start += detail::moe_route::kSliceTokens) {
        const int offset = static_cast<int>(start);
        const int count  = std::min(tokens - offset, detail::moe_route::kSliceTokens);
        const auto plan  = select(profile, count);
        const ExpertRoutes result{routes.ids.slice(1, offset, count),
                                  routes.coefficients.slice(1, offset, count)};
        const auto* scores =
            static_cast<const float*>(logits.data) + static_cast<std::size_t>(offset) * score_rows;
        detail::moe_cuda::routing::launch_route_select_from_scores(
            scores, profile.experts, result, shared_coefficients.slice(0, offset, count), plan,
            count, execution);
    }
}
} // namespace ninfer::ops
