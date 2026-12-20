#pragma once

#include "ops/moe/kernels/cuda/launch.h"

#include <cstdlib>

namespace ninfer::ops::detail::moe_cuda::groupwise_int {

// Decode-batch expert-dedup schedule: opt-in experiment, default off. Sorts the batch's routes by
// expert and runs the gate/up pass over that permutation so routes sharing one expert are adjacent
// in the launch (same expert image hit in L1/L2 instead of re-reading it from DRAM). The per-route
// dot (per-lane ownership, fmaf order, warp reduction) is exactly the token kernel's.
inline bool token_dedup_enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("NINFER_MOE_TOKEN_DEDUP");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

// Decode-batch expert weight sharing: opt-in experiment, default off. Sorted by expert, a block
// takes one (row, expert) group, stages that expert's gate/up row in shared memory once and then
// lets each route of the group compute its own dot against the same staged weights. Every route
// still runs the same per-lane dot (same fmaf order / warp reduction): bit-identical.
inline bool token_share_enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("NINFER_MOE_TOKEN_SHARE");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

struct GroupedInfo {
    int jobs;
    int direct;
    int spread;
};

struct GroupedStorage {
    int* local_ranks  = nullptr;
    int* tile_counts  = nullptr;
    int* tile_bases   = nullptr;
    int* offsets      = nullptr;
    int* job_experts  = nullptr;
    int* job_columns  = nullptr;
    int* inverse      = nullptr;
    int* tokens       = nullptr;
    GroupedInfo* info = nullptr;
};

struct TokenPlan {
    int paths_per_block     = 1;
    int output_rows         = 1;
    bool single_token       = false;
    bool programmatic_input = false;
};

struct SharedPlan {
    TokenPlan token;
    int columns = 0; // Zero selects SIMT; otherwise the MMA column tile.
};

struct GroupedPlan {
    int columns            = 0;
    bool adaptive          = false;
    int spread_numerator   = 0;
    int spread_denominator = 0;
    int queued_ctas_per_sm = 0;
    int shared_columns     = 0;
    int direct_numerator   = 0;
    int direct_denominator = 0;
};

struct Plan {
    TokenPlan token;
    GroupedPlan group;
    SharedPlan shared;
    bool grouped = false;
};

struct ExpertStorage {
    float* token_activation  = nullptr;
    int* route_perm          = nullptr;
    void* grouped_activation = nullptr;
    void* grouped_io         = nullptr;
    void* shared_activation  = nullptr;
    float* routed_sum        = nullptr;
    // int8 route: quantised activations for the layer (one per token, not per routed slot) and the
    // float scale of each 64-wide group. Only the decode shape uses them; they are allocated
    // unconditionally because the cost is hidden * tokens bytes against megabyte-class buffers.
    std::int8_t* activation_i8 = nullptr;
    float* activation_scale    = nullptr;
    GroupedStorage groups;
};

void launch_group_count(const ExpertRoutes& routes, ExpertSubset subset, ShapeKind kind,
                        const GroupedStorage& storage, CudaExecutionView execution);
void launch_group_scan(const ExpertRoutes& routes, const GroupedPlan& plan, ShapeKind kind,
                       const GroupedStorage& storage, CudaExecutionView execution,
                       std::uint32_t* missed = nullptr);
void launch_group_index(const ExpertRoutes& routes, ShapeKind kind, const GroupedStorage& storage,
                        CudaExecutionView execution);

// port (sm_89): count and scan in one launch for a single-tile grouping (a decode step).
// `missed`, when not null, receives the routes the mask excluded (see routed_swiglu's note).
void launch_group_count_scan(const ExpertRoutes& routes, ExpertSubset subset, const GroupedPlan& plan,
                             ShapeKind kind, const GroupedStorage& storage,
                             CudaExecutionView execution, std::uint32_t* missed = nullptr);

// port (sm_89): O1's coverage test (see route_coverage). One block reduces over every assignment and
// stores the count, so a covered layer and an uncovered one are told apart by one word rather than
// by a read-back of the ids. Independent of the expert format: it reads only ids and mask.
void launch_route_coverage(const std::int32_t* ids, int assignments, const std::int32_t* mask,
                           int experts, int member, std::uint32_t* excluded,
                           CudaExecutionView execution);
void launch_token_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                         const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                         ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue epilogue,
                         Tensor& destination, const TokenPlan& plan, const ExpertStorage& storage,
                         const MoeExecutionHints& hints, CudaExecutionView execution,
                         std::uint32_t* missed = nullptr, bool adaptive = false);
void launch_grouped_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                           const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                           const ScaledSwiGLUTerm* shared, MoeEpilogue epilogue,
                           Tensor& destination, const GroupedPlan& plan,
                           const ExpertStorage& storage, CudaExecutionView execution);
void launch_shared_swiglu(const Tensor& x, const ScaledSwiGLUTerm& shared, MoeEpilogue epilogue,
                          Tensor& destination, const ExpertStorage& storage, const SharedPlan& plan,
                          ShapeKind kind, CudaExecutionView execution);
} // namespace ninfer::ops::detail::moe_cuda::groupwise_int
