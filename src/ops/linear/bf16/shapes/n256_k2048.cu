#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {

// Qwen4-35B-A3B's DFlash2 draft K/V and context-K/V projections: hidden (2048) onto the 256-row
// key/value space (2 KV heads x 128). The ladder is the indexer sibling's (n128_k2048); 256 is a
// whole number of every row tile and K = 2048 a whole number of every K stage, so only the shape
// key differs.
Bf16Launch select_bf16_n256_k2048(std::int32_t tokens) {
    if (tokens <= 76)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 8>, 2048>>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8>, 2048>>;
    if (tokens <= 640) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K256S3, 2048>>;
    if (tokens <= 1024) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K128S3, 2048>>;
#if defined(NINFER_ENABLE_TMA)
    if (tokens <= 1280) return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T32K64S3, 2048>>;
    return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K128S2, 2048>>;
#else
    // Ada fallback: no TMA on sm_89; run the cp.async companions of the TMA instances.
    if (tokens <= 1280) return launch_bf16_mma<Bf16ScheduleInstance<Bf16AdaR64T32K64S3, 2048>>;
    return launch_bf16_mma<Bf16ScheduleInstance<Bf16AdaR64T64K128S2, 2048>>;
#endif
}

} // namespace ninfer::ops::detail
