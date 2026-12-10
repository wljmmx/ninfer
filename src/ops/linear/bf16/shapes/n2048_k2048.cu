#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {

// The Qwen4-35B-A3B MTP draft stem (`mtp/fc_embedding` and `mtp/fc_hidden`, each [2048, 2048]).
// Same K = 2048 ladder as the 35B indexer projection (2048 = 4 x 512, 8 x 256 and 16 x 128), and
// the row tiles 16/32/64 all divide 2048, so the schedule ladder is the indexer's; only the shape
// key differs. The draft stem also runs during prefill (t up to the chunk length), which is why
// this route must exist at every token band.
Bf16Launch select_bf16_n2048_k2048(std::int32_t tokens) {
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
