#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {

// Qwen4-35B-A3B's PLE layer-1 embedding projection: the hidden width (2048) onto the 10240-row PLE
// space (`text.blk.1.ple_embedding.weight`, bf16 [10240, 2048]). The ladder is the K = 2048 one, so
// the token bands are already the decode-sized ones. K = 2048 is a whole number of every K tile the
// ladder uses: 2048 = 4 x 512 (sliced-K: 8 K-warps x 64), 8 x 256 (MmaR32T32K256S3) and 16 x 128
// (MmaR32T32K128S3 and the Ada R64T64K128S2 tail), so every stage runs full and no predicated K tail
// is instantiated. The row tiles 16/32/64 divide 10240 (10240 = 640 x 16 = 320 x 32 = 160 x 64), so
// only the instance's K constant moves off the 2560 sibling.
Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) {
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
