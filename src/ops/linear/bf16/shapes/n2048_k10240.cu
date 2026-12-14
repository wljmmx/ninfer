#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    10240>;
using S1 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    10240>;
using S2 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>, 10240>;
using S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>, 10240>;
using S4 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 3>, 10240>;
using S5 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>, 10240>;
using S6 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 80, 64, 16, 8, 5, 1>, 10240>;

// Ada fallbacks (docs/maintainer/sm89-fallback-table.md): the cp.async Xor64 equivalents of the
// TMA instances above - tile geometry, stages, raster and outer wrappers preserved.
using F5 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 64, 64, 16, 8, 4, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast,
                       Bf16MmaSwizzle::Xor64, 1>,
    10240>;
using F6 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 80, 64, 16, 8, 5, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast,
                       Bf16MmaSwizzle::Xor64, 1>,
    10240>;
} // namespace

// Qwen4-35B-A3B's DFlash2 draft feature projection: the five target taps (5 x hidden = 10240) onto
// the draft hidden (2048). The K = 10240 ladder is n320/n324_k10240's; 2048 is a whole number of
// every row tile the ladder instantiates, so only the shape key differs.
Bf16Launch select_bf16_n2048_k10240(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv<S0>;
    if (tokens <= 8) return launch_bf16_simt<S1>;
    if (tokens <= 48) return launch_bf16_sliced_k_mma<S2>;
    if (tokens <= 96) return launch_bf16_sliced_k_mma<S3>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<S4>;
#if defined(NINFER_ENABLE_TMA)
    if (tokens <= 512) return launch_bf16_tma_mma<S5>;
    return launch_bf16_tma_mma<S6>;
#else
    // Ada fallback: no TMA on sm_89; run the ladder above on the recorded cp.async Xor64
    // equivalents of each TMA instance.
    if (tokens <= 512) return launch_bf16_mma<F5>;
    return launch_bf16_mma<F6>;
#endif
}
} // namespace ninfer::ops::detail
