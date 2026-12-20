#include "ops/gated_residual/mix/launch.h"
#include "ops/common/host/kernel_census.h"
#include "ops/gated_residual/mix/kernel/output.cuh"
#include "ops/gated_residual/mix/kernel/up_mma_mix.cuh"
// port (sm_89): the TMA Up path is compiled only for Blackwell targets. The sm_89 plan
// remaps its Up::TmaFolded* routes onto the cp.async folded kernel (see plan.cpp).
#if defined(NINFER_ENABLE_TMA)
#include "ops/gated_residual/mix/kernel/up_tma_mix.cuh"
#endif
#include "ops/linear/bf16/bf16_template_launch.cuh"
#include "ops/linear/bf16/bf16_split_k_launch.cuh"

#include <type_traits>

namespace ninfer::ops::detail::hc::mix {
namespace {
template <int K, class Schedule>
struct WithStaticK {
    using type = Bf16ScheduleInstance<Schedule, K>;
};
template <class Schedule>
struct WithStaticK<0, Schedule> {
    using type = Schedule;
};

template <Kind Form, class Schedule>
using DownRows = std::conditional_t<Form == Kind::Block, Bf16RowTailSchedule<Schedule>, Schedule>;

template <Kind Form, class Schedule, int StaticK>
using DownSchedule = DownRows<Form, typename WithStaticK<StaticK, Schedule>::type>;

template <int Rows, int Tokens, int K, int MinBlocks>
using SplitSchedule =
    Bf16A16MmaSchedule<Rows, Tokens, K, 16, 8, 3, MinBlocks, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

template <int StaticK>
using DownGemv = typename WithStaticK<
    StaticK, Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct,
                                 Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4,
                                 2>>::type;
template <int StaticK>
using DownSimt = typename WithStaticK<
    StaticK,
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>>::type;

// StaticK pins the low-rank K extent for the released residual width, exactly as before; 0 takes
// the extent from the loaded geometry (same stages, same order, runtime bounds).
template <Kind Form, int StaticK>
void down_with(Operands o, Down schedule, Scratch scratch, cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down), down_rows(Form),
                            o.width * kStreams, o.columns};
    const DownOutput<Form> output{static_cast<__nv_bfloat16*>(scratch.activation), o.injection,
                                  o.rank};
    const LinearIdentityEpilogue identity;
    const Bf16SplitKWorkspace partials{static_cast<float*>(scratch.partials.data),
                                       scratch.partials.bytes};
    switch (schedule) {
    case Down::Gemv:
        launch_bf16_a16_gemv<DownGemv<StaticK>>(p, output, identity, stream);
        break;
    case Down::Simt:
        launch_bf16_a16_simt<DownSimt<StaticK>>(p, output, identity, stream);
        break;
    case Down::Split8x16:
        launch_bf16_a16_split_k_mma<DownSchedule<Form, SplitSchedule<16, 16, 128, 2>, StaticK>, 8>(
            p, output, identity, partials, stream);
        break;
    case Down::Split8x32:
        launch_bf16_a16_split_k_mma<DownSchedule<Form, SplitSchedule<32, 32, 64, 1>, StaticK>, 8>(
            p, output, identity, partials, stream);
        break;
#if defined(NINFER_ENABLE_TMA)
    case Down::TmaSplit2:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>, StaticK>, 2>(
            p, output, identity, partials, stream);
        break;
    case Down::TmaSplit4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>, StaticK>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>, StaticK>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split8:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>, StaticK>, 8>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma80:
        launch_bf16_a16_tma_mma<
            DownSchedule<Form, Bf16A16TmaMmaSchedule<32, 80, 64, 16, 8, 5, 1>, StaticK>>(
            p, output, identity, stream);
        break;
#endif // NINFER_ENABLE_TMA
#if !defined(NINFER_ENABLE_TMA)
    // port (sm_89): TMA bulk copies are sm_90+. plan() already remaps these routes, so this
    // arm keeps the switch complete and matches the 8-way split the remap sizes for.
    case Down::TmaSplit2:
    case Down::TmaSplit4:
    case Down::Tma80:
    case Down::Tma96Split4:
    case Down::Tma96Split8:
        launch_bf16_a16_split_k_mma<DownSchedule<Form, SplitSchedule<32, 32, 64, 1>, StaticK>, 8>(
            p, output, identity, partials, stream);
        break;
#endif
    }
}

template <Kind Form>
void down(Operands o, Down schedule, Scratch scratch, cudaStream_t stream) {
    if (o.width * kStreams == kMaxResidualWidth)
        down_with<Form, kMaxResidualWidth>(o, schedule, scratch, stream);
    else
        down_with<Form, 0>(o, schedule, scratch, stream);
}

template <int Features, int Tokens, int StaticRank>
void folded_up_rank(Operands o, Scratch scratch, cudaStream_t stream) {
    using S               = FoldedUpSchedule<Features, Tokens>;
    constexpr auto kernel = up_mma_mix_kernel<Features, Tokens, StaticRank>;
    const int bytes       = bf16_prepare_shared<S::kSharedBytes, kernel>();
    for_each_token_slice(o.columns, Tokens, [&](int offset, int count) {
        const unsigned blocks = (o.width / Features) * div_up(count, Tokens);
        kernel_census_note("mix::up_mma_mix", count, blocks);
        kernel<<<blocks, S::kThreads, bytes, stream>>>(
            o, static_cast<const __nv_bfloat16*>(scratch.activation), offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <int Features, int Tokens>
void folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    if (o.rank == kMaxRank)
        folded_up_rank<Features, Tokens, kMaxRank>(o, scratch, stream);
    else
        folded_up_rank<Features, Tokens, 0>(o, scratch, stream);
}

#if defined(NINFER_ENABLE_TMA)
template <int Features, int StaticRank>
void tma_folded_up_rank(Operands o, Scratch scratch, cudaStream_t stream) {
    using S = typename WithStaticK<
        StaticRank, Bf16A16TmaMmaSchedule<kStreams * Features, 64, 64, 32, 16, 2, 1>>::type;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(scratch.activation),
                            static_cast<const __nv_bfloat16*>(o.up), o.width * kStreams, o.rank,
                            o.columns};
    const TmaMixEpilogue epilogue{static_cast<const __nv_bfloat16*>(o.normalized), o.width,
                                  o.width * kStreams};
    launch_bf16_a16_tma_mma<S, 1, LinearBf16Output, TmaMixEpilogue, StripedTmaWeightAccess>(
        p, {static_cast<__nv_bfloat16*>(o.output), o.width}, epilogue, stream);
}

template <int Features>
void tma_folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    if (o.rank == kMaxRank)
        tma_folded_up_rank<Features, kMaxRank>(o, scratch, stream);
    else
        tma_folded_up_rank<Features, 0>(o, scratch, stream);
}
#endif // NINFER_ENABLE_TMA
} // namespace

void launch(Kind kind, Operands o, Plan p, Scratch scratch, DeviceExecutionView execution) {
    if (kind == Kind::Block)
        down<Kind::Block>(o, p.down, scratch, execution.stream);
    else
        down<Kind::Final>(o, p.down, scratch, execution.stream);
    switch (p.up) {
    case Up::Folded16x16:
        folded_up<16, 16>(o, scratch, execution.stream);
        break;
    case Up::Folded16x8:
        folded_up<16, 8>(o, scratch, execution.stream);
        break;
    case Up::Folded32x32:
        folded_up<32, 32>(o, scratch, execution.stream);
        break;
    case Up::TmaFolded16x64:
#if defined(NINFER_ENABLE_TMA)
        tma_folded_up<16>(o, scratch, execution.stream);
#else
        // port (sm_89): TMA Up falls back to the cp.async folded schedule.
        folded_up<16, 16>(o, scratch, execution.stream);
#endif
        break;
    case Up::TmaFolded32x64:
#if defined(NINFER_ENABLE_TMA)
        tma_folded_up<32>(o, scratch, execution.stream);
#else
        folded_up<32, 32>(o, scratch, execution.stream);
#endif
        break;
    }
}
void launch_up_only(Kind kind, Operands o, Plan p, Scratch scratch,
                    DeviceExecutionView execution) {
    switch (p.up) {
    case Up::Folded16x16:
        folded_up<16, 16>(o, scratch, execution.stream);
        break;
    case Up::Folded16x8:
        folded_up<16, 8>(o, scratch, execution.stream);
        break;
    case Up::Folded32x32:
        folded_up<32, 32>(o, scratch, execution.stream);
        break;
    case Up::TmaFolded16x64:
        folded_up<16, 16>(o, scratch, execution.stream);
        break;
    case Up::TmaFolded32x64:
        folded_up<32, 32>(o, scratch, execution.stream);
        break;
    }
}

} // namespace ninfer::ops::detail::hc::mix
