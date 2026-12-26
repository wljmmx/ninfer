#include "ops/linear/q5/q5_instances.cuh"
#include "ops/linear/q4/q4_instances.cuh"
#include "core/weight.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/linear/q4/q4_sliced_k_launch.cuh"
#include "ops/linear/q4/q4_simt_launch.cuh"
#include "ops/linear/q4/q4_gemv_launch.cuh"
#include "ops/linear/q5/q5_simt_launch.cuh"
#include "ops/linear/q5/q5_gemv_launch.cuh"
#include "ops/linear/q5/q5_small_t_mma.cuh"
#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kValueRows = 6144;
constexpr std::int32_t kHidden    = 5120;

using Q4GdnSimtR8T4Schedule = Q4A16SimtSchedule<8, 4, 1, 16, 2, Cache::ca, 1>;
using Q4GdnSimtR8T8Schedule = Q4A16SimtSchedule<8, 8, 1, 16, 2, Cache::ca, 1>;

void launch_q4_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_gemv<q4_instances::GemvR1W8K5120>(
        q4_linear_operands(x, weight),
        LinearBf16StridedOutput{static_cast<__nv_bfloat16*>(out.data),
                                static_cast<std::int64_t>(out.nb[1] / sizeof(__nv_bfloat16)), 0},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_q4_simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_simt<Schedule>(
        q4_linear_operands(x, weight),
        LinearBf16StridedOutput{static_cast<__nv_bfloat16*>(out.data),
                                static_cast<std::int64_t>(out.nb[1] / sizeof(__nv_bfloat16)), 0},
        LinearIdentityEpilogue{}, stream);
}

template <std::int32_t Capacity>
void launch_q4_sliced_exact(const Tensor& x, const Weight& weight, Tensor& out,
                            cudaStream_t stream) {
    using Schedule = Q4A16SlicedKMmaSchedule<16, (Capacity + 7) / 8 * 8, 8, 1, Cache::cg, Cache::ca,
                                             6, kHidden, Capacity>;
    launch_q4_a16_sliced_k_mma<Schedule>(
        q4_linear_operands(x, weight),
        LinearBf16StridedOutput{static_cast<__nv_bfloat16*>(out.data),
                                static_cast<std::int64_t>(out.nb[1] / sizeof(__nv_bfloat16)), 0},
        LinearIdentityEpilogue{}, stream);
}

void launch_q4_sliced_band(const Tensor& x, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    if (weight.padded_shape[1] != kHidden) {
        throw std::invalid_argument("Q4/Q5 GDN K-split requires padded K == hidden");
    }
    switch (x.ne[1]) {
    case 7:
        launch_q4_sliced_exact<7>(x, weight, out, stream);
        return;
    case 8:
        launch_q4_sliced_exact<8>(x, weight, out, stream);
        return;
    case 9:
        launch_q4_sliced_exact<9>(x, weight, out, stream);
        return;
    case 10:
        launch_q4_sliced_exact<10>(x, weight, out, stream);
        return;
    case 11:
        launch_q4_sliced_exact<11>(x, weight, out, stream);
        return;
    case 12:
        launch_q4_sliced_exact<12>(x, weight, out, stream);
        return;
    default:
        throw std::invalid_argument("Q4/Q5 GDN K-split band covers T in [7,12]");
    }
}

void launch_q4(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 1:
        launch_q4_gemv(x, weight, out, stream);
        return;
    case 2:
    case 3:
    case 4:
        launch_q4_simt<Q4GdnSimtR8T4Schedule>(x, weight, out, stream);
        return;
    case 7:
    case 8:
    case 9:
    case 10:
    case 11:
    case 12:
        // The K-split MMA arms all 8 warps of a CTA onto K instead of waiting out the weight stream
        // of a row. Complete-op measurement (both parents, one graph, one probe run per column
        // count) at T=9..12: the split form with this parent is 101.6-105.7 us against 120.1 us for
        // the grouped kernel R6 chose, while at T=13 the grouped kernel wins again (120.1 against
        // 126.2), so the band ends at 12.
        launch_q4_sliced_band(x, weight, out, stream);
        return;
    default:
        if (x.ne[1] <= 15) {
            launch_q4_simt<Q4GdnSimtR8T8Schedule>(x, weight, out, stream);
            return;
        }
        throw std::invalid_argument("Q4/Q5 GDN independent launch requires T in [1,15]");
    }
}

auto q5_projection_output(Tensor& first, Tensor& second) {
    return LinearBf16SplitOutput2<kValueRows>{
        {static_cast<__nv_bfloat16*>(first.data), std::int64_t(first.nb[1] / sizeof(__nv_bfloat16)),
         0},
        {static_cast<__nv_bfloat16*>(second.data),
         std::int64_t(second.nb[1] / sizeof(__nv_bfloat16)), 0}};
}

void launch_q5_gemv(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                    cudaStream_t stream) {
    launch_q5_a16_gemv<q5_instances::GemvR16W1G16S2XK5120>(q5_linear_operands(x, weight),
                                                           q5_projection_output(value, z),
                                                           LinearIdentityEpilogue{}, stream);
}

template <int Cols>
void launch_q5_split4(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                      cudaStream_t stream) {
    using Schedule = Q5A16DirectSimtSchedule<1, Cols, 4, 4, 10, kHidden, true>;
    launch_q5_a16_direct_simt<Schedule>(q5_linear_operands(x, weight),
                                        q5_projection_output(value, z), LinearIdentityEpilogue{},
                                        stream);
}

void launch_q5_split4_exact(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                            cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2:
        launch_q5_split4<2>(x, weight, value, z, stream);
        return;
    case 3:
        launch_q5_split4<3>(x, weight, value, z, stream);
        return;
    case 4:
        launch_q5_split4<4>(x, weight, value, z, stream);
        return;
    case 5:
        launch_q5_split4<5>(x, weight, value, z, stream);
        return;
    case 6:
        launch_q5_split4<6>(x, weight, value, z, stream);
        return;
    case 7:
        launch_q5_split4<7>(x, weight, value, z, stream);
        return;
    case 8:
        launch_q5_split4<8>(x, weight, value, z, stream);
        return;
    case 9:
        launch_q5_split4<9>(x, weight, value, z, stream);
        return;
    case 10:
        launch_q5_split4<10>(x, weight, value, z, stream);
        return;
    default:
        throw std::invalid_argument("GDN Q5 split4 requires T in [2,10]");
    }
}

template <int kColsPerTile>
void launch_q5_simt_cols(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                         cudaStream_t stream) {
    using Schedule = Q5A16SimtSchedule<8, kColsPerTile, 1, 16, 2, Cache::ca, 1>;
    launch_q5_a16_simt<Schedule>(q5_linear_operands(x, weight), q5_projection_output(value, z),
                                 LinearIdentityEpilogue{}, stream);
}

// ---------------------------------------------------------------------------
// sm89 decode: warp-per-K-slice small-T MMA (HMMA + double-buffered cp.async)
// for the fused value|z projection, with the SPLIT epilogue that preserves the
// v3 fused single-pass output (rows [0, kValueRows) -> value, the rest -> z).
// ---------------------------------------------------------------------------
template <int N, int ActiveCols>
void launch_q5_gdn_sm89(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                         cudaStream_t stream) {
    constexpr int TileCols = ActiveCols <= 8 ? 8 : 16;
    using Geometry         = Q5SmallTGeometry<N, kHidden>;
    constexpr int kBlocks  = (N + 15) / 16;

    Q5SmallTSplitEpilogue<kValueRows> epilogue;
    epilogue.out_tail = static_cast<__nv_bfloat16*>(z.data);
    epilogue.tail_ld  = static_cast<std::int32_t>(z.nb[1] / sizeof(__nv_bfloat16));

    q5_small_t_mma_kernel<Geometry, TileCols, ActiveCols, Q5SmallTSplitEpilogue<kValueRows>,
                          Q5SmallTMmaIdentityRows, 1>
        <<<kBlocks, Q5SmallTSchedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(value.data),
            static_cast<std::int32_t>(x.nb[1] / sizeof(__nv_bfloat16)),
            static_cast<std::int32_t>(value.nb[1] / sizeof(__nv_bfloat16)), epilogue,
            Q5SmallTMmaIdentityRows{});
    CUDA_CHECK(cudaGetLastError());
}

template <int N>
void launch_q5_gdn_sm89_dispatch(int t, const Tensor& x, const Weight& weight, Tensor& value,
                                  Tensor& z, cudaStream_t stream) {
    switch (t) {
    case 1:  launch_q5_gdn_sm89<N, 1>(x, weight, value, z, stream);  return;
    case 2:  launch_q5_gdn_sm89<N, 2>(x, weight, value, z, stream);  return;
    case 3:  launch_q5_gdn_sm89<N, 3>(x, weight, value, z, stream);  return;
    case 4:  launch_q5_gdn_sm89<N, 4>(x, weight, value, z, stream);  return;
    case 5:  launch_q5_gdn_sm89<N, 5>(x, weight, value, z, stream);  return;
    case 6:  launch_q5_gdn_sm89<N, 6>(x, weight, value, z, stream);  return;
    case 7:  launch_q5_gdn_sm89<N, 7>(x, weight, value, z, stream);  return;
    case 8:  launch_q5_gdn_sm89<N, 8>(x, weight, value, z, stream);  return;
    case 9:  launch_q5_gdn_sm89<N, 9>(x, weight, value, z, stream);  return;
    case 10: launch_q5_gdn_sm89<N, 10>(x, weight, value, z, stream); return;
    case 11: launch_q5_gdn_sm89<N, 11>(x, weight, value, z, stream); return;
    case 12: launch_q5_gdn_sm89<N, 12>(x, weight, value, z, stream); return;
    default: throw std::invalid_argument("sm89 q5 gdn: T out of [1,12]");
    }
}

void launch_q5(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
               cudaStream_t stream) {
    // sm89 decode route: the registered GDN value/z shape goes through the
    // warp-per-K-slice small-T MMA at the decode token counts; every other shape
    // keeps the v3 split4/SIMT arms below.
    if (x.ne[1] >= 8 && x.ne[1] <= 12 && weight.padded_shape[1] == kHidden &&
        (weight.n % 16) == 0) {
        switch (weight.n) {
        case 12288:
            launch_q5_gdn_sm89_dispatch<12288>(x.ne[1], x, weight, value, z, stream);
            return;
        default:
            break;
        }
    }
    if (x.ne[1] == 1) {
        launch_q5_gemv(x, weight, value, z, stream);
        return;
    }
    if (x.ne[1] <= 10) {
        // Split4: one CTA owns one output row, its four warps split the K dimension and reduce
        // their partial sums through shared memory. The column count is a compile-time template
        // argument, so the kernel covers exactly the live columns. The fused projections below
        // (T=2..6) use the same shape, so the Q5 parent has one mechanism from 2 to 10; the band
        // end is the measured crossover against the c4 tile at 11..12, not a shape limit.
        launch_q5_split4_exact(x, weight, value, z, stream);
        return;
    }
    if (x.ne[1] <= 12) {
        // c4 SIMT: one output row per warp, up to four columns per column tile, with the quantized
        // weight planes staged in shared memory and activations read from the input tensor.
        // Retained in this interval on complete-Op measurements; both shapes are legal at every
        // count in [2,15].
        launch_q5_simt_cols<4>(x, weight, value, z, stream);
        return;
    }
    if (x.ne[1] <= 15) {
        launch_q5_simt_cols<8>(x, weight, value, z, stream);
        return;
    }
    throw std::invalid_argument("Q4/Q5 GDN independent launch requires T in [1,15]");
}

void launch_t4_pdl(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                   Tensor& qk, Tensor& value, Tensor& z, cudaStream_t stream) {
    using Q4Schedule = Q4GdnSimtR8T4Schedule;
    using Q5Schedule = Q5A16DirectSimtSchedule<1, 4, 4, 4, 10, kHidden, true>;
    // Q5 and Q4 publish disjoint rows; Q4 joins the Q5 producer at kernel exit.
    launch_q5_a16_direct_simt<Q5Schedule, true>(q5_linear_operands(x, value_z_weight),
                                                q5_projection_output(value, z),
                                                LinearIdentityEpilogue{}, stream);
    launch_q4_a16_simt<Q4Schedule, false, true, true>(
        q4_linear_operands(x, qk_weight),
        LinearBf16StridedOutput{static_cast<__nv_bfloat16*>(qk.data),
                                static_cast<std::int64_t>(qk.nb[1] / sizeof(__nv_bfloat16)), 0},
        LinearIdentityEpilogue{}, stream);
}

template <class Publish>
struct Q4GdnBatchedDecodeConvEpilogue {
    GdnConvEpilogue<Publish> conv;

    template <class Output, int Tokens>
    __device__ __forceinline__ void apply_row(const Output&, int row, int token_begin,
                                              const float (&values)[Tokens], int active) const {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            if (token >= active) { continue; }
            GdnConvEpilogue<Publish> single = conv;
            single.batch_row                = token_begin + token;
            single.width                    = 1;
            float one[1]                    = {values[token]};
            single.store(row, one);
        }
    }
};

template <class Publish>
struct Q5GdnBatchedDecodeConvEpilogue {
    GdnConvEpilogue<Publish> conv;
    __nv_bfloat16* z;

    template <class Output, int Tokens>
    __device__ __forceinline__ void apply_row(const Output&, int row, int token_begin,
                                              const float (&values)[Tokens], int active) const {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            if (token >= active) { continue; }
            const int column = token_begin + token;
            if (row < kValueRows) {
                GdnConvEpilogue<Publish> single = conv;
                single.batch_row                = column;
                single.width                    = 1;
                float one[1]                    = {values[token]};
                single.store(row, one);
            } else {
                z[static_cast<std::int64_t>(column) * kValueRows + row - kValueRows] =
                    __float2bfloat16_rn(values[token]);
            }
        }
    }
};

template <class Publish>
GdnConvEpilogue<Publish> make_batched_conv_epilogue(
    const Tensor& conv_weight, const Tensor& conv_states, const Tensor& valid_columns,
    const Tensor& initial_slot, Tensor& query, Tensor& key, Tensor& value, int global_row_offset,
    Publish publish, std::int64_t state_slot_stride) {
    return {
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        static_cast<const std::int32_t*>(initial_slot.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data),
        10240,
        2048,
        2048,
        6144,
        global_row_offset,
        1,
        0,
        publish,
        state_slot_stride,
    };
}

template <class Publish>
void launch_q4_batched_decode_conv(const Tensor& x, const Weight& weight, Tensor& qk,
                                   const GdnConvEpilogue<Publish>& epilogue,
                                   cudaStream_t stream) {
    const auto output = LinearBf16StridedOutput{
        static_cast<__nv_bfloat16*>(qk.data),
        static_cast<std::int64_t>(qk.nb[1] / sizeof(__nv_bfloat16)), 0};
    if (x.ne[1] <= 4) {
        launch_q4_a16_simt<Q4GdnSimtR8T4Schedule>(
            q4_linear_operands(x, weight), output,
            Q4GdnBatchedDecodeConvEpilogue<Publish>{epilogue}, stream);
    } else {
        launch_q4_a16_simt<Q4GdnSimtR8T8Schedule>(
            q4_linear_operands(x, weight), output,
            Q4GdnBatchedDecodeConvEpilogue<Publish>{epilogue}, stream);
    }
}

template <class Publish>
void launch_q5_batched_decode_conv(const Tensor& x, const Weight& weight, Tensor& value, Tensor& z,
                                   const GdnConvEpilogue<Publish>& epilogue,
                                   cudaStream_t stream) {
    const auto output = q5_projection_output(value, z);
#define NINFER_GDN_Q5_BATCHED_CONV_COLS(COLS)                                                     \
    case COLS: {                                                                                  \
        using Schedule = Q5A16DirectSimtSchedule<1, COLS, 4, 4, 10, kHidden, true>;               \
        launch_q5_a16_direct_simt<Schedule>(                                                      \
            q5_linear_operands(x, weight), output,                                                \
            Q5GdnBatchedDecodeConvEpilogue<Publish>{epilogue,                                   \
                                                    static_cast<__nv_bfloat16*>(z.data)},      \
            stream);                                                                              \
        return;                                                                                   \
    }
    switch (x.ne[1]) {
        NINFER_GDN_Q5_BATCHED_CONV_COLS(2)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(3)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(4)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(5)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(6)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(7)
        NINFER_GDN_Q5_BATCHED_CONV_COLS(8)
    default:
        throw std::invalid_argument("Q4/Q5 batched GDN decode conv covers T=2..8");
    }
#undef NINFER_GDN_Q5_BATCHED_CONV_COLS
}

} // namespace

void q4_q5_gdn_input_independent_launch(const Tensor& x, const Weight& qk_weight,
                                        const Weight& value_z_weight, Tensor& qk, Tensor& value,
                                        Tensor& z, cudaStream_t stream) {
    if (x.ne[1] == 4) {
        launch_t4_pdl(x, qk_weight, value_z_weight, qk, value, z, stream);
        return;
    }
    launch_q4(x, qk_weight, qk, stream);
    launch_q5(x, value_z_weight, value, z, stream);
}

void q4_q5_gdn_input_conv_batched_snapshot_launch(
    const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
    const Tensor& conv_weight, Tensor& conv_states, const Tensor& valid_columns,
    const Tensor& initial_slot, const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
    Tensor& value, Tensor& z, cudaStream_t stream, std::int64_t state_slot_stride) {
    if (x.ne[1] != 1) {
        throw std::invalid_argument("Q4/Q5 batched GDN decode conv requires width 1");
    }
    const std::int32_t cols = x.ne[2];
    if (cols < 2 || cols > 8) {
        throw std::invalid_argument("Q4/Q5 batched GDN decode conv covers T=2..8");
    }
    const Tensor x_flat(x.data, x.dtype, {x.ne[0], cols});
    const SnapshotHistoryPublish publish{static_cast<__nv_bfloat16*>(conv_states.data),
                                         static_cast<const std::int32_t*>(snapshot_base_slot.data),
                                         10240, state_slot_stride};
    const auto qk_epilogue = make_batched_conv_epilogue(
        conv_weight, conv_states, valid_columns, initial_slot, query, key, value, 0, publish,
        state_slot_stride);
    const auto value_epilogue = make_batched_conv_epilogue(
        conv_weight, conv_states, valid_columns, initial_slot, query, key, value, kValueRows,
        publish, state_slot_stride);
    if (cols == 4) {
        using Q4Schedule = Q4GdnSimtR8T4Schedule;
        using Q5Schedule = Q5A16DirectSimtSchedule<1, 4, 4, 4, 10, kHidden, true>;
        launch_q5_a16_direct_simt<Q5Schedule, true>(
            q5_linear_operands(x_flat, value_z_weight), q5_projection_output(value, z),
            Q5GdnBatchedDecodeConvEpilogue<SnapshotHistoryPublish>{
                value_epilogue, static_cast<__nv_bfloat16*>(z.data)},
            stream);
        launch_q4_a16_simt<Q4Schedule, false, true, true>(
            q4_linear_operands(x_flat, qk_weight),
            LinearBf16StridedOutput{
                static_cast<__nv_bfloat16*>(query.data),
                static_cast<std::int64_t>(query.nb[1] / sizeof(__nv_bfloat16)), 0},
            Q4GdnBatchedDecodeConvEpilogue<SnapshotHistoryPublish>{qk_epilogue}, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    launch_q4_batched_decode_conv(x_flat, qk_weight, query, qk_epilogue, stream);
    launch_q5_batched_decode_conv(x_flat, value_z_weight, value, z, value_epilogue, stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
