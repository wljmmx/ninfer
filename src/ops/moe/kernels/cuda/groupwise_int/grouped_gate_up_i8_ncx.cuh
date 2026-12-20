#pragma once

// NCX-style grouped INT8 gate_up for the Q4_G64_FP16 split banks (Strata 1503ce9f3
// ncx_expert_grouped_i8 "weights in registers per warp, NT n-tiles per decode" structure, adapted
// to our GroupedInfo/offsets/order job list and the Q4_G64 geometry: K=2048, I=512, 64-wide
// weight scale group, per-64 activation scale, one int8 activation plane).
//
// Compared with grouped_gate_up_i8_tile_ldm:
//   * each warp owns its 16 logical rows (16 gate rows and the same 16 up rows) and keeps the A
//     fragments in registers for the whole k group - no shared As, no A ldmatrix; the nibble decode
//     is the same work per output as the LDM tile, but the A fragments are reused by all NT column
//     tiles of the warp instead of one
//   * the activation fragments are read straight from the staged shared tile in the mma B layout
//     (two 4-byte loads per (n-tile, k32 sub)) - no B ldmatrix
//   * block = 8 warps x 16 logical rows = 128 rows, grid = (512/128, jobs)
//
// One int8 plane first (NP=1, matching quantize_a8's per-64 group). The two-plane hi/lo decode
// (x ~ (256*hi + lo) * scale) plugs into the same loop as a second mma pair and m*256 + lo fold.
#include "ops/moe/kernels/cuda/groupwise_int/grouped_gate_up_i8_tile.cuh"

namespace ninfer::ops::detail::moe_cuda::groupwise_int {

template <int K, int Rows, int Cols, class Access>
__global__ __launch_bounds__(256) void grouped_gate_up_i8_ncx(
    const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale, Access weights,
    const int* __restrict__ offsets, const int* __restrict__ order,
    const int* __restrict__ job_experts, const int* __restrict__ job_columns,
    const GroupedInfo* __restrict__ info, int stride, __nv_bfloat16* __restrict__ out) {
    constexpr int kGateRows = Rows / 2;
    constexpr int kG        = K / 64;
    constexpr int NT        = Cols / 8;   // n-tiles (8 columns each) per block: 8 for Cols=64
    constexpr int kXs       = 80;         // shared row stride (16-byte aligned, bank-conflict free)
    if (info->direct) { return; }
    const int job = blockIdx.y;
    if (job >= info->jobs) { return; }

    const int expert = job_experts[job];
    const int begin  = offsets[expert];
    const int count  = offsets[expert + 1] - begin;
    const int column_base = job_columns[job];
    const int cols        = min(count - column_base, Cols);
    if (cols <= 0) { return; }
    // A job's last column tile is usually only partially populated (mean 43.6 of 64 columns):
    // skip the n-tiles past the live range instead of computing padded dummy columns.
    const int ntl = (cols + 7) >> 3;

    __shared__ __align__(16) std::int8_t Bs[2][Cols][kXs];
    __shared__ __align__(16) std::uint16_t nib_lut[256];
    __shared__ float s_ascale[2][Cols];
    __shared__ int s_tok[Cols];

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int g    = lane >> 2;
    const int tt   = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16;

    // nibble byte -> two signed int8 (the Q4 code's (n ^ 8) - 8).
    if (t < 256) {
        const int n0 = t & 15, n1 = (t >> 4) & 15;
        const auto v0 = static_cast<std::uint8_t>((n0 ^ 8) - 8);
        const auto v1 = static_cast<std::uint8_t>((n1 ^ 8) - 8);
        nib_lut[t] = static_cast<std::uint16_t>(v0 | (std::uint16_t(v1) << 8));
    }
    if (t < Cols) {
        s_tok[t] = order[begin + column_base + (t < cols ? t : 0)];
    }
    __syncthreads();

    const auto matrix = weights.template resolve<Rows>(expert);
    const int rowA = row0 + g;
    const int rowB = row0 + g + 8;
    const auto gA = gate_up_row(matrix, rowA);
    const auto gB = gate_up_row(matrix, rowB);
    const auto uA = gate_up_row(matrix, kGateRows + rowA);
    const auto uB = gate_up_row(matrix, kGateRows + rowB);
    const auto* cgA = gA.codes + (std::int64_t)gA.row * (K / 2);
    const auto* cgB = gB.codes + (std::int64_t)gB.row * (K / 2);
    const auto* cuA = uA.codes + (std::int64_t)uA.row * (K / 2);
    const auto* cuB = uB.codes + (std::int64_t)uB.row * (K / 2);
    const auto* sgA = reinterpret_cast<const __half*>(gA.scales) + (std::int64_t)gA.row * kG;
    const auto* sgB = reinterpret_cast<const __half*>(gB.scales) + (std::int64_t)gB.row * kG;
    const auto* suA = reinterpret_cast<const __half*>(uA.scales) + (std::int64_t)uA.row * kG;
    const auto* suB = reinterpret_cast<const __half*>(uB.scales) + (std::int64_t)uB.row * kG;

    const auto stage = [&](int gg, int buf) {
        for (int i = t; i < Cols * 4; i += 256) {
            const int col  = i >> 2;
            const int quad = i & 3;
            const auto* src =
                act_i8 + std::int64_t(s_tok[col]) * K + gg * 64 + quad * 16;
            cp_async_16(&Bs[buf][col][quad * 16], src);
        }
        if (t < Cols) {
            s_ascale[buf][t] = act_scale[std::int64_t(s_tok[t]) * kG + gg];
        }
        cp_async_commit();
    };

    auto dec4 = [&](const std::uint8_t* row_codes, int byte_off) -> unsigned {
        const std::uint16_t w =
            *reinterpret_cast<const std::uint16_t*>(row_codes + byte_off);
        return static_cast<unsigned>(nib_lut[w & 0xFFu]) |
               (static_cast<unsigned>(nib_lut[w >> 8]) << 16);
    };

    float gate_acc[NT][4];
    float up_acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gate_acc[n][j] = 0.f;
            up_acc[n][j]   = 0.f;
        }
    }

    stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int gg = 0; gg < kG; ++gg) {
        const int cur = gg & 1;
        const int nxt = cur ^ 1;
        if (gg + 1 < kG) { stage(gg + 1, nxt); }

        unsigned Ag[2][4], Au[2][4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int bo = gg * 32 + sub * 16 + tt * 2;
            Ag[sub][0] = dec4(cgA, bo);
            Ag[sub][1] = dec4(cgB, bo);
            Ag[sub][2] = dec4(cgA, bo + 8);
            Ag[sub][3] = dec4(cgB, bo + 8);
            Au[sub][0] = dec4(cuA, bo);
            Au[sub][1] = dec4(cuB, bo);
            Au[sub][2] = dec4(cuA, bo + 8);
            Au[sub][3] = dec4(cuB, bo + 8);
        }
        const float wgA = __half2float(sgA[gg]);
        const float wgB = __half2float(sgB[gg]);
        const float wuA = __half2float(suA[gg]);
        const float wuB = __half2float(suB[gg]);

#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n >= ntl) { break; }
            int cg[4] = {0, 0, 0, 0};
            int cu[4] = {0, 0, 0, 0};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int col = n * 8 + g;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(
                    &Bs[cur][col][sub * 32 + tt * 4]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(
                    &Bs[cur][col][sub * 32 + tt * 4 + 16]);
                mma_s8(cg[0], cg[1], cg[2], cg[3], Ag[sub][0], Ag[sub][1], Ag[sub][2],
                       Ag[sub][3], b0, b1);
                mma_s8(cu[0], cu[1], cu[2], cu[3], Au[sub][0], Au[sub][1], Au[sub][2],
                       Au[sub][3], b0, b1);
            }
            const float sa0 = s_ascale[cur][n * 8 + 2 * tt];
            const float sa1 = s_ascale[cur][n * 8 + 2 * tt + 1];
            const float ga0 = wgA * sa0, ga1 = wgA * sa1;
            const float gb0 = wgB * sa0, gb1 = wgB * sa1;
            const float ua0 = wuA * sa0, ua1 = wuA * sa1;
            const float ub0 = wuB * sa0, ub1 = wuB * sa1;
            gate_acc[n][0] = fmaf(static_cast<float>(cg[0]), ga0, gate_acc[n][0]);
            gate_acc[n][1] = fmaf(static_cast<float>(cg[1]), ga1, gate_acc[n][1]);
            gate_acc[n][2] = fmaf(static_cast<float>(cg[2]), gb0, gate_acc[n][2]);
            gate_acc[n][3] = fmaf(static_cast<float>(cg[3]), gb1, gate_acc[n][3]);
            up_acc[n][0] = fmaf(static_cast<float>(cu[0]), ua0, up_acc[n][0]);
            up_acc[n][1] = fmaf(static_cast<float>(cu[1]), ua1, up_acc[n][1]);
            up_acc[n][2] = fmaf(static_cast<float>(cu[2]), ub0, up_acc[n][2]);
            up_acc[n][3] = fmaf(static_cast<float>(cu[3]), ub1, up_acc[n][3]);
        }

        if (gg + 1 < kG) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n >= ntl) { break; }
        const int c0 = n * 8 + 2 * tt;
        const int c1 = c0 + 1;
        if (c0 < cols) {
            const std::int64_t s = std::int64_t(begin + column_base + c0) * stride;
            out[s + rowA] = __float2bfloat16_rn(
                common::silu(gate_acc[n][0]) * up_acc[n][0]);
            out[s + rowB] = __float2bfloat16_rn(
                common::silu(gate_acc[n][2]) * up_acc[n][2]);
        }
        if (c1 < cols) {
            const std::int64_t s = std::int64_t(begin + column_base + c1) * stride;
            out[s + rowA] = __float2bfloat16_rn(
                common::silu(gate_acc[n][1]) * up_acc[n][1]);
            out[s + rowB] = __float2bfloat16_rn(
                common::silu(gate_acc[n][3]) * up_acc[n][3]);
        }
    }
}

} // namespace ninfer::ops::detail::moe_cuda::groupwise_int
