#include "ops/moe/ggml/ggml_grouped_prefill.h"

#include "core/device.h"
#include "core/ggml_dequant.h"
#include "ops/linear/ggml/ggml_block_decode.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <vector>
#include <cstring>
#include <span>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::ggml {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kNtile    = 32;  // output rows per CTA tile (one expert, one bank)
constexpr int kMchunk   = 16;  // routed assignments per chunk
constexpr int kBlock    = 256; // GGML K-quant block width
constexpr int kTileStride = kBlock + 4;  // padded row stride: conflict-free float4 tiles
constexpr int kDownSlice = 512;

// Decode one GGML block (TYPE: 0=Q4_K, 1=Q5_K, 2=Q6_K) into BF16.
template <int TYPE>
__device__ __forceinline__ void decode_block_bf16(const std::uint8_t* block, bf16* dst) {
    float v[kBlock];
    if constexpr (TYPE == 0) {
        decode_q4_k(block, v);
    } else if constexpr (TYPE == 1) {
        decode_q5_k(block, v);
    } else {
        decode_q6_k(block, v);
    }
#pragma unroll
    for (int i = 0; i < kBlock; ++i) { dst[i] = __float2bfloat16(v[i]); }
}

template <int TYPE>
__device__ __forceinline__ void decode_block_f32(const std::uint8_t* block, float* dst) {
    if constexpr (TYPE == 0) {
        decode_q4_k(block, dst);
    } else if constexpr (TYPE == 1) {
        decode_q5_k(block, dst);
    } else {
        decode_q6_k(block, dst);
    }
}

// Decode 64 of a 256-value block's values: span s covers out[64s .. 64s+63]. Same expressions and
// order as decode_block_f32, so the values are bit-identical; four threads share the row's work.
template <int TYPE>
__device__ __forceinline__ void decode_block_span(const std::uint8_t* block, int span, float* out) {
    if constexpr (TYPE == 0) {
        const float d     = half_at(block);
        const float mn    = half_at(block + 2);
        const auto* scales = block + 4;
        const auto* q      = block + 16 + std::size_t(span) * 32;
        int sc = 0, m = 0;
        scale_min_k4(span * 2, scales, sc, m);
        const float d1 = d * float(sc), m1 = mn * float(m);
        scale_min_k4(span * 2 + 1, scales, sc, m);
        const float d2 = d * float(sc), m2 = mn * float(m);
#pragma unroll
        for (int l = 0; l < 32; ++l) { out[l] = d1 * float(q[l] & 0x0f) - m1; }
#pragma unroll
        for (int l = 0; l < 32; ++l) { out[32 + l] = d2 * float(q[l] >> 4) - m2; }
    } else if constexpr (TYPE == 1) {
        const float d      = half_at(block);
        const float mn     = half_at(block + 2);
        const auto* scales = block + 4;
        const auto* qh     = block + 16;
        const auto* ql     = block + 48 + std::size_t(span) * 32;
        int sc = 0, m = 0;
        scale_min_k4(span * 2, scales, sc, m);
        const float d1 = d * float(sc), m1 = mn * float(m);
        scale_min_k4(span * 2 + 1, scales, sc, m);
        const float d2 = d * float(sc), m2 = mn * float(m);
        const int u1 = 1 << (2 * span);
        const int u2 = 2 << (2 * span);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            out[l] = d1 * float((ql[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0)) - m1;
        }
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            out[32 + l] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
    } else {
        const float d    = half_at(block + 208);
        const int half    = span / 2;
        const int quarter = span - half * 2;
        const auto* ql = block + std::size_t(half) * 64;
        const auto* qh = block + 128 + std::size_t(half) * 32;
        const auto* sc = block + 192 + std::size_t(half) * 8;
        if (quarter == 0) {
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 =
                    int((ql[l + 0] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 =
                    int((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                out[l]      = d * float(std::int8_t(sc[is + 0])) * float(q1);
                out[l + 32] = d * float(std::int8_t(sc[is + 2])) * float(q2);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q3 =
                    int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 =
                    int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l]      = d * float(std::int8_t(sc[is + 4])) * float(q3);
                out[l + 32] = d * float(std::int8_t(sc[is + 6])) * float(q4);
            }
        }
    }
}

__device__ __forceinline__ const std::uint8_t* expert_row(const ExpertBank& bank, int expert,
                                                          int row) {
    const bool host = bank.host_flags != nullptr && bank.host_flags[expert] != 0;
    const std::uint8_t* base;
    std::uint64_t off;
    if (host) {
        base = bank.host_codes;
        off  = bank.host_offsets[expert];
    } else {
        base = bank.codes;
        off  = bank.offsets != nullptr ? bank.offsets[expert]
                                       : std::uint64_t(expert) * bank.expert_stride;
    }
    return base + off + std::size_t(row) * std::size_t(bank.row_bytes);
}

// ------------------------------------------------------------------------------------------------
// Route grouping: counting sort of the token-major assignment list by expert. One CTA does the whole
// sort: 256 counters, a prefix sum, then an atomic scatter. The order inside an expert does not
// matter (every route writes its own output), so the scatter needs no determinism.
__global__ void group_routes_kernel(const std::int32_t* ids, int assignments, int experts,
                                    int* offsets, int* cursor, int* order) {
    extern __shared__ unsigned char smem[];
    int* counts = reinterpret_cast<int*>(smem);
    for (int i = threadIdx.x; i <= experts; i += blockDim.x) { counts[i] = 0; }
    __syncthreads();
    for (int a = threadIdx.x; a < assignments; a += blockDim.x) {
        atomicAdd(&counts[ids[a]], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e <= experts; ++e) {
            const int c = e < experts ? counts[e] : 0;
            offsets[e] = acc;
            acc += c;
        }
        for (int e = 0; e < experts; ++e) { cursor[e] = offsets[e]; }
    }
    __syncthreads();
    for (int a = threadIdx.x; a < assignments; a += blockDim.x) {
        const int pos = atomicAdd(&cursor[ids[a]], 1);
        order[pos] = a;
    }
}

// ------------------------------------------------------------------------------------------------
// gate/up grouped: CTA = (expert, intermediate row tile). The tile's gate and up rows are decoded
// once per K block and reused across kMchunk routes; the SiLU product is written to `gated`.
template <int GT>
__global__ void gate_up_grouped_kernel(const bf16* x, std::size_t x_col_elems, ExpertBank bank_g,
                                       ExpertBank bank_u, const std::int32_t* order,
                                       const std::int32_t* offsets, bf16* gated, int hidden,
                                       int intermediate, int top_k, int debug_expert, int debug, int call_id) {
    extern __shared__ unsigned char smem[];
    float* wg = reinterpret_cast<float*>(smem);
    float* wu = wg + kNtile * kTileStride;
    float* xs = wu + kNtile * kTileStride;
    float* acc = xs + kMchunk * kTileStride;
    int* tok_sm = reinterpret_cast<int*>(acc + 2 * kMchunk * kNtile);
    const int expert = blockIdx.x;
    const int n0     = blockIdx.y * kNtile;
    const int begin  = offsets[expert];
    const int end    = offsets[expert + 1];
    for (int m0 = begin; m0 < end; m0 += kMchunk) {
        const int mc = min(kMchunk, end - m0);
        for (int i = threadIdx.x; i < 2 * kMchunk * kNtile; i += blockDim.x) { acc[i] = 0.0f; }
        for (int i = threadIdx.x; i < mc; i += blockDim.x) { tok_sm[i] = order[m0 + i] / top_k; }
        __syncthreads();
        for (int kt = 0; kt < hidden / kBlock; ++kt) {
            for (int m = 0; m < mc; ++m) {
                const std::size_t row = std::size_t(tok_sm[m]) * x_col_elems +
                                        std::size_t(kt) * kBlock;
                for (int kk = threadIdx.x; kk < kBlock; kk += blockDim.x) {
                    xs[m * kTileStride + kk] = __bfloat162float(x[row + kk]);
                }
            }
            for (int idx = threadIdx.x; idx < 2 * kNtile * 4; idx += blockDim.x) {
                const int part = idx / (kNtile * 4);
                const int rem  = idx - part * (kNtile * 4);
                const int r    = rem / 4;
                const int span = rem - r * 4;
                const auto* src = part == 0
                                      ? expert_row(bank_g, expert, n0 + r) +
                                            std::size_t(kt) * bank_g.type_bytes
                                      : expert_row(bank_u, expert, n0 + r) +
                                            std::size_t(kt) * bank_u.type_bytes;
                decode_block_span<GT>(
                    src, span,
                    (part == 0 ? wg : wu) + std::size_t(r) * kTileStride + span * 64);
            }
            __syncthreads();
            if (debug != 0 && kt == 0 && threadIdx.x == 0) {
                for (int mm = 0; mm < mc; ++mm) {
                    if (order[m0 + mm] != 0) { continue; }
                    printf("[grp-k0i] call=%d e=%d n0=%d m=%d xs=%.6g,%.6g wg=%.6g,%.6g wu=%.6g,%.6g\n",
                           call_id, expert, n0, mm, double(xs[mm * kTileStride + 0]),
                           double(xs[mm * kTileStride + 1]),
                           double(wg[0]), double(wg[1]),
                           double(wu[0]), double(wu[1]));
                }
            }
#pragma unroll 4
            for (int t = threadIdx.x; t < 2 * kMchunk * kNtile; t += blockDim.x) {
                const int part = t / (kMchunk * kNtile);
                const int rem  = t % (kMchunk * kNtile);
                const int m    = rem / kNtile;
                const int n    = rem % kNtile;
                if (m >= mc) { continue; }
                const float* w = part == 0 ? wg : wu;
                const float4* wp = reinterpret_cast<const float4*>(w + n * kTileStride);
                const float4* xp = reinterpret_cast<const float4*>(xs + m * kTileStride);
                float dot = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 a = xp[kk];
                    const float4 b = wp[kk];
                    dot = fmaf(a.x, b.x, dot);
                    dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot);
                    dot = fmaf(a.w, b.w, dot);
                }
                acc[t] += dot;
                if (debug != 0 && blockIdx.x == debug_expert && blockIdx.y == 0 && part == 0 &&
                    m == 2 && n == 0 && (kt == 0 || kt == 7) && threadIdx.x == t) {
                    printf("[grp-part] call=%d kt=%d partial=%.6g (acc=%.6g)\n", call_id, kt,
                           double(dot), double(acc[t]));
                }
            }
            __syncthreads();
        }
        for (int idx = threadIdx.x; idx < mc * kNtile; idx += blockDim.x) {
            const int m = idx / kNtile;
            const int n = idx % kNtile;
            const int route = order[m0 + m];
            const float g = acc[m * kNtile + n];
            const float u = acc[kMchunk * kNtile + m * kNtile + n];
            const float silu = g / (1.0f + __expf(-g));
            if (debug != 0 && route == 0 && n == 0) {
                printf("[grp-k0] call=%d e=%d tok=%d n0=%d m=%d xs=%.6g,%.6g,%.6g,%.6g wg=%.6g,%.6g,%.6g,%.6g "
                       "g=%.6g u=%.6g out=%.6g\n",
                       call_id, expert, order[m0 + m] / top_k, n0, m,
                       double(xs[m * kTileStride + 0]), double(xs[m * kTileStride + 1]),
                       double(xs[m * kTileStride + 2]), double(xs[m * kTileStride + 3]),
                       double(wg[n * kTileStride + 0]),
                       double(wg[n * kTileStride + 1]),
                       double(wg[n * kTileStride + 2]),
                       double(wg[n * kTileStride + 3]), double(g), double(u),
                       double(silu * u));
            }
            gated[std::size_t(route) * intermediate + n0 + n] = __float2bfloat16(silu * u);
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// down grouped: CTA = (expert, H row tile) for one 512-column slice. The tile's down rows are
// decoded once per K block and reused across the expert's routes; contributions are written
// route-major so the reduce below can sum them in route order, exactly.
template <int DT>
__global__ void down_grouped_kernel(const bf16* gated, ExpertBank bank_d, const std::int32_t* order,
                                    const std::int32_t* offsets, float* contrib, int hidden,
                                    int intermediate, int top_k, int slice_base, int slice_cols,
                                    int slice_tiles) {
    extern __shared__ unsigned char smem[];
    float* wd = reinterpret_cast<float*>(smem);
    float* gs = wd + kNtile * kTileStride;
    float* acc = gs + kMchunk * kTileStride;
    const int expert  = blockIdx.x;
    const int tile    = blockIdx.y;
    const int n0      = blockIdx.y * kNtile;
    if (blockIdx.z != 0) { return; }
    const int begin = offsets[expert];
    const int end   = offsets[expert + 1];
    for (int m0 = begin; m0 < end; m0 += kMchunk) {
        const int mc = min(kMchunk, end - m0);
        for (int i = threadIdx.x; i < kMchunk * kNtile; i += blockDim.x) { acc[i] = 0.0f; }
        __syncthreads();
        for (int kt = 0; kt < intermediate / kBlock; ++kt) {
            for (int idx = threadIdx.x; idx < mc * kBlock; idx += blockDim.x) {
                const int m    = idx / kBlock;
                const int kk   = idx % kBlock;
                const int route = order[m0 + m];
                gs[m * kTileStride + kk] = __bfloat162float(
                    gated[std::size_t(route) * intermediate + kt * kBlock + kk]);
            }
            for (int idx = threadIdx.x; idx < kNtile * 4; idx += blockDim.x) {
                const int r    = idx / 4;
                const int span = idx - r * 4;
                const auto* d  = expert_row(bank_d, expert, slice_base + n0 + r) +
                                std::size_t(kt) * bank_d.type_bytes;
                decode_block_span<DT>(d, span, wd + r * kTileStride + span * 64);
            }
            __syncthreads();
#pragma unroll 4
            for (int t = threadIdx.x; t < kMchunk * kNtile; t += blockDim.x) {
                const int m = t / kNtile;
                const int n = t % kNtile;
                if (m >= mc) { continue; }
                const float4* wp = reinterpret_cast<const float4*>(wd + n * kTileStride);
                const float4* gp = reinterpret_cast<const float4*>(gs + m * kTileStride);
                float dot = 0.0f;
#pragma unroll
                for (int kk = 0; kk < kBlock / 4; ++kk) {
                    const float4 a = gp[kk];
                    const float4 b = wp[kk];
                    dot = fmaf(a.x, b.x, dot);
                    dot = fmaf(a.y, b.y, dot);
                    dot = fmaf(a.z, b.z, dot);
                    dot = fmaf(a.w, b.w, dot);
                }
                acc[t] += dot;
            }
            __syncthreads();
        }
        for (int idx = threadIdx.x; idx < mc * kNtile; idx += blockDim.x) {
            const int m = idx / kNtile;
            const int n = idx % kNtile;
            const int route = order[m0 + m];
            contrib[std::size_t(route) * slice_cols + n0 + n] = acc[m * kNtile + n];
        }
        __syncthreads();
    }
    (void)tile;
    (void)hidden;
    (void)slice_tiles;
}

// ------------------------------------------------------------------------------------------------
// Epilogue: sum the route contributions in route order and add (or write) into the residual.
__global__ void down_reduce_kernel(const float* contrib, const float* coef, bf16* residual,
                                   int slice_cols, int top_k, int slice_base, int hidden,
                                   std::size_t residual_col_elems, int add) {
    const int token = blockIdx.x;
    for (int d = threadIdx.x; d < slice_cols; d += blockDim.x) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            sum = fmaf(coef[std::size_t(token) * top_k + r],
                       contrib[(std::size_t(token) * top_k + r) * slice_cols + d], sum);
        }
        const int dg = slice_base + d;
        bf16* dst    = residual + std::size_t(token) * residual_col_elems + dg;
        if (add != 0) { sum += __bfloat162float(*dst); }
        *dst = __float2bfloat16(sum);
    }
}

int g_grp_call_counter = 0;

template <int GT, int DT>
void launch_typed(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                  int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                  const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                  cudaStream_t stream) {
    const int tokens      = static_cast<int>(x.ne[1]);
    const int assignments = tokens * top_k;
    const int this_call = g_grp_call_counter++;
    const std::size_t total = grouped_prefill_workspace_bytes(top_k, intermediate, hidden, experts,
                                                             tokens);
    auto span = workspace.alloc_bytes(total, 256);
    auto* base = static_cast<std::byte*>(span.data);

    auto* offsets = reinterpret_cast<int*>(base);
    auto* cursor  = offsets + (experts + 1);
    auto* order   = cursor + (experts + 1);
    auto* gated   = reinterpret_cast<bf16*>(order + assignments);
    auto* contrib = reinterpret_cast<float*>(gated + std::size_t(assignments) * intermediate);

    const int slot_ints = 2 * (experts + 1) + assignments;
    (void)slot_ints;

    group_routes_kernel<<<1, 256, std::size_t(experts + 1) * sizeof(int), stream>>>(
        static_cast<const std::int32_t*>(ids.data), assignments, experts, offsets, cursor, order);

    const auto* xb = static_cast<const bf16*>(x.data);
    const std::size_t x_col_elems = x.nb[1] / sizeof(bf16);
    const int gate_smem = (2 * kNtile * kTileStride + kMchunk * kTileStride) * int(sizeof(float)) +
                          2 * kMchunk * kNtile * int(sizeof(float)) + kMchunk * int(sizeof(int));
    if (intermediate % kNtile == 0 && hidden % kBlock == 0) {
        const dim3 grid(experts, intermediate / kNtile);
        const int debug_on = std::getenv("NINFER_GGML_GROUPED_VERIFY") != nullptr ? 1 : 0;
        int debug_expert = -1;
        if (debug_on != 0) {
            cudaMemcpy(&debug_expert, ids.data, sizeof(debug_expert), cudaMemcpyDeviceToHost);
        }
        static bool gate_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&gate_up_grouped_kernel<GT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            return true;
        }();
        (void)gate_attr;
        gate_up_grouped_kernel<GT><<<grid, 256, gate_smem, stream>>>(
            xb, x_col_elems, banks.gate, banks.up, order, offsets, gated, hidden, intermediate,
            top_k, debug_expert, debug_on, this_call);
    } else {
        throw std::runtime_error("grouped prefill: unsupported hidden/intermediate width");
    }

    // NINFER_GGML_GROUPED_VERIFY=1: host reference for the first route's gate/up before the down
    // pass consumes them. Copies the encoded rows of the first route's expert and the first x
    // column back, recomputes swiglu(g)*u on the hos with the same block decoders, and prints the
    // first values side by side with `gated`.
    if (std::getenv("NINFER_GGML_GROUPED_VERIFY") != nullptr) {
        cudaStreamSynchronize(stream);
        std::int32_t route0_id = -1;
        cudaMemcpy(&route0_id, ids.data, sizeof(route0_id), cudaMemcpyDeviceToHost);
        std::vector<std::uint8_t> gbuf(std::size_t(intermediate) *
                                       std::size_t(banks.gate.row_bytes));
        std::vector<std::uint8_t> ubuf(std::size_t(intermediate) *
                                       std::size_t(banks.up.row_bytes));
        std::uint64_t gate_off = 0, up_off = 0;
        cudaMemcpy(&gate_off, banks.gate.offsets + route0_id, sizeof(gate_off),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(&up_off, banks.up.offsets + route0_id, sizeof(up_off),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(gbuf.data(), banks.gate.codes + gate_off, gbuf.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(ubuf.data(), banks.up.codes + up_off, ubuf.size(), cudaMemcpyDeviceToHost);
        std::vector<std::uint16_t> xcol(static_cast<std::size_t>(hidden), 0);
        cudaMemcpy(xcol.data(), x.data, xcol.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost);
        std::vector<std::uint16_t> gated0(static_cast<std::size_t>(intermediate), 0);
        cudaMemcpy(gated0.data(), gated, gated0.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost);
        const auto bf = [](std::uint16_t b) {
            std::uint32_t v = std::uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &v, sizeof(f));
            return f;
        };
        for (int n = 0; n < 4; ++n) {
            float g = 0.0f, u = 0.0f;
            for (int kb = 0; kb < hidden / 256; ++kb) {
                float gv[256], uv[256];
                core::decode_ggml_q4_k(
                    gbuf.data() + std::size_t(n) * banks.gate.row_bytes + kb * 144,
                    std::span<float>(gv, 256));
                core::decode_ggml_q4_k(
                    ubuf.data() + std::size_t(n) * banks.up.row_bytes + kb * 144,
                    std::span<float>(uv, 256));
                for (int i = 0; i < 256; ++i) {
                    const float xv = bf(xcol[std::size_t(kb) * 256 + i]);
                    g += gv[i] * xv;
                    u += uv[i] * xv;
                }
            }
            float wg0 = 0.0f, wg1 = 0.0f, wu0 = 0.0f;
            {
                float v[256];
                core::decode_ggml_q4_k(gbuf.data() + std::size_t(n) * banks.gate.row_bytes,
                                       std::span<float>(v, 256));
                wg0 = v[0];
                wg1 = v[1];
                core::decode_ggml_q4_k(ubuf.data() + std::size_t(n) * banks.up.row_bytes,
                                       std::span<float>(v, 256));
                wu0 = v[0];
            }
            float g_block0 = 0.0f;
            {
                float gv[256];
                core::decode_ggml_q4_k(gbuf.data() + std::size_t(n) * banks.gate.row_bytes,
                                       std::span<float>(gv, 256));
                for (int i = 0; i < 256; ++i) {
                    g_block0 += gv[i] * bf(xcol[std::size_t(i)]);
                }
            }
            const float ref = (g / (1.0f + std::exp(-g))) * u;
            std::fprintf(stderr,
                         "[grp-verify] call=%d e=%d n=%d ref=%.6g got=%.6g (g=%.6g u=%.6g wg0=%.6g wg1=%.6g "
                         "wu0=%.6g x0=%.6g)\n",
                         this_call, route0_id, n, double(ref), double(bf(gated0[std::size_t(n)])), double(g),
                         double(u), double(wg0), double(wg1), double(wu0), double(bf(xcol[0])));
            std::fprintf(stderr, "[grp-hostpart] call=%d n=%d g_block0=%.6g g_full=%.6g\n",
                         this_call, n, double(g_block0), double(g));
        }
        std::fflush(stderr);
    }

    const int slice_tiles = kDownSlice / kNtile;
    const int down_smem   = (kNtile * kTileStride + kMchunk * kTileStride) * int(sizeof(float)) +
                         kMchunk * kNtile * int(sizeof(float));
    const int* coef_i = static_cast<const int*>(nullptr);
    (void)coef_i;
    const float* coef = static_cast<const float*>(coefficients.data);
    auto* residual    = static_cast<bf16*>(out.data);
    const std::size_t residual_col_elems = out.nb[1] / sizeof(bf16);
    for (int s = 0; s * kDownSlice < hidden; ++s) {
        const int slice_base = s * kDownSlice;
        const int slice_cols = std::min(kDownSlice, hidden - slice_base);
        const int tiles      = (slice_cols + kNtile - 1) / kNtile;
        (void)slice_tiles;
        const dim3 grid(experts, tiles);
        static bool down_attr = [] {
            (void)cudaFuncSetAttribute(
                reinterpret_cast<const void*>(&down_grouped_kernel<DT>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            return true;
        }();
        (void)down_attr;
        down_grouped_kernel<DT><<<grid, 256, down_smem, stream>>>(
            gated, banks.down, order, offsets, contrib, hidden, intermediate, top_k, slice_base,
            slice_cols, tiles);
        down_reduce_kernel<<<tokens, 256, 0, stream>>>(
            contrib, coef, residual, slice_cols, top_k, slice_base, hidden, residual_col_elems,
            mode == MoeEpilogue::AddResidual ? 1 : 0);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t grouped_prefill_workspace_bytes(int top_k, int intermediate, int hidden, int experts,
                                            int tokens) {
    (void)hidden;
    const std::size_t assignments = std::size_t(top_k) * std::size_t(tokens);
    const std::size_t ints = 2 * (std::size_t(experts) + 1) + assignments;
    std::size_t bytes = ints * sizeof(int);
    bytes += assignments * std::size_t(intermediate) * sizeof(bf16);
    bytes += assignments * std::size_t(std::min(kDownSlice, hidden)) * sizeof(float);
    return (bytes + 255) & ~std::size_t(255);
}

bool grouped_prefill_supported(const ExpertBanks& banks, int hidden, int intermediate, int experts,
                               int top_k) {
    if (hidden % kBlock != 0 || intermediate % kNtile != 0) { return false; }
    const int gt = banks.gate.type;
    if (gt != 0 && gt != 1) { return false; }
    if (banks.up.type != gt) { return false; }
    const int dt = banks.down.type;
    if (dt != 1 && dt != 2) { return false; }
    (void)experts;
    (void)top_k;
    return true;
}

void launch_grouped_prefill(const Tensor& x, const ExpertBanks& banks, int hidden, int intermediate,
                            int experts, int top_k, MoeEpilogue mode, const Tensor& ids,
                            const Tensor& coefficients, Tensor& out, MemoryArena& workspace,
                            cudaStream_t stream) {
    if (std::getenv("NINFER_GGML_GROUPED_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[grp] hidden=%d tokens=%d x_ne=%lld x_nb1=%lld ids_nb1=%lld coef_nb1=%lld "
                     "out_nb1=%lld\n",
                     hidden, static_cast<int>(x.ne[1]), static_cast<long long>(x.ne[0]),
                     static_cast<long long>(x.nb[1]), static_cast<long long>(ids.nb[1]),
                     static_cast<long long>(coefficients.nb[1]),
                     static_cast<long long>(out.nb[1]));
        std::fprintf(stderr,
                     "[grp] gate type=%d rb=%d es=%llu off=%d host_off=%d hf=%d | up type=%d rb=%d | "
                     "down type=%d rb=%d es=%llu off=%d host_off=%d hf=%d mode=%d\n",
                     banks.gate.type, banks.gate.row_bytes,
                     static_cast<unsigned long long>(banks.gate.expert_stride),
                     banks.gate.offsets != nullptr, banks.gate.host_offsets != nullptr,
                     banks.gate.host_flags != nullptr, banks.up.type, banks.up.row_bytes,
                     banks.down.type, banks.down.row_bytes,
                     static_cast<unsigned long long>(banks.down.expert_stride),
                     banks.down.offsets != nullptr, banks.down.host_offsets != nullptr,
                     banks.down.host_flags != nullptr, static_cast<int>(mode));
        std::fflush(stderr);
    }
    if (!grouped_prefill_supported(banks, hidden, intermediate, experts, top_k)) {
        throw std::runtime_error("grouped prefill: unsupported expert encodings");
    }
    const int gt = banks.gate.type;
    const int dt = banks.down.type;
    if (gt == 0 && dt == 1) {
        launch_typed<0, 1>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else if (gt == 0 && dt == 2) {
        launch_typed<0, 2>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else if (gt == 1 && dt == 1) {
        launch_typed<1, 1>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    } else {
        launch_typed<1, 2>(x, banks, hidden, intermediate, experts, top_k, mode, ids, coefficients,
                           out, workspace, stream);
    }
}

} // namespace ninfer::ops::detail::ggml
