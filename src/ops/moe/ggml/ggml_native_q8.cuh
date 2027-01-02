// Native-GGML expert dot product kernels: q8_1 activations against the weights' stored GGUF blocks.
//
// The block layouts, the dp4a chains and the per-format dot products are llama.cpp's
// (ggml-common.h, ggml-cuda/vecdotq.cuh; MIT), transcribed through Strata engine 0.1.78's
// engine/src/kernels/cuda/iq_kernels.cu ("Unsloth's UD-Q4_K_XL experts" section), which is the
// reference this tree ports.  The activation contract is llama.cpp's q8_1: 32 values per block,
// fp16 scale, fp16 sum, 32 int8 codes (36 bytes).
//
// Only the formats the Qwen4-35B-A3B GGUF actually stores experts in are instantiated here:
// Q4_K (12), Q5_K (13), Q6_K (14) and Q8_0 (8, for the MTP sidecar's experts/dense weights).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::ggml::native_q8 {

constexpr int kQK_K   = 256;  // values per K-quant super-block
constexpr int kQK8_1  = 32;   // values per q8_1 activation block
constexpr int kQK8_0  = 32;   // values per q8_0 weight block

// llama.cpp's ggml-common.h constants (the QR/QI families the CUDA vec dots index with).
constexpr int kQR4_K = 2, kQI4_K = kQK_K / (4 * kQR4_K), kQR5_K = 2,
              kQI5_K = kQK_K / (4 * kQR5_K), kQR6_K = 2, kQI6_K = kQK_K / (4 * kQR6_K);
constexpr int kQR8_1 = 1, kQI8_1 = kQK8_1 / (4 * kQR8_1);
constexpr int kQR8_0 = 1, kQI8_0 = kQK8_0 / (4 * kQR8_0);
constexpr int kVdrQ4K = 2, kVdrQ5K = 2, kVdrQ6K = 1, kVdrQ8_0 = 2, kVdrQ8_1 = 2;

struct BlockQ4K {
    half2   dm;           // d (scale), dmin (min)
    uint8_t scales[12];   // 6-bit scales and mins, K_SCALE_SIZE
    uint8_t qs[128];      // 4-bit quants
};
struct BlockQ5K {
    half2   dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
struct BlockQ80 {
    half   d;
    int8_t qs[32];
};
struct BlockQ81 {
    half2  ds;   // d, d*sum(q)
    int8_t qs[32];
};
static_assert(sizeof(BlockQ4K) == 144, "q4_K block size");
static_assert(sizeof(BlockQ5K) == 176, "q5_K block size");
static_assert(sizeof(BlockQ6K) == 210, "q6_K block size");
static_assert(sizeof(BlockQ80) == 34, "q8_0 block size");
static_assert(sizeof(BlockQ81) == 36, "q8_1 block size");

__device__ __forceinline__ int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return static_cast<const int*>(x)[i32];
}

// ---- Q4_K -------------------------------------------------------------------------------------
__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl(const int* v, const int* u, const uint8_t* sc,
                                                        const uint8_t* m, const half2& dm4,
                                                        const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < kQR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a(v1i, u[2 * i + 1], dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = dp4a(0x01010101, u[2 * i + 1], dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3f) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3f) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* vbq, const BlockQ81* bq8_1,
                                                   const int& kbx, const int& iqs) {
    const BlockQ4K* bq4 = reinterpret_cast<const BlockQ4K*>(vbq) + kbx;
    int v[2];
    int u[2 * kQR4_K];
    float d8[kQR4_K];
    const int bq8_offset = kQR4_K * ((iqs / 2) / (kQI8_1 / 2));
    const int* q4 = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m  = sc + 2;
#pragma unroll
    for (int i = 0; i < kQR4_K; ++i) {
        const BlockQ81* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl(v, u, sc, m, bq4->dm, d8);
}

// ---- Q5_K -------------------------------------------------------------------------------------
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl(const int* vl, const int* vh, const int* u,
                                                        const uint8_t* sc, const uint8_t* m,
                                                        const half2& dm5, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < kQR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = dp4a(v0i, u[2 * i + 0], dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = dp4a(0x01010101, u[2 * i + 0], dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* vbq, const BlockQ81* bq8_1,
                                                   const int& kbx, const int& iqs) {
    const BlockQ5K* bq5 = reinterpret_cast<const BlockQ5K*>(vbq) + kbx;
    int vl[2];
    int vh[2];
    int u[2 * kQR5_K];
    float d8[kQR5_K];
    const int bq8_offset = kQR5_K * ((iqs / 2) / (kQI8_1 / 2));
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m  = sc + 2;
#pragma unroll
    for (int i = 0; i < kQR5_K; ++i) {
        const BlockQ81* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// ---- Q6_K -------------------------------------------------------------------------------------
__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl(const int vl, const int vh, const int* u,
                                                        const int8_t* scales, const float d,
                                                        const float* d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < kQR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi  = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* vbq, const BlockQ81* bq8_1,
                                                   const int& kbx, const int& iqs) {
    const BlockQ6K* bq6 = reinterpret_cast<const BlockQ6K*>(vbq) + kbx;
    const int bq8_offset = 2 * kQR6_K * (iqs / (kQI6_K / 2)) + (iqs % (kQI6_K / 2)) / (kQI6_K / 4);
    const int scale_offset = (kQI6_K / 4) * (iqs / (kQI6_K / 2)) + (iqs % (kQI6_K / 2)) / (kQI6_K / 8);
    const int vh_shift = 2 * ((iqs % (kQI6_K / 2)) / (kQI6_K / 4));
    const int vl = get_int_b2(bq6->ql, iqs);
    const int vh = get_int_b2(bq6->qh, (kQI6_K / 4) * (iqs / (kQI6_K / 2)) + iqs % (kQI6_K / 4)) >>
                   vh_shift;
    const int8_t* scales = bq6->scales + scale_offset;
    int u[kQR6_K];
    float d8[kQR6_K];
#pragma unroll
    for (int i = 0; i < kQR6_K; ++i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % kQI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl(vl, vh, u, scales, __half2float(bq6->d), d8);
}

// ---- Q8_0 -------------------------------------------------------------------------------------
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* vbq, const BlockQ81* bq8_1,
                                                   const int& kbx, const int& iqs) {
    const BlockQ80* bq8_0 = reinterpret_cast<const BlockQ80*>(vbq) + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ8_0; ++i)
        sumi = dp4a(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    return __half2float(bq8_0->d) * __low2float(bq8_1->ds) * static_cast<float>(sumi);
}

// ---- format traits and the per-row warp dot --------------------------------------------------
template <int Type>
struct Fmt;

template <>
struct Fmt<12> {
    static constexpr int qk = 256, ipb = kQI4_K / kVdrQ4K, step = kVdrQ4K;
    __device__ static float dot(const void* v, const BlockQ81* y, int kbx, int iqs) {
        return vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<13> {
    static constexpr int qk = 256, ipb = kQI5_K / kVdrQ5K, step = kVdrQ5K;
    __device__ static float dot(const void* v, const BlockQ81* y, int kbx, int iqs) {
        return vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<14> {
    static constexpr int qk = 256, ipb = kQI6_K / kVdrQ6K, step = kVdrQ6K;
    __device__ static float dot(const void* v, const BlockQ81* y, int kbx, int iqs) {
        return vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    }
};
template <>
struct Fmt<8> {
    static constexpr int qk = 32, ipb = kQI8_0 / kVdrQ8_0, step = kVdrQ8_0;
    __device__ static float dot(const void* v, const BlockQ81* y, int kbx, int iqs) {
        return vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// One weight row against one q8_1 activation, cooperatively by a warp. `nb` is the number of the
// format's blocks in the row (`n_in / Fmt::qk`).
template <int Type>
__device__ __forceinline__ float row_dot(const uint8_t* row, const BlockQ81* x, int nb, int lane) {
    using F = Fmt<Type>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb;
        const int iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

// ggml type id for a QType, or -1 when this module has no vec dot for it.
inline int type_of_qtype(int qt) noexcept {
    switch (qt) {
    case 0: return 12;  // GGML_Q4_K in the engine's decode index (see ggml_experts.cu)
    case 1: return 13;  // GGML_Q5_K
    case 2: return 14;  // GGML_Q6_K
    default: return -1;
    }
}

// Float activation -> q8_1 block (llama.cpp's contract: d = amax/127, q = round(x/d), ds.y = d*sum).
__device__ __forceinline__ void store_q8_1(const float* x, BlockQ81* out, int group) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    // ds stores d in FP16. A positive amax below 127 * 2^-24 rounds d to zero and erases the
    // whole block (or inflates its peak when dividing by an unstorable scale), so clamp to the
    // smallest positive FP16 subnormal; integer multiples of 2^-24 then still fit in int8.
    // Non-finite amax degrades to d = 0 (all q = 0), never to an infinite scale.
    const float d = (isfinite(amax) && amax > 0.0f) ? fmaxf(amax / 127.0f, 0x1p-24f) : 0.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    float sum = 0.0f;
    int8_t* q = out[group].qs;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        const float r = rintf(v * id);
        const int qv = static_cast<int>(r);
        q[i]  = static_cast<int8_t>(qv);
        sum += r;
    }
    out[group].ds = make_half2(__float2half(d), __float2half(d * sum));
}

}  // namespace ninfer::ops::detail::ggml::native_q8
