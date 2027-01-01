// task-55: Tree-16 QSA tree-aware verify device subset (BF16 non-streamed paged dense-equivalent).
// See qsa_tree16_ops.h for the scope, layouts and the accept commit contract.

#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"

#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/rk4_codec.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/softmax_attention/qsa/norm_rope.cuh"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ops/softmax_attention/qsa/sparse_gqa_stream.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr int kTreeColumns = 16;
constexpr int kTreeLanes = 8;
constexpr int kTreeLayers = 256;
static_assert(kTreeColumns == kQsaTree16MaxColumns,
              "QSA tree scratch capacity width must match the frame/plan column cap");

struct TreeLayerMeta {
    const void* index_key_norm = nullptr;
    float rms_epsilon = 0.0f;
    float rope_theta = 0.0f;
    bool norm_unit_offset = true;
};

struct TreeScratchHolder {
    std::mutex mutex;
    void* allocation = nullptr;
    std::size_t allocation_bytes = 0;
    QsaTree16ScratchView view{};
    TreeLayerMeta meta[kTreeLayers];
};

TreeScratchHolder& tree_scratch_holder() {
    static TreeScratchHolder holder;
    return holder;
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("qsa_tree16: ") + what + ": " +
                                 cudaGetErrorString(status));
}

// ---------------------------------------------------------------------------------------------
// Gather staged K/V columns from the scratch paged cache into the dense tree column layout.
// Scratch physical page mapping: row b owns physical pages 2*b and 2*b+1; logical page lp is
// mapped to 2*b + (lp - (base_b >> 6)). The caller builds the same mapping in the scratch
// block table for ops::qsa_prepare.
// ---------------------------------------------------------------------------------------------
struct GatherKernelArgs {
    const std::uint16_t* k_pages;
    const std::uint16_t* v_pages;
    std::uint16_t* k_out[kTreeLanes];
    std::uint16_t* v_out[kTreeLanes];
    int base[kTreeLanes];
    int pages_per_row;
    int first_page[kTreeLanes];
    int columns;
    int head_dim;
    int kv_heads;
};

__global__ void gather_kv_columns_kernel(const __grid_constant__ GatherKernelArgs a) {
    const int col = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int pos = a.base[b] + col;
    const int page = b * a.pages_per_row + ((pos >> 6) - a.first_page[b]);
    const int off = pos & 63;
    const std::int64_t src =
        (static_cast<std::int64_t>(page) * a.kv_heads + h) * 64 * a.head_dim +
        static_cast<std::int64_t>(off) * a.head_dim;
    // Per-row column scratch layout [head_dim, kv_heads, columns] (k_out[b] is the row's own
    // base pointer; the dense tree attention and commit kernels read batch=1 per row).
    const std::int64_t dst =
        (static_cast<std::int64_t>(h) +
         static_cast<std::int64_t>(a.kv_heads) * static_cast<std::int64_t>(col)) *
        a.head_dim;
    if (a.k_out[b] == nullptr || a.v_out[b] == nullptr) return;
    for (int d = threadIdx.x; d < a.head_dim; d += blockDim.x) {
        a.k_out[b][dst + d] = a.k_pages[src + d];
        a.v_out[b][dst + d] = a.v_pages[src + d];
    }
}

// rk4v4 gather: decode the staged scratch rk4v4 pages into the dense-tree column layout.
// K stays in the rotated (Hadamard) domain as BF16 — the rk4v4 attention kernel rotates the
// query with normalized_hadamard_d256_inplace and scores in the rotated domain, exactly like the
// QSA sparse rk4v4 kernel. V is decoded in the original frame as FP16.
struct GatherRk4KernelArgs {
    const std::uint8_t* k_data;
    const std::uint8_t* v_data;
    const std::uint16_t* k_scale; // FP16 [pages][kv_heads][64][4]
    const std::uint16_t* v_scale;
    __nv_bfloat16* k_out[kTreeLanes];
    __half* v_out[kTreeLanes];
    int base[kTreeLanes];
    int pages_per_row;
    int first_page[kTreeLanes];
    int columns;
    int kv_heads;
    std::uint8_t* kv_stage; // per-layer staged quantized columns (may be null)
};

__global__ void gather_kv_columns_rk4v4_kernel(const __grid_constant__ GatherRk4KernelArgs a) {
    const int col = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int pos = a.base[b] + col;
    const int page = b * a.pages_per_row + ((pos >> 6) - a.first_page[b]);
    const int off = pos & 63;
    if (a.k_out[b] == nullptr || a.v_out[b] == nullptr) return;
    const std::int64_t cell =
        (static_cast<std::int64_t>(page) * a.kv_heads + h) * 64 + off;
    const std::uint8_t* kd = a.k_data + cell * 128;
    const std::uint8_t* vd = a.v_data + cell * 128;
    const __half* ks = reinterpret_cast<const __half*>(a.k_scale) + cell * 4;
    const __half* vs = reinterpret_cast<const __half*>(a.v_scale) + cell * 4;
    const std::int64_t dst =
        (static_cast<std::int64_t>(h) +
         static_cast<std::int64_t>(a.kv_heads) * col) * 256;
    if (a.kv_stage != nullptr) {
        const std::int64_t sidx =
            ((static_cast<std::int64_t>(b) * a.kv_heads + h) * a.columns + col) *
            kQsaTree16Rk4v4CellBytes;
        std::uint8_t* st = a.kv_stage + sidx;
        const auto* ksc = reinterpret_cast<const std::uint8_t*>(ks);
        const auto* vsc = reinterpret_cast<const std::uint8_t*>(vs);
        for (int i = threadIdx.x; i < kQsaTree16Rk4v4KDataBytes; i += blockDim.x) {
            st[i] = kd[i];
            st[kQsaTree16Rk4v4VDataOffset + i] = vd[i];
        }
        if (threadIdx.x < kQsaTree16Rk4v4KScaleBytes) {
            st[kQsaTree16Rk4v4KScaleOffset + threadIdx.x] = ksc[threadIdx.x];
            st[kQsaTree16Rk4v4VScaleOffset + threadIdx.x] = vsc[threadIdx.x];
        }
    }
    for (int d = threadIdx.x; d < 256; d += blockDim.x) {
        const int group = d / 64;
        const float kv = static_cast<float>(rk4_unpack(kd[d >> 1], d & 1)) *
                         __half2float(ks[group]);
        const float vv = static_cast<float>(rk4_unpack(vd[d >> 1], d & 1)) *
                         __half2float(vs[group]);
        a.k_out[b][dst + d] = __float2bfloat16_rn(kv);
        a.v_out[b][dst + d] = __float2half_rn(vv);
    }
}

// ---------------------------------------------------------------------------------------------
// Accept commit: index-leaf blocks completed by the accepted path. Mirrors prepare_raw's block
// pooling (0.25 * sum of the four raw BF16 records -> BF16 round) + norm_rotate<128> with the
// block's first-token RoPE coordinate and the index-key norm. Blocks straddling base take their
// committed raw records from the persistent tail state (before), in-tree records from the staged
// per-column records through the accepted path.
// ---------------------------------------------------------------------------------------------
struct IndexCommitKernelArgs {
    const __nv_bfloat16* raw_records; // scratch [128][columns][batch] for this layer
    const std::int32_t* rope_records; // scratch [3][columns][batch]
    const std::int32_t* path;         // [batch][columns]
    const std::int32_t* counts;       // [batch] licensed counts (a + 1)
    const std::int32_t* base_positions; // [batch]
    const std::int32_t* block_tables; // [table_rows][logical_pages]
    int logical_pages;
    const std::int32_t* table_rows;   // [batch]
    __nv_bfloat16* index_keys;        // [pages][16][128] persistent layer index leaves
    std::int64_t key_slot_stride;     // elements between adjacent 4-token block slots
    std::int64_t key_page_stride;     // elements between adjacent pages
    const __nv_bfloat16* tail_raw;    // persistent tail raw_keys [128][3][S]
    std::int64_t tail_raw_column;     // elements per tail column (token offset)
    std::int64_t tail_raw_outer;      // elements per tail slot
    const std::int32_t* tail_rope;    // persistent tail first_rope [3][S]
    std::int64_t tail_rope_column;    // elements per tail slot
    const std::int32_t* source_slots; // [batch]
    const __nv_bfloat16* wik;         // index-key norm [128]
    float epsilon;
    double frequency[32];
    bool unit_offset;
    int columns;
};

template <bool BoundedPhase>
__global__ void index_commit_kernel(const __grid_constant__ IndexCommitKernelArgs a) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 32 lanes
    if (lane >= 32) return;
    const int count = a.counts[b];
    if (count < 1) return;
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int slot = a.source_slots[b];
    const int table_row = a.table_rows[b];
    const std::int64_t raw_batch = static_cast<std::int64_t>(a.columns) * 128;
    for (int g = base / 4;; ++g) {
        const int p = 4 * g + 3;
        if (p >= frontier) break;
        const int first = 4 * g;
        if (first < 0) break;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool ok = true;
        for (int j = 0; j < 4; ++j) {
            const int token = first + j;
            const __nv_bfloat16* raw = nullptr;
            if (token < base) {
                const int idx = token - (base - base % 4);
                if (idx < 0 || idx >= 3) { ok = false; break; }
                raw = a.tail_raw + idx * a.tail_raw_column + slot * a.tail_raw_outer;
            } else {
                const int k = token - base;
                if (k < 0 || k >= a.columns) { ok = false; break; }
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col < 0 || col >= a.columns) { ok = false; break; }
                raw = a.raw_records + static_cast<std::int64_t>(col) * 128 +
                      static_cast<std::int64_t>(b) * raw_batch;
            }
            for (int c = 0; c < 4; ++c)
                pooled[c] += 0.25F * __bfloat162float(raw[lane + 32 * c]);
        }
        if (!ok) continue;
        for (int c = 0; c < 4; ++c)
            pooled[c] = __bfloat162float(__float2bfloat16_rn(pooled[c]));
        const int axis = lane % 3;
        std::int32_t rho = 0;
        if (first < base) {
            rho = a.tail_rope[axis + slot * a.tail_rope_column];
        } else {
            const int k = first - base;
            const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
            if (col < 0 || col >= a.columns) continue;
            rho = a.rope_records[axis + static_cast<std::int64_t>(col) * 3 +
                                 static_cast<std::int64_t>(b) * a.columns * 3];
        }
        const float2 sc = prepare_sincos<BoundedPhase>(a.frequency[lane], rho);
        norm_rotate<128>(pooled, a.wik, a.epsilon, sc, lane, a.unit_offset);
        const int page =
            a.block_tables[static_cast<std::int64_t>(table_row) * a.logical_pages +
                           (first >> 6)];
        if (page < 0) continue;
        const int block_slot = (p >> 2) % 16;
        __nv_bfloat16* out = a.index_keys +
                             static_cast<std::int64_t>(page) * a.key_page_stride +
                             static_cast<std::int64_t>(block_slot) * a.key_slot_stride;
        for (int c = 0; c < 4; ++c)
            out[lane + 32 * c] = __float2bfloat16_rn(pooled[c]);
    }
}

// Raw tail state commit along the accepted path (equivalent to qsa_tail_extract with the
// accepted-path records gathered in chain order).
struct TailCommitKernelArgs {
    const __nv_bfloat16* raw_records;
    const std::int32_t* rope_records;
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const __nv_bfloat16* before_raw;
    std::int64_t before_raw_column;
    std::int64_t before_raw_outer;
    __nv_bfloat16* after_raw;
    std::int64_t after_raw_column;
    std::int64_t after_raw_outer;
    const std::int32_t* before_rope;
    std::int64_t before_rope_column;
    std::int32_t* after_rope;
    std::int64_t after_rope_column;
    const std::int32_t* source_slots;
    const std::int32_t* destination_slots;
    int columns;
};

__global__ void tail_commit_kernel(const __grid_constant__ TailCommitKernelArgs a) {
    const int b = blockIdx.x;
    const int f = threadIdx.x; // 0..127 features
    const int count = a.counts[b];
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int length = frontier % 4;
    const int begin = frontier - length;
    const int source_slot = a.source_slots[b];
    const int destination_slot = a.destination_slots[b];
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
    if (f < 128) {
        __nv_bfloat16 values[3] = {zero, zero, zero};
        for (int j = 0; j < 3; ++j) {
            if (j >= length) continue;
            const int token = begin + j;
            if (token < base) {
                values[j] = a.before_raw[f + static_cast<std::int64_t>(j) * a.before_raw_column +
                                         static_cast<std::int64_t>(source_slot) *
                                             a.before_raw_outer];
            } else {
                const int k = token - base;
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col < 0 || col >= a.columns) {
                    values[j] = zero;
                } else {
                    values[j] = a.raw_records[static_cast<std::int64_t>(f) +
                                              static_cast<std::int64_t>(col) * 128 +
                                              static_cast<std::int64_t>(b) * a.columns * 128];
                }
            }
        }
        for (int j = 0; j < 3; ++j)
            a.after_raw[f + static_cast<std::int64_t>(j) * a.after_raw_column +
                        static_cast<std::int64_t>(destination_slot) * a.after_raw_outer] =
                values[j];
    }
    if (f < 3) {
        std::int32_t coordinate = 0;
        if (length != 0) {
            if (begin < base) {
                coordinate = a.before_rope[f + static_cast<std::int64_t>(source_slot) *
                                                   a.before_rope_column];
            } else {
                const int k = begin - base;
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col >= 0 && col < a.columns) {
                    coordinate = a.rope_records[static_cast<std::int64_t>(f) +
                                                static_cast<std::int64_t>(col) * 3 +
                                                static_cast<std::int64_t>(b) * a.columns * 3];
                }
            }
        }
        a.after_rope[f + static_cast<std::int64_t>(destination_slot) * a.after_rope_column] =
            coordinate;
    }
}

// ---------------------------------------------------------------------------------------------
// task-64: rk4v4 masked dense tree GQA. Mirrors df2_tree16_attention_masked_bf16 but decodes the
// persistent rk4v4 pages (U8 packed int4 + FP16 G64 scales) and rotates the query once per warp
// with normalized_hadamard_d256_inplace (the QSA sparse rk4v4 kernel rotates Q the same way and
// keeps K in the rotated domain). Tree column scratch: K BF16 rotated / V FP16 original frame.
// One block per (column, query head), 256 threads = 8 warps; batch = 1 pointer layout.
// ---------------------------------------------------------------------------------------------
struct Rk4v4AttnKernelArgs {
    const __nv_bfloat16* query;
    const __nv_bfloat16* k_columns;
    const __half* v_columns;
    const std::int32_t* cache_positions;
    const std::uint32_t* visible;
    const std::int32_t* valid_nodes;
    const std::uint8_t* k_pages;
    const std::uint8_t* v_pages;
    const std::uint8_t* k_scale_pages;
    const std::uint8_t* v_scale_pages;
    std::int64_t k_token_stride;
    std::int64_t k_head_stride;
    std::int64_t k_page_stride;
    std::int64_t v_token_stride;
    std::int64_t v_head_stride;
    std::int64_t v_page_stride;
    std::int64_t ks_token_stride;
    std::int64_t ks_head_stride;
    std::int64_t ks_page_stride;
    std::int64_t vs_token_stride;
    std::int64_t vs_head_stride;
    std::int64_t vs_page_stride;
    const std::int32_t* block_tables;
    const std::int32_t* table_row;
    int kv_heads;
    int query_heads;
    int columns;
    int logical_pages;
    float scale;
    __nv_bfloat16* out;
};

__global__ void rk4v4_tree_attention_kernel(const __grid_constant__ Rk4v4AttnKernelArgs a) {
    constexpr int kWarps = 8;
    constexpr int kLanes = 32;
    constexpr int D = 256;
    constexpr int kDimsPerLane = D / kLanes;
    const int u = blockIdx.x;
    const int hq = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & (kLanes - 1);
    const int warp = tid >> 5;
    const std::int64_t out_base =
        static_cast<std::int64_t>(D) *
        (hq + static_cast<std::int64_t>(a.query_heads) * u);
    int T = a.valid_nodes[0];
    if (T > a.columns) { T = a.columns; }
    const std::uint32_t band = T > 0 ? (a.visible[u] & ((1u << T) - 1u)) : 0u;
    if (u >= T || band == 0u) {
        for (int d = tid; d < D; d += blockDim.x) {
            a.out[out_base + d] = __float2bfloat16(0.0f);
        }
        return;
    }
    float qreg[kDimsPerLane];
    float oreg[kDimsPerLane];
    for (int i = 0; i < kDimsPerLane; ++i) {
        qreg[i] = __bfloat162float(a.query[out_base + lane + 32 * i]);
        oreg[i] = 0.0f;
    }
    // rk4v4 K is stored in the Hadamard-rotated domain; rotate the query to match.
    normalized_hadamard_d256_inplace(qreg, lane);
    const int group = a.query_heads / a.kv_heads;
    const int hkv = hq / group;
    const int base = a.cache_positions[0];
    const int table_row = a.table_row[0];
    const std::int32_t* table =
        a.block_tables + static_cast<std::int64_t>(table_row) * a.logical_pages;

    __shared__ float s_scores[kWarps];
    __shared__ int s_scratch_cols[16];
    __shared__ int s_scratch_count;
    float m = -INFINITY;
    float l = 0.0f;
    const auto read_key_k = [&](int key, int warp_index) {
        const int lp = key >> 6;
        if (lp < 0 || lp >= a.logical_pages) {
            if (lane == 0) { s_scores[warp_index] = -INFINITY; }
            return;
        }
        const int page = table[lp];
        if (page < 0) {
            if (lane == 0) { s_scores[warp_index] = -INFINITY; }
            return;
        }
        const int off = key & 63;
        const std::uint8_t* kd = a.k_pages + static_cast<std::int64_t>(page) * a.k_page_stride +
                                 static_cast<std::int64_t>(hkv) * a.k_head_stride +
                                 static_cast<std::int64_t>(off) * a.k_token_stride;
        const std::uint8_t* ksb =
            a.k_scale_pages + static_cast<std::int64_t>(page) * a.ks_page_stride +
            static_cast<std::int64_t>(hkv) * a.ks_head_stride +
            static_cast<std::int64_t>(off) * a.ks_token_stride;
        const __half* ks = reinterpret_cast<const __half*>(ksb);
        float dot = 0.0f;
        for (int i = 0; i < kDimsPerLane; ++i) {
            const int d = lane + 32 * i;
            dot += qreg[i] * (static_cast<float>(rk4_unpack(kd[d >> 1], d & 1)) *
                               __half2float(ks[d / 64]));
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) { dot += __shfl_xor_sync(0xffffffffu, dot, sh); }
        if (lane == 0) { s_scores[warp_index] = dot * a.scale; }
    };
    int k0 = 0;
    while (k0 < base) {
        const int key = k0 + warp;
        if (key < base) {
            read_key_k(key, warp);
        } else if (lane == 0) {
            s_scores[warp] = -INFINITY;
        }
        __syncthreads();
        const int tile_n = (base - k0) < kWarps ? (base - k0) : kWarps;
        float tile_max = -INFINITY;
        for (int j = 0; j < tile_n; ++j) { tile_max = fmaxf(tile_max, s_scores[j]); }
        if (tile_max > -INFINITY) {
            const float m_new = fmaxf(m, tile_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            l *= alpha;
            for (int i = 0; i < kDimsPerLane; ++i) { oreg[i] *= alpha; }
            m = m_new;
            for (int j = 0; j < tile_n; ++j) {
                const float score = s_scores[j];
                if (score == -INFINITY) { continue; }
                const int key_j = k0 + j;
                const int page = table[key_j >> 6];
                if (page < 0) { continue; }
                const int off = key_j & 63;
                const std::uint8_t* vd =
                    a.v_pages + static_cast<std::int64_t>(page) * a.v_page_stride +
                    static_cast<std::int64_t>(hkv) * a.v_head_stride +
                    static_cast<std::int64_t>(off) * a.v_token_stride;
                const std::uint8_t* vsb =
                    a.v_scale_pages + static_cast<std::int64_t>(page) * a.vs_page_stride +
                    static_cast<std::int64_t>(hkv) * a.vs_head_stride +
                    static_cast<std::int64_t>(off) * a.vs_token_stride;
                const __half* vs = reinterpret_cast<const __half*>(vsb);
                const float p = __expf(score - m);
                l += p;
                for (int i = 0; i < kDimsPerLane; ++i) {
                    const int d = lane + 32 * i;
                    oreg[i] += p * (static_cast<float>(rk4_unpack(vd[d >> 1], d & 1)) *
                                     __half2float(vs[d / 64]));
                }
            }
        }
        k0 += kWarps;
        __syncthreads();
    }
    if (tid == 0) {
        int n = 0;
        for (int c = 0; c < T && c < a.columns; ++c) {
            if ((band >> c) & 1u) { s_scratch_cols[n++] = c; }
        }
        s_scratch_count = n;
    }
    __syncthreads();
    const int n_scratch = s_scratch_count;
    int k0s = 0;
    while (k0s < n_scratch) {
        const int idx = k0s + warp;
        if (idx < n_scratch) {
            const int col = s_scratch_cols[idx];
            const std::int64_t kb =
                static_cast<std::int64_t>(D) *
                (hkv + static_cast<std::int64_t>(a.kv_heads) * col);
            float dot = 0.0f;
            for (int i = 0; i < kDimsPerLane; ++i) {
                dot += qreg[i] * __bfloat162float(a.k_columns[kb + lane + 32 * i]);
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) { dot += __shfl_xor_sync(0xffffffffu, dot, sh); }
            if (lane == 0) { s_scores[warp] = dot * a.scale; }
        } else if (lane == 0) {
            s_scores[warp] = -INFINITY;
        }
        __syncthreads();
        const int tile_n = (n_scratch - k0s) < kWarps ? (n_scratch - k0s) : kWarps;
        float tile_max = -INFINITY;
        for (int j = 0; j < tile_n; ++j) { tile_max = fmaxf(tile_max, s_scores[j]); }
        if (tile_max > -INFINITY) {
            const float m_new = fmaxf(m, tile_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            l *= alpha;
            for (int i = 0; i < kDimsPerLane; ++i) { oreg[i] *= alpha; }
            m = m_new;
            for (int j = 0; j < tile_n; ++j) {
                const float score = s_scores[j];
                if (score == -INFINITY) { continue; }
                const int col = s_scratch_cols[k0s + j];
                const std::int64_t vb =
                    static_cast<std::int64_t>(D) *
                    (hkv + static_cast<std::int64_t>(a.kv_heads) * col);
                const float p = __expf(score - m);
                l += p;
                for (int i = 0; i < kDimsPerLane; ++i) {
                    oreg[i] += p * __half2float(a.v_columns[vb + lane + 32 * i]);
                }
            }
        }
        k0s += kWarps;
        __syncthreads();
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int i = 0; i < kDimsPerLane; ++i) {
        a.out[out_base + lane + 32 * i] = __float2bfloat16(oreg[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------------------------
// task-64: accept-path KV commit.
//   rk4v4: copy the staged quantized cell bytes (K data 128, K scale 8, V data 128, V scale 8)
//          from the per-layer scratch stage into the persistent rk4v4 pages at base+k.
//   BF16:  copy the gathered per-row column scratch (K BF16, V FP16) into the persistent pages.
// Only accepted path columns are written; absent pages (negative table entry) are skipped.
// ---------------------------------------------------------------------------------------------
struct CommitKvRk4KernelArgs {
    const std::uint8_t* kv_stage; // [batch][kv_heads][columns][272]
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const std::int32_t* block_tables;
    const std::int32_t* table_rows;
    std::uint8_t* k_pages;
    std::uint8_t* v_pages;
    std::uint8_t* k_scales;
    std::uint8_t* v_scales;
    std::int64_t k_token_stride;
    std::int64_t k_head_stride;
    std::int64_t k_page_stride;
    std::int64_t v_token_stride;
    std::int64_t v_head_stride;
    std::int64_t v_page_stride;
    std::int64_t ks_token_stride;
    std::int64_t ks_head_stride;
    std::int64_t ks_page_stride;
    std::int64_t vs_token_stride;
    std::int64_t vs_head_stride;
    std::int64_t vs_page_stride;
    int kv_heads;
    int columns;
    int logical_pages;
};

__global__ void commit_kv_rk4v4_kernel(const __grid_constant__ CommitKvRk4KernelArgs a) {
    const int k = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int count = a.counts[b];
    if (k >= count) { return; }
    const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
    if (col < 0 || col >= a.columns) { return; }
    const int pos = a.base_positions[b] + k;
    const int lp = pos >> 6;
    if (lp < 0 || lp >= a.logical_pages) { return; }
    const int table_row = a.table_rows[b];
    const int page =
        a.block_tables[static_cast<std::int64_t>(table_row) * a.logical_pages + lp];
    if (page < 0) { return; }
    const int off = pos & 63;
    const std::uint8_t* st =
        a.kv_stage +
        ((static_cast<std::int64_t>(b) * a.kv_heads + h) * a.columns + col) *
            kQsaTree16Rk4v4CellBytes;
    std::uint8_t* kd = a.k_pages + static_cast<std::int64_t>(page) * a.k_page_stride +
                       static_cast<std::int64_t>(h) * a.k_head_stride +
                       static_cast<std::int64_t>(off) * a.k_token_stride;
    std::uint8_t* vd = a.v_pages + static_cast<std::int64_t>(page) * a.v_page_stride +
                       static_cast<std::int64_t>(h) * a.v_head_stride +
                       static_cast<std::int64_t>(off) * a.v_token_stride;
    std::uint8_t* ks = a.k_scales + static_cast<std::int64_t>(page) * a.ks_page_stride +
                       static_cast<std::int64_t>(h) * a.ks_head_stride +
                       static_cast<std::int64_t>(off) * a.ks_token_stride;
    std::uint8_t* vs = a.v_scales + static_cast<std::int64_t>(page) * a.vs_page_stride +
                       static_cast<std::int64_t>(h) * a.vs_head_stride +
                       static_cast<std::int64_t>(off) * a.vs_token_stride;
    for (int i = threadIdx.x; i < kQsaTree16Rk4v4KDataBytes; i += blockDim.x) {
        kd[i] = st[i];
        vd[i] = st[kQsaTree16Rk4v4VDataOffset + i];
    }
    if (threadIdx.x < kQsaTree16Rk4v4KScaleBytes) {
        ks[threadIdx.x] = st[kQsaTree16Rk4v4KScaleOffset + threadIdx.x];
        vs[threadIdx.x] = st[kQsaTree16Rk4v4VScaleOffset + threadIdx.x];
    }
}

struct CommitKvBf16KernelArgs {
    const std::uint16_t* k_columns[kTreeLanes];
    const std::uint16_t* v_columns[kTreeLanes];
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const std::int32_t* block_tables;
    const std::int32_t* table_rows;
    std::uint16_t* k_pages;
    std::uint16_t* v_pages;
    std::int64_t k_token_stride;
    std::int64_t k_head_stride;
    std::int64_t k_page_stride;
    std::int64_t v_token_stride;
    std::int64_t v_head_stride;
    std::int64_t v_page_stride;
    int kv_heads;
    int columns;
    int logical_pages;
};

__global__ void commit_kv_bf16_kernel(const __grid_constant__ CommitKvBf16KernelArgs a) {
    constexpr int D = 256;
    const int k = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int count = a.counts[b];
    if (k >= count) { return; }
    const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
    if (col < 0 || col >= a.columns) { return; }
    const int pos = a.base_positions[b] + k;
    const int lp = pos >> 6;
    if (lp < 0 || lp >= a.logical_pages) { return; }
    const int table_row = a.table_rows[b];
    const int page =
        a.block_tables[static_cast<std::int64_t>(table_row) * a.logical_pages + lp];
    if (page < 0) { return; }
    if (a.k_columns[b] == nullptr || a.v_columns[b] == nullptr) { return; }
    const int off = pos & 63;
    const std::int64_t src =
        static_cast<std::int64_t>(D) *
        (h + static_cast<std::int64_t>(a.kv_heads) * static_cast<std::int64_t>(col));
    auto* kd = reinterpret_cast<std::uint16_t*>(
        reinterpret_cast<std::uint8_t*>(a.k_pages) +
        static_cast<std::int64_t>(page) * a.k_page_stride +
        static_cast<std::int64_t>(h) * a.k_head_stride +
        static_cast<std::int64_t>(off) * a.k_token_stride);
    auto* vd = reinterpret_cast<std::uint16_t*>(
        reinterpret_cast<std::uint8_t*>(a.v_pages) +
        static_cast<std::int64_t>(page) * a.v_page_stride +
        static_cast<std::int64_t>(h) * a.v_head_stride +
        static_cast<std::int64_t>(off) * a.v_token_stride);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        kd[d] = a.k_columns[b][src + d];
        vd[d] = a.v_columns[b][src + d];
    }
}

// ---------------------------------------------------------------------------------------------
// task-66: streamed QSA tree support.
//   (1) stream_prefix_copy: copy persistent prefix tokens from the stream authority (host-tier
//       window / non-tiered host pool / device-resident slots, stream block layout) into the QSA
//       shadow paged cache (BF16 K/FP16 V or rk4v4 int4 + G64 scales).
//   (2) stream_commit_kv: scatter accepted-path staged quantized K/V cells into the stream 4-token
//       block layout in host authority (and device-slot write-through).
//   (3) stream_index_commit + stream_coarse_fixup + tail commit: write the stream leaf index
//       plane (BF16/Q8/Q4/FP8), Q8 coarse superblock plane and persistent raw tail state.
// ---------------------------------------------------------------------------------------------
struct StreamPrefixKernelArgs {
    const std::uint8_t* stream_block_base;
    const std::int32_t* stream_slot_table;
    std::uint8_t* shadow_k;
    std::uint8_t* shadow_v;
    std::uint8_t* shadow_ks;
    std::uint8_t* shadow_vs;
    std::int64_t blocks_per_row;
    SparseGqaStreamLayout layout;
    int pages_per_row;
    int row_index;
    int table_row;
    int first_block;
    int base;
    int kv_heads;
};

template <bool Rk4v4>
__global__ void stream_prefix_copy_kernel(const __grid_constant__ StreamPrefixKernelArgs a) {
    const int g = a.first_block + blockIdx.x;
    const int h = blockIdx.y;
    const int within = blockIdx.z;
    const int pos = g * 4 + within;
    if (pos >= a.base) return;
    const std::int64_t global = static_cast<std::int64_t>(a.table_row) * a.blocks_per_row + g;
    std::int64_t slot = global;
    if (a.stream_slot_table != nullptr) {
        slot = a.stream_slot_table[global];
        if (slot < 0) return;
    }
    const std::uint8_t* block =
        a.stream_block_base + slot * static_cast<std::int64_t>(a.layout.block_bytes);
    const std::uint8_t* ksrc = block + a.layout.key_offset +
                               static_cast<std::int64_t>(h) * a.layout.key_head +
                               static_cast<std::int64_t>(within) * a.layout.key_row;
    const std::uint8_t* vsrc = block + a.layout.value_offset +
                               static_cast<std::int64_t>(h) * a.layout.value_head +
                               static_cast<std::int64_t>(within) * a.layout.value_row;
    const int page = a.row_index * a.pages_per_row + (pos >> 6);
    const int off = pos & 63;
    const std::int64_t cell =
        (static_cast<std::int64_t>(page) * a.kv_heads + h) * 64 + off;
    const int tid = threadIdx.x;
    if constexpr (Rk4v4) {
        const std::uint8_t* kssrc = block + a.layout.key_scale_offset +
                                    static_cast<std::int64_t>(h) * a.layout.key_scale_head +
                                    static_cast<std::int64_t>(within) * a.layout.key_scale_row;
        const std::uint8_t* vssrc = block + a.layout.value_scale_offset +
                                    static_cast<std::int64_t>(h) * a.layout.value_scale_head +
                                    static_cast<std::int64_t>(within) * a.layout.value_scale_row;
        std::uint8_t* kd = a.shadow_k + cell * 128;
        std::uint8_t* vd = a.shadow_v + cell * 128;
        std::uint8_t* ks = a.shadow_ks + cell * 8;
        std::uint8_t* vs = a.shadow_vs + cell * 8;
        if (tid < kQsaTree16Rk4v4KDataBytes) {
            kd[tid] = ksrc[tid];
            vd[tid] = vsrc[tid];
        }
        if (tid < kQsaTree16Rk4v4KScaleBytes) {
            ks[tid] = kssrc[tid];
            vs[tid] = vssrc[tid];
        }
    } else {
        std::uint8_t* kd = a.shadow_k + cell * 512;
        std::uint8_t* vd = a.shadow_v + cell * 512;
        for (int i = tid; i < 512; i += blockDim.x) {
            kd[i] = ksrc[i];
            vd[i] = vsrc[i];
        }
    }
}

struct StreamCommitKvKernelArgs {
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const std::int32_t* table_rows;
    std::int64_t blocks_per_row;
    std::uint8_t* host_blocks;
    const std::int32_t* host_slot_table;
    std::uint8_t* device_slots;
    const std::int32_t* device_slot_table;
    SparseGqaStreamLayout layout;
    const std::uint8_t* kv_stage;
    const std::uint16_t* k_columns[kTreeLanes];
    const std::uint16_t* v_columns[kTreeLanes];
    int kv_heads;
    int columns;
};

template <bool Rk4v4>
__global__ void stream_commit_kv_kernel(const __grid_constant__ StreamCommitKvKernelArgs a) {
    const int k = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int count = a.counts[b];
    if (k >= count) return;
    const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
    if (col < 0 || col >= a.columns) return;
    const int pos = a.base_positions[b] + k;
    const int within = pos & 3;
    const std::int64_t global =
        static_cast<std::int64_t>(a.table_rows[b]) * a.blocks_per_row + (pos >> 2);
    const std::uint8_t* cell = nullptr;
    std::int64_t src_row = 0;
    if constexpr (Rk4v4) {
        cell = a.kv_stage +
               ((static_cast<std::int64_t>(b) * a.kv_heads + h) * a.columns + col) *
                   kQsaTree16Rk4v4CellBytes;
    } else {
        src_row = static_cast<std::int64_t>(h + a.kv_heads * col) * 256;
    }
    const auto write_dest = [&](std::uint8_t* dest) {
        std::uint8_t* kd = dest + a.layout.key_offset +
                           static_cast<std::int64_t>(h) * a.layout.key_head +
                           static_cast<std::int64_t>(within) * a.layout.key_row;
        std::uint8_t* vd = dest + a.layout.value_offset +
                           static_cast<std::int64_t>(h) * a.layout.value_head +
                           static_cast<std::int64_t>(within) * a.layout.value_row;
        if constexpr (Rk4v4) {
            std::uint8_t* ksd = dest + a.layout.key_scale_offset +
                                static_cast<std::int64_t>(h) * a.layout.key_scale_head +
                                static_cast<std::int64_t>(within) * a.layout.key_scale_row;
            std::uint8_t* vsd = dest + a.layout.value_scale_offset +
                                static_cast<std::int64_t>(h) * a.layout.value_scale_head +
                                static_cast<std::int64_t>(within) * a.layout.value_scale_row;
            for (int i = threadIdx.x; i < kQsaTree16Rk4v4KDataBytes; i += blockDim.x) {
                kd[i] = cell[i];
                vd[i] = cell[kQsaTree16Rk4v4VDataOffset + i];
            }
            if (threadIdx.x < kQsaTree16Rk4v4KScaleBytes) {
                ksd[threadIdx.x] = cell[kQsaTree16Rk4v4KScaleOffset + threadIdx.x];
                vsd[threadIdx.x] = cell[kQsaTree16Rk4v4VScaleOffset + threadIdx.x];
            }
        } else {
            const std::uint16_t* krow = a.k_columns[b];
            const std::uint16_t* vrow = a.v_columns[b];
            auto* kd16 = reinterpret_cast<std::uint16_t*>(kd);
            auto* vd16 = reinterpret_cast<std::uint16_t*>(vd);
            for (int d = threadIdx.x; d < 256; d += blockDim.x) {
                kd16[d] = krow[src_row + d];
                vd16[d] = vrow[src_row + d];
            }
        }
    };
    if (a.host_blocks != nullptr) {
        std::int64_t slot = global;
        if (a.host_slot_table != nullptr) slot = a.host_slot_table[global];
        if (slot >= 0)
            write_dest(a.host_blocks + slot * static_cast<std::int64_t>(a.layout.block_bytes));
    }
    if (a.device_slots != nullptr && a.device_slot_table != nullptr) {
        const std::int64_t slot = a.device_slot_table[global];
        if (slot >= 0)
            write_dest(a.device_slots + slot * static_cast<std::int64_t>(a.layout.block_bytes));
    }
}

struct StreamIndexKernelArgs {
    const __nv_bfloat16* raw_records;
    const std::int32_t* rope_records;
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const std::int32_t* table_rows;
    std::int64_t blocks_per_row;
    int index_max_concurrency;
    int index_active_lanes;
    std::uint8_t* index_keys;
    float* index_scales;
    std::uint8_t index_bits;
    std::uint8_t* coarse_keys;
    float* coarse_scales;
    const __nv_bfloat16* tail_raw;
    std::int64_t tail_raw_column;
    std::int64_t tail_raw_outer;
    const std::int32_t* tail_rope;
    std::int64_t tail_rope_column;
    const std::int32_t* source_slots;
    const __nv_bfloat16* wik;
    float epsilon;
    double frequency[32];
    bool unit_offset;
    int columns;
};

template <bool BoundedPhase>
__global__ void stream_index_commit_kernel(const __grid_constant__ StreamIndexKernelArgs a) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const int count = a.counts[b];
    if (count < 1) return;
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int slot = a.source_slots[b];
    const int table_row = a.table_rows[b];
    const std::int64_t raw_batch = static_cast<std::int64_t>(a.columns) * 128;
    for (int g = base / 4;; ++g) {
        const int p = 4 * g + 3;
        if (p >= frontier) break;
        const int first = 4 * g;
        if (first < 0) break;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool ok = true;
        for (int j = 0; j < 4; ++j) {
            const int token = first + j;
            const __nv_bfloat16* raw = nullptr;
            if (token < base) {
                const int idx = token - (base - base % 4);
                if (idx < 0 || idx >= 3) {
                    ok = false;
                    break;
                }
                raw = a.tail_raw + idx * a.tail_raw_column + slot * a.tail_raw_outer;
            } else {
                const int kk = token - base;
                if (kk < 0 || kk >= a.columns) {
                    ok = false;
                    break;
                }
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + kk];
                if (col < 0 || col >= a.columns) {
                    ok = false;
                    break;
                }
                raw = a.raw_records + static_cast<std::int64_t>(col) * 128 +
                      static_cast<std::int64_t>(b) * raw_batch;
            }
            for (int c = 0; c < 4; ++c)
                pooled[c] += 0.25F * __bfloat162float(raw[lane + 32 * c]);
        }
        if (!ok) continue;
        for (int c = 0; c < 4; ++c)
            pooled[c] = __bfloat162float(__float2bfloat16_rn(pooled[c]));
        const int axis = lane % 3;
        std::int32_t rho = 0;
        if (first < base) {
            rho = a.tail_rope[axis + slot * a.tail_rope_column];
        } else {
            const int kk = first - base;
            if (kk < 0 || kk >= a.columns) continue;
            const int col = a.path[static_cast<std::int64_t>(b) * a.columns + kk];
            if (col < 0 || col >= a.columns) continue;
            rho = a.rope_records[axis + static_cast<std::int64_t>(col) * 3 +
                                 static_cast<std::int64_t>(b) * a.columns * 3];
        }
        const float2 sc = prepare_sincos<BoundedPhase>(a.frequency[lane], rho);
        norm_rotate<128>(pooled, a.wik, a.epsilon, sc, lane, a.unit_offset);
        const std::int64_t block = qsa_index_block_id(
            table_row, g, a.blocks_per_row, a.index_max_concurrency, a.index_active_lanes);
        if (a.index_bits == 0) {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.index_keys) + block * 128;
            for (int c = 0; c < 4; ++c)
                out[lane + 32 * c] = __float2bfloat16_rn(pooled[c]);
        } else if (a.index_bits == 4) {
            float amax[4];
            for (int c = 0; c < 4; ++c) amax[c] = fabsf(pooled[c]);
            for (int off = 16; off > 0; off >>= 1) {
                for (int c = 0; c < 4; ++c)
                    amax[c] = fmaxf(amax[c], __shfl_xor_sync(0xffffffffu, amax[c], off));
            }
            std::uint8_t* q4 = a.index_keys + block * 64;
            for (int c = 0; c < 4; ++c) {
                const float scale = amax[c] > 0.0F ? amax[c] / 7.0F : 0.0F;
                const float inv = amax[c] > 0.0F ? 7.0F / amax[c] : 0.0F;
                const int q = max(-7, min(7, __float2int_rn(pooled[c] * inv)));
                const int other = __shfl_xor_sync(0xffffffffu, q, 1);
                if ((lane & 1) == 0) {
                    q4[(lane >> 1) + 16 * c] =
                        static_cast<std::uint8_t>((q & 0xF) | ((other & 0xF) << 4));
                }
                if (lane == 0) a.index_scales[block * 4 + c] = scale;
            }
        } else if (a.index_bits == 1) {
            std::uint8_t* q8 = a.index_keys + block * 128;
            for (int c = 0; c < 4; ++c)
                q8[lane + 32 * c] = common::fp8_quant_code(pooled[c], 1.0F);
            if (lane == 0) a.index_scales[block] = 1.0F;
        } else {
            float amax = 0.0F;
            for (int c = 0; c < 4; ++c) amax = fmaxf(amax, fabsf(pooled[c]));
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float scale = amax > 0.0F ? amax / 127.0F : 0.0F;
            const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
            auto* q8 = reinterpret_cast<std::int8_t*>(a.index_keys) + block * 128;
            for (int c = 0; c < 4; ++c) {
                const int q = __float2int_rn(pooled[c] * inv);
                q8[lane + 32 * c] = static_cast<std::int8_t>(max(-127, min(127, q)));
            }
            if (lane == 0) a.index_scales[block] = scale;
            const int coarse_first = p - 15;
            if (a.coarse_keys != nullptr && a.coarse_scales != nullptr &&
                (block & 3) == 3 && coarse_first >= base) {
                float coarse_pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                bool coarse_ok = true;
                for (int j = 0; j < 16; ++j) {
                    const int kk = (coarse_first - base) + j;
                    if (kk < 0 || kk >= a.columns) {
                        coarse_ok = false;
                        break;
                    }
                    const int col = a.path[static_cast<std::int64_t>(b) * a.columns + kk];
                    if (col < 0 || col >= a.columns) {
                        coarse_ok = false;
                        break;
                    }
                    const auto* raw = a.raw_records + static_cast<std::int64_t>(col) * 128 +
                                      static_cast<std::int64_t>(b) * raw_batch;
                    for (int c = 0; c < 4; ++c)
                        coarse_pooled[c] += (1.0F / 16.0F) * __bfloat162float(raw[lane + 32 * c]);
                }
                if (!coarse_ok) continue;
                for (int c = 0; c < 4; ++c)
                    coarse_pooled[c] =
                        __bfloat162float(__float2bfloat16_rn(coarse_pooled[c]));
                const int first_kk = coarse_first - base;
                const int first_col =
                    a.path[static_cast<std::int64_t>(b) * a.columns + first_kk];
                const std::int32_t coarse_rho =
                    a.rope_records[axis + static_cast<std::int64_t>(first_col) * 3 +
                                   static_cast<std::int64_t>(b) * a.columns * 3];
                const float2 coarse_sc =
                    prepare_sincos<BoundedPhase>(a.frequency[lane], coarse_rho);
                norm_rotate<128>(coarse_pooled, a.wik, a.epsilon, coarse_sc, lane,
                                 a.unit_offset);
                float coarse_amax = 0.0F;
                for (int c = 0; c < 4; ++c)
                    coarse_amax = fmaxf(coarse_amax, fabsf(coarse_pooled[c]));
                for (int off = 16; off > 0; off >>= 1)
                    coarse_amax =
                        fmaxf(coarse_amax, __shfl_xor_sync(0xffffffffu, coarse_amax, off));
                const float coarse_scale =
                    coarse_amax > 0.0F ? coarse_amax / 127.0F : 0.0F;
                const float coarse_inv =
                    coarse_amax > 0.0F ? 127.0F / coarse_amax : 0.0F;
                auto* coarse = reinterpret_cast<std::int8_t*>(a.coarse_keys) +
                               (block >> 2) * 128;
                for (int c = 0; c < 4; ++c) {
                    const int q = __float2int_rn(coarse_pooled[c] * coarse_inv);
                    coarse[lane + 32 * c] =
                        static_cast<std::int8_t>(max(-127, min(127, q)));
                }
                if (lane == 0) a.coarse_scales[block >> 2] = coarse_scale;
            }
        }
    }
}

struct StreamCoarseFixupArgs {
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const std::int32_t* table_rows;
    std::int64_t blocks_per_row;
    int index_max_concurrency;
    int index_active_lanes;
    const std::int8_t* index_keys;
    const float* index_scales;
    std::int8_t* coarse_keys;
    float* coarse_scales;
};

__global__ void stream_coarse_fixup_kernel(const __grid_constant__ StreamCoarseFixupArgs a) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const int count = a.counts[b];
    if (count < 1) return;
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int table_row = a.table_rows[b];
    for (int g = base / 4;; ++g) {
        const int p = 4 * g + 3;
        if (p >= frontier) break;
        const std::int64_t block = qsa_index_block_id(
            table_row, g, a.blocks_per_row, a.index_max_concurrency, a.index_active_lanes);
        if ((block & 3) != 3) continue;
        if (p - 15 >= base) continue;
        const std::int64_t super = block >> 2;
        float mean[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
            const std::int64_t leaf = block - 3 + j;
            const std::int8_t* keys = a.index_keys + leaf * 128;
            const float scale = a.index_scales[leaf];
            for (int c = 0; c < 4; ++c)
                mean[c] += 0.25F * static_cast<float>(keys[lane + 32 * c]) * scale;
        }
        float amax = 0.0F;
        for (int c = 0; c < 4; ++c) amax = fmaxf(amax, fabsf(mean[c]));
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax > 0.0F ? amax / 127.0F : 0.0F;
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
        std::int8_t* coarse = a.coarse_keys + super * 128;
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(mean[c] * inv);
            coarse[lane + 32 * c] = static_cast<std::int8_t>(max(-127, min(127, q)));
        }
        if (lane == 0) a.coarse_scales[super] = scale;
    }
}

struct ColumnStrides {
    std::int64_t column = 0;
    std::int64_t outer = 0;
};

template <class T>
ColumnStrides column_strides(const Tensor& t) {
    return {t.nb[1] / static_cast<std::int64_t>(sizeof(T)),
            t.nb[2] / static_cast<std::int64_t>(sizeof(T))};
}

} // namespace

QsaTree16ScratchView qsa_tree16_acquire_scratch(int layers, int columns, int batch, int head_dim,
                                                int kv_heads, int logical_pages,
                                                int table_rows_cap, int pages_per_row,
                                                KvCacheStorage storage,
                                                std::string* error) {
    auto fail = [&](const char* why) {
        if (error != nullptr) *error = why;
        return QsaTree16ScratchView{};
    };
    if (layers < 1 || layers > kTreeLayers) return fail("layers out of range (1..256)");
    if (columns < 1 || columns > kTreeColumns) return fail("columns out of range (1..16)");
    if (batch < 1 || batch > kTreeLanes) return fail("batch out of range (1..8)");
    if (head_dim != 256) return fail("head_dim must be 256 for the QSA paged tree subset");
    if (kv_heads < 1 || kv_heads > 2) return fail("kv_heads out of range (1..2)");
    if (logical_pages < 1 || logical_pages > 4096)
        return fail("logical_pages out of range (1..4096)");
    if (table_rows_cap < 1 || table_rows_cap > 64)
        return fail("table_rows out of range (1..64)");
    if (pages_per_row < 1 || pages_per_row > 64)
        return fail("pages_per_row out of range (1..64)");
    const bool rk4v4 = storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    if (storage != KvCacheStorage::BFloat16 && !rk4v4)
        return fail("unsupported QSA tree scratch storage (BF16 or rk4v4 only)");

    // task-89 (Tree-16 verify rectangle trim): the layout math lives in qsa_tree16.h so the host
    // tests can pin it. The holder reserves the capacity of the maximum width
    // (columns == kQsaTree16MaxColumns) for the held storage/head geometry, because the trim path
    // varies the active verify width W = columns in [1, 16] per round and must not
    // cudaFree/cudaMalloc (cudaFree synchronizes) when only W changes: a new geometry whose total
    // fits the held allocation only recomputes the view offsets and updates holder.view (including
    // holder.view.columns = W, which qsa_tree16_stream_info() and the stream commit kernels read).
    QsaTree16ScratchLayout layout{};
    if (!qsa_tree16_scratch_layout(layers, columns, batch, head_dim, kv_heads, logical_pages,
                                   table_rows_cap, pages_per_row, storage, layout)) {
        return fail("invalid QSA tree scratch geometry");
    }
    QsaTree16ScratchLayout capacity_layout{};
    if (!qsa_tree16_scratch_layout(layers, kQsaTree16MaxColumns, batch, head_dim, kv_heads,
                                   logical_pages, table_rows_cap, pages_per_row, storage,
                                   capacity_layout)) {
        return fail("invalid QSA tree scratch capacity geometry");
    }
    if (layout.total_bytes > capacity_layout.total_bytes) {
        return fail("QSA tree scratch layout exceeds its maximum-column capacity");
    }

    auto& holder = tree_scratch_holder();
    std::lock_guard<std::mutex> lock(holder.mutex);
    // Reuse the held allocation when the storage/head geometry is compatible and the held bytes
    // cover the maximum width of the new geometry. Geometry changes beyond `columns` (layers,
    // batch, pages, table/row caps) are safe to reuse too: every offset is recomputed from the
    // base below and the view is fully overwritten; only a different storage, head_dim or
    // kv_heads (or a capacity growth) reallocates. TreeLayerMeta holds host pointers, so the
    // recorded layer metadata stays valid across a reuse (it is only cleared on realloc, as
    // before).
    const bool compatible = holder.allocation != nullptr &&
                            holder.view.head_dim == head_dim &&
                            holder.view.kv_heads == kv_heads &&
                            holder.view.storage == storage;
    if (!compatible || holder.allocation_bytes < capacity_layout.total_bytes) {
        if (holder.allocation != nullptr) {
            (void)cudaFree(holder.allocation);
            holder.allocation = nullptr;
            holder.allocation_bytes = 0;
        }
        void* allocation = nullptr;
        const cudaError_t status = cudaMalloc(&allocation, capacity_layout.total_bytes);
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return fail("cudaMalloc for the QSA tree scratch failed");
        }
        holder.allocation = allocation;
        holder.allocation_bytes = capacity_layout.total_bytes;
        for (auto& meta : holder.meta) meta = TreeLayerMeta{};
    }
    auto* base = static_cast<std::uint8_t*>(holder.allocation);
    QsaTree16ScratchView view{};
    view.k_pages = base + layout.k_pages;
    view.v_pages = base + layout.v_pages;
    view.k_scales = rk4v4 ? base + layout.k_scales : nullptr;
    view.v_scales = rk4v4 ? base + layout.v_scales : nullptr;
    view.index_keys = base + layout.index_keys;
    view.block_tables = reinterpret_cast<std::int32_t*>(base + layout.block_tables);
    view.stage_positions = reinterpret_cast<std::int32_t*>(base + layout.stage_positions);
    view.offsets_zero = reinterpret_cast<std::int32_t*>(base + layout.offsets_zero);
    view.base_positions = reinterpret_cast<std::int32_t*>(base + layout.base_positions);
    view.raw_records = base + layout.raw_records;
    view.rope_records = base + layout.rope_records;
    view.kv_stage = rk4v4 ? base + layout.kv_stage : nullptr;
    view.kv_stage_layer_bytes = layout.kv_stage_layer_bytes;
    view.raw_layer_bytes = layout.raw_layer_bytes;
    view.rope_layer_bytes = layout.rope_layer_bytes;
    view.pages = layout.pages;
    view.pages_per_row = pages_per_row;
    view.logical_pages = logical_pages;
    view.table_rows_cap = table_rows_cap;
    view.layers = layers;
    view.columns = columns;
    view.batch = batch;
    view.head_dim = head_dim;
    view.kv_heads = kv_heads;
    view.storage = storage;
    holder.view = view;
    return view;
}

bool qsa_tree16_record_layer_meta(int layer, const void* index_key_norm, float rms_epsilon,
                                  float rope_theta, bool norm_unit_offset) noexcept {
    if (layer < 0 || layer >= kTreeLayers || index_key_norm == nullptr) return false;
    auto& holder = tree_scratch_holder();
    std::lock_guard<std::mutex> lock(holder.mutex);
    holder.meta[layer].index_key_norm = index_key_norm;
    holder.meta[layer].rms_epsilon = rms_epsilon;
    holder.meta[layer].rope_theta = rope_theta;
    holder.meta[layer].norm_unit_offset = norm_unit_offset;
    return true;
}

void qsa_tree16_gather_kv_columns(const QsaTree16GatherArgs& args, cudaStream_t stream) {
    if (args.k_pages == nullptr || args.v_pages == nullptr || args.columns < 1 ||
        args.columns > kTreeColumns || args.batch < 1 || args.batch > kTreeLanes ||
        args.head_dim != 256 || args.kv_heads < 1 || args.kv_heads > 2 ||
        args.pages_per_row < 1) {
        throw std::invalid_argument("qsa_tree16_gather_kv_columns: invalid geometry");
    }
    if (args.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64) {
        if (args.k_scales == nullptr || args.v_scales == nullptr)
            throw std::invalid_argument("qsa_tree16_gather_kv_columns: missing rk4v4 scales");
        GatherRk4KernelArgs kernel{};
        kernel.k_data = static_cast<const std::uint8_t*>(args.k_pages);
        kernel.v_data = static_cast<const std::uint8_t*>(args.v_pages);
        kernel.k_scale = static_cast<const std::uint16_t*>(args.k_scales);
        kernel.v_scale = static_cast<const std::uint16_t*>(args.v_scales);
        for (int b = 0; b < args.batch; ++b) {
            if (args.k_out[b] == nullptr || args.v_out[b] == nullptr)
                throw std::invalid_argument("qsa_tree16_gather_kv_columns: null column scratch");
            if (args.base[b] < 0)
                throw std::invalid_argument("qsa_tree16_gather_kv_columns: negative base position");
            kernel.k_out[b] = static_cast<__nv_bfloat16*>(args.k_out[b]);
            kernel.v_out[b] = static_cast<__half*>(args.v_out[b]);
            kernel.base[b] = args.base[b];
            kernel.first_page[b] = args.first_page[b];
        }
        kernel.pages_per_row = args.pages_per_row;
        kernel.columns = args.columns;
        kernel.kv_heads = args.kv_heads;
        kernel.kv_stage = static_cast<std::uint8_t*>(args.kv_stage);
        gather_kv_columns_rk4v4_kernel<<<dim3(args.columns, args.batch, args.kv_heads), 256, 0,
                                         stream>>>(kernel);
        check_cuda(cudaGetLastError(), "rk4v4 gather_kv_columns launch failed");
        return;
    }
    if (args.storage != KvCacheStorage::BFloat16)
        throw std::invalid_argument("qsa_tree16_gather_kv_columns: unsupported storage");
    GatherKernelArgs kernel{};
    kernel.k_pages = static_cast<const std::uint16_t*>(args.k_pages);
    kernel.v_pages = static_cast<const std::uint16_t*>(args.v_pages);
    for (int b = 0; b < args.batch; ++b) {
        if (args.k_out[b] == nullptr || args.v_out[b] == nullptr)
            throw std::invalid_argument("qsa_tree16_gather_kv_columns: null column scratch");
        if (args.base[b] < 0)
            throw std::invalid_argument("qsa_tree16_gather_kv_columns: negative base position");
        kernel.k_out[b] = static_cast<std::uint16_t*>(args.k_out[b]);
        kernel.v_out[b] = static_cast<std::uint16_t*>(args.v_out[b]);
        kernel.base[b] = args.base[b];
        kernel.first_page[b] = args.first_page[b];
    }
    kernel.pages_per_row = args.pages_per_row;
    kernel.columns = args.columns;
    kernel.head_dim = args.head_dim;
    kernel.kv_heads = args.kv_heads;
    gather_kv_columns_kernel<<<dim3(args.columns, args.batch, args.kv_heads), 256, 0, stream>>>(
        kernel);
    check_cuda(cudaGetLastError(), "gather_kv_columns launch failed");
}

bool qsa_tree16_commit_index_tail(const QsaTree16CommitIndexTailArgs& args, cudaStream_t stream) {
    // Snapshot the scratch state and per-layer metadata under the holder lock.
    QsaTree16ScratchView scratch{};
    TreeLayerMeta meta{};
    {
        auto& holder = tree_scratch_holder();
        std::lock_guard<std::mutex> lock(holder.mutex);
        scratch = holder.view;
        if (scratch.raw_records == nullptr || args.layer < 0 || args.layer >= scratch.layers)
            return false;
        meta = holder.meta[args.layer];
        if (meta.index_key_norm == nullptr) return false;
    }
    const int columns = scratch.columns;
    const int batch = scratch.batch;
    if (args.path == nullptr || args.licensed_counts == nullptr || args.table_rows == nullptr ||
        args.index.keys.data == nullptr || args.index.block_tables.data == nullptr ||
        args.before.raw_keys.data == nullptr || args.after.raw_keys.data == nullptr ||
        args.before.first_rope.data == nullptr || args.after.first_rope.data == nullptr ||
        args.before.slots.data == nullptr || args.after.slots.data == nullptr || columns < 1 ||
        batch < 1) {
        return false;
    }
    const auto* raw_layer = reinterpret_cast<const __nv_bfloat16*>(
        scratch.raw_records + static_cast<std::int64_t>(args.layer) * scratch.raw_layer_bytes);
    const auto* rope_layer = reinterpret_cast<const std::int32_t*>(
        scratch.rope_records + static_cast<std::int64_t>(args.layer) * scratch.rope_layer_bytes);
    const auto before_raw = column_strides<__nv_bfloat16>(args.before.raw_keys);
    const auto after_raw = column_strides<__nv_bfloat16>(args.after.raw_keys);
    const auto before_rope = column_strides<std::int32_t>(args.before.first_rope);
    const auto after_rope = column_strides<std::int32_t>(args.after.first_rope);
    const std::int64_t key_slot_stride = args.index.keys.nb[1] / 2;
    const std::int64_t key_page_stride = args.index.keys.nb[3] / 2;
    const int logical_pages = args.index.block_tables.ne[0];
    if (logical_pages < 1 || key_slot_stride <= 0 || key_page_stride <= 0) return false;

    double frequency[32]{};
    for (int i = 0; i < 32; ++i)
        frequency[i] = std::pow(static_cast<double>(meta.rope_theta), -double(i) / 32.0);

    IndexCommitKernelArgs index{};
    index.raw_records = raw_layer;
    index.rope_records = rope_layer;
    index.path = args.path;
    index.counts = args.licensed_counts;
    index.base_positions = scratch.base_positions;
    index.block_tables = static_cast<const std::int32_t*>(args.index.block_tables.data);
    index.logical_pages = logical_pages;
    index.table_rows = args.table_rows;
    index.index_keys = static_cast<__nv_bfloat16*>(args.index.keys.data);
    index.key_slot_stride = key_slot_stride;
    index.key_page_stride = key_page_stride;
    index.tail_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    index.tail_raw_column = before_raw.column;
    index.tail_raw_outer = before_raw.outer;
    index.tail_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    index.tail_rope_column = before_rope.column;
    index.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    index.wik = static_cast<const __nv_bfloat16*>(meta.index_key_norm);
    index.epsilon = meta.rms_epsilon;
    for (int i = 0; i < 32; ++i) index.frequency[i] = frequency[i];
    index.unit_offset = meta.norm_unit_offset;
    index.columns = columns;

    TailCommitKernelArgs tail{};
    tail.raw_records = raw_layer;
    tail.rope_records = rope_layer;
    tail.path = args.path;
    tail.counts = args.licensed_counts;
    tail.base_positions = scratch.base_positions;
    tail.before_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    tail.before_raw_column = before_raw.column;
    tail.before_raw_outer = before_raw.outer;
    tail.after_raw = static_cast<__nv_bfloat16*>(args.after.raw_keys.data);
    tail.after_raw_column = after_raw.column;
    tail.after_raw_outer = after_raw.outer;
    tail.before_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    tail.before_rope_column = before_rope.column;
    tail.after_rope = static_cast<std::int32_t*>(args.after.first_rope.data);
    tail.after_rope_column = after_rope.column;
    tail.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    tail.destination_slots = static_cast<const std::int32_t*>(args.after.slots.data);
    tail.columns = columns;

    if (meta.rope_theta >= 1.0f) {
        index_commit_kernel<true><<<batch, 32, 0, stream>>>(index);
    } else {
        index_commit_kernel<false><<<batch, 32, 0, stream>>>(index);
    }
    check_cuda(cudaGetLastError(), "index commit launch failed");
    tail_commit_kernel<<<batch, 128, 0, stream>>>(tail);
    check_cuda(cudaGetLastError(), "tail commit launch failed");
    static int commit_log_count = 0;
    if (commit_log_count < 256) {
        ++commit_log_count;
        std::fprintf(stderr, "[qsa-tree16] commit layer=%d columns=%d batch=%d index_tail=1\n",
                     args.layer, columns, batch);
        std::fflush(stderr);
    }
    return true;
}

void qsa_tree16_attention_masked_rk4v4(const QsaTree16Rk4v4AttentionArgs& args,
                                       cudaStream_t stream) {
    if (args.columns < 1 || args.columns > kTreeColumns || args.kv_heads < 1 ||
        args.kv_heads > 2 || args.query_heads < 1 || args.query_heads % args.kv_heads != 0 ||
        args.logical_pages < 1) {
        throw std::invalid_argument("qsa_tree16_attention_masked_rk4v4: invalid geometry");
    }
    if (args.query == nullptr || args.k_columns == nullptr || args.v_columns == nullptr ||
        args.cache_positions == nullptr || args.visible == nullptr || args.valid_nodes == nullptr ||
        args.k_pages == nullptr || args.v_pages == nullptr || args.k_scale_pages == nullptr ||
        args.v_scale_pages == nullptr || args.block_tables == nullptr || args.table_row == nullptr ||
        args.out == nullptr) {
        throw std::invalid_argument("qsa_tree16_attention_masked_rk4v4: null argument");
    }
    if (args.k_token_stride < 0 || args.k_head_stride < 0 || args.k_page_stride < 0 ||
        args.v_token_stride < 0 || args.v_head_stride < 0 || args.v_page_stride < 0 ||
        args.ks_token_stride < 0 || args.ks_head_stride < 0 || args.ks_page_stride < 0 ||
        args.vs_token_stride < 0 || args.vs_head_stride < 0 || args.vs_page_stride < 0) {
        throw std::invalid_argument("qsa_tree16_attention_masked_rk4v4: invalid strides");
    }
    Rk4v4AttnKernelArgs a{};
    a.query = static_cast<const __nv_bfloat16*>(args.query);
    a.k_columns = static_cast<const __nv_bfloat16*>(args.k_columns);
    a.v_columns = static_cast<const __half*>(args.v_columns);
    a.cache_positions = args.cache_positions;
    a.visible = args.visible;
    a.valid_nodes = args.valid_nodes;
    a.k_pages = static_cast<const std::uint8_t*>(args.k_pages);
    a.v_pages = static_cast<const std::uint8_t*>(args.v_pages);
    a.k_scale_pages = static_cast<const std::uint8_t*>(args.k_scale_pages);
    a.v_scale_pages = static_cast<const std::uint8_t*>(args.v_scale_pages);
    a.k_token_stride = args.k_token_stride;
    a.k_head_stride = args.k_head_stride;
    a.k_page_stride = args.k_page_stride;
    a.v_token_stride = args.v_token_stride;
    a.v_head_stride = args.v_head_stride;
    a.v_page_stride = args.v_page_stride;
    a.ks_token_stride = args.ks_token_stride;
    a.ks_head_stride = args.ks_head_stride;
    a.ks_page_stride = args.ks_page_stride;
    a.vs_token_stride = args.vs_token_stride;
    a.vs_head_stride = args.vs_head_stride;
    a.vs_page_stride = args.vs_page_stride;
    a.block_tables = args.block_tables;
    a.table_row = args.table_row;
    a.kv_heads = args.kv_heads;
    a.query_heads = args.query_heads;
    a.columns = args.columns;
    a.logical_pages = args.logical_pages;
    a.scale = args.scale;
    a.out = static_cast<__nv_bfloat16*>(args.out);
    rk4v4_tree_attention_kernel<<<dim3(args.columns, 1, args.query_heads), 256, 0, stream>>>(a);
    check_cuda(cudaGetLastError(), "rk4v4 tree attention launch failed");
}

bool qsa_tree16_commit_kv(const QsaTree16CommitKvArgs& args, cudaStream_t stream) {
    QsaTree16ScratchView scratch{};
    {
        auto& holder = tree_scratch_holder();
        std::lock_guard<std::mutex> lock(holder.mutex);
        scratch = holder.view;
    }
    if (scratch.k_pages == nullptr || args.layer < 0 || args.layer >= scratch.layers) return false;
    const int columns = scratch.columns;
    const int batch = scratch.batch;
    const int kv_heads = scratch.kv_heads;
    if (columns < 1 || batch < 1 || kv_heads < 1 || args.path == nullptr ||
        args.licensed_counts == nullptr || args.table_rows == nullptr ||
        args.cache.k_pages.data == nullptr || args.cache.v_pages.data == nullptr ||
        args.cache.block_tables.data == nullptr ||
        args.cache.storage != scratch.storage || args.cache.head_dim != 256 ||
        args.cache.num_kv_heads != kv_heads || scratch.base_positions == nullptr) {
        return false;
    }
    const int logical_pages = args.cache.block_tables.ne[0];
    if (logical_pages < 1) return false;
    static int commit_log_count = 0;
    if (scratch.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64) {
        if (scratch.kv_stage == nullptr || args.cache.k_scale_pages.data == nullptr ||
            args.cache.v_scale_pages.data == nullptr) {
            return false;
        }
        CommitKvRk4KernelArgs a{};
        a.kv_stage = scratch.kv_stage +
                     static_cast<std::int64_t>(args.layer) * scratch.kv_stage_layer_bytes;
        a.path = args.path;
        a.counts = args.licensed_counts;
        a.base_positions = scratch.base_positions;
        a.block_tables = static_cast<const std::int32_t*>(args.cache.block_tables.data);
        a.table_rows = args.table_rows;
        a.k_pages = static_cast<std::uint8_t*>(args.cache.k_pages.data);
        a.v_pages = static_cast<std::uint8_t*>(args.cache.v_pages.data);
        a.k_scales = static_cast<std::uint8_t*>(args.cache.k_scale_pages.data);
        a.v_scales = static_cast<std::uint8_t*>(args.cache.v_scale_pages.data);
        a.k_token_stride = args.cache.k_pages.nb[1];
        a.k_head_stride = args.cache.k_pages.nb[2];
        a.k_page_stride = args.cache.k_pages.nb[3];
        a.v_token_stride = args.cache.v_pages.nb[1];
        a.v_head_stride = args.cache.v_pages.nb[2];
        a.v_page_stride = args.cache.v_pages.nb[3];
        a.ks_token_stride = args.cache.k_scale_pages.nb[1];
        a.ks_head_stride = args.cache.k_scale_pages.nb[2];
        a.ks_page_stride = args.cache.k_scale_pages.nb[3];
        a.vs_token_stride = args.cache.v_scale_pages.nb[1];
        a.vs_head_stride = args.cache.v_scale_pages.nb[2];
        a.vs_page_stride = args.cache.v_scale_pages.nb[3];
        a.kv_heads = kv_heads;
        a.columns = columns;
        a.logical_pages = logical_pages;
        commit_kv_rk4v4_kernel<<<dim3(columns, batch, kv_heads), 128, 0, stream>>>(a);
        check_cuda(cudaGetLastError(), "rk4v4 KV commit launch failed");
        if (commit_log_count < 256) {
            ++commit_log_count;
            std::fprintf(stderr,
                         "[qsa-tree16] commit_kv layer=%d storage=rk4v4 columns=%d batch=%d\n",
                         args.layer, columns, batch);
            std::fflush(stderr);
        }
        return true;
    }
    if (scratch.storage != KvCacheStorage::BFloat16) return false;
    if (args.kv_k_rows == nullptr || args.kv_v_rows == nullptr ||
        args.kv_layer_stride_bytes == 0) {
        return false;
    }
    CommitKvBf16KernelArgs a{};
    for (int b = 0; b < batch; ++b) {
        if (args.kv_k_rows[b] == nullptr || args.kv_v_rows[b] == nullptr) return false;
        a.k_columns[b] = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(args.kv_k_rows[b]) +
            static_cast<std::size_t>(args.layer) * args.kv_layer_stride_bytes);
        a.v_columns[b] = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(args.kv_v_rows[b]) +
            static_cast<std::size_t>(args.layer) * args.kv_layer_stride_bytes);
    }
    a.path = args.path;
    a.counts = args.licensed_counts;
    a.base_positions = scratch.base_positions;
    a.block_tables = static_cast<const std::int32_t*>(args.cache.block_tables.data);
    a.table_rows = args.table_rows;
    a.k_pages = static_cast<std::uint16_t*>(args.cache.k_pages.data);
    a.v_pages = static_cast<std::uint16_t*>(args.cache.v_pages.data);
    a.k_token_stride = args.cache.k_pages.nb[1];
    a.k_head_stride = args.cache.k_pages.nb[2];
    a.k_page_stride = args.cache.k_pages.nb[3];
    a.v_token_stride = args.cache.v_pages.nb[1];
    a.v_head_stride = args.cache.v_pages.nb[2];
    a.v_page_stride = args.cache.v_pages.nb[3];
    a.kv_heads = kv_heads;
    a.columns = columns;
    a.logical_pages = logical_pages;
    commit_kv_bf16_kernel<<<dim3(columns, batch, kv_heads), 256, 0, stream>>>(a);
    check_cuda(cudaGetLastError(), "BF16 KV commit launch failed");
    if (commit_log_count < 256) {
        ++commit_log_count;
        std::fprintf(stderr,
                     "[qsa-tree16] commit_kv layer=%d storage=bf16 columns=%d batch=%d\n",
                     args.layer, columns, batch);
        std::fflush(stderr);
    }
    return true;
}

void qsa_tree16_stream_copy_prefix(const QsaTree16StreamPrefixArgs& args, cudaStream_t stream) {
    const bool rk4v4 = args.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    if ((args.storage != KvCacheStorage::BFloat16 && !rk4v4) || args.k_pages == nullptr ||
        args.v_pages == nullptr || args.stream_block_base == nullptr || args.kv_heads < 1 ||
        args.kv_heads > 2 || args.pages_per_row < 1 || args.row_index < 0 || args.row_index > 7 ||
        args.table_row < 0 || args.first_block < 0 || args.block_count < 1 || args.base < 0 ||
        args.blocks_per_row <= 0) {
        throw std::invalid_argument("qsa_tree16_stream_copy_prefix: invalid arguments");
    }
    if (rk4v4 && (args.k_scales == nullptr || args.v_scales == nullptr))
        throw std::invalid_argument("qsa_tree16_stream_copy_prefix: missing rk4v4 shadow scales");
    const auto layout = sparse_gqa_stream_layout(args.storage, args.kv_heads);
    const std::int64_t data_bytes = rk4v4 ? 128 : 512;
    if (layout.key_row != data_bytes || layout.value_row != data_bytes ||
        layout.key_scale_row != (rk4v4 ? 8 : 0) ||
        layout.value_scale_row != (rk4v4 ? 8 : 0) || layout.block_bytes == 0) {
        throw std::invalid_argument("qsa_tree16_stream_copy_prefix: unexpected stream layout");
    }
    StreamPrefixKernelArgs a{};
    a.stream_block_base = static_cast<const std::uint8_t*>(args.stream_block_base);
    a.stream_slot_table = args.stream_slot_table;
    a.shadow_k = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(args.k_pages));
    a.shadow_v = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(args.v_pages));
    a.shadow_ks = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(args.k_scales));
    a.shadow_vs = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(args.v_scales));
    a.blocks_per_row = args.blocks_per_row;
    a.layout = layout;
    a.pages_per_row = args.pages_per_row;
    a.row_index = args.row_index;
    a.table_row = args.table_row;
    a.first_block = args.first_block;
    a.base = args.base;
    a.kv_heads = args.kv_heads;
    const dim3 grid(static_cast<unsigned>(args.block_count),
                    static_cast<unsigned>(args.kv_heads), 4u);
    if (rk4v4) {
        stream_prefix_copy_kernel<true><<<grid, 128, 0, stream>>>(a);
    } else {
        stream_prefix_copy_kernel<false><<<grid, 128, 0, stream>>>(a);
    }
    check_cuda(cudaGetLastError(), "stream prefix copy launch failed");
}

bool qsa_tree16_stream_commit_kv(const QsaTree16StreamCommitKvArgs& args, cudaStream_t stream) {
    QsaTree16ScratchView scratch{};
    {
        auto& holder = tree_scratch_holder();
        std::lock_guard<std::mutex> lock(holder.mutex);
        scratch = holder.view;
    }
    if (scratch.k_pages == nullptr || args.layer < 0 || args.layer >= scratch.layers) return false;
    const int columns = scratch.columns;
    const int batch = scratch.batch;
    const int kv_heads = scratch.kv_heads;
    if (columns < 1 || batch < 1 || kv_heads < 1 || args.storage != scratch.storage ||
        args.path == nullptr || args.licensed_counts == nullptr || args.table_rows == nullptr ||
        args.blocks_per_row <= 0 || scratch.base_positions == nullptr ||
        (args.host_blocks == nullptr &&
         (args.device_slots == nullptr || args.device_slot_table == nullptr))) {
        return false;
    }
    const bool rk4v4 = args.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    if (!rk4v4 && args.storage != KvCacheStorage::BFloat16) return false;
    const auto layout = sparse_gqa_stream_layout(args.storage, kv_heads);
    const std::int64_t data_bytes = rk4v4 ? 128 : 512;
    if (layout.key_row != data_bytes || layout.value_row != data_bytes ||
        layout.key_scale_row != (rk4v4 ? 8 : 0) ||
        layout.value_scale_row != (rk4v4 ? 8 : 0) || layout.block_bytes == 0) {
        return false;
    }
    StreamCommitKvKernelArgs a{};
    a.path = args.path;
    a.counts = args.licensed_counts;
    a.base_positions = scratch.base_positions;
    a.table_rows = args.table_rows;
    a.blocks_per_row = args.blocks_per_row;
    a.host_blocks = static_cast<std::uint8_t*>(args.host_blocks);
    a.host_slot_table = args.host_slot_table;
    a.device_slots = static_cast<std::uint8_t*>(args.device_slots);
    a.device_slot_table = args.device_slot_table;
    a.layout = layout;
    a.kv_heads = kv_heads;
    a.columns = columns;
    if (rk4v4) {
        if (scratch.kv_stage == nullptr) return false;
        a.kv_stage = scratch.kv_stage +
                     static_cast<std::int64_t>(args.layer) * scratch.kv_stage_layer_bytes;
    } else {
        if (args.kv_k_rows == nullptr || args.kv_v_rows == nullptr ||
            args.kv_layer_stride_bytes == 0) {
            return false;
        }
        for (int b = 0; b < batch; ++b) {
            if (args.kv_k_rows[b] == nullptr || args.kv_v_rows[b] == nullptr) return false;
            // Stream commit callers pass per-row pointer arrays already offset to this layer
            // (rows[b].kv_k/kv_v + layer*kv_layer_stride_bytes).
            a.k_columns[b] = reinterpret_cast<const std::uint16_t*>(
                static_cast<const std::uint8_t*>(args.kv_k_rows[b]));
            a.v_columns[b] = reinterpret_cast<const std::uint16_t*>(
                static_cast<const std::uint8_t*>(args.kv_v_rows[b]));
        }
    }
    const dim3 grid(static_cast<unsigned>(columns), static_cast<unsigned>(batch),
                    static_cast<unsigned>(kv_heads));
    if (rk4v4) {
        stream_commit_kv_kernel<true><<<grid, 128, 0, stream>>>(a);
    } else {
        stream_commit_kv_kernel<false><<<grid, 128, 0, stream>>>(a);
    }
    check_cuda(cudaGetLastError(), "stream KV commit launch failed");
    static int stream_kv_log_count = 0;
    if (stream_kv_log_count < 256) {
        ++stream_kv_log_count;
        std::fprintf(stderr,
                     "[qsa-tree16] stream_commit_kv layer=%d storage=%s columns=%d batch=%d\n",
                     args.layer, rk4v4 ? "rk4v4" : "bf16", columns, batch);
        std::fflush(stderr);
    }
    return true;
}

bool qsa_tree16_stream_commit_index_tail(const QsaTree16StreamIndexTailArgs& args,
                                         cudaStream_t stream) {
    QsaTree16ScratchView scratch{};
    TreeLayerMeta meta{};
    {
        auto& holder = tree_scratch_holder();
        std::lock_guard<std::mutex> lock(holder.mutex);
        scratch = holder.view;
        if (scratch.raw_records == nullptr || args.layer < 0 || args.layer >= scratch.layers)
            return false;
        meta = holder.meta[args.layer];
        if (meta.index_key_norm == nullptr) return false;
    }
    const int columns = scratch.columns;
    const int batch = scratch.batch;
    if (args.path == nullptr || args.licensed_counts == nullptr || args.table_rows == nullptr ||
        args.index_keys == nullptr || args.blocks_per_row <= 0 || scratch.base_positions == nullptr ||
        args.before.raw_keys.data == nullptr || args.after.raw_keys.data == nullptr ||
        args.before.first_rope.data == nullptr || args.after.first_rope.data == nullptr ||
        args.before.slots.data == nullptr || args.after.slots.data == nullptr || columns < 1 ||
        batch < 1) {
        return false;
    }
    if (args.index_key_bits != 0 && args.index_key_bits != 1 && args.index_key_bits != 4 &&
        args.index_key_bits != 8) {
        return false;
    }
    if (args.index_key_bits != 0 && args.index_key_scales == nullptr) return false;
    if (args.index_max_concurrency < 0 || args.index_active_lanes < 0 ||
        args.index_active_lanes > args.index_max_concurrency) {
        return false;
    }
    const bool coarse = args.coarse_keys != nullptr || args.coarse_scales != nullptr;
    if (coarse && (args.index_key_bits != 8 || args.coarse_keys == nullptr ||
                   args.coarse_scales == nullptr || args.index_key_scales == nullptr)) {
        return false;
    }
    const auto* raw_layer = reinterpret_cast<const __nv_bfloat16*>(
        scratch.raw_records + static_cast<std::int64_t>(args.layer) * scratch.raw_layer_bytes);
    const auto* rope_layer = reinterpret_cast<const std::int32_t*>(
        scratch.rope_records + static_cast<std::int64_t>(args.layer) * scratch.rope_layer_bytes);
    const auto before_raw = column_strides<__nv_bfloat16>(args.before.raw_keys);
    const auto after_raw = column_strides<__nv_bfloat16>(args.after.raw_keys);
    const auto before_rope = column_strides<std::int32_t>(args.before.first_rope);
    const auto after_rope = column_strides<std::int32_t>(args.after.first_rope);

    double frequency[32]{};
    for (int i = 0; i < 32; ++i)
        frequency[i] = std::pow(static_cast<double>(meta.rope_theta), -double(i) / 32.0);

    StreamIndexKernelArgs index{};
    index.raw_records = raw_layer;
    index.rope_records = rope_layer;
    index.path = args.path;
    index.counts = args.licensed_counts;
    index.base_positions = scratch.base_positions;
    index.table_rows = args.table_rows;
    index.blocks_per_row = args.blocks_per_row;
    index.index_max_concurrency = args.index_max_concurrency;
    index.index_active_lanes = args.index_active_lanes;
    index.index_keys = static_cast<std::uint8_t*>(args.index_keys);
    index.index_scales = args.index_key_scales;
    index.index_bits = args.index_key_bits;
    index.coarse_keys = static_cast<std::uint8_t*>(args.coarse_keys);
    index.coarse_scales = args.coarse_scales;
    index.tail_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    index.tail_raw_column = before_raw.column;
    index.tail_raw_outer = before_raw.outer;
    index.tail_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    index.tail_rope_column = before_rope.column;
    index.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    index.wik = static_cast<const __nv_bfloat16*>(meta.index_key_norm);
    index.epsilon = meta.rms_epsilon;
    for (int i = 0; i < 32; ++i) index.frequency[i] = frequency[i];
    index.unit_offset = meta.norm_unit_offset;
    index.columns = columns;
    if (meta.rope_theta >= 1.0f) {
        stream_index_commit_kernel<true><<<batch, 32, 0, stream>>>(index);
    } else {
        stream_index_commit_kernel<false><<<batch, 32, 0, stream>>>(index);
    }
    check_cuda(cudaGetLastError(), "stream index commit launch failed");
    if (coarse) {
        StreamCoarseFixupArgs fix{};
        fix.counts = args.licensed_counts;
        fix.base_positions = scratch.base_positions;
        fix.table_rows = args.table_rows;
        fix.blocks_per_row = args.blocks_per_row;
        fix.index_max_concurrency = args.index_max_concurrency;
        fix.index_active_lanes = args.index_active_lanes;
        fix.index_keys = static_cast<const std::int8_t*>(args.index_keys);
        fix.index_scales = args.index_key_scales;
        fix.coarse_keys = static_cast<std::int8_t*>(args.coarse_keys);
        fix.coarse_scales = args.coarse_scales;
        stream_coarse_fixup_kernel<<<batch, 32, 0, stream>>>(fix);
        check_cuda(cudaGetLastError(), "stream coarse fixup launch failed");
    }
    TailCommitKernelArgs tail{};
    tail.raw_records = raw_layer;
    tail.rope_records = rope_layer;
    tail.path = args.path;
    tail.counts = args.licensed_counts;
    tail.base_positions = scratch.base_positions;
    tail.before_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    tail.before_raw_column = before_raw.column;
    tail.before_raw_outer = before_raw.outer;
    tail.after_raw = static_cast<__nv_bfloat16*>(args.after.raw_keys.data);
    tail.after_raw_column = after_raw.column;
    tail.after_raw_outer = after_raw.outer;
    tail.before_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    tail.before_rope_column = before_rope.column;
    tail.after_rope = static_cast<std::int32_t*>(args.after.first_rope.data);
    tail.after_rope_column = after_rope.column;
    tail.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    tail.destination_slots = static_cast<const std::int32_t*>(args.after.slots.data);
    tail.columns = columns;
    tail_commit_kernel<<<batch, 128, 0, stream>>>(tail);
    check_cuda(cudaGetLastError(), "stream tail commit launch failed");
    static int stream_idx_log_count = 0;
    if (stream_idx_log_count < 256) {
        ++stream_idx_log_count;
        std::fprintf(stderr,
                     "[qsa-tree16] stream_commit_index_tail layer=%d bits=%d coarse=%d "
                     "columns=%d batch=%d\n",
                     args.layer, static_cast<int>(args.index_key_bits), coarse ? 1 : 0, columns,
                     batch);
        std::fflush(stderr);
    }
    return true;
}

QsaTree16StreamInfo qsa_tree16_stream_info() noexcept {
    QsaTree16StreamInfo out{};
    auto& holder = tree_scratch_holder();
    std::lock_guard<std::mutex> lock(holder.mutex);
    const auto& v = holder.view;
    if (v.base_positions == nullptr) return out;
    out.base_positions = v.base_positions;
    out.batch = v.batch;
    out.columns = v.columns;
    out.kv_heads = v.kv_heads;
    out.layers = v.layers;
    out.storage = v.storage;
    out.ready = true;
    return out;
}

} // namespace ninfer::ops::detail::qsa
