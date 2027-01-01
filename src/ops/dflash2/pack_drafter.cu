// See pack_drafter.h. The kernel layer is a verbatim vendored copy of Strata origin/main
// (engine/src/kernels/cuda/dflash2.cu, engine 0.1.79); this file is the host driver, ported from
// engine/src/core/dflash2.cpp but stripped to the paths this engine uses: one stream, no CUDA
// graphs, no ring log/rebuild, no deferred or async context, no layer splits, no target-head MMVQ
// (the head runs through our own linear_topk) and single-sequence only. Tree mode is the plan-only
// T16-B half: the calibrated selector runs under NINFER_DF2_TREE16_CAL and publishes its TreePlan16
// slots; the round's verified proposals remain the linear `select` chain until T16-C..F.
#include "ops/dflash2/pack_drafter.h"

#include "ops/dflash2/strata/kernels/dflash2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::dflash2 {
namespace {

namespace kernels = ::strata::kernels;

constexpr int kRows   = kernels::kDf2Rows;   // 8: the pack's trained block rows
constexpr int kDrafts = kRows - 1;           // 7: the pack's trained mask rows
// Our extended block (anchor + fifteen masks). The pack trained eight rows, but the causal own-key
// mask makes rows 0..7 independent of rows 8..15, so the wider block is a strict extension of the
// trained one (and a request of at most seven drafts still runs the eight-row path unchanged).
constexpr int kBlockRowsMax = 16;
constexpr int kRing   = 2064;                // ring slots per layer (window 2048 + slack)
constexpr int kMaxLayers = 8;

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("dflash2 pack: ") + what + ": " +
                                 cudaGetErrorString(e));
    }
}

int align_up(int value, int alignment) { return (value + alignment - 1) / alignment * alignment; }

// ---- our-side conversion kernels (layouts differ from the reference's because the engine owns the
// block embedding, the head and the proposal tensors) ----------------------------------------------

// BF16 [tap_width, n] (tap dim fastest) -> FP32 [n][tap_width].
__global__ void taps_to_f32_kernel(const __nv_bfloat16* src, float* dst, int tap_width, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    const int total = tap_width * n;
    if (i >= total) { return; }
    const int row = i / tap_width;
    const int d   = i - row * tap_width;
    dst[i] = __bfloat162float(src[d + static_cast<std::int64_t>(tap_width) * row]);
}

// BF16 [hidden, rows] (hidden dim fastest) -> FP32 [rows][hidden]. The block's embedding.
__global__ void embed_to_f32_kernel(const __nv_bfloat16* src, float* dst, int hidden, int rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    const int total = hidden * rows;
    if (i >= total) { return; }
    const int row = i / hidden;
    const int c   = i - row * hidden;
    dst[i] = __bfloat162float(src[c + static_cast<std::int64_t>(hidden) * row]);
}

// FP32 final-normed rows [rows][hidden] (row r is block row r+1) -> BF16 [hidden, rows] (hidden
// fastest), the head's input layout.
__global__ void normed_to_head_kernel(const float* src, __nv_bfloat16* dst, int hidden, int rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    const int total = hidden * rows;
    if (i >= total) { return; }
    const int row = i / hidden;
    const int c   = i - row * hidden;
    dst[c + static_cast<std::int64_t>(hidden) * row] = __float2bfloat16_rn(src[i]);
}

// The block's meta: positions[s .. s+rows-1] and the anchor token, read from our device tensors.
__global__ void block_meta_kernel(const std::int32_t* anchor_tok, const std::int32_t* block_pos0,
                                  std::int32_t* block_pos, std::int32_t* meta, int pos_offset,
                                  int rows) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    const std::int32_t anchor = *anchor_tok;
    const std::int32_t s      = *block_pos0 + pos_offset;
    for (int i = 0; i < rows; ++i) { block_pos[i] = s + i; }
    meta[16] = anchor;   // df2_select's prev0
    meta[17] = s;        // the attention's anchor position
}

// The block's input ids: anchor, then masks.
__global__ void block_ids_kernel(const std::int32_t* anchor_tok, std::int32_t mask_token,
                                 std::int32_t* ids, int rows) {
    if (threadIdx.x >= rows || blockIdx.x != 0) { return; }
    ids[threadIdx.x] = threadIdx.x == 0 ? *anchor_tok : mask_token;
}

// The 16-row block's second-half trick: the first eight block rows' keys (already k-normed and
// rotated by df2_norm_rope_qk) and their raw values are written into the K/V ring at their own
// positions, so the second half's ordinary windowed attention sees them as committed context keys
// (causal by position). Tags use the same epoch scheme the ring uses everywhere, so a slot is valid
// exactly as long as it holds its own position (later context appends overwrite these slots).
template <bool BF16>
__global__ void block_ring_write_kernel(const float* kblk, const float* vblk,
                                        const std::int32_t* pos, void* kring_v, void* vring_v,
                                        int slots, int rows, int heads, int64_t* tag,
                                        const int32_t* epoch_ptr) {
    const int row  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x);
    if (row >= rows || d >= kernels::kDf2Hd) { return; }
    const int p    = pos[row];
    const int slot = p % slots;
    const std::size_t off = (static_cast<std::size_t>(head) * slots + slot) * kernels::kDf2Hd + d;
    const std::size_t src = (static_cast<std::size_t>(row) * heads + head) * kernels::kDf2Hd + d;
    if constexpr (BF16) {
        static_cast<std::uint16_t*>(kring_v)[off] =
            __bfloat16_as_ushort(__float2bfloat16_rn(kblk[src]));
        static_cast<std::uint16_t*>(vring_v)[off] =
            __bfloat16_as_ushort(__float2bfloat16_rn(vblk[src]));
    } else {
        static_cast<float*>(kring_v)[off] = kblk[src];
        static_cast<float*>(vring_v)[off] = vblk[src];
    }
    if (d == 0) { tag[slot] = (static_cast<std::int64_t>(*epoch_ptr) << 32) | p; }
}

// Candidate-fastest [top_k, rows] -> row-fastest [rows][top_k] (the reference's selector layout).
__global__ void unary_rows_f32_kernel(const float* src, float* dst, int top_k, int rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= top_k * rows) { return; }
    const int r = i % top_k;
    const int row = i / top_k;
    dst[i] = src[r + static_cast<std::int64_t>(top_k) * row];
}

__global__ void unary_rows_i32_kernel(const std::int32_t* src, std::int32_t* dst, int top_k,
                                      int rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= top_k * rows) { return; }
    const int r = i % top_k;
    const int row = i / top_k;
    dst[i] = src[r + static_cast<std::int64_t>(top_k) * row];
}

// The reference's head/top-k shape for an A/B: BF16 logits [vocab][rows] (the engine's planar
// linear output) widened to the reference's row-major [rows][vocab] FP32. The linear order is the
// same (column-major per row), so this is a widening copy.
__global__ void head_logits_compact_kernel(const __nv_bfloat16* src, float* dst, int rows,
                                           int head_rows, int public_rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    const int total = rows * public_rows;
    if (i >= total) { return; }
    const int row = i / public_rows;
    const int v   = i - row * public_rows;
    dst[i] = __bfloat162float(src[static_cast<std::int64_t>(row) * head_rows + v]);
}

// The accept op's proposal distribution: one-hot at the picked candidate (greedy rows).
__global__ void proposal_q_kernel(const std::int32_t* unary_ids, const std::int32_t* drafts,
                                  float* proposal_q, int top_k, int rows) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= top_k * rows) { return; }
    const int r   = i % top_k;
    const int row = i / top_k;
    proposal_q[i] = unary_ids[i] == drafts[row] ? 1.0f : 0.0f;
}

// Structural filler columns past the block's real proposals: slot r holds token r, the proposal is
// one-hot at slot 0 and the draft token is 0.
__global__ void fill_columns_kernel(std::int32_t* candidates, float* proposal_q,
                                    std::int32_t* drafts, int first, int total, int top_k) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= top_k * total) { return; }
    const int r   = i % top_k;
    const int col = i / top_k;
    if (col < first) { return; }
    candidates[i]   = r;
    proposal_q[i]   = r == 0 ? 1.0f : 0.0f;
    if (r == 0) { drafts[col] = 0; }
}

struct Tensor {
    std::string name;
    std::string dtype;
    int rows  = 0;
    int cols  = 0;
    std::uint64_t off   = 0;
    std::uint64_t bytes = 0;
};

bool pack_graph_enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("NINFER_DFLASH2_PACK_GRAPH");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

} // namespace

struct PackDrafter::Impl {
    Geometry g;
    std::vector<Tensor> tensors;
    std::uint8_t* blob_ = nullptr;
    std::uint64_t blob_bytes_ = 0;
    int device_ = -1;
    bool q4_ = false;
    bool ring_bf16_ = false;
    // Reference knobs kept settable for A/B on the engine side; the pack's own defaults are the
    // reference's: causal block keys on the Qwen4 geometry, a bf16 ring when the card supports it,
    // block positions at the anchor's position.
    bool causal_ = true;
    int pos_offset_ = 0;

    int bound_ = 0;
    int epoch_[PackDrafter::kMaxSequences] = {};
    bool started_[PackDrafter::kMaxSequences] = {};
    int64_t next_pos_[PackDrafter::kMaxSequences] = {};

    // device buffers (the reference's alloc() set, minus the target-head ones)
    std::int32_t* meta_       = nullptr;   // 32
    std::int32_t* epoch_dev_base_ = nullptr;   // kMaxSequences cells
    std::int32_t* epoch_dev_  = nullptr;       // &epoch_dev_base_[bound_]
    std::int32_t* pos_        = nullptr;   // kBlockRowsMax: the block's positions
    // task-101 draft-only A/B: capture the kernels-only block forward once per (sequence, rows).
    // The inputs are copied to these stable buffers before the graph is launched.
    cudaGraphExec_t block_graph_[PackDrafter::kMaxSequences][PackDrafter::kBlockRowsMax + 1]{};
    std::int32_t* graph_anchor_ = nullptr;
    std::int32_t* graph_pos0_   = nullptr;
    __nv_bfloat16* graph_embed_ = nullptr;
    bool graph_recording_       = false;
    bool graph_failed_          = false;
    std::int8_t* xqp_         = nullptr;
    float* xdp_               = nullptr;
    std::int8_t* xqc_         = nullptr;
    float* xdc_               = nullptr;
    float* rt_ctx_            = nullptr;   // 2 * kRows * 128: context table, then the 8-row block table
    float* rt_blk_            = nullptr;   // kBlockRowsMax * 128: the 16-row block's table
    float* part_hi_           = nullptr;   // second attention half's partials
    std::int8_t* xqp_hi_      = nullptr;   // second half's quantized attention output
    float* xdp_hi_            = nullptr;
    double* rope_inv_         = nullptr;   // 64
    float* fcy_               = nullptr;
    float* h_                 = nullptr;
    float* xn_                = nullptr;
    float* xc_                = nullptr;
    float* dyn_               = nullptr;
    float* q_                 = nullptr;
    float* qn_                = nullptr;
    float* k_                 = nullptr;
    float* v_                 = nullptr;
    float* kblk_              = nullptr;
    float* ao_                = nullptr;
    float* o_                 = nullptr;
    float* gate_              = nullptr;
    float* up_                = nullptr;
    float* mlp_               = nullptr;
    float* part_              = nullptr;
    float* fn_                = nullptr;
    float* hsel_              = nullptr;
    float* taps_f32_          = nullptr;
    float* unary_rows_        = nullptr;
    std::int32_t* unary_tok_rows_ = nullptr;
    std::int32_t* out_tok_    = nullptr;
    float* out_prob_          = nullptr;
    float* pair_scratch_      = nullptr;
    std::uint32_t* topk_scratch_ = nullptr;   // the reference df2_topk's scratch words
    // Tree-16 plan (T16-B): selector lattice scratch + best-first node slots. Allocated in load()
    // unconditionally (14 KiB of lattice plus five 16-entry slot arrays); written only by
    // select_tree16(), which the engine calls only under NINFER_DF2_TREE16_CAL.
    float* tree_lattice_      = nullptr;   // 14 * 256 floats
    std::int32_t* tree_tok_   = nullptr;   // 16
    std::int32_t* tree_parent_ = nullptr;  // 16
    std::int32_t* tree_depth_ = nullptr;   // 16
    std::uint32_t* tree_anc_  = nullptr;   // 16
    float* tree_reach_        = nullptr;   // 16
    int tree_rows_            = 0;
    int tree_nodes_           = 0;
    // T16 task-90: persistent pinned host staging for read_tree16_plan(). The five slot arrays are
    // copied device->pinned with cudaMemcpyAsync and published by the single existing stream
    // synchronize; pageable stack destinations made each async copy block/stage in the driver
    // (WDDM) before the sync. Allocated lazily once per drafter; freed with cudaFreeHost.
    mutable Tree16HostPlan* tree_plan_host_ = nullptr;
    // Tree-16 verify frame (T16-C): one frame per engine lane, built from the plan by
    // build_tree16_verify_frame() right after select_tree16() for the bound sequence.
    std::int32_t* vf_ids_     = nullptr;   // kMaxSequences * 16
    std::int32_t* vf_pos_     = nullptr;   // kMaxSequences * 16
    std::int32_t* vf_rope_    = nullptr;   // kMaxSequences * 16
    std::uint32_t* vf_vis_    = nullptr;   // kMaxSequences * 16
    std::int32_t* vf_parent_  = nullptr;   // kMaxSequences * 16
    std::int32_t* vf_valid_   = nullptr;   // kMaxSequences
    // Tree verify VRAM scratch (T16 next increment): allocated only when ensure_tree16_scratch is
    // called by an active tree path; no host/SSD backing.
    std::uint8_t* tree16_scratch_ = nullptr;
    std::uint64_t tree16_scratch_bytes_ = 0;
    PackDrafter::Tree16ScratchView tree16_scratch_view_{};
    int vf_rows_[PackDrafter::kMaxSequences] = {};
    int vf_columns_[PackDrafter::kMaxSequences] = {};
    void* kring_all_[PackDrafter::kMaxSequences][kMaxLayers]  = {};
    void* vring_all_[PackDrafter::kMaxSequences][kMaxLayers]  = {};
    void* kring_[kMaxLayers]  = {};   // current sequence's rings (bound_)
    void* vring_[kMaxLayers]  = {};
    void* kring_c_[kMaxLayers] = {};   // context-update view of the same rings
    void* vring_c_[kMaxLayers] = {};
    std::size_t ring_bytes_ = 0;
    std::int64_t* tag_base_   = nullptr;  // kMaxSequences * kRing
    std::int64_t* tag_        = nullptr;  // bound sequence's tag array
    void* tmp_                = nullptr;   // upload scratch

    [[nodiscard]] const Tensor& find(const std::string& name) const {
        for (const Tensor& t : tensors) {
            if (t.name == name) { return t; }
        }
        throw std::runtime_error("dflash2 pack: tensor " + name + " is missing");
    }
    [[nodiscard]] const float* f32(const std::string& name) const {
        const Tensor& t = find(name);
        if (t.dtype != "f32") { throw std::runtime_error("dflash2 pack: " + name + " is not f32"); }
        return reinterpret_cast<const float*>(blob_ + t.off);
    }

    template <class T>
    void dev(T** p, std::size_t n) {
        if (cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)) != cudaSuccess) {
            throw std::runtime_error("dflash2 pack: the drafter's buffers do not fit in VRAM");
        }
    }

    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
              int ncols, cudaStream_t stream, const std::int8_t* xq, const float* xd,
              bool prefer_tc) {
        kernels::Df2Mat mats[3];
        int n = 0;
        int n_in = 0;
        auto o = outs.begin();
        for (const char* name : names) {
            const Tensor& t = find(name);
            mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, t.rows, t.dtype == "q4_0"};
            if (n == 0) { n_in = t.cols; }
            ++n;
        }
        kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, stream, prefer_tc);
    }

    // The same GEMM over one eight-column half of the activation/batch rectangle: `in_n` is the
    // reduction width, `x_begin` the first activation column (from xq/xd), `y_begin` the first
    // output column, `ncols` at most eight. Outputs are laid out per column ([ncols][n_out]).
    void gemm_half(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
                   int ncols, int x_begin, int y_begin, int in_n, cudaStream_t stream,
                   const std::int8_t* xq, const float* xd, bool prefer_tc) {
        kernels::Df2Mat mats[3];
        int n = 0;
        auto o = outs.begin();
        for (const char* name : names) {
            const Tensor& t = find(name);
            mats[n] = kernels::Df2Mat{blob_ + t.off,
                                      *o++ + static_cast<std::size_t>(y_begin) * t.rows,
                                      t.rows, t.dtype == "q4_0"};
            ++n;
        }
        kernels::df2_gemm(mats, n, xq + static_cast<std::size_t>(x_begin) * in_n,
                          xd + static_cast<std::size_t>(x_begin) * (in_n / 32), in_n, ncols,
                          stream, prefer_tc);
    }

    // A true sixteen-row block (anchor + fifteen masks). The reference's attention stage is an
    // eight-row kernel, but a causal block means rows 0..7 cannot see rows 8..15: the first eight
    // rows run exactly like the eight-row path, their k-normed/rotated keys and raw values are then
    // written into the ring at their own positions, and the second eight rows run the same windowed
    // attention with the anchor moved to row 8 (their context keys are the committed ring, which now
    // also holds block rows 0..7; their own block keys are rows 8..15, whose causal mask is the
    // absolute-row mask). The per-stage projections run per eight-column half because the
    // reference's GEMMs emit at most eight columns; conv/norm/swiglu/quantize take the row count.
    void run_block16(const std::int32_t* anchor_tok, const std::int32_t* block_pos0,
                     const void* embedded_bf16, int rows, cudaStream_t stream) {
        block_meta_kernel<<<1, 32, 0, stream>>>(anchor_tok, block_pos0, pos_, meta_, pos_offset_,
                                                rows);
        check_cuda("block meta");
        kernels::df2_rope_table_inv(pos_, rows, rope_inv_, rt_blk_, stream);
        {
            const int total = g.hidden * rows;
            embed_to_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(embedded_bf16), h_, g.hidden, rows);
            check_cuda("block embedding conversion");
        }
        const int N = g.hidden, NH = g.q_heads, NKV = g.kv_heads, I = g.intermediate;
        const int q_width = NH * g.head_dim, kv_width = NKV * g.head_dim;
        const int second = rows - kRows;   // 8
        kernels::df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, rows, N, g.eps,
                               xqp_, xdp_, stream);
        for (int l = 0; l < g.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight";
            const std::string mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight";
            const std::string kp = p + "self_attn.k_proj.weight";
            const std::string vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight";
            const std::string up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            const std::string dp = p + "mlp.down_proj.weight";
            const int conv_stride = g.conv_stride();
            // Block input convolution, then the q/k/v projections (per eight-column half).
            gemm_half({akp.c_str()}, {dyn_}, kRows, 0, 0, N, stream, xqp_, xdp_, false);
            gemm_half({akp.c_str()}, {dyn_}, second, kRows, kRows, N, stream, xqp_, xdp_, false);
            kernels::df2_conv_quant(xn_, dyn_, conv_stride, base_a, rows, N, g.group, xqp_, xdp_,
                                    stream);
            gemm_half({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, kRows, 0, 0, N, stream,
                      xqp_, xdp_, false);
            gemm_half({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, second, kRows, kRows, N,
                      stream, xqp_, xdp_, false);
            kernels::df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"),
                                      f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_,
                                      rows, NH, NKV, g.eps, stream);
            // Half one: rows 0..7 with the anchor at its own position, output columns 0..7.
            if (ring_bf16_) {
                kernels::df2_attention_bf16(
                    qn_, static_cast<const std::uint16_t*>(kring_[l]),
                    static_cast<const std::uint16_t*>(vring_[l]), kblk_, v_, pos_, kRing,
                    g.window, NH, NKV, part_, xqp_, xdp_, stream, tag_, epoch_dev_, causal_);
            } else {
                kernels::df2_attention(
                    qn_, static_cast<const float*>(kring_[l]),
                    static_cast<const float*>(vring_[l]), kblk_, v_, pos_, kRing, g.window, NH,
                    NKV, part_, xqp_, xdp_, stream, tag_, epoch_dev_, causal_);
            }
            check_cuda("block attention half 1");
            // Rows 0..7 become context keys at their own positions for the second half.
            if (ring_bf16_) {
                block_ring_write_kernel<true><<<dim3(kRows, NKV), kernels::kDf2Hd, 0, stream>>>(
                    kblk_, v_, pos_, kring_[l], vring_[l], kRing, kRows, NKV, tag_, epoch_dev_);
            } else {
                block_ring_write_kernel<false><<<dim3(kRows, NKV), kernels::kDf2Hd, 0, stream>>>(
                    kblk_, v_, pos_, kring_[l], vring_[l], kRing, kRows, NKV, tag_, epoch_dev_);
            }
            check_cuda("block ring write");
            // Half two: rows 8..15, anchor at row 8, own block keys rows 8..15.
            if (ring_bf16_) {
                kernels::df2_attention_bf16(
                    qn_ + static_cast<std::size_t>(kRows) * q_width,
                    static_cast<const std::uint16_t*>(kring_[l]),
                    static_cast<const std::uint16_t*>(vring_[l]),
                    kblk_ + static_cast<std::size_t>(kRows) * kv_width,
                    v_ + static_cast<std::size_t>(kRows) * kv_width, pos_ + kRows, kRing,
                    g.window, NH, NKV, part_hi_, xqp_hi_, xdp_hi_, stream, tag_, epoch_dev_,
                    causal_);
            } else {
                kernels::df2_attention(
                    qn_ + static_cast<std::size_t>(kRows) * q_width,
                    static_cast<const float*>(kring_[l]),
                    static_cast<const float*>(vring_[l]),
                    kblk_ + static_cast<std::size_t>(kRows) * kv_width,
                    v_ + static_cast<std::size_t>(kRows) * kv_width, pos_ + kRows, kRing,
                    g.window, NH, NKV, part_hi_, xqp_hi_, xdp_hi_, stream, tag_, epoch_dev_,
                    causal_);
            }
            check_cuda("block attention half 2");
            gemm_half({op.c_str()}, {o_}, kRows, 0, 0, q_width, stream, xqp_, xdp_, false);
            gemm_half({op.c_str()}, {o_}, second, 0, kRows, q_width, stream, xqp_hi_, xdp_hi_,
                      false);
            kernels::df2_conv_rms_quant(o_, dyn_ + conv_stride / 2, conv_stride, base_a + 2 * N,
                                        h_, f32(p + "post_attention_layernorm.weight"), xn_, rows,
                                        N, g.group, g.eps, xqp_, xdp_, stream);
            gemm_half({mkp.c_str()}, {dyn_}, kRows, 0, 0, N, stream, xqp_, xdp_, false);
            gemm_half({mkp.c_str()}, {dyn_}, second, kRows, kRows, N, stream, xqp_, xdp_, false);
            kernels::df2_conv_quant(xn_, dyn_, conv_stride, base_m, rows, N, g.group, xqp_, xdp_,
                                    stream);
            gemm_half({gp.c_str(), up.c_str()}, {gate_, up_}, kRows, 0, 0, N, stream, xqp_, xdp_,
                      false);
            gemm_half({gp.c_str(), up.c_str()}, {gate_, up_}, second, kRows, kRows, N, stream,
                      xqp_, xdp_, false);
            kernels::df2_swiglu_quant(gate_, up_, rows, I, xqp_, xdp_, stream);
            gemm_half({dp.c_str()}, {mlp_}, kRows, 0, 0, I, stream, xqp_, xdp_, false);
            gemm_half({dp.c_str()}, {mlp_}, second, kRows, kRows, I, stream, xqp_, xdp_, false);
            const bool last = l + 1 >= g.layers;
            const std::string next_gamma =
                last ? std::string("norm.weight")
                     : "layers." + std::to_string(l + 1) + ".input_layernorm.weight";
            kernels::df2_conv_rms_quant(mlp_, dyn_ + conv_stride / 2, conv_stride, base_m + 2 * N,
                                        h_, f32(next_gamma), last ? fn_ : xn_, rows, N, g.group,
                                        g.eps, xqp_, xdp_, stream);
            check_cuda("block16 forward");
        }
    }

    // Records one chunk (<= kRows rows) of context in the rings: fc, hidden_norm, then the K/V.
    void record_context(const float* taps_chunk, const std::int32_t* positions, int n,
                        cudaStream_t stream) {
        const int tap_n = g.taps_width();
        kernels::df2_quant_rows(taps_chunk, tap_n, n, xqc_, xdc_, stream);
        gemm({"fc.weight"}, {fcy_}, n, stream, xqc_, xdc_, /*prefer_tc=*/true);
        kernels::df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, g.hidden, g.eps, xqc_,
                               xdc_, stream);
        for (int l = 0; l < g.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight";
            const std::string vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {k_, v_}, n, stream, xqc_, xdc_, /*prefer_tc=*/true);
            if (ring_bf16_) {
                kernels::df2_kv_ring_bf16(k_, v_, f32(p + "self_attn.k_norm.weight"), positions,
                                          rt_ctx_, static_cast<std::uint16_t*>(kring_[l]),
                                          static_cast<std::uint16_t*>(vring_[l]), kRing, n,
                                          g.kv_heads, g.eps, stream, tag_, epoch_dev_);
            } else {
                kernels::df2_kv_ring(k_, v_, f32(p + "self_attn.k_norm.weight"), positions,
                                     rt_ctx_, static_cast<float*>(kring_[l]),
                                     static_cast<float*>(vring_[l]), kRing, n, g.kv_heads, g.eps,
                                     stream, tag_, epoch_dev_);
            }
        }
    }
};

PackDrafter::PackDrafter() : impl_(std::make_unique<Impl>()) {}

PackDrafter::~PackDrafter() {
    Impl& i = *impl_;
    for (int s = 0; s < PackDrafter::kMaxSequences; ++s) {
        for (cudaGraphExec_t& graph : i.block_graph_[s]) {
            if (graph != nullptr) { cudaGraphExecDestroy(graph); }
        }
    }
    auto fr = [](void* p) {
        if (p != nullptr) { cudaFree(p); }
    };
    fr(i.blob_);
    fr(i.meta_);
    fr(i.epoch_dev_base_);
    fr(i.pos_);
    fr(i.xqp_);
    fr(i.xdp_);
    fr(i.xqc_);
    fr(i.xdc_);
    fr(i.rt_ctx_);
    fr(i.rt_blk_);
    fr(i.rope_inv_);
    fr(i.fcy_);
    fr(i.h_);
    fr(i.xn_);
    fr(i.xc_);
    fr(i.dyn_);
    fr(i.q_);
    fr(i.qn_);
    fr(i.k_);
    fr(i.v_);
    fr(i.kblk_);
    fr(i.ao_);
    fr(i.o_);
    fr(i.gate_);
    fr(i.up_);
    fr(i.mlp_);
    fr(i.part_);
    fr(i.part_hi_);
    fr(i.xqp_hi_);
    fr(i.xdp_hi_);
    fr(i.fn_);
    fr(i.hsel_);
    fr(i.taps_f32_);
    fr(i.unary_rows_);
    fr(i.unary_tok_rows_);
    fr(i.out_tok_);
    fr(i.out_prob_);
    fr(i.pair_scratch_);
    fr(i.topk_scratch_);
    fr(i.tree_lattice_);
    fr(i.tree_tok_);
    fr(i.tree_parent_);
    fr(i.tree_depth_);
    fr(i.tree_anc_);
    fr(i.tree_reach_);
    fr(i.vf_ids_);
    fr(i.vf_pos_);
    fr(i.vf_rope_);
    fr(i.vf_vis_);
    fr(i.vf_parent_);
    fr(i.vf_valid_);
    fr(i.tree16_scratch_);
    if (i.tree_plan_host_ != nullptr) { (void)cudaFreeHost(i.tree_plan_host_); }
    fr(i.tag_base_);
    fr(i.tmp_);
    fr(i.graph_anchor_);
    fr(i.graph_pos0_);
    fr(i.graph_embed_);
    for (int s = 0; s < PackDrafter::kMaxSequences; ++s) {
        for (int l = 0; l < kMaxLayers; ++l) {
            fr(i.kring_all_[s][l]);
            fr(i.vring_all_[s][l]);
        }
    }
}

const Geometry& PackDrafter::geometry() const { return impl_->g; }

bool PackDrafter::load(std::span<const std::byte> pack, int device, cudaStream_t stream,
                       std::string& err) {
    Impl& i = *impl_;
    try {
        if (pack.size() < 12) { throw std::runtime_error("the pack is shorter than its header"); }
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(pack.data());
        if (std::memcmp(bytes, "DF2P", 4) != 0) {
            throw std::runtime_error("not a DF2P pack");
        }
        std::uint32_t version = 0, index_len = 0;
        std::memcpy(&version, bytes + 4, 4);
        std::memcpy(&index_len, bytes + 8, 4);
        if (version != 1) { throw std::runtime_error("not a DF2P v1 pack"); }
        if (pack.size() < 12ull + index_len) { throw std::runtime_error("the pack's index is cut short"); }
        const std::string index(reinterpret_cast<const char*>(bytes + 12), index_len);
        const std::uint64_t data_off = 12ull + index_len;

        int block = kRows, conv_kernel = 2, top_k = kernels::kDf2TopK;
        std::uint64_t total = 0;
        for (std::size_t p = 0; p < index.size();) {
            const std::size_t q = index.find('\n', p);
            if (q == std::string::npos) { break; }
            const std::string line = index.substr(p, q - p);
            p = q + 1;
            char a[256], b[64], c[256];
            long long v1, v2, v3, v4;
            if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
                const std::string key = b;
                if (key == "hidden") { i.g.hidden = std::atoi(c); }
                else if (key == "layers") { i.g.layers = std::atoi(c); }
                else if (key == "heads") { i.g.q_heads = std::atoi(c); }
                else if (key == "kv_heads") { i.g.kv_heads = std::atoi(c); }
                else if (key == "head_dim") { i.g.head_dim = std::atoi(c); }
                else if (key == "inter") { i.g.intermediate = std::atoi(c); }
                else if (key == "window") { i.g.window = std::atoi(c); }
                else if (key == "rope_theta") { i.g.rope_theta = static_cast<float>(std::atof(c)); }
                else if (key == "eps") { i.g.eps = static_cast<float>(std::atof(c)); }
                else if (key == "conv_kernel") { conv_kernel = std::atoi(c); }
                else if (key == "block") { block = std::atoi(c); }
                else if (key == "top_k") { top_k = std::atoi(c); }
                else if (key == "conv_group") { i.g.group = std::atoi(c); }
                else if (key == "rank") { i.g.rank = std::atoi(c); }
                else if (key == "mask_token") { i.g.mask_token = std::atoi(c); }
                else if (key == "vocab") { i.g.vocab = std::atoll(c); }
                else if (key == "taps") {
                    i.g.taps.clear();
                    for (const char* r = c; *r != '\0';) {
                        i.g.taps.push_back(std::atoi(r));
                        while (*r != '\0' && *r != ',') { ++r; }
                        if (*r == ',') { ++r; }
                    }
                }
            } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2,
                                   &v3, &v4) == 6) {
                if (v1 < 1 || v1 > INT_MAX || v2 < 1 || v2 > INT_MAX || v3 < 0 || v3 % 256 != 0 ||
                    v4 <= 0) {
                    throw std::runtime_error(std::string("invalid tensor dimensions or offset for ") + a);
                }
                Tensor t;
                t.name = a;
                t.dtype = b;
                t.rows = static_cast<int>(v1);
                t.cols = static_cast<int>(v2);
                t.off = static_cast<std::uint64_t>(v3);
                t.bytes = static_cast<std::uint64_t>(v4);
                i.tensors.push_back(t);
                total = std::max(total, t.off + t.bytes);
            }
        }
        i.g.block = block;
        i.g.top_k = top_k;
        auto sorted_taps = i.g.taps;
        std::sort(sorted_taps.begin(), sorted_taps.end());
        if ((!sorted_taps.empty() && sorted_taps.front() < 0) ||
            std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
            throw std::runtime_error("target tap layers must be distinct and nonnegative");
        }
        const int N = i.g.hidden, L = i.g.layers, NH = i.g.q_heads, NKV = i.g.kv_heads;
        if (i.tensors.empty() || i.g.taps.empty() || L < 1 || L > kMaxLayers ||
            i.g.head_dim != kernels::kDf2Hd || NH < 4 || NH % 4 || NKV < 1 ||
            (NH / 4) % NKV || N < 512 || N > 3072 || N % 512 || i.g.intermediate <= 0 ||
            i.g.intermediate % 512 || i.g.group <= 0 || N % i.g.group ||
            i.g.conv_stride() % 16 || i.g.window < 1 || i.g.window > kRing - 16 ||
            conv_kernel != 2 || block != kRows || top_k != kernels::kDf2TopK || i.g.rank != 256 ||
            i.g.vocab <= 0 || i.g.vocab > INT_MAX || i.g.mask_token < 0 ||
            i.g.mask_token >= i.g.vocab) {
            throw std::runtime_error("unsupported DF2P geometry");
        }
        if (pack.size() < data_off + total) {
            throw std::runtime_error("the pack is shorter than its index says");
        }
        // Index checks (what tiling and the GEMMs assume), mirroring upstream load().
        for (const Tensor& t : i.tensors) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const std::uint64_t ne = static_cast<std::uint64_t>(t.rows) *
                                     static_cast<std::uint64_t>(t.cols);
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) || (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34)
                                  : ne * (t.dtype == "bf16" ? 2 : 4))) {
                throw std::runtime_error("invalid storage size or tile shape for " + t.name);
            }
        }
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = i.find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols) {
                throw std::runtime_error("unexpected matrix shape or type for " + name);
            }
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = i.find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements) {
                throw std::runtime_error("unexpected float tensor shape or type for " + name);
            }
        };
        matrix("fc.weight", N, i.g.taps_width());
        vector("hidden_norm.weight", N);
        vector("norm.weight", N);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", i.g.conv_stride(), N);
                vector(p + conv + "base_kernel", 4 * N);
            }
            vector(p + "input_layernorm.weight", N);
            vector(p + "post_attention_layernorm.weight", N);
            vector(p + "self_attn.q_norm.weight", i.g.head_dim);
            vector(p + "self_attn.k_norm.weight", i.g.head_dim);
            matrix(p + "self_attn.q_proj.weight", NH * i.g.head_dim, N);
            matrix(p + "self_attn.k_proj.weight", NKV * i.g.head_dim, N);
            matrix(p + "self_attn.v_proj.weight", NKV * i.g.head_dim, N);
            matrix(p + "self_attn.o_proj.weight", N, NH * i.g.head_dim);
            matrix(p + "mlp.gate_proj.weight", i.g.intermediate, N);
            matrix(p + "mlp.up_proj.weight", i.g.intermediate, N);
            matrix(p + "mlp.down_proj.weight", N, i.g.intermediate);
        }
        matrix("candidate_selector.hidden_projection.weight", i.g.rank, N);
        const Tensor& pred = i.find("candidate_selector.predecessor_codebook");
        const Tensor& succ = i.find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != i.g.vocab || succ.rows != i.g.vocab || pred.cols != i.g.rank ||
            succ.cols != i.g.rank) {
            throw std::runtime_error("selector codebooks disagree with the pack geometry");
        }
        i.q4_ = false;
        for (const Tensor& t : i.tensors) {
            if (t.dtype == "q4_0") { i.q4_ = true; }
            if (t.dtype == "q8_0" || t.dtype == "q4_0") { i.q4_ = i.q4_ || t.dtype == "q4_0"; }
        }
        i.device_ = device;

        // Upload the matrices: GGUF blocks are tiled in place (same total bytes), direct formats are
        // copied verbatim; Q4_0 selector codebooks stay in GGML row order (read row by row).
        if (cudaMalloc(reinterpret_cast<void**>(&i.blob_), total) != cudaSuccess) {
            throw std::runtime_error("the pack does not fit in device memory");
        }
        i.blob_bytes_ = total;
        std::uint64_t max_bytes = 0;
        for (const Tensor& t : i.tensors) { max_bytes = std::max(max_bytes, t.bytes); }
        if (cudaMalloc(&i.tmp_, max_bytes) != cudaSuccess) {
            throw std::runtime_error("upload scratch does not fit in device memory");
        }
        for (const Tensor& t : i.tensors) {
            const auto* src = bytes + data_off + t.off;
            if (t.dtype == "q8_0") {
                if (cudaMemcpyAsync(i.tmp_, src, t.bytes, cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess) {
                    throw std::runtime_error("weight upload failed");
                }
                kernels::df2_q8_tile(i.tmp_, i.blob_ + t.off,
                                     i.blob_ + t.off + static_cast<std::uint64_t>(t.rows) *
                                                          static_cast<std::uint64_t>(t.cols),
                                     t.cols, static_cast<std::int64_t>(t.rows) * t.cols / 32,
                                     stream);
            } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
                if (cudaMemcpyAsync(i.blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess) {
                    throw std::runtime_error("weight upload failed");
                }
            } else if (t.dtype == "q4_0") {
                if (cudaMemcpyAsync(i.tmp_, src, t.bytes, cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess) {
                    throw std::runtime_error("weight upload failed");
                }
                kernels::df2_q4_tile(i.tmp_, i.blob_ + t.off,
                                     i.blob_ + t.off + static_cast<std::uint64_t>(t.rows) *
                                                          static_cast<std::uint64_t>(t.cols) / 2,
                                     t.cols, static_cast<std::int64_t>(t.rows) * t.cols / 32,
                                     stream);
            } else if (cudaMemcpyAsync(i.blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice,
                                       stream) != cudaSuccess) {
                throw std::runtime_error("weight upload failed");
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("the weight conversion did not complete");
        }

        // The drafter's buffers, sized from the pack geometry (the reference's alloc set): the
        // context chunks stay at the pack's eight rows, the block covers the widest block we run.
        const int Bctx = kRows;
        const int Bblk = kBlockRowsMax;
        const int block_width = std::max({N, NH * i.g.head_dim, i.g.intermediate});
        const int context_width = i.g.taps_width();
        const std::size_t act_bytes =
            std::max<std::size_t>(static_cast<std::size_t>(Bblk) * block_width,
                                  static_cast<std::size_t>(Bctx) * context_width);
        i.dev(&i.meta_, 32);
        i.dev(&i.epoch_dev_base_, PackDrafter::kMaxSequences);
        i.epoch_dev_ = i.epoch_dev_base_;
        i.dev(&i.pos_, kBlockRowsMax);
        if (pack_graph_enabled()) {
            i.dev(&i.graph_anchor_, 1);
            i.dev(&i.graph_pos0_, 1);
            i.dev(&i.graph_embed_, static_cast<std::size_t>(Bblk) * N);
        }
        i.dev(&i.xqp_, act_bytes + 4096);
        i.dev(&i.xdp_, act_bytes / 32 + 64);
        i.dev(&i.xqc_, static_cast<std::size_t>(Bctx) * context_width + 4096);
        i.dev(&i.xdc_, static_cast<std::size_t>(Bctx) * context_width / 32 + 64);
        i.dev(&i.rt_ctx_, 2 * Bctx * 128);
        i.dev(&i.rt_blk_, Bblk * 128);
        i.dev(&i.rope_inv_, 64);
        i.dev(&i.fcy_, static_cast<std::size_t>(Bctx) * N);
        i.dev(&i.h_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.xn_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.xc_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.dyn_, static_cast<std::size_t>(Bblk) * i.g.conv_stride());
        i.dev(&i.q_, static_cast<std::size_t>(Bblk) * NH * i.g.head_dim);
        i.dev(&i.qn_, static_cast<std::size_t>(Bblk) * NH * i.g.head_dim);
        i.dev(&i.k_, static_cast<std::size_t>(Bblk) * NKV * i.g.head_dim);
        i.dev(&i.v_, static_cast<std::size_t>(Bblk) * NKV * i.g.head_dim);
        i.dev(&i.kblk_, static_cast<std::size_t>(Bblk) * NKV * i.g.head_dim);
        i.dev(&i.ao_, static_cast<std::size_t>(Bblk) * NH * i.g.head_dim);
        i.dev(&i.o_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.gate_, static_cast<std::size_t>(Bblk) * i.g.intermediate);
        i.dev(&i.up_, static_cast<std::size_t>(Bblk) * i.g.intermediate);
        i.dev(&i.mlp_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.part_, static_cast<std::size_t>(kernels::kDf2MaxChunks) * (NH / 4) * 32 * 130);
        i.dev(&i.part_hi_, static_cast<std::size_t>(kernels::kDf2MaxChunks) * (NH / 4) * 32 * 130);
        i.dev(&i.xqp_hi_, static_cast<std::size_t>(Bctx) * NH * i.g.head_dim + 4096);
        i.dev(&i.xdp_hi_, static_cast<std::size_t>(Bctx) * NH * i.g.head_dim / 32 + 64);
        i.dev(&i.fn_, static_cast<std::size_t>(Bblk) * N);
        i.dev(&i.hsel_, static_cast<std::size_t>(Bblk - 1) * i.g.rank);
        i.dev(&i.taps_f32_, static_cast<std::size_t>(Bctx) * context_width);
        i.dev(&i.unary_rows_, static_cast<std::size_t>(Bblk - 1) * kernels::kDf2TopK);
        i.dev(&i.unary_tok_rows_, static_cast<std::size_t>(Bblk - 1) * kernels::kDf2TopK);
        i.dev(&i.out_tok_, 16);
        i.dev(&i.out_prob_, 16);
        i.dev(&i.pair_scratch_, static_cast<std::size_t>(Bblk - 1) * kernels::kDf2TopBlocks *
                                    kernels::kDf2TopK * 2);
        i.dev(&i.topk_scratch_, static_cast<std::size_t>(Bblk - 1) *
                                kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
        i.dev(&i.tree_lattice_, static_cast<std::size_t>(PackDrafter::kTree16MaxRows) * 256u);
        i.dev(&i.tree_tok_, PackDrafter::kTree16MaxNodes);
        i.dev(&i.tree_parent_, PackDrafter::kTree16MaxNodes);
        i.dev(&i.tree_depth_, PackDrafter::kTree16MaxNodes);
        i.dev(&i.tree_anc_, PackDrafter::kTree16MaxNodes);
        i.dev(&i.tree_reach_, PackDrafter::kTree16MaxNodes);
        const std::size_t vf_node_elems =
            static_cast<std::size_t>(PackDrafter::kMaxSequences) * PackDrafter::kTree16MaxNodes;
        i.dev(&i.vf_ids_, vf_node_elems);
        i.dev(&i.vf_pos_, vf_node_elems);
        i.dev(&i.vf_rope_, vf_node_elems);
        i.dev(&i.vf_vis_, vf_node_elems);
        i.dev(&i.vf_parent_, vf_node_elems);
        i.dev(&i.vf_valid_, PackDrafter::kMaxSequences);
        i.dev(&i.tag_base_, static_cast<std::size_t>(kRing) * PackDrafter::kMaxSequences);
        i.tag_ = i.tag_base_;
        i.ring_bf16_ = kernels::df2_bf16_ring_supported();
        if (const char* ring = std::getenv("NINFER_DFLASH2_RING_BF16")) {
            i.ring_bf16_ = ring[0] != '0';
        }
        // Reference attention mode: upstream's dflash2_attention_mode.hpp resolves an unset
        // STRATA_DF2_ATTN_MODE to causal on the q4_lite geometry, which is the Qwen4-35B class.
        if (const char* mode = std::getenv("STRATA_DF2_ATTN_MODE")) {
            if (std::strcmp(mode, "noncausal") == 0) { i.causal_ = false; }
            else if (std::strcmp(mode, "causal") == 0) { i.causal_ = true; }
        }
        if (const char* causal = std::getenv("NINFER_DFLASH2_CAUSAL")) {
            i.causal_ = causal[0] != '0';
        }
        if (const char* offset = std::getenv("NINFER_DFLASH2_BLOCK_POS_OFFSET")) {
            i.pos_offset_ = std::atoi(offset);
        }
        i.ring_bytes_ = static_cast<std::size_t>(kRing) *
                        static_cast<std::size_t>(NKV) *
                        static_cast<std::size_t>(i.g.head_dim) *
                        (i.ring_bf16_ ? sizeof(std::uint16_t) : sizeof(float));
        for (int l = 0; l < L; ++l) {
            if (cudaMalloc(&i.kring_all_[0][l], i.ring_bytes_) != cudaSuccess ||
                cudaMalloc(&i.vring_all_[0][l], i.ring_bytes_) != cudaSuccess) {
                throw std::runtime_error("the drafter's K/V rings do not fit in VRAM");
            }
            i.kring_[l]   = i.kring_all_[0][l];
            i.vring_[l]   = i.vring_all_[0][l];
            i.kring_c_[l] = i.kring_all_[0][l];
            i.vring_c_[l] = i.vring_all_[0][l];
        }
        kernels::df2_rope_inv(i.g.rope_theta, i.rope_inv_, stream);
        cudaMemsetAsync(i.tag_base_, 0xff,
                        static_cast<std::size_t>(kRing) * 8 * PackDrafter::kMaxSequences, stream);
        cudaMemsetAsync(i.rt_ctx_, 0, 2 * Bctx * 128 * sizeof(float), stream);
        cudaMemsetAsync(i.rt_blk_, 0, Bblk * 128 * sizeof(float), stream);
        std::int32_t epoch0[PackDrafter::kMaxSequences] = {};
        cudaMemcpyAsync(i.epoch_dev_base_, epoch0, sizeof(epoch0), cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(i.xqp_, 0, act_bytes + 4096, stream);
        cudaMemsetAsync(i.xdp_, 0, (act_bytes / 32 + 64) * sizeof(float), stream);
        cudaMemsetAsync(i.xqc_, 0, static_cast<std::size_t>(Bctx) * context_width + 4096, stream);
        cudaMemsetAsync(i.xdc_, 0,
                        (static_cast<std::size_t>(Bctx) * context_width / 32 + 64) * sizeof(float),
                        stream);
        cudaMemsetAsync(i.xqp_hi_, 0, static_cast<std::size_t>(Bctx) * NH * i.g.head_dim + 4096,
                        stream);
        cudaMemsetAsync(i.xdp_hi_, 0,
                        (static_cast<std::size_t>(Bctx) * NH * i.g.head_dim / 32 + 64) *
                            sizeof(float),
                        stream);
        for (int l = 0; l < L; ++l) {
            cudaMemsetAsync(i.kring_all_[0][l], 0, i.ring_bytes_, stream);
            cudaMemsetAsync(i.vring_all_[0][l], 0, i.ring_bytes_, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("the drafter's buffers did not initialize");
        }
        for (int s = 0; s < PackDrafter::kMaxSequences; ++s) {
            i.epoch_[s]   = 0;
            i.started_[s] = false;
            i.next_pos_[s] = -1;
        }
        i.bound_ = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void PackDrafter::begin_request(cudaStream_t stream) {
    Impl& i = *impl_;
    ++i.epoch_[i.bound_];
    cudaMemsetAsync(i.tag_, 0xff, static_cast<std::size_t>(kRing) * 8, stream);
    cudaMemcpyAsync(i.epoch_dev_, &i.epoch_[i.bound_], 4, cudaMemcpyHostToDevice, stream);
    i.started_[i.bound_] = false;
    i.next_pos_[i.bound_] = -1;
}

bool PackDrafter::bind_sequence(int sequence, cudaStream_t stream, std::string& err) {
    Impl& i = *impl_;
    if (sequence < 0 || sequence >= kMaxSequences) {
        err = "dflash2 pack: sequence index out of range";
        return false;
    }
    try {
        if (sequence != i.bound_) {
            if (i.kring_all_[sequence][0] == nullptr) {
                // Lazy per-sequence ring allocation: the drafter's 5 layers x (K+V) ring is
                // ~10 MiB at the 2048-token window; keep c1 at one copy and allocate others only
                // when a concurrent lane actually uses DFlash2.
                for (int l = 0; l < i.g.layers; ++l) {
                    if (cudaMalloc(&i.kring_all_[sequence][l], i.ring_bytes_) != cudaSuccess ||
                        cudaMalloc(&i.vring_all_[sequence][l], i.ring_bytes_) != cudaSuccess) {
                        throw std::runtime_error("the drafter's per-sequence K/V rings do not fit in VRAM");
                    }
                    if (cudaMemsetAsync(i.kring_all_[sequence][l], 0, i.ring_bytes_, stream) != cudaSuccess ||
                        cudaMemsetAsync(i.vring_all_[sequence][l], 0, i.ring_bytes_, stream) != cudaSuccess) {
                        throw std::runtime_error("the drafter's per-sequence K/V ring init failed");
                    }
                }
                std::int32_t epoch0 = 0;
                if (cudaMemcpyAsync(i.epoch_dev_base_ + sequence, &epoch0, 4,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("the drafter's per-sequence epoch init failed");
                }
                if (cudaMemsetAsync(i.tag_base_ + static_cast<std::size_t>(sequence) * kRing,
                                    0xff, static_cast<std::size_t>(kRing) * 8, stream) != cudaSuccess) {
                    throw std::runtime_error("the drafter's per-sequence tag init failed");
                }
                i.epoch_[sequence]    = 0;
                i.started_[sequence]  = false;
                i.next_pos_[sequence] = -1;
            }
            i.bound_ = sequence;
        }
        i.epoch_dev_ = i.epoch_dev_base_ + sequence;
        i.tag_       = i.tag_base_ + static_cast<std::size_t>(sequence) * kRing;
        for (int l = 0; l < i.g.layers; ++l) {
            i.kring_[l]   = i.kring_all_[sequence][l];
            i.vring_[l]   = i.vring_all_[sequence][l];
            i.kring_c_[l] = i.kring_all_[sequence][l];
            i.vring_c_[l] = i.vring_all_[sequence][l];
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PackDrafter::context(const void* taps_bf16, const std::int32_t* positions, int n,
                          cudaStream_t stream, std::string& err) {
    Impl& i = *impl_;
    if (n <= 0) { return true; }
    try {
        // The reference's context() takes pos0 from the host; our positions live on the device, so
        // read the first one back (one small copy + sync per append call).
        std::int32_t pos0 = 0;
        if (cudaMemcpyAsync(&pos0, positions, 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("reading the context positions failed");
        }
        const std::int64_t previous_pos = i.next_pos_[i.bound_];
        const bool begins_request = static_cast<std::int64_t>(pos0) != previous_pos;
        if (n > 64 && std::getenv("NINFER_DFLASH2_PACK_CONTEXT_PROBE") != nullptr) {
            std::fprintf(stderr, "[pack-ctx] seq=%d n=%d pos0=%d prev=%lld begin=%d epoch=%d started=%d\n",
                         i.bound_, n, pos0, static_cast<long long>(previous_pos),
                         begins_request ? 1 : 0,
                         i.epoch_[i.bound_], i.started_[i.bound_] ? 1 : 0);
            std::fflush(stderr);
        }
        if (begins_request) { begin_request(stream); }
        const int tap_n = i.g.taps_width();
        const int begin = std::max(0, n - kRing);   // rows older than the ring are dead
        for (int r0 = begin; r0 < n; r0 += kRows) {
            const int m = std::min(kRows, n - r0);
            auto* const embed = static_cast<const __nv_bfloat16*>(taps_bf16);
            const int total = tap_n * m;
            const int threads = 256;
            taps_to_f32_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
                embed + static_cast<std::int64_t>(tap_n) * r0, i.taps_f32_, tap_n, m);
            check_cuda("taps conversion");
            kernels::df2_rope_table_inv(positions + r0, m, i.rope_inv_, i.rt_ctx_, stream);
            i.record_context(i.taps_f32_, positions + r0, m, stream);
        }
        i.next_pos_[i.bound_] = static_cast<int64_t>(pos0) + n;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PackDrafter::block(const std::int32_t* anchor_tok, const std::int32_t* block_pos0,
                        int mask_token, const void* embedded_bf16, int rows, cudaStream_t stream,
                        std::string& err) {
    Impl& i = *impl_;
    // task-101 draft-only A/B: the block forward is a fixed kernels-only sequence once the two
    // metadata words and embedded rows are copied to stable buffers. Capture it once per (sequence,
    // rows); replay is the same kernels with the same arguments. If capture is unavailable or
    // fails, permanently fall back to the unchanged eager sequence for this instance.
    if (pack_graph_enabled() && !i.graph_recording_ && !i.graph_failed_ && rows >= 1 &&
        rows <= kBlockRowsMax) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
            capture == cudaStreamCaptureStatusNone) {
            const std::size_t embed_bytes =
                static_cast<std::size_t>(i.g.hidden) * static_cast<std::size_t>(rows) *
                sizeof(__nv_bfloat16);
            const bool copied =
                cudaMemcpyAsync(i.graph_anchor_, anchor_tok, sizeof(std::int32_t),
                                cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                cudaMemcpyAsync(i.graph_pos0_, block_pos0, sizeof(std::int32_t),
                                cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                cudaMemcpyAsync(i.graph_embed_, embedded_bf16, embed_bytes,
                                cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
            if (!copied) { (void)cudaGetLastError(); }
            cudaGraphExec_t& graph = i.block_graph_[i.bound_][rows];
            if (copied && graph == nullptr) {
                cudaGraph_t definition = nullptr;
                bool recorded = false;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    i.graph_recording_ = true;
                    std::string record_error;
                    recorded = block(i.graph_anchor_, i.graph_pos0_, mask_token, i.graph_embed_, rows,
                                     stream, record_error);
                    i.graph_recording_ = false;
                    const cudaError_t end = cudaStreamEndCapture(stream, &definition);
                    if (end != cudaSuccess) { (void)cudaGetLastError(); }
                    if (!recorded || end != cudaSuccess) {
                        if (definition != nullptr) { cudaGraphDestroy(definition); }
                        definition = nullptr;
                    } else if (cudaGraphInstantiate(&graph, definition, 0) != cudaSuccess) {
                        (void)cudaGetLastError();
                        graph = nullptr;
                    } else {
                        std::fprintf(stderr, "[pack-graph] captured seq=%d rows=%d\n", i.bound_,
                                     rows);
                        std::fflush(stderr);
                    }
                    if (definition != nullptr) { cudaGraphDestroy(definition); }
                } else {
                    (void)cudaGetLastError();
                }
                if (graph == nullptr) {
                    i.graph_failed_ = true;
                    std::fprintf(stderr,
                                 "[pack-graph] capture failed for seq=%d rows=%d; eager fallback\n",
                                 i.bound_, rows);
                    std::fflush(stderr);
                    if (err.empty()) { err = "dflash2 pack block graph capture failed"; }
                }
            }
            if (graph != nullptr && cudaGraphLaunch(graph, stream) == cudaSuccess) { return true; }
            if (graph != nullptr) { (void)cudaGetLastError(); }
        } else {
            (void)cudaGetLastError();
        }
    }
    if (rows > kRows) {
        try {
            if (rows > kBlockRowsMax) {
                throw std::runtime_error("block rows out of range");
            }
            i.run_block16(anchor_tok, block_pos0, embedded_bf16, rows, stream);
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    try {
        (void)mask_token;   // the caller embeds the block rows; only the meta is built here
        block_meta_kernel<<<1, 32, 0, stream>>>(anchor_tok, block_pos0, i.pos_, i.meta_,
                                                i.pos_offset_, rows);
        check_cuda("block meta");
        // The block's own rope table, then its embedding as FP32 rows.
        kernels::df2_rope_table_inv(i.pos_, kRows, i.rope_inv_, i.rt_ctx_ + kRows * 128, stream);
        const int total = i.g.hidden * kRows;
        const int threads = 256;
        embed_to_f32_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(embedded_bf16), i.h_, i.g.hidden, kRows);
        check_cuda("block embedding conversion");
        const int N = i.g.hidden, NH = i.g.q_heads, NKV = i.g.kv_heads;
        kernels::df2_rms_quant(i.h_, i.f32("layers.0.input_layernorm.weight"), i.xn_, kRows, N,
                               i.g.eps, i.xqp_, i.xdp_, stream);
        for (int l = 0; l < i.g.layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = i.f32(p + "attention_conv.base_kernel");
            const float* base_m = i.f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight";
            const std::string mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight";
            const std::string kp = p + "self_attn.k_proj.weight";
            const std::string vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight";
            const std::string up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            const int conv_stride = i.g.conv_stride();
            i.gemm({akp.c_str()}, {i.dyn_}, kRows, stream, i.xqp_, i.xdp_, false);
            kernels::df2_conv_quant(i.xn_, i.dyn_, conv_stride, base_a, kRows, N, i.g.group, i.xqp_,
                                    i.xdp_, stream);
            i.gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {i.q_, i.k_, i.v_}, kRows, stream, i.xqp_,
                   i.xdp_, false);
            kernels::df2_norm_rope_qk(i.q_, i.k_, i.f32(p + "self_attn.q_norm.weight"),
                                      i.f32(p + "self_attn.k_norm.weight"), i.rt_ctx_ + kRows * 128,
                                      i.qn_, i.kblk_, kRows, NH, NKV, i.g.eps, stream);
            const auto* anchor_pos = i.pos_;   // *anchor_pos == the position of block row 0
            if (i.ring_bf16_) {
                kernels::df2_attention_bf16(
                    i.qn_, static_cast<const std::uint16_t*>(i.kring_[l]),
                    static_cast<const std::uint16_t*>(i.vring_[l]), i.kblk_, i.v_, anchor_pos,
                    kRing, i.g.window, NH, NKV, i.part_, i.xqp_, i.xdp_, stream, i.tag_, i.epoch_dev_,
                    i.causal_);
            } else {
                kernels::df2_attention(
                    i.qn_, static_cast<const float*>(i.kring_[l]),
                    static_cast<const float*>(i.vring_[l]), i.kblk_, i.v_, anchor_pos, kRing,
                    i.g.window, NH, NKV, i.part_, i.xqp_, i.xdp_, stream, i.tag_, i.epoch_dev_,
                    i.causal_);
            }
            i.gemm({op.c_str()}, {i.o_}, kRows, stream, i.xqp_, i.xdp_, false);
            kernels::df2_conv_rms_quant(i.o_, i.dyn_ + conv_stride / 2, conv_stride,
                                        base_a + 2 * N, i.h_,
                                        i.f32(p + "post_attention_layernorm.weight"), i.xn_, kRows,
                                        N, i.g.group, i.g.eps, i.xqp_, i.xdp_, stream);
            i.gemm({mkp.c_str()}, {i.dyn_}, kRows, stream, i.xqp_, i.xdp_, false);
            kernels::df2_conv_quant(i.xn_, i.dyn_, conv_stride, base_m, kRows, N, i.g.group, i.xqp_,
                                    i.xdp_, stream);
            i.gemm({gp.c_str(), up.c_str()}, {i.gate_, i.up_}, kRows, stream, i.xqp_, i.xdp_, false);
            kernels::df2_swiglu_quant(i.gate_, i.up_, kRows, i.g.intermediate, i.xqp_, i.xdp_,
                                      stream);
            i.gemm({(p + "mlp.down_proj.weight").c_str()}, {i.mlp_}, kRows, stream, i.xqp_, i.xdp_,
                   false);
            // The next layer's input norm, or the final norm whose rows the head and selector read.
            const bool last = l + 1 >= i.g.layers;
            const std::string next_gamma =
                last ? std::string("norm.weight")
                     : "layers." + std::to_string(l + 1) + ".input_layernorm.weight";
            kernels::df2_conv_rms_quant(i.mlp_, i.dyn_ + conv_stride / 2, conv_stride,
                                        base_m + 2 * N, i.h_, i.f32(next_gamma),
                                        last ? i.fn_ : i.xn_, kRows, N, i.g.group, i.g.eps, i.xqp_,
                                        i.xdp_, stream);
            check_cuda("block forward");
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const float* PackDrafter::final_rows() const { return impl_->fn_; }

void PackDrafter::block_ids(const std::int32_t* anchor_tok, int mask_token, std::int32_t* ids,
                            int rows, cudaStream_t stream) const {
    block_ids_kernel<<<1, 32, 0, stream>>>(anchor_tok, mask_token, ids, rows);
    check_cuda("block ids");
}

void PackDrafter::normed_to_head_input(void* head_input_bf16, int k, cudaStream_t stream) const {
    const Impl& i = *impl_;
    const int total = i.g.hidden * k;
    const int threads = 256;
    normed_to_head_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        i.fn_ + i.g.hidden, static_cast<__nv_bfloat16*>(head_input_bf16), i.g.hidden, k);
    check_cuda("head input conversion");
}

void PackDrafter::fill_columns(std::int32_t* candidates, float* proposal_q, std::int32_t* drafts,
                               int first, int total, cudaStream_t stream) const {
    const int top_k = kernels::kDf2TopK;
    const int count = top_k * total;
    fill_columns_kernel<<<(count + 255) / 256, 256, 0, stream>>>(candidates, proposal_q, drafts,
                                                                 first, total, top_k);
    check_cuda("filler columns");
}

bool PackDrafter::select(const float* unary_scores, const std::int32_t* unary_ids, int k,
                         const std::int32_t* anchor_tok, std::int32_t* drafts, float* proposal_q,
                         cudaStream_t stream, std::string& err, bool row_major_inputs) {
    Impl& i = *impl_;
    try {
        if (k < 1 || k > kBlockRowsMax - 1) { throw std::runtime_error("draft rows out of range"); }
        const int N = i.g.hidden;
        // The selector's projection over the final-normed mask rows, then the walk. The reference's
        // GEMM emits at most eight columns, so a wider 16-row block projects in two halves.
        kernels::df2_quant_rows(i.fn_ + N, N, k, i.xqp_, i.xdp_, stream);
        for (int col = 0; col < k; col += kRows) {
            const int cols = std::min(kRows, k - col);
            i.gemm_half({"candidate_selector.hidden_projection.weight"}, {i.hsel_}, cols, col, col,
                        N, stream, i.xqp_, i.xdp_, false);
        }
        const int top_k = kernels::kDf2TopK;
        const float* unary = unary_scores;
        const std::int32_t* tok = unary_ids;
        if (!row_major_inputs) {
            unary_rows_f32_kernel<<<(top_k * k + 255) / 256, 256, 0, stream>>>(
                unary_scores, i.unary_rows_, top_k, k);
            unary_rows_i32_kernel<<<(top_k * k + 255) / 256, 256, 0, stream>>>(
                unary_ids, i.unary_tok_rows_, top_k, k);
            check_cuda("selector input layout");
            unary = i.unary_rows_;
            tok   = i.unary_tok_rows_;
        }
        const Tensor& pred = i.find("candidate_selector.predecessor_codebook");
        const Tensor& succ = i.find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred.dtype == "q4_0";
        kernels::df2_select(i.hsel_, unary, tok,
                            reinterpret_cast<const std::uint16_t*>(i.blob_ + pred.off),
                            reinterpret_cast<const std::uint16_t*>(i.blob_ + succ.off), i.g.rank, k,
                            anchor_tok, i.out_tok_, i.out_prob_, stream, cb_q4, i.pair_scratch_);
        check_cuda("selector");
        // The picks are the first k of the selector's output; the accept op's proposal entry is the
        // one-hot distribution at each pick over that column's 16 candidates.
        cudaMemcpyAsync(drafts, i.out_tok_, static_cast<std::size_t>(k) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToDevice, stream);
        if (proposal_q != nullptr) {
            proposal_q_kernel<<<(top_k * k + 255) / 256, 256, 0, stream>>>(tok, drafts, proposal_q,
                                                                          top_k, k);
            check_cuda("proposal distribution");
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool tree16_enabled() { return strata::spec::df2_tree16_cal_enabled(); }

bool PackDrafter::select_tree16(const float* unary_scores, const std::int32_t* unary_ids, int k,
                                const std::int32_t* anchor_tok, int max_nodes, cudaStream_t stream,
                                std::string& err, bool row_major_inputs,
                                strata::spec::Df2Tree16CalParams params,
                                const float* log_z_tail) {
    Impl& i = *impl_;
    // A failed call must not leave the previous round's plan readable as if it were current.
    i.tree_rows_ = 0;
    i.tree_nodes_ = 0;
    try {
        if (k < 1 || k > kTree16MaxRows) {
            throw std::runtime_error("tree16 draft rows out of range (selector accepts 1..14)");
        }
        const int nodes = std::clamp(max_nodes, 2, kTree16MaxNodes);
        const int N = i.g.hidden;
        // Same selector projection and row-major input conversion as select(); the calibrated
        // selector consumes the reference's row-fastest unary/token layout.
        kernels::df2_quant_rows(i.fn_ + N, N, k, i.xqp_, i.xdp_, stream);
        for (int col = 0; col < k; col += kRows) {
            const int cols = std::min(kRows, k - col);
            i.gemm_half({"candidate_selector.hidden_projection.weight"}, {i.hsel_}, cols, col, col,
                        N, stream, i.xqp_, i.xdp_, false);
        }
        const int top_k = kernels::kDf2TopK;
        const float* unary = unary_scores;
        const std::int32_t* tok = unary_ids;
        if (!row_major_inputs) {
            unary_rows_f32_kernel<<<(top_k * k + 255) / 256, 256, 0, stream>>>(
                unary_scores, i.unary_rows_, top_k, k);
            unary_rows_i32_kernel<<<(top_k * k + 255) / 256, 256, 0, stream>>>(
                unary_ids, i.unary_tok_rows_, top_k, k);
            check_cuda("tree16 selector input layout");
            unary = i.unary_rows_;
            tok   = i.unary_tok_rows_;
        }
        const Tensor& pred = i.find("candidate_selector.predecessor_codebook");
        const Tensor& succ = i.find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred.dtype == "q4_0";
        // T16 task-78: pass the caller's optional excluded-tail log partition through to the
        // calibrated selector. nullptr (the default, and the NINFER_DF2_TREE16_SINK=0 path) keeps
        // the historical p_in_top = 1.0 behavior; a non-null FP32 [k] value in the same column
        // order as unary_scores scales each row by Z_top / (Z_top + exp(log_z_tail)).
        kernels::df2_select_tree16_calibrated(
            i.hsel_, unary, tok, reinterpret_cast<const std::uint16_t*>(i.blob_ + pred.off),
            reinterpret_cast<const std::uint16_t*>(i.blob_ + succ.off), i.g.rank, k, nodes,
            anchor_tok, params.tau, params.beta0, params.beta_deep, params.gamma, i.tree_lattice_,
            i.tree_tok_, i.tree_parent_, i.tree_depth_, i.tree_anc_, i.tree_reach_, stream, cb_q4,
            log_z_tail);
        check_cuda("tree16 selector");
        i.tree_rows_ = k;
        i.tree_nodes_ = nodes;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

Tree16PlanView PackDrafter::tree16_plan() const {
    const Impl& i = *impl_;
    Tree16PlanView view;
    view.rows = i.tree_rows_;
    view.nodes = i.tree_nodes_;
    view.tok = i.tree_tok_;
    view.parent = i.tree_parent_;
    view.depth = i.tree_depth_;
    view.anc_mask = i.tree_anc_;
    view.reach = i.tree_reach_;
    return view;
}

bool PackDrafter::read_tree16_plan(Tree16HostPlan& out, cudaStream_t stream,
                                   std::string& err) const {
    const Impl& i = *impl_;
    try {
        if (i.tree_nodes_ <= 0) {
            throw std::runtime_error("no Tree-16 plan has been selected");
        }
        const std::size_t n = static_cast<std::size_t>(i.tree_nodes_);
        // T16 task-90: stage the five slot arrays in persistent pinned memory. One stream
        // synchronize publishes all copies; the host plan is then copied into `out` (plain value).
        // If the pinned allocation fails we fall back to a stack (pageable) destination so
        // correctness never depends on the optimization.
        Tree16HostPlan* stage = i.tree_plan_host_;
        Tree16HostPlan local_fallback{};
        if (stage == nullptr) {
            void* raw = nullptr;
            const cudaError_t alloc =
                cudaHostAlloc(&raw, sizeof(Tree16HostPlan), cudaHostAllocDefault);
            if (alloc == cudaSuccess && raw != nullptr) {
                stage = new (raw) Tree16HostPlan();
                i.tree_plan_host_ = stage;
            } else {
                (void)cudaGetLastError();
                stage = &local_fallback;
            }
        }
        Tree16HostPlan& host = *stage;
        host = Tree16HostPlan{};
        host.rows = i.tree_rows_;
        host.nodes = i.tree_nodes_;
        const cudaError_t copy = cudaMemcpyAsync(host.tok, i.tree_tok_, n * sizeof(std::int32_t),
                                                 cudaMemcpyDeviceToHost, stream);
        const cudaError_t cp = cudaMemcpyAsync(host.parent, i.tree_parent_,
                                               n * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                               stream);
        const cudaError_t cd = cudaMemcpyAsync(host.depth, i.tree_depth_,
                                               n * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                               stream);
        const cudaError_t ca = cudaMemcpyAsync(host.anc_mask, i.tree_anc_,
                                               n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                               stream);
        const cudaError_t cr = cudaMemcpyAsync(host.reach, i.tree_reach_, n * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream);
        if (copy != cudaSuccess || cp != cudaSuccess || cd != cudaSuccess || ca != cudaSuccess ||
            cr != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error("reading the Tree-16 plan failed");
        }
        out = host;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PackDrafter::build_tree16_verify_frame(const std::int32_t* base_position,
                                            const std::int32_t* base_rope_position,
                                            int max_columns, cudaStream_t stream, std::string& err,
                                            int node_limit) {
    Impl& i = *impl_;
    const int seq = i.bound_;
    i.vf_columns_[seq] = 0;
    try {
        if (i.tree_rows_ < 1 || i.tree_nodes_ < 1) {
            throw std::runtime_error("tree16 verify frame requires a selected plan");
        }
        if (base_position == nullptr) {
            throw std::runtime_error("tree16 verify frame needs a base position");
        }
        const int columns = std::clamp(max_columns, 1, kTree16MaxNodes);
        // T16 task-81: EV width clipping materialises only the chosen live prefix (node_limit) into
        // the fixed-width verify rectangle; the builder pads [slots, columns) with inert tail
        // columns and reports valid_nodes = admitted live count. 0 keeps the full plan.
        const int node_budget =
            (node_limit > 0) ? std::min(node_limit, i.tree_nodes_) : i.tree_nodes_;
        const int slots = std::min(node_budget, columns);
        const std::size_t off =
            static_cast<std::size_t>(seq) * static_cast<std::size_t>(kTree16MaxNodes);
        kernels::df2_tree16_build_verify_frame(
            i.tree_tok_, i.tree_parent_, i.tree_depth_, i.tree_anc_, i.tree_reach_, i.tree_rows_,
            slots, columns, base_position, base_rope_position, i.vf_ids_ + off, i.vf_pos_ + off,
            i.vf_rope_ + off, i.vf_vis_ + off, i.vf_parent_ + off, i.vf_valid_ + seq, stream);
        i.vf_rows_[seq] = i.tree_rows_;
        i.vf_columns_[seq] = columns;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

Tree16VerifyFrameView PackDrafter::tree16_verify_frame(int sequence) const {
    const Impl& i = *impl_;
    Tree16VerifyFrameView view;
    if (sequence < 0 || sequence >= kMaxSequences || i.vf_columns_[sequence] <= 0) { return view; }
    const std::size_t off =
        static_cast<std::size_t>(sequence) * static_cast<std::size_t>(kTree16MaxNodes);
    view.rows = i.vf_rows_[sequence];
    view.columns = i.vf_columns_[sequence];
    view.ids = i.vf_ids_ + off;
    view.cache_positions = i.vf_pos_ + off;
    view.rope_positions = i.vf_rope_ + off;
    view.visible = i.vf_vis_ + off;
    view.parent = i.vf_parent_ + off;
    view.valid_nodes = i.vf_valid_ + sequence;
    return view;
}

void PackDrafter::invalidate_tree16_frame() noexcept {
    Impl& i = *impl_;
    const int seq = i.bound_;
    if (seq >= 0 && seq < kMaxSequences) {
        i.vf_columns_[seq] = 0;
        i.vf_rows_[seq] = 0;
    }
}

void PackDrafter::head_logits_compact(const void* logits_bf16_planar, int rows, int head_rows,
                                      int public_rows, float* logits_f32,
                                      cudaStream_t stream) const {
    const int total = rows * public_rows;
    head_logits_compact_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16_planar), logits_f32, rows, head_rows,
        public_rows);
    check_cuda("compacting the head logits");
}

bool PackDrafter::topk_from_logits(const float* logits_row_major, int rows, int n,
                                   std::int32_t* ids_row_major, float* scores_row_major,
                                   cudaStream_t stream, std::string& err) {
    Impl& i = *impl_;
    try {
        if (rows < 1 || rows > kBlockRowsMax - 1) {
            throw std::runtime_error("draft rows out of range");
        }
        kernels::df2_topk(logits_row_major, n, nullptr, rows, i.topk_scratch_, scores_row_major,
                          ids_row_major, stream);
        check_cuda("reference head top-k");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PackDrafter::ensure_tree16_scratch(int lanes, int columns, int kv_layers,
                                        std::uint64_t lane_bytes, std::uint64_t kv_offset,
                                        std::uint64_t kv_layer_bytes, cudaStream_t stream,
                                        std::string& err) {
    (void) stream;
    Impl& i = *impl_;
    try {
        if (lanes < 1 || lanes > kMaxSequences || columns < 1 || columns > kTree16MaxNodes ||
            kv_layers < 1) {
            throw std::invalid_argument("tree16 scratch: lanes/columns/kv_layers out of range");
        }
        if (lane_bytes == 0 || kv_layer_bytes == 0 ||
            kv_offset > lane_bytes ||
            static_cast<std::uint64_t>(kv_layers) * kv_layer_bytes > lane_bytes - kv_offset) {
            throw std::invalid_argument("tree16 scratch: KV region does not fit lane_bytes");
        }
        const std::uint64_t total = static_cast<std::uint64_t>(lanes) * lane_bytes;
        if (i.tree16_scratch_ != nullptr && i.tree16_scratch_bytes_ >= total) {
            i.tree16_scratch_view_ = {i.tree16_scratch_, lane_bytes, kv_offset, kv_layer_bytes,
                                      lanes, columns, kv_layers};
            return true;
        }
        if (i.tree16_scratch_ != nullptr) {
            cudaFree(i.tree16_scratch_);
            i.tree16_scratch_ = nullptr;
            i.tree16_scratch_bytes_ = 0;
        }
        i.dev(&i.tree16_scratch_, static_cast<std::size_t>(total));
        i.tree16_scratch_bytes_ = total;
        i.tree16_scratch_view_ = {i.tree16_scratch_, lane_bytes, kv_offset, kv_layer_bytes, lanes,
                                  columns, kv_layers};
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

PackDrafter::Tree16ScratchView PackDrafter::tree16_scratch() const { return impl_->tree16_scratch_view_; }

} // namespace ninfer::dflash2
