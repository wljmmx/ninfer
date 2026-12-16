// The pack-native DFlash2 drafter: a vendored port of Strata's `core/dflash2.cpp` +
// `kernels/cuda/dflash2.cu` (origin/main, engine 0.1.79) that reads the DF2P v1 pack the Qwen4
// artifact carries as `resource/dflash2/pack`.
//
// It is self-contained on purpose: the pack holds its own tiled Q8_0/Q4_0 matrices and the drafter's
// kernels tile/consume them, so this path shares no weight representation with the parameter-based
// DFlash2 drafter (the Flash-Next one). The engine keeps its own speculative machinery (masked block
// prep, target verification, accept/commit); only the drafter's mathematics comes from upstream:
//
//   context  the target's hidden-state taps -> fc -> hidden_norm -> per-layer K/V -> the K/V ring
//   block    8 rows (anchor + 7 masks) -> 5 layers of conv / q-k-v / windowed attention / o / conv /
//            MLP, with the reference's causal own-key mask for the Qwen4 generation
//   select   the head's top-16 comes from our own `linear_topk` (the target's Q8/Q5 head); the
//            pack's selector codebooks then walk left to right exactly as upstream `df2_select`
//
// Multi-sequence lanes: each engine lane binds its own drafter sequence (state, epoch, tag array and
// K/V rings). Scratch buffers are shared by the sequential calls; only per-sequence state and rings
// are replicated, allocated lazily on first bind. The CLI/bench path uses sequence 0.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::dflash2 {

// The pack's own index (`cfg ...` lines), validated the way upstream `load()` validates it.
struct Geometry {
    int hidden       = 0;   ///< N
    int layers       = 0;   ///< L
    int q_heads      = 0;   ///< NH
    int kv_heads     = 0;   ///< NKV
    int head_dim     = 0;   ///< HD (128)
    int intermediate = 0;   ///< I
    int window       = 0;   ///< sliding window
    int group        = 0;   ///< dynamic-convolution group width
    int rank         = 0;   ///< selector rank (256)
    int top_k        = 0;   ///< selector candidates (16)
    int block        = 0;   ///< block rows (8)
    int mask_token   = -1;  ///< the block's mask token id
    std::int64_t vocab = 0; ///< target/draft vocabulary rows
    std::vector<int> taps;  ///< target tap layer ids (pack order)
    float rope_theta  = 0.0f;
    float eps         = 0.0f;
    bool q4           = false;  ///< the matrices are the Q4_0 pack

    [[nodiscard]] int conv_stride() const { return 4 * hidden / group; }
    [[nodiscard]] int taps_width() const {
        return static_cast<int>(taps.size()) * hidden;
    }
};

class PackDrafter {
public:
    // The pack's trained block is eight rows (anchor + seven masks); the engine also runs a true
    // sixteen-row block (anchor + fifteen masks) on it, which the causal own-key mask makes a strict
    // extension: rows 0..7 cannot see rows 8..15. `kBlockRowsMax` is the widest block this driver
    // runs; a request of width > 7 uses it, wider than 7 drafts cannot come from the trained block.
    static constexpr int kBlockRowsMax = 16;
    static constexpr int kMaxSequences  = 8;

    PackDrafter();
    ~PackDrafter();
    PackDrafter(const PackDrafter&)            = delete;
    PackDrafter& operator=(const PackDrafter&) = delete;

    // Parses the DF2P v1 pack bytes and uploads every matrix (tiling the GGUF blocks on the way) to
    // the device. `pack` may be released when this returns.
    bool load(std::span<const std::byte> pack, int device, cudaStream_t stream, std::string& err);

    [[nodiscard]] const Geometry& geometry() const;

    // A new request: bumps the ring epoch and clears the tags so stale slots are invisible.
    void begin_request(cudaStream_t stream);

    // Select the sequence state used by the following context/begin_request/block/select calls.
    // Sequence indices are engine lanes in [0, kMaxSequences); rings are allocated lazily.
    bool bind_sequence(int sequence, cudaStream_t stream, std::string& err);

    // The context update: n rows of target taps (our sink layout: BF16 [taps*hidden, n], hidden-dim
    // fastest) at the absolute positions `positions` (device I32 [n]). Rows older than the ring are
    // skipped. Runs on `stream`; nothing is synchronized.
    bool context(const void* taps_bf16, const std::int32_t* positions, int n, cudaStream_t stream,
                 std::string& err);

    // The block's input ids (anchor, then block-1 masks into `ids`, device I32 [rows]).
    void block_ids(const std::int32_t* anchor_tok, int mask_token, std::int32_t* ids, int rows,
                   cudaStream_t stream) const;

    // The block forward for the anchor token at its own position `block_pos0` (device I32 [1], the
    // value our proposal positions row 0 holds: the last committed token's position). `embedded_bf16`
    // holds `rows` block rows' embeddings (BF16 [hidden, rows], our residual layout); `rows` is 8
    // (the pack's trained block) or 16 (anchor + fifteen masks, not attempted by the reference).
    // After this the final-normed rows are at `final_rows()`.
    bool block(const std::int32_t* anchor_tok, const std::int32_t* block_pos0, int mask_token,
               const void* embedded_bf16, int rows, cudaStream_t stream, std::string& err);

    // The block's final-normed hidden rows, device FP32 [block][hidden]; row r is the block row at
    // position block_pos0 + r; rows 1..block-1 are the mask rows the head reads.
    [[nodiscard]] const float* final_rows() const;

    // Copies mask rows 1..k of the final-normed hidden into our head's input layout:
    // BF16 [hidden, k] (hidden-dim fastest).
    void normed_to_head_input(void* head_input_bf16, int k, cudaStream_t stream) const;

    // The selector: `unary_scores` / `unary_ids` are our linear_topk's outputs, candidate-fastest
    // FP32/I32 [top_k, k]. Writes the k picked token ids to `drafts` (device I32 [k]) and, when
    // `proposal_q` is non-null, the one-hot proposal distribution our accept op expects
    // (FP32 [top_k, k], candidate-fastest).
    bool select(const float* unary_scores, const std::int32_t* unary_ids, int k,
                const std::int32_t* anchor_tok, std::int32_t* drafts, float* proposal_q,
                cudaStream_t stream, std::string& err, bool row_major_inputs = false);

    // The reference's head/top-k shape for an A/B: FP32 row-major [rows][n] logits and the vendored
    // reference `df2_topk`, writing row-major [rows][top_k] values and token ids.
    bool topk_from_logits(const float* logits_row_major, int rows, int n,
                          std::int32_t* ids_row_major, float* scores_row_major,
                          cudaStream_t stream, std::string& err);

    // The engine's planar BF16 head logits ([head_rows][rows]) compressed to the reference top-k's
    // row-major FP32 [rows][public_rows] domain (rows of the head past the public domain dropped).
    void head_logits_compact(const void* logits_bf16_planar, int rows, int head_rows,
                             int public_rows, float* logits_f32, cudaStream_t stream) const;

    // Deterministic filler proposals for the columns of a requested draft window wider than the
    // block's seven mask rows: candidate slot r holds token r, the proposal entry is one-hot at slot
    // 0 and the draft token is 0. Such a column is verified like any other but carries no real
    // proposal, so it cannot accept except where the target's own argmax happens to be token 0.
    void fill_columns(std::int32_t* candidates, float* proposal_q, std::int32_t* drafts, int first,
                      int total, cudaStream_t stream) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::dflash2
