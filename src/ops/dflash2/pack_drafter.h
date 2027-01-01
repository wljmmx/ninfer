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

#include "ops/dflash2/dflash2_tree16.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::dflash2 {

// T16 task-78: NINFER_DF2_TREE16_SINK opt-in parsing for the selector's excluded-tail correction.
// Default OFF: unset/empty/0/false/off/no (case-insensitive for the words) keep the historical
// p_in_top = 1.0 selector behavior; any other non-empty value enables log_z_tail pass-through.
// Host-inline so the A/B switch is testable without a device run.
[[nodiscard]] inline bool tree16_tail_sink_value_enabled(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0' || value[0] == '0') { return false; }
    const auto iequals = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') { ca = static_cast<char>(ca - 'A' + 'a'); }
            if (ca != cb) { return false; }
        }
        return *a == '\0' && *b == '\0';
    };
    return !(iequals(value, "false") || iequals(value, "off") || iequals(value, "no"));
}

[[nodiscard]] inline bool tree16_tail_sink_env_enabled() noexcept {
    return tree16_tail_sink_value_enabled(std::getenv("NINFER_DF2_TREE16_SINK"));
}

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

// Device view of the calibrated Tree-16 plan from the most recent `select_tree16` call. Nodes are
// in best-first selector order (node 0 is the anchor; parent[u] < u). Only the first `nodes` slots
// were written; an admitted node u >= 1 has parent[u] < u, depth[u] in [1, rows] and reach[u] > 0,
// and the selector's sentinel (depth = rows, reach = 0, tok = anchor) fills any remaining slots of
// [1, nodes). Normalize to a `strata::spec::TreePlan16` with
// `strata::spec::tree16_plan_from_selector_slots`. The view is valid until the next selection call
// (and, in a batch, only for the row that just selected; `propose_dflash2_pack` selects row by row).
struct Tree16PlanView {
    int rows  = 0;  ///< selector rows of the call (the k passed to select_tree16, 1..14)
    int nodes = 0;  ///< selector budget written (max_nodes clamped to [2, 16])
    const std::int32_t* tok = nullptr;
    const std::int32_t* parent = nullptr;
    const std::int32_t* depth = nullptr;
    const std::uint32_t* anc_mask = nullptr;
    const float* reach = nullptr;
};

// Host copy of the plan slots, filled by `read_tree16_plan` (diagnostics/probe/tests). A plain
// value type: no pointers into device memory survive the readback.
struct Tree16HostPlan {
    int rows  = 0;
    int nodes = 0;
    std::int32_t tok[16] = {};
    std::int32_t parent[16] = {};
    std::int32_t depth[16] = {};
    std::uint32_t anc_mask[16] = {};
    float reach[16] = {};
};

// Device view of the per-lane Tree-16 verify frame built by `build_tree16_verify_frame` (T16-C).
// One column per tree node in best-first order (column 0 = anchor). `columns` is the verify width
// the row asks for; `valid_nodes` is a device I32 [1] holding T (the live node count, which is the
// row's valid_columns). `ids`, `cache_positions` (= base + depth, not monotone in column order),
// `rope_positions` (= rope base + depth), `visible` and `parent` are device arrays of `columns`
// entries; `visible[u]` is the in-tree attention band (bit c set iff column c is an ancestor of u
// or u itself; tail columns 0). `parent[u]` is the best-first plan parent (-1 for the anchor and
// the inert tail; parent < u for every live node); the greedy tree accept
// (kernels::df2_tree16_accept_greedy, T16-D/E) consumes it. Committed context before the base
// position is outside the band.
struct Tree16VerifyFrameView {
    int rows = 0;
    int columns = 0;
    const std::int32_t* ids = nullptr;
    const std::int32_t* cache_positions = nullptr;
    const std::int32_t* rope_positions = nullptr;
    const std::uint32_t* visible = nullptr;
    const std::int32_t* parent = nullptr;
    const std::int32_t* valid_nodes = nullptr;
};

// Process-cached operator switch for the experimental Tree-16 drafter path: true when
// NINFER_DF2_TREE16_CAL (or the upstream alias STRATA_DF2_TREE16_CAL) is truthy, default true
// (task-63; an explicit 0/false disables it and repeatable mode pins it off).
// See dflash2_tree16.h. Nothing changes when this is false.
[[nodiscard]] bool tree16_enabled();

class PackDrafter {
public:
    // The pack's trained block is eight rows (anchor + seven masks); the engine also runs a true
    // sixteen-row block (anchor + fifteen masks) on it, which the causal own-key mask makes a strict
    // extension: rows 0..7 cannot see rows 8..15. `kBlockRowsMax` is the widest block this driver
    // runs; a request of width > 7 uses it, wider than 7 drafts cannot come from the trained block.
    static constexpr int kBlockRowsMax = 16;
    static constexpr int kMaxSequences  = 8;
    // Tree-16 selector contract (Strata v0.2.47 b2f155e9c): candidate rows k in [1, 14], node budget
    // in [2, 16] including the anchor. A wider k (15 drafts) is outside the selector's domain and
    // stays on the chain path.
    static constexpr int kTree16MaxRows  = 14;
    static constexpr int kTree16MaxNodes = 16;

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

    // Tree-16 selector (T16-B, experimental): the calibrated best-first selector over the same k
    // top-16 rows / candidate ids / codebooks that `select` walks linearly. Stores the plan on the
    // drafter (see tree16_plan / read_tree16_plan) instead of producing a draft chain: ninfer's
    // verify/accept stack is still chain-shaped (T16-C..F), so the caller keeps verifying the chain
    // drafts and this is the plan-acquisition half. `max_nodes` is clamped to [2, 16]; k must be in
    // [1, 14] (`kTree16MaxRows`). Returns false with `err` set on any failure. Does not touch the
    // drafts/proposal_q written by select().
    // T16 task-78: `log_z_tail` (optional, FP32 [k], same column order as unary_scores) is the
    // per-column excluded-tail log partition from the head's top-k; when non-null the selector
    // scales each row's top-16 mass by P(top-16) = Z_top / (Z_top + exp(log_z_tail)) instead of
    // normalising the top-16 to 1.0. nullptr keeps the pre-task-78 p_in_top = 1.0 behavior; the
    // callers gate it behind NINFER_DF2_TREE16_SINK (default off).
    bool select_tree16(const float* unary_scores, const std::int32_t* unary_ids, int k,
                       const std::int32_t* anchor_tok, int max_nodes, cudaStream_t stream,
                       std::string& err, bool row_major_inputs = false,
                       strata::spec::Df2Tree16CalParams params = {},
                       const float* log_z_tail = nullptr);

    // Device-resident plan of the most recent select_tree16() call (all-null / zero before the
    // first successful call).
    [[nodiscard]] Tree16PlanView tree16_plan() const;

    // Copies the slots of the most recent select_tree16() call to the host and synchronizes
    // `stream`. Intended for diagnostics, the NINFER_DF2_TREE16_PROBE dump and tests; not a hot-path
    // readback.
    bool read_tree16_plan(Tree16HostPlan& out, cudaStream_t stream, std::string& err) const;

    // T16-C: materialise the Tree-16 verify frame for the currently bound sequence from the most
    // recent select_tree16() plan: ids, cache positions (base + depth; non-monotone in column
    // order), rope positions (rope base + depth), the per-column ancestor visibility band, and the
    // live node count. `base_position` is device I32 [1] (the row's execution frontier);
    // `base_rope_position` is device I32 [1] (the row's target RoPE position at column 0) or null to
    // reuse the cache base. `max_columns` is the verify width (clamped to [1, 16]; normally k + 1);
    // the frame is stored per engine lane, so a batched Forward keeps one frame per row. Requires a
    // successful select_tree16(). Does not alter the chain verify path: tree attention/state/
    // accept are the T16-C..E gaps in docs/maintainer/dflash2-tree16-t16c-verify-frame.md.
    // T16 task-81 (EV width clipping): `max_columns` remains the verify rectangle width (the
    // Finish readiness contract requires frame.columns == width); optional `node_limit` (0 =
    // historical full plan) caps the number of live plan nodes materialised into the frame, so an
    // EV-chosen T < width gets T live nodes plus inert tail columns [T, width).
    // T16 task-87 (opt-in verify trim, NINFER_DF2_TREE16_TRIM): on a trim round the caller passes
    // `max_columns = node_limit = T` (the EV-chosen width, 2 <= T < width) so the frame itself has
    // columns = T and valid_nodes = T with no inert tail; Finish then runs the whole target verify
    // at W = T columns. Non-trim rounds keep max_columns = width and node_limit = EV width.
    bool build_tree16_verify_frame(const std::int32_t* base_position,
                                   const std::int32_t* base_rope_position, int max_columns,
                                   cudaStream_t stream, std::string& err, int node_limit = 0);

    // Device view of the frame built for `sequence` (all-null / zero when none was built).
    [[nodiscard]] Tree16VerifyFrameView tree16_verify_frame(int sequence) const;

    // T16 task-67: mark the bound lane's verify frame as not built for the current round. The
    // DFlash2 proposal calls this when it skipped `select_tree16` (round cannot be tree-eligible),
    // so Finish's `frame.columns == width` check rejects the lane instead of reading a frame left
    // over from a previous round. Host-only; no device work.
    void invalidate_tree16_frame() noexcept;

    // Tree verify VRAM scratch (default off: nothing is allocated until the tree path is active).
    // `lane_bytes` is the exact plan_tree16_state total for one lane (KV + GDN + PLE), `kv_offset`
    // its KV region offset, `kv_layer_bytes` one attention layer's K/V columns and `kv_layers` the
    // number of attention layers kept live until accept. The base is a single cudaMalloc'd VRAM
    // block (VRAM-only; no host/SSD backing) of lanes * lane_bytes bytes.
    struct Tree16ScratchView {
        void* base = nullptr;
        std::uint64_t lane_bytes = 0;
        std::uint64_t kv_offset = 0;
        std::uint64_t kv_layer_bytes = 0;
        int lanes = 0;
        int columns = 0;
        int kv_layers = 0;
    };
    bool ensure_tree16_scratch(int lanes, int columns, int kv_layers, std::uint64_t lane_bytes,
                               std::uint64_t kv_offset, std::uint64_t kv_layer_bytes,
                               cudaStream_t stream, std::string& err);
    [[nodiscard]] Tree16ScratchView tree16_scratch() const;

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
