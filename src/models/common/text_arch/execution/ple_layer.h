#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/common/ple.h"
#include "models/common/text_arch/ple/gpu.h"
#include "models/common/text_arch/ple/prepare.h"
#include "models/common/text_arch/ple/table.h"
#include "ninfer/ops/linear.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::text_arch {

// The PLE contract (geometry, encodings, window, weights) is `models/common/ple.h`'s, so the
// engine drives a `ple::Stage` without naming this family. What stays here is the runtime.
using ple::kPleChannels;
using ple::kPleHistory;
using ple::kPleKernelTaps;
using ple::kPleProjectionRows;
using ple::kPleStreams;
using ple::kPleWidth;
using ple::PleLayerWeights;
using ple::PleStepWindow;
using ple::PleTableRequirement;
using ple::require_supported_ple_table;

// One PLE layer of a Qwen4Exp block: the n-gram embedding arrives already gathered on the Device
// (PleGpuPreparation), and this owner turns it into the layer's residual contribution:
//
//   key/value = projection . E                        (one Linear, 12800 rows)
//   gated, records = ple_gate(key, value, residual)    (per-stream gate, normalized U recorded)
//   residual, normalized = ple_conv_add_norm(...)      (three-tap convolution folded in)
//
// The convolution reads the nine preceding normalized columns of a per-sequence slot pool, so a
// step is two calls: `apply` writes the outputs, `commit` advances each row's history by the
// columns the model accepted. Nothing here allocates per call, reads the Host, or touches CUDA
// graphs: PLE is host-driven (the table is on disk), so a captured graph cannot contain it.
//
// Shapes follow the Op contract exactly. `residual`, `gated` and `normalized` are BF16
// [H,C,T,B]; the projection parent is BF16 [H*C+H, T*B]. Batch rows share tokens but own a
// history slot each. This owner's buffers are sized once at construction from (max_tokens,
// max_batch, slots); a step that exceeds them is refused instead of truncated.
class PleLayerRuntime {
public:
    PleLayerRuntime(const PleLayerWeights&, std::uint32_t max_tokens, std::uint32_t max_batch,
                    std::uint32_t slots);
    ~PleLayerRuntime();
    PleLayerRuntime(const PleLayerRuntime&)            = delete;
    PleLayerRuntime& operator=(const PleLayerRuntime&) = delete;

    // Allocates the cached step scratch for (tokens, batch); no kernels are enqueued.
    void prepare_step(std::uint32_t tokens, std::uint32_t batch);

    // residual := residual + gated + SiLU(conv(history, records)); normalized := Norm(residual).
    // `embedding` is BF16 [H,tokens,batch]; `valid_columns` and `slots` are I32 [batch]. The norm
    // weights belong to the block that consumes `normalized` (the next block's input norm, or the
    // final norm after the last block), so the caller passes them rather than this owner.
    void apply(const Tensor& embedding, Tensor& residual, Tensor& normalized,
               const Tensor& next_norm_weight, float next_epsilon, const Tensor& valid_columns,
               const Tensor& slots, CudaExecutionView execution);
    // Tree-16 verify (task-51): the same gate/linear, but the four-tap convolution reads the
    // records of each node's ancestor chain (df2_tree16_ple_conv_add_norm) instead of the
    // contiguous column prefix. `tree_parents` is Device I32 [tokens*batch] row-major
    // [batch][tokens]: parent[u] in [0,u) for a live node, -1 for the anchor (column 0) and inert
    // tail columns; `valid_columns` is the live node count T per row. Sibling nodes never read
    // each other's records and the persistent history is not touched.
    void apply_tree(const Tensor& embedding, Tensor& residual, Tensor& normalized,
                    const Tensor& next_norm_weight, float next_epsilon,
                    const Tensor& valid_columns, const Tensor& slots, const Tensor& tree_parents,
                    CudaExecutionView execution);

    // Advances each row's nine-column history by its accepted prefix of this step's records.
    // `accepted_columns` is I32 [batch]; `valid_columns` bounds it.
    void commit(const Tensor& accepted_columns, const Tensor& valid_columns, const Tensor& slots,
                CudaExecutionView execution);
    // Tree-16 accept: rewrites each row's nine-column history along the accepted path
    // (df2_tree16_ple_commit_path). `path` is Device I32 [columns, batch] (row-major per row:
    // row*columns + k), `counts` Device I32 [batch] = licensed_count (a + 1), `slots` Device I32
    // [batch]. Only the accepted path's records enter the pool; rejected nodes leave no trace.
    // Must follow the apply of the same tree window (its records and column count are used).
    void commit_path(const Tensor& path, const Tensor& counts, const Tensor& slots,
                     CudaExecutionView execution);

    // Forgets one sequence's history: its nine columns become exact +0. A slot is the identity a
    // resident sequence borrows, so a pool that outlives the sequence that filled it has to be
    // cleared when the identity is handed to another one.
    void reset_slot(std::int32_t slot, CudaExecutionView execution);

    // Intermediates, in the form the Op contract publishes them. The dump paths and the numeric
    // gates read these words instead of re-deriving them, which is the only way a comparison can
    // consume the declared BF16 seams.
    [[nodiscard]] const Tensor& projected() const noexcept { return projection_; }
    [[nodiscard]] const Tensor& gated() const noexcept { return gated_; }
    [[nodiscard]] const Tensor& records() const noexcept { return records_; }
    // The nine-column pool. Writable because a sequence start zeroes it and a checkpoint copies it
    // in or out; the model never scribbles on it between a step and its commit.
    [[nodiscard]] const Tensor& history() const noexcept { return history_; }
    [[nodiscard]] Tensor& history() noexcept { return history_; }

    [[nodiscard]] std::uint32_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::uint32_t max_batch() const noexcept { return max_batch_; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept;

private:
    void ensure_step(std::uint32_t tokens, std::uint32_t batch);
    void apply_impl(const Tensor& embedding, Tensor& residual, Tensor& normalized,
                    const Tensor& next_norm_weight, float next_epsilon,
                    const Tensor& valid_columns, const Tensor& slots, const Tensor* tree_parents,
                    CudaExecutionView execution);
    void require_inputs(const Tensor& embedding, const Tensor& residual, const Tensor& normalized,
                        const Tensor& valid_columns, const Tensor& slots, std::uint32_t tokens,
                        std::uint32_t batch) const;

    PleLayerWeights weights_;
    std::uint32_t max_tokens_;
    std::uint32_t max_batch_;
    std::uint32_t slots_;
    // The shape the step scratch currently holds; zero until the first apply.
    std::uint32_t tokens_ = 0, batch_ = 0;
    std::size_t workspace_bytes_ = 0;
    // Persistent: the nine-column history pool and the records offsets. Never reallocated.
    std::unique_ptr<DeviceArena> state_;
    // One step-shaped arena per (tokens, batch). A decode shape (tokens == 1) is retained for the
    // rest of the run: a captured whole-token graph bakes the addresses of these buffers, so a
    // later eager prefill step must not free the arena the graph names. A wider (prefill) shape
    // keeps one slot and is still replaced shape by shape.
    struct StepScratch {
        std::uint32_t tokens = 0;
        std::uint32_t batch = 0;
        std::unique_ptr<DeviceArena> arena;
        Tensor projection;
        Tensor gated;
        Tensor records;
    };
    std::vector<std::unique_ptr<StepScratch>> step_cache_;
    std::unique_ptr<StepScratch> prefill_step_;
    StepScratch* step_ = nullptr;
    std::unique_ptr<DeviceArena> workspace_;
    Tensor projection_; // BF16 [H*C+H, tokens*batch]
    Tensor gated_;      // BF16 [H,C,tokens,batch]
    Tensor records_;    // BF16 [H*C,tokens,batch]
    Tensor history_;    // BF16 [H*C,9,slots]
    Tensor offsets_;    // I32 [max_batch], the records column every row starts at (always 0)
};


// One text model's PLE: the n-gram table and its Host/Device preparation, plus one
// PleLayerRuntime per text block that carries PLE. This is the model-side owner of everything
// between "the pass knows its token ids" and "the block's four-stream residual is rewritten":
//
//   begin  -> hash, read, upload one window (the table is on disk, so the Host waits here)
//   apply  -> per PLE block, residual += contribution and normalized := Norm(residual)
//   commit -> per PLE block, advance each row's nine-column history by its accepted prefix
//   end    -> retire the window once the consumer stream has passed its last reader
//
// Every buffer is sized at construction; a step wider than the capacity is refused, not
// truncated. There is no per-call allocation and no Host read of Device state.
class PleTextStage final : public ple::Stage {
public:
    // `layers` is indexed by text block and holds an empty entry where that block has no PLE.
    // `slots` is the history pool depth, i.e. the number of sequences that may be resident; a
    // window names each of its rows' slot, so a batch pass advances one row's history per sequence.
    // A window may ask for any T <= max_tokens and B <= max_batch whose T*B is within
    // `options.max_positions`, which is the number of positions the staging buffers hold.
    PleTextStage(const ple::TableSource& table, std::int32_t eos, const DeviceContext& context,
                 std::vector<std::optional<PleLayerWeights>> layers, std::uint32_t max_tokens,
                 std::uint32_t max_batch, std::uint32_t slots, PlePrepareOptions options);
    ~PleTextStage();
    PleTextStage(const PleTextStage&)            = delete;
    PleTextStage& operator=(const PleTextStage&) = delete;

    // Allocates every PLE layer's cached step scratch for (tokens, batch) without running a window.
    void prepare_step(std::uint32_t tokens, std::uint32_t batch);

    // Opens one window. A row's `valid_columns[b]` in [0,tokens] bounds its live columns; every
    // row of a window is prepared even when it rejects all of them (`PlePrepareService` requires
    // at least one live column per sealed window, so an all-zero window is refused here).
    void begin(const PleStepWindow& window, CudaExecutionView execution);
    // Ledger 122: open the window without waiting for it. The preparation worker, its page
    // prefetcher and the Host-to-Device upload then run under whatever the caller does next, and the
    // first `apply` (or `end`) waits for what is left. `apply` must still run before any Device
    // reader of the window, which is why only a pass that opens a window wide enough for the gather
    // to be worth hiding asks for it.
    void begin(const PleStepWindow& window, CudaExecutionView execution, bool defer_ready);
    // residual and normalized are BF16 [H,C,T,B] with this window's T and B; `next_norm` is the
    // norm of the block that consumes `normalized`.
    void apply(std::uint32_t layer, Tensor& residual, Tensor& normalized, const Tensor& next_norm,
               float epsilon, CudaExecutionView execution);
    // Advances each row's history by the window's accepted columns. The passes whose acceptance is
    // their live columns (prefill chunks and the batch prefill rectangle) commit with no argument; a
    // speculative verify rectangle, whose acceptance the verifier decides afterwards, passes the
    // accepted prefix explicitly so unaccepted columns never enter the pool.
    void commit(std::uint32_t layer, CudaExecutionView execution);
    void commit(std::uint32_t layer, const Tensor& accepted, CudaExecutionView execution);
    // Tree-16 accept (eager): commits every PLE block along the accepted path
    // (`path` Device I32 [columns, batch], `counts` Device I32 [batch] = licensed_count a+1, both
    // from df2_tree16_accept_greedy), advances each slot's two-token hash tail along the path,
    // and retires the open tree window. Reads path/counts back to the Host, so it is not
    // capture-safe; a captured tree round stays on the chain verifier.
    void commit_path(const Tensor& path, const Tensor& counts, CudaExecutionView execution) override;
    // Forgets one sequence's nine-column history and its two-token hash tail, so the slot can be
    // handed to a different sequence. No window may be open: the caller resets a slot when the
    // identity that filled it is gone, not while a pass is reading it.
    void reset_slot(std::int32_t slot, CudaExecutionView execution);
    // Advances each slot's two-token hash tail by the prefix the pool just advanced by. The n-gram
    // hash of a window's first token continues from the two tokens before it, so a column the model
    // rejected must not move the tail - which is why this is a commit-time step and not part of
    // `begin`: a verify rectangle's ids include candidates nobody accepted. `accepted` is the Host
    // form of the per-row accepted-column counts; an empty span means "the window's live columns".
    void advance_tail(std::span<const std::uint32_t> accepted);
    ::ninfer::models::ple::PleSlotSnapshot export_slot(std::int32_t slot, CudaExecutionView execution) override;
    void import_slot(std::int32_t slot, const ::ninfer::models::ple::PleSlotSnapshot& snapshot,
                     CudaExecutionView execution) override;

    // The open window's live columns, as the Host counts `begin` was given.
    [[nodiscard]] std::span<const std::uint32_t> window_live() const noexcept {
        return std::span<const std::uint32_t>(window_live_.data(),
                                              static_cast<std::size_t>(batch_));
    }

    [[nodiscard]] std::int32_t window_batch() const noexcept { return batch_; }

    // Retires the open window. Safe to call with no window open.
    void end(CudaExecutionView execution);

    [[nodiscard]] bool open() const noexcept { return ticket_.has_value(); }

    [[nodiscard]] bool has_layer(std::uint32_t layer) const noexcept {
        return layer < layers_.size() && layers_[layer] != nullptr;
    }

    // The open window's Device E, [H,T,B]; empty until begin.
    [[nodiscard]] const Tensor& embedding() const noexcept { return embedding_; }

    // Strata `ple_stage_token`'s fixed `emb_dev`, in ninfer terms: when a captured token body
    // consumes E, `ensure_ready` copies the window's borrowed Device E into a stage-owned buffer
    // and `apply` reads that buffer, so a replayed graph always reads the same address. The copy
    // itself stays outside the captured region (the engine stages the window before it captures
    // or launches the body). Off by default; the host-driven paths keep reading the borrowed E.
    void await_ready(CudaExecutionView execution) override;
    void set_capture_embedding(bool on) noexcept override;
    [[nodiscard]] bool capture_embedding() const noexcept override;

    // One PLE block's last gated value, recorded normalized columns and nine-column pool. The
    // numeric gates and the dump paths read these words instead of re-deriving them.
    [[nodiscard]] const Tensor& gated(std::uint32_t layer) const;
    [[nodiscard]] const Tensor& records(std::uint32_t layer) const;
    [[nodiscard]] const Tensor& history(std::uint32_t layer) const;
    [[nodiscard]] Tensor& history(std::uint32_t layer);

    [[nodiscard]] std::uint32_t max_tokens() const noexcept { return max_tokens_; }

    [[nodiscard]] std::uint32_t max_batch() const noexcept { return max_batch_; }

    [[nodiscard]] std::size_t device_bytes() const noexcept;

private:
    void retire();
    // Blocks until the open window is prepared and uploaded. Idempotent: a window that is already
    // ready costs one branch.
    void ensure_ready(CudaExecutionView execution);

    void require_window(const PleStepWindow& window) const;
    // The window metadata as the Ops' I32 [B] views over the stage's own storage.
    [[nodiscard]] Tensor live_columns() const;
    [[nodiscard]] Tensor slot_rows() const;
    [[nodiscard]] Tensor accepted_columns() const;
    [[nodiscard]] Tensor tree_parent_rows() const;

    std::int32_t eos_;
    std::uint32_t max_tokens_;
    std::uint32_t max_batch_;
    std::uint32_t slots_;
    // Prepared positions, i.e. the largest T*B a window may name (options.max_positions).
    std::uint32_t max_positions_;
    std::vector<std::unique_ptr<PleLayerRuntime>> layers_;
    std::unique_ptr<PleGpuPreparation> gpu_;
    // The window that is open right now, and the one its consumer has released but whose slot the
    // worker may not have reclaimed yet.
    std::optional<PleTicket> ticket_;
    std::optional<PleTicket> retired_;
    Tensor embedding_;         // the open window's Device E, [H,T,B]
    DeviceBuffer live_mask_;   // I32 [max_batch], the open window's live columns
    DeviceBuffer slot_index_;  // I32 [max_batch], the open window's history slots
    DeviceBuffer accept_mask_; // I32 [max_batch], the commit prefix (the valid columns by default)
    // The capture-stable Device E (see set_capture_embedding): allocated on the first ready
    // window when the feature is on, and what `apply` reads from then on.
    bool capture_embedding_on_ = false;
    DeviceBuffer capture_embedding_buffer_;
    Tensor capture_embedding_;
    Device device_;
    // Per-slot hash context: the two tokens preceding each slot's next window, and whether the
    // slot has seen a window at all (a fresh sequence hashes with EOS history).
    std::vector<std::array<std::int32_t, 2>> tail_;
    std::vector<bool> started_;
    // The open window's ids and live columns, kept on the Host because the hash tail advances by
    // the accepted prefix of them at commit time.
    std::vector<std::int32_t> window_ids_;
    // The metadata the Device copies of the open window currently hold. A window that repeats the
    // previous one (every decode step: one live column, the same slot and prefix) then skips the
    // three blocking uploads entirely.
    std::vector<std::uint32_t> uploaded_live_;
    std::vector<std::uint32_t> uploaded_accept_;
    std::vector<std::int32_t> uploaded_slots_;
    bool masks_uploaded_ = false;
    bool masks_uploaded_tree_ = false;
    std::vector<std::uint32_t> window_live_;
    std::vector<std::int32_t> window_slots_;
    // Tree-16 verify window state (empty/false for every chain window). The parent array is the
    // Host copy the hash uses; the Device copy feeds the tree-aware convolution.
    ple::PleHashControls hash_controls_;
    bool tree_active_ = false;
    std::vector<std::int32_t> window_tree_parents_;
    std::vector<std::int32_t> uploaded_tree_parents_;
    DeviceBuffer tree_parent_;
    // The reader counters as of the last window, so one window's share of them can be printed.
    PleReadStats stats_seen_;
    std::int32_t tokens_ = 0, batch_ = 0;
    // Ledger 122: a deferred window's own timeline, so one record still says where its time went.
    bool ready_                              = false;
    double prepared_ms_                       = 0.0;
    std::chrono::steady_clock::time_point window_begin_{};
};


} // namespace ninfer::models::text_arch
