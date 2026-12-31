#pragma once
#include "models/common/text_arch/program/internal.h"


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_moe.h"
#include "models/common/text_arch/state/decoder_state.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"
#include "models/common/text_arch/program/round_buffers.h"
#include "models/common/text_arch/execution/kv_host_split_mirror.h"
#include "models/common/text_arch/execution/workspace.h"
#include "models/common/text_arch/execution/tree16_verify.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::ple {
// The model-side PLE stage (table window, gate, convolution, history). Declared here so this
// header stays free of the family that implements it.
class Stage;
} // namespace ninfer::models::ple

namespace ninfer::models::text_arch::detail {
// The Program's PLE state: the table window, the per-lane nine-column history and the hash tails.
// It outlives every pass, so a TextContext borrows it instead of building one.
class PleProgramState;
} // namespace ninfer::models::text_arch::detail


namespace ninfer::models::text_arch::execution {

using Phase = text_arch::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    runtime::ExecutionTiming timing;
    // task-29: this chunk ran the opt-in last-layer state-only path, so `prefill_hidden` was not
    // published and the Program must not copy it into `sequence.tail_hidden`.
    bool last_layer_pruned = false;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    // Whether the DFlash2 sink actually reads this layer. Only target layers need hc_tap_publish's
    // low-rank HC fold; capture_layer already ignores the rest.
    [[nodiscard]] bool wants_layer(int layer) const noexcept;
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);
};

class VisionPrefillSession;

class TextContext {
public:
    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                text_arch::PagedKVCacheView kv, LinearAttentionStatePool& state,
                text_arch::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                text_arch::PagedKVCacheView mtp_kv           = text_arch::PagedKVCacheView(),
                const text_arch::PagedKVCache* batch_text_kv = nullptr,
                const text_arch::PagedKVCache* batch_mtp_kv  = nullptr,
                text_arch::detail::PleProgramState* ple      = nullptr);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_mtp_tier0_active(bool active) noexcept { mtp_tier0_active_ = active; }

    void set_rope_delta(std::int32_t delta) noexcept { rope_delta_ = delta; }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    void set_prefill_gpu_timer(CudaEventTimer* timer) noexcept { prefill_gpu_timer_ = timer; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    // The second prefill outlet: the head's `hidden`-wide sample, published when the caller needs the
    // per-position block output rather than the continuation frame. `prefill_hidden` stays the
    // four-stream frame (`frame_width` = count*hidden) because MTP's next step consumes that; a
    // scoring pass reads this instead of reinterpreting the frame. Null keeps every generation pass
    // on the old allocation (a scratch sample) bit for bit.
    void set_head_sample_output(Tensor* output) noexcept { head_sample_output_ = output; }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    // The lane whose n-gram history this pass continues. A PLE window names its row's slot, and a
    // slot is the lane: the identity a resident sequence holds for its whole life, unlike the
    // physical StateImage slot it reads through. Multi-row passes carry one lane per row instead
    // (the verify rectangle's frame and the merged prefill's pass).
    void set_ple_lane(std::int32_t lane) noexcept { ple_lane_ = lane; }
    // The rows of a multi-row decode, one lane each. The span borrows the caller's Host array for
    // the duration of the call; a single-row pass keeps set_ple_lane and never reads it.
    void set_ple_lanes(std::span<const std::int32_t> lanes) noexcept { ple_lanes_ = lanes; }


    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);
    // T16 next increment: bind the per-row dense tree verify frame for one verify pass (null = chain
    // rectangle). The span/pointers borrow the caller's storage for the duration of the pass.
    void set_tree16_attention(const Tree16AttentionBinding* binding) noexcept {
        tree16_attention_ = binding;
    }

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    void set_qsa_table_row_host(std::int32_t row) noexcept { qsa_table_row_host_ = row; }
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const text_arch::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const text_arch::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, std::span<const std::int32_t> host_ids,
                               std::span<const std::int32_t> host_cache_positions,
                               std::span<const std::int32_t> host_kv_table_rows,
                               const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits, const Tensor* loop_cd_flags = nullptr);
    // `row_masks` is the round's bitmap for each row - always bound, since an unconstrained row
    // carries an all-ones block refreshed every round - and `mask_positions` the number of grammar
    // positions each block holds (`draft_window + 1`).
    // The verify rectangle's columns are laid out row-major by sequence (column `row * width +
    // position`), which is the bitmap's own layout, so the whole rectangle is argmaxed under it:
    // the token the acceptance kernel reads as the bonus is a column of that rectangle like any
    // other, and a plain argmax would answer it with a token the request's grammar forbids
    // (measured 2026-11-21: a JSON-schema request committed token 0, `!`). An unconstrained row's
    // all-ones block makes that the plain argmax bit for bit.
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             std::span<const std::int32_t> ple_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens,
                             std::span<const ops::SamplingMask> row_masks,
                             std::int32_t mask_positions,
                             std::span<const std::int32_t> host_cache_positions = {},
                             std::span<const std::int32_t> host_valid_columns   = {},
                             std::span<const std::int32_t> host_table_rows      = {},
                             const Tensor* linear_state_destination_slots = nullptr,
                             const Tensor* loop_cd_flags                  = nullptr);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             std::span<const std::int32_t> ple_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens, DFlashFeatureSink& sink,
                             std::span<const ops::SamplingMask> row_masks,
                             std::int32_t mask_positions,
                             std::span<const std::int32_t> host_cache_positions = {},
                             std::span<const std::int32_t> host_valid_columns   = {},
                             std::span<const std::int32_t> host_table_rows      = {},
                             const Tensor* linear_state_destination_slots = nullptr,
                             const Tensor* loop_cd_flags                  = nullptr);
    // Qwen4Exp PLE after a verify rectangle: the window was opened over every candidate column and
    // the layer applied to all of them (the verifier needs each column's logits), but the nine-column
    // history may only advance by the prefix the verifier accepted. `accepted_columns` is the same
    // I32 [batch] the acceptance op publishes, and each accepted value must not exceed that row's
    // live columns. Without this call the next pass refuses to open a PLE window instead of running
    // a history that silently skipped the round.
    void ple_commit_verify(const Tensor& accepted_columns);
    // Q67/S1: one merged prefill pass. Same per-row bindings the verify path uses - per-row KV table
    // rows, per-row positions, per-row valid columns, per-row state slots - which is what keeps the
    // rows block-diagonal without a mask: row i only ever reads KV row i. Host spans are copied in
    // here so the caller only builds plain arrays; `logits` is [vocab, batch] and `tokens` is
    // [batch], one column per row, the row's last valid token, because prefill only needs that one.
    // The logits tensor this needs is allocated inside, after the workspace reset, and only the
    // resulting tokens come back: a caller-owned [vocab, batch] tensor would be freed by the reset.
    void prefill_batch(std::span<const std::int32_t> ids, std::span<const std::int32_t> positions,
                       std::span<const std::int32_t> rope_positions,
                       std::span<const std::int32_t> valid_columns,
                       std::span<const std::int32_t> kv_table_rows,
                       std::span<const std::int32_t> state_source_slots,
                       std::span<const std::int32_t> state_destination_slots,
                       std::span<const std::int32_t> ple_slots, std::int32_t width,
                       std::int32_t batch, ops::CausalAttentionExecutionEnvelope envelope,
                       std::span<std::int32_t> next_tokens,
                       std::span<Tensor* const> tail_hidden_rows,
                       DFlashFeatureSink* dflash_sink = nullptr,
                       std::function<void(const Tensor&, const Tensor&, const Tensor&)>
                           dflash_consume = {},
                       std::span<const float> loop_cd_flags = {});
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden, Tensor* conditioning = nullptr);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    // `mask` carries one constraint bitmap per proposal column. When set, the top-k candidates are
    // taken from a masked copy of the logits so a constrained request never proposes a token the
    // verifier is bound to reject.
    void mtp_propose_topk(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                          Tensor* candidate_ids, Tensor* proposal_q, std::int32_t top_k,
                          ops::SamplingMask mask = {});
    // `mask_column` selects the draft-position column of a per-position constraint bitmap, and
    // `mask_window_words` is the distance between two batch rows' windows. The bitmap is laid out
    // per (row, position), so a single draft row is addressed by stepping one window; without it a
    // multi-row batch would mask row b with row b-1's later column.
    void mtp_propose_topk_strided(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                                  Tensor& candidate_ids, Tensor& proposal_q, std::int32_t top_k,
                                  std::int32_t column_stride, ops::SamplingMask mask = {},
                                  std::int32_t mask_column = 0,
                                  std::int32_t mask_window_words = 0);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr,
                           Tensor* conditioning                 = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token,
                             ops::SamplingMask mask = {}, Tensor* conditioning = nullptr);
private:
    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    // A mixer reads its activation from `normalized` when the block's four-stream correction has
    // already produced it, and leaves the residual to that correction. Otherwise it normalizes the
    // residual in `x` itself and adds its output back into it.
    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase,
                  const Tensor* normalized = nullptr);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase,
                 const Tensor* normalized = nullptr);
    // Qwen4Exp's indexed mixer: the same Q/K/V/gate projection the dense mixer runs plus the two
    // indexer matrices, then prepare (the only writer of both caches), the indexer's block
    // selection, and the sparse GQA read. `state_only` is task-29's opt-in last-layer path: the
    // projection, prepare and tail_extract state writes run unchanged and the indexer/selection/
    // sparse-GQA/output-projection work after them is skipped (the chunk's hidden has no consumer).
    void qsa_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase,
                 const Tensor* normalized = nullptr, bool state_only = false);
    [[nodiscard]] ops::QsaTailStateView qsa_tail_view(int index, const Tensor& slots) const;
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints, int layer,
                  const Tensor* normalized = nullptr);
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;

    // Qwen4Exp's four-stream residual: the embedding is expanded once, every block folds its
    // normalized view to a single stream, and the correction splits the product back out.
    [[nodiscard]] bool hc_enabled() const noexcept { return final_hc_ != nullptr; }
    void hc_stem(Tensor& embedding, std::int32_t tokens);
    void hc_mix_into(const HcParameters& weights, std::int32_t tokens);
    // What a one-stream target hands its drafter is the block's raw residual, not the normalized
    // view this family's own attention consumes; the four-stream family has no single residual, so
    // this folds the post-FFN four-stream residual through the block's own rank pair and leaves it
    // in `hc_.input`, which no later step of this block reads.
    void hc_tap_publish(std::size_t layer, std::int32_t tokens);
    void hc_combine(const Tensor& product, const Tensor& norm_weight, std::int32_t tokens);
    // NINFER_HC_FUSED: the update+norm deferred into the next Block-form mix (the
    // fused pair), flushed here when anything else reads the residual next.
    void hc_flush_pending();

    // Loop forward scratch (only allocated when a loop adapter is loaded and the runtime bypass is
    // off). R is the four-stream residual as fp32 [tokens, hc*width]; it is the same element order
    // the HC residual already has, so capture/apply are plain dtype conversions.
    // gated_workspace per-target LoRA hooks: the (pass, layer) of the step run_layers is currently
    // executing. The mixer helpers (gdn_mix / qsa_mix / attn_mix / ffn) apply the adapter's
    // per-target LoRAs at their projection sites while this is armed; a dual-coda adapter never
    // arms it (its format has only the block-output kAttn/kMlp hooks, applied in run_layers).
    bool loop_hook_active_ = false;
    std::int32_t loop_hook_pass_ = 0;
    // The Loop schedule pass of the step run_one_layer is executing (0 for stock/bypass steps).
    // Unlike loop_hook_pass_ this is armed for every adapter format (dual-coda included) and is
    // what the replay-record writers select the pass's record bank with.
    std::int32_t loop_pass_index_ = 0;
    std::int64_t loop_hook_layer_ = -1;
    /// The per-mixer-kind compact index run_layers passes to gdn_mix/qsa_mix/attn_mix (their
    /// `gidx`/`fidx` argument): the hook tests compare that argument against this, while the LoRA
    /// lookup uses the physical layer in loop_hook_layer_.
    std::int32_t loop_hook_compact_ = -1;
    bool loop_scratch_resize(std::int32_t tokens);
    void loop_capture_residual(float* dst, std::int32_t tokens);
    void loop_apply_residual(const float* src, std::int32_t tokens);
    /// Non-HC (qwen3_5 dense) models have a single bf16 residual stream `x`; HC models use
    /// hc_.residual. run_layers records x's data pointer for the scratch conversions.
    void* loop_plain_residual_ = nullptr;
    float* loop_anchor_ = nullptr;
    float* loop_mprev_  = nullptr;
    float* loop_work_   = nullptr;
    std::int32_t loop_scratch_rows_ = 0;
    // Loop adapter (opt-in, T>=2): per-lane recurrent-pass bindings, derived from the pass's own
    // active ingress (never a constant): state slot = base + pass * (state pool slots / T) and KV
    // table row = lane row + pass * max_concurrency, both computed on Device by the position
    // offset op so a captured step replays the values of the batch it actually holds. The host
    // row/slot mirrors feed qsa_layer's host-driven demand branch.
    bool loop_prepare_pass_bindings(int pass);
    Tensor loop_pass_src_slots_{};
    Tensor loop_pass_dst_slots_{};
    Tensor loop_pass_kv_rows_{};
    std::int32_t loop_pass_bindings_pass_ = 0;
    std::int32_t loop_pass_scalar_src_    = 0;
    std::int32_t loop_pass_scalar_dst_    = 0;
    std::int32_t loop_base_source_slot_   = 0;
    std::int32_t loop_base_destination_slot_ = 0;
    std::array<std::int32_t, kMaximumConcurrency> loop_pass_host_rows_{};
    std::array<std::int32_t, kMaximumConcurrency> loop_pass_host_src_slots_{};
    std::array<std::int32_t, kMaximumConcurrency> loop_pass_host_dst_slots_{};
    std::int32_t loop_pass_host_count_ = 0;
    std::int32_t loop_scratch_hd_   = 0;
    // The last hidden the head reads: the final correction's fold, or the plain final norm.
    void final_hidden(Tensor& x, Tensor& out, std::int32_t tokens);
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  const Tensor& linear_state_source_slots,
                                  std::span<const std::int32_t> ple_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
  Tensor& logits, Tensor& target_tokens, Tap& tap,
  std::span<const ops::SamplingMask> row_masks,
  std::int32_t mask_positions,
  std::span<const std::int32_t> host_cache_positions = {},
  std::span<const std::int32_t> host_valid_columns   = {},
  std::span<const std::int32_t> host_table_rows      = {},
  const Tensor* linear_state_destination_slots = nullptr,
  const Tensor* loop_cd_flags                  = nullptr);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    // Qwen4Exp's four-stream draft head: the stem builds the block's initial four-stream residual
    // from the target's pre-final-mixer residual, the tail runs the block's two corrections and the
    // head's fold. `conditioning` receives the residual the NEXT draft step conditions on, which is
    // the pre-final-mixer residual rather than the head's 2560-wide sample.
    [[nodiscard]] bool mtp_hc() const noexcept {
        return mtp_ != nullptr && mtp_->final_hc.has_value();
    }
    // Width of the continuation frame every pass publishes, independent of whether a draft head is
    // loaded: the round buffers and the state image are sized from the config, and the frame is the
    // model's pre-final-mixer residual whenever the residual has four streams.
    [[nodiscard]] std::uint32_t mtp_frame_width() const noexcept {
        return config_.hc ? static_cast<std::uint32_t>(
                                config_.hc->stream_width(config_.hidden_size))
                          : config_.hidden_size;
    }
    void mtp_hc_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                     workspace::MtpHcRoots& roots);
    void mtp_hc_tail(workspace::MtpHcRoots& roots, const Tensor& positions,
                     const Tensor& rope_positions,
                     ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                     Tensor* conditioning);
    // QSA prepare parameters for the MTP draft layer. The Qwen4 MTP sidecar stores raw norm
    // gammas (`MtpWeights::norm_unit_offset=false`); passing that convention is mandatory or
    // the QSA prepare kernel silently adds 1 to every indexer norm weight.
    [[nodiscard]] ops::QsaPrepareParameters mtp_qsa_prepare_parameters() const;
    // Raw index q/k projection for the MTP QSA state. The prepared (norm/RoPE) form is produced
    // later by qsa_prepare; this helper mirrors the two indexer matrices from the same
    // post-input-norm draft activation the main projection consumes.
    [[nodiscard]] workspace::MtpIndexProjectionRoots
    mtp_qsa_index_projection(const Tensor& input, std::int32_t tokens);
    // Full MTP own-QSA attention for a [width,batch] rectangle: project index q/k, prepare the
    // MTP main/index/tail cache, select blocks with qsa_indexer, read with qsa_sparse_gqa, then
    // commit the accepted prefix tail with qsa_tail_extract. Returns the already-gated attention
    // [query_width, width*batch]. Requires the MTP QSA pass metadata bound by the caller.
    [[nodiscard]] Tensor mtp_qsa_attention(const Tensor& input, const Tensor& q_flat,
                                           const Tensor& gate_flat, const Tensor& k_flat,
                                           const Tensor& v_flat, const Tensor& positions,
                                           const Tensor& rope_positions,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           std::int32_t width, std::int32_t batch);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          Tensor* conditioning, const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* conditioning, Tensor* logits,
                           Tensor* draft_token);
    // `mask` carries one constraint bitmap per proposal position (stride apart). When it is null the
    // proposal is a plain argmax; when it is set the proposal is drawn greedily through the sampling
    // op, which excludes forbidden vocabulary rows, so a constrained request does not propose
    // tokens the verifier must always reject.
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                         ops::SamplingMask mask = {});

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    text_arch::PagedKVCacheView kv_;
    text_arch::PagedKVCacheView mtp_kv_;
    const text_arch::PagedKVCache* batch_text_kv_ = nullptr;
    const text_arch::PagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool& state_;
    text_arch::RoundState& io_;
    Tensor& prefill_hidden_;
    // Borrowed from Program; every measured chunk retires before this pair is reused.
    CudaEventTimer* prefill_gpu_timer_ = nullptr;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const Tensor* active_loop_cd_flags_                                            = nullptr;
    // QSA per-pass metadata: the row's live columns, the record base (`positions[0,b]`) and the
    // record offset this call writes from. Bound by every pass entry point beside the GDN slots,
    // because a QSA layer takes them from the pass rather than reading device state on the host.
    const Tensor* active_qsa_columns_                                              = nullptr;
    const Tensor* active_qsa_base_positions_                                       = nullptr;
    // This pass's host-known max(p+1); 0 means unknown (decode, captured bodies) and the QSA
    // envelope falls back to the resolved capacity.
    std::int32_t active_qsa_visible_tokens_                                        = 0;
    const Tensor* active_qsa_offsets_                                              = nullptr;
    // A single-lane pass publishes its two host slot integers here, so every pass hands the QSA
    // tail state its slots the same way it hands the GDN state its own.
    const Tensor* active_qsa_source_slots_                                         = nullptr;
    const Tensor* active_qsa_destination_slots_                                    = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                     = 0;
    // Host mirrors of the batch bindings, for the merged prefill pass's per-row host loop: the GDN
    // conv split slices each row's columns and state slots on the host (the pass is never graph
    // captured), which the device selector tensors alone cannot express.
    std::span<const std::int32_t> active_linear_state_source_slots_host_{};
    std::span<const std::int32_t> active_linear_state_destination_slots_host_{};
    std::span<const std::int32_t> active_valid_columns_host_{};
    // Ordinary decode's host ingress already carries this batch's cache positions; expose it for
    // QSA host-tier conservative pre-pin without a per-layer device readback.
    std::span<const std::int32_t> active_qsa_positions_host_{};
    std::span<const std::int32_t> active_qsa_table_rows_host_{};
    std::int32_t qsa_table_row_host_ = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    // The head's `hidden`-wide sample outlet of a prefill chunk (see set_head_sample_output).
    Tensor* head_sample_output_               = nullptr;
    // task-29: set for one ordinary single-lane prefill chunk whose last layer runs the state-only
    // path; run_layers reads it only for the last block and resets it with the chunk's scope.
    bool prune_last_layer_                    = false;
    std::uint32_t mtp_proposal_extent_        = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const HcParameters* final_hc_               = nullptr;
    // Qwen4Exp's n-gram embedding, when the model carries it. The stage itself belongs to the
    // Program (detail::PleProgramState): its nine-column history and hash tails are sequence state,
    // so this pass borrows it and only the pass's own window bookkeeping lives beside it. A PLE
    // block that runs with no window is refused in run_layers instead of quietly skipping the layer.
    text_arch::detail::PleProgramState* ple_ = nullptr;
    // The lane this pass's window names. Multi-row passes name one lane per row instead.
    std::int32_t ple_lane_ = 0;
    std::span<const std::int32_t> ple_lanes_{};
    // The live four-stream state of the current call. Allocated by run_layers from the same recipe
    // the workspace plan uses, so the two reserve identical bytes.
    workspace::TextHcRoots hc_{};
    Tensor hc_pending_product_;
    Tensor hc_pending_norm_;
    bool hc_fused_pending_ = false;
    std::int32_t hc_pending_tokens_ = 0;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const LinearParameters* tier0_head_         = nullptr;
    int tier0_n_                                = 0;
    bool mtp_tier0_active_                      = false;
    const Tree16AttentionBinding* tree16_attention_ = nullptr;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const MtpParameters* mtp_                   = nullptr;
    // The CPU-partial producer (default off): mirrors one layer's pages, Q/positions and the row's
    // block table for the int8 attention gate. Reused layer to layer; its buffers are host memory
    // and are only touched when the gate's knob or the mirror check arms it.
    text_arch::detail::KvHostSplitMirror kv_split_mirror_;
};

} // namespace ninfer::models::text_arch::execution
