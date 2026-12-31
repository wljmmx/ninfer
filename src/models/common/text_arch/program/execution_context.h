#pragma once
#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/prefill_row.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "models/common/text_arch/program/storage/draft_context.h"
#include "models/common/text_arch/program/storage/ple_state.h"
#include "models/common/text_arch/execution/text.h"
#include "models/common/text_arch/execution/vision.h"
#include "models/common/text_arch/program/vision_prefill.h"
#include "models/common/text_arch/state/decoder_state.h"
#include "models/common/text_arch/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::text_arch::execution {

using text_arch::PreparedPromptData;
using detail::DFlashPersistentState;
using text_arch::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const execution::Parameters& parameters;
    WorkspaceArena& work;
    LinearAttentionStatePool& linear_attention;
    const GdnReplayRecords* replay_records;
    text_arch::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    // The Program's PLE state when the model carries n-gram layers, null otherwise. Every pass a
    // Program drives borrows the same one: the nine-column history and the hash tails are sequence
    // state, so they have to outlive the pass that advances them.
    detail::PleProgramState* ple = nullptr;
    // Per-column draft confidence floor; 0 keeps every column (see SpeculativeOptions::draft_conf).
    // Last member so the aggregate initializers that stop at `ple` keep compiling.
    float draft_conf = 0.0F;
    // T16 (task-48/53): startup TierBudgetPlan grant for the Tree-16 verify scratch, published by
    // Program::tree16_scratch_headroom_bytes() (0 = not granted). The draft readiness gate consumes
    // it as headroom_above_band_bytes; 0 keeps the tree verifier on the chain path (BudgetBlocked).
    // Aggregate initializers that stop at draft_conf leave it at 0.
    std::uint64_t tree16_scratch_headroom_bytes = 0;
};

// Q67/S1: one lane's place in a merged prefill pass (see prefill_row.h).
struct PrefillContext {
    ExecutionCore execution;
    text_arch::PagedKVCacheView text_kv;
    text_arch::PagedKVCacheView mtp_kv;
    const text_arch::PagedKVCache& text_cache;
    const text_arch::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot                             = 0;
    std::int32_t state_destination_slot                        = 0;
    std::uint32_t mtp_proposal_extent                          = 0;
    std::int32_t dflash_kv_table_row                           = 0;
    text_arch::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;
    std::int32_t rope_delta                                    = 0;
    CudaEventTimer* prefill_gpu_timer                          = nullptr;
    // Q67/S1: empty for the single-request path, which keeps using the scalar members above and
    // must stay byte-identical. A merged pass fills these instead.
    std::span<const PrefillRow> rows;
    // The lane this chunk's PLE window names (the identity a resident sequence holds). Last so the
    // positional initializers above keep their meaning.
    std::int32_t lane = 0;
    // Where a four-stream prefill chunk publishes the head's `hidden`-wide sample. Left null by every
    // generation pass, which keeps its own scratch sample; the causal-scoring pass names the
    // persistent buffer it scores from, because its frame carries the 10240-wide residual instead.
    Tensor* head_sample = nullptr;
    std::int32_t text_kv_table_row_host = 0;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const text_arch::PagedKVCache& text_cache;
    text_arch::OrdinaryDecodeState& frame;
    const text_arch::OrdinaryDecodeIngress& host_ingress;
    text_arch::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::int64_t continuation_hidden_slot_stride_bytes = 0;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const text_arch::PagedKVCache& text_cache;
    const text_arch::PagedKVCache& mtp_cache;
    text_arch::MtpDecodeState& frame;
    const text_arch::MtpDecodeIngress& host_ingress;
    text_arch::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // Per-lane MTP own-QSA tail snapshots taken after the accepted-prefix alignment pass and
    // restored after the speculative AR chain. Empty unless the experimental QSA state exists.
    std::vector<std::vector<std::byte>>* qsa_tail_snapshots = nullptr;
    std::int64_t continuation_hidden_slot_stride_bytes = 0;
    // P1: use the cached tier-0 proposal head during the eager Draft body.
    bool mtp_tier0_active = false;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const text_arch::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    text_arch::DFlashDecodeState& frame;
    const text_arch::DFlashDecodeIngress& host_ingress;
    text_arch::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::span<TokenId> host_drafts;
    CudaCompletionEvent& drafts_ready;
    std::int64_t continuation_hidden_slot_stride_bytes = 0;
    // P1: propose the eager DFlash2 draft from the cached tier-0 target head. Disabled while any
    // lane in the batch holds a token outside the prefix (see decode_dflash_batch).
    bool dflash_tier0_active = false;
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
    // Engine lanes of this append's rows; each selects its own pack-native drafter rings.
    std::array<std::int32_t, 8> lanes{};
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
    ops::KVCacheAppendPrefixExecutionEnvelope append;
};

// T16-E dense tree accept descriptor, one entry per verify-rectangle row (empty = chain rectangle).
// Each row's `ids` and `parent` are device I32 [width] arrays from
// PackDrafter::tree16_verify_frame(lane): best-first selector order, parent[u] < u, tail parent -1.
// The greedy tree accept is therefore callable with active_T = width (no device readback of T).
// The descriptor is consumed only by target_accept; target_verify_forward still runs the chain
// verifier until the tree attention/GDN/PLE kernels are wired, so draft.cpp leaves `tree_rows`
// empty (a chain-verified rectangle must never be accepted with the tree walk).
struct Tree16AcceptRow {
    const std::int32_t* ids = nullptr;
    const std::int32_t* parent = nullptr;
};

// T16 next increment: one row's tree verify frame for the forward pass. `ids`, `cache_positions`,
// `rope_positions` (I32 [columns]), `visible` (U32 [columns]) and `valid_nodes` (I32 [1]) are device
// views from PackDrafter::tree16_verify_frame(lane); `kv_k` / `kv_v` point to this lane's layer-0
// KV scratch columns ([head_dim, kv_heads, columns] BF16 / FP16), advanced per attention layer by
// `TargetVerifyFrameView::tree_kv_layer_stride_bytes`. `live_nodes` is the host mirror of T used
// to stage the rectangle's valid_columns. Empty `tree_forward` = chain verify rectangle.
struct Tree16VerifyRow {
    const std::int32_t* ids = nullptr;
    const std::int32_t* cache_positions = nullptr;
    const std::int32_t* rope_positions = nullptr;
    const std::uint32_t* visible = nullptr;
    const std::int32_t* valid_nodes = nullptr;
    void* kv_k = nullptr;
    void* kv_v = nullptr;
    std::int32_t columns = 0;
    std::int32_t live_nodes = 0;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    // One PLE lane per row, Host-side: the slot a row's n-gram history continues. Empty on entries
    // that do not carry the Program's PLE state (DFlash drafts), which PLE refuses by name.
    std::span<const std::int32_t> ple_slots;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    // The Host mirror of the same sampling operands, one entry per row of this rectangle, plus the
    // number of grammar positions each row's bitmap holds (`draft_window + 1`). The verify pass
    // argmaxes its columns under those bitmaps, so the bonus column a constrained request commits
    // is a legal token instead of whatever the raw argmax happened to pick. Every row is bound:
    // a row without a grammar carries an all-ones block, so the pointers never move.
    std::span<const ops::SamplingMask> row_masks;
    std::int32_t mask_positions            = 0;
    DFlashFeatureSink* feature_sink        = nullptr;
    // Host mirrors of the verify rectangle's QSA metadata (cache position of every column, live
    // column count per row, KV table row per row). The eager verify reads these from the Device;
    // a captured verify must not, so the callers that own the Host ingress supply them and the
    // QSA host-tier prepare takes its host-metadata branch without a read-back.
    std::span<const std::int32_t> host_cache_positions;
    std::span<const std::int32_t> host_valid_columns;
    std::span<const std::int32_t> host_table_rows;
    // Optional loop binding of the verify rectangle. `state_destination_slots` (+1 per row) binds
    // the pass-0 destination image slot when the host supplies it; `loop_cd_flags` is the device
    // [width, batch] FP32 tensor of per-column LoopCD-Hidden weights in the same flat column order
    // as `ids` (b * width + t), so the loop schedule inside the verify uses the round's sticky
    // per-token flags instead of the eager path's host values.
    const Tensor* loop_cd_flags = nullptr;
    // T16-E: per-row tree accept frames (empty = chain accept path).
    std::span<const Tree16AcceptRow> tree_rows;
    // T16 next increment: per-row tree forward frames (empty = chain verify rectangle).
    std::span<const Tree16VerifyRow> tree_forward;
    std::size_t tree_kv_layer_stride_bytes = 0;
    // T16 PLE: host copy of the tree parent arrays [batch * columns] (row-major), read back from
    // each row's frame.parent. Required by the PLE tree window when the model has PLE.
    const std::int32_t* tree_parents_host = nullptr;
    // T16 GDN per-node: host live T, persistent state slots and per-row GDN scratch base pointers.
    const std::int32_t* tree_live_nodes_host = nullptr;
    const std::int32_t* tree_state_source_slots_host = nullptr;
    const std::int32_t* tree_state_destination_slots_host = nullptr;
    void* const* tree_gdn_scratch = nullptr;
    std::int32_t tree_gdn_state_copies = 0;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_forward(ExecutionCore&, TextContext&, TargetVerifyFrameView,
                           ops::CausalAttentionExecutionEnvelope);
void target_accept(ExecutionCore&, Tensor& continuation_hidden_store, TargetVerifyFrameView,
                   std::int64_t continuation_hidden_slot_stride_bytes = 0);

// Q67/S1: the host arrays one merged prefill pass needs. Rectangular by construction: `width` columns
// by `batch` rows, with each row's own valid-column count, own KV address row and own state slots.
struct PrefillBatchPass {
    std::span<const std::int32_t> ids;
    std::span<const std::int32_t> positions;
    std::span<const std::int32_t> rope_positions;
    std::span<const std::int32_t> valid_columns;
    std::span<const std::int32_t> kv_table_rows;
    std::span<const std::int32_t> state_source_slots;
    std::span<const std::int32_t> state_destination_slots;
    // One PLE lane per row: the row's n-gram history slot, which is the row's lane and not its
    // physical state slot.
    std::span<const std::int32_t> ple_slots;
    std::int32_t width = 0;
    std::int32_t batch = 0;
    // Optional DFlash merged-prefill feature capture: a batch sink whose features/positions are
    // consumed before TextContext resets its work arena.
    DFlashFeatureSink* dflash_sink = nullptr;
    std::function<void(const Tensor&, const Tensor&, const Tensor&)> dflash_consume;
    // Rectangular [width,batch] per-token sticky "</think>" flags for the loop dual-coda LoRA.
    // Empty when the active adapter does not need the gate.
    std::span<const float> loop_cd_flags;
};

void prefill_batch_pass(PrefillContext& state, const PrefillBatchPass& pass,
                        ops::CausalAttentionExecutionEnvelope envelope,
                        std::span<std::int32_t> next_tokens,
                        std::span<Tensor* const> tail_hidden_rows);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched.
// task-57 P2q: VerifyAccept (target verify + accept only) and Draft (alignment/AR proposal only)
// let the MTP family capture the verify+accept body while the draft runs, as DFlash does.
enum class SpeculativePhase { Forward, Finish, Round, VerifyAccept, Draft };

void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition, SpeculativePhase phase);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpCausalAttentionEnvelopes envelopes, DecodeGraphExecutable* executable,
                      SpeculativePhase phase);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
// Consumes one merged-prefill rectangle of compact [feature,width,batch] target features into the
// pack-native drafter: positions carry each row's absolute prompt positions, counts its live
// columns. Called before TextContext resets the work arena that holds the transient features.
void dflash_append_prefill_batch(DFlashAppendContext& state, const Tensor& features,
                                 const Tensor& positions, const Tensor& counts);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition, SpeculativePhase phase);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable, SpeculativePhase phase);

} // namespace ninfer::models::text_arch::execution
