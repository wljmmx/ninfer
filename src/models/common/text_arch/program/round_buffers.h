#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::models::text_arch {

// Keep the MTP draft capacity in lockstep with kMaximumMtpDraftTokens (internal.h)
// and the DFlash draft capacity: every std::array below derives its size from
// this constant, so a mismatch silently truncates the round buffers and
// corrupts the finalizing-target stage for wider draft windows.
inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 15;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    // Width of the tensors the proposal head reads: the draft block's single-stream sample. It equals
    // `hidden` on every single-stream model; on a four-stream one `hidden` is the conditioning frame
    // (the pre-final-mixer residual) and this stays the model's hidden size.
    std::int32_t sample_hidden   = 0;
    std::int32_t output_rows     = 0;
    std::uint32_t batch_capacity = 1;
    std::uint32_t draft_window   = 0;
    // Optional second, narrower MTP decode frame. Zero keeps the single-frame layout; a value in
    // [1, draft_window) lets the runtime submit a shorter autoregressive round without allocating
    // or re-capturing per request. The value is fixed for the lifetime of the Program.
    std::uint32_t adaptive_draft_window = 0;
    SpeculativeBackend backend   = SpeculativeBackend::None;
    bool causal_scoring          = false;
    // appendix FS (S-A): the ordinary decode frame is also needed by an engine whose backend is not
    // None - past the draft's trained range decode_raw submits those batches to the ordinary round.
    // Set from the same predicate the router and graphs.cpp use, so the three agree by construction.
    bool ordinary_fallback       = false;

    [[nodiscard]] std::int32_t sample_width() const noexcept {
        return sample_hidden > 0 ? sample_hidden : hidden;
    }
};

struct PrefillRoundHost {
    TokenId sampled_token = 0;
    ops::SamplingConfig sampling;
};

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per round; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    // The lane each row belongs to. A PLE window names one slot per row and a slot is the lane -
    // the identity a resident sequence holds - not the physical StateImage slot, which moves when a
    // checkpoint forks or a demoted image is reloaded.
    std::array<std::int32_t, kMaximumConcurrency> ple_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // Per-row sticky "</think>" gate for the loop adapter's pass-0 coda LoRA. Stable device memory
    // so an ordinary decode graph can replay with the values from this round's ingress copy.
    std::array<float, kMaximumConcurrency> loop_cd_flags{};
};

struct OrdinaryDecodeEgress {
    std::array<TokenId, kMaximumConcurrency> sampled_tokens{};
};

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
struct MtpDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> base_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> remaining_budgets{};
    std::array<std::int32_t, kMaximumConcurrency> current_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> current_drafts{};
    std::array<std::int32_t, kMaximumConcurrency * kMtpDecodeMaximumWidth> target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<std::int32_t, kMaximumConcurrency> rope_deltas{};
    // The lane each row belongs to: the slot a row's n-gram history continues (see
    // OrdinaryDecodeIngress::ple_slots).
    std::array<std::int32_t, kMaximumConcurrency> ple_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // The verify rectangle's bitmap for each row, always bound: a row without a grammar keeps an
    // all-ones block, refreshed every round, so the verify pass has one code path whose pointers
    // never change and whose bits decide the answer. `sampling[row].mask` above stays null for such
    // a row - that is what lets the acceptance kernel keep its unmasked fast path.
    std::array<ops::SamplingMask, kMaximumConcurrency> verify_masks{};
    // Per-column sticky "</think>" gate for the loop adapter's pass-0 coda LoRA, in the flat column
    // order of the verify rectangle: index b * width + t with width = draft_window + 1, the same
    // order as the flat view of verify_ids. Stable device memory so the verify graph replays with
    // the values from this round's ingress copy; the bound tensor is the configured [width, batch]
    // prefix and unused entries stay zero. Not gated (or T = 1) it stays all zero.
    std::array<float, kMaximumConcurrency * kMtpDecodeMaximumWidth> loop_cd_flags{};
};

struct MtpDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Step-major: all B rows for proposal step 0, followed by all B rows for step 1, etc.
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> next_drafts{};
    std::array<std::int32_t, kMaximumConcurrency> next_extents{};
};

// Prefill binds the current chunk independently of the compact decode batch.
struct DFlashPrefillIngress {
    std::int32_t append_count           = 0;
    std::int32_t state_destination_slot = 0;
    std::int32_t full_kv_table_row      = 0;
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
struct DFlashDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> execution_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> context_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_valid_columns{};
    // DFlash uses logical positions for its own attention. Target verification carries a separate
    // continuation RoPE position so multimodal rows retain their per-sequence rope_delta.
    std::array<std::int32_t, kMaximumConcurrency * kDFlashDecodeMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> dflash_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> active_lanes{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    // The lane each row belongs to, exactly as the ordinary and MTP ingress carry it: a PLE window
    // names one slot per row, and a slot is the sequence's lane, not its StateImage slot.
    std::array<std::int32_t, kMaximumConcurrency> ple_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // See MtpDecodeIngress::verify_masks: always bound, all-ones when the row carries no grammar.
    std::array<ops::SamplingMask, kMaximumConcurrency> verify_masks{};
    // See MtpDecodeIngress::loop_cd_flags: per-column gate in flat b * width + t order, bound as the
    // configured [width, batch] FP32 prefix.
    std::array<float, kMaximumConcurrency * kDFlashDecodeMaximumWidth> loop_cd_flags{};
};

struct DFlashDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Host-only flag, filled by the DFlash2 draft/accept pass after the device egress copy. A
    // Tree-16 round has already folded its GDN replay records along the accepted tree path into
    // the destination state slot (draft.cpp's tree16_gdn_commit_path); the pending-batch resolver
    // in prefill.cpp must not fold the same records again as a sequential chain rectangle (its
    // columns are tree nodes, not positions, and the second fold overwrote the committed state
    // after the first round, producing repeated token 0 from round two onward). Never transferred
    // from device; the draft pass sets it on the host after the egress copy.
    std::array<std::int32_t, kMaximumConcurrency> tree_gdn_committed{};
};

struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion ar_conditioning;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    LayoutRegion ingress;
    TensorRegion local_append_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion candidate_ids;
    TensorRegion proposal_q;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion alignment_conditioning;
    TensorRegion ar_hidden;
    TensorRegion ar_conditioning;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion verify_positions;
    std::optional<TensorRegion> candidate_ids;
    std::optional<TensorRegion> proposal_q;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion verify_ids;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
};

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<MtpDecodeStateLayout> mtp_decode_low;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    bool complete = false;
};

struct OrdinaryDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor loop_cd_flags;
    Tensor sampled_tokens;
    Tensor logits;
    Tensor hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    // The feature the next draft step conditions on. On the single-stream form it is the same
    // tensor's contents; on a four-stream model it is the pre-final-mixer residual, which the head's
    // sample cannot reproduce.
    Tensor ar_conditioning;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    DeviceSpan ingress;
    Tensor append_count;
    Tensor state_destination_slot;
    Tensor full_kv_table_row;
    // Oversized chunks retain only their tail locally; full KV still uses append_count.
    Tensor local_append_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor remaining_budgets;
    Tensor current_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor rope_deltas;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor loop_cd_flags;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    // The alignment rectangle's conditioning frame: only the accepted column's residual is read, but
    // it has to be produced for every candidate column because acceptance is decided afterwards.
    Tensor alignment_conditioning;
    Tensor ar_hidden;
    Tensor ar_conditioning;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;

    MtpDecodeState() = default;
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity, std::uint32_t draft_window);
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor proposal_valid_columns;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor dflash_kv_table_rows;
    Tensor active_lanes;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor loop_cd_flags;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor verify_positions;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor verify_ids;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity, std::uint32_t draft_window);
};

struct RoundState {
    std::optional<OrdinaryDecodeState> ordinary;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<MtpDecodeState> mtp_decode_low;
    std::optional<DFlashDecodeState> dflash_decode;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

} // namespace ninfer::models::text_arch
