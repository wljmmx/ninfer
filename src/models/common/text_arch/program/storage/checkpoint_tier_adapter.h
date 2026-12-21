#pragma once

// Q54: the adapter between what the engine exports and what the third tier stores.
//
// The engine already knows how to take a checkpoint apart (export_checkpoint / export_state) and how
// to put one back together (import_checkpoint_current_layout / import_state). The tier knows how to
// hold bytes on disk. Neither knows about the other, and this is the only place that has to.
//
// Header-only on purpose: it is a translation between two structs, and a .cpp for it would be a
// build-system entry that buys nothing. Deliberately not a ProgramImpl member either, so it can be
// exercised with a synthetic export - no model, no device, no request.

#include "core/kv_tier.h"
#include "core/tier_checkpoint_payload.h"
#include "models/common/ple.h"
#include "models/common/text_arch/program/program.h"
#include "models/common/text_arch/program/storage/loop_checkpoint_sidecar.h"

namespace ninfer::models::text_arch::detail {
namespace tier_adapter_detail {

inline core::TierCheckpointPayload to_payload(const CheckpointExport& kv,
                                              const CheckpointStateExport& state) {
    core::TierCheckpointPayload out;
    out.frontier         = kv.frontier;
    out.page_count       = kv.page_count;
    out.page_bytes       = static_cast<std::uint64_t>(kv.page_bytes);
    out.kv               = kv.kv_bytes;
    out.image_bytes      = state.image_bytes;
    out.valid_tokens     = state.valid_tokens;
    out.layers           = state.layers;
    out.conv_channels    = state.conv_channels;
    out.value_heads      = state.value_heads;
    out.value_head_dim   = state.value_head_dim;
    out.key_head_dim     = state.key_head_dim;
    out.hidden           = state.hidden;
    out.has_dflash_local = state.has_dflash_local;
    out.state            = state.bytes;
    if (state.ple) {
        core::TierPlePayload ple;
        ple.history = state.ple->history;
        ple.tail[0] = state.ple->tail[0];
        ple.tail[1] = state.ple->tail[1];
        ple.started = state.ple->started;
        ple.valid   = state.ple->valid;
        out.ple     = std::move(ple);
    }
    if (!state.qsa_tail.empty()) {
        core::TierQsaTailPayload tail;
        tail.state_slot  = state.qsa_tail_slot;
        tail.state_slots = state.qsa_tail_slots;
        tail.bytes       = state.qsa_tail;
        out.qsa_tail     = std::move(tail);
    }
    if (!kv.qsa_index.empty() && kv.qsa_index_pages != 0) {
        core::TierQsaIndexPayload index;
        index.pages = kv.qsa_index_pages;
        index.page_bytes =
            static_cast<std::uint32_t>(kv.qsa_index.size() / kv.qsa_index_pages);
        index.bytes = kv.qsa_index;
        out.qsa_index = std::move(index);
    }
    if (!kv.qsa_stream_kv.empty() && kv.qsa_stream_blocks != 0) {
        core::TierQsaStreamPayload stream;
        stream.blocks     = kv.qsa_stream_blocks;
        stream.source_row = kv.qsa_stream_source_row;
        stream.kv         = kv.qsa_stream_kv;
        stream.index      = kv.qsa_stream_index;
        out.qsa_stream    = std::move(stream);
    }
    if (!kv.loop_kv_bytes.empty() && kv.loop_state != nullptr &&
        kv.loop_state->passes.size() == kv.loop_kv_bytes.size() &&
        kv.loop_state->qsa_tails.size() == kv.loop_kv_bytes.size()) {
        core::TierLoopPayload lp;
        lp.passes       = static_cast<std::uint32_t>(kv.loop_kv_bytes.size());
        lp.base_slots   = static_cast<std::uint32_t>(kv.loop_state->base_slots);
        lp.qsa_tail_one = kv.loop_state->qsa_tails.empty()
                              ? 0U
                              : static_cast<std::uint32_t>(kv.loop_state->qsa_tails.front().size());
        for (const auto& run : kv.loop_kv_bytes) {
            lp.kv.insert(lp.kv.end(), run.begin(), run.end());
        }
        for (const auto& image : kv.loop_state->passes) {
            lp.state_images.insert(lp.state_images.end(), image.begin(), image.end());
        }
        for (const auto& tail : kv.loop_state->qsa_tails) {
            lp.qsa_tails.insert(lp.qsa_tails.end(), tail.begin(), tail.end());
        }
        if (kv.qsa_stream_rows != nullptr && !kv.qsa_stream_rows->kv.empty()) {
            lp.qsa_passes = static_cast<std::uint32_t>(kv.qsa_stream_rows->kv.size());
            lp.qsa_blocks = kv.qsa_stream_rows->blocks;
            for (const auto& row : kv.qsa_stream_rows->kv) {
                lp.qsa_stream_kv.insert(lp.qsa_stream_kv.end(), row.begin(), row.end());
            }
            for (const auto& row : kv.qsa_stream_rows->index) {
                lp.qsa_stream_index.insert(lp.qsa_stream_index.end(), row.begin(), row.end());
            }
        }
        out.loop_state = std::move(lp);
    }
    return out;
}

inline void from_payload(const core::TierCheckpointPayload& payload, CheckpointExport& kv,
                         CheckpointStateExport& state) {
    kv.frontier   = payload.frontier;
    kv.page_count = payload.page_count;
    kv.page_bytes = static_cast<std::size_t>(payload.page_bytes);
    kv.kv_bytes   = payload.kv;
    // Not carried across processes: epochs name pages of the pool that exported the run, and a
    // reader's pages are its own. The importer addresses by page index and re-derives them.
    kv.epochs.clear();

    state.image_bytes       = payload.image_bytes;
    state.valid_tokens      = payload.valid_tokens;
    state.layers            = payload.layers;
    state.conv_channels     = payload.conv_channels;
    state.value_heads       = payload.value_heads;
    state.value_head_dim    = payload.value_head_dim;
    state.key_head_dim      = payload.key_head_dim;
    state.hidden            = payload.hidden;
    state.has_dflash_local  = payload.has_dflash_local;
    // A blob is always a materialised image; the flag only ever described the exporting process.
    state.materialised_host_copy = true;
    state.bytes                  = payload.state;
    if (payload.ple) {
        auto ple = std::make_shared<ninfer::models::ple::PleSlotSnapshot>();
        ple->history = payload.ple->history;
        ple->tail = {payload.ple->tail[0], payload.ple->tail[1]};
        ple->started = payload.ple->started;
        ple->valid   = payload.ple->valid;
        state.ple    = std::move(ple);
    }
    if (payload.qsa_tail) {
        state.qsa_tail       = payload.qsa_tail->bytes;
        state.qsa_tail_slot  = payload.qsa_tail->state_slot;
        state.qsa_tail_slots = payload.qsa_tail->state_slots;
    }
    if (payload.qsa_index) {
        kv.qsa_index       = payload.qsa_index->bytes;
        kv.qsa_index_pages = payload.qsa_index->pages;
    }
    if (payload.qsa_stream) {
        kv.qsa_stream_kv         = payload.qsa_stream->kv;
        kv.qsa_stream_index      = payload.qsa_stream->index;
        kv.qsa_stream_blocks     = payload.qsa_stream->blocks;
        kv.qsa_stream_source_row = payload.qsa_stream->source_row;
    }
    if (payload.loop_state) {
        const auto& lp     = *payload.loop_state;
        const std::size_t passes = lp.passes;
        const std::size_t kv_stride =
            static_cast<std::size_t>(payload.page_bytes) * payload.page_count;
        kv.loop_kv_bytes.resize(passes);
        for (std::size_t pass = 0; pass < passes; ++pass) {
            const auto* begin = lp.kv.data() + pass * kv_stride;
            kv.loop_kv_bytes[pass].assign(begin, begin + kv_stride);
        }
        auto loop_state = std::make_shared<LoopStateSidecar>();
        loop_state->base_slots = lp.base_slots;
        loop_state->passes.resize(passes);
        loop_state->qsa_tails.resize(passes);
        for (std::size_t pass = 0; pass < passes; ++pass) {
            const auto* image = lp.state_images.data() + pass * state.image_bytes;
            loop_state->passes[pass].assign(image, image + state.image_bytes);
            const auto* tail = lp.qsa_tails.data() + pass * lp.qsa_tail_one;
            loop_state->qsa_tails[pass].assign(tail, tail + lp.qsa_tail_one);
        }
        kv.loop_state = std::move(loop_state);
        if (lp.qsa_passes != 0) {
            auto rows = std::make_shared<LoopQsaStreamSidecar>();
            rows->blocks = lp.qsa_blocks;
            rows->kv.resize(lp.qsa_passes);
            rows->index.resize(lp.qsa_passes);
            const std::size_t kv_each    = lp.qsa_stream_kv.size() / lp.qsa_passes;
            const std::size_t index_each = lp.qsa_stream_index.size() / lp.qsa_passes;
            for (std::uint32_t pass = 0; pass < lp.qsa_passes; ++pass) {
                const auto* kbegin = lp.qsa_stream_kv.data() + pass * kv_each;
                rows->kv[pass].assign(kbegin, kbegin + kv_each);
                const auto* ibegin = lp.qsa_stream_index.data() + pass * index_each;
                rows->index[pass].assign(ibegin, ibegin + index_each);
            }
            kv.qsa_stream_rows = std::move(rows);
        }
    }
}

} // namespace tier_adapter_detail

// Stores the pair under `key`. False when the payload cannot be built (a KV run whose pages do not
// add up) or when the backend refuses the write.
[[nodiscard]] inline bool tier_store_export(core::KvTier& tier, const core::KvBlockKey& key,
                                            const CheckpointExport& kv,
                                            const CheckpointStateExport& state) {
    const auto blob = core::encode_tier_checkpoint(tier_adapter_detail::to_payload(kv, state));
    if (blob.empty()) { return false; }
    return tier.store(key, blob);
}

// Reads the pair back. False on a miss, a decode the format refuses, or a backend failure; the
// outputs are only written on success, so a caller cannot act on half a checkpoint.
[[nodiscard]] inline bool tier_load_export(core::KvTier& tier, const core::KvBlockKey& key,
                                           CheckpointExport& kv, CheckpointStateExport& state) {
    const auto hit = tier.lookup(key);
    if (hit.state == core::KvTierState::miss || hit.bytes == 0) { return false; }
    std::vector<std::byte> buffer(hit.bytes, std::byte{0});
    if (!tier.retrieve(key, buffer)) { return false; }
    const auto payload = core::decode_tier_checkpoint(buffer);
    if (!payload) { return false; }
    tier_adapter_detail::from_payload(*payload, kv, state);
    return true;
}

// Store, read back, compare both halves. The tier is the one component that can be wrong in a way
// nothing downstream notices - a blob that decodes cleanly and carries another frontier's KV - so
// the round trip is a function the caller can run before it trusts a backend.
[[nodiscard]] inline bool tier_round_trip_ok(core::KvTier& tier, const core::KvBlockKey& key,
                                             const CheckpointExport& kv,
                                             const CheckpointStateExport& state) {
    if (!tier_store_export(tier, key, kv, state)) { return false; }
    CheckpointExport back;
    CheckpointStateExport back_state;
    if (!tier_load_export(tier, key, back, back_state)) { return false; }
    const bool ple_same =
        (!state.ple && !back_state.ple) ||
        (state.ple && back_state.ple && state.ple->history == back_state.ple->history &&
         state.ple->tail == back_state.ple->tail && state.ple->started == back_state.ple->started &&
         state.ple->valid == back_state.ple->valid);
    const bool qsa_same = state.qsa_tail == back_state.qsa_tail &&
                          state.qsa_tail_slot == back_state.qsa_tail_slot &&
                          state.qsa_tail_slots == back_state.qsa_tail_slots;
    const bool qsa_index_same = kv.qsa_index == back.qsa_index &&
                                kv.qsa_index_pages == back.qsa_index_pages;
    const bool qsa_stream_same = kv.qsa_stream_kv == back.qsa_stream_kv &&
                                 kv.qsa_stream_index == back.qsa_stream_index &&
                                 kv.qsa_stream_blocks == back.qsa_stream_blocks &&
                                 kv.qsa_stream_source_row == back.qsa_stream_source_row;
    bool loop_same = kv.loop_kv_bytes == back.loop_kv_bytes;
    if (loop_same) {
        if ((kv.loop_state == nullptr) != (back.loop_state == nullptr) ||
            (kv.qsa_stream_rows == nullptr) != (back.qsa_stream_rows == nullptr)) {
            loop_same = false;
        } else if (kv.loop_state != nullptr) {
            loop_same = kv.loop_state->base_slots == back.loop_state->base_slots &&
                        kv.loop_state->passes == back.loop_state->passes &&
                        kv.loop_state->qsa_tails == back.loop_state->qsa_tails &&
                        kv.qsa_stream_rows->blocks == back.qsa_stream_rows->blocks &&
                        kv.qsa_stream_rows->kv == back.qsa_stream_rows->kv &&
                        kv.qsa_stream_rows->index == back.qsa_stream_rows->index;
        }
    }
    return back.frontier == kv.frontier && back.page_count == kv.page_count &&
           back.page_bytes == kv.page_bytes && back.kv_bytes == kv.kv_bytes &&
           back_state.image_bytes == state.image_bytes &&
           back_state.valid_tokens == state.valid_tokens && back_state.layers == state.layers &&
           back_state.hidden == state.hidden && back_state.bytes == state.bytes && ple_same &&
           qsa_same && qsa_index_same && qsa_stream_same && loop_same;
}

} // namespace ninfer::models::text_arch::detail
