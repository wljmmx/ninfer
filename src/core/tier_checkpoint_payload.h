#pragma once

// Q54: the payload the third tier carries, as bytes.
//
// `export_checkpoint()` already produces the KV run in logical page order, and `export_state()`
// produces the state image with the shape it was cut from. Neither knows about the tier, and the
// tier knows nothing about handles, page tables or state slots. This is the seam between them: one
// blob that holds both halves, self-describing, so a reader in another process - the whole point of
// a disk tier - can rebuild the same pair of exports.
//
// The shape travels with the state, not beside it. A state image restored into a different geometry
// is silent corruption: the bytes land in slots that mean something else, and the only symptom is
// text that is subtly wrong. Carrying the shape lets the importer refuse instead.
//
// L6-b: the state header also carries the checkpoint's real token length. The KV half travels in
// whole pages, so `page_count * page_tokens` is an upper bound on what the run covers, never the
// length itself -- the last page is usually part filled. A reader that only had the bound would
// either lose that tail (today) or, once the tail is padded to a whole page, claim coverage for
// tokens that were never prefilled. The state is the half that was captured after those tokens, so
// the number belongs here rather than beside it.

#include "core/kv_checkpoint_blob.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::core {

// Qwen4Exp keeps its PLE n-gram history outside the StateImage (nine BF16 columns per PLE layer
// plus a two-token hash tail per lane). A checkpoint that restores the KV and recurrent state
// without it has no convolution history and binding refuses the request. This is the sidecar as
// the tier stores it; null for models without PLE and for old payloads.
struct TierPlePayload {
    std::vector<std::byte> history;
    std::int32_t tail[2] = {0, 0};
    bool started         = false;
    bool valid           = false;
};

// QSA keeps a per-state-slot tail (raw indexer keys + first RoPE) outside StateImage. One
// checkpoint carries the tail of the slot its state image occupied when captured; on restore the
// bytes are written to whichever physical slot the imported image lands in. `state_slot` /
// `state_slots` are informational (source slot and source pool width, used for validation).
struct TierQsaTailPayload {
    std::uint32_t state_slot  = 0;
    std::uint32_t state_slots = 0;
    std::vector<std::byte> bytes;
};

// QSA page-major index planes: one block of all indexed layers per logical KV page, in the page
// order of `kv`. `pages` is the page count the bytes describe and `page_bytes` the bytes per page.
struct TierQsaIndexPayload {
    std::uint32_t pages      = 0;
    std::uint32_t page_bytes = 0;
    std::vector<std::byte> bytes;
};

// Streamed-QSA checkpoint state: one table row's host-authoritative 4-token K/V blocks and QSA
// index planes for ceil(frontier/4) blocks (see QsaStreamRuntime::checkpoint_row_*). The device
// residency map is not carried: the resolver rebuilds it from these host blocks for the imported
// row after binding.
struct TierQsaStreamPayload {
    std::uint32_t blocks     = 0;
    std::uint32_t source_row = 0;
    std::vector<std::byte> kv;
    std::vector<std::byte> index;
};

// Loop-adapter checkpoint state (T>=2). The main run carries pass 0 only; this optional payload
// carries everything the loop capture keeps besides it, in `passes` = T-1 extra passes:
//   * kv: pass>=1 KV page runs, pass-major, page_bytes*page_count per pass (same as the main run);
//   * state_images: pass>=1 StateImage bytes (image_bytes per pass, index 0 = pass 1);
//   * qsa_tails: pass>=1 per-slot QSA tails (qsa_tail_one bytes per pass);
//   * qsa_stream_kv / qsa_stream_index: LoopQsaStreamSidecar rows for ALL qsa_passes (T) passes,
//     pass-major (index 0 = pass 0), qsa_blocks blocks per pass.
struct TierLoopPayload {
    std::uint32_t passes      = 0; // T-1
    std::uint32_t qsa_passes  = 0; // T when qsa_stream rows are present, else 0
    std::uint32_t base_slots  = 0; // LoopStateSidecar.base_slots (validation)
    std::uint32_t qsa_blocks  = 0;
    std::uint32_t qsa_tail_one = 0; // bytes per pass tail (constant per model)
    std::vector<std::byte> kv;
    std::vector<std::byte> state_images;
    std::vector<std::byte> qsa_tails;
    std::vector<std::byte> qsa_stream_kv;
    std::vector<std::byte> qsa_stream_index;
};

// One checkpoint as the tier stores it: the KV run plus the recurrent state it was captured with.
// Field names mirror CheckpointExport / CheckpointStateExport so the adapter is a copy, not a
// translation, and a field added on either side shows up as a compile error rather than as a zero.
struct TierCheckpointPayload {
    std::uint32_t frontier   = 0;
    std::uint32_t page_count = 0;
    std::uint64_t page_bytes = 0;
    std::vector<std::byte> kv;

    std::uint64_t image_bytes    = 0;
    std::uint32_t layers         = 0;
    std::int32_t conv_channels   = 0;
    std::int32_t value_heads     = 0;
    std::int32_t value_head_dim  = 0;
    std::int32_t key_head_dim    = 0;
    std::int32_t hidden          = 0;
    bool has_dflash_local        = false;
    // Tokens the checkpoint really covers (L6-b). The page run is rounded up, so this is the only
    // field that says where the real prefix ends.
    std::uint32_t valid_tokens   = 0;
    std::vector<std::byte> state;
    // Optional third span. nullopt is a pre-PLE payload (valid for non-PLE models only); the
    // encoder writes the span only when this is set. 16-byte little-endian header:
    // [u32 history_bytes][i32 tail0][i32 tail1][u32 flags: 1=started, 2=valid] then the history.
    std::optional<TierPlePayload> ple;
    // Optional fourth span. 16-byte header [u32 state_slot][u32 state_slots][u32 bytes][u32 0] +
    // the per-slot tail bytes (PagedKVCache::qsa_tail_slot_bytes()).
    std::optional<TierQsaTailPayload> qsa_tail;
    // Optional fifth span. 16-byte header [u32 pages][u32 page_bytes][u32 0][u32 0] + index plane
    // blocks in the KV run's logical page order.
    std::optional<TierQsaIndexPayload> qsa_index;
    // Optional sixth span (streamed QSA only). 32-byte header:
    // [u32 blocks][u32 source_row][u32 0][u32 0][u64 kv_bytes][u64 index_bytes] + kv + index.
    std::optional<TierQsaStreamPayload> qsa_stream;
    // Optional seventh span (loop adapter T>=2). 64-byte header:
    // [u32 passes][u32 qsa_passes][u32 base_slots][u32 qsa_blocks][u32 qsa_tail_one][u32 0]
    // [u64 kv_bytes][u64 state_bytes][u64 tail_bytes][u64 stream_kv_bytes][u64 stream_index_bytes]
    // + kv + state images + qsa tails + stream kv + stream index.
    std::optional<TierLoopPayload> loop_state;
};

// 8 (image_bytes) + 8 * 4 (layers, five shape ints, the dflash flag, valid_tokens).
inline constexpr std::size_t kStateHeaderBytes = 8 + 4 * 8;

// Diagnostic (NINFER_TIER_HASH_PROBE): the same 64-bit FNV-1a the state dumps use, so a stored
// payload and the reopened one can be compared piece by piece (KV, StateImage, QSA tail, PLE).
[[nodiscard]] inline std::uint64_t tier_hash_bytes(std::span<const std::byte> bytes) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto value : bytes) {
        hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(value));
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] inline std::vector<std::byte>
encode_tier_checkpoint(const TierCheckpointPayload& payload) {
    if (payload.page_bytes != 0 &&
        payload.page_bytes * payload.page_count != payload.kv.size()) {
        return {};
    }
    std::vector<std::byte> state;
    state.reserve(kStateHeaderBytes + payload.state.size());
    detail::put_u64(state, payload.image_bytes);
    detail::put_u32(state, payload.layers);
    detail::put_u32(state, static_cast<std::uint32_t>(payload.conv_channels));
    detail::put_u32(state, static_cast<std::uint32_t>(payload.value_heads));
    detail::put_u32(state, static_cast<std::uint32_t>(payload.value_head_dim));
    detail::put_u32(state, static_cast<std::uint32_t>(payload.key_head_dim));
    detail::put_u32(state, static_cast<std::uint32_t>(payload.hidden));
    detail::put_u32(state, payload.has_dflash_local ? 1U : 0U);
    detail::put_u32(state, payload.valid_tokens);
    state.insert(state.end(), payload.state.begin(), payload.state.end());

    if (payload.ple && !payload.ple->valid) { return {}; }
    std::vector<std::byte> ple;
    if (payload.ple) {
        if (payload.ple->history.size() > 0xFFFFFFFFu) { return {}; }
        ple.reserve(16 + payload.ple->history.size());
        detail::put_u32(ple, static_cast<std::uint32_t>(payload.ple->history.size()));
        detail::put_u32(ple, static_cast<std::uint32_t>(payload.ple->tail[0]));
        detail::put_u32(ple, static_cast<std::uint32_t>(payload.ple->tail[1]));
        detail::put_u32(ple, (payload.ple->started ? 1U : 0U) | (payload.ple->valid ? 2U : 0U));
        ple.insert(ple.end(), payload.ple->history.begin(), payload.ple->history.end());
    }

    std::vector<std::byte> qsa;
    if (payload.qsa_tail) {
        const auto& tail = *payload.qsa_tail;
        if (tail.bytes.empty() || tail.bytes.size() > 0xFFFFFFFFu || tail.state_slots == 0 ||
            tail.state_slot >= tail.state_slots) {
            return {};
        }
        qsa.reserve(16 + tail.bytes.size());
        detail::put_u32(qsa, tail.state_slot);
        detail::put_u32(qsa, tail.state_slots);
        detail::put_u32(qsa, static_cast<std::uint32_t>(tail.bytes.size()));
        detail::put_u32(qsa, 0U);
        qsa.insert(qsa.end(), tail.bytes.begin(), tail.bytes.end());
    }

    std::vector<std::byte> qsa_index;
    if (payload.qsa_index) {
        const auto& index = *payload.qsa_index;
        if (index.pages == 0 || index.page_bytes == 0 ||
            static_cast<std::size_t>(index.pages) * index.page_bytes != index.bytes.size()) {
            return {};
        }
        qsa_index.reserve(16 + index.bytes.size());
        detail::put_u32(qsa_index, index.pages);
        detail::put_u32(qsa_index, index.page_bytes);
        detail::put_u32(qsa_index, 0U);
        detail::put_u32(qsa_index, 0U);
        qsa_index.insert(qsa_index.end(), index.bytes.begin(), index.bytes.end());
    }

    std::vector<std::byte> qsa_stream;
    if (payload.qsa_stream) {
        const auto& stream = *payload.qsa_stream;
        if (stream.blocks == 0 || stream.kv.empty()) { return {}; }
        qsa_stream.reserve(32 + stream.kv.size() + stream.index.size());
        detail::put_u32(qsa_stream, stream.blocks);
        detail::put_u32(qsa_stream, stream.source_row);
        detail::put_u32(qsa_stream, 0U);
        detail::put_u32(qsa_stream, 0U);
        detail::put_u64(qsa_stream, static_cast<std::uint64_t>(stream.kv.size()));
        detail::put_u64(qsa_stream, static_cast<std::uint64_t>(stream.index.size()));
        qsa_stream.insert(qsa_stream.end(), stream.kv.begin(), stream.kv.end());
        qsa_stream.insert(qsa_stream.end(), stream.index.begin(), stream.index.end());
    }

    std::vector<std::byte> loop_span;
    if (payload.loop_state) {
        const auto& loop = *payload.loop_state;
        const std::size_t pass_kv_bytes =
            static_cast<std::size_t>(payload.page_bytes) * payload.page_count;
        if (loop.passes == 0 || loop.kv.size() != loop.passes * pass_kv_bytes ||
            loop.state_images.size() != loop.passes * payload.image_bytes ||
            loop.qsa_tails.size() != loop.passes * loop.qsa_tail_one) {
            return {};
        }
        if (loop.qsa_passes != 0) {
            if (loop.qsa_passes != loop.passes + 1U ||
                loop.qsa_stream_kv.size() % loop.qsa_passes != 0 ||
                loop.qsa_stream_index.size() % loop.qsa_passes != 0) {
                return {};
            }
        } else if (!loop.qsa_stream_kv.empty() || !loop.qsa_stream_index.empty()) {
            return {};
        }
        loop_span.reserve(64 + loop.kv.size() + loop.state_images.size() + loop.qsa_tails.size() +
                          loop.qsa_stream_kv.size() + loop.qsa_stream_index.size());
        detail::put_u32(loop_span, loop.passes);
        detail::put_u32(loop_span, loop.qsa_passes);
        detail::put_u32(loop_span, loop.base_slots);
        detail::put_u32(loop_span, loop.qsa_blocks);
        detail::put_u32(loop_span, loop.qsa_tail_one);
        detail::put_u32(loop_span, 0U);
        detail::put_u64(loop_span, static_cast<std::uint64_t>(loop.kv.size()));
        detail::put_u64(loop_span, static_cast<std::uint64_t>(loop.state_images.size()));
        detail::put_u64(loop_span, static_cast<std::uint64_t>(loop.qsa_tails.size()));
        detail::put_u64(loop_span, static_cast<std::uint64_t>(loop.qsa_stream_kv.size()));
        detail::put_u64(loop_span, static_cast<std::uint64_t>(loop.qsa_stream_index.size()));
        loop_span.insert(loop_span.end(), loop.kv.begin(), loop.kv.end());
        loop_span.insert(loop_span.end(), loop.state_images.begin(), loop.state_images.end());
        loop_span.insert(loop_span.end(), loop.qsa_tails.begin(), loop.qsa_tails.end());
        loop_span.insert(loop_span.end(), loop.qsa_stream_kv.begin(), loop.qsa_stream_kv.end());
        loop_span.insert(loop_span.end(), loop.qsa_stream_index.begin(), loop.qsa_stream_index.end());
    }

    const CheckpointSpan spans[7] = {
        CheckpointSpan{CheckpointSpanTag::KvPages,
                       std::span<const std::byte>(payload.kv.data(), payload.kv.size()),
                       static_cast<std::uint32_t>(payload.page_bytes), payload.page_count},
        CheckpointSpan{CheckpointSpanTag::StateSlots,
                       std::span<const std::byte>(state.data(), state.size()), 0, 0},
        CheckpointSpan{CheckpointSpanTag::PleState,
                       std::span<const std::byte>(ple.data(), ple.size()), 0, 0},
        CheckpointSpan{CheckpointSpanTag::QsaTail,
                       std::span<const std::byte>(qsa.data(), qsa.size()), 0, 0},
        CheckpointSpan{CheckpointSpanTag::QsaIndex,
                       std::span<const std::byte>(qsa_index.data(), qsa_index.size()), 0, 0},
        CheckpointSpan{CheckpointSpanTag::QsaStream,
                       std::span<const std::byte>(qsa_stream.data(), qsa_stream.size()), 0, 0},
        CheckpointSpan{CheckpointSpanTag::LoopState,
                       std::span<const std::byte>(loop_span.data(), loop_span.size()), 0, 0},
    };
    // Keep the fixed order and close the gap when one optional span is absent.
    std::array<CheckpointSpan, 7> ordered{spans[0], spans[1], spans[2], spans[3], spans[4],
                                          spans[5], spans[6]};
    std::size_t count = 2;
    if (payload.ple) { ordered[count++] = spans[2]; }
    if (payload.qsa_tail) { ordered[count++] = spans[3]; }
    if (payload.qsa_index) { ordered[count++] = spans[4]; }
    if (payload.qsa_stream) { ordered[count++] = spans[5]; }
    if (payload.loop_state) { ordered[count++] = spans[6]; }
    return encode_checkpoint(payload.frontier,
                             std::span<const CheckpointSpan>(ordered.data(), count));
}

[[nodiscard]] inline std::optional<TierCheckpointPayload>
decode_tier_checkpoint(std::span<const std::byte> blob) {
    const auto view = decode_checkpoint(blob);
    if (!view || view->spans.size() < 2 || view->spans.size() > 7) { return std::nullopt; }
    const CheckpointSpan* kv         = nullptr;
    const CheckpointSpan* state      = nullptr;
    const CheckpointSpan* ple        = nullptr;
    const CheckpointSpan* qsa        = nullptr;
    const CheckpointSpan* qsa_index  = nullptr;
    const CheckpointSpan* qsa_stream = nullptr;
    const CheckpointSpan* loop       = nullptr;
    for (const auto& span : view->spans) {
        if (span.tag == CheckpointSpanTag::KvPages) {
            if (kv != nullptr) { return std::nullopt; }
            kv = &span;
        } else if (span.tag == CheckpointSpanTag::StateSlots) {
            if (state != nullptr) { return std::nullopt; }
            state = &span;
        } else if (span.tag == CheckpointSpanTag::PleState) {
            if (ple != nullptr) { return std::nullopt; }
            ple = &span;
        } else if (span.tag == CheckpointSpanTag::QsaTail) {
            if (qsa != nullptr) { return std::nullopt; }
            qsa = &span;
        } else if (span.tag == CheckpointSpanTag::QsaIndex) {
            if (qsa_index != nullptr) { return std::nullopt; }
            qsa_index = &span;
        } else if (span.tag == CheckpointSpanTag::QsaStream) {
            if (qsa_stream != nullptr) { return std::nullopt; }
            qsa_stream = &span;
        } else if (span.tag == CheckpointSpanTag::LoopState) {
            if (loop != nullptr) { return std::nullopt; }
            loop = &span;
        } else {
            // An unknown span is not something a reader can safely ignore: it is part of the
            // content digest and its bytes are already validated, but its meaning is not.
            return std::nullopt;
        }
    }
    // Both halves or nothing: a checkpoint with KV and no state would skip prefill and compute the
    // GDN layers from an empty state, which reads as a wrong answer rather than as a miss.
    if (kv == nullptr || state == nullptr) { return std::nullopt; }
    if (kv->page_bytes == 0 || kv->pages == 0) { return std::nullopt; }
    if (state->bytes.size() < kStateHeaderBytes) { return std::nullopt; }

    TierCheckpointPayload out;
    out.frontier   = view->frontier;
    out.page_count = kv->pages;
    out.page_bytes = kv->page_bytes;
    out.kv.assign(kv->bytes.begin(), kv->bytes.end());

    const auto* header    = state->bytes.data();
    out.image_bytes       = detail::get_u64(header);
    out.layers            = detail::get_u32(header + 8);
    out.conv_channels     = static_cast<std::int32_t>(detail::get_u32(header + 12));
    out.value_heads       = static_cast<std::int32_t>(detail::get_u32(header + 16));
    out.value_head_dim    = static_cast<std::int32_t>(detail::get_u32(header + 20));
    out.key_head_dim      = static_cast<std::int32_t>(detail::get_u32(header + 24));
    out.hidden            = static_cast<std::int32_t>(detail::get_u32(header + 28));
    out.has_dflash_local  = detail::get_u32(header + 32) != 0;
    out.valid_tokens      = detail::get_u32(header + 36);
    out.state.assign(state->bytes.begin() + static_cast<std::ptrdiff_t>(kStateHeaderBytes),
                     state->bytes.end());
    // The header's size and the bytes it arrived with have to agree: an image that claims 12 MiB and
    // carries 11 would be restored with its last layer read from whatever was in the slot.
    if (out.image_bytes != out.state.size()) { return std::nullopt; }
    // Length and page run have to close. A zero length is not a length, and a state captured after
    // more tokens than the KV run covers would let a restore resume over a tail the pages do not
    // hold. Only the upper side is checked: the run may be padded past the real length (L7), and
    // that is exactly the case this field exists to describe.
    if (out.valid_tokens == 0 || out.valid_tokens > out.frontier) { return std::nullopt; }
    if (ple != nullptr) {
        // [u32 history_bytes][i32 tail0][i32 tail1][u32 flags] + history (16-byte header).
        if (ple->bytes.size() < 16) { return std::nullopt; }
        const auto* ph = ple->bytes.data();
        const auto history_bytes = detail::get_u32(ph);
        if (static_cast<std::size_t>(history_bytes) != ple->bytes.size() - 16) {
            return std::nullopt;
        }
        const auto flags = detail::get_u32(ph + 12);
        if ((flags & ~3U) != 0U) { return std::nullopt; }
        TierPlePayload snapshot;
        snapshot.history.assign(ple->bytes.begin() + 16, ple->bytes.end());
        snapshot.tail[0] = static_cast<std::int32_t>(detail::get_u32(ph + 4));
        snapshot.tail[1] = static_cast<std::int32_t>(detail::get_u32(ph + 8));
        snapshot.started = (flags & 1U) != 0U;
        snapshot.valid   = (flags & 2U) != 0U;
        // A sidecar nobody can import is the same as a missing one, and cheaper to refuse here
        // than to throw from the PLE stage during binding.
        if (!snapshot.valid) { return std::nullopt; }
        out.ple = std::move(snapshot);
    }
    if (qsa != nullptr) {
        // [u32 state_slot][u32 state_slots][u32 bytes][u32 0] + the per-slot tail bytes.
        if (qsa->bytes.size() < 16) { return std::nullopt; }
        const auto* qh = qsa->bytes.data();
        TierQsaTailPayload tail;
        tail.state_slot  = detail::get_u32(qh);
        tail.state_slots = detail::get_u32(qh + 4);
        const auto bytes = detail::get_u32(qh + 8);
        if (detail::get_u32(qh + 12) != 0U) { return std::nullopt; }
        if (static_cast<std::size_t>(bytes) != qsa->bytes.size() - 16) { return std::nullopt; }
        if (bytes == 0 || tail.state_slots == 0 || tail.state_slot >= tail.state_slots) {
            return std::nullopt;
        }
        tail.bytes.assign(qsa->bytes.begin() + 16, qsa->bytes.end());
        out.qsa_tail = std::move(tail);
    }
    if (qsa_index != nullptr) {
        // [u32 pages][u32 page_bytes][u32 0][u32 0] + the page-major index plane blocks.
        if (qsa_index->bytes.size() < 16) { return std::nullopt; }
        const auto* qh = qsa_index->bytes.data();
        TierQsaIndexPayload index;
        index.pages      = detail::get_u32(qh);
        index.page_bytes = detail::get_u32(qh + 4);
        if (detail::get_u32(qh + 8) != 0U || detail::get_u32(qh + 12) != 0U) {
            return std::nullopt;
        }
        if (index.pages == 0 || index.page_bytes == 0 ||
            static_cast<std::size_t>(index.pages) * index.page_bytes !=
                qsa_index->bytes.size() - 16) {
            return std::nullopt;
        }
        index.bytes.assign(qsa_index->bytes.begin() + 16, qsa_index->bytes.end());
        out.qsa_index = std::move(index);
    }
    if (qsa_stream != nullptr) {
        // [u32 blocks][u32 source_row][u32 0][u32 0][u64 kv_bytes][u64 index_bytes] + kv + index.
        if (qsa_stream->bytes.size() < 32) { return std::nullopt; }
        const auto* sh = qsa_stream->bytes.data();
        TierQsaStreamPayload stream;
        stream.blocks     = detail::get_u32(sh);
        stream.source_row = detail::get_u32(sh + 4);
        if (detail::get_u32(sh + 8) != 0U || detail::get_u32(sh + 12) != 0U) {
            return std::nullopt;
        }
        const auto kv_bytes    = detail::get_u64(sh + 16);
        const auto index_bytes = detail::get_u64(sh + 24);
        const std::size_t body = qsa_stream->bytes.size() - 32;
        if (stream.blocks == 0 || kv_bytes == 0 ||
            kv_bytes > body || index_bytes > body - kv_bytes ||
            kv_bytes + index_bytes != body) {
            return std::nullopt;
        }
        stream.kv.assign(qsa_stream->bytes.begin() + 32,
                         qsa_stream->bytes.begin() + 32 + static_cast<std::ptrdiff_t>(kv_bytes));
        stream.index.assign(qsa_stream->bytes.begin() + 32 +
                                static_cast<std::ptrdiff_t>(kv_bytes),
                            qsa_stream->bytes.end());
        out.qsa_stream = std::move(stream);
    }
    if (loop != nullptr) {
        if (loop->bytes.size() < 64) { return std::nullopt; }
        const auto* lh = loop->bytes.data();
        TierLoopPayload lp;
        lp.passes       = detail::get_u32(lh + 0);
        lp.qsa_passes   = detail::get_u32(lh + 4);
        lp.base_slots   = detail::get_u32(lh + 8);
        lp.qsa_blocks   = detail::get_u32(lh + 12);
        lp.qsa_tail_one = detail::get_u32(lh + 16);
        if (detail::get_u32(lh + 20) != 0U) { return std::nullopt; }
        const auto kv_bytes    = detail::get_u64(lh + 24);
        const auto state_bytes = detail::get_u64(lh + 32);
        const auto tail_bytes  = detail::get_u64(lh + 40);
        const auto skv_bytes   = detail::get_u64(lh + 48);
        const auto sidx_bytes  = detail::get_u64(lh + 56);
        if (lp.passes == 0 || kv_bytes != static_cast<std::uint64_t>(lp.passes) * out.page_bytes *
                                               out.page_count ||
            state_bytes != static_cast<std::uint64_t>(lp.passes) * out.image_bytes ||
            tail_bytes != static_cast<std::uint64_t>(lp.passes) * lp.qsa_tail_one) {
            return std::nullopt;
        }
        if (lp.qsa_passes != 0 &&
            (lp.qsa_passes != lp.passes + 1U || skv_bytes % lp.qsa_passes != 0 ||
             sidx_bytes % lp.qsa_passes != 0)) {
            return std::nullopt;
        }
        if (lp.qsa_passes == 0 && (skv_bytes != 0 || sidx_bytes != 0)) { return std::nullopt; }
        if (lp.qsa_passes != 0 && lp.qsa_blocks == 0) { return std::nullopt; }
        if (kv_bytes + state_bytes > loop->bytes.size() - 64 ||
            tail_bytes > loop->bytes.size() - 64 - (kv_bytes + state_bytes) ||
            skv_bytes > loop->bytes.size() - 64 - (kv_bytes + state_bytes + tail_bytes) ||
            sidx_bytes > loop->bytes.size() - 64 - (kv_bytes + state_bytes + tail_bytes + skv_bytes) ||
            kv_bytes + state_bytes + tail_bytes + skv_bytes + sidx_bytes !=
                loop->bytes.size() - 64) {
            return std::nullopt;
        }
        std::span<const std::byte> rest = loop->bytes.subspan(64);
        const auto take = [&rest](std::uint64_t bytes) {
            auto part = rest.first(static_cast<std::size_t>(bytes));
            rest = rest.subspan(static_cast<std::size_t>(bytes));
            return part;
        };
        const auto kv_view = take(kv_bytes);
        const auto st_view = take(state_bytes);
        const auto tl_view = take(tail_bytes);
        const auto skv_view = take(skv_bytes);
        const auto sidx_view = take(sidx_bytes);
        lp.kv.assign(kv_view.begin(), kv_view.end());
        lp.state_images.assign(st_view.begin(), st_view.end());
        lp.qsa_tails.assign(tl_view.begin(), tl_view.end());
        lp.qsa_stream_kv.assign(skv_view.begin(), skv_view.end());
        lp.qsa_stream_index.assign(sidx_view.begin(), sidx_view.end());
        out.loop_state = std::move(lp);
    }
    return out;
}

} // namespace ninfer::core
