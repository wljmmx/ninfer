// P1-b-2d (part 1): the checkpoint payload that the tier has to carry.
//
// The interesting cases are the failure ones: a blob is accepted only when every span sits exactly
// where the table says, covers the whole payload, and the digest still matches. Anything else must
// be rejected, because a partially decoded checkpoint would be handed to the engine as valid state.

#include "core/kv_checkpoint_blob.h"
#include "core/kv_tier.h"
#include "core/tier_checkpoint_payload.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <span>
#include <cstdio>
#include <vector>

int main() {
    int failures = 0;
    const auto expect = [&](bool condition, const char* what) {
        std::printf("%s %s\n", condition ? "ok  " : "FAIL", what);
        if (!condition) { ++failures; }
    };

using ninfer::core::CheckpointSpan;
using ninfer::core::CheckpointSpanTag;
using ninfer::core::decode_checkpoint;
using ninfer::core::encode_checkpoint;
using ninfer::core::checkpoint_key;
using ninfer::core::DiskKvTier;
using ninfer::core::KvBlockKey;
using ninfer::core::KvTierState;
using ninfer::core::TierCheckpointPayload;
using ninfer::core::encode_tier_checkpoint;
using ninfer::core::decode_tier_checkpoint;

    std::vector<std::byte> kv(4096), state(1024);
    for (std::size_t i = 0; i < kv.size(); ++i) { kv[i] = static_cast<std::byte>((i * 7) & 0xFF); }
    for (std::size_t i = 0; i < state.size(); ++i) { state[i] = static_cast<std::byte>((i * 13) & 0xFF); }

    const CheckpointSpan spans[]{
        {CheckpointSpanTag::KvPages, kv},
        {CheckpointSpanTag::StateSlots, state},
    };

    const auto blob = encode_checkpoint(803, spans);
    expect(blob.size() == ninfer::core::kCheckpointHeaderBytes + 2 * ninfer::core::kCheckpointSpanBytes +
                              kv.size() + state.size(),
           "the blob is header + span table + payload");

    const auto view = decode_checkpoint(blob);
    expect(view.has_value(), "a well-formed blob decodes");
    if (view) {
        expect(view->frontier == 803, "the frontier survives");
        expect(view->spans.size() == 2, "both spans are present");
        expect(view->spans[0].tag == CheckpointSpanTag::KvPages &&
                   std::equal(view->spans[0].bytes.begin(), view->spans[0].bytes.end(), kv.begin()),
               "the KV span comes back byte for byte");
        expect(view->spans[1].tag == CheckpointSpanTag::StateSlots &&
                   std::equal(view->spans[1].bytes.begin(), view->spans[1].bytes.end(), state.begin()),
               "the state span comes back byte for byte");
    }

    expect(!checkpoint_key(0).empty() && checkpoint_key(0).starts_with("ninfer.ckpt."),
           "checkpoint keys live in their own namespace");
    // Q54: a page-ordered span describes its own page size and count, because the importer has to
    // cut the payload back into pages. A run whose arithmetic does not close is refused rather than
    // decoded into half pages - the failure that would put one page's bytes in another page's slot.
    {
        std::vector<std::byte> pages(192, std::byte{0x5a});
        const CheckpointSpan paged{CheckpointSpanTag::KvPages,
                                   std::span<const std::byte>(pages), 64, 3};
        const auto paged_blob = encode_checkpoint(192, std::span<const CheckpointSpan>(&paged, 1));
        const auto paged_view = decode_checkpoint(paged_blob);
        expect(paged_view.has_value() && paged_view->spans.size() == 1, "a page run round-trips");
        if (paged_view) {
            expect(paged_view->spans[0].page_bytes == 64 && paged_view->spans[0].pages == 3,
                   "page size and count survive");
            expect(paged_view->spans[0].page_bytes * paged_view->spans[0].pages == pages.size(),
                   "the page run covers the payload exactly");
        }
        const CheckpointSpan broken{CheckpointSpanTag::KvPages,
                                    std::span<const std::byte>(pages), 64, 2};
        expect(!decode_checkpoint(encode_checkpoint(192, std::span<const CheckpointSpan>(&broken, 1)))
                    .has_value(),
               "a page run that does not add up is refused");
    }
    expect(checkpoint_key(1) != checkpoint_key(2), "different digests are different keys");

    {
        auto truncated = blob;
        truncated.pop_back();
        expect(!decode_checkpoint(truncated).has_value(), "a truncated blob is rejected");
    }
    {
        auto corrupt = blob;
        corrupt[ninfer::core::kCheckpointHeaderBytes + 2 * ninfer::core::kCheckpointSpanBytes + 10] ^=
            std::byte{0xFF};
        expect(!decode_checkpoint(corrupt).has_value(), "a flipped payload byte breaks the digest");
    }
    {
        auto bad_magic = blob;
        bad_magic[0] = std::byte{'X'};
        expect(!decode_checkpoint(bad_magic).has_value(), "a foreign blob is not mistaken for ours");
    }
    {
        // Move the second span's offset so the spans overlap: the table would still "sum" to the
        // payload length, so only the order check catches it.
        auto overlap = blob;
        overlap[ninfer::core::kCheckpointHeaderBytes + ninfer::core::kCheckpointSpanBytes + 8] =
            std::byte{0x01};
        expect(!decode_checkpoint(overlap).has_value(), "overlapping spans are rejected");
    }
    {
        const std::span<const CheckpointSpan> empty{};
        const auto empty_blob = encode_checkpoint(0, empty);
        const auto empty_view = decode_checkpoint(empty_blob);
        expect(empty_view.has_value() && empty_view->spans.empty(), "a checkpoint with no spans is still well formed");
    }

    // Q54: the tier payload carries both halves and the shape the state was cut from. A state image
    // restored into a different geometry lands in slots that mean something else, so the shape has
    // to travel with it and has to be checked against the bytes that actually arrived.
    {
        TierCheckpointPayload payload;
        payload.frontier    = 803;
        payload.page_count    = 2;
        payload.page_bytes    = 64;
        payload.kv.assign(128, std::byte{0x11});
        payload.image_bytes   = 96;
        payload.valid_tokens  = 803;
        payload.layers        = 12;
        payload.conv_channels = 4;
        payload.value_heads   = 8;
        payload.value_head_dim = 128;
        payload.key_head_dim   = 128;
        payload.hidden         = 2048;
        payload.has_dflash_local = true;
        payload.state.assign(96, std::byte{0x22});

        const auto tier_blob = encode_tier_checkpoint(payload);
        expect(!tier_blob.empty(), "a tier payload encodes");
        const auto back = decode_tier_checkpoint(tier_blob);
        expect(back.has_value(), "a tier payload decodes");
        if (back) {
            expect(back->frontier == 803 && back->page_count == 2 && back->page_bytes == 64,
                   "frontier and page geometry survive");
            expect(back->kv == payload.kv, "the KV run comes back byte for byte");
            expect(back->state == payload.state, "the state image comes back byte for byte");
            expect(back->layers == 12 && back->hidden == 2048 && back->has_dflash_local,
                   "the state shape survives");
            // L6-b: the length the state was captured after travels in the state header. It is not
            // page_count * page_tokens (2 * 64 here), because the page run is rounded up.
            expect(back->valid_tokens == 803, "the real token length survives");
        }

        // A header that claims more bytes than arrived must be refused: the alternative is a restore
        // whose last layer is read from whatever the slot held before.
        {
            auto lying = payload;
            lying.image_bytes = 95;
            expect(!decode_tier_checkpoint(encode_tier_checkpoint(lying)).has_value(),
                   "a state header that disagrees with its bytes is refused");
        }
        // L6-b: the state header's length and the KV run have to close. A zero length is not a
        // length, and a length past the frontier claims tokens the pages never held.
        {
            auto zero = payload;
            zero.valid_tokens = 0;
            expect(!decode_tier_checkpoint(encode_tier_checkpoint(zero)).has_value(),
                   "a state header with no real length is refused");
            auto over = payload;
            over.valid_tokens = payload.frontier + 1;
            expect(!decode_tier_checkpoint(encode_tier_checkpoint(over)).has_value(),
                   "a length past the covered frontier is refused");
        }
        // The blob version is compared exactly. A v2 blob has a state header that ends four bytes
        // earlier, so decoding it as v3 would read the image's first four bytes as a length; it has
        // to be a miss instead.
        {
            auto older = tier_blob;
            older[4] = std::byte{0x02};
            older[5] = std::byte{0x00};
            expect(!decode_tier_checkpoint(older).has_value(), "a v2 blob is not decoded as v3");
        }
        // KV without state is not a checkpoint: the GDN layers would resume from an empty state.
        {
            const CheckpointSpan kv_only{CheckpointSpanTag::KvPages,
                                         std::span<const std::byte>(payload.kv), 64, 2};
            const auto kv_only_blob =
                encode_checkpoint(803, std::span<const CheckpointSpan>(&kv_only, 1));
            expect(!decode_tier_checkpoint(kv_only_blob).has_value(),
                   "KV without its state is refused");
        }
    }

    // Qwen4Exp PLE sidecar (optional third span): the n-gram history and hash tail must survive the
    // tier payload round trip, a two-span payload (old entry / non-PLE model) must still decode,
    // and an unusable sidecar is refused rather than restored as an empty history.
    {
        TierCheckpointPayload payload;
        payload.frontier    = 803;
        payload.page_count  = 2;
        payload.page_bytes  = 64;
        payload.kv.assign(128, std::byte{0x11});
        payload.image_bytes = 96;
        payload.valid_tokens = 803;
        payload.layers = 12;
        payload.conv_channels = 4;
        payload.value_heads = 8;
        payload.value_head_dim = 128;
        payload.key_head_dim = 128;
        payload.hidden = 2048;
        payload.state.assign(96, std::byte{0x22});
        payload.ple = ninfer::core::TierPlePayload{};
        payload.ple->history.assign(36, std::byte{0x7e});
        payload.ple->tail[0] = -12345;
        payload.ple->tail[1] = 67890;
        payload.ple->started = true;
        payload.ple->valid = true;
        const auto blob = encode_tier_checkpoint(payload);
        expect(!blob.empty(), "a PLE tier payload encodes");
        const auto back = decode_tier_checkpoint(blob);
        expect(back.has_value() && back->ple.has_value(), "a PLE tier payload decodes its sidecar");
        if (back && back->ple) {
            expect(back->ple->history == payload.ple->history, "PLE history bytes survive");
            expect(back->ple->tail[0] == -12345 && back->ple->tail[1] == 67890,
                   "the two-token PLE hash tail survives (signed values included)");
            expect(back->ple->started && back->ple->valid, "PLE started/valid flags survive");
            expect(back->state == payload.state, "the state image survives beside the PLE span");
        }
        // A blob encoded from a payload without PLE is still a valid two-span payload.
        auto old = payload;
        old.ple.reset();
        const auto old_blob = encode_tier_checkpoint(old);
        const auto old_back = decode_tier_checkpoint(old_blob);
        expect(old_back.has_value() && !old_back->ple.has_value(),
               "a two-span (pre-PLE) payload still decodes with no sidecar");
        // A sidecar that says it is not valid cannot be imported; refuse it at the encoder.
        auto invalid = payload;
        invalid.ple->valid = false;
        expect(encode_tier_checkpoint(invalid).empty(), "an invalid PLE sidecar is not encoded");
        // A third span must be a PLE span with the exact history length declared in its header.
        const auto view = decode_checkpoint(blob);
        expect(view.has_value() && view->spans.size() == 3 &&
                   view->spans[2].tag == CheckpointSpanTag::PleState,
               "the PLE sidecar travels as the optional third span");
        // Declared history size that disagrees with the span's bytes is refused.
        std::vector<std::byte> short_ple;
        short_ple.reserve(20);
        ninfer::core::detail::put_u32(short_ple, 36);  // header says 36 history bytes
        ninfer::core::detail::put_u32(short_ple, 0);
        ninfer::core::detail::put_u32(short_ple, 0);
        ninfer::core::detail::put_u32(short_ple, 2);   // valid, not started
        short_ple.insert(short_ple.end(), 4, std::byte{0});
        const CheckpointSpan bad_spans[] = {
            {CheckpointSpanTag::KvPages, std::span<const std::byte>(payload.kv), 64, 2},
            {CheckpointSpanTag::StateSlots, view->spans[1].bytes, 0, 0},
            {CheckpointSpanTag::PleState, short_ple, 0, 0},
        };
        const auto bad_blob = encode_checkpoint(view->frontier,
                                                std::span<const CheckpointSpan>(bad_spans, 3));
        expect(!decode_tier_checkpoint(bad_blob).has_value(),
               "a PLE history length that disagrees with its bytes is refused");

        // QSA per-state-slot tail: optional fourth span, same two-span compatibility rule.
        auto with_tail = payload;
        with_tail.qsa_tail = ninfer::core::TierQsaTailPayload{};
        with_tail.qsa_tail->state_slot  = 1;
        with_tail.qsa_tail->state_slots = 4;
        with_tail.qsa_tail->bytes.assign(56, std::byte{0x33});
        const auto tail_blob = encode_tier_checkpoint(with_tail);
        expect(!tail_blob.empty(), "a QSA-tail tier payload encodes");
        const auto tail_back = decode_tier_checkpoint(tail_blob);
        expect(tail_back.has_value() && tail_back->qsa_tail.has_value(),
               "a QSA-tail tier payload decodes its fourth span");
        if (tail_back && tail_back->qsa_tail) {
            expect(tail_back->qsa_tail->state_slot == 1 &&
                       tail_back->qsa_tail->state_slots == 4,
                   "the QSA tail slot metadata survives");
            expect(tail_back->qsa_tail->bytes == with_tail.qsa_tail->bytes,
                   "the QSA per-slot tail bytes survive");
            expect(tail_back->ple.has_value(), "PLE and QSA tail can travel together");
        }
        expect(back.has_value() && !back->qsa_tail.has_value(),
               "a payload without the QSA tail span still decodes (no tail)");
        auto bad_tail = with_tail;
        bad_tail.qsa_tail->state_slot = bad_tail.qsa_tail->state_slots;
        expect(encode_tier_checkpoint(bad_tail).empty(),
               "a QSA tail slot outside its slot count is not encoded");

        // QSA page-major index planes: optional fifth span.
        auto with_index = with_tail;
        with_index.qsa_index = ninfer::core::TierQsaIndexPayload{};
        with_index.qsa_index->pages      = 2;
        with_index.qsa_index->page_bytes = 8;
        with_index.qsa_index->bytes.assign(16, std::byte{0x44});
        const auto index_blob = encode_tier_checkpoint(with_index);
        expect(!index_blob.empty(), "a QSA-index tier payload encodes");
        const auto index_back = decode_tier_checkpoint(index_blob);
        expect(index_back.has_value() && index_back->qsa_index.has_value(),
               "a QSA-index tier payload decodes its fifth span");
        if (index_back && index_back->qsa_index) {
            expect(index_back->qsa_index->pages == 2 &&
                       index_back->qsa_index->page_bytes == 8,
                   "the QSA index page geometry survives");
            expect(index_back->qsa_index->bytes == with_index.qsa_index->bytes,
                   "the QSA page-major index bytes survive");
            expect(index_back->qsa_tail.has_value() && index_back->ple.has_value(),
                   "PLE, QSA tail and QSA index can travel together");
        }
        auto bad_index = with_index;
        bad_index.qsa_index->page_bytes = 7;
        expect(encode_tier_checkpoint(bad_index).empty(),
               "a QSA index block whose bytes do not close is not encoded");

        // Streamed-QSA checkpoint span: host K/V blocks + index planes for one row.
        auto with_stream = with_index;
        with_stream.qsa_stream = ninfer::core::TierQsaStreamPayload{};
        with_stream.qsa_stream->blocks     = 3;
        with_stream.qsa_stream->source_row = 1;
        with_stream.qsa_stream->kv.assign(48, std::byte{0x55});
        with_stream.qsa_stream->index.assign(16, std::byte{0x66});
        const auto stream_blob = encode_tier_checkpoint(with_stream);
        expect(!stream_blob.empty(), "a streamed-QSA tier payload encodes");
        const auto stream_back = decode_tier_checkpoint(stream_blob);
        expect(stream_back.has_value() && stream_back->qsa_stream.has_value(),
               "a streamed-QSA tier payload decodes its sixth span");
        if (stream_back && stream_back->qsa_stream) {
            expect(stream_back->qsa_stream->blocks == 3 &&
                       stream_back->qsa_stream->source_row == 1,
                   "the streamed-QSA block count and source row survive");
            expect(stream_back->qsa_stream->kv == with_stream.qsa_stream->kv &&
                       stream_back->qsa_stream->index == with_stream.qsa_stream->index,
                   "the streamed-QSA K/V blocks and index planes survive");
            expect(stream_back->qsa_tail.has_value() && stream_back->qsa_index.has_value(),
                   "QSA tail/index can travel with the streamed-QSA span");
        }
        auto bad_stream = with_stream;
        bad_stream.qsa_stream->blocks = 0;
        expect(encode_tier_checkpoint(bad_stream).empty(),
               "a streamed-QSA span without blocks is not encoded");

        // Loop adapter (T>=2) seventh span: pass>=1 KV runs, extra StateImage + QSA tails, and
        // all-pass streamed-QSA rows. Index 0 of every per-pass array is pass 1.
        auto with_loop = with_stream;
        with_loop.loop_state = ninfer::core::TierLoopPayload{};
        auto& loop = *with_loop.loop_state;
        loop.passes = 1;
        loop.qsa_passes = 2;
        loop.base_slots = 2;
        loop.qsa_blocks = 3;
        loop.qsa_tail_one = 4;
        loop.kv.assign(64 * 2, std::byte{0x51});
        loop.state_images.assign(96, std::byte{0x52});
        loop.qsa_tails.assign(4, std::byte{0x53});
        loop.qsa_stream_kv.assign(48, std::byte{0x54});
        loop.qsa_stream_index.assign(16, std::byte{0x55});
        const auto loop_blob = encode_tier_checkpoint(with_loop);
        expect(!loop_blob.empty(), "a loop tier payload encodes its seventh span");
        const auto loop_back = decode_tier_checkpoint(loop_blob);
        expect(loop_back.has_value() && loop_back->loop_state.has_value(),
               "a loop tier payload decodes its seventh span");
        if (loop_back && loop_back->loop_state) {
            const auto& lb = *loop_back->loop_state;
            expect(lb.passes == 1 && lb.qsa_passes == 2 && lb.base_slots == 2 &&
                       lb.qsa_blocks == 3 && lb.qsa_tail_one == 4,
                   "loop payload header fields survive");
            expect(lb.kv == loop.kv && lb.state_images == loop.state_images &&
                       lb.qsa_tails == loop.qsa_tails && lb.qsa_stream_kv == loop.qsa_stream_kv &&
                       lb.qsa_stream_index == loop.qsa_stream_index,
                   "loop payload byte sections survive");
        }
        auto bad_loop = with_loop;
        bad_loop.loop_state->state_images.assign(95, std::byte{0x52});
        expect(encode_tier_checkpoint(bad_loop).empty(),
               "a loop payload whose extra StateImage bytes do not close is not encoded");
        auto old_loop_back = loop_back;
        expect(old_loop_back.has_value(), "loop payload decode result is usable");
    }

    // Q54: the third tier's own round trip, on the backend that needs no service. This is the
    // storage half the prefill consumer will sit on; if a block cannot come back byte for byte here,
    // the import path has nothing to import.
    {
        const auto dir = std::filesystem::temp_directory_path() / "ninfer_kv_tier_roundtrip";
        std::filesystem::remove_all(dir);
        DiskKvTier tier(dir);
        std::vector<std::byte> payload(256);
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<std::byte>(i & 0xFF);
        }
        const KvBlockKey key{0x1234abcdULL, 256};
        expect(tier.store(key, payload), "disk tier stores a block");
        const auto hit = tier.lookup(key);
        expect(hit.state == KvTierState::resident && hit.bytes == payload.size(),
               "disk tier reports the block resident with its size");
        expect(tier.prefetch(key), "disk tier prefetches a block it holds");
        std::vector<std::byte> back(payload.size(), std::byte{0});
        expect(tier.retrieve(key, back) && back == payload,
               "disk tier returns the block byte for byte");
        expect(tier.lookup(KvBlockKey{0xdeadbeefULL, 1}).state == KvTierState::miss,
               "a block that was never stored is a miss");
        std::filesystem::remove_all(dir);
    }

    std::printf("%s\n", failures == 0 ? "ALL OK" : "FAILURES");
    return failures == 0 ? 0 : 1;
}


