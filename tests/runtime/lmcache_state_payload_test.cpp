// L7-b: the state object's payload -- [u32 valid_tokens][state image][tail chunk].
//
// The tail is the part of the KV run the cache key cannot address, so it rides in the object that is
// not chunked. What has to hold, and is checked here without a server: the length survives, the
// image lands where the reader expects it, a short tail is zero padded to a whole chunk, and any
// object whose size is not exactly [4][image][chunk] is refused rather than decoded at the wrong
// offsets -- an entry from another geometry must be a miss, never silently wrong KV.

#include "core/lmcache_state_payload.h"
#include "core/lmcache_sidecar.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

using ninfer::core::lmcache::decode_state_object;
using ninfer::core::lmcache::encode_state_object;
using ninfer::core::lmcache::kStateLengthBytes;
using ninfer::core::lmcache::state_object_bytes;

std::vector<std::byte> bytes_of(std::size_t size, unsigned char seed) {
    std::vector<std::byte> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<std::byte>((seed + i) & 0xFF);
    }
    return out;
}

}  // namespace

int main() {
    int failures = 0;
    const auto expect = [&](bool condition, const char* what) {
        std::printf("%s %s\n", condition ? "ok  " : "FAIL", what);
        if (!condition) { ++failures; }
    };

    // A proportional copy of the live geometry: 64 tokens per page, two pages per chunk, a 474-token
    // prompt whose capture stopped at 467 (8 pages) while the key addressed 3 chunks = 384 tokens.
    constexpr std::size_t kPageTokens    = 64;
    constexpr std::size_t kPagesPerChunk = 2;
    constexpr std::size_t kChunkTokens   = kPageTokens * kPagesPerChunk;
    constexpr std::size_t kPageBytes     = 4096;
    constexpr std::size_t kChunkBytes    = kPageBytes * kPagesPerChunk;
    constexpr std::size_t kImageBytes    = 1000;
    constexpr std::uint32_t kValid       = 467;
    constexpr std::size_t kCovered       = 3 * kChunkTokens;

    expect(state_object_bytes(kImageBytes, kChunkBytes) ==
               kStateLengthBytes + kImageBytes + kChunkBytes,
           "the object is [4][image][chunk] with nothing else");

    const auto image = bytes_of(kImageBytes, 0x11);
    const auto tail  = bytes_of(kChunkBytes, 0x77);

    {
        const auto object = encode_state_object(image, kValid, tail, kChunkBytes);
        expect(object.size() == state_object_bytes(kImageBytes, kChunkBytes),
               "the encoder writes exactly the registered size");

        // The header is little endian BY CONSTRUCTION, not by the host's order: an entry written by
        // one build has to decode under the next one.
        expect(object[0] == std::byte{0xD3} && object[1] == std::byte{0x01} &&
                   object[2] == std::byte{0x00} && object[3] == std::byte{0x00},
               "467 (= 0x1D3) is written as D3 01 00 00 (little endian)");

        const auto view = decode_state_object(object, kImageBytes, kChunkBytes);
        expect(view.has_value(), "an object of the registered size decodes");
        if (view) {
            expect(view->valid_tokens == kValid, "valid_tokens survives the round trip");
            expect(view->image.size() == kImageBytes &&
                       std::equal(view->image.begin(), view->image.end(), image.begin()),
                   "the image comes back byte for byte");
            expect(view->tail.size() == kChunkBytes &&
                       std::equal(view->tail.begin(), view->tail.end(), tail.begin()),
                   "the tail comes back byte for byte");
            expect(view->valid_tokens - kCovered == 83,
                   "the tail is what the key could not address");
            expect(view->valid_tokens <= kCovered + kChunkTokens,
                   "the claimed length still fits in the carried chunk");
        }
    }

    // A tail shorter than the region (the last chunk of an export is usually part filled) is padded
    // with zeros, not left uninitialised: the reader cuts whole pages out of the region blind.
    {
        const auto short_tail = bytes_of(kPageBytes, 0x22);
        const auto object     = encode_state_object(image, 400, short_tail, kChunkBytes);
        const auto view       = decode_state_object(object, kImageBytes, kChunkBytes);
        expect(view.has_value() && view->valid_tokens == 400,
               "a short tail does not disturb the length");
        if (view) {
            expect(view->tail.size() == kChunkBytes, "the tail region is always a whole chunk");
            expect(std::equal(short_tail.begin(), short_tail.end(), view->tail.begin()),
                   "the carried pages sit at the front of the region");
            expect(std::all_of(view->tail.begin() + static_cast<std::ptrdiff_t>(kPageBytes),
                               view->tail.end(),
                               [](std::byte b) { return b == std::byte{0}; }),
                   "the rest of the region is zero");
        }
    }

    // No tail at all: the object still has the region, all zero, so the size never varies with the
    // length -- that would be a second, redundant declaration of geometry.
    {
        const auto object = encode_state_object(image, kCovered, {}, kChunkBytes);
        const auto view   = decode_state_object(object, kImageBytes, kChunkBytes);
        expect(view.has_value() && view->valid_tokens == kCovered,
               "a chunk-aligned length round-trips with no tail");
        expect(view && std::all_of(view->tail.begin(), view->tail.end(),
                                   [](std::byte b) { return b == std::byte{0}; }),
               "an empty tail region is zero");
    }

    // The image ends exactly where the tail begins. A one-byte slippage here would restore the image
    // from the wrong offset, which reads as subtly wrong text rather than as a failure.
    {
        const auto object    = encode_state_object(image, kValid, tail, kChunkBytes);
        const auto image_end = kStateLengthBytes + kImageBytes;
        expect(object[image_end - 1] == image.back() && object[image_end] == tail.front(),
               "the image and the tail meet at 4 + image_bytes");
    }

    // Anything that is not exactly the registered size is a miss. The sizes checked are the ones a
    // neighbouring geometry produces: an old object (no header, no tail), an object with a different
    // image, and an object with a different chunk.
    {
        const auto object = encode_state_object(image, kValid, tail, kChunkBytes);
        expect(!decode_state_object(object, kImageBytes + 1, kChunkBytes).has_value(),
               "a different image size is refused");
        expect(!decode_state_object(object, kImageBytes, kChunkBytes * 2).has_value(),
               "a different chunk size is refused");
        expect(!decode_state_object(std::span<const std::byte>(object).first(object.size() - 1),
                                    kImageBytes, kChunkBytes)
                    .has_value(),
               "a truncated object is refused");
        std::vector<std::byte> longer = object;
        longer.push_back(std::byte{0});
        expect(!decode_state_object(longer, kImageBytes, kChunkBytes).has_value(),
               "a longer object is refused");
        expect(!decode_state_object(object, 0, kChunkBytes).has_value(),
               "an object with no image is refused");
        expect(!decode_state_object(object, kImageBytes, 0).has_value(),
               "an object with no tail region is refused");
    }

    // valid_tokens is the reader's business, not the codec's: zero and a length past the prompt are
    // rejected in LmcacheBackend::fetch. What the codec promises is that the number it hands back is
    // the number it was given, including zero.
    {
        const auto object = encode_state_object(image, 0, {}, kChunkBytes);
        const auto view   = decode_state_object(object, kImageBytes, kChunkBytes);
        expect(view.has_value() && view->valid_tokens == 0,
               "a zero length is carried verbatim (the caller decides it is a miss)");
    }

    // Q54 state object with a sidecar capacity: [valid][sidecar_len][image][tail][sidecar pad].
    {
        using ninfer::core::lmcache::StateObjectView;
        const std::size_t cap   = 32;
        const std::vector<std::byte> img = bytes_of(4, 0x11);
        const std::vector<std::byte> tl  = bytes_of(8, 0x22);
        const std::vector<std::byte> sc  = bytes_of(3, 0x33);
        const auto object = encode_state_object(img, 7, tl, 8, sc, cap);
        expect(object.size() == state_object_bytes(4, 8, cap),
               "a sidecar state object has the registered capacity size");
        const auto view = decode_state_object(object, 4, 8, cap);
        expect(view.has_value() && view->valid_tokens == 7, "sidecar object keeps valid_tokens");
        if (view) {
            expect(std::equal(view->image.begin(), view->image.end(), img.begin()) &&
                       std::equal(view->tail.begin(), view->tail.end(), tl.begin()),
                   "sidecar object keeps image and tail at their new offsets");
            expect(view->sidecar.size() == 3 &&
                       std::equal(view->sidecar.begin(), view->sidecar.end(), sc.begin()),
                   "sidecar object returns exactly the carried sidecar bytes");
        }
        const auto padded = encode_state_object(img, 7, tl, 8, {}, cap);
        const auto padded_view = decode_state_object(padded, 4, 8, cap);
        expect(padded_view.has_value() && padded_view->sidecar.empty(),
               "an empty sidecar is carried as length zero inside the capacity");
        expect(!decode_state_object(object, 4, 8, 0).has_value(),
               "a sidecar object is refused by a reader with no sidecar capacity");
        expect(!decode_state_object(object, 4, 8, cap + 1).has_value(),
               "a sidecar object with another capacity is refused");
        bool threw = false;
        try { (void)encode_state_object(img, 7, tl, 8, bytes_of(cap + 1, 1), cap); }
        catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "a sidecar larger than the capacity is refused at encode");
        auto bad_len = object;
        bad_len[4] = static_cast<std::byte>(cap + 1);
        expect(!decode_state_object(bad_len, 4, 8, cap).has_value(),
               "a sidecar length past the capacity is refused");
    }

    // Q54 sidecar blob: PLE snapshot + QSA tail/index/streamed blocks, magic + version. The
    // transport that would carry it through LMCache is not wired yet (the inline state group has
    // one exact registered shape); this is the versioned format + the checks a reader must do.
    {
        using ninfer::core::lmcache::CheckpointSidecar;
        using ninfer::core::lmcache::decode_sidecar;
        using ninfer::core::lmcache::encode_sidecar;
        using ninfer::core::lmcache::kSidecarHeaderBytes;
        const auto empty_blob = encode_sidecar(CheckpointSidecar{});
        expect(empty_blob.size() == kSidecarHeaderBytes, "an empty sidecar is a bare header");
        const auto empty_back = decode_sidecar(empty_blob);
        expect(empty_back.has_value() && empty_back->empty(),
               "an empty sidecar decodes (no PLE/QSA on a non-PLE model)");

        CheckpointSidecar in;
        in.ple_history.assign(12, std::byte{0x21});
        in.ple_tail[0] = -5;
        in.ple_tail[1] = 7;
        in.ple_started = true;
        in.qsa_tail.assign(8, std::byte{0x22});
        in.qsa_index.assign(16, std::byte{0x23});
        in.qsa_index_pages = 2;
        in.qsa_stream_kv.assign(6, std::byte{0x24});
        in.qsa_stream_index.assign(4, std::byte{0x25});
        in.qsa_stream_blocks = 3;
        in.qsa_stream_source_row = 1;
        const auto blob = encode_sidecar(in);
        expect(blob.size() == kSidecarHeaderBytes + 46, "a full sidecar carries every section");
        const auto out = decode_sidecar(blob);
        expect(out.has_value(), "a full sidecar decodes");
        if (out) {
            expect(out->ple_history == in.ple_history && out->ple_tail[0] == -5 &&
                       out->ple_tail[1] == 7 && out->ple_started && !out->ple_valid,
                   "the PLE history/tail/flags survive");
            expect(out->qsa_tail == in.qsa_tail && out->qsa_index == in.qsa_index &&
                       out->qsa_index_pages == 2,
                   "the QSA tail and page-major index survive");
            expect(out->qsa_stream_kv == in.qsa_stream_kv &&
                       out->qsa_stream_index == in.qsa_stream_index &&
                       out->qsa_stream_blocks == 3 && out->qsa_stream_source_row == 1,
                   "the streamed-QSA blocks/source row survive");
        }
        auto bad_magic = blob;
        bad_magic[0] = std::byte{0};
        expect(!decode_sidecar(bad_magic).has_value(), "a wrong sidecar magic is refused");
        auto bad_version = blob;
        bad_version[4] = std::byte{3};
        expect(!decode_sidecar(bad_version).has_value(), "a wrong sidecar version is refused");
        {
            CheckpointSidecar loop = in;
            loop.loop_passes = 1;
            loop.loop_qsa_passes = 2;
            loop.loop_base_slots = 2;
            loop.loop_qsa_blocks = 3;
            loop.loop_qsa_tail_one = 2;
            loop.loop_kv.assign(4, std::byte{0x26});
            loop.loop_state_images.assign(8, std::byte{0x27});
            loop.loop_qsa_tails.assign(2, std::byte{0x28});
            loop.loop_qsa_stream_kv.assign(10, std::byte{0x29});
            loop.loop_qsa_stream_index.assign(4, std::byte{0x2a});
            const auto loop_blob = encode_sidecar(loop);
            const auto loop_out = decode_sidecar(loop_blob);
            expect(loop_out.has_value() && loop_out->loop_passes == 1 &&
                       loop_out->loop_qsa_passes == 2 && loop_out->loop_base_slots == 2 &&
                       loop_out->loop_qsa_blocks == 3 && loop_out->loop_qsa_tail_one == 2 &&
                       loop_out->loop_kv == loop.loop_kv &&
                       loop_out->loop_state_images == loop.loop_state_images &&
                       loop_out->loop_qsa_tails == loop.loop_qsa_tails &&
                       loop_out->loop_qsa_stream_kv == loop.loop_qsa_stream_kv &&
                       loop_out->loop_qsa_stream_index == loop.loop_qsa_stream_index,
                   "loop sidecar fields survive version-2 roundtrip");
        }
        {
            // A version-1 blob (80-byte header, no loop fields) still decodes; older records from
            // the previous build must stay usable for T=1.
            auto v1 = blob;
            v1[4] = std::byte{1};
            v1.erase(v1.begin() + 80, v1.begin() + static_cast<std::ptrdiff_t>(kSidecarHeaderBytes));
            const auto old = decode_sidecar(v1);
            expect(old.has_value() && old->loop_passes == 0 && old->ple_history == in.ple_history,
                   "a version-1 sidecar decodes with no loop fields");
        }
        auto bad_flags = blob;
        bad_flags[24] = std::byte{4};
        expect(!decode_sidecar(bad_flags).has_value(), "unknown PLE flags are refused");
        expect(!decode_sidecar(std::span<const std::byte>(blob).first(blob.size() - 1)).has_value(),
               "a truncated sidecar is refused");
        std::vector<std::byte> longer(blob);
        longer.push_back(std::byte{0});
        expect(!decode_sidecar(longer).has_value(), "a sidecar with trailing bytes is refused");
    }

    {
        // task-39: v2 per-slot shards select only the requested base slot; v1 decode remains.
        constexpr std::size_t kSlotBytes = 64, kSidecarBytes = 32, kTailBytes = 8;
        std::vector<std::byte> image(4 * kSlotBytes), sidecar(4 * kSidecarBytes),
            tail(kTailBytes, std::byte{9});
        for (std::size_t i = 0; i < image.size(); ++i) image[i] = std::byte(i & 0xff);
        for (std::size_t i = 0; i < sidecar.size(); ++i) sidecar[i] = std::byte(0x80 + (i & 0x3f));
        std::vector<std::vector<std::byte>> shards;
        for (std::uint32_t slot = 0; slot < 4; ++slot) {
            shards.push_back(ninfer::core::lmcache::encode_state_shard_v2(
                slot, kSlotBytes,
                std::span<const std::byte>(image).subspan(slot * kSlotBytes, kSlotBytes),
                tail,
                std::span<const std::byte>(sidecar).subspan(slot * kSidecarBytes, kSidecarBytes),
                slot * 8, 8, 2503));
        }
        const auto idx = ninfer::core::lmcache::select_state_shard_v2(shards, 2);
        const auto view = ninfer::core::lmcache::decode_state_shard_v2(shards[idx]);
        expect(idx == 2 && view.has_value() && view->slot_index == 2 &&
                   view->slot_bytes == kSlotBytes && view->valid_tokens == 2503 &&
                   view->image[0] == image[128] && view->sidecar[0] == sidecar[64] &&
                   view->sidecar[view->qsa_tail_offset] == sidecar[64 + 16],
               "v2 state shard selection fetches only target slot image+sidecar+QSA slice");
        auto bad = shards[0];
        bad[4] = std::byte{3};
        expect(!ninfer::core::lmcache::decode_state_shard_v2(bad).has_value(),
               "wrong state shard version is refused");
        const ninfer::core::lmcache::StateShardV2GroupLayout group{4, 64, 32, 8};
        expect(group.object_bytes() == 48 + 64 + 32 + 8 &&
                   ninfer::core::lmcache::state_shard_v2_salt("l7b1", 2) !=
                       ninfer::core::lmcache::state_shard_v2_salt("l7b1", 3),
               "v2 group registers one fixed shard shape and a distinct salt per slot");
    }

    std::printf("%s\n", failures == 0 ? "ALL OK" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
