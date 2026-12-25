// LMCache state v2 (opt-in): per-pass shards.
//
// These are host checks of the shard planner and reassembler: the per-pass image and QSA-tail
// slices must land in the shard named by their slot, the shared sidecar must survive a strip/pad
// round trip, and the v1 whole-state object stays untouched.

#include "core/lmcache_state_payload.h"
#include "core/lmcache_retry.h"
#include "core/lmcache_lane_hint.h"
#include "core/lmcache_publish_policy.h"
#include "core/lmcache_fetch_cost.h"
#include "core/lmcache_sidecar.h"
#include "core/lmcache_state_v2.h"
#include "models/common/text_arch/program/storage/checkpoint_stream_export.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace {

using ninfer::core::lmcache::CheckpointSidecar;
using ninfer::core::lmcache::decode_sidecar;
using ninfer::core::lmcache::decode_state_object;
using ninfer::core::lmcache::decode_state_shard_v2;
using ninfer::core::lmcache::decode_state_v2_shards;
using ninfer::core::lmcache::default_lmcache_connections;
using ninfer::core::lmcache::destination_lane_slot;
using ninfer::core::lmcache::encode_sidecar;
using ninfer::core::lmcache::encode_state_object;
using ninfer::core::lmcache::encode_state_shard_v2;
using ninfer::core::lmcache::encode_state_v2_shards;
using ninfer::core::lmcache::select_state_shard_v2;
using ninfer::core::lmcache::kSidecarHeaderBytes;
using ninfer::core::lmcache::kStateShardHeaderBytes;
using ninfer::core::lmcache::kLmcacheFetchRetryAttempts;
using ninfer::core::lmcache::lane_fetch_concurrency;
using ninfer::core::lmcache::kLmcacheFetchRetryBaseMs;
using ninfer::core::lmcache::lmcache_fetch_miss_retryable;
using ninfer::core::lmcache::lmcache_fetch_retry_allowed;
using ninfer::core::lmcache::lmcache_fetch_retry_delay_ms;
using ninfer::core::lmcache::lmcache_prefetch_hit_covers;
using ninfer::core::lmcache::lmcache_publishable_prefix;
using ninfer::core::lmcache::lmcache_fetch_cost;
using ninfer::core::lmcache::state_object_bytes;
using ninfer::core::lmcache::state_shard_v2_salt;
using ninfer::core::lmcache::state_v2_padded_sidecar_bytes;
using ninfer::core::lmcache::state_v2_pass_count;
using ninfer::core::lmcache::StateShardV2GroupLayout;

std::vector<std::byte> bytes_of(std::size_t size, unsigned char seed) {
    std::vector<std::byte> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<std::byte>((seed + i) & 0xFF);
    }
    return out;
}

std::vector<std::byte> concat(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    std::vector<std::byte> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int failures = 0;
    const auto expect = [&](bool condition, const char* what) {
        std::printf("%s %s\n", condition ? "ok  " : "FAIL", what);
        if (!condition) { ++failures; }
    };

    constexpr std::size_t kImage = 64;
    constexpr std::size_t kTail  = 16;
    constexpr std::size_t kSidecarCap = 256;
    constexpr std::uint32_t kValid = 2503;
    const auto image0 = bytes_of(kImage, 0x10);
    const auto image1 = bytes_of(kImage, 0x40);
    const auto image2 = bytes_of(kImage, 0x70);
    const auto tail0  = bytes_of(8, 0x90);
    const auto tail1  = bytes_of(8, 0xa0);
    const auto tail2  = bytes_of(8, 0xb0);
    const auto tail   = bytes_of(kTail, 0x33);

    CheckpointSidecar source;
    source.ple_history = bytes_of(5, 0x01);
    source.ple_tail[0] = -4;
    source.ple_tail[1] = 9;
    source.ple_started = true;
    source.ple_valid   = true;
    source.qsa_tail    = tail0;
    source.qsa_index   = bytes_of(7, 0x22);
    source.qsa_stream_kv = bytes_of(6, 0x24);
    source.qsa_stream_index = bytes_of(4, 0x25);
    source.qsa_stream_blocks = 3;
    source.qsa_stream_source_row = 1;
    source.loop_passes = 2;
    source.loop_qsa_passes = 3;
    source.loop_base_slots = 4;
    source.loop_qsa_blocks = 4;
    source.loop_qsa_tail_one = 8;
    source.loop_kv = bytes_of(12, 0x26);
    source.loop_state_images = concat(image1, image2);
    source.loop_qsa_tails = concat(tail1, tail2);
    source.loop_qsa_stream_kv = bytes_of(6, 0x29);
    source.loop_qsa_stream_index = bytes_of(3, 0x2a);
    const auto blob = encode_sidecar(source);
    expect(decode_sidecar(blob).has_value(), "the source sidecar is valid");

    {
        std::string error;
        const auto shards = encode_state_v2_shards(image0, blob, tail, kValid, kImage,
                                                   kSidecarCap, &error);
        expect(shards.has_value() && shards->size() == 3,
               "one v2 shard per pass (pass 0 + two loop passes)");
        const StateShardV2GroupLayout group{3, kImage, kSidecarCap, kTail};
        expect(group.object_bytes() == kStateShardHeaderBytes + kImage + kTail + kSidecarCap,
               "the group registers one fixed shard shape");
        if (shards) {
            bool sizes = shards->size() == 3;
            for (const auto& shard : *shards) {
                sizes = sizes && shard.size() == group.object_bytes();
            }
            expect(sizes, "every shard has the registered object size");
            const std::vector<std::vector<std::byte>> expected_images{image0, image1, image2};
            const std::vector<std::vector<std::byte>> expected_tails{tail0, tail1, tail2};
            bool slots_ok = true, images_ok = true, tails_ok = true, metadata_ok = true;
            for (std::uint32_t slot = 0; slot < 3; ++slot) {
                const auto view = decode_state_shard_v2((*shards)[slot]);
                slots_ok = slots_ok && view && view->slot_index == slot &&
                           view->slot_bytes == kImage && view->valid_tokens == kValid;
                images_ok = images_ok && view &&
                            std::equal(view->image.begin(), view->image.end(),
                                       expected_images[slot].begin());
                tails_ok = tails_ok && view &&
                           std::equal(view->tail.begin(), view->tail.end(), tail.begin());
                const auto actual = view ? state_v2_padded_sidecar_bytes(view->sidecar)
                                         : std::nullopt;
                const auto slice =
                    view ? std::span<const std::byte>(view->sidecar)
                               .subspan(view->qsa_tail_offset, view->qsa_tail_bytes)
                         : std::span<const std::byte>{};
                metadata_ok = metadata_ok && view && actual && view->qsa_tail_bytes == 8 &&
                              view->qsa_tail_offset ==
                                  kSidecarHeaderBytes + (slot == 0 ? source.ple_history.size() : 0) &&
                              static_cast<std::size_t>(view->qsa_tail_offset) +
                                      view->qsa_tail_bytes <= *actual &&
                              std::equal(slice.begin(), slice.end(),
                                         expected_tails[slot].begin());
            }
            expect(slots_ok, "every shard names its own pass slot and the shared valid_tokens");
            expect(images_ok, "each pass image lands in its own slot's image region");
            expect(tails_ok, "the L7-b tail region is the same in every pass shard");
            expect(metadata_ok, "qsa_tail_offset/bytes point at that pass's QSA tail slice");

            const auto salt0 = state_shard_v2_salt("l7b1", 0);
            const auto salt1 = state_shard_v2_salt("l7b1", 1);
            const auto salt2 = state_shard_v2_salt("l7b1", 2);
            expect(salt0 != salt1 && salt1 != salt2 && salt0 != salt2 && salt0 != "l7b1",
                   "the cache salt is unique per pass slot and differs from the v1 base salt");
            expect(salt2 == "l7b1:v2s2:2", "the salt names the slot and v2 payload version");

            const auto pass_count = state_v2_pass_count(
                decode_state_shard_v2((*shards)[0])->sidecar);
            expect(pass_count && *pass_count == 3,
                   "the slot-0 sidecar describes the target pass count");
            expect(select_state_shard_v2(*shards, 1) == 1 &&
                       select_state_shard_v2(*shards, 3) == -1,
                   "slot selection picks only the shard naming the requested pass slot");

            std::string error2;
            const auto assembled = decode_state_v2_shards(*shards, kImage, kTail, &error2);
            expect(assembled.has_value(), "the three pass shards reassemble");
            if (assembled) {
                expect(assembled->image == image0 && assembled->tail == tail &&
                           assembled->valid_tokens == kValid && assembled->slots == 3,
                       "the assembled pass-0 image, tail and valid_tokens survive");
                const auto full = decode_sidecar(assembled->sidecar);
                expect(full.has_value(), "the assembled sidecar decodes");
                if (full) {
                    expect(full->loop_passes == 2 && full->loop_base_slots == 4 &&
                               full->loop_qsa_passes == 3 && full->loop_qsa_blocks == 4,
                           "loop metadata survives");
                    expect(full->qsa_tail == tail0 && full->loop_qsa_tail_one == 8 &&
                               full->loop_qsa_tails == concat(tail1, tail2),
                           "pass 0 and loop-pass QSA tails are assembled from their own shards");
                    expect(full->loop_state_images == concat(image1, image2),
                           "loop-pass state images are assembled from their own shards");
                    expect(full->ple_history == source.ple_history &&
                               full->ple_tail[0] == -4 && full->ple_tail[1] == 9 &&
                               full->ple_started && full->ple_valid,
                           "shared PLE fields survive in slot 0");
                    expect(full->qsa_index == source.qsa_index &&
                               full->qsa_stream_kv == source.qsa_stream_kv &&
                               full->qsa_stream_index == source.qsa_stream_index &&
                               full->qsa_stream_blocks == 3 &&
                               full->qsa_stream_source_row == 1 && full->loop_kv == source.loop_kv &&
                               full->loop_qsa_stream_kv == source.loop_qsa_stream_kv &&
                               full->loop_qsa_stream_index == source.loop_qsa_stream_index,
                           "shared QSA index/stream and loop-KV fields survive in slot 0");
                }
            }

            // Wrong order / missing pass / corrupt padding must all be refused, never misread.
            auto wrong = *shards;
            std::swap(wrong[0], wrong[1]);
            expect(!decode_state_v2_shards(wrong, kImage, kTail).has_value(),
                   "shards in the wrong slot order are refused");
            std::vector<std::vector<std::byte>> missing(shards->begin(), shards->end() - 1);
            expect(!decode_state_v2_shards(missing, kImage, kTail).has_value(),
                   "a missing pass shard is refused");
            auto truncated = *shards;
            truncated[1].pop_back();
            expect(!decode_state_v2_shards(truncated, kImage, kTail).has_value(),
                   "a truncated pass shard is refused");
            auto bad_padding = *shards;
            const auto bad_view = decode_state_shard_v2(bad_padding[1]);
            expect(bad_view.has_value(), "the pass-1 shard decodes before padding tamper");
            if (bad_view) {
                bad_padding[1].back() = std::byte{0x5a};
                expect(!decode_state_v2_shards(bad_padding, kImage, kTail).has_value(),
                       "non-zero shard sidecar padding is refused");
            }
        }
    }

    // A single-pass checkpoint with no sidecar: one shard, empty sidecar, no padding needed.
    {
        std::string error;
        const auto shards = encode_state_v2_shards(image0, {}, tail, kValid, kImage, 0, &error);
        expect(shards.has_value() && shards->size() == 1 &&
                   (*shards)[0].size() == kStateShardHeaderBytes + kImage + kTail,
               "a no-sidecar T=1 record is one shard with no sidecar region");
        if (shards) {
            const auto view = decode_state_shard_v2((*shards)[0]);
            expect(view && view->slot_index == 0 && view->qsa_tail_offset == 0 &&
                       view->qsa_tail_bytes == 0 && view->sidecar.empty(),
                   "the no-sidecar shard carries no QSA slice");
            const auto assembled = decode_state_v2_shards(*shards, kImage, kTail, &error);
            expect(assembled && assembled->image == image0 && assembled->sidecar.empty() &&
                       assembled->valid_tokens == kValid && assembled->slots == 1,
                   "the no-sidecar shard reassembles without inventing a sidecar");
        }
        // Empty source sidecar but a registered non-zero capacity: the zero region means "none".
        const auto padded = encode_state_v2_shards(image0, {}, tail, kValid, kImage, 32, &error);
        if (padded) {
            const auto assembled = decode_state_v2_shards(*padded, kImage, kTail, &error);
            expect(assembled && assembled->sidecar.empty() && assembled->slots == 1,
                   "all-zero sidecar padding is treated as no sidecar");
        } else {
            expect(false, "empty sidecar should fit a non-zero shard capacity");
        }
    }

    {
        // v1 -> v2 migration schema: a usable old whole-state object (valid 302 of a 309-token
        // prompt) decodes through the v1 reader and re-encodes as the v2 pass shard with the same
        // image/tail/sidecar and valid_tokens. The publish policy accepts only the suffix record.
        constexpr std::size_t kV1SidecarCap = 512; // source sidecar includes loop state, v2 strips it
        const auto v1_object = encode_state_object(image0, 302, tail, kTail, blob, kV1SidecarCap);
        const auto v1_view   = decode_state_object(v1_object, kImage, kTail, kV1SidecarCap);
        expect(v1_view.has_value(), "the old v1 object used for migration decodes");
        if (v1_view) {
            std::vector<std::byte> tail_region(kTail, std::byte{0});
            std::copy(v1_view->tail.begin(), v1_view->tail.end(), tail_region.begin());
            std::string error;
            const auto migrated = encode_state_v2_shards(v1_view->image, v1_view->sidecar,
                                                         tail_region, 302, kImage, kSidecarCap,
                                                         &error);
            expect(migrated.has_value() && migrated->size() == 3,
                   "a v1 record re-encodes as one v2 shard per pass");
            if (migrated) {
                const auto restored = decode_state_v2_shards(*migrated, kImage, kTail, &error);
                expect(restored && restored->image == image0 && restored->valid_tokens == 302 &&
                           restored->tail == tail_region,
                       "the migrated v2 shard keeps the valid suffix and state image");
                if (restored) {
                    const auto out_sidecar = decode_sidecar(restored->sidecar);
                    expect(out_sidecar.has_value() &&
                               out_sidecar->ple_history == source.ple_history &&
                               out_sidecar->qsa_tail == source.qsa_tail &&
                               out_sidecar->qsa_stream_kv == source.qsa_stream_kv,
                           "the migrated v2 shard keeps the v1 sidecar fields");
                }
            }
            expect(lmcache_publishable_prefix(302, 309) && !lmcache_publishable_prefix(302, 302),
                   "migration publishes only a v1 record with a suffix");
        }
    }

    {
        // A sidecar that does not fit the registered per-shard region is refused at encode.
        std::string error;
        const auto shards = encode_state_v2_shards(image0, blob, tail, kValid, kImage, 16, &error);
        expect(!shards.has_value() && !error.empty(),
               "an oversized shard sidecar is refused with a reason");
        auto corrupt = blob;
        corrupt[0] = std::byte{0};
        const auto bad_source = encode_state_v2_shards(image0, corrupt, tail, kValid, kImage,
                                                       kSidecarCap, &error);
        expect(!bad_source.has_value(), "a malformed source sidecar is refused");
    }

    {
        // The default v1 whole-state object and its decode are unchanged and distinct from v2.
        const auto object = encode_state_object(image0, kValid, tail, kTail);
        const auto view   = decode_state_object(object, kImage, kTail);
        expect(view && view->valid_tokens == kValid && view->image.size() == kImage &&
                   view->tail.size() == kTail,
               "v1 whole-state encode/decode remains intact");
        expect(state_object_bytes(kImage, kTail) == 4 + kImage + kTail &&
                   object.size() != StateShardV2GroupLayout{3, kImage, kSidecarCap, kTail}
                                         .object_bytes(),
               "v1 object geometry differs from the v2 shard geometry");
        expect(state_shard_v2_salt("l7b1", 0) != "l7b1", "v2 salt never aliases the v1 key");
    }

    {
        // (b) prepare_retrieve missed is a transient race after has() returned true; a real lookup
        // miss is not retried. The policy is pure so it is testable without a live server.
        expect(lmcache_fetch_miss_retryable("prepare_retrieve missed") &&
                   lmcache_fetch_miss_retryable("prefix: prepare_retrieve missed (row busy)"),
               "prepare_retrieve missed is classified as a retryable fetch race");
        expect(!lmcache_fetch_miss_retryable("not cached") &&
                   !lmcache_fetch_miss_retryable("receive failed: Resource temporarily unavailable") &&
                   !lmcache_fetch_miss_retryable("prepare_retrieve failed"),
               "real lookup misses and other errors are not retried as prefetch races");
        expect(kLmcacheFetchRetryAttempts == 5 && kLmcacheFetchRetryBaseMs == 40,
               "the retry budget is five attempts with a 40 ms base backoff");
        expect(lmcache_fetch_retry_delay_ms(0) == 40 && lmcache_fetch_retry_delay_ms(1) == 80 &&
                   lmcache_fetch_retry_delay_ms(2) == 160 &&
                   lmcache_fetch_retry_delay_ms(3) == 320 &&
                   lmcache_fetch_retry_delay_ms(99) == 640,
               "the backoff doubles per failed attempt and caps the shift");
        expect(lmcache_fetch_retry_allowed(0, "prepare_retrieve missed") &&
                   lmcache_fetch_retry_allowed(kLmcacheFetchRetryAttempts - 2,
                                               "prepare_retrieve missed") &&
                   !lmcache_fetch_retry_allowed(kLmcacheFetchRetryAttempts - 1,
                                                "prepare_retrieve missed") &&
                   !lmcache_fetch_retry_allowed(0, "not cached"),
               "retry stops at the attempt budget and only for the prefetch race");
        expect(lmcache_prefetch_hit_covers(2432, 2432) &&
                   lmcache_prefetch_hit_covers(2503, 2432) &&
                   !lmcache_prefetch_hit_covers(2432, 4480) &&
                   !lmcache_prefetch_hit_covers(0, 2432),
               "a prefetch hit must cover the requested range; a shorter prefix is a miss");
    }

    {
        // Destination lane hints are validated against the configured C, not a hardcoded lane
        // count. The gate covers both C=2 and C=4; no hint (and an out-of-range hint) safely uses 0.
        for (const std::uint32_t c : {2U, 4U}) {
            expect(lane_fetch_concurrency(c) == c &&
                       default_lmcache_connections(c) == c * c &&
                       destination_lane_slot(std::nullopt, c) == 0 &&
                       destination_lane_slot(0, c) == 0 &&
                       destination_lane_slot(c - 1, c) == c - 1 &&
                       destination_lane_slot(c, c) == 0 &&
                       destination_lane_slot(c + 3, c) == 0,
                   c == 2 ? "C=2 lane hint and fetch concurrency resolve from C"
                          : "C=4 lane hint and fetch concurrency resolve from C");
        }
        expect(lane_fetch_concurrency(0) == 1 && destination_lane_slot(0, 0) == 0,
               "a zero concurrency configuration clamps to one connection and lane 0");
    }

    {
        // A byte record with valid_tokens == prompt covers the whole prompt and cannot be restored
        // (no final hidden activation); publishing it would hide the shorter usable capture.
        expect(lmcache_publishable_prefix(2496, 2503) &&
                   lmcache_publishable_prefix(2503, 2504) &&
                   !lmcache_publishable_prefix(2503, 2503) &&
                   !lmcache_publishable_prefix(2534, 2503) &&
                   !lmcache_publishable_prefix(0, 2503),
               "only a byte record with a real suffix is publishable");
    }

    {
        // Geometry-only fetch cost hint: v2 primary is one pass shard per expected pass; the v1
        // fallback is the registered whole-state object. The default/no-v1 backend reports zero
        // fallback and v1-primary reports the whole object as primary.
        const auto v2 = lmcache_fetch_cost(64, 16, 256, 64, 16, 1, 309, true, true);
        expect(v2.primary_bytes == kStateShardHeaderBytes + 64 + 16 + 64 &&
                   v2.fallback_bytes == state_object_bytes(64, 16, 256) &&
                   v2.prompt_tokens == 309,
               "the v1 fallback and v2 primary byte costs are geometry-derived");
        const auto two = lmcache_fetch_cost(64, 16, 256, 64, 16, 2, 309, true, true);
        expect(two.primary_bytes == 2 * v2.primary_bytes,
               "a looped request's primary cost scales with its passes");
        const auto v1 = lmcache_fetch_cost(64, 16, 256, 0, 0, 1, 309, false, false);
        expect(v1.primary_bytes == state_object_bytes(64, 16, 256) &&
                   v1.fallback_bytes == 0,
               "a v1-primary backend reports no v1 fallback cost");
        const auto no_fallback = lmcache_fetch_cost(64, 16, 256, 64, 16, 1, 309, true, false);
        expect(no_fallback.fallback_bytes == 0,
               "a backend without a v1 bridge reports zero fallback bytes");
    }

    {
        // (a) finish-time streamed-QSA export: a direct bound-row export wins; when it produced
        // nothing (address already deactivated), the detach snapshot supplies pass-0 rows so the
        // publish guard no longer sees qsa_stream_blocks == 0 and skips the record.
        using ninfer::models::text_arch::detail::apply_finish_qsa_stream_fallback;
        const std::vector<std::vector<std::byte>> rows_kv{bytes_of(12, 0x51), bytes_of(9, 0x61)};
        const std::vector<std::vector<std::byte>> rows_index{bytes_of(6, 0x52),
                                                             bytes_of(4, 0x62)};
        std::vector<std::byte> out_kv, out_index;
        std::uint32_t out_blocks = 0;
        expect(apply_finish_qsa_stream_fallback(0, 634, rows_kv, rows_index, &out_kv, &out_index,
                                                &out_blocks) &&
                   out_blocks == 634 && out_kv == rows_kv[0] && out_index == rows_index[0],
               "a finish export with no bound row takes the detach snapshot's pass-0 QSA rows");
        std::vector<std::byte> keep_kv = bytes_of(3, 0x77), keep_index = bytes_of(2, 0x78);
        std::uint32_t keep_blocks = 11;
        expect(!apply_finish_qsa_stream_fallback(11, 634, rows_kv, rows_index, &keep_kv,
                                                 &keep_index, &keep_blocks) &&
                   keep_blocks == 11 && keep_kv.size() == 3 && keep_index.size() == 2,
               "a direct bound-row export is never overwritten by the fallback");
        expect(!apply_finish_qsa_stream_fallback(0, 0, rows_kv, rows_index, &out_kv, &out_index,
                                                 &out_blocks) &&
                   !apply_finish_qsa_stream_fallback(0, 634, rows_kv, {}, &out_kv, &out_index,
                                                     &out_blocks) &&
                   !apply_finish_qsa_stream_fallback(0, 634, {}, rows_index, &out_kv, &out_index,
                                                     &out_blocks),
               "empty or mismatched snapshot rows are refused");
    }

    std::printf("%s\n", failures == 0 ? "ALL OK" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
