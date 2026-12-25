#pragma once

// LMCache state v2 (opt-in): the per-pass state slots of one checkpoint travel as separately
// addressable fixed-shape objects.
//
// A checkpoint owns one base state image (pass 0) plus one state image per extra loop pass. The
// loop images and their QSA tails currently ride inside the CheckpointSidecar, which is a single
// opaque blob and has to be zero padded to its registered capacity in the v1 whole-state object.
// v2 moves each pass image into its own shard's image region, keeps only that pass's QSA tail in
// the shard sidecar, and leaves the shared sidecar fields (PLE history, QSA index, streamed rows,
// pass>=1 KV runs) in the pass-0 shard. A T=1 record has exactly one shard.
//
// The helper is pure host code: no engine, transport or device types. generation_service uses it
// to build shards before publish and to reassemble a checkpoint after fetching the target shards.
//
// The sidecar region of a shard is a fixed registered capacity. Its actual encoded length is
// recovered from the CheckpointSidecar header, and the zero padding is verified here rather than
// fed to decode_sidecar (which requires an exact length).

#include "core/lmcache_sidecar.h"
#include "core/lmcache_state_payload.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::core::lmcache {

// Length of the sidecar actually encoded at the front of a zero-padded shard-sidecar capacity.
// Empty/all-zero returns 0 (the checkpoint has no sidecar). The trailing bytes must be zero: a
// non-zero tail means the capacity was written by another geometry and is refused.
[[nodiscard]] inline std::optional<std::size_t>
state_v2_padded_sidecar_bytes(std::span<const std::byte> padded) {
    if (padded.empty()) { return std::size_t{0}; }
    bool any = false;
    for (const std::byte value : padded) {
        if (value != std::byte{0}) {
            any = true;
            break;
        }
    }
    if (!any) { return std::size_t{0}; }
    if (padded.size() < kSidecarHeaderV1Bytes) { return std::nullopt; }
    const std::byte* head = padded.data();
    if (sidecar_detail::get_u32(head) != kSidecarMagic) { return std::nullopt; }
    const auto version = sidecar_detail::get_u32(head + 4);
    std::size_t header = 0;
    if (version == 1U) {
        header = kSidecarHeaderV1Bytes;
    } else if (version == kSidecarVersion) {
        header = kSidecarHeaderBytes;
    } else {
        return std::nullopt;
    }
    if (padded.size() < header) { return std::nullopt; }
    std::uint64_t lkv = 0, lst = 0, ltl = 0, lskv = 0, lsidx = 0;
    if (version == kSidecarVersion) {
        lkv   = sidecar_detail::get_u64(head + 104);
        lst   = sidecar_detail::get_u64(head + 112);
        ltl   = sidecar_detail::get_u64(head + 120);
        lskv  = sidecar_detail::get_u64(head + 128);
        lsidx = sidecar_detail::get_u64(head + 136);
    }
    std::size_t remaining = padded.size() - header;
    for (const std::uint64_t part :
         {sidecar_detail::get_u64(head + 8), sidecar_detail::get_u64(head + 32),
          sidecar_detail::get_u64(head + 40), sidecar_detail::get_u64(head + 64),
          sidecar_detail::get_u64(head + 72), lkv, lst, ltl, lskv, lsidx}) {
        if (part > remaining) { return std::nullopt; }
        remaining -= static_cast<std::size_t>(part);
    }
    const std::size_t actual = padded.size() - remaining;
    for (std::size_t i = actual; i < padded.size(); ++i) {
        if (padded[i] != std::byte{0}) { return std::nullopt; }
    }
    return actual;
}

// How many state slots (pass 0 + loop passes) a shard-0 sidecar describes. Empty sidecar means a
// single-pass record.
[[nodiscard]] inline std::optional<std::uint32_t>
state_v2_pass_count(std::span<const std::byte> padded_sidecar, std::string* error = nullptr) {
    const auto actual = state_v2_padded_sidecar_bytes(padded_sidecar);
    if (!actual) {
        if (error != nullptr) { *error = "v2 sidecar padding is not a recognised sidecar"; }
        return std::nullopt;
    }
    if (*actual == 0) { return 1U; }
    const auto sidecar = decode_sidecar(padded_sidecar.first(*actual));
    if (!sidecar) {
        if (error != nullptr) { *error = "v2 sidecar is malformed"; }
        return std::nullopt;
    }
    if (sidecar->loop_passes == std::numeric_limits<std::uint32_t>::max()) {
        if (error != nullptr) { *error = "v2 sidecar pass count overflows"; }
        return std::nullopt;
    }
    return sidecar->loop_passes == 0 ? 1U : sidecar->loop_passes + 1U;
}

// Builds the shard objects for one checkpoint.
//
//   image          pass-0 state image (image_bytes long)
//   sidecar_blob   the encoded CheckpointSidecar; may be empty (model without PLE/QSA state)
//   tail           the whole tail region (tail_bytes long, already zero padded by the caller)
//   sidecar_slice_bytes  the registered per-shard sidecar capacity
//
// Pass p>=1 images come from sidecar.loop_state_images and their tails from sidecar.loop_qsa_tails.
// The returned objects are in slot order 0..T-1 and are all exactly
// kStateShardHeaderBytes + image_bytes + tail.size() + sidecar_slice_bytes long.
[[nodiscard]] inline std::optional<std::vector<std::vector<std::byte>>>
encode_state_v2_shards(std::span<const std::byte> image, std::span<const std::byte> sidecar_blob,
                       std::span<const std::byte> tail, std::uint32_t valid_tokens,
                       std::size_t image_bytes, std::size_t sidecar_slice_bytes,
                       std::string* error = nullptr) {
    const auto fail = [error](std::string message) {
        if (error != nullptr) { *error = std::move(message); }
        return std::optional<std::vector<std::vector<std::byte>>>{};
    };
    if (image_bytes == 0 || image.size() != image_bytes ||
        image_bytes > std::numeric_limits<std::uint32_t>::max()) {
        return fail("v2 state image geometry is invalid");
    }
    if (tail.size() > std::numeric_limits<std::uint32_t>::max() ||
        sidecar_slice_bytes > std::numeric_limits<std::uint32_t>::max()) {
        return fail("v2 tail or sidecar capacity exceeds uint32");
    }
    CheckpointSidecar base;
    if (!sidecar_blob.empty()) {
        const auto decoded = decode_sidecar(sidecar_blob);
        if (!decoded) { return fail("v2 source sidecar is malformed"); }
        base = *decoded;
    }
    if (base.loop_passes == std::numeric_limits<std::uint32_t>::max()) {
        return fail("v2 source loop pass count overflows");
    }
    const std::size_t passes = base.loop_passes == 0 ? 1U : 1U + base.loop_passes;
    if (passes > 1) {
        if (base.loop_state_images.size() != (passes - 1U) * image_bytes) {
            return fail("v2 loop state images do not match the image geometry");
        }
        if (base.loop_qsa_tails.size() != (passes - 1U) * base.loop_qsa_tail_one) {
            return fail("v2 loop QSA tails do not match the sidecar geometry");
        }
    } else if (!base.loop_state_images.empty() || !base.loop_qsa_tails.empty()) {
        return fail("v2 single-pass record carries loop state images");
    }

    std::vector<std::vector<std::byte>> shards;
    shards.reserve(passes);
    for (std::size_t pass = 0; pass < passes; ++pass) {
        const auto pass_image =
            pass == 0 ? image
                      : std::span<const std::byte>(base.loop_state_images)
                            .subspan((pass - 1U) * image_bytes, image_bytes);
        const auto pass_tail =
            pass == 0 ? std::span<const std::byte>(base.qsa_tail)
                      : std::span<const std::byte>(base.loop_qsa_tails)
                            .subspan((pass - 1U) * base.loop_qsa_tail_one, base.loop_qsa_tail_one);
        if (pass_tail.size() > std::numeric_limits<std::uint32_t>::max()) {
            return fail("v2 QSA tail slice exceeds uint32");
        }
        std::vector<std::byte> padded_sidecar(sidecar_slice_bytes, std::byte{0});
        std::size_t qsa_offset = 0;
        if (!sidecar_blob.empty()) {
            CheckpointSidecar shard_sidecar;
            if (pass == 0) {
                shard_sidecar = base;
            } else {
                // The extra pass shards only need their own pass state, QSA tail and the loop
                // geometry; the shared fields are in the pass-0 shard and are assembled there.
                shard_sidecar.loop_passes     = base.loop_passes;
                shard_sidecar.loop_base_slots = base.loop_base_slots;
            }
            shard_sidecar.qsa_tail.assign(pass_tail.begin(), pass_tail.end());
            shard_sidecar.loop_state_images.clear();
            shard_sidecar.loop_qsa_tails.clear();
            shard_sidecar.loop_qsa_tail_one = 0;
            const auto encoded = encode_sidecar(shard_sidecar);
            if (encoded.size() > sidecar_slice_bytes) {
                return fail("v2 shard sidecar is " + std::to_string(encoded.size()) +
                            " B, over the registered " + std::to_string(sidecar_slice_bytes) +
                            " B capacity");
            }
            std::copy(encoded.begin(), encoded.end(), padded_sidecar.begin());
            qsa_offset = kSidecarHeaderBytes + shard_sidecar.ple_history.size();
            if (qsa_offset + pass_tail.size() > sidecar_slice_bytes) {
                return fail("v2 shard QSA tail lies outside the registered sidecar region");
            }
        }
        shards.push_back(encode_state_shard_v2(static_cast<std::uint32_t>(pass),
                                               static_cast<std::uint32_t>(image_bytes), pass_image,
                                               tail, padded_sidecar,
                                               static_cast<std::uint32_t>(qsa_offset),
                                               static_cast<std::uint32_t>(pass_tail.size()),
                                               valid_tokens));
    }
    return shards;
}

struct StateV2Assembly {
    std::vector<std::byte> image;   // pass-0 state image
    std::vector<std::byte> sidecar; // re-encoded full CheckpointSidecar (empty when none)
    std::vector<std::byte> tail;    // whole tail region
    std::uint32_t valid_tokens = 0;
    std::uint32_t slots        = 0;
};

// Reassembles shards in slot order 0..T-1. Every pass image and QSA tail is taken from its own
// shard; shared sidecar fields come from slot 0. The QSA tail slice offset/bytes carried in each
// shard header are validated against the shard sidecar and used to cut that pass's tail.
[[nodiscard]] inline std::optional<StateV2Assembly>
decode_state_v2_shards(std::span<const std::vector<std::byte>> shards, std::size_t image_bytes,
                       std::size_t tail_bytes, std::string* error = nullptr) {
    const auto fail = [error](std::string message) {
        if (error != nullptr) { *error = std::move(message); }
        return std::optional<StateV2Assembly>{};
    };
    if (shards.empty()) { return fail("v2 record has no shard"); }
    std::vector<StateShardV2View> views;
    views.reserve(shards.size());
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto view = decode_state_shard_v2(shards[i]);
        if (!view) {
            return fail("v2 shard " + std::to_string(i) + " is malformed");
        }
        if (view->slot_index != i) {
            return fail("v2 shard " + std::to_string(i) + " names slot " +
                        std::to_string(view->slot_index));
        }
        if (view->slot_bytes != image_bytes || view->image.size() != image_bytes) {
            return fail("v2 shard " + std::to_string(i) + " image geometry does not match");
        }
        if (view->tail.size() != tail_bytes) {
            return fail("v2 shard " + std::to_string(i) + " tail geometry does not match");
        }
        if (i != 0 && view->valid_tokens != views.front().valid_tokens) {
            return fail("v2 shards disagree on valid_tokens");
        }
        views.push_back(*view);
    }

    const auto cut_qsa_tail = [&](std::size_t index) -> std::optional<std::span<const std::byte>> {
        const StateShardV2View& view = views[index];
        if (static_cast<std::size_t>(view.qsa_tail_offset) + view.qsa_tail_bytes >
            view.sidecar.size()) {
            return std::nullopt;
        }
        return view.sidecar.subspan(view.qsa_tail_offset, view.qsa_tail_bytes);
    };

    const auto actual0 = state_v2_padded_sidecar_bytes(views[0].sidecar);
    if (!actual0) { return fail("v2 shard 0 sidecar padding is malformed"); }
    const auto pass_tail0 = cut_qsa_tail(0);
    if (!pass_tail0) { return fail("v2 shard 0 QSA tail lies outside its sidecar region"); }
    if (*actual0 == 0) {
        if (shards.size() != 1 || !pass_tail0->empty()) {
            return fail("v2 record without a sidecar must have exactly one slot");
        }
        StateV2Assembly out;
        out.image.assign(views[0].image.begin(), views[0].image.end());
        out.tail.assign(views[0].tail.begin(), views[0].tail.end());
        out.valid_tokens = views[0].valid_tokens;
        out.slots        = 1;
        return out;
    }
    if (static_cast<std::size_t>(views[0].qsa_tail_offset) + views[0].qsa_tail_bytes > *actual0) {
        return fail("v2 shard 0 QSA tail extends into sidecar padding");
    }
    const auto sidecar0 = decode_sidecar(views[0].sidecar.first(*actual0));
    if (!sidecar0) { return fail("v2 shard 0 sidecar is malformed"); }
    const auto passes = state_v2_pass_count(views[0].sidecar, error);
    if (!passes) { return std::nullopt; }
    if (*passes != shards.size()) {
        return fail("v2 record carries " + std::to_string(shards.size()) +
                    " shard(s), sidecar describes " + std::to_string(*passes));
    }
    if (!std::equal(sidecar0->qsa_tail.begin(), sidecar0->qsa_tail.end(), pass_tail0->begin(),
                    pass_tail0->end())) {
        return fail("v2 shard 0 QSA tail slice disagrees with its sidecar");
    }

    StateV2Assembly out;
    out.image.assign(views[0].image.begin(), views[0].image.end());
    out.tail.assign(views[0].tail.begin(), views[0].tail.end());
    out.valid_tokens = views[0].valid_tokens;
    out.slots        = *passes;

    CheckpointSidecar full = *sidecar0;
    full.qsa_tail.assign(pass_tail0->begin(), pass_tail0->end());
    full.loop_state_images.clear();
    full.loop_qsa_tails.clear();
    full.loop_qsa_tail_one = 0;
    std::uint32_t tail_one = 0;
    for (std::size_t pass = 1; pass < shards.size(); ++pass) {
        const auto actual = state_v2_padded_sidecar_bytes(views[pass].sidecar);
        if (!actual || *actual == 0) {
            return fail("v2 shard " + std::to_string(pass) + " has no pass sidecar");
        }
        const auto tail = cut_qsa_tail(pass);
        if (!tail) {
            return fail("v2 shard " + std::to_string(pass) +
                        " QSA tail lies outside its sidecar region");
        }
        if (static_cast<std::size_t>(views[pass].qsa_tail_offset) + views[pass].qsa_tail_bytes >
            *actual) {
            return fail("v2 shard " + std::to_string(pass) +
                        " QSA tail extends into sidecar padding");
        }
        const auto sidecar = decode_sidecar(views[pass].sidecar.first(*actual));
        if (!sidecar) {
            return fail("v2 shard " + std::to_string(pass) + " sidecar is malformed");
        }
        if (sidecar->loop_passes != sidecar0->loop_passes ||
            sidecar->loop_base_slots != sidecar0->loop_base_slots) {
            return fail("v2 shard " + std::to_string(pass) + " loop geometry disagrees");
        }
        if (!std::equal(sidecar->qsa_tail.begin(), sidecar->qsa_tail.end(), tail->begin(),
                        tail->end())) {
            return fail("v2 shard " + std::to_string(pass) +
                        " QSA tail slice disagrees with its sidecar");
        }
        if (pass == 1) {
            tail_one = static_cast<std::uint32_t>(tail->size());
        } else if (tail->size() != tail_one) {
            return fail("v2 loop QSA tails have different sizes");
        }
        full.loop_state_images.insert(full.loop_state_images.end(), views[pass].image.begin(),
                                      views[pass].image.end());
        full.loop_qsa_tails.insert(full.loop_qsa_tails.end(), tail->begin(), tail->end());
    }
    full.loop_qsa_tail_one = tail_one;
    out.sidecar            = encode_sidecar(full);
    return out;
}

} // namespace ninfer::core::lmcache
