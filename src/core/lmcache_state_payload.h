#pragma once

// L7-b: the partial trailing chunk that rides in the LMCache state object.
//
// An LMCache key addresses whole chunks, so a prompt whose length is not a multiple of the chunk can
// only be published up to its last complete chunk. Measured on a 474-token prompt: the capture
// covered 467 tokens, the key ended at 384 (3 chunks), and the entry was restored as 384 -- the last
// 83 tokens were prefilled again on every reuse. The KV group cannot carry the rest (the server
// rejects a chunk index past the key with "Inline tensor group 0 chunk index out of range"), but the
// state object is not addressed per chunk: it is one blob per entry. So the tail travels there.
//
//     [u32 valid_tokens, little endian][state image][one tail chunk, zero padded]
//
// The lengths are not repeated inside the object. They are part of the registered shape (see
// LmcacheBackend::configure), so a client with different geometry computes a different object size
// and answers its own lookup with a miss instead of reading the image from the wrong offset. The
// salt carries a payload version for the same reason: an entry written under the old layout must
// not be decoded under this one.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::core::lmcache {

// LMCache state v2: one addressable shard per base state slot (and loop-pass slot). New entries use
// a new salt/version; v1 l7b1/q54s whole objects remain readable through decode_state_object.
inline constexpr std::uint32_t kStateShardMagic   = 0x3253464Eu; // "NFS2"
inline constexpr std::uint32_t kStateShardVersion = 2U;
inline constexpr std::size_t kStateShardHeaderBytes = 48;

struct StateShardV2View {
    std::uint32_t slot_index       = 0;
    std::uint32_t slot_bytes       = 0;
    std::uint32_t format_version   = 0;
    std::uint32_t valid_tokens     = 0;
    std::uint32_t qsa_tail_offset  = 0;
    std::uint32_t qsa_tail_bytes   = 0;
    std::span<const std::byte> image;
    std::span<const std::byte> tail;
    std::span<const std::byte> sidecar;
};

// A v2 state group addresses one shard per slot via a distinct cache salt suffix. Every shard has
// the same registered shape so the LMCache exact-group registration can stay single-shape.
struct StateShardV2GroupLayout {
    std::uint32_t slots               = 0;
    std::uint32_t slot_bytes          = 0;
    std::uint32_t sidecar_slice_bytes = 0;
    std::uint32_t tail_bytes          = 0;

    [[nodiscard]] std::size_t object_bytes() const noexcept {
        return kStateShardHeaderBytes + slot_bytes + tail_bytes + sidecar_slice_bytes;
    }
};

[[nodiscard]] inline std::string state_shard_v2_salt(std::string_view base_salt,
                                                     std::uint32_t slot_index) {
    return std::string(base_salt) + ":v2s" + std::to_string(slot_index) + ":" +
           std::to_string(kStateShardVersion);
}

inline std::vector<std::byte> encode_state_shard_v2(
    std::uint32_t slot_index, std::uint32_t slot_bytes, std::span<const std::byte> image,
    std::span<const std::byte> tail, std::span<const std::byte> sidecar,
    std::uint32_t qsa_tail_offset, std::uint32_t qsa_tail_bytes, std::uint32_t valid_tokens) {
    if (image.size() != slot_bytes || qsa_tail_bytes > sidecar.size() ||
        static_cast<std::size_t>(qsa_tail_offset) + qsa_tail_bytes > sidecar.size()) {
        throw std::invalid_argument("state shard v2 geometry is invalid");
    }
    std::vector<std::byte> out(kStateShardHeaderBytes + image.size() + tail.size() + sidecar.size(),
                               std::byte{0});
    auto put = [&](std::size_t offset, std::uint32_t value) {
        for (int i = 0; i < 4; ++i)
            out[offset + i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFu);
    };
    put(0, kStateShardMagic); put(4, kStateShardVersion); put(8, slot_index);
    put(12, slot_bytes); put(16, static_cast<std::uint32_t>(image.size()));
    put(20, static_cast<std::uint32_t>(tail.size()));
    put(24, static_cast<std::uint32_t>(sidecar.size()));
    put(28, qsa_tail_offset); put(32, qsa_tail_bytes); put(36, valid_tokens);
    std::copy(image.begin(), image.end(), out.begin() + kStateShardHeaderBytes);
    std::copy(tail.begin(), tail.end(), out.begin() + kStateShardHeaderBytes + image.size());
    std::copy(sidecar.begin(), sidecar.end(),
              out.begin() + kStateShardHeaderBytes + image.size() + tail.size());
    return out;
}

inline std::optional<StateShardV2View> decode_state_shard_v2(std::span<const std::byte> object) {
    if (object.size() < kStateShardHeaderBytes) { return std::nullopt; }
    auto get = [&](std::size_t offset) {
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i)
            value |= static_cast<std::uint32_t>(std::to_integer<unsigned>(object[offset + i])) << (8 * i);
        return value;
    };
    if (get(0) != kStateShardMagic || get(4) != kStateShardVersion) { return std::nullopt; }
    StateShardV2View view;
    view.slot_index = get(8); view.slot_bytes = get(12);
    const auto image_bytes = get(16); const auto tail_bytes = get(20);
    const auto sidecar_bytes = get(24); view.qsa_tail_offset = get(28);
    view.qsa_tail_bytes = get(32); view.valid_tokens = get(36);
    const auto total = static_cast<std::uint64_t>(kStateShardHeaderBytes) + image_bytes +
                       tail_bytes + sidecar_bytes;
    if (image_bytes != view.slot_bytes || total != object.size() ||
        static_cast<std::uint64_t>(view.qsa_tail_offset) + view.qsa_tail_bytes > sidecar_bytes) {
        return std::nullopt;
    }
    std::size_t at = kStateShardHeaderBytes;
    view.image = object.subspan(at, image_bytes); at += image_bytes;
    view.tail = object.subspan(at, tail_bytes); at += tail_bytes;
    view.sidecar = object.subspan(at, sidecar_bytes);
    view.format_version = kStateShardVersion;
    return view;
}

// Select only the shard requested by the destination base/loop slot; -1 means no v2 shard (the
// caller falls back to the legacy whole object path).
inline std::int32_t select_state_shard_v2(std::span<const std::vector<std::byte>> shards,
                                          std::uint32_t slot_index) {
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto view = decode_state_shard_v2(shards[i]);
        if (view && view->slot_index == slot_index) { return static_cast<std::int32_t>(i); }
    }
    return -1;
}

// The prefix every state object starts with.
inline constexpr std::size_t kStateLengthBytes = 4;
// Q54: when a sidecar capacity is registered the state object carries its length right after
// valid_tokens, and the sidecar bytes are the last region of the object (zero padded to the
// capacity). Capacity 0 keeps the L7-b layout byte for byte (a non-PLE model shares no salt with a
// PLE one, so old entries stay valid for it).
inline constexpr std::size_t kStateSidecarLengthBytes = 4;
// The fixed header of a sidecar-carrying state object: valid_tokens + sidecar_length.
inline constexpr std::size_t kStateSidecarHeaderBytes = 8;

// What the state group registers, and what the bridge checks a payload against.
[[nodiscard]] inline std::size_t state_object_bytes(std::size_t image_bytes,
                                                    std::size_t chunk_bytes,
                                                    std::size_t sidecar_capacity = 0) {
    if (sidecar_capacity == 0) { return kStateLengthBytes + image_bytes + chunk_bytes; }
    return kStateSidecarHeaderBytes + image_bytes + chunk_bytes + sidecar_capacity;
}

struct StateObjectView {
    std::uint32_t valid_tokens = 0;
    std::span<const std::byte> image;
    // The whole tail region, in page order, zero past what was carried. The reader cuts the pages
    // it needs out of it; the padding is what makes a blind cut safe.
    std::span<const std::byte> tail;
    // Q54 PLE/QSA sidecar blob (lmcache_sidecar.h): the bytes actually carried, i.e. the prefix of
    // the zero-padded capacity. Empty when the object has no sidecar region.
    std::span<const std::byte> sidecar;
};

namespace detail {

inline void put_u32_le(std::byte* out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFu);
    }
}

[[nodiscard]] inline std::uint32_t get_u32_le(const std::byte* in) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(std::to_integer<unsigned>(in[i])) << (8 * i);
    }
    return value;
}

}  // namespace detail

// `tail` may be shorter than chunk_bytes -- at the end of an export it is whatever pages the capture
// actually held -- and the remainder stays zero.
[[nodiscard]] inline std::vector<std::byte> encode_state_object(
    std::span<const std::byte> image, std::uint32_t valid_tokens,
    std::span<const std::byte> tail, std::size_t chunk_bytes,
    std::span<const std::byte> sidecar = {}, std::size_t sidecar_capacity = 0) {
    if (sidecar_capacity == 0) {
        if (!sidecar.empty()) {
            throw std::invalid_argument("a sidecar needs a registered sidecar capacity");
        }
        std::vector<std::byte> out(state_object_bytes(image.size(), chunk_bytes), std::byte{0});
        detail::put_u32_le(out.data(), valid_tokens);
        if (!image.empty()) {
            std::copy(image.begin(), image.end(), out.begin() + kStateLengthBytes);
        }
        if (!tail.empty()) {
            const std::size_t carried = std::min(tail.size(), chunk_bytes);
            std::copy_n(tail.begin(), carried, out.begin() + kStateLengthBytes + image.size());
        }
        return out;
    }
    if (sidecar.size() > sidecar_capacity) {
        throw std::invalid_argument("sidecar does not fit the registered sidecar capacity");
    }
    std::vector<std::byte> out(state_object_bytes(image.size(), chunk_bytes, sidecar_capacity),
                               std::byte{0});
    detail::put_u32_le(out.data(), valid_tokens);
    detail::put_u32_le(out.data() + kStateLengthBytes,
                       static_cast<std::uint32_t>(sidecar.size()));
    if (!image.empty()) {
        std::copy(image.begin(), image.end(), out.begin() + kStateSidecarHeaderBytes);
    }
    if (!tail.empty()) {
        const std::size_t carried = std::min(tail.size(), chunk_bytes);
        std::copy_n(tail.begin(), carried,
                    out.begin() + kStateSidecarHeaderBytes + image.size());
    }
    if (!sidecar.empty()) {
        std::copy(sidecar.begin(), sidecar.end(),
                  out.begin() + kStateSidecarHeaderBytes + image.size() + chunk_bytes);
    }
    return out;
}

// The size is exact on purpose: [4][image][chunk]. A buffer of any other length was written under
// another geometry, another version, or is not a state object at all -- reading it anyway would
// take image bytes for tail bytes (wrong data, no error), so it is a miss.
[[nodiscard]] inline std::optional<StateObjectView>
decode_state_object(std::span<const std::byte> object, std::size_t image_bytes,
                    std::size_t chunk_bytes, std::size_t sidecar_capacity = 0) {
    if (image_bytes == 0 || chunk_bytes == 0) { return std::nullopt; }
    if (object.size() != state_object_bytes(image_bytes, chunk_bytes, sidecar_capacity)) {
        return std::nullopt;
    }
    StateObjectView view;
    view.valid_tokens = detail::get_u32_le(object.data());
    if (sidecar_capacity == 0) {
        view.image = object.subspan(kStateLengthBytes, image_bytes);
        view.tail  = object.subspan(kStateLengthBytes + image_bytes, chunk_bytes);
        return view;
    }
    const std::size_t sidecar_length = detail::get_u32_le(object.data() + kStateLengthBytes);
    if (sidecar_length > sidecar_capacity) { return std::nullopt; }
    view.image = object.subspan(kStateSidecarHeaderBytes, image_bytes);
    view.tail  = object.subspan(kStateSidecarHeaderBytes + image_bytes, chunk_bytes);
    view.sidecar = object.subspan(kStateSidecarHeaderBytes + image_bytes + chunk_bytes,
                                  sidecar_length);
    return view;
}

}  // namespace ninfer::core::lmcache
