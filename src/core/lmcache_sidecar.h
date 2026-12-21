#pragma once

// Q54 sidecar blob for the external LMCache path.
//
// The LMCache transport has two inline groups (KV chunks and one exact-size state object), so the
// PLE / QSA state that the third tier carries in optional spans has no place there yet. This header
// is the versioned byte format that such a sidecar would travel in: one blob, self-describing,
// with a magic and a version so an old or foreign blob is a miss rather than misread bytes.
//
// It deliberately does NOT include the streamed QSA device residency map/slot payloads (they are
// rebuilt from the host blocks on import, exactly like the DiskKvTier path). Everything the tier
// payload's PLE, QSA tail, QSA page-major index and QsaStream spans carry is here:
//
//   [u32 magic "NQS1"][u32 version]
//   [u64 ple_bytes][u32 tail0][u32 tail1][u32 flags (1=started, 2=valid)]
//   [u64 qsa_tail_bytes][u64 qsa_index_bytes][u32 qsa_index_pages][u32 0]
//   [u32 qsa_stream_blocks][u32 qsa_stream_source_row][u32 0][u32 0]
//   [u64 qsa_stream_kv_bytes][u64 qsa_stream_index_bytes]
//   [ple history][qsa tail][qsa index][qsa stream kv][qsa stream index]
//
// All integer fields are little endian. The fixed header is 80 bytes; the decoder requires the
// five byte counts to close the object exactly and validates the flag mask.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::core::lmcache {

inline constexpr std::uint32_t kSidecarMagic   = 0x3153514EU; // "NQS1" little endian
inline constexpr std::uint32_t kSidecarVersion = 2;
inline constexpr std::size_t kSidecarHeaderBytes = 144; // version 2: 80 (v1) + 64 loop fields
inline constexpr std::size_t kSidecarHeaderV1Bytes = 80;

struct CheckpointSidecar {
    std::vector<std::byte> ple_history;
    std::int32_t ple_tail[2] = {0, 0};
    bool ple_started = false;
    bool ple_valid   = false;

    std::vector<std::byte> qsa_tail;
    std::vector<std::byte> qsa_index;
    std::uint32_t qsa_index_pages = 0;
    std::vector<std::byte> qsa_stream_kv;
    std::vector<std::byte> qsa_stream_index;
    std::uint32_t qsa_stream_blocks     = 0;
    std::uint32_t qsa_stream_source_row = 0;

    // Loop adapter (T>=2) sidecars (version 2): pass>=1 KV page runs (flattened pass-major),
    // pass>=1 StateImage bytes, pass>=1 per-slot QSA tails, and the all-pass streamed-QSA rows.
    // Sizes per pass are derived by the caller from page_bytes*page_count, the live state image
    // size, loop_qsa_tail_one, and the row split (equal per pass). 0 fields mean "T=1 / no loop".
    std::uint32_t loop_passes = 0;
    std::uint32_t loop_qsa_passes = 0; // T (pass 0..T-1) when streamed rows are present
    std::uint32_t loop_base_slots = 0;
    std::uint32_t loop_qsa_blocks = 0;
    std::uint32_t loop_qsa_tail_one = 0;
    std::vector<std::byte> loop_kv;
    std::vector<std::byte> loop_state_images;
    std::vector<std::byte> loop_qsa_tails;
    std::vector<std::byte> loop_qsa_stream_kv;
    std::vector<std::byte> loop_qsa_stream_index;

    [[nodiscard]] bool empty() const noexcept {
        return ple_history.empty() && qsa_tail.empty() && qsa_index.empty() &&
               qsa_stream_kv.empty() && qsa_stream_index.empty() && loop_kv.empty() &&
               loop_state_images.empty() && loop_qsa_tails.empty() &&
               loop_qsa_stream_kv.empty() && loop_qsa_stream_index.empty();
    }
};

namespace sidecar_detail {

inline void put_u32(std::byte* out, std::uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFu);
    }
}

inline void put_u64(std::byte* out, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFu);
    }
}

[[nodiscard]] inline std::uint32_t get_u32(const std::byte* in) noexcept {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(std::to_integer<unsigned>(in[i])) << (8 * i);
    }
    return value;
}

[[nodiscard]] inline std::uint64_t get_u64(const std::byte* in) noexcept {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(std::to_integer<unsigned>(in[i])) << (8 * i);
    }
    return value;
}

}  // namespace sidecar_detail

[[nodiscard]] inline std::vector<std::byte> encode_sidecar(const CheckpointSidecar& sidecar) {
    const std::uint64_t ple_bytes   = sidecar.ple_history.size();
    const std::uint64_t tail_bytes  = sidecar.qsa_tail.size();
    const std::uint64_t index_bytes = sidecar.qsa_index.size();
    const std::uint64_t skv_bytes   = sidecar.qsa_stream_kv.size();
    const std::uint64_t sidx_bytes  = sidecar.qsa_stream_index.size();
    const std::uint64_t lkv_bytes   = sidecar.loop_kv.size();
    const std::uint64_t lst_bytes   = sidecar.loop_state_images.size();
    const std::uint64_t ltl_bytes   = sidecar.loop_qsa_tails.size();
    const std::uint64_t lskv_bytes  = sidecar.loop_qsa_stream_kv.size();
    const std::uint64_t lsidx_bytes = sidecar.loop_qsa_stream_index.size();
    std::vector<std::byte> out(kSidecarHeaderBytes + ple_bytes + tail_bytes + index_bytes +
                                   skv_bytes + sidx_bytes + lkv_bytes + lst_bytes + ltl_bytes +
                                   lskv_bytes + lsidx_bytes,
                               std::byte{0});
    std::byte* head = out.data();
    sidecar_detail::put_u32(head + 0, kSidecarMagic);
    sidecar_detail::put_u32(head + 4, kSidecarVersion);
    sidecar_detail::put_u64(head + 8, ple_bytes);
    sidecar_detail::put_u32(head + 16, static_cast<std::uint32_t>(sidecar.ple_tail[0]));
    sidecar_detail::put_u32(head + 20, static_cast<std::uint32_t>(sidecar.ple_tail[1]));
    sidecar_detail::put_u32(head + 24, (sidecar.ple_started ? 1U : 0U) |
                                           (sidecar.ple_valid ? 2U : 0U));
    sidecar_detail::put_u64(head + 32, tail_bytes);
    sidecar_detail::put_u64(head + 40, index_bytes);
    sidecar_detail::put_u32(head + 48, sidecar.qsa_index_pages);
    sidecar_detail::put_u32(head + 52, 0U);
    sidecar_detail::put_u32(head + 56, sidecar.qsa_stream_blocks);
    sidecar_detail::put_u32(head + 60, sidecar.qsa_stream_source_row);
    sidecar_detail::put_u64(head + 64, skv_bytes);
    sidecar_detail::put_u64(head + 72, sidx_bytes);
    sidecar_detail::put_u32(head + 80, sidecar.loop_passes);
    sidecar_detail::put_u32(head + 84, sidecar.loop_qsa_passes);
    sidecar_detail::put_u32(head + 88, sidecar.loop_base_slots);
    sidecar_detail::put_u32(head + 92, sidecar.loop_qsa_blocks);
    sidecar_detail::put_u32(head + 96, sidecar.loop_qsa_tail_one);
    sidecar_detail::put_u32(head + 100, 0U);
    sidecar_detail::put_u64(head + 104, lkv_bytes);
    sidecar_detail::put_u64(head + 112, lst_bytes);
    sidecar_detail::put_u64(head + 120, ltl_bytes);
    sidecar_detail::put_u64(head + 128, lskv_bytes);
    sidecar_detail::put_u64(head + 136, lsidx_bytes);
    std::byte* body = head + kSidecarHeaderBytes;
    std::copy(sidecar.ple_history.begin(), sidecar.ple_history.end(), body);
    body += ple_bytes;
    std::copy(sidecar.qsa_tail.begin(), sidecar.qsa_tail.end(), body);
    body += tail_bytes;
    std::copy(sidecar.qsa_index.begin(), sidecar.qsa_index.end(), body);
    body += index_bytes;
    std::copy(sidecar.qsa_stream_kv.begin(), sidecar.qsa_stream_kv.end(), body);
    body += skv_bytes;
    std::copy(sidecar.qsa_stream_index.begin(), sidecar.qsa_stream_index.end(), body);
    body += sidx_bytes;
    std::copy(sidecar.loop_kv.begin(), sidecar.loop_kv.end(), body);
    body += lkv_bytes;
    std::copy(sidecar.loop_state_images.begin(), sidecar.loop_state_images.end(), body);
    body += lst_bytes;
    std::copy(sidecar.loop_qsa_tails.begin(), sidecar.loop_qsa_tails.end(), body);
    body += ltl_bytes;
    std::copy(sidecar.loop_qsa_stream_kv.begin(), sidecar.loop_qsa_stream_kv.end(), body);
    body += lskv_bytes;
    std::copy(sidecar.loop_qsa_stream_index.begin(), sidecar.loop_qsa_stream_index.end(), body);
    return out;
}

[[nodiscard]] inline std::optional<CheckpointSidecar>
decode_sidecar(std::span<const std::byte> blob) {
    if (blob.size() < kSidecarHeaderV1Bytes) { return std::nullopt; }
    const std::byte* head = blob.data();
    if (sidecar_detail::get_u32(head + 0) != kSidecarMagic) { return std::nullopt; }
    const auto version = sidecar_detail::get_u32(head + 4);
    if (version != 1U && version != kSidecarVersion) { return std::nullopt; }
    const std::size_t header = version == 1U ? kSidecarHeaderV1Bytes : kSidecarHeaderBytes;
    if (blob.size() < header) { return std::nullopt; }
    if (sidecar_detail::get_u32(head + 52) != 0U) { return std::nullopt; }
    const auto ple_bytes   = sidecar_detail::get_u64(head + 8);
    const auto flags       = sidecar_detail::get_u32(head + 24);
    const auto tail_bytes  = sidecar_detail::get_u64(head + 32);
    const auto index_bytes = sidecar_detail::get_u64(head + 40);
    const auto skv_bytes   = sidecar_detail::get_u64(head + 64);
    const auto sidx_bytes  = sidecar_detail::get_u64(head + 72);
    if ((flags & ~3U) != 0U) { return std::nullopt; }
    std::uint64_t lkv_bytes = 0, lst_bytes = 0, ltl_bytes = 0, lskv_bytes = 0, lsidx_bytes = 0;
    std::uint32_t loop_passes = 0, loop_qsa_passes = 0, loop_base_slots = 0;
    std::uint32_t loop_qsa_blocks = 0, loop_qsa_tail_one = 0;
    if (version == kSidecarVersion) {
        if (sidecar_detail::get_u32(head + 100) != 0U) { return std::nullopt; }
        loop_passes       = sidecar_detail::get_u32(head + 80);
        loop_qsa_passes   = sidecar_detail::get_u32(head + 84);
        loop_base_slots   = sidecar_detail::get_u32(head + 88);
        loop_qsa_blocks   = sidecar_detail::get_u32(head + 92);
        loop_qsa_tail_one = sidecar_detail::get_u32(head + 96);
        lkv_bytes         = sidecar_detail::get_u64(head + 104);
        lst_bytes         = sidecar_detail::get_u64(head + 112);
        ltl_bytes         = sidecar_detail::get_u64(head + 120);
        lskv_bytes        = sidecar_detail::get_u64(head + 128);
        lsidx_bytes       = sidecar_detail::get_u64(head + 136);
        if (loop_passes == 0 && (loop_qsa_passes != 0 || lkv_bytes != 0 || lst_bytes != 0 ||
                                 ltl_bytes != 0 || lskv_bytes != 0 || lsidx_bytes != 0)) {
            return std::nullopt;
        }
        if (loop_passes != 0 && (loop_qsa_passes != 0 && loop_qsa_passes != loop_passes + 1U)) {
            return std::nullopt;
        }
        if (ltl_bytes != static_cast<std::uint64_t>(loop_passes) * loop_qsa_tail_one) {
            return std::nullopt;
        }
    }
    const std::size_t body = blob.size() - header;
    std::uint64_t remaining = static_cast<std::uint64_t>(body);
    for (const auto part : {ple_bytes, tail_bytes, index_bytes, skv_bytes, sidx_bytes, lkv_bytes,
                            lst_bytes, ltl_bytes, lskv_bytes, lsidx_bytes}) {
        if (part > remaining) { return std::nullopt; }
        remaining -= part;
    }
    if (remaining != 0) { return std::nullopt; }
    CheckpointSidecar out;
    out.ple_tail[0] = static_cast<std::int32_t>(sidecar_detail::get_u32(head + 16));
    out.ple_tail[1] = static_cast<std::int32_t>(sidecar_detail::get_u32(head + 20));
    out.ple_started = (flags & 1U) != 0U;
    out.ple_valid   = (flags & 2U) != 0U;
    out.qsa_index_pages       = sidecar_detail::get_u32(head + 48);
    out.qsa_stream_blocks     = sidecar_detail::get_u32(head + 56);
    out.qsa_stream_source_row = sidecar_detail::get_u32(head + 60);
    out.loop_passes = loop_passes;
    out.loop_qsa_passes = loop_qsa_passes;
    out.loop_base_slots = loop_base_slots;
    out.loop_qsa_blocks = loop_qsa_blocks;
    out.loop_qsa_tail_one = loop_qsa_tail_one;
    std::span<const std::byte> rest = blob.subspan(header);
    const auto take = [&rest](std::uint64_t bytes) {
        const auto out = rest.first(static_cast<std::size_t>(bytes));
        rest = rest.subspan(static_cast<std::size_t>(bytes));
        return out;
    };
    const auto ple_view = take(ple_bytes);
    const auto tail_view = take(tail_bytes);
    const auto index_view = take(index_bytes);
    const auto skv_view = take(skv_bytes);
    const auto sidx_view = take(sidx_bytes);
    const auto lkv_view = take(lkv_bytes);
    const auto lst_view = take(lst_bytes);
    const auto ltl_view = take(ltl_bytes);
    const auto lskv_view = take(lskv_bytes);
    const auto lsidx_view = take(lsidx_bytes);
    out.ple_history.assign(ple_view.begin(), ple_view.end());
    out.qsa_tail.assign(tail_view.begin(), tail_view.end());
    out.qsa_index.assign(index_view.begin(), index_view.end());
    out.qsa_stream_kv.assign(skv_view.begin(), skv_view.end());
    out.qsa_stream_index.assign(sidx_view.begin(), sidx_view.end());
    out.loop_kv.assign(lkv_view.begin(), lkv_view.end());
    out.loop_state_images.assign(lst_view.begin(), lst_view.end());
    out.loop_qsa_tails.assign(ltl_view.begin(), ltl_view.end());
    out.loop_qsa_stream_kv.assign(lskv_view.begin(), lskv_view.end());
    out.loop_qsa_stream_index.assign(lsidx_view.begin(), lsidx_view.end());
    return out;
}

}  // namespace ninfer::core::lmcache
