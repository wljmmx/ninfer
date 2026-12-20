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
inline constexpr std::uint32_t kSidecarVersion = 1;
inline constexpr std::size_t kSidecarHeaderBytes = 80;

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

    [[nodiscard]] bool empty() const noexcept {
        return ple_history.empty() && qsa_tail.empty() && qsa_index.empty() &&
               qsa_stream_kv.empty() && qsa_stream_index.empty();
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
    std::vector<std::byte> out(kSidecarHeaderBytes + ple_bytes + tail_bytes + index_bytes +
                                   skv_bytes + sidx_bytes,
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
    return out;
}

[[nodiscard]] inline std::optional<CheckpointSidecar>
decode_sidecar(std::span<const std::byte> blob) {
    if (blob.size() < kSidecarHeaderBytes) { return std::nullopt; }
    const std::byte* head = blob.data();
    if (sidecar_detail::get_u32(head + 0) != kSidecarMagic) { return std::nullopt; }
    if (sidecar_detail::get_u32(head + 4) != kSidecarVersion) { return std::nullopt; }
    if (sidecar_detail::get_u32(head + 52) != 0U) { return std::nullopt; }
    const auto ple_bytes   = sidecar_detail::get_u64(head + 8);
    const auto flags       = sidecar_detail::get_u32(head + 24);
    const auto tail_bytes  = sidecar_detail::get_u64(head + 32);
    const auto index_bytes = sidecar_detail::get_u64(head + 40);
    const auto skv_bytes   = sidecar_detail::get_u64(head + 64);
    const auto sidx_bytes  = sidecar_detail::get_u64(head + 72);
    if ((flags & ~3U) != 0U) { return std::nullopt; }
    const std::size_t body = blob.size() - kSidecarHeaderBytes;
    const auto fits = [body](std::uint64_t a) { return a <= static_cast<std::uint64_t>(body); };
    if (!fits(ple_bytes) || !fits(tail_bytes) || !fits(index_bytes) || !fits(skv_bytes) ||
        !fits(sidx_bytes)) {
        return std::nullopt;
    }
    if (ple_bytes + tail_bytes + index_bytes + skv_bytes + sidx_bytes !=
        static_cast<std::uint64_t>(body)) {
        return std::nullopt;
    }
    CheckpointSidecar out;
    out.ple_tail[0] = static_cast<std::int32_t>(sidecar_detail::get_u32(head + 16));
    out.ple_tail[1] = static_cast<std::int32_t>(sidecar_detail::get_u32(head + 20));
    out.ple_started = (flags & 1U) != 0U;
    out.ple_valid   = (flags & 2U) != 0U;
    out.qsa_index_pages       = sidecar_detail::get_u32(head + 48);
    out.qsa_stream_blocks     = sidecar_detail::get_u32(head + 56);
    out.qsa_stream_source_row = sidecar_detail::get_u32(head + 60);
    std::span<const std::byte> rest = blob.subspan(kSidecarHeaderBytes);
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
    out.ple_history.assign(ple_view.begin(), ple_view.end());
    out.qsa_tail.assign(tail_view.begin(), tail_view.end());
    out.qsa_index.assign(index_view.begin(), index_view.end());
    out.qsa_stream_kv.assign(skv_view.begin(), skv_view.end());
    out.qsa_stream_index.assign(sidx_view.begin(), sidx_view.end());
    return out;
}

}  // namespace ninfer::core::lmcache
