#pragma once

// Opt-in wide BF16 Tensor-Core fused pair policy for the four-stream hyper-connection
// mix (Strata v0.2.47 wide BF16TC HC: f85220444, 24f98b014, 9f99c1991, e3c3e2a2b,
// 84576583c, 0a36b83b1; the SM120 256-CTA, PDL and T>32 chunking parts are not ported).
//
// Pure host arithmetic: no CUDA headers, no device calls. The defaults are OFF; the
// existing one-column SIMT fused pair (NINFER_HC_FUSED) and the unfused
// hc_combine_norm + hc_mix route keep running unless the caller explicitly opts in.
//
// Environment switches (mirroring Strata's names with the NINFER_ prefix):
//   NINFER_HC_BF16TC=1            wide fused pair for T = 9..24 (NG=2/3 single pass)
//   NINFER_HC_BF16TC_NG4=1        extends it to T = 25..32 (NG=4; requires the base switch)
//   NINFER_HC_BF16TC_FUSE_RED=1   fuses the down reduction into the last CTA (requires the base switch)
//
// Why the lower bound is 9: ninfer's existing fused pair covers T=1 and the unfused
// hc_mix handles T=2..8; the wide single-pass kernels start where Strata's wide path
// starts (T=9). The upper bound is the instantiated NG*8 token capacity (16/24/32).
//
// Geometry: set_hc_geometry() already requires width % 512 == 0 and rank % 64 == 0
// up to kMaxWidth = 2560 and kMaxRank = 320. Those are the exact tiling constraints of
// the wide kernels (one 512-column chunk is BF_KC; rows are grouped by 64).

#include "ops/gated_residual/geometry.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ninfer::ops::detail::hc::wide_policy {

inline constexpr int kMinTokens     = 9;
inline constexpr int kBaseMaxTokens = 24;
inline constexpr int kNg4MaxTokens  = 32;
inline constexpr int kBfKc          = 512;  // width is a multiple of 512 (set_hc_geometry)
inline constexpr int kBfGroups      = 16;   // kBfKc / 32
inline constexpr int kThreads       = 256;
inline constexpr int kWarps         = kThreads / 32;
inline constexpr int kUpCols        = 16;   // features per up block (x four streams)
inline constexpr int kMaxWidthInner = kMaxWidth;
inline constexpr int kMaxRankInner  = kMaxRank;

inline bool env_truthy(const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

inline bool enabled() { return env_truthy(std::getenv("NINFER_HC_BF16TC")); }

inline bool ng4_requested() { return env_truthy(std::getenv("NINFER_HC_BF16TC_NG4")); }

inline bool ng4_enabled() { return enabled() && ng4_requested(); }

inline bool fuse_red_enabled() {
    return enabled() && env_truthy(std::getenv("NINFER_HC_BF16TC_FUSE_RED"));
}

inline int max_tokens(bool with_ng4) { return with_ng4 ? kNg4MaxTokens : kBaseMaxTokens; }

// 0 when the opt-in is off, else 24 (base) or 32 (NG=4).
inline int max_tokens() { return enabled() ? max_tokens(ng4_enabled()) : 0; }

inline bool geometry_ok(int width, int rank) {
    return width > 0 && width <= kMaxWidthInner && (width % kBfKc) == 0 && rank > 0 &&
           rank <= kMaxRankInner && (rank % 64) == 0;
}

inline bool columns_ok(int columns, bool with_ng4) {
    return columns >= kMinTokens && columns <= max_tokens(with_ng4);
}

inline bool eligible(int columns, int width, int rank) {
    return enabled() && geometry_ok(width, rank) && columns_ok(columns, ng4_enabled());
}

inline int bf_cps(int width) { return width / kBfKc; }

inline int bf_nkc(int width) { return 4 * (width / kBfKc); }

// Down partials: [tokens][bf_nkc][rank + 4] floats, followed by the token-major BF16
// low-rank activation [tokens][rank]. Both regions are 256-byte aligned; the kernel
// launcher recomputes the exact same offsets.
inline std::size_t part_bytes(int tokens, int width, int rank) {
    const std::size_t raw = static_cast<std::size_t>(tokens) *
                            static_cast<std::size_t>(bf_nkc(width)) *
                            static_cast<std::size_t>(rank + 4) * sizeof(float);
    return (raw + 255U) & ~std::size_t(255U);
}

inline std::size_t lo_bytes(int tokens, int rank) {
    const std::size_t raw =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(rank) * sizeof(std::uint16_t);
    return (raw + 255U) & ~std::size_t(255U);
}

inline std::size_t workspace_bytes(int tokens, int width, int rank) {
    if (tokens <= 0 || !geometry_ok(width, rank)) { return 0; }
    return part_bytes(tokens, width, rank) + lo_bytes(tokens, rank);
}

}  // namespace ninfer::ops::detail::hc::wide_policy
