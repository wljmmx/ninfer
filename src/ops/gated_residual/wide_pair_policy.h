#pragma once

// Wide BF16 Tensor-Core fused pair policy for the four-stream hyper-connection mix (Strata v0.2.47
// wide BF16TC HC: f85220444, 24f98b014, 9f99c1991, e3c3e2a2b, 84576583c, 0a36b83b1; the SM120
// 256-CTA, PDL and T>32 chunking parts are not ported).
//
// Pure host arithmetic: no CUDA headers, no device calls. task-62 makes the wide pair **default
// ON** (enabled/NG4/FUSE_RED all true) per the operator's closeout request; the existing
// one-column SIMT fused pair (NINFER_HC_FUSED) and the unfused hc_combine_norm + hc_mix route are
// still used outside the wide T domain or after an explicit opt-out.
//
// Environment switches (mirroring Strata's names with the NINFER_ prefix):
//   NINFER_HC_BF16TC=0|false      disable the wide pair (T=9..24 and T=25..32)
//   NINFER_HC_BF16TC_NG4=0|false  keep the base T=9..24 window (disable NG=4 T=25..32)
//   NINFER_HC_BF16TC_FUSE_RED=0|false  run the separate down reduce instead of the fused one
// Unset (or empty) keeps the default ON. 0/false/off/no (case-insensitive) disables a switch;
// other values (1/true/...) keep it on. NG4 and FUSE_RED still require the base switch.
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

inline bool ascii_iequals(const char* value, const char* word) {
    if (value == nullptr || word == nullptr) { return false; }
    while (*value != '\0' && *word != '\0') {
        char a = *value++;
        char b = *word++;
        if (a >= 'A' && a <= 'Z') { a = static_cast<char>(a - 'A' + 'a'); }
        if (b >= 'A' && b <= 'Z') { b = static_cast<char>(b - 'A' + 'a'); }
        if (a != b) { return false; }
    }
    return *value == '\0' && *word == '\0';
}

// Explicit off values: anything starting with '0' (legacy env=0/00) and the words
// false/off/no (case-insensitive). Unset/empty keeps the default.
inline bool env_explicitly_off(const char* value) {
    if (value == nullptr || value[0] == '\0') { return false; }
    if (value[0] == '0') { return true; }
    return ascii_iequals(value, "false") || ascii_iequals(value, "off") ||
           ascii_iequals(value, "no");
}

// Value truthiness for callers that need "is this explicit string on": unset/empty and explicit
// off words are false; any other non-empty value is on.
inline bool env_truthy(const char* value) {
    return value != nullptr && value[0] != '\0' && !env_explicitly_off(value);
}

// task-62 default ON: the switch is enabled unless the environment explicitly turns it off.
inline bool env_default_on(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || value[0] == '\0' || env_truthy(value);
}

inline bool enabled() { return env_default_on("NINFER_HC_BF16TC"); }

inline bool ng4_requested() { return env_default_on("NINFER_HC_BF16TC_NG4"); }

inline bool ng4_enabled() { return enabled() && ng4_requested(); }

inline bool fuse_red_enabled() {
    return enabled() && env_default_on("NINFER_HC_BF16TC_FUSE_RED");
}

inline int max_tokens(bool with_ng4) { return with_ng4 ? kNg4MaxTokens : kBaseMaxTokens; }

// 0 when the base switch is explicitly off, else 32 (NG4 default) or 24 (NG4 explicitly off).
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
