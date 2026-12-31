#pragma once

// task-33: three-tier unified budget (VRAM + RAM first, SSD request accounting).
//
// The startup path used to make three independent decisions: normalize_engine_options derived a
// host KV budget from free RAM, construct_model_once planned KV/state/expert-cache on the Device,
// attach_expert_cache sized the host expert arena only after the KV plan was already priced, and
// the QSA host tier / legacy spill were sized later still inside Program construction. This
// header is the pure, unit-testable policy that puts those requests on one ledger.
//
// Semantics (see docs/maintainer/three-tier-memory-design-2026-12-31.md sections 4/8):
//   * VRAM fixed first (weights, workspace incl. max prefill chunk, state images, graphs, other),
//     then the steady-state free band target [1200, 1300] MiB (WDDM LOW 850 / HIGH 1100 MiB are
//     the hard governor watermarks). Variable order: EC is reduced down to its floor first, then
//     the Device KV/QSA-slot request is reduced down to its floor (host/demand takes the rest),
//     then the reserve band may be lowered (logged), then the plan is rejected with a reason and
//     the exact deficit. Explicit KV is never silently reduced; explicit EC is reduced only when
//     the band/floor cannot hold it and the reduction is reported.
//   * RAM fixed pinned first (QSA pinned window + slot table + host index, prefill staging, state
//     host replicas), then the host expert arena (19000 MiB recipe default or an explicit size),
//     then host KV through Strata's fit/spill ceiling (host_arena_budget.h:
//     host_kv_budget_ceiling) with `later_host_bytes` always effective for the derived default.
//     Commit and WDDM shared-memory ceilings apply on top. When the pinned request exceeds the
//     measured WDDM/commit/RAM allowance the plan reports ram_pin_refused and a pageable tail.
//   * SSD: per-store logical capacity = min(request, volume free - 2 GiB headroom - already
//     committed stores), QSA backing first, legacy spill second. Explicit store requests are not
//     silently shrunk: they are refused with a deficit when the volume cannot hold them.
//   * Explicit operator values win: the plan reports overrides/caps and deficits, it never
//     rewrites an explicit --host-context-mib / NINFER_EXPERT_HOST_ARENA_MB /
//     NINFER_QSA_HOST_TIER_WINDOW / NINFER_KV_SPILL_MB value.
//
// This header is pure arithmetic (no CUDA, no OS calls) so every boundary can be host-tested.

#include "host_arena_budget.h"
#include "models/common/text_arch/execution/tree16_state.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ninfer::runtime {

inline constexpr std::uint64_t kTierMib = 1ULL << 20;
inline constexpr std::uint64_t kTierGib = 1ULL << 30;

// Steady-state standards. These are the existing ninfer numbers, not new tuning knobs:
//   * Auto expert-pool steady free-VRAM band [1200, 1300] MiB (pool_headroom_policy_for);
//   * WDDM governor LOW 850 MiB / HIGH 1100 MiB;
//   * automatic KV sizing headroom 1024 MiB;
//   * host expert arena 19000 MiB (q4native recipe default), full-pin=1;
//   * prefill host staging arena 216 MiB;
//   * SSD per-store headroom 2 GiB.
inline constexpr std::uint64_t kTierVramBandLowBytes     = 1200ULL << 20;
inline constexpr std::uint64_t kTierVramBandHighBytes    = 1300ULL << 20;
inline constexpr std::uint64_t kTierWddmLowBytes         = 850ULL << 20;
inline constexpr std::uint64_t kTierWddmHighBytes        = 1100ULL << 20;
inline constexpr std::uint64_t kTierAutoKvHeadroomBytes  = 1024ULL << 20;
inline constexpr std::uint64_t kTierHostArenaDefaultBytes = 19000ULL << 20;
inline constexpr std::uint64_t kTierPrefillStagingBytes  = 216ULL << 20;
inline constexpr std::uint64_t kTierSsdHeadroomBytes     = 2ULL << 30;

// Measured QSA stream block for the q4native rk4v4 geometry (design doc 1.1): 2176 bytes per
// 4-token block per layer. Integration uses this only for the pre-construction RAM estimate; the
// exact geometry is printed by [qsa-stream]/[qsa-tier] once Program owns the runtime.
inline constexpr std::uint64_t kTierQsaBlockBytesDefault = 2176ULL;

// task-58: process-wide counters for fallback events that happen outside the startup plan: the
// WDDM graph-family eviction in graphs.cpp and the conversation-cache restore skip below 256 MiB
// in context_cache/resource_manager.h. They are recorded at the exact event site and read by
// Engine::tier_policy_fallbacks(). The inline-function-local atomics are one object per program
// even though this header is included by several translation units. Like qsa_tier_counters(),
// these counts are process-wide and are never fabricated: zero until the event happens.
namespace tier_policy_events {

inline std::atomic<std::uint64_t>& graph_family_evictions() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

inline std::atomic<std::uint64_t>& restore_skips_low_vram() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

inline void note_graph_family_evicted() noexcept {
    graph_family_evictions().fetch_add(1, std::memory_order_relaxed);
}

inline void note_restore_skipped_low_vram() noexcept {
    restore_skips_low_vram().fetch_add(1, std::memory_order_relaxed);
}

// The tokens follow the same spelling as the other policy.fallbacks entries. Both are emitted
// only after a real event counter moved.
inline void append_process_fallbacks(std::vector<std::string>& out) {
    if (graph_family_evictions().load(std::memory_order_relaxed) > 0) {
        out.emplace_back("graph_family_evicted");
    }
    if (restore_skips_low_vram().load(std::memory_order_relaxed) > 0) {
        out.emplace_back("restore_skipped_low_vram");
    }
}

} // namespace tier_policy_events

enum class TierPolicyMode { automatic, stable, performance, repeatable };

inline constexpr const char* tier_policy_mode_name(TierPolicyMode mode) noexcept {
    switch (mode) {
    case TierPolicyMode::stable: return "stable";
    case TierPolicyMode::performance: return "performance";
    case TierPolicyMode::repeatable: return "repeatable";
    case TierPolicyMode::automatic: break;
    }
    return "auto";
}

inline std::uint64_t tier_sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

// ---------------------------------------------------------------------------------------------------
// VRAM (Device) tier.
struct VramTierFacts {
    // Capacity facts. `free_bytes` is what the runtime measures after weights are loaded; when it
    // is nonzero the solver budgets against free+weights (honest, excludes other processes' use).
    // When it is zero, `total_bytes` is used instead (zero = unmeasured/unknown).
    std::uint64_t total_bytes    = 0;
    std::uint64_t free_bytes     = 0;
    std::uint64_t weights_bytes  = 0; // model weights already resident
    std::uint64_t workspace_bytes = 0; // max prefill chunk / HC wide / tree verify scratch
    std::uint64_t state_bytes    = 0; // device StateImage slots
    std::uint64_t graphs_bytes   = 0; // CUDA graph allowance
    std::uint64_t other_fixed_bytes = 0;
    // KV / QSA device slots request. `kv_min_bytes` is the policy floor (resident minimum or QSA
    // slots policy minimum); the solver may lower the request down to it before touching reserve.
    std::uint64_t kv_request_bytes = 0;
    std::uint64_t kv_min_bytes     = 0;
    bool          kv_explicit      = false;
    // Expert cache request. `ec_explicit` names a caller/operator ceiling; in automatic mode the
    // cache takes what remains after KV and the free band, never below `ec_min_bytes` (the policy
    // floor, e.g. one expert window).
    std::uint64_t ec_request_bytes = 0;
    std::uint64_t ec_min_bytes     = 0;
    bool          ec_explicit      = false;
    // Targets and WDDM watermarks (zero = use the constants above).
    std::uint64_t target_free_low_bytes  = 0;
    std::uint64_t target_free_high_bytes = 0;
    std::uint64_t wddm_low_bytes         = 0;
    std::uint64_t wddm_high_bytes        = 0;
    std::uint64_t auto_kv_headroom_bytes = 0;
    bool          windows_host           = true;
};

struct VramTierGrant {
    std::uint64_t capacity_bytes         = 0;
    bool          capacity_known         = false;
    std::uint64_t weights_bytes          = 0;
    std::uint64_t workspace_bytes        = 0;
    std::uint64_t state_bytes            = 0;
    std::uint64_t graphs_bytes           = 0;
    std::uint64_t other_fixed_bytes      = 0;
    std::uint64_t fixed_bytes            = 0;
    std::uint64_t available_bytes        = 0; // capacity - fixed
    std::uint64_t reserve_target_bytes   = 0;
    std::uint64_t reserve_floor_bytes    = 0;
    std::uint64_t reserve_bytes          = 0; // actual free memory kept after the grants
    std::uint64_t kv_request_bytes       = 0;
    std::uint64_t kv_min_bytes           = 0;
    std::uint64_t kv_device_bytes        = 0;
    std::uint64_t ec_request_bytes       = 0;
    std::uint64_t ec_min_bytes           = 0;
    std::uint64_t ec_bytes               = 0;
    std::uint64_t used_bytes             = 0;
    std::uint64_t free_after_bytes       = 0;
    std::uint64_t target_band_low_bytes  = 0;
    std::uint64_t target_band_high_bytes = 0;
    std::uint64_t wddm_low_bytes         = 0;
    std::uint64_t wddm_high_bytes        = 0;
    std::uint64_t auto_kv_headroom_bytes = 0;
    bool          ec_explicit            = false;
    bool          kv_explicit            = false;
    bool          ec_reduced             = false;
    bool          kv_reduced             = false;
    bool          reserve_lowered        = false;
    bool          below_band             = false;
    bool          wddm_low_ok            = false;
    bool          wddm_high_ok           = false;
    bool          auto_kv_headroom_ok    = false;
    bool          rejected               = false;
    // True when the rejection is only the fixed baseline (weights/workspace/state) plus claims
    // already reduced to their policy floors leaving less than the WDDM LOW watermark. There is
    // nothing left to trim (a default 8K bench has always run at ~798 MiB free, and a dynamic
    // 32K/C8 serve keeps a one-page KV floor and ~663 MiB free); the caller may treat this as a
    // tight-baseline warning instead of a hard refusal.
    bool          below_floor_fixed_only = false;
    std::uint64_t deficit_bytes          = 0;
    const char*   reason                 = "ok";
    const char*   fallback               = "none";
};

inline VramTierGrant solve_vram_tier(const VramTierFacts& facts) {
    VramTierGrant g;
    const std::uint64_t band_low =
        facts.target_free_low_bytes != 0 ? facts.target_free_low_bytes : kTierVramBandLowBytes;
    const std::uint64_t band_high =
        facts.target_free_high_bytes != 0 ? facts.target_free_high_bytes
                                          : kTierVramBandHighBytes;
    const std::uint64_t target_low  = std::min(band_low, band_high);
    const std::uint64_t target_high = std::max(band_low, band_high);
    const std::uint64_t wddm_low =
        facts.wddm_low_bytes != 0 ? facts.wddm_low_bytes : kTierWddmLowBytes;
    const std::uint64_t wddm_high =
        facts.wddm_high_bytes != 0 ? facts.wddm_high_bytes : kTierWddmHighBytes;
    const std::uint64_t auto_headroom =
        facts.auto_kv_headroom_bytes != 0 ? facts.auto_kv_headroom_bytes
                                          : kTierAutoKvHeadroomBytes;

    g.weights_bytes          = facts.weights_bytes;
    g.workspace_bytes        = facts.workspace_bytes;
    g.state_bytes            = facts.state_bytes;
    g.graphs_bytes           = facts.graphs_bytes;
    g.other_fixed_bytes      = facts.other_fixed_bytes;
    g.fixed_bytes            = tier_sat_add(
        tier_sat_add(tier_sat_add(facts.weights_bytes, facts.workspace_bytes),
                     tier_sat_add(facts.state_bytes, facts.graphs_bytes)),
        facts.other_fixed_bytes);
    g.target_band_low_bytes  = target_low;
    g.target_band_high_bytes = target_high;
    g.wddm_low_bytes         = wddm_low;
    g.wddm_high_bytes        = wddm_high;
    g.auto_kv_headroom_bytes = auto_headroom;
    g.reserve_target_bytes   = target_high;
    g.reserve_floor_bytes    = facts.windows_host ? wddm_low : 0;
    g.kv_explicit            = facts.kv_explicit;
    g.ec_explicit            = facts.ec_explicit;

    const std::uint64_t capacity =
        facts.free_bytes != 0 ? tier_sat_add(facts.free_bytes, facts.weights_bytes)
                              : facts.total_bytes;
    g.capacity_bytes = capacity;
    g.capacity_known = capacity != 0;
    if (!g.capacity_known) {
        g.reason   = "vram_unknown";
        g.fallback = facts.kv_request_bytes == 0 && facts.ec_request_bytes == 0 &&
                             g.fixed_bytes == 0
                         ? "none"
                         : "reject";
        g.rejected = facts.kv_request_bytes != 0 || facts.ec_request_bytes != 0 ||
                     facts.ec_min_bytes != 0 || facts.kv_min_bytes != 0 || g.fixed_bytes != 0;
        return g;
    }

    if (capacity < g.fixed_bytes) {
        g.rejected      = true;
        g.deficit_bytes = g.fixed_bytes - capacity;
        g.reason        = "vram_fixed_exceeded";
        g.fallback      = "reject";
        return g;
    }
    g.available_bytes = capacity - g.fixed_bytes;
    const std::uint64_t kv_request = facts.kv_request_bytes;
    const std::uint64_t kv_floor   = std::min(facts.kv_min_bytes, kv_request);
    const std::uint64_t ec_min     = facts.ec_min_bytes;
    std::uint64_t reserve = std::max(g.reserve_target_bytes, g.reserve_floor_bytes);
    std::uint64_t budget  = g.available_bytes > reserve ? g.available_bytes - reserve : 0;
    // Explicit EC is a ceiling on the cache, never a demand to exceed it; automatic EC fills what
    // remains beside the KV request and the free band.
    const std::uint64_t ec_request =
        facts.ec_explicit
            ? facts.ec_request_bytes
            : std::max(ec_min, budget > kv_request ? budget - kv_request : 0);
    const std::uint64_t ec_floor = std::min(ec_min, ec_request);
    std::uint64_t kv_grant = kv_request;
    std::uint64_t ec_grant = std::max(ec_request, ec_floor);
    g.kv_request_bytes = kv_request;
    g.kv_min_bytes     = kv_floor;
    g.ec_request_bytes = ec_request;
    g.ec_min_bytes     = ec_floor;

    // 1) EC first, never below its floor.
    std::uint64_t claims = tier_sat_add(kv_grant, ec_grant);
    std::uint64_t shortfall = claims > budget ? claims - budget : 0;
    if (shortfall > 0 && ec_grant > ec_floor) {
        const std::uint64_t take = std::min(shortfall, ec_grant - ec_floor);
        ec_grant -= take;
        shortfall -= take;
        g.ec_reduced = take > 0;
    }
    // 2) KV device down to its floor (the Host / demand path carries the difference). An explicit
    // KV grant is never silently rewritten; it is rejected below if it cannot fit.
    if (shortfall > 0 && !facts.kv_explicit && kv_grant > kv_floor) {
        const std::uint64_t take = std::min(shortfall, kv_grant - kv_floor);
        kv_grant -= take;
        shortfall -= take;
        g.kv_reduced = take > 0;
    }
    // 3) Lower the reserve, first within the [1200,1300] band and then down to the WDDM LOW
    // watermark (or zero on a non-WDDM host). Going below the band is reported, never hidden.
    if (shortfall > 0 && reserve > g.reserve_floor_bytes) {
        const std::uint64_t take = std::min(shortfall, reserve - g.reserve_floor_bytes);
        reserve -= take;
        shortfall -= take;
        g.reserve_lowered = take > 0;
    }
    // 4) Nothing moveable is left: reject with the exact deficit against the WDDM floor plan.
    if (shortfall > 0) {
        g.rejected      = true;
        g.deficit_bytes = shortfall;
        g.reason        = facts.kv_explicit ? "explicit_kv_vram_low" : "vram_low";
        g.fallback      = "reject";
        g.kv_device_bytes = kv_grant;
        g.ec_bytes        = ec_grant;
        g.used_bytes      = tier_sat_add(g.fixed_bytes, tier_sat_add(kv_grant, ec_grant));
        g.free_after_bytes =
            g.capacity_bytes > g.used_bytes ? g.capacity_bytes - g.used_bytes : 0;
        g.reserve_bytes = g.free_after_bytes;
        g.below_band    = g.reserve_bytes < target_low;
        return g;
    }
    g.kv_device_bytes  = kv_grant;
    g.ec_bytes         = ec_grant;
    g.used_bytes       = tier_sat_add(g.fixed_bytes, tier_sat_add(kv_grant, ec_grant));
    g.free_after_bytes = g.capacity_bytes > g.used_bytes ? g.capacity_bytes - g.used_bytes : 0;
    g.reserve_bytes    = g.free_after_bytes;
    g.below_band       = g.free_after_bytes < target_low;
    g.wddm_low_ok      = g.free_after_bytes >= wddm_low;
    g.wddm_high_ok     = g.free_after_bytes >= wddm_high;
    g.auto_kv_headroom_ok = g.free_after_bytes >= auto_headroom;

    if (g.free_after_bytes < g.reserve_floor_bytes) {
        // The fixed items alone (or fixed + explicit KV) leave the Device below the WDDM LOW
        // watermark; only graph/workspace reduction could help and that is a caller decision.
        g.rejected      = true;
        g.deficit_bytes = g.reserve_floor_bytes - g.free_after_bytes;
        g.reason        = facts.kv_explicit ? "explicit_kv_vram_low" : "vram_low";
        g.fallback      = "reject";
        g.below_floor_fixed_only = kv_grant == kv_floor && ec_grant == ec_floor;
        return g;
    }
    if (g.ec_reduced && g.kv_reduced) {
        g.reason = "ec_then_kv_reduced";
    } else if (g.kv_reduced) {
        g.reason = "kv_device_reduced";
    } else if (g.ec_reduced) {
        g.reason = "ec_reduced_vram";
    } else if (g.reserve_lowered) {
        g.reason = g.below_band ? "vram_below_band" : "vram_reserve_lowered";
    } else if (g.below_band) {
        g.reason = "vram_below_band";
    } else {
        g.reason = "ok";
    }
    if (g.kv_reduced) {
        g.fallback = "kv_to_host_demand";
    } else if (g.ec_reduced) {
        g.fallback = "ec_to_floor";
    } else if (g.reserve_lowered) {
        g.fallback = "reserve_lowered";
    }
    return g;
}

// ---------------------------------------------------------------------------------------------------
// task-48 / Tree-16 T16-D: scratch headroom grant on top of the solved VRAM plan.
//
// `tree16_state.h::tree16_tier_request(plan).vram_workspace_bytes` (C8 x 16 columns upper bound:
// 74,096,640 B = 70.66 MiB) is added to VramTierFacts::workspace_bytes before the solve, so it is
// paid by the fixed part and by the KV/EC solve, never by lowering the [1200, 1300] MiB band.
// The caller solves the baseline plan (no scratch) and the with-scratch candidate, then uses this
// pure decision:
//   * the baseline must already be inside/above the band (not below_band);
//   * the candidate must not be rejected, must not lower the reserve, must not reduce KV device,
//     and must keep free_after >= the band lower bound (1200 MiB default);
//   * explicit EC is protected: the scratch cannot take bytes from an explicitly requested cache
//     (the candidate must keep at least the baseline ec_bytes). Automatic EC is sized after the
//     fixed scratch (the design's "before the KV/EC solve" contract), so its bytes may shrink by
//     the scratch request while the band stays intact.
// When the decision denies the grant the caller keeps the baseline plan, records no scratch
// headroom, and the runtime tree path stays on the chain verifier.
struct Tree16HeadroomDecision {
    bool          granted         = false;
    std::uint64_t requested_bytes = 0;
    std::uint64_t granted_bytes   = 0;
    std::uint64_t free_after_bytes = 0; // candidate's free_after (baseline when denied)
    const char*   reason          = "no_request";
};

inline Tree16HeadroomDecision decide_tree16_headroom(const VramTierGrant& baseline,
                                                     const VramTierGrant& with_tree,
                                                     std::uint64_t request_bytes) noexcept {
    Tree16HeadroomDecision out;
    out.requested_bytes = request_bytes;
    out.free_after_bytes = with_tree.free_after_bytes;
    if (request_bytes == 0) {
        out.reason = "no_request";
        return out;
    }
    if (baseline.rejected) {
        out.reason = "baseline_rejected";
        return out;
    }
    if (baseline.below_band || baseline.free_after_bytes < kTierVramBandLowBytes) {
        out.reason = "baseline_below_band";
        return out;
    }
    if (with_tree.rejected) {
        out.reason = "tree_budget_rejected";
        return out;
    }
    // The optional scratch must never lower the free band: the candidate's own reserve must be
    // untouched (a solver reserve_lowered here means the scratch was paid by lowering the band) and
    // free_after must remain at/above the band lower bound.
    if (with_tree.reserve_lowered) {
        out.reason = "reserve_lowered";
        return out;
    }
    if (with_tree.below_band || with_tree.free_after_bytes < kTierVramBandLowBytes) {
        out.reason = "band_would_break";
        return out;
    }
    if (with_tree.kv_device_bytes < baseline.kv_device_bytes) {
        out.reason = "kv_device_reduced";
        return out;
    }
    if (baseline.ec_explicit && with_tree.ec_bytes < baseline.ec_bytes) {
        out.reason = "ec_reduced";
        return out;
    }
    out.granted       = true;
    out.granted_bytes = request_bytes;
    out.reason        = "granted";
    return out;
}

// ---------------------------------------------------------------------------------------------------
// task-58: Tree-16 scratch request derived from the current pack's geometry.
//
// The caller maps the loaded TextConfig (attention/GDN/PLE) into these facts. For Qwen4-35B the
// indexed attention layers use the rk4v4 streamed QSA KV layout (2176 B per 4-token block per
// layer) and GDN/PLE are budgeted as layer-local working sets; this reproduces the previous
// Qwen4-35B C8 x 16 upper bound of 74,096,640 B exactly. Other packs use dense BF16 K+V over all
// text layers (a conservative upper bound) plus the GDN/PLE regions their config declares. The
// helper delegates the layout arithmetic to tree16_state.h (KV | GDN | PLE, 256 B aligned) and
// returns 0 when the geometry is invalid or the request is zero.
struct Tree16PackGeometryFacts {
    int lanes = 8;
    int columns = 16;
    bool streamed_qsa_kv = false; // Qwen4-35B rk4v4 streamed QSA KV layout
    std::uint32_t attention_layers = 0;
    std::uint64_t attention_head_dim = 0;
    std::uint64_t attention_kv_heads = 0;
    bool has_gdn = false;
    std::uint64_t gdn_key_heads = 0;
    std::uint64_t gdn_key_head_dim = 0;
    std::uint64_t gdn_value_heads = 0;
    std::uint64_t gdn_value_head_dim = 0;
    std::uint64_t gdn_conv_kernel_dim = 0;
    bool has_ple = false;
    std::uint64_t ple_embed_dim = 0;
};

[[nodiscard]] inline std::uint64_t
tree16_scratch_bytes_for_pack(const Tree16PackGeometryFacts& facts) noexcept {
    using namespace models::text_arch::execution;
    Tree16StateGeometry geometry;
    geometry.lanes   = facts.lanes;
    geometry.columns = facts.columns;
    // Tree16StateGeometry defaults the GDN/PLE budgets to one layer-local set; only enable a
    // region when the pack actually declares that layer family (an enabled region with a zero
    // size makes plan_tree16_state() invalid).
    geometry.gdn_layers_budgeted = 0;
    geometry.ple_layers_budgeted = 0;
    if (facts.streamed_qsa_kv) {
        geometry.kv_block_bytes    = kTree16Qwen435BKvBlockBytes;
        geometry.kv_block_tokens   = kTree16Qwen435BKvBlockTokens;
        geometry.kv_layers_budgeted = facts.attention_layers > 0
                                          ? static_cast<int>(facts.attention_layers)
                                          : 0;
    } else if (facts.attention_head_dim != 0 && facts.attention_kv_heads != 0 &&
               facts.attention_layers > 0) {
        // Dense BF16 K+V per token: head_dim * kv_heads * (2 bytes K + 2 bytes V).
        geometry.kv_block_bytes     = facts.attention_head_dim * facts.attention_kv_heads * 4ULL;
        geometry.kv_block_tokens    = 1;
        geometry.kv_layers_budgeted = static_cast<int>(facts.attention_layers);
    }
    if (facts.has_gdn && facts.gdn_key_heads != 0 && facts.gdn_value_heads != 0 &&
        facts.gdn_key_head_dim != 0 && facts.gdn_value_head_dim != 0 &&
        facts.gdn_conv_kernel_dim > 1) {
        // GDN layer state: BF16 conv history [conv_channels, conv_kernel_dim - 1] plus FP32
        // recurrent [key_head_dim, value_head_dim, value_heads].
        const std::uint64_t key_width   = facts.gdn_key_heads * facts.gdn_key_head_dim;
        const std::uint64_t value_width = facts.gdn_value_heads * facts.gdn_value_head_dim;
        const std::uint64_t conv_width  = facts.gdn_conv_kernel_dim - 1;
        geometry.gdn_layer_state_bytes =
            (2 * key_width + value_width) * conv_width * 2ULL +
            facts.gdn_key_head_dim * facts.gdn_value_head_dim * facts.gdn_value_heads * 4ULL;
        geometry.gdn_layers_budgeted = 1;
    }
    if (facts.has_ple && facts.ple_embed_dim != 0) {
        // PLE history: 9 columns x 4 hyper-connection streams x BF16 per channel (ple.h).
        geometry.ple_history_bytes   = facts.ple_embed_dim * 4ULL * 9ULL * 2ULL;
        geometry.ple_layers_budgeted = 1;
    }
    const Tree16StatePlan plan = plan_tree16_state(geometry);
    const Tree16TierRequest request = tree16_tier_request(plan);
    if (!request.valid || request.vram_workspace_bytes == 0 ||
        request.host_ram_bytes != 0 || request.ssd_bytes != 0) {
        return 0;
    }
    return request.vram_workspace_bytes;
}

// ---------------------------------------------------------------------------------------------------
// RAM (Host) tier.
struct RamTierFacts {
    // Facts. avail_host_ram_bytes == 0 means "could not be measured" (not an empty box); an
    // unreadable snapshot keeps the asks instead of refusing them, exactly as host_arena_budget.h
    // documents. commit_avail_bytes is ullAvailPageFile (raw), commit_known marks availability.
    std::uint64_t total_phys_ram_bytes     = 0;
    std::uint64_t avail_host_ram_bytes     = 0;
    std::uint64_t commit_avail_bytes       = 0;
    bool          commit_known             = false;
    bool          is_windows               = false;
    std::uint64_t wddm_shared_budget_bytes = 0;
    std::uint64_t wddm_shared_usage_bytes  = 0;
    std::uint64_t wddm_pin_reserve_bytes   = 0; // 0 = kWddmSharedReserveDefaultBytes
    std::uint64_t os_reserve_bytes         = 0; // 0 = host_kv_budget_ceiling auto (4/6 GiB)
    // Requests. host_arena_bytes is the named/recipe arena (19000 MiB or explicit); a zero means
    // the arena size is only discovered later at attach time and is not guessed here.
    std::uint64_t host_arena_bytes         = 0;
    bool          host_arena_explicit      = false;
    std::uint64_t host_arena_pinned_bytes  = 0; // pinned prefix (full-pin = whole arena)
    std::uint64_t host_kv_auto_budget_bytes = 0; // derived default before later_host (0 = none)
    std::uint64_t host_kv_request_bytes    = 0; // explicit --host-context-mib (base KV part)
    bool          host_kv_explicit         = false;
    // Host KV amount the pinned QSA window should not squeeze: the window shrinks (down to
    // qsa_window_floor_bytes) while window+arena+host_kv_min > available. Integration passes 0
    // because QSA window resizing is owned by task-28; the pure policy supports the floor for
    // the eventual unified wiring.
    std::uint64_t host_kv_min_bytes        = 0;
    std::uint64_t qsa_pinned_window_bytes  = 0;
    std::uint64_t qsa_slot_table_bytes     = 0;
    std::uint64_t qsa_host_index_bytes     = 0;
    std::uint64_t qsa_window_floor_bytes   = 0; // shrink floor for the pinned window
    bool          qsa_window_explicit      = false;
    std::uint64_t state_host_bytes         = 0;
    std::uint64_t staging_bytes            = 0;
};

struct RamTierGrant {
    std::uint64_t avail_bytes               = 0;
    bool          physical_known            = false;
    std::uint64_t total_phys_ram_bytes      = 0;
    std::uint64_t os_reserve_bytes          = 0;
    std::uint64_t state_host_bytes          = 0;
    std::uint64_t staging_bytes             = 0;
    std::uint64_t qsa_window_request_bytes  = 0;
    std::uint64_t qsa_window_grant_bytes    = 0;
    std::uint64_t qsa_slot_table_bytes      = 0;
    std::uint64_t qsa_host_index_bytes      = 0;
    std::uint64_t fixed_host_bytes          = 0; // QSA window/slot/index + staging + state host
    std::uint64_t host_arena_request_bytes  = 0;
    std::uint64_t host_arena_backed_bytes   = 0; // what RAM can back after host KV is served
    bool          host_arena_explicit       = false;
    std::uint64_t host_kv_request_bytes     = 0;
    std::uint64_t host_kv_grant_bytes       = 0;
    std::uint64_t host_kv_ceiling_bytes     = 0;
    bool          host_kv_ceiling_known     = false;
    bool          host_kv_explicit          = false;
    bool          host_kv_capped            = false;
    bool          host_kv_over_ceiling      = false;
    bool          later_host_applied        = false;
    bool          qsa_window_reduced        = false;
    bool          qsa_window_below_floor    = false;
    bool          arena_spills              = false;
    bool          pin_refused               = false;
    std::uint64_t pinned_request_bytes      = 0;
    std::uint64_t pinned_allowance_bytes    = 0;
    std::uint64_t pinned_grant_bytes        = 0;
    std::uint64_t qsa_pinned_bytes          = 0;
    std::uint64_t host_arena_pinned_bytes   = 0;
    std::uint64_t pageable_tail_bytes       = 0;
    bool          rejected                  = false;
    std::uint64_t deficit_bytes             = 0;
    const char*   reason                    = "ok";
    const char*   fallback                  = "none";
};

inline RamTierGrant solve_ram_tier(const RamTierFacts& facts) {
    RamTierGrant g;
    const bool known = facts.avail_host_ram_bytes != 0;
    g.avail_bytes          = facts.avail_host_ram_bytes;
    g.physical_known       = known;
    g.total_phys_ram_bytes = facts.total_phys_ram_bytes;
    g.state_host_bytes     = facts.state_host_bytes;
    g.staging_bytes        = facts.staging_bytes;
    g.qsa_window_request_bytes = facts.qsa_pinned_window_bytes;
    g.qsa_window_grant_bytes   = facts.qsa_pinned_window_bytes;
    g.qsa_slot_table_bytes     = facts.qsa_slot_table_bytes;
    g.qsa_host_index_bytes     = facts.qsa_host_index_bytes;
    g.host_arena_request_bytes = facts.host_arena_bytes;
    g.host_arena_explicit      = facts.host_arena_explicit;
    g.host_kv_explicit         = facts.host_kv_explicit;

    const std::uint64_t os_reserve =
        facts.os_reserve_bytes > 0
            ? facts.os_reserve_bytes
            : ((facts.total_phys_ram_bytes > 0 &&
                facts.total_phys_ram_bytes <= 34ULL * kTierGib)
                   ? 4ULL * kTierGib
                   : 6ULL * kTierGib);
    g.os_reserve_bytes = os_reserve;

    const std::uint64_t fixed_other = tier_sat_add(
        tier_sat_add(facts.state_host_bytes, facts.staging_bytes),
        tier_sat_add(facts.qsa_slot_table_bytes, facts.qsa_host_index_bytes));
    if (known) {
        if (fixed_other > facts.avail_host_ram_bytes) {
            g.qsa_window_grant_bytes = 0;
            g.fixed_host_bytes       = fixed_other;
            g.rejected               = true;
            g.deficit_bytes          = fixed_other - facts.avail_host_ram_bytes;
            g.reason                 = "ram_fixed_exceeded";
            g.fallback               = "reject";
        } else {
            const std::uint64_t room = facts.avail_host_ram_bytes - fixed_other;
            // Shrink the pinned QSA window first when it squeezes the arena + host KV minimum.
            // An explicit window (or a caller that sets the floor to the request) is never
            // shrunk: a plan-only window change would disagree with the runtime QSA geometry.
            const std::uint64_t window_floor =
                facts.qsa_window_explicit
                    ? facts.qsa_pinned_window_bytes
                    : std::min(facts.qsa_window_floor_bytes, facts.qsa_pinned_window_bytes);
            const std::uint64_t wanted = tier_sat_add(
                facts.qsa_pinned_window_bytes,
                tier_sat_add(facts.host_arena_bytes, facts.host_kv_min_bytes));
            if (wanted > room) {
                const std::uint64_t excess = wanted - room;
                const std::uint64_t reducible =
                    facts.qsa_pinned_window_bytes > window_floor
                        ? facts.qsa_pinned_window_bytes - window_floor
                        : 0;
                const std::uint64_t take = std::min(excess, reducible);
                if (take > 0) {
                    g.qsa_window_grant_bytes -= take;
                    g.qsa_window_reduced = true;
                }
            }
            if (g.qsa_window_grant_bytes > room) {
                // The window (at or above its floor) does not fit in RAM by itself. Never
                // rewrite it in the plan: keep the request, mark the shortfall, and let the
                // arena/host-KV spill decisions carry the squeeze.
                g.qsa_window_below_floor = true;
            }
        }
    }
    g.fixed_host_bytes = tier_sat_add(
        fixed_other, g.qsa_window_grant_bytes);

    // Pinned allowance: WDDM shared segment cap and the RAM/commit guard from
    // host_arena_budget.h. Unmeasurable means "do not clamp".
    HostMemoryFacts mem_facts;
    mem_facts.phys_avail_bytes = facts.avail_host_ram_bytes;
    if (facts.commit_known) {
        // Same 1 GiB post-tier reserve current_commit_headroom_bytes() applies before
        // host_pin_allowance() subtracts its own 4 GiB guard.
        const std::uint64_t headroom =
            facts.commit_avail_bytes > kTierGib ? facts.commit_avail_bytes - kTierGib : 0;
        mem_facts.commit_headroom_bytes = headroom;
    }
    const std::uint64_t pin_limit = host_pin_allowance(mem_facts);
    WddmSharedSegmentFacts shared;
    shared.measured     = facts.wddm_shared_budget_bytes > 0;
    shared.budget_bytes = facts.wddm_shared_budget_bytes;
    shared.usage_bytes  = facts.wddm_shared_usage_bytes;
    std::uint64_t wddm_pin_cap = std::numeric_limits<std::uint64_t>::max();
    if (facts.is_windows) {
        wddm_pin_cap = wddm_auto_pin_cap(
            shared,
            facts.wddm_pin_reserve_bytes != 0 ? facts.wddm_pin_reserve_bytes
                                              : kWddmSharedReserveDefaultBytes,
            facts.total_phys_ram_bytes);
    }
    const std::uint64_t pin_room = std::min(pin_limit, wddm_pin_cap);

    // Host KV ceiling: Strata's fit/spill rule with later_host_bytes = arena request, applied to
    // the RAM left after the fixed pinned Host claims.
    std::uint64_t ceiling = std::numeric_limits<std::uint64_t>::max();
    if (known) {
        const std::uint64_t avail_after_fixed =
            facts.avail_host_ram_bytes > g.fixed_host_bytes
                ? facts.avail_host_ram_bytes - g.fixed_host_bytes
                : 0;
        HostKvBudgetFacts kv;
        kv.avail_host_ram_bytes     = avail_after_fixed;
        kv.total_phys_ram_bytes     = facts.total_phys_ram_bytes;
        kv.commit_avail_bytes       = facts.commit_known ? facts.commit_avail_bytes : 0;
        kv.wddm_shared_budget_bytes = facts.wddm_shared_budget_bytes;
        kv.wddm_shared_usage_bytes  = facts.wddm_shared_usage_bytes;
        kv.later_host_bytes         = facts.host_arena_bytes;
        kv.os_reserve_bytes         = facts.os_reserve_bytes;
        kv.is_windows               = facts.is_windows;
        ceiling                     = host_kv_budget_ceiling(kv);
    }
    g.host_kv_ceiling_bytes = ceiling;
    g.host_kv_ceiling_known = known;
    g.later_host_applied    = facts.host_arena_bytes != 0 && !facts.host_kv_explicit;

    if (facts.host_kv_explicit) {
        g.host_kv_request_bytes = facts.host_kv_request_bytes;
        g.host_kv_grant_bytes   = facts.host_kv_request_bytes;
        g.host_kv_over_ceiling  = known && ceiling != std::numeric_limits<std::uint64_t>::max() &&
                                 facts.host_kv_request_bytes > ceiling;
        g.host_kv_capped = false;
    } else {
        const std::uint64_t auto_base =
            facts.host_kv_auto_budget_bytes != 0 ? facts.host_kv_auto_budget_bytes : ceiling;
        g.host_kv_request_bytes = auto_base;
        g.host_kv_grant_bytes   = std::min(auto_base, ceiling);
        g.host_kv_capped        = g.host_kv_grant_bytes < auto_base;
    }

    if (known) {
        const std::uint64_t committed = tier_sat_add(g.fixed_host_bytes, g.host_kv_grant_bytes);
        const std::uint64_t room_for_arena =
            facts.avail_host_ram_bytes > committed ? facts.avail_host_ram_bytes - committed : 0;
        g.host_arena_backed_bytes = std::min(facts.host_arena_bytes, room_for_arena);
        g.arena_spills            = facts.host_arena_bytes > g.host_arena_backed_bytes;
    } else {
        g.host_arena_backed_bytes = facts.host_arena_bytes;
    }

    const std::uint64_t pinned_fixed = tier_sat_add(
        g.qsa_window_grant_bytes,
        tier_sat_add(g.qsa_slot_table_bytes, g.qsa_host_index_bytes));
    const std::uint64_t arena_pin =
        std::min(facts.host_arena_bytes, facts.host_arena_pinned_bytes);
    g.pinned_request_bytes = tier_sat_add(pinned_fixed, arena_pin);
    g.pinned_allowance_bytes = pin_room;
    g.pinned_grant_bytes     = std::min(g.pinned_request_bytes, pin_room);
    g.pin_refused = g.pinned_grant_bytes < g.pinned_request_bytes;
    g.qsa_pinned_bytes = std::min(pinned_fixed, g.pinned_grant_bytes);
    const std::uint64_t arena_pin_grant =
        std::min(arena_pin, g.pinned_grant_bytes > g.qsa_pinned_bytes
                                ? g.pinned_grant_bytes - g.qsa_pinned_bytes
                                : 0);
    g.host_arena_pinned_bytes = arena_pin_grant;
    g.pageable_tail_bytes =
        facts.host_arena_bytes > arena_pin_grant ? facts.host_arena_bytes - arena_pin_grant : 0;

    if (g.rejected) {
        g.reason   = "ram_fixed_exceeded";
        g.fallback = "reject";
    } else if (!known) {
        g.reason   = "ok_unmeasured";
        g.fallback = "none";
    } else if (g.qsa_window_reduced) {
        g.reason   = g.qsa_window_below_floor ? "qsa_window_below_floor" : "qsa_window_reduced";
        g.fallback = "qsa_window_shrink";
    } else if (g.qsa_window_below_floor) {
        g.reason   = "qsa_window_below_floor";
        g.fallback = "qsa_window_shrink";
    } else if (g.pin_refused) {
        g.reason   = "ram_pin_refused";
        g.fallback = "pageable_tail";
    } else if (g.host_kv_explicit && g.host_kv_over_ceiling) {
        g.reason   = "explicit_host_kv_over_ceiling";
        g.fallback = "explicit_override";
    } else if (g.host_kv_capped && g.later_host_applied) {
        g.reason   = "later_host_cap";
        g.fallback = "host_kv_lower";
    } else if (g.host_kv_capped) {
        g.reason   = "host_kv_capped";
        g.fallback = "host_kv_lower";
    } else if (g.arena_spills) {
        g.reason   = "arena_spills";
        g.fallback = "arena_spill_to_artifact";
    } else {
        g.reason   = "ok";
        g.fallback = "none";
    }
    return g;
}

// ---------------------------------------------------------------------------------------------------
// SSD tier (request accounting only; the disk implementation stays in task-34 / QSA / KVSpillFile).
struct SsdTierFacts {
    std::uint64_t volume_free_bytes          = 0;
    bool          volume_known               = false;
    std::uint64_t qsa_backing_request_bytes  = 0;
    bool          qsa_backing_explicit       = false;
    std::uint64_t legacy_spill_request_bytes = 0;
    bool          legacy_spill_explicit      = false;
    std::uint64_t headroom_bytes             = 0; // 0 = kTierSsdHeadroomBytes (2 GiB)
};

struct SsdTierGrant {
    std::uint64_t volume_free_bytes      = 0;
    bool          volume_known           = false;
    std::uint64_t headroom_bytes         = 0;
    std::uint64_t qsa_request_bytes      = 0;
    std::uint64_t qsa_grant_bytes        = 0;
    std::uint64_t spill_request_bytes    = 0;
    std::uint64_t spill_grant_bytes      = 0;
    std::uint64_t committed_bytes        = 0;
    std::uint64_t free_after_bytes       = 0;
    bool          qsa_reduced            = false;
    bool          spill_reduced          = false;
    bool          qsa_refused            = false;
    bool          spill_refused          = false;
    bool          rejected               = false;
    std::uint64_t deficit_bytes          = 0;
    const char*   reason                 = "ok";
    const char*   fallback               = "none";
};

inline SsdTierGrant solve_ssd_tier(const SsdTierFacts& facts) {
    SsdTierGrant g;
    g.volume_free_bytes = facts.volume_free_bytes;
    g.volume_known      = facts.volume_known;
    g.headroom_bytes = facts.headroom_bytes != 0 ? facts.headroom_bytes : kTierSsdHeadroomBytes;
    g.qsa_request_bytes   = facts.qsa_backing_request_bytes;
    g.spill_request_bytes = facts.legacy_spill_request_bytes;
    if (!facts.volume_known) {
        g.qsa_grant_bytes   = facts.qsa_backing_request_bytes;
        g.spill_grant_bytes = facts.legacy_spill_request_bytes;
        g.committed_bytes =
            tier_sat_add(g.qsa_grant_bytes, g.spill_grant_bytes);
        g.reason   = "ssd_free_unknown";
        g.fallback = "none";
        return g;
    }
    std::uint64_t pool = facts.volume_free_bytes > g.headroom_bytes
                             ? facts.volume_free_bytes - g.headroom_bytes
                             : 0;
    const auto grant_store = [&pool](std::uint64_t request, bool explicit_request,
                                     std::uint64_t& grant, bool& reduced, bool& refused,
                                     std::uint64_t& deficit) {
        if (request == 0) {
            grant = 0;
            return;
        }
        if (request <= pool) {
            grant = request;
            pool -= request;
            return;
        }
        if (explicit_request) {
            // Explicit store capacity is never silently rewritten: refuse it (grant 0) and leave
            // the remaining pool for the other store.
            deficit = request > pool ? request - pool : 0;
            refused = true;
            grant   = 0;
        } else {
            grant   = pool;
            reduced = true;
            pool    = 0;
        }
    };
    // Explicit requests are served first (operator values are never silently rewritten); the
    // automatic stores then share what is left, QSA backing before the legacy spill.
    if (facts.qsa_backing_explicit) {
        grant_store(facts.qsa_backing_request_bytes, true, g.qsa_grant_bytes, g.qsa_reduced,
                    g.qsa_refused, g.deficit_bytes);
    }
    if (facts.legacy_spill_explicit) {
        std::uint64_t spill_deficit = 0;
        grant_store(facts.legacy_spill_request_bytes, true, g.spill_grant_bytes,
                    g.spill_reduced, g.spill_refused, spill_deficit);
        if (spill_deficit > g.deficit_bytes) { g.deficit_bytes = spill_deficit; }
    }
    if (!facts.qsa_backing_explicit) {
        grant_store(facts.qsa_backing_request_bytes, false, g.qsa_grant_bytes, g.qsa_reduced,
                    g.qsa_refused, g.deficit_bytes);
    }
    if (!facts.legacy_spill_explicit) {
        std::uint64_t spill_deficit = 0;
        grant_store(facts.legacy_spill_request_bytes, false, g.spill_grant_bytes,
                    g.spill_reduced, g.spill_refused, spill_deficit);
        if (spill_deficit > g.deficit_bytes) { g.deficit_bytes = spill_deficit; }
    }
    g.committed_bytes  = tier_sat_add(g.qsa_grant_bytes, g.spill_grant_bytes);
    g.free_after_bytes = facts.volume_free_bytes > g.committed_bytes
                             ? facts.volume_free_bytes - g.committed_bytes
                             : 0;
    g.rejected = g.qsa_refused || g.spill_refused;
    if (g.rejected) {
        g.reason   = "ssd_free_low";
        g.fallback = "reject_store";
    } else if (g.qsa_reduced || g.spill_reduced) {
        g.reason   = "ssd_free_low_auto_capped";
        g.fallback = "store_capped";
    }
    return g;
}

// ---------------------------------------------------------------------------------------------------
struct TierBudgetInput {
    VramTierFacts vram;
    RamTierFacts  ram;
    SsdTierFacts  ssd;
    TierPolicyMode mode = TierPolicyMode::automatic;
};

struct TierBudgetPlan {
    VramTierGrant vram;
    RamTierGrant  ram;
    SsdTierGrant  ssd;
    TierPolicyMode mode = TierPolicyMode::automatic;
    bool          rejected = false;
    const char*   reason   = "ok";
};

inline TierBudgetPlan solve_tier_budget(const TierBudgetInput& input) {
    TierBudgetPlan plan;
    plan.mode = input.mode;
    plan.vram = solve_vram_tier(input.vram);
    plan.ram  = solve_ram_tier(input.ram);
    plan.ssd  = solve_ssd_tier(input.ssd);
    plan.rejected = plan.vram.rejected || plan.ram.rejected || plan.ssd.rejected;
    if (plan.vram.rejected) {
        plan.reason = plan.vram.reason;
    } else if (plan.ram.rejected) {
        plan.reason = plan.ram.reason;
    } else if (plan.ssd.rejected) {
        plan.reason = plan.ssd.reason;
    }
    return plan;
}

// VRAM admission at the two WDDM pressure points from Strata 965ae966b (#8817):
//   * before instantiating a new CUDA graph on Windows, with <192 MiB free, older graphs should
//     be evicted first (src/core/decode_graph.cpp instantiate / program/graphs.cpp);
//   * conversation-cache restore is skipped when any Windows card has <256 MiB free
//     (src/runtime/engine/context_cache/resource_manager.h).
// The thresholds and predicates live in host_arena_budget.h; this bundles them into the admission
// answer the tier plan reports, and is the same pure contract the runtime call sites should use
// when wired (outside task-33's write scope).
struct TierVramAdmission {
    bool        evict_graphs_before_instantiate = false;
    bool        allow_restore                   = true;
    const char* reason                          = "ok";
};

inline TierVramAdmission tier_vram_admission(std::uint64_t free_device_bytes,
                                             bool windows_host) noexcept {
    TierVramAdmission out;
    out.evict_graphs_before_instantiate = wddm_graph_needs_eviction(free_device_bytes, windows_host);
    out.allow_restore                   = wddm_restore_vram_ok(free_device_bytes, windows_host);
    if (!out.allow_restore) {
        out.reason = "wddm_restore_below_256mib";
    } else if (out.evict_graphs_before_instantiate) {
        out.reason = "wddm_graph_evict_below_192mib";
    }
    return out;
}

} // namespace ninfer::runtime
