#pragma once

// Unified controller-owned recipe profile for the tuned q4native 262k scene.
//
// The 2026-12-20 campaigns found the best-known env block by hand (docs section 186). Asking an
// operator to reproduce ~35 NINFER_* flags per launch is not a controller contract: the mode
// (auto / performance / stable) should own the deployment recipe. This header is the pure half:
// the gate, the three profiles and the env defaults derived from them. Nothing here allocates or
// touches CUDA, so the mapping is testable without a GPU.
//
// Gate (unified, 2026-12-26):
//   * NINFER_CONTROLLER_RECIPE unset/empty: gate "default" -> the unified recipe is ON for the
//     q4native scene only (the console-tuned q4native C1/2/4/8 recipe is the default path).
//   * explicit "0": off for every variant, back to the old defaults byte-for-byte.
//   * explicit non-zero: gate "on" -> the historical explicit path for every recognized variant
//     (precision / e2 / qwen4exp keep their variant-specific recipe defaults).
// The unified q4native recipe absorbs tools/console's legacy console-tuned preset: its extra
// flags, its C4 near/low memory tiers (auto-safe from real free VRAM + heavy scene) and its
// dynamic state growth. It deliberately does NOT set NINFER_EXPERT_PROFILE: the engine's default
// hot-set state machine (dynamic bootstrap -> learning -> profiled/fallback_dynamic, docs
// sections 250/252) stays in charge; the old fixed-profile console preset remains an explicit
// legacy opt-in through tools/console's NINFER_CONSOLE_TUNED path.
//
// Ownership split:
//   * Startup defaults (model layout, pools, buffers) are applied once, before
//     normalize_engine_options reads them, with set_env_default: an explicitly named operator env
//     still wins. A runtime /control/mode that asks for a different startup-only value does NOT
//     resize pools: it is reported as restart_required in GET /control/state.
//   * prefill_lane_quantum is a scheduling order only (scheduler.h). It is intentionally NOT in
//     the env list below so controller_mode() can change it between rounds without a restart.
//   * decode_turns_per_prefill / prefill_decode_order / freeze policy / concurrency limits keep
//     flowing through controller_residency_policy(controller_mode()) and the existing worker
//     control point; they are the existing live half of the mode.

#include "core/controller_mode.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {

// The three Qwen4-35B-A3B encodings are different model contracts. The q4native 262k recipe was
// measured on the fused resident-expert artifact and must not be copied onto precision
// (K-quant/GGML host-leg) or native e2 (per-expert streamed host complement) artifacts.
enum class ControllerRecipeVariant {
    Unknown = 0,
    Q4Native,
    Precision,
    NativeE2,
    Qwen4ExpPrecision,
    Qwen4ExpE2,
    Qwen4ExpNative,
};

[[nodiscard]] inline const char* controller_recipe_variant_name(
    ControllerRecipeVariant variant) noexcept {
    switch (variant) {
    case ControllerRecipeVariant::Q4Native: return "q4native";
    case ControllerRecipeVariant::Precision: return "precision";
    case ControllerRecipeVariant::NativeE2: return "e2";
    case ControllerRecipeVariant::Qwen4ExpPrecision: return "qwen4exp-iq3";
    case ControllerRecipeVariant::Qwen4ExpE2: return "qwen4exp-e2";
    case ControllerRecipeVariant::Qwen4ExpNative: return "qwen4exp-native";
    default: return "unknown";
    }
}

[[nodiscard]] inline ControllerRecipeVariant controller_recipe_variant_from_artifact(
    std::string_view artifact_name) noexcept {
    std::string lower(artifact_name);
    for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (lower.find("qwen4_35b_a3b") == std::string::npos) {
        if (lower.find("qwen3_8_flash_next") == std::string::npos) {
            return ControllerRecipeVariant::Unknown;
        }
        if (lower.find("native") != std::string::npos) {
            return ControllerRecipeVariant::Qwen4ExpNative;
        }
        if (lower.find("_e2") != std::string::npos || lower.find("_v5") != std::string::npos) {
            return ControllerRecipeVariant::Qwen4ExpE2;
        }
        return ControllerRecipeVariant::Qwen4ExpPrecision;
    }
    if (lower.find("q4native") != std::string::npos) {
        return ControllerRecipeVariant::Q4Native;
    }
    if (lower.find("_e2") != std::string::npos) {
        return ControllerRecipeVariant::NativeE2;
    }
    return ControllerRecipeVariant::Precision;
}

enum class ControllerRecipeGate : std::uint8_t {
    Off = 0,     // explicit NINFER_CONTROLLER_RECIPE=0: every variant keeps its old defaults
    Default = 1, // unset/empty: unified q4native recipe only
    On = 2,      // explicit non-zero: legacy explicit path for every recognized variant
};

[[nodiscard]] inline const char* controller_recipe_gate_name(
    ControllerRecipeGate gate) noexcept {
    switch (gate) {
    case ControllerRecipeGate::Off: return "off";
    case ControllerRecipeGate::On: return "on";
    default: return "default";
    }
}

[[nodiscard]] inline ControllerRecipeGate controller_recipe_gate() noexcept {
    const char* value = std::getenv("NINFER_CONTROLLER_RECIPE");
    if (value == nullptr || *value == '\0') return ControllerRecipeGate::Default;
    if (std::strcmp(value, "0") == 0) return ControllerRecipeGate::Off;
    return ControllerRecipeGate::On;
}

// "Not explicitly disabled": the unified q4native recipe is on by default. Callers that actually
// need the historical "operator explicitly asked for the gate" distinction use
// controller_recipe_explicit_requested().
[[nodiscard]] inline bool controller_recipe_enabled() noexcept {
    return controller_recipe_gate() != ControllerRecipeGate::Off;
}

// True only for an explicit non-zero NINFER_CONTROLLER_RECIPE (the old gate semantics). Used by
// the WDDM governor/vision preflight only: an unset env keeps their universal old-path default,
// an explicit gate that fails scene eligibility still keeps its documented refusal.
[[nodiscard]] inline bool controller_recipe_explicit_requested() noexcept {
    return controller_recipe_gate() == ControllerRecipeGate::On;
}

// Scene-aware gate. Default (unset/empty) enables the unified recipe for the q4native variant
// only; explicit non-zero keeps the old all-recognized-variants contract; explicit zero is off.
[[nodiscard]] inline bool controller_recipe_enabled_for_variant(
    ControllerRecipeVariant variant) noexcept {
    switch (controller_recipe_gate()) {
    case ControllerRecipeGate::Off: return false;
    case ControllerRecipeGate::On: return true;
    default: return variant == ControllerRecipeVariant::Q4Native;
    }
}

// Unified q4native startup memory tiers (ported from the console-tuned preset measurements,
// task51/console C4). The full profile is used only when the device starts with enough free
// VRAM; a heavy scene (vision or DFlash2) keeps extra resident media/draft buffers and therefore
// reserves more. Near keeps chunk4096/ALLOW_BIG (measured with those tiers). C1/C2/C4 near start
// with one StateImage: the existing state-slot-major admission path grows it up to max_concurrency
// when memory allows. C8 near is the exception (task-44): one StateImage cannot grow under the
// measured near headroom (task-43 saw the admission grow deferred at 1.4 GiB free), so C8 seeds
// and holds all 8 StateImages and pays for them with EC12800 instead of the old EC14000. Low is
// the conservative EC14000 / state1 tier for every C, including C8. Neither tier pins QSA stream
// slots (qsa_stream_slots stays 0); the engine picks the validated 16K q4native C4/262k default
// separately (controller_recipe_qsa_stream_slots_default), leaving other scenes on auto.
enum class ControllerRecipeAutoSafeTier : std::uint8_t { Full = 0, Near = 1, Low = 2 };

[[nodiscard]] inline const char* controller_recipe_auto_safe_tier_name(
    ControllerRecipeAutoSafeTier tier) noexcept {
    switch (tier) {
    case ControllerRecipeAutoSafeTier::Near: return "near";
    case ControllerRecipeAutoSafeTier::Low: return "low";
    default: return "full";
    }
}

struct ControllerRecipeAutoSafeThresholds {
    double full_below_mib = 22750.0;        // light scene: full geometry threshold
    double heavy_full_below_mib = 24300.0;  // vision / DFlash2: measured higher reserve need
    double near_floor_mib = 22000.0;        // below this the low tier applies
};

[[nodiscard]] inline ControllerRecipeAutoSafeTier
controller_recipe_auto_safe_tier(ControllerRecipeVariant variant, ControllerMode mode,
                                 double free_mib, bool heavy,
                                 const ControllerRecipeAutoSafeThresholds& thresholds = {}) noexcept {
    // Stable already owns the conservative geometry; other variants keep their legacy auto-safe
    // path in the caller. A negative reading means the probe did not run/failed: no downgrade.
    if (variant != ControllerRecipeVariant::Q4Native || mode == ControllerMode::Stable ||
        free_mib < 0.0) {
        return ControllerRecipeAutoSafeTier::Full;
    }
    const double full_below =
        heavy ? thresholds.heavy_full_below_mib : thresholds.full_below_mib;
    if (free_mib >= full_below) return ControllerRecipeAutoSafeTier::Full;
    return free_mib >= thresholds.near_floor_mib ? ControllerRecipeAutoSafeTier::Near
                                                 : ControllerRecipeAutoSafeTier::Low;
}

// 2026-12-26 q4native C4/262k long-context QSA matrix (132k-token prompt, EC14000, fixed profile):
// 16K is the knee for all three modes. 24K adds only +2.9% prefill in Performance and +1.2% in
// Stable (no Auto gain) while costing ~170 MiB; the Performance-vs-Auto/Stable long-context decode
// difference is the host-tier window cap, not the slot count. These are startup defaults for the
// validated q4native C4/262k scene only: every other tier, context or variant returns 0 and keeps
// the existing auto logic. Explicit NINFER_QSA_STREAM_SLOTS still wins.
[[nodiscard]] inline constexpr std::uint32_t controller_recipe_qsa_stream_slots_default(
    ControllerRecipeVariant variant, ControllerMode mode, std::uint32_t concurrency,
    std::uint32_t max_context) noexcept {
    (void)mode;
    if (variant != ControllerRecipeVariant::Q4Native ||
        (concurrency != 3U && concurrency != 4U) ||
        max_context != 262144U) {
        return 0U;
    }
    return 16384U;
}

// The runtime WDDM governor is universal (default on) and has its own explicit opt-out so a
// launch can keep the startup-only auto-safe behavior without runtime policy. The unified
// q4native recipe's startup auto-safe tiers are the only VRAM-tier logic; the governor handles
// pressure after startup.
[[nodiscard]] inline bool controller_wddm_governor_enabled() noexcept {
    const char* value = std::getenv("NINFER_WDDM_GOVERNOR");
    return !(value != nullptr && std::strcmp(value, "0") == 0);
}

struct ControllerRecipeProfile {
    bool supported = false;
    const char* name = "q4native-262k-unsupported";
    ControllerRecipeVariant variant = ControllerRecipeVariant::Q4Native;
    const char* family_policy = "q4native-resident-262k";
    ControllerMode mode = ControllerMode::Auto;
    std::uint32_t concurrency = 0;
    std::uint32_t qsa_stream_slots = 0;
    std::uint32_t expert_cache_mb = 0;
    std::uint32_t state_image_slots = 0;
    std::uint32_t prefill_chunk = 0;
    std::uint32_t lane_quantum = 1; // live scheduler policy (see above)
    bool allow_big_prefill_chunk = false;
    bool keep_tail_capture = true;
    // task-112: the draft-only pack-block CUDA graph is exact and measured (k12 C1 draft
    // -15.6%, decode +3.1%, wall -2.6%). Controller-owned default for all three modes; the
    // operator-facing env is only a debug override (NINFER_DFLASH2_PACK_GRAPH=0 opts out).
    bool dflash2_pack_graph = true;
    bool token_fast = false; // MOE_TOKEN_FAST / Q5_C8 / DEC_Q8_SHARED for batch recipes
    bool auto_safe = false;  // startup auto-safe free-memory downgrade was applied
    ControllerRecipeAutoSafeTier auto_safe_tier = ControllerRecipeAutoSafeTier::Full;
    bool auto_safe_heavy = false; // vision or DFlash2 at startup
    float auto_safe_free_mib = -1.0f; // < 0: cudaMemGetInfo probe did not run/failed
    // Startup scene runs the MTP backend. The console-tuned MTP-only envs are emitted only when
    // this is true (they were never part of the global console-tuned tuple).
    bool mtp_backend = false;
    // The loop runtime was requested at startup (adapter + experiment), so a C8 auto/performance
    // profile selected keep-tail capture for its prefill cache reuse (docs section 200/201).
    bool loop_runtime_requested = false;
    bool loop_capture_override = false;
};

[[nodiscard]] inline const char* controller_recipe_name(std::uint32_t concurrency) noexcept {
    switch (concurrency) {
    case 1: return "q4native-262k-c1";
    case 2: return "q4native-262k-c2";
    case 3: return "q4native-262k-c3";
    case 4: return "q4native-262k-c4";
    case 5: return "q4native-262k-c5";
    case 6: return "q4native-262k-c6";
    case 7: return "q4native-262k-c7";
    case 8: return "q4native-262k-c8";
    default: return "q4native-262k-unsupported";
    }
}

[[nodiscard]] inline const char* controller_recipe_name_for(
    ControllerRecipeVariant variant, std::uint32_t concurrency) noexcept {
    if (variant == ControllerRecipeVariant::Q4Native) {
        return controller_recipe_name(concurrency);
    }
    if (variant == ControllerRecipeVariant::Qwen4ExpPrecision ||
        variant == ControllerRecipeVariant::Qwen4ExpE2 ||
        variant == ControllerRecipeVariant::Qwen4ExpNative) {
        switch (concurrency) {
        case 1: return variant == ControllerRecipeVariant::Qwen4ExpPrecision ? "qwen4exp-iq3-c1"
                      : variant == ControllerRecipeVariant::Qwen4ExpE2 ? "qwen4exp-e2-c1"
                                                                       : "qwen4exp-native-c1";
        case 2: return variant == ControllerRecipeVariant::Qwen4ExpPrecision ? "qwen4exp-iq3-c2"
                      : variant == ControllerRecipeVariant::Qwen4ExpE2 ? "qwen4exp-e2-c2"
                                                                       : "qwen4exp-native-c2";
        case 4: return variant == ControllerRecipeVariant::Qwen4ExpPrecision ? "qwen4exp-iq3-c4"
                      : variant == ControllerRecipeVariant::Qwen4ExpE2 ? "qwen4exp-e2-c4"
                                                                       : "qwen4exp-native-c4";
        case 8: return variant == ControllerRecipeVariant::Qwen4ExpPrecision ? "qwen4exp-iq3-c8"
                      : variant == ControllerRecipeVariant::Qwen4ExpE2 ? "qwen4exp-e2-c8"
                                                                       : "qwen4exp-native-c8";
        default: return "qwen4exp-unsupported";
        }
    }
    switch (concurrency) {
    case 1:
        return variant == ControllerRecipeVariant::Precision
                   ? "qwen4-precision-262k-c1"
                   : "qwen4-e2-262k-c1";
    case 2:
        return variant == ControllerRecipeVariant::Precision
                   ? "qwen4-precision-262k-c2"
                   : "qwen4-e2-262k-c2";
    case 4:
        return variant == ControllerRecipeVariant::Precision
                   ? "qwen4-precision-262k-c4"
                   : "qwen4-e2-262k-c4";
    case 8:
        return variant == ControllerRecipeVariant::Precision
                   ? "qwen4-precision-262k-c8"
                   : "qwen4-e2-262k-c8";
    default: return "qwen4-unsupported";
    }
}

// Profiles (measured evidence: docs section 163/166/176/182/183/184/187 and .temp/c1-decode/REPORT.md):
//   auto        the current tuned recipe for the lane count. C1/C2: EC16000 / state1|2;
//               C4: EC16000 / state4; C8: state8 / EC15300 / chunk4096 + ALLOW_BIG (section 187:
//               chunk4096 at EC15700 collapses into WDDM slow state).
//               QSA stream slots are NOT owned by the q4native recipe (qsa_stream_slots=0 /
//               NINFER_QSA_STREAM_SLOTS unset): QsaStreamRuntime defaults to min(n_blocks,32768)
//               for C1/C2 and the engine family QSA auto picks 8192 for C>=4 (4096 for vision
//               C>=8; task-56 raises only the C8 262k vision true-8 auto-safe near scene to
//               16384 via controller_recipe_c8_qsa_stream_slots_default). C1/C2/C4 keep the
//               capture point for chat prefix reuse; C8 uses the merge fold.
//   performance same measured memory placement as auto (no unmeasured pool growth) but gives up
//               prefix reuse for merged-prefill throughput (KEEP_TAIL_CAPTURE=0) and uses the
//               existing aggressive scheduling/freeze/concurrency mode bundle.
//   stable      memory headroom first: EC14000, one StateImage, chunk2048 (no
//               ALLOW_BIG), bounded host-tier window via the stable qsa_host_tier policy, and
//               Q=1 fairness. These values are conservative, not a separately benchmarked recipe.
[[nodiscard]] inline ControllerRecipeProfile
controller_recipe_profile_for(ControllerRecipeVariant variant, ControllerMode mode,
                              std::uint32_t concurrency);

[[nodiscard]] inline ControllerRecipeProfile
controller_recipe_profile(ControllerMode mode, std::uint32_t concurrency) {
    return controller_recipe_profile_for(ControllerRecipeVariant::Q4Native, mode, concurrency);
}

// Precision (K-quant experts, GGML host-leg prefill) and native e2 (per-expert streaming with a
// host complement) keep the family defaults that were measured for those encodings: no
// q4native-specific expert-cache/QSA-stream/host-arena/state-image values are written. The recipe
// owns only the scheduling/capture/chunk choices common to the controller contract. Native e2 is
// explicit long-context use (not the default long-context route); it keeps the measured chunk
// 4096 for every mode.
[[nodiscard]] inline ControllerRecipeProfile
controller_recipe_profile_for(ControllerRecipeVariant variant, ControllerMode mode,
                              std::uint32_t concurrency) {
    ControllerRecipeProfile profile;
    profile.variant = variant;
    profile.mode = mode;
    profile.concurrency = concurrency;
    profile.name = controller_recipe_name_for(variant, concurrency);
    if (concurrency < 1U || concurrency > 8U) {
        return profile;
    }
    if (concurrency != 1 && concurrency != 2 && concurrency != 4 && concurrency != 8 &&
        variant != ControllerRecipeVariant::Q4Native) {
        // task-102/R5: the q4native lane ladder covers every legal concurrency 1..8
        // (C3 mirrors C4; C5..C7 use C8's fuller memory geometry). The other artifact
        // families keep their measured 1/2/4/8 recipe set; legacy family defaults still
        // serve their other lane counts when the gate is off.
        return profile;
    }
    if (variant == ControllerRecipeVariant::Unknown) {
        return profile;
    }
    if (variant == ControllerRecipeVariant::Precision ||
        variant == ControllerRecipeVariant::NativeE2 ||
        variant == ControllerRecipeVariant::Qwen4ExpPrecision ||
        variant == ControllerRecipeVariant::Qwen4ExpE2 ||
        variant == ControllerRecipeVariant::Qwen4ExpNative) {
        profile.supported = true;
        if (variant == ControllerRecipeVariant::Precision) {
            profile.family_policy = "precision-kquant-ggml-host-leg";
        } else if (variant == ControllerRecipeVariant::NativeE2) {
            profile.family_policy = "native-e2-per-expert-streamed";
        } else {
            profile.family_policy = variant == ControllerRecipeVariant::Qwen4ExpPrecision
                                        ? "qwen4exp-iq3-streamed"
                                        : variant == ControllerRecipeVariant::Qwen4ExpE2
                                              ? "qwen4exp-e2-dynamic"
                                              : "qwen4exp-native-dynamic";
        }
        profile.token_fast = false;
        profile.allow_big_prefill_chunk = false;
        profile.qsa_stream_slots = 0; // family default: precision host-leg / e2 legacy paged QSA
        profile.expert_cache_mb = 0;   // family/planner default; never the q4native EC value
        profile.state_image_slots = 0; // family/controller residency default
        switch (mode) {
        case ControllerMode::Stable:
            profile.prefill_chunk =
                variant == ControllerRecipeVariant::NativeE2 ? 4096U : 2048U;
            profile.lane_quantum = 1;
            profile.keep_tail_capture = true;
            break;
        case ControllerMode::Performance:
            profile.prefill_chunk = 4096U;
            profile.lane_quantum = concurrency >= 2 ? 8U : 1U;
            profile.keep_tail_capture = false;
            break;
        case ControllerMode::Auto:
            profile.prefill_chunk = 4096U;
            profile.lane_quantum = concurrency >= 2 ? 8U : 1U;
            profile.keep_tail_capture = true;
            break;
        }
        if (variant == ControllerRecipeVariant::Qwen4ExpPrecision ||
            variant == ControllerRecipeVariant::Qwen4ExpE2 ||
            variant == ControllerRecipeVariant::Qwen4ExpNative) {
            // Flash-Next family defaults own chunk/memory geometry; the recipe owns only the
            // controller's live scheduling/capture policy for these three artifacts.
            profile.prefill_chunk = 0;
        }
        return profile;
    }
    profile.supported = true;
    profile.token_fast = concurrency >= 2;
    const std::uint32_t full_ec = concurrency >= 5 ? 15300U : 16000U;
    switch (mode) {
    case ControllerMode::Stable:
        profile.expert_cache_mb = 14000;
        profile.state_image_slots = 1;
        profile.prefill_chunk = 2048;
        profile.lane_quantum = 1;
        profile.allow_big_prefill_chunk = false;
        profile.keep_tail_capture = true;
        break;
    case ControllerMode::Performance:
        profile.expert_cache_mb = full_ec;
        profile.state_image_slots = concurrency;
        profile.prefill_chunk = 4096;
        profile.lane_quantum = concurrency >= 2 ? 8 : 1;
        profile.allow_big_prefill_chunk = true;
        profile.keep_tail_capture = false;
        break;
    case ControllerMode::Auto:
        profile.expert_cache_mb = full_ec;
        profile.state_image_slots = concurrency;
        profile.prefill_chunk = 4096;
        profile.lane_quantum = concurrency >= 2 ? 8 : 1;
        profile.allow_big_prefill_chunk = true;
        // The strict C8 recipe deliberately keeps the merge fold (docs 183); C1..C4 keep the
        // capture point so a repeated chat prompt hits the cached prefix. C8's EC15300 budget is
        // what makes its chunk4096 fit (docs 187); EC15700 + chunk4096 is the WDDM-slow fallback.
        // task-102/R5 extends the same rule to C5..C7 (EC15300 full / EC12800 near).
        profile.keep_tail_capture = concurrency <= 4;
        break;
    }
    return profile;
}

[[nodiscard]] inline ControllerRecipeProfile controller_recipe_apply_auto_safe(
    ControllerRecipeProfile profile, ControllerRecipeAutoSafeTier tier) noexcept {
    if (profile.variant != ControllerRecipeVariant::Q4Native ||
        tier == ControllerRecipeAutoSafeTier::Full) {
        return profile;
    }
    profile.auto_safe = true;
    profile.auto_safe_tier = tier;
    if (tier == ControllerRecipeAutoSafeTier::Near) {
        // task-44 (2026-12-27): C8 near is the true-8 default and is a different memory geometry
        // from the other lanes. task-43 measured the literal C8 recipe (EC14000 + state1) on the
        // 24 GB / 262k / vision DFlash2 scene: free_gpu_mib=23036 -> near, the state-slot-major
        // admission grow then deferred (active=1 queued=8 target=8 need=1008 MiB, free ~1396 MiB;
        // the plan keeps the WDDM high watermark plus the restore staging reserve), so max_running
        // stayed 1 and no merged pass could form. Seeding state_images=8 lets the 8 lanes bind at
        // admission without any grow. The EC must come down so the 8th image fits the same device
        // cap: task-43's true-C8 arm ran EC13000 (pool 12950.25 MiB, 8/8, merged 4x1024) with
        // idle WDDM free 1354.25 MiB but a sampled min of 812.91 MiB - below LOW 850, enter=0
        // only because trigger=3 did not accumulate. The device plan (cap 16920 MiB) already has
        // KV at its declared 37450-page ceiling, so lowering the named expert cache returns the
        // bytes directly to free memory: EC12800 is expected to raise the min to ~1013 MiB
        // (~163 above LOW); EC12900 would be only ~913 MiB (~63 above LOW, thinner than the
        // measured 100-sample noise band). EC12800 is the default; task-45 re-measures it on GPU.
        // QSA stays auto/unset in the recipe: normally vision C>=8 picks 4096 stream slots, but
        // this C8 262k vision true-8 near scene takes the task-56 measured 16384 knee through
        // controller_recipe_c8_qsa_stream_slots_default in the engine default; the window stays
        // 32768 blocks and chunk4096 + ALLOW_BIG + keep_tail=0 are preserved from the C8 profile.
        // The Auto free-headroom pool dial is clamped to the startup capacity for this C8 state8
        // reservation (controller_recipe_c8_true8_pool_growth_capped below) so an idle sample of
        // ~1554 MiB cannot grow the pool back toward ~13004 after its 60 s window.
        if (profile.concurrency >= 5) {
            // task-102/R5: C5..C7 join C8's true-C near geometry (seed/hold all c StateImages).
            // Their state/VMM/index footprint is bounded by the measured C8 true-8 anchor, so
            // EC12800 stays within the validated cap; GPU A/B still gate the default. C8 keeps
            // its task-44/task-56 measured values byte-for-byte.
            profile.expert_cache_mb = 12800U;
            profile.state_image_slots = profile.concurrency; // seed/hold all c lanes, no grow
            return profile;
        }
        if (profile.concurrency >= 3) {
            // C3 mirrors C4 (EC14000 + state1 near); its state/index footprint is smaller than
            // the measured C4 arm.
            profile.expert_cache_mb = 14000U;
            profile.state_image_slots = 1;
            return profile;
        }
        // C4 near uses EC14000. EC14000 + QSA auto left warm idle free ~1979.8 MiB against the
        // long-term 1.1-1.2 GiB target; +800 MiB of expert cache (pool ~14759) targets idle
        // ~1.18 GiB. C1/C2 keep the measured EC14900 near ceiling. state1/chunk4096/ALLOW_BIG
        // stay unchanged; QSA stream slots remain unset (KV/engine auto), not a fixed 49152.
        profile.expert_cache_mb = 14900U;
        profile.state_image_slots = 1;
        return profile;
    }
    // Low keeps the conservative EC14000 / state1 geometry for every C (including C8): below the
    // 22000 MiB near floor there is not enough headroom for the 8-image C8 budget, so the low tier
    // is deliberately not a true-8 promise.
    profile.expert_cache_mb = 14000;
    profile.state_image_slots = 1;
    return profile;
}

// Loop T>=2 runtime is requested by a loaded adapter (an explicit NINFER_LOOP_ADAPTER, or the
// default NINFER_LOOP_AUTOLOAD discovery path; NINFER_LOOP_AUTOLOAD=0 opts out). Auto-discovered
// adapters default to T=1 (NINFER_LOOP_DEFAULT_PASSES) with T=2 capacity; stock T=1 is the
// startup default via NINFER_LOOP_BYPASS.
[[nodiscard]] inline bool controller_recipe_loop_runtime_requested() noexcept {
    const char* adapter = std::getenv("NINFER_LOOP_ADAPTER");
    return adapter != nullptr && *adapter != '\0';
}

// C5..C8 auto/performance normally use KEEP_TAIL_CAPTURE=0 (strict throughput recipe: keep the
// merge fold). The loop runtime needs the capture kept so a repeated T>=2 prompt can reuse its
// per-pass checkpoint; without it docs 200's C8 parity gate is 35/43 instead of 43/43. This is a
// startup profile choice only: non-loop C5..C8 stay 0, and an explicit operator env still wins in
// set_env_default. C1-C4 and stable already keep the tail, so only C5..C8 auto/performance change.
[[nodiscard]] inline ControllerRecipeProfile
controller_recipe_with_loop_capture(ControllerRecipeProfile profile,
                                     bool loop_runtime_requested) noexcept {
    if (!profile.supported) return profile;
    profile.loop_runtime_requested = loop_runtime_requested;
    if (loop_runtime_requested && profile.concurrency > 4 &&
        profile.mode != ControllerMode::Stable) {
        profile.keep_tail_capture = true;
        profile.loop_capture_override = true;
    }
    return profile;
}

// The env defaults a profile wants at startup. NINFER_PREFILL_LANE_QUANTUM is absent on purpose:
// it is answered live by controller_recipe_prefill_lane_quantum(), so the env remaining unset is
// what lets a runtime mode change move the scheduler. The caller uses set_env_default, keeping
// any operator-named env value.
[[nodiscard]] inline std::vector<std::pair<std::string, std::string>>
controller_recipe_env_defaults(const ControllerRecipeProfile& profile) {
    std::vector<std::pair<std::string, std::string>> out;
    if (!profile.supported) return out;
    const std::string c = std::to_string(profile.concurrency);
    const auto add = [&out](const char* name, const std::string& value) {
        out.emplace_back(name, value);
    };
    if (profile.dflash2_pack_graph) {
        add("NINFER_DFLASH2_PACK_GRAPH", "1");
    }

    if (profile.variant == ControllerRecipeVariant::Precision ||
        profile.variant == ControllerRecipeVariant::NativeE2 ||
        profile.variant == ControllerRecipeVariant::Qwen4ExpPrecision ||
        profile.variant == ControllerRecipeVariant::Qwen4ExpE2 ||
        profile.variant == ControllerRecipeVariant::Qwen4ExpNative) {
        // Do NOT emit q4native tuning here: precision's GGML host-leg resident defaults and e2's
        // per-expert streaming/legacy-paged-QSA family defaults own their own memory geometry.
        // Only the controller-owned admission cap and capture policy travel with the recipe.
        const bool q4x = profile.variant == ControllerRecipeVariant::Qwen4ExpPrecision ||
                         profile.variant == ControllerRecipeVariant::Qwen4ExpE2 ||
                         profile.variant == ControllerRecipeVariant::Qwen4ExpNative;
        add("NINFER_CONTROLLER_ACTIVE_CONCURRENCY",
            q4x && profile.auto_safe ? std::string("1") : c);
        add("NINFER_PREFILL_KEEP_TAIL_CAPTURE", profile.keep_tail_capture ? "1" : "0");
        if (q4x && profile.auto_safe) {
            add("NINFER_QSA_STREAM_SLOTS", "32768");
        }
        return out;
    }

    // Memory / layout choices (startup-scoped). NINFER_QSA_STREAM_SLOTS is only emitted when a
    // profile explicitly owns a fixed count (non-q4native q4x auto-safe); the unified q4native
    // recipe leaves it unset so the KV/engine auto logic owns it (QsaStreamRuntime default
    // min(n_blocks,32768), family auto 8192 for C>=4 / 4096 for vision C>=8; the engine default
    // raises only the C8 262k vision true-8 near scene to 16384, task-56).
    add("NINFER_EXPERT_CACHE_MB", std::to_string(profile.expert_cache_mb));
    if (profile.qsa_stream_slots != 0) {
        add("NINFER_QSA_STREAM_SLOTS", std::to_string(profile.qsa_stream_slots));
    }
    add("NINFER_STATE_IMAGE_DEVICE_SLOTS", std::to_string(profile.state_image_slots));
    add("NINFER_CONTROLLER_ACTIVE_CONCURRENCY", c);
    add("NINFER_KV_AUTO_LANE_TOKENS", "262144");
    // The QSA host-tier window is owned by qsa_host_tier_policy(mode) in controller_mode.h.
    // NINFER_QSA_HOST_TIER_WINDOW stays an operator-only experiment override; a recipe default
    // (the old 524288 literal) bypassed the policy's bounded cap (auto/stable 131072, large
    // geometry 32768; performance large 131072).
    if (profile.allow_big_prefill_chunk) add("NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");

    // Measured runtime flags. These are read after planning at startup; QSA kernel choices are
    // baked into graphs, not promised as live switches.
    add("NINFER_HL_PIN_INCREMENTAL", "1");
    add("NINFER_STATIC_PLACEMENT", "1");
    // Do NOT default NINFER_HOST_STATIC_SEATS. Forcing the permanent host-leg partition on the
    // q4native 262K scene made the default recipe slower (2026-12-31 RTX 4090 measurements:
    // C1 short prefill 1675 vs 2013 dynamic tok/s, decode 42.8 vs 48.9; C4/C8 14.8/8.8 tok/s),
    // because prefill/first decode fall back into the mapped-host expert path. The engine keeps
    // the static host-leg capability for an explicit env or a profile-selected seat plan.
    add("NINFER_SEAT_PRESERVE", "1");
    add("NINFER_EXPERT_HOST_ARENA_MB", "19000");
    add("NINFER_HOST_FULL_PIN", "1");
    // Unified recipe = controller recipe + the console-tuned q4native preset's extra flags (the
    // legacy preset used to set these from tools/console only). Explicit operator env wins.
    add("NINFER_UPLOAD_ARENA_LEASE", "1");
    add("NINFER_MTP_RESIDENT_EXPERTS", "2");
    add("NINFER_HOST_LEG_GRAPH", "1");
    add("NINFER_HOST_LEG_GRAPH_BATCH", c);
    add("NINFER_PREFILL_HOST_FULL", "1");
    add("NINFER_PREFILL_FAST_SET", "1");
    add("NINFER_PREFILL_FAST_SET_STATIC", "1");
    add("NINFER_ENSURE_SKIP_RESID", "1");
    add("NINFER_PREFILL_HOST_ALIAS", "1");
    add("NINFER_PLE_PREFETCH", "0");
    add("NINFER_CPU_SPLIT_FAST", "1");
    // Keep the v1.2.1 Device-resident leaf index default for the stock T=1 startup. The mapped
    // host leaf/coarse planes (cd081272f, v1.4.0) are requested by model_instance.cpp only when
    // the LOOP startup actually selects a T>=2 schedule and therefore needs the full-KV graph
    // plan; an explicit operator NINFER_QSA_INDEX_LEAF_HOST/COARSE_HOST value still wins through
    // set_env_default.
    add("NINFER_QSA_INDEX_LEAF_HOST", "0");
    add("NINFER_QSA_REFINE_SPLIT", "16");
    add("NINFER_QSA_TIER_GROUP0", "2048");
    add("NINFER_QSA_RESOLVE_PARALLEL", "1");
    add("NINFER_QSA_INDEX_WINDOW", "256");
    add("NINFER_QSA_REFINE_FAST", "1");
    add("NINFER_QSA_NO_TIER_WINDOW_DIRECT", "0");
    add("NINFER_QSA_TIER_DIRECT_GUARD", "1");
    add("NINFER_QSA_SAFE_HOST_FALLBACK", "1");
    add("NINFER_QUEUE_PREFILL_RATE", "4000");
    add("NINFER_MIN_FREE_AFTER_MIB", "600");
    add("NINFER_PREFILL_KEEP_TAIL_CAPTURE",
        profile.keep_tail_capture ? "1" : "0");
    // Q54 PLE/QSA sidecars are now default-on for the q4native-262k recipe (docs 206):
    // the third-tier/LMCache payload carries PLE history, QSA tail/index, streamed rows and the
    // loop pass>=1 sidecars; measured C1/C2 262k LMCache restores OK with this on. This is only
    // reachable on the unified q4native path (or explicit NINFER_CONTROLLER_RECIPE=1); an operator's explicit
    // NINFER_TIER_PLE=0 still wins through set_env_default and restores the safe-miss path.
    add("NINFER_TIER_PLE", "1");
    // Console-tuned's MTP-only tuning. The six graph features already default on for every
    // speculative backend (layer_capture.h) and are written explicitly for parity; an explicit
    // "0" still wins. The last three change the host fill/ahead policy and were measured only
    // with the MTP draft banks, so they are never emitted for DFlash2/none.
    if (profile.mtp_backend) {
        add("NINFER_SPEC_GRAPH", "1");
        add("NINFER_CPU_DOORBELL", "1");
        add("NINFER_CPU_DOORBELL_GRAPH", "1");
        add("NINFER_POOL_ADMIT", "1");
        add("NINFER_POOL_SEAT", "1");
        add("NINFER_POOL_UPLOAD", "1");
        add("NINFER_AHEAD_BARRIER", "1");
        add("NINFER_SKIP_DRAFT_AHEAD", "1");
        add("NINFER_PUBLISH_FILL_WINDOW", "1");
    }
    if (profile.token_fast) {
        add("NINFER_MOE_TOKEN_FAST", "1");
        add("NINFER_Q5_C8", "1");
        add("NINFER_DEC_Q8_SHARED", "1");
    }
    return out;
}

struct ControllerRecipeStartup {
    bool applied = false;
    bool recognized = false;
    ControllerRecipeVariant variant = ControllerRecipeVariant::Unknown;
    ControllerMode mode = ControllerMode::Auto;
    std::uint32_t concurrency = 0;
    std::uint32_t max_context = 0;
    // The profile actually applied at startup after the auto-safe free-memory downgrade (if any).
    // Zero prefill_chunk means "no recorded override" (the pure profile applies).
    bool auto_safe = false;
    ControllerRecipeAutoSafeTier auto_safe_tier = ControllerRecipeAutoSafeTier::Full;
    bool auto_safe_heavy = false;
    float auto_safe_free_mib = -1.0f;
    bool mtp_backend = false;
    bool loop_runtime_requested = false;
    std::uint32_t prefill_chunk = 0;
    std::uint32_t expert_cache_mb = 0;
    std::uint32_t qsa_stream_slots = 0;
    std::uint32_t state_image_slots = 0;
    bool allow_big_prefill_chunk = false;
};

// task-44 (2026-12-27): C8 true-8 state reservation guard for the free-headroom expert-pool dial.
// The C8 near auto-safe default seeds all 8 StateImages (controller_recipe_apply_auto_safe) so
// the eight lanes bind at admission without the state-slot-major grow, paying for the extra
// images with EC12800. That leaves the measured burst trough only ~163 MiB above the WDDM LOW
// 850. The ordinary Auto headroom band [1200,1300] (trigger 1364, 60 s observation period) would
// take an idle sample of ~1554 MiB and grow the pool by ~254 MiB back toward ~13004, restoring
// the old ~813 MiB trough. The state reservation must win: when the applied q4native recipe is C8
// and the engine really holds 8 base StateImages (an operator state-slot override below 8 still
// opts out), the controller's expert-pool growth ceiling is clamped to the startup/live capacity.
// The VMM reservation is unchanged; only the dial's bus hi is clamped, so a WDDM shrink can still
// be restored to the saved baseline. C1/C2/C4 and the Auto band [1200,1300] are untouched.
[[nodiscard]] inline bool controller_recipe_c8_true8_pool_growth_capped(
    const ControllerRecipeStartup& startup,
    std::uint32_t effective_state_image_base_slots) noexcept {
    return startup.applied && startup.variant == ControllerRecipeVariant::Q4Native &&
           startup.concurrency >= 8U &&
           effective_state_image_base_slots >= startup.concurrency;
}

// The free-headroom pool dial's bus ceiling for this startup: the VMM ceiling normally, the
// live/startup pool capacity for the C8 true-8 reservation (no controller growth above EC12800).
[[nodiscard]] inline double controller_recipe_pool_growth_ceiling_mb(
    const ControllerRecipeStartup& startup, std::uint32_t effective_state_image_base_slots,
    double vmm_ceiling_mb, double live_pool_mb) noexcept {
    if (!controller_recipe_c8_true8_pool_growth_capped(startup,
                                                       effective_state_image_base_slots)) {
        return vmm_ceiling_mb;
    }
    return std::min(vmm_ceiling_mb, live_pool_mb);
}

// task-56 (2026-12-27): q4native C8 262k vision true-8 auto-safe near (state_images=8, EC12800)
// takes the measured 16K QSA stream-slot knee. task-55 A/B on the no-state/EC-override default
// (8x100k vision prompts, merged 4x1024): QSA 4096/8192/16384 gave makespan
// 235.8/184.3/160.3 s, aggregate 3360/4298/4942 tok/s and TTFT median 231.7/178.4/156.4 s.
// 16384 held min WDDM free 963.3 MiB (> LOW 850), WDDM enter 0, recapture/fatal 0, state base
// 8/8, EC pool constant 12782.25 MiB; the extra slot storage is +255 MiB (4096 -> 16384).
// Only this validated scene gets the 16K default: the applied q4native recipe must be C5..C8,
// 262k, vision, auto-safe near, with true-C state_image_slots recorded. The operator state-slot
// override no longer opts out: with a state=1 launch the first prefill still runs at the 16K
// knee (16384 slots / 32768-block Auto window) instead of a 4096 transient; the state-profile
// small-band growth later raises it to 32768/131072, and the canonical construction restore
// target is 16384 as before. C8 keeps its exact task-56 contract; task-102/R5 extends the same
// true-C near knee to C5..C7. C8 low (state1), C8 full (auto_safe=false), non-vision scenes,
// every other context and other variants return 0 and keep the engine 4096/8192/auto logic.
// The 32768-block host-tier window, the merge gate, EC, state slots and the headroom policy are
// not read or changed here.
[[nodiscard]] inline constexpr std::uint32_t controller_recipe_c8_qsa_stream_slots_default(
    const ControllerRecipeStartup& startup, std::uint32_t concurrency,
    std::uint32_t max_context, bool enable_vision,
    std::uint32_t effective_state_image_slots) noexcept {
    // effective_state_image_slots is kept in the signature for callers/API compatibility; an
    // operator state-slot override below 8 no longer disables the near-vision 16K knee.
    static_cast<void>(effective_state_image_slots);
    if (!startup.applied || startup.variant != ControllerRecipeVariant::Q4Native ||
        !startup.auto_safe || startup.auto_safe_tier != ControllerRecipeAutoSafeTier::Near ||
        startup.concurrency < 5U || startup.concurrency > 8U ||
        concurrency != startup.concurrency || max_context != 262144U ||
        !enable_vision || startup.state_image_slots < startup.concurrency) {
        return 0U;
    }
    return 16384U;
}

// task-102/R5: the full q4native 262k QSA startup-slot default. C3/C4 take the measured 16K C4
// knee; C5..C7 take vision 16K / non-vision 8192; C8 keeps its task-56 contract exactly (near
// vision -> 16K regardless of an operator state-slot override below 8, otherwise vision 4096 /
// non-vision 8192). Returns 0 outside the applied q4native 262k scene (the caller keeps its
// legacy 4096/8192/auto logic).
[[nodiscard]] inline constexpr std::uint32_t controller_recipe_q4native_stream_slots_default(
    const ControllerRecipeStartup& startup, std::uint32_t concurrency,
    std::uint32_t max_context, bool enable_vision,
    std::uint32_t effective_state_image_slots) noexcept {
    if (!startup.applied || startup.variant != ControllerRecipeVariant::Q4Native ||
        concurrency != startup.concurrency || max_context != 262144U) {
        return 0U;
    }
    if (concurrency == 3U || concurrency == 4U) { return 16384U; }
    if (concurrency >= 5U && concurrency <= 7U) {
        return enable_vision ? 16384U : 8192U;
    }
    if (concurrency == 8U) {
        const std::uint32_t c8 = controller_recipe_c8_qsa_stream_slots_default(
            startup, concurrency, max_context, enable_vision, effective_state_image_slots);
        if (c8 != 0U) { return c8; }
        return enable_vision ? 4096U : 8192U;
    }
    return 0U;
}

// task-102/R1: canonical QSA geometry restored when the state-profile returns to the construction
// band (lanes >= 3). It is a pure function of the applied recipe/scene, NOT of the startup
// operator state-slot override: a state=1 launch starts at the same 16K near-vision knee and
// must still restore 16384/32768 for the C8 near-vision scene once the engine really holds >=8
// lanes, matching an 8-lane startup. Returns 0 when no canonical target is owned (caller falls
// back to the actual construction capacity).
[[nodiscard]] inline constexpr std::uint32_t controller_recipe_qsa_restore_slots_default(
    const ControllerRecipeStartup& startup, std::uint32_t concurrency,
    std::uint32_t max_context, bool enable_vision) noexcept {
    if (!startup.applied || startup.variant != ControllerRecipeVariant::Q4Native ||
        concurrency != startup.concurrency || max_context != 262144U) {
        return 0U;
    }
    if (concurrency == 3U || concurrency == 4U) { return 16384U; }
    if (concurrency >= 5U && concurrency <= 7U) {
        return enable_vision ? 16384U : 8192U;
    }
    if (concurrency == 8U) {
        if (startup.auto_safe && startup.auto_safe_tier == ControllerRecipeAutoSafeTier::Near &&
            enable_vision && startup.state_image_slots >= 8U) {
            return 16384U;
        }
        return enable_vision ? 4096U : 8192U;
    }
    return 0U;
}

// task-103: streamed-QSA's legacy paged KV planes are tiny dummy pages (real KV lives in the QSA
// host tier). When every full-attention layer is indexed, the automatic KV plan may keep ALL
// declared logical pages Device-resident whenever the extra dummy payload above the curve minimum
// is within this threshold (default 192 MiB) AND the startup effective physical StateImage base
// slots are 1..2 (the small-state band; see the pure decision below). GPU-measured scene:
// C8/262k auto has maximum=37450/minimum=4096 -> extra=33354 pages; at 5120 B/page that is
// 162.9 MiB (81.4 MiB at 2560 B/page), so 192 MiB admits the validated C8/262k state=1 all-resident
// path (+~163 MiB device, free state1 ~2385->2222; GPU no-spec decode 72.7/88.4/118.2/84.6/117.7).
// With 8 startup state slots (C8 state=8) the captured graph was slower (80.6/51.0/40.1 vs
// 87.9/64.7/55.7 capped), so state>=3 always keeps the minimum cap. C8/1M's default extra
// (~650 MiB at 5120 B/page) is over the threshold in every state. C1 auto's extra 586 pages
// (~1.43/2.86 MiB) is far below. NINFER_KV_DUMMY_RESIDENT_MAX_MIB overrides the threshold.
inline constexpr std::uint64_t kDefaultKvDummyResidentMaxBytes = 192ULL << 20;

[[nodiscard]] inline std::uint64_t controller_recipe_kv_dummy_resident_max_bytes() noexcept {
    const char* value = std::getenv("NINFER_KV_DUMMY_RESIDENT_MAX_MIB");
    if (value == nullptr || *value == '\0') return kDefaultKvDummyResidentMaxBytes;
    if (*value == '-') return kDefaultKvDummyResidentMaxBytes;
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' ||
        mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
        return kDefaultKvDummyResidentMaxBytes;
    }
    return static_cast<std::uint64_t>(mib) << 20;
}

// Pure decision for task-103: true => do NOT set resident_cap_page_groups (keep resident == logical,
// host_payload == 0 so the whole-step graph can capture). false => keep the existing minimum cap.
// GPU validation (2027-01-01): all-resident dummy KV is only a win in the small-state band. With
// 8 startup base StateImage slots (C8 state=8) the captured whole-step graph was slower than the
// eager/capped path (decode 80.6/51.0/40.1 vs 87.9/64.7/55.7 with the minimum cap), while state=1
// (operator override 1) reached 72.7/88.4/118.2/84.6/117.7 and C1 113-132. Therefore require
// startup_effective_state_base_slots in 1..2 (C1/C2, state-profile small band, operator override
// 1-2); state>=3 keeps the minimum residency cap even when the extra dummy bytes are small.
[[nodiscard]] inline constexpr bool controller_streamed_qsa_dummy_kv_device_resident(
    bool all_full_attention_layers_indexed, std::uint64_t extra_page_groups,
    std::uint64_t payload_bytes_per_page_group, std::uint64_t max_extra_bytes,
    std::uint32_t startup_effective_state_base_slots) noexcept {
    if (!all_full_attention_layers_indexed) return false;
    if (startup_effective_state_base_slots == 0U ||
        startup_effective_state_base_slots > 2U) {
        return false;
    }
    if (payload_bytes_per_page_group == 0) return false;
    if (extra_page_groups == 0) return true;
    if (max_extra_bytes == 0) return false;
    return extra_page_groups <= max_extra_bytes / payload_bytes_per_page_group;
}

namespace controller_recipe_detail {

inline std::atomic<bool>& applied_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<int>& mode_cell() {
    static std::atomic<int> value{static_cast<int>(ControllerMode::Auto)};
    return value;
}
inline std::atomic<std::uint32_t>& concurrency_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<std::uint32_t>& context_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<std::uint32_t>& prefill_chunk_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<std::uint32_t>& expert_cache_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<std::uint32_t>& stream_slots_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<std::uint32_t>& state_images_cell() {
    static std::atomic<std::uint32_t> value{0};
    return value;
}
inline std::atomic<bool>& allow_big_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& auto_safe_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<int>& auto_safe_tier_cell() {
    static std::atomic<int> value{static_cast<int>(ControllerRecipeAutoSafeTier::Full)};
    return value;
}
inline std::atomic<bool>& auto_safe_heavy_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<int>& auto_safe_free_mib_cell() {
    static std::atomic<int> value{-1};
    return value;
}
inline std::atomic<bool>& mtp_backend_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<bool>& loop_runtime_cell() {
    static std::atomic<bool> value{false};
    return value;
}
inline std::atomic<int>& variant_cell() {
    static std::atomic<int> value{static_cast<int>(ControllerRecipeVariant::Unknown)};
    return value;
}
inline std::atomic<bool>& recognized_cell() {
    static std::atomic<bool> value{false};
    return value;
}

} // namespace controller_recipe_detail

// Records the artifact variant even when the scene is not eligible for recipe defaults (e.g. a
// short-context precision/e2 smoke). /control/state.recipe can then report "recognized variant
// but not applied" instead of pretending the artifact is unknown.
inline void controller_recipe_note_variant(ControllerRecipeVariant variant) noexcept {
    controller_recipe_detail::variant_cell().store(static_cast<int>(variant),
                                                   std::memory_order_relaxed);
    controller_recipe_detail::recognized_cell().store(
        variant != ControllerRecipeVariant::Unknown, std::memory_order_release);
}

// Recorded once by normalize_engine_options for a supported scene. The atomics let the HTTP
// control plane read the startup half without racing the engine's construction thread.
inline void controller_recipe_mark_applied(ControllerMode mode, std::uint32_t concurrency,
                                           std::uint32_t max_context,
                                           const ControllerRecipeProfile* applied = nullptr) noexcept {
    controller_recipe_detail::mode_cell().store(static_cast<int>(mode), std::memory_order_relaxed);
    controller_recipe_detail::concurrency_cell().store(concurrency, std::memory_order_relaxed);
    controller_recipe_detail::context_cell().store(max_context, std::memory_order_relaxed);
    controller_recipe_detail::prefill_chunk_cell().store(
        applied != nullptr ? applied->prefill_chunk : 0, std::memory_order_relaxed);
    controller_recipe_detail::expert_cache_cell().store(
        applied != nullptr ? applied->expert_cache_mb : 0, std::memory_order_relaxed);
    controller_recipe_detail::stream_slots_cell().store(
        applied != nullptr ? applied->qsa_stream_slots : 0, std::memory_order_relaxed);
    controller_recipe_detail::state_images_cell().store(
        applied != nullptr ? applied->state_image_slots : 0, std::memory_order_relaxed);
    controller_recipe_detail::allow_big_cell().store(
        applied != nullptr && applied->allow_big_prefill_chunk, std::memory_order_relaxed);
    controller_recipe_detail::auto_safe_cell().store(
        applied != nullptr && applied->auto_safe, std::memory_order_relaxed);
    controller_recipe_detail::auto_safe_tier_cell().store(
        applied != nullptr ? static_cast<int>(applied->auto_safe_tier) : 0,
        std::memory_order_relaxed);
    controller_recipe_detail::auto_safe_heavy_cell().store(
        applied != nullptr && applied->auto_safe_heavy, std::memory_order_relaxed);
    controller_recipe_detail::auto_safe_free_mib_cell().store(
        applied != nullptr && applied->auto_safe_free_mib >= 0.0f
            ? static_cast<int>(applied->auto_safe_free_mib + 0.5f)
            : -1,
        std::memory_order_relaxed);
    controller_recipe_detail::mtp_backend_cell().store(
        applied != nullptr && applied->mtp_backend, std::memory_order_relaxed);
    controller_recipe_detail::loop_runtime_cell().store(
        applied != nullptr && applied->loop_runtime_requested, std::memory_order_relaxed);
    const ControllerRecipeVariant variant =
        applied != nullptr ? applied->variant : ControllerRecipeVariant::Q4Native;
    controller_recipe_detail::variant_cell().store(static_cast<int>(variant),
                                                   std::memory_order_relaxed);
    controller_recipe_detail::recognized_cell().store(
        variant != ControllerRecipeVariant::Unknown, std::memory_order_release);
    controller_recipe_detail::applied_cell().store(true, std::memory_order_release);
}

[[nodiscard]] inline ControllerRecipeStartup controller_recipe_startup() noexcept {
    ControllerRecipeStartup out;
    out.applied = controller_recipe_detail::applied_cell().load(std::memory_order_acquire);
    out.variant = static_cast<ControllerRecipeVariant>(
        controller_recipe_detail::variant_cell().load(std::memory_order_relaxed));
    out.recognized =
        controller_recipe_detail::recognized_cell().load(std::memory_order_acquire);
    if (!out.applied) return out;
    out.mode = static_cast<ControllerMode>(
        controller_recipe_detail::mode_cell().load(std::memory_order_relaxed));
    out.concurrency = controller_recipe_detail::concurrency_cell().load(std::memory_order_relaxed);
    out.max_context = controller_recipe_detail::context_cell().load(std::memory_order_relaxed);
    out.prefill_chunk = controller_recipe_detail::prefill_chunk_cell().load(std::memory_order_relaxed);
    out.expert_cache_mb =
        controller_recipe_detail::expert_cache_cell().load(std::memory_order_relaxed);
    out.qsa_stream_slots =
        controller_recipe_detail::stream_slots_cell().load(std::memory_order_relaxed);
    out.state_image_slots =
        controller_recipe_detail::state_images_cell().load(std::memory_order_relaxed);
    out.allow_big_prefill_chunk =
        controller_recipe_detail::allow_big_cell().load(std::memory_order_relaxed);
    out.auto_safe = controller_recipe_detail::auto_safe_cell().load(std::memory_order_relaxed);
    out.auto_safe_tier = static_cast<ControllerRecipeAutoSafeTier>(
        controller_recipe_detail::auto_safe_tier_cell().load(std::memory_order_relaxed));
    out.auto_safe_heavy =
        controller_recipe_detail::auto_safe_heavy_cell().load(std::memory_order_relaxed);
    out.auto_safe_free_mib =
        static_cast<float>(controller_recipe_detail::auto_safe_free_mib_cell().load(
            std::memory_order_relaxed));
    out.mtp_backend =
        controller_recipe_detail::mtp_backend_cell().load(std::memory_order_relaxed);
    out.loop_runtime_requested =
        controller_recipe_detail::loop_runtime_cell().load(std::memory_order_relaxed);
    return out;
}

// The actual startup profile: the pure profile from (mode, concurrency), with the auto-safe
// free-memory adjustments that were applied at startup (recorded above) laid over it. Used by
// /control/state.recipe so startup_env_defaults/restart_required describe what really ran.
[[nodiscard]] inline ControllerRecipeProfile
controller_recipe_startup_profile(const ControllerRecipeStartup& startup) noexcept {
    ControllerRecipeProfile profile =
        controller_recipe_profile_for(startup.variant, startup.mode, startup.concurrency);
    if (startup.prefill_chunk != 0) {
        profile.prefill_chunk = startup.prefill_chunk;
        profile.expert_cache_mb = startup.expert_cache_mb;
        profile.qsa_stream_slots = startup.qsa_stream_slots;
        profile.state_image_slots = startup.state_image_slots;
        profile.allow_big_prefill_chunk = startup.allow_big_prefill_chunk;
    }
    profile = controller_recipe_with_loop_capture(profile, startup.loop_runtime_requested);
    profile.auto_safe = startup.auto_safe;
    profile.auto_safe_tier = startup.auto_safe_tier;
    profile.auto_safe_heavy = startup.auto_safe_heavy;
    profile.auto_safe_free_mib = startup.auto_safe_free_mib;
    profile.mtp_backend = startup.mtp_backend;
    return profile;
}

// Live answer for scheduler.h: 0 means "not a gated, applied scene; stock default 1". It reads
// controller_mode() on every call, so /control/mode auto -> performance -> stable -> auto moves
// Q between rounds without forcing a restart.
[[nodiscard]] inline std::uint32_t controller_recipe_prefill_lane_quantum() noexcept {
    const auto gate = controller_recipe_gate();
    if (gate == ControllerRecipeGate::Off) return 0;
    const auto startup = controller_recipe_startup();
    if (!startup.applied) return 0;
    if (gate == ControllerRecipeGate::Default &&
        startup.variant != ControllerRecipeVariant::Q4Native) {
        return 0;
    }
    const auto profile =
        controller_recipe_profile_for(startup.variant, controller_mode(), startup.concurrency);
    return profile.supported ? profile.lane_quantum : 0;
}

} // namespace ninfer
