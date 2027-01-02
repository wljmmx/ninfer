#pragma once

// N5 repeatable mode -- pure policy core (opt-in, default OFF).
//
// Port mapping of Strata v0.2.47 0bcab671d ("N5: Unify --deterministic and STRATA_REPEATABLE=1
// into one strict repeatable mode"): 64 GPU overflow staging slots, verify windows <= 8 rows,
// no clock/adaptive swaps or CPU expert spill, STRATA_PREFILL_CPU_SHARE=0 (overriding auto),
// STRATA_PREFILL_GROUP_GATHER=0, per-request cpu_experts counter.
//
// This header is the pure policy resolver. It is wired into normalize_engine_options() in
// runtime/engine/model_instance.cpp immediately after apply_controller_recipe_defaults(options)
// (task-38): only NINFER_REPEATABLE=1/true (or a future EngineOptions::deterministic_requested
// passed as deterministic_flag) activates it; default OFF leaves options and the environment
// untouched. The call site there is:
//
//   const auto repeatable = ninfer::runtime::resolve_repeatable_policy(
//       false /* deterministic_requested; see model_instance.cpp */,
//       options.speculative.draft_tokens);
//   if (repeatable.active) {
//       ninfer::runtime::apply_repeatable_overrides(repeatable);
//       options.speculative.draft_tokens = repeatable.draft_tokens;
//       // format_repeatable_banner() / format_repeatable_spill_conflict_warning() -> stderr
//   }
//
// EngineOptions has no deterministic_requested field yet; if one is added (with `--deterministic`
// / NINFER_REPEATABLE mapped in product/config), pass it as deterministic_flag instead of false.
//
// Three-tier repeatable policy (design: docs/maintainer/three-tier-memory-design-2026-12-31.md §2
// "模式即策略表", §3.2 "CPU-half 路径会改变数值，repeatable 模式禁用", §6, §7 task-31):
// repeatable freezes the tier *policy variant selection* for the run. It never changes the budget
// numbers (VRAM/RAM/SSD budgets, host arena, host KV, QSA slots/window, expert-cache size stay
// whatever the normal plan / explicit operator env says) and it never changes KV/state contents
// (KV tier moves stay byte-exact). What it does is pin the three tiers to one plan and disable the
// adaptive / speculative variants that can move a layer between VRAM, RAM and the CPU half:
//
//   tier       Strata N5 knob                    -> NInfer knob that owns the same decision
//   ---------  -------------------------------  ------------------------------------------------
//   VRAM       --pcie-frac 1 / Q4S_TIER_PCIE=1  -> CPU compute legs off: NINFER_CPU_PATH_POLICY=off,
//                                                  NINFER_CPU_LEG_ACT=off, NINFER_PREFILL_CPU_HALF=0,
//                                                  NINFER_PREFILL_CPU_SHARE=0, NINFER_KV_CPU_PARTITION=-1
//   VRAM       --adapt-swaps 0, FS_SLOTS=0      -> NINFER_HEAT_POLICY=0, NINFER_HEAT_SWAP_BUDGET=0,
//                                                  NINFER_EXPERT_PROFILE_ADAPTIVE=0,
//                                                  NINFER_EXPERT_LAYER_WINDOW=0 (fixed seat partition)
//   RAM        STRATA_ADAPT_FETCH=0,            -> NINFER_PREFETCH=0, NINFER_PRED_RING=0,
//              STRATA_ADAPT_ASYNC=0,               NINFER_HOST_FILL_AHEAD=0, NINFER_HOST_FILL_ASYNC=0
//              STRATA_PREFILL_GROUP_GATHER=0       (fixed host-tier fill), NINFER_PREFILL_SEGMENTED=0
//   verify     STRATA_SPEC_FIXED=1              -> NINFER_MTP_SPEC_COST=0, NINFER_MTP_ADAPTIVE=0,
//                                                  NINFER_MTP_SPEC_COST_PROBS=0,
//                                                  NINFER_MTP_SPEC_COST_PERSIST=0
//   verify     windows <= 8 rows                -> options.speculative.draft_tokens <= 7,
//                                                  NINFER_DF2_TREE16_CAL=0
//   overflow   64 GPU overflow slots            -> NINFER_EXPERT_SPILL_SLOTS=64
//
// Knockout details:
//   * CPU compute legs: NINFER_CPU_PATH_POLICY (execution/cpu_path_policy.h:104, default off),
//     NINFER_CPU_LEG_ACT=on (execution/expert_stream.cpp:6045), NINFER_PREFILL_CPU_SHARE
//     (execution/ffn.cpp:3144), NINFER_PREFILL_CPU_HALF (execution/expert_stream.cpp:5785),
//     NINFER_KV_CPU_PARTITION (ops/.../int8/host_partial.h, -1 = off). With these off the only
//     remaining CPU route is the genuine "pool + host tier neither address the expert" fallback;
//     repeatable cannot remove that without a full host complement (NINFER_PREFILL_HOST_FULL=1)
//     and a per-request cpu_experts counter to prove it stayed zero.
//   * Adaptive residency: heat policy defaults to enabled=true with 192 swaps per round
//     (core/expert_heat_policy.h:25-38, 131-145, 212); NINFER_EXPERT_LAYER_WINDOW moves the seat
//     window per layer; NINFER_EXPERT_PROFILE_ADAPTIVE pivots a learned profile.
//   * Prefetch variants: NINFER_PREFETCH / NINFER_PREFETCH_SLOTS (controller prefetch region),
//     NINFER_PRED_RING (prediction ring), NINFER_HOST_FILL_AHEAD (default "prev" speculative host
//     fill; "0" off) and NINFER_HOST_FILL_ASYNC (async prefill host fill; "0" serial).
//   * Verify window: NInfer's verify rectangle is draft_window + 1 wide (program/decode.cpp:2753).
//     MTP drafts are already 1..5; DFlash/DFlash2 allow 1..15 (product/speculative_options.h:46),
//     so 15 clamps to 7 (8 rows). DFlash2 Tree-16 runs up to 16 rows under
//     NINFER_DF2_TREE16_CAL (execution/draft.cpp:1405, ops/dflash2/dflash2_tree16.h:45-51) and is
//     forced off.
//   * 64 overflow slots: NINFER_EXPERT_SPILL_SLOTS=64 (execution/expert_stream.cpp:8155-8186;
//     closest analog is the per-bank step spill ring, carved out of the same resident capacity
//     and capped at capacity/2). NINFER_EXPERT_SPILL_PCT wins over SLOTS when both are set
//     (expert_stream.cpp:8162/8173), so the resolver reports expert_spill_pct_present for the
//     caller to warn on; it does not try to unset it.
//   * per-request cpu_experts counter: not represented in this header; it is the new typed JSONL
//     field in src/serve/request_log.cpp and needs the engine counter patch described in
//     docs/maintainer/three-tier-telemetry-2026-12-31.md.
//
// Default OFF: with neither NINFER_REPEATABLE truthy nor the flag set, active=false, no env
// override is produced and draft_tokens is returned unchanged.
//
// Note on explicit operator values: Strata keeps a value the operator named for some switches
// and overrides others. NInfer's recipe defaults use set_env_default (operator value wins), so
// repeatable mode must write its guarantees with overwrite semantics AFTER the recipe defaults.
// apply_repeatable_overrides() does exactly that. This is deliberate: a partial repeatable mode
// that silently keeps an adaptive source would make the promise false.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "core/tier_reset.h"

namespace ninfer::runtime {

inline constexpr std::uint32_t kRepeatableMaxVerifyRows = 8U;
// decode.cpp:2753 width = draft_window + 1.
inline constexpr std::uint32_t kRepeatableMaxDraftTokens = kRepeatableMaxVerifyRows - 1U;
inline constexpr std::uint32_t kRepeatableOverflowSlots = 64U;
inline constexpr const char* kRepeatableEnvName = "NINFER_REPEATABLE";
inline constexpr const char* kRepeatableSpillPctEnvName = "NINFER_EXPERT_SPILL_PCT";
inline constexpr const char* kRepeatableTierPlanName = "repeatable-fixed-tier-plan";

// What "fixed tier plan" means as data: every switch that could move a layer between VRAM, RAM
// and the CPU half (or change the verify/overflow shape) is pinned off for the run. Budget numbers
// and explicit tier geometry are deliberately not part of this struct.
struct RepeatableTierPlan {
    bool fixed = false;
    bool allow_adaptive_swaps = false;
    bool allow_adaptive_profile = false;
    bool allow_adaptive_prefetch = false;
    bool allow_cpu_expert_spill = false;
    bool allow_cpu_prefill_share = false;
    bool allow_prefill_segmented = false;
    bool allow_adaptive_verify_window = false;
    bool allow_tree16_verify = false;
    bool allow_cpu_kv_partial = false;
};

struct RepeatableEnvOverride {
    const char* name;
    const char* value;
};

struct RepeatablePolicy {
    bool active = false;
    bool requested_by_flag = false;
    bool requested_by_env = false;
    std::uint32_t requested_draft_tokens = 0U;
    // Clamped to kRepeatableMaxDraftTokens when active; the request value when inactive.
    std::uint32_t draft_tokens = 0U;
    bool draft_tokens_clamped = false;
    // True when NINFER_EXPERT_SPILL_PCT is set: that variable wins over the 64-slot override in
    // expert_stream.cpp and the caller should surface the conflict instead of pretending the
    // overflow slot count is guaranteed.
    bool expert_spill_pct_present = false;
    // Fixed three-tier policy flags (all "allow_*" false when active; fixed=true).
    RepeatableTierPlan tier_plan;
    // Strata v0.2.49 b08e6074c (tier reset): "repeatable requests with the adaptive tier on".
    // When NINFER_TIER_RESET is truthy in repeatable mode the request boundary snapshots the
    // first request's pool residency and puts it back before every later request (see
    // core/tier_reset.h). Reported here for the banner/telemetry; the switch itself is read by
    // ExpertStream::note_request_begin() through resolve_tier_reset_policy(), default OFF.
    bool tier_reset = false;
    std::vector<RepeatableEnvOverride> overrides;
};

// (context, name) -> NUL-terminated value or nullptr. Injectable so the policy can be tested
// without touching the process environment.
using RepeatableEnvLookup = const char* (*)(void* context, const char* name);

namespace repeatable_detail {

inline const char* read_process_env(void* /*context*/, const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

}  // namespace repeatable_detail

// NINFER_REPEATABLE parse: unset / empty / "0" / "off" / "false" / "no" (case-insensitive,
// surrounding whitespace ignored) disable; any other non-empty value enables, matching Strata's
// "non-empty and first char != '0'" rule plus explicit off words.
[[nodiscard]] inline bool repeatable_env_enabled(const char* raw) noexcept {
    if (raw == nullptr) { return false; }
    std::string_view text(raw);
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    if (text.empty()) { return false; }
    const auto equals_ci = [&](std::string_view word) {
        if (text.size() != word.size()) { return false; }
        for (std::size_t i = 0; i < text.size(); ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (static_cast<char>(std::tolower(c)) != word[i]) { return false; }
        }
        return true;
    };
    if (equals_ci("off") || equals_ci("false") || equals_ci("no")) { return false; }
    if (text.front() == '0') { return false; }
    return true;
}

[[nodiscard]] inline RepeatablePolicy resolve_repeatable_policy(
    bool deterministic_flag, std::uint32_t requested_draft_tokens,
    RepeatableEnvLookup lookup = nullptr, void* context = nullptr) {
    const RepeatableEnvLookup read = lookup != nullptr ? lookup : &repeatable_detail::read_process_env;
    RepeatablePolicy policy;
    policy.requested_by_flag = deterministic_flag;
    policy.requested_by_env = repeatable_env_enabled(read(context, kRepeatableEnvName));
    policy.requested_draft_tokens = requested_draft_tokens;
    policy.draft_tokens = requested_draft_tokens;
    policy.active = policy.requested_by_flag || policy.requested_by_env;
    if (!policy.active) { return policy; }
    policy.draft_tokens = std::min(requested_draft_tokens, kRepeatableMaxDraftTokens);
    policy.draft_tokens_clamped = policy.draft_tokens != requested_draft_tokens;
    policy.expert_spill_pct_present = read(context, kRepeatableSpillPctEnvName) != nullptr;
    policy.tier_plan.fixed = true;
    policy.tier_reset = resolve_tier_reset_policy(lookup, context).active;
    policy.overrides = {
        {"NINFER_PREFILL_CPU_SHARE", "0"},
        {"NINFER_PREFILL_SEGMENTED", "0"},
        {"NINFER_PREFILL_CPU_HALF", "0"},
        {"NINFER_MTP_SPEC_COST", "0"},
        {"NINFER_MTP_ADAPTIVE", "0"},
        {"NINFER_MTP_SPEC_COST_PROBS", "0"},
        {"NINFER_MTP_SPEC_COST_PERSIST", "0"},
        {"NINFER_DF2_TREE16_CAL", "0"},
        {"NINFER_HEAT_POLICY", "0"},
        {"NINFER_HEAT_SWAP_BUDGET", "0"},
        {"NINFER_EXPERT_PROFILE_ADAPTIVE", "0"},
        {"NINFER_EXPERT_LAYER_WINDOW", "0"},
        {"NINFER_PREFETCH", "0"},
        {"NINFER_PRED_RING", "0"},
        {"NINFER_HOST_FILL_AHEAD", "0"},
        {"NINFER_HOST_FILL_ASYNC", "0"},
        {"NINFER_CPU_PATH_POLICY", "off"},
        {"NINFER_CPU_LEG_ACT", "off"},
        {"NINFER_KV_CPU_PARTITION", "-1"},
        {"NINFER_EXPERT_SPILL_SLOTS", "64"},
    };
    return policy;
}

// `[tier-plan]` startup line for the repeatable mode (three-tier design §6.2). Empty when the
// policy is inactive so callers can print it unconditionally after checking active. Kept here as a
// pure formatter so the exact key=value contract is host-testable without capturing stderr.
[[nodiscard]] inline std::string format_repeatable_banner(const RepeatablePolicy& policy) {
    if (!policy.active) { return {}; }
    char buffer[256];
    std::snprintf(buffer, sizeof buffer,
                  "[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=%u verify_rows=%u "
                  "overrides=%zu spill_pct_conflict=%d",
                  policy.draft_tokens, policy.draft_tokens + 1U, policy.overrides.size(),
                  policy.expert_spill_pct_present ? 1 : 0);
    return std::string(buffer);
}

// Warning line when NINFER_EXPERT_SPILL_PCT is present: that variable wins over the 64-slot
// override in expert_stream.cpp (PCT is read first), so the resolver reports the conflict instead
// of claiming the overflow slot count is guaranteed. Empty when there is nothing to report.
[[nodiscard]] inline std::string
format_repeatable_spill_conflict_warning(const RepeatablePolicy& policy) {
    if (!policy.active || !policy.expert_spill_pct_present) { return {}; }
    return "[tier-plan] warning: NINFER_EXPERT_SPILL_PCT is set and wins over "
           "NINFER_EXPERT_SPILL_SLOTS=64; unset it for the repeatable overflow slot count";
}

// Writes every override with overwrite semantics. Only call when policy.active is true, after
// the recipe env defaults have been installed. Returns the number of variables written.
inline std::size_t apply_repeatable_overrides(const RepeatablePolicy& policy) noexcept {
    if (!policy.active) { return 0U; }
    std::size_t written = 0U;
    for (const auto& item : policy.overrides) {
        if (item.name == nullptr || item.value == nullptr) { continue; }
#if defined(_WIN32)
        if (_putenv_s(item.name, item.value) == 0) { ++written; }
#else
        if (setenv(item.name, item.value, 1) == 0) { ++written; }
#endif
    }
    return written;
}

}  // namespace ninfer::runtime
