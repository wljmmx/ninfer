#pragma once

// N5 repeatable mode -- pure policy core (opt-in, default OFF).
//
// Port mapping of Strata v0.2.47 0bcab671d ("N5: Unify --deterministic and STRATA_REPEATABLE=1
// into one strict repeatable mode"): 64 GPU overflow staging slots, verify windows <= 8 rows,
// no clock/adaptive swaps or CPU expert spill, STRATA_PREFILL_CPU_SHARE=0 (overriding auto),
// STRATA_PREFILL_GROUP_GATHER=0, per-request cpu_experts counter.
//
// NInfer has no single equivalent switch today. This header is the standalone policy resolver;
// it is NOT wired into the runtime by the audit pass that added it. The intended call site is
// normalize_engine_options() in runtime/engine/model_instance.cpp, immediately after
// apply_controller_recipe_defaults(options) (a91bb9083 line 3383):
//
//   const auto repeatable = ninfer::runtime::resolve_repeatable_policy(
//       options.deterministic_requested, options.speculative.draft_tokens);
//   if (repeatable.active) {
//       ninfer::runtime::apply_repeatable_overrides(repeatable);
//       options.speculative.draft_tokens = repeatable.draft_tokens;
//   }
//
// `options.deterministic_requested` does not exist yet: add it to EngineOptions and map
// `--deterministic` / NINFER_REPEATABLE in product/config. `--deterministic` may instead be
// parsed directly as the bool argument; NINFER_REPEATABLE is read by the resolver itself.
//
// Mapping of each Strata N5 knob to the NInfer knob that owns the same decision:
//   STRATA_PREFILL_CPU_SHARE=0        -> NINFER_PREFILL_CPU_SHARE=0      (ffn.cpp:3144, default 0)
//   STRATA_PREFILL_GROUP_GATHER=0     -> NINFER_PREFILL_SEGMENTED=0      (ffn.cpp:4172, default 0)
//   STRATA_SPEC_FIXED=1,
//   STRATA_ADAPT_* / STRATA_FS_SLOTS  -> NINFER_MTP_SPEC_COST=0 (speculative/mtp_cost_window.h:53),
//                                        NINFER_MTP_ADAPTIVE=0 (planning/startup.cpp:1639,1664),
//                                        NINFER_MTP_SPEC_COST_PROBS=0,
//                                        NINFER_MTP_SPEC_COST_PERSIST=0,
//                                        NINFER_HEAT_POLICY=0 (core/expert_heat_policy.h:131),
//                                        NINFER_HEAT_SWAP_BUDGET=0 (:212),
//                                        NINFER_EXPERT_PROFILE_ADAPTIVE=0
//   no CPU expert spill              -> NINFER_PREFILL_CPU_SHARE=0,
//                                        NINFER_CPU_PATH_POLICY=off (execution/cpu_path_policy.h:104),
//                                        NINFER_CPU_LEG_ACT=off (execution/expert_stream.cpp:6045),
//                                        NINFER_KV_CPU_PARTITION=-1 (int8/host_partial.h, -1 = off)
//   64 GPU overflow staging slots    -> NINFER_EXPERT_SPILL_SLOTS=64 (execution/expert_stream.cpp:
//                                        8155-8186; closest analog is the per-bank step spill ring,
//                                        which is carved out of the same resident capacity and is
//                                        capped at capacity/2). NINFER_EXPERT_SPILL_PCT wins over
//                                        SLOTS when both are set (expert_stream.cpp:8162/8173), so
//                                        the resolver reports expert_spill_pct_present for the caller
//                                        to warn on; it does not try to unset it.
//   verify windows <= 8 rows         -> options.speculative.draft_tokens <= 7, because NInfer's
//                                        verify rectangle is draft_window + 1 wide
//                                        (program/decode.cpp:2753). MTP drafts are already 1..5;
//                                        DFlash/DFlash2 allow 1..15 (product/speculative_options.h:46),
//                                        so only those are actually clamped. DFlash2 Tree-16 runs up
//                                        to 16 verify rows under NINFER_DF2_TREE16_CAL
//                                        (execution/draft.cpp:1405) -> forced off here.
//   per-request cpu_experts counter  -> not represented in this header; it needs a new per-request
//                                        counter in the expert CPU half, see the mapping document.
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
#include <cstdlib>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

inline constexpr std::uint32_t kRepeatableMaxVerifyRows = 8U;
// decode.cpp:2753 width = draft_window + 1.
inline constexpr std::uint32_t kRepeatableMaxDraftTokens = kRepeatableMaxVerifyRows - 1U;
inline constexpr std::uint32_t kRepeatableOverflowSlots = 64U;
inline constexpr const char* kRepeatableEnvName = "NINFER_REPEATABLE";
inline constexpr const char* kRepeatableSpillPctEnvName = "NINFER_EXPERT_SPILL_PCT";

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
    policy.overrides = {
        {"NINFER_PREFILL_CPU_SHARE", "0"},
        {"NINFER_PREFILL_SEGMENTED", "0"},
        {"NINFER_MTP_SPEC_COST", "0"},
        {"NINFER_MTP_ADAPTIVE", "0"},
        {"NINFER_MTP_SPEC_COST_PROBS", "0"},
        {"NINFER_MTP_SPEC_COST_PERSIST", "0"},
        {"NINFER_DF2_TREE16_CAL", "0"},
        {"NINFER_HEAT_POLICY", "0"},
        {"NINFER_HEAT_SWAP_BUDGET", "0"},
        {"NINFER_EXPERT_PROFILE_ADAPTIVE", "0"},
        {"NINFER_CPU_PATH_POLICY", "off"},
        {"NINFER_CPU_LEG_ACT", "off"},
        {"NINFER_KV_CPU_PARTITION", "-1"},
        {"NINFER_EXPERT_SPILL_SLOTS", "64"},
    };
    return policy;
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
