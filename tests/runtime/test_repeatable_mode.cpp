// N5 repeatable mode policy core, without a Device or a process-environment write.
//
// The resolver is pure: it reads NINFER_REPEATABLE through an injectable lookup, returns the
// clamped verify width and the exact overwrite list the runtime will apply after the controller
// recipe's set_env_default() calls. Default OFF is the whole contract of the first case.

#include "runtime/engine/repeatable_mode.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace {

using ninfer::runtime::RepeatableEnvOverride;
using ninfer::runtime::RepeatablePolicy;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

struct FakeEnv {
    const char* name;
    const char* value;
};

const char* fake_lookup(void* context, const char* name) {
    if (name == nullptr) { return nullptr; }
    const auto* env = static_cast<const FakeEnv*>(context);
    if (env == nullptr) { return nullptr; }
    for (; env->name != nullptr; ++env) {
        if (std::string_view(env->name) == name) { return env->value; }
    }
    return nullptr;
}

const RepeatableEnvOverride* find_override(const RepeatablePolicy& policy, const char* name) {
    for (const auto& item : policy.overrides) {
        if (std::string_view(item.name) == name) { return &item; }
    }
    return nullptr;
}

bool has_override(const RepeatablePolicy& policy, const char* name, const char* value) {
    const auto* item = find_override(policy, name);
    return item != nullptr && std::string_view(item->value) == value;
}

// Default OFF: no flag, no NINFER_REPEATABLE -> nothing changes, not even the draft width.
void test_default_is_off() {
    const FakeEnv env[] = {{nullptr, nullptr}};
    const RepeatablePolicy policy =
        ninfer::runtime::resolve_repeatable_policy(false, 15U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(!policy.active, "default: inactive");
    check(!policy.requested_by_flag, "default: flag not reported");
    check(!policy.requested_by_env, "default: env not reported");
    check(!policy.tier_plan.fixed, "default: tier plan not fixed");
    check(policy.overrides.empty(), "default: no env override");
    check(policy.draft_tokens == 15U, "default: draft width untouched");
    check(!policy.draft_tokens_clamped, "default: no clamp reported");
    check(ninfer::runtime::apply_repeatable_overrides(policy) == 0U,
          "default: apply writes nothing");
}

// NINFER_REPEATABLE=1 turns the whole policy on and clamps a DFlash/DFlash2 width.
void test_env_enables_and_clamps() {
    const FakeEnv env[] = {{"NINFER_REPEATABLE", "1"}, {nullptr, nullptr}};
    const RepeatablePolicy policy =
        ninfer::runtime::resolve_repeatable_policy(false, 15U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(policy.active, "env=1: active");
    check(policy.requested_by_env, "env=1: reported as env");
    check(!policy.requested_by_flag, "env=1: not reported as flag");
    check(policy.requested_draft_tokens == 15U, "env=1: request remembered");
    check(policy.draft_tokens == 7U, "env=1: 15 draft rows clamp to 7 (8 verify rows)");
    check(policy.draft_tokens_clamped, "env=1: clamp reported");
    check(!policy.expert_spill_pct_present, "env=1: no spill pct conflict by default");
    check(policy.tier_plan.fixed, "env=1: fixed tier plan armed");
    check(!policy.tier_plan.allow_adaptive_swaps, "env=1: adaptive swaps disabled");
    check(!policy.tier_plan.allow_adaptive_profile, "env=1: adaptive profile disabled");
    check(!policy.tier_plan.allow_adaptive_prefetch, "env=1: adaptive prefetch disabled");
    check(!policy.tier_plan.allow_cpu_expert_spill, "env=1: CPU expert spill disabled");
    check(!policy.tier_plan.allow_cpu_prefill_share, "env=1: prefill CPU share disabled");
    check(!policy.tier_plan.allow_prefill_segmented, "env=1: segmented prefill disabled");
    check(!policy.tier_plan.allow_adaptive_verify_window, "env=1: adaptive verify window disabled");
    check(!policy.tier_plan.allow_tree16_verify, "env=1: Tree-16 verify disabled");
    check(!policy.tier_plan.allow_cpu_kv_partial, "env=1: CPU KV partial disabled");

    static constexpr struct {
        const char* name;
        const char* value;
    } expected[] = {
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
    check(policy.overrides.size() == sizeof(expected) / sizeof(expected[0]),
          "env=1: override count matches the documented list");
    for (const auto& item : expected) {
        check(has_override(policy, item.name, item.value), item.name);
    }
}

// --deterministic (the bool) enables the same policy and also wins over an env that says off.
void test_flag_enables_and_wins_over_off_env() {
    const FakeEnv env[] = {{"NINFER_REPEATABLE", "0"}, {nullptr, nullptr}};
    const RepeatablePolicy policy =
        ninfer::runtime::resolve_repeatable_policy(true, 5U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(policy.active, "flag: active");
    check(policy.requested_by_flag, "flag: reported as flag");
    check(!policy.requested_by_env, "flag: env=0 is not reported");
    check(policy.draft_tokens == 5U, "flag: MTP 5 draft rows are already <= 8 verify rows");
    check(!policy.draft_tokens_clamped, "flag: 5 drafts not clamped");
    check(policy.tier_plan.fixed, "flag: fixed tier plan armed");
    check(has_override(policy, "NINFER_MTP_SPEC_COST", "0"), "flag: adaptive MTP window off");
    check(has_override(policy, "NINFER_HEAT_POLICY", "0"), "flag: adaptive swaps off");
    check(has_override(policy, "NINFER_CPU_PATH_POLICY", "off"), "flag: CPU path off");
    check(has_override(policy, "NINFER_PREFETCH", "0"), "flag: prefetch variants off");
    check(has_override(policy, "NINFER_HOST_FILL_AHEAD", "0"), "flag: host fill ahead off");
    check(has_override(policy, "NINFER_EXPERT_SPILL_SLOTS", "64"), "flag: 64 overflow slots");
}

// Parse edge cases of NINFER_REPEATABLE.
void test_env_parse() {
    check(!ninfer::runtime::repeatable_env_enabled(nullptr), "parse: null is off");
    check(!ninfer::runtime::repeatable_env_enabled(""), "parse: empty is off");
    check(!ninfer::runtime::repeatable_env_enabled("0"), "parse: 0 is off");
    check(!ninfer::runtime::repeatable_env_enabled(" 0 "), "parse: padded 0 is off");
    check(!ninfer::runtime::repeatable_env_enabled("off"), "parse: off is off");
    check(!ninfer::runtime::repeatable_env_enabled("OFF"), "parse: OFF is off");
    check(!ninfer::runtime::repeatable_env_enabled("false"), "parse: false is off");
    check(!ninfer::runtime::repeatable_env_enabled("no"), "parse: no is off");
    check(ninfer::runtime::repeatable_env_enabled("1"), "parse: 1 is on");
    check(ninfer::runtime::repeatable_env_enabled("on"), "parse: on is on");
    check(ninfer::runtime::repeatable_env_enabled("true"), "parse: true is on");
    check(ninfer::runtime::repeatable_env_enabled("yes"), "parse: yes is on");
    check(ninfer::runtime::repeatable_env_enabled("auto"), "parse: auto is on");
    check(ninfer::runtime::repeatable_env_enabled(" 1 "), "parse: padded 1 is on");
}

// NINFER_EXPERT_SPILL_PCT wins over the SLOTS override in expert_stream.cpp; report it.
void test_spill_pct_conflict_is_reported() {
    const FakeEnv env[] = {{"NINFER_REPEATABLE", "1"},
                           {"NINFER_EXPERT_SPILL_PCT", "50"},
                           {nullptr, nullptr}};
    const RepeatablePolicy policy =
        ninfer::runtime::resolve_repeatable_policy(false, 15U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(policy.active, "spill pct: active");
    check(policy.expert_spill_pct_present, "spill pct: conflict reported");
    check(has_override(policy, "NINFER_EXPERT_SPILL_SLOTS", "64"),
          "spill pct: 64-slot override still listed");
}

// MTP's maximum draft width (5) never trips the verify-row clamp.
void test_mtp_width_not_clamped() {
    const FakeEnv env[] = {{"NINFER_REPEATABLE", "1"}, {nullptr, nullptr}};
    const RepeatablePolicy policy =
        ninfer::runtime::resolve_repeatable_policy(false, 5U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(policy.draft_tokens == 5U, "mtp: 5 drafts stay 5");
    check(!policy.draft_tokens_clamped, "mtp: no clamp");
}

// 8 verify rows is the ceiling: draft width 8 is clamped to 7, draft width 7 stays.
void test_verify_row_ceiling() {
    const FakeEnv env[] = {{"NINFER_REPEATABLE", "1"}, {nullptr, nullptr}};
    const RepeatablePolicy eight =
        ninfer::runtime::resolve_repeatable_policy(false, 8U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(eight.draft_tokens == 7U && eight.draft_tokens_clamped, "ceiling: 8 drafts clamp to 7");
    const RepeatablePolicy seven =
        ninfer::runtime::resolve_repeatable_policy(false, 7U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(seven.draft_tokens == 7U && !seven.draft_tokens_clamped, "ceiling: 7 drafts stay 7");
}

// The `[tier-plan]` startup line and the spill-pct conflict warning are pure string contracts.
void test_banner_and_conflict_warning() {
    const FakeEnv off_env[] = {{nullptr, nullptr}};
    const RepeatablePolicy off =
        ninfer::runtime::resolve_repeatable_policy(false, 15U, &fake_lookup,
                                                   const_cast<FakeEnv*>(off_env));
    check(ninfer::runtime::format_repeatable_banner(off).empty(),
          "banner: inactive policy prints nothing");
    check(ninfer::runtime::format_repeatable_spill_conflict_warning(off).empty(),
          "warning: inactive policy prints nothing");

    const FakeEnv env[] = {{"NINFER_REPEATABLE", "1"}, {nullptr, nullptr}};
    const RepeatablePolicy active =
        ninfer::runtime::resolve_repeatable_policy(false, 15U, &fake_lookup,
                                                   const_cast<FakeEnv*>(env));
    check(ninfer::runtime::format_repeatable_banner(active) ==
              "[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=7 verify_rows=8 "
              "overrides=20 spill_pct_conflict=0",
          "banner: exact key=value line");
    check(ninfer::runtime::format_repeatable_spill_conflict_warning(active).empty(),
          "warning: absent without NINFER_EXPERT_SPILL_PCT");

    const FakeEnv conflict_env[] = {{"NINFER_REPEATABLE", "1"},
                                    {"NINFER_EXPERT_SPILL_PCT", "50"},
                                    {nullptr, nullptr}};
    const RepeatablePolicy conflict =
        ninfer::runtime::resolve_repeatable_policy(false, 5U, &fake_lookup,
                                                   const_cast<FakeEnv*>(conflict_env));
    check(ninfer::runtime::format_repeatable_banner(conflict) ==
              "[tier-plan] mode=repeatable fixed_tier_plan=1 draft_tokens=5 verify_rows=6 "
              "overrides=20 spill_pct_conflict=1",
          "banner: conflict flag set");
    const std::string warning =
        ninfer::runtime::format_repeatable_spill_conflict_warning(conflict);
    check(warning.rfind("[tier-plan] warning: ", 0) == 0 &&
              warning.find("NINFER_EXPERT_SPILL_PCT") != std::string::npos &&
              warning.find("NINFER_EXPERT_SPILL_SLOTS=64") != std::string::npos,
          "warning: names the winning PCT and the overridden SLOTS");
}

}  // namespace

int main() {
    test_default_is_off();
    test_env_enables_and_clamps();
    test_flag_enables_and_wins_over_off_env();
    test_env_parse();
    test_spill_pct_conflict_is_reported();
    test_mtp_width_not_clamped();
    test_verify_row_ceiling();
    test_banner_and_conflict_warning();
    if (failures != 0) {
        std::fprintf(stderr, "test_repeatable_mode: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_repeatable_mode: all checks passed\n");
    return 0;
}
