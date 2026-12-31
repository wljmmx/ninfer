// Host integration test for the task-38 normalize_engine_options() repeatable hook.
//
// Calls the real normalize_engine_options() with an unknown/empty artifact path and
// NINFER_CONTROLLER_RECIPE=0: the controller recipe returns before any CUDA query, the Host
// budget derivation is skipped by supplying an explicit host_capacity_bytes, and no Device is
// touched. The test pins:
//   * default OFF / NINFER_REPEATABLE=0: no option change, no env writes;
//   * NINFER_REPEATABLE=1 / true: draft_tokens <= 7 (DFlash/DFlash2 15/8 -> 7, MTP 5 stays 5)
//     and all 20 env overrides applied with overwrite semantics (operator/recipe values replaced);
//   * NINFER_EXPERT_SPILL_PCT: left in place and reported by the resolver as a conflict.

#include "runtime/engine/model_instance.h"
#include "runtime/engine/repeatable_mode.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

std::optional<std::string> read_env(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* value = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (value == nullptr) { return std::nullopt; }
    return std::string(value);
}

void write_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value);
#else
    (void)setenv(name, value, 1);
#endif
}

void clear_env(const char* name) {
#if defined(_WIN32)
    (void)_putenv_s(name, "");
#else
    (void)unsetenv(name);
#endif
}

const char* kOverrideNames[] = {
    "NINFER_PREFILL_CPU_SHARE", "NINFER_PREFILL_SEGMENTED", "NINFER_PREFILL_CPU_HALF",
    "NINFER_MTP_SPEC_COST", "NINFER_MTP_ADAPTIVE", "NINFER_MTP_SPEC_COST_PROBS",
    "NINFER_MTP_SPEC_COST_PERSIST", "NINFER_DF2_TREE16_CAL", "NINFER_HEAT_POLICY",
    "NINFER_HEAT_SWAP_BUDGET", "NINFER_EXPERT_PROFILE_ADAPTIVE", "NINFER_EXPERT_LAYER_WINDOW",
    "NINFER_PREFETCH", "NINFER_PRED_RING", "NINFER_HOST_FILL_AHEAD", "NINFER_HOST_FILL_ASYNC",
    "NINFER_CPU_PATH_POLICY", "NINFER_CPU_LEG_ACT", "NINFER_KV_CPU_PARTITION",
    "NINFER_EXPERT_SPILL_SLOTS",
};

// Restores the process environment on scope exit, so the test never leaks env into another test.
class EnvBackup {
public:
    EnvBackup() {
        save("NINFER_CONTROLLER_RECIPE");
        save("NINFER_FAMILY_DEFAULTS");
        save("NINFER_REPEATABLE");
        save("NINFER_EXPERT_SPILL_PCT");
        for (const char* name : kOverrideNames) { save(name); }
    }
    ~EnvBackup() {
        for (const auto& item : saved_) {
            if (item.second.has_value()) {
                write_env(item.first.c_str(), item.second->c_str());
            } else {
                clear_env(item.first.c_str());
            }
        }
    }
    EnvBackup(const EnvBackup&)            = delete;
    EnvBackup& operator=(const EnvBackup&) = delete;

private:
    void save(const char* name) { saved_.emplace_back(name, read_env(name)); }
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

// Clean baseline for one normalize call: no repeatable env, no spill-pct conflict, recipe gate
// explicitly off (keeps the call host-only), and all 20 override names unset.
void reset_baseline() {
    write_env("NINFER_CONTROLLER_RECIPE", "0");
    clear_env("NINFER_FAMILY_DEFAULTS");
    clear_env("NINFER_REPEATABLE");
    clear_env("NINFER_EXPERT_SPILL_PCT");
    for (const char* name : kOverrideNames) { clear_env(name); }
}

ninfer::EngineOptions base_options() {
    ninfer::EngineOptions options;
    options.artifact_path.clear(); // unknown variant -> controller recipe returns before CUDA
    options.purpose       = ninfer::EnginePurpose::Generation;
    options.max_concurrency = 1;
    options.max_context     = 2048;
    // Has a value, so normalize skips the Host RAM / WDDM budget derivation branch.
    options.context_cache.host_capacity_bytes = std::size_t{0};
    return options;
}

void test_default_off_leaves_options_and_env_untouched() {
    reset_baseline();
    // Values a recipe/operator might already have installed; inactive repeatable must not move them.
    write_env("NINFER_HEAT_POLICY", "1");
    write_env("NINFER_MTP_SPEC_COST", "1");
    ninfer::EngineOptions options = base_options();
    options.speculative.draft_tokens = 15;
    const ninfer::EngineOptions normalized = ninfer::runtime::normalize_engine_options(options);
    check(normalized.speculative.draft_tokens == 15U,
          "default OFF: DFlash/DFlash2 draft width is untouched");
    check(read_env("NINFER_HEAT_POLICY") == "1" && read_env("NINFER_MTP_SPEC_COST") == "1",
          "default OFF: existing env values are untouched");
    check(!read_env("NINFER_PREFILL_CPU_SHARE").has_value() &&
              !read_env("NINFER_EXPERT_SPILL_SLOTS").has_value(),
          "default OFF: no repeatable env override is written");
}

void test_repeatable_zero_is_off() {
    reset_baseline();
    write_env("NINFER_REPEATABLE", "0");
    ninfer::EngineOptions options = base_options();
    options.speculative.draft_tokens = 15;
    const ninfer::EngineOptions normalized = ninfer::runtime::normalize_engine_options(options);
    check(normalized.speculative.draft_tokens == 15U, "NINFER_REPEATABLE=0: draft width untouched");
    check(!read_env("NINFER_HEAT_POLICY").has_value() &&
              !read_env("NINFER_EXPERT_SPILL_SLOTS").has_value(),
          "NINFER_REPEATABLE=0: no override written");
}

void test_repeatable_one_clamps_and_overrides() {
    reset_baseline();
    write_env("NINFER_REPEATABLE", "1");
    ninfer::EngineOptions options = base_options();
    options.speculative.draft_tokens = 15;
    const ninfer::EngineOptions normalized = ninfer::runtime::normalize_engine_options(options);
    check(normalized.speculative.draft_tokens == 7U,
          "NINFER_REPEATABLE=1: 15 draft rows clamp to 7 (8 verify rows)");
    check(read_env("NINFER_HEAT_POLICY") == "0" && read_env("NINFER_HEAT_SWAP_BUDGET") == "0",
          "NINFER_REPEATABLE=1: adaptive heat swaps off");
    check(read_env("NINFER_EXPERT_PROFILE_ADAPTIVE") == "0" &&
              read_env("NINFER_EXPERT_LAYER_WINDOW") == "0",
          "NINFER_REPEATABLE=1: adaptive profile and moving seat window off");
    check(read_env("NINFER_PREFILL_CPU_SHARE") == "0" &&
              read_env("NINFER_PREFILL_SEGMENTED") == "0" &&
              read_env("NINFER_PREFILL_CPU_HALF") == "0",
          "NINFER_REPEATABLE=1: CPU prefill variants off");
    check(read_env("NINFER_CPU_PATH_POLICY") == "off" &&
              read_env("NINFER_CPU_LEG_ACT") == "off" &&
              read_env("NINFER_KV_CPU_PARTITION") == "-1",
          "NINFER_REPEATABLE=1: CPU leg switches off");
    check(read_env("NINFER_MTP_SPEC_COST") == "0" &&
              read_env("NINFER_MTP_ADAPTIVE") == "0" &&
              read_env("NINFER_MTP_SPEC_COST_PROBS") == "0" &&
              read_env("NINFER_MTP_SPEC_COST_PERSIST") == "0" &&
              read_env("NINFER_DF2_TREE16_CAL") == "0",
          "NINFER_REPEATABLE=1: adaptive verify/Tree-16 off");
    check(read_env("NINFER_PREFETCH") == "0" && read_env("NINFER_PRED_RING") == "0" &&
              read_env("NINFER_HOST_FILL_AHEAD") == "0" &&
              read_env("NINFER_HOST_FILL_ASYNC") == "0",
          "NINFER_REPEATABLE=1: prefetch variants off");
    check(read_env("NINFER_EXPERT_SPILL_SLOTS") == "64",
          "NINFER_REPEATABLE=1: 64 overflow slots");
}

void test_repeatable_true_and_verify_row_ceiling() {
    reset_baseline();
    write_env("NINFER_REPEATABLE", "true");
    ninfer::EngineOptions eight = base_options();
    eight.speculative.draft_tokens = 8;
    check(ninfer::runtime::normalize_engine_options(eight).speculative.draft_tokens == 7U,
          "NINFER_REPEATABLE=true: 8 drafts clamp to 7");
    ninfer::EngineOptions five = base_options();
    five.speculative.draft_tokens = 5;
    check(ninfer::runtime::normalize_engine_options(five).speculative.draft_tokens == 5U,
          "NINFER_REPEATABLE=true: MTP 5 drafts stay 5");
}

void test_explicit_operator_values_are_overridden() {
    reset_baseline();
    write_env("NINFER_REPEATABLE", "1");
    // Simulates recipe defaults / operator settings that would otherwise keep an adaptive source
    // alive; repeatable overwrites them after apply_controller_recipe_defaults().
    write_env("NINFER_HEAT_POLICY", "1");
    write_env("NINFER_HEAT_SWAP_BUDGET", "192");
    write_env("NINFER_MTP_SPEC_COST", "1");
    write_env("NINFER_PREFETCH", "1");
    ninfer::EngineOptions options = base_options();
    options.speculative.draft_tokens = 15;
    (void)ninfer::runtime::normalize_engine_options(options);
    check(read_env("NINFER_HEAT_POLICY") == "0" &&
              read_env("NINFER_HEAT_SWAP_BUDGET") == "0" &&
              read_env("NINFER_MTP_SPEC_COST") == "0" && read_env("NINFER_PREFETCH") == "0",
          "repeatable overwrites explicit adaptive values after recipe defaults");
}

void test_spill_pct_conflict_is_left_in_place() {
    reset_baseline();
    write_env("NINFER_REPEATABLE", "1");
    write_env("NINFER_EXPERT_SPILL_PCT", "50");
    ninfer::EngineOptions options = base_options();
    options.speculative.draft_tokens = 15;
    (void)ninfer::runtime::normalize_engine_options(options);
    check(read_env("NINFER_EXPERT_SPILL_PCT") == "50",
          "spill pct conflict: PCT is reported, not unset");
    check(read_env("NINFER_EXPERT_SPILL_SLOTS") == "64",
          "spill pct conflict: SLOTS override is still written");
    const auto policy = ninfer::runtime::resolve_repeatable_policy(false, 15U);
    check(policy.expert_spill_pct_present, "spill pct conflict: resolver reports the conflict");
    check(ninfer::runtime::format_repeatable_banner(policy).find("spill_pct_conflict=1") !=
              std::string::npos,
          "spill pct conflict: banner flag is set");
}

}  // namespace

int main() {
    EnvBackup backup;
    test_default_off_leaves_options_and_env_untouched();
    test_repeatable_zero_is_off();
    test_repeatable_one_clamps_and_overrides();
    test_repeatable_true_and_verify_row_ceiling();
    test_explicit_operator_values_are_overridden();
    test_spill_pct_conflict_is_left_in_place();
    if (failures != 0) {
        std::fprintf(stderr, "test_normalize_repeatable: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_normalize_repeatable: all checks passed\n");
    return 0;
}
