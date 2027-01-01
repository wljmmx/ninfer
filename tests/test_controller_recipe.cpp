// Pure checks for the unified controller-owned q4native 262k recipe (docs section 186; the
// 2026-12-26 default-on merge of the console-tuned preset).
// No device, model, worker or GPU is needed: the mapping and the live scheduler policy are host
// logic, and the startup env writer lives in model_instance.cpp's integration path.

#include "core/controller_recipe.h"
#include "core/expert_heat_policy.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "runtime/engine/wddm_pressure_recovery.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void set_env_value(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

const char* env_value(const std::vector<std::pair<std::string, std::string>>& env,
                      const char* name) {
    for (const auto& [key, value] : env) {
        if (key == name) return value.c_str();
    }
    return nullptr;
}

void check_env(const std::vector<std::pair<std::string, std::string>>& env, const char* name,
               const char* expected) {
    const char* actual = env_value(env, name);
    if (actual == nullptr) {
        std::fprintf(stderr, "FAIL: env %s missing, want %s\n", name, expected);
        ++failures;
        return;
    }
    if (std::strcmp(actual, expected) != 0) {
        std::fprintf(stderr, "FAIL: env %s=%s, want %s\n", name, actual, expected);
        ++failures;
    }
}

} // namespace

int main() {
    using ninfer::ControllerMode;
    using namespace ninfer;

    // Gate: unset is the unified default (q4native only); explicit "0" is off for every variant;
    // explicit non-zero is the historical all-recognized-variants path.
    set_env_value("NINFER_CONTROLLER_RECIPE", nullptr);
    check(controller_recipe_enabled(), "unified recipe is not disabled when the env is unset");
    check(controller_recipe_gate() == ControllerRecipeGate::Default,
          "unset env is the default gate");
    check(std::strcmp(controller_recipe_gate_name(controller_recipe_gate()), "default") == 0,
          "default gate name");
    check(controller_recipe_enabled_for_variant(ControllerRecipeVariant::Q4Native),
          "default gate enables the unified q4native recipe");
    check(!controller_recipe_enabled_for_variant(ControllerRecipeVariant::Precision) &&
              !controller_recipe_enabled_for_variant(ControllerRecipeVariant::NativeE2),
          "default gate does not change precision/e2 defaults");
    check(!controller_recipe_explicit_requested(), "unset env is not an explicit request");
    set_env_value("NINFER_CONTROLLER_RECIPE", "0");
    check(!controller_recipe_enabled(), "NINFER_CONTROLLER_RECIPE=0 disables the recipe");
    check(controller_recipe_gate() == ControllerRecipeGate::Off, "explicit 0 is the off gate");
    check(!controller_recipe_enabled_for_variant(ControllerRecipeVariant::Q4Native),
          "explicit 0 disables the default q4native recipe");
    set_env_value("NINFER_CONTROLLER_RECIPE", "1");
    check(controller_recipe_enabled(), "NINFER_CONTROLLER_RECIPE=1 enables the recipe");
    check(controller_recipe_gate() == ControllerRecipeGate::On, "explicit 1 is the on gate");
    check(controller_recipe_enabled_for_variant(ControllerRecipeVariant::Precision),
          "explicit 1 keeps the historical all-variants path");
    check(controller_recipe_explicit_requested(), "explicit 1 is an explicit request");
    set_env_value("NINFER_WDDM_GOVERNOR", nullptr);
    check(controller_wddm_governor_enabled(),
          "runtime WDDM governor is on by default under the recipe gate");
    set_env_value("NINFER_WDDM_GOVERNOR", "0");
    check(!controller_wddm_governor_enabled(), "NINFER_WDDM_GOVERNOR=0 opts the governor out");
    set_env_value("NINFER_WDDM_GOVERNOR", nullptr);
    set_env_value("NINFER_CONTROLLER_RECIPE", "0");
    // Task-18 made the WDDM governor universal for all supported variants; the recipe gate no
    // longer gates it. Only the explicit NINFER_WDDM_GOVERNOR=0 opt-out (checked above) disables it.
    check(controller_wddm_governor_enabled(),
          "runtime WDDM governor stays enabled without the recipe gate");
    set_env_value("NINFER_CONTROLLER_RECIPE", "1");

    // P1: the two-tier MTP proposal vocabulary is controller policy, not an opt-in experiment.
    {
        using namespace ninfer::models::text_arch::execution;
        const auto stable_vocab = mtp_tier0_vocab_policy(ControllerMode::Stable);
        const auto auto_vocab   = mtp_tier0_vocab_policy(ControllerMode::Auto);
        const auto perf_vocab   = mtp_tier0_vocab_policy(ControllerMode::Performance);
        check(!stable_vocab.enabled && stable_vocab.rows == 65536 &&
                  stable_vocab.hold_rounds == 32,
              "stable MTP policy keeps the full head only");
        check(auto_vocab.enabled && auto_vocab.rows == 65536 && auto_vocab.hold_rounds == 32,
              "auto MTP policy starts at 65536 rows with a 32-round hold");
        check(perf_vocab.enabled && perf_vocab.rows == 131072 &&
                  perf_vocab.hold_rounds == 8,
              "performance MTP policy starts at 131072 rows with an 8-round hold");

        set_env_value("NINFER_MTP_TIER0_VOCAB", nullptr);
        set_env_value("NINFER_MTP_TIER0_ROWS", nullptr);
        set_env_value("NINFER_MTP_TIER0_HOLD", nullptr);
        mtp_tier0_tuned_rows().store(0);
        set_controller_mode_runtime(ControllerMode::Auto);
        check(mtp_tier0_vocab_enabled() && mtp_tier0_vocab_rows() == 65536 &&
                  mtp_tier0_hold_rounds() == 32,
              "auto mode enables P1 without an experiment env");
        check(mtp_tier0_vocab_next_rows(65536, 65535, 248320) == 0 &&
                  mtp_tier0_vocab_next_rows(65536, 65536, 248320) == 131072 &&
                  mtp_tier0_vocab_next_rows(131072, 131072, 248320) == 196608 &&
                  mtp_tier0_vocab_next_rows(196608, 196608, 248320) == 248256 &&
                  mtp_tier0_vocab_next_rows(248256, 248255, 248320) == 0,
              "tier-0 ladder promotes only after an out-of-tier token and stops below vocab");
        check(mtp_tier0_vocab_next_rows(131072, 140000, 151936) == 140032,
              "tier-0 ladder falls back to a smaller 64-row prefix for a small vocabulary");
        observe_mtp_tier0_tokens(nullptr, 0, 248320);
        const std::int32_t inside_tier[] = {100, 65535};
        observe_mtp_tier0_tokens(inside_tier, 2, 248320);
        check(mtp_tier0_vocab_rows() == 65536 && mtp_tier0_tuned_rows().load() == 65536,
              "tokens inside the active prefix do not promote");
        const std::int32_t out_of_tier[] = {10, 70000};
        observe_mtp_tier0_tokens(out_of_tier, 2, 248320);
        check(mtp_tier0_vocab_rows() == 131072 && mtp_tier0_tuned_rows().load() == 131072,
              "an out-of-tier licensed token promotes the tier-0 rows once");
        const std::int32_t next_tier[] = {131072};
        observe_mtp_tier0_tokens(next_tier, 1, 248320);
        check(mtp_tier0_vocab_rows() == 196608,
              "further observations continue up the tier-0 ladder");
        set_controller_mode_runtime(ControllerMode::Performance);
        check(mtp_tier0_vocab_enabled() && mtp_tier0_hold_rounds() == 8 &&
                  mtp_tier0_vocab_rows() == 196608,
              "performance mode applies its shorter hold live and keeps tuned rows monotonic");
        set_controller_mode_runtime(ControllerMode::Auto);
        check(mtp_tier0_vocab_rows() == 196608,
              "switching back to auto does not discard an already tuned prefix row count");
        mtp_tier0_tuned_rows().store(0);
        set_controller_mode_runtime(ControllerMode::Performance);
        check(mtp_tier0_vocab_rows() == 131072,
              "performance baseline becomes the tuned row count");
        set_controller_mode_runtime(ControllerMode::Auto);
        check(mtp_tier0_vocab_rows() == 131072,
              "switching from performance to auto preserves its higher baseline");
        mtp_tier0_tuned_rows().store(0);
        set_controller_mode_runtime(ControllerMode::Stable);
        check(!mtp_tier0_vocab_enabled(), "stable mode turns P1 off live");
        set_env_value("NINFER_MTP_TIER0_VOCAB", "1");
        check(mtp_tier0_vocab_enabled(), "explicit VOCAB=1 remains an operator override");
        set_env_value("NINFER_MTP_TIER0_ROWS", "65536");
        check(mtp_tier0_vocab_rows() == 65536, "explicit ROWS overrides the controller rows");
        mtp_tier0_tuned_rows().store(0);
        observe_mtp_tier0_tokens(out_of_tier, 2, 248320);
        check(mtp_tier0_vocab_rows() == 65536 && mtp_tier0_tuned_rows().load() == 0,
              "explicit ROWS locks the row count and disables automatic promotion");
        set_env_value("NINFER_MTP_TIER0_HOLD", "7");
        check(mtp_tier0_hold_rounds() == 7, "explicit HOLD overrides the controller hold");
        set_env_value("NINFER_MTP_TIER0_VOCAB", nullptr);
        set_env_value("NINFER_MTP_TIER0_ROWS", nullptr);
        set_env_value("NINFER_MTP_TIER0_HOLD", nullptr);
        set_controller_mode_runtime(ControllerMode::Auto);
        check(mtp_tier0_vocab_rows() == 65536,
              "resetting the ROWS override returns to the auto policy baseline");
        set_controller_mode_runtime(ControllerMode::Auto);
    }

    // task14/04: no recipe mode may pin NINFER_QSA_HOST_TIER_WINDOW. The old non-stable 524288
    // literal bypassed qsa_host_tier_policy(mode); leaving the env unset lets tier_window_blocks()
    // take the mode's bounded cap (auto/stable 131072, large geometry 32768; performance 131072).
    for (const ControllerMode mode :
         {ControllerMode::Auto, ControllerMode::Stable, ControllerMode::Performance}) {
        check(env_value(controller_recipe_env_defaults(controller_recipe_profile(mode, 4)),
                        "NINFER_QSA_HOST_TIER_WINDOW") == nullptr,
              "recipe never emits NINFER_QSA_HOST_TIER_WINDOW; qsa_host_tier_policy owns the cap");
    }
    const auto auto_tier = qsa_host_tier_policy(ControllerMode::Auto);
    check(auto_tier.window_cap_blocks == 131072 &&
              auto_tier.large_geometry_window_cap_blocks == 32768 &&
              auto_tier.demand_paging && auto_tier.pager_batch_blocks == 8192,
          "auto QSA host-tier policy: 131072 window, 32768 large-geometry cap, batch 8192");
    const auto stable_tier = qsa_host_tier_policy(ControllerMode::Stable);
    check(stable_tier.window_cap_blocks == 131072 &&
              stable_tier.large_geometry_window_cap_blocks == 32768 &&
              stable_tier.demand_paging && stable_tier.pager_batch_blocks == 8192,
          "stable QSA host-tier policy: 131072 window, 32768 large-geometry cap, batch 8192");
    const auto perf_tier = qsa_host_tier_policy(ControllerMode::Performance);
    check(perf_tier.window_cap_blocks == 131072 &&
              perf_tier.large_geometry_window_cap_blocks == 131072 &&
              perf_tier.demand_paging && perf_tier.pager_batch_blocks == 16384,
          "performance QSA host-tier policy: 131072 cap for every geometry, batch 16384");
    // task-18: the runtime resize executor shares this one mode/geometry ceiling with the
    // constructor, and pressure targets are fractions of the construction baseline.
    check(qsa_host_tier_window_cap(ControllerMode::Auto, 262144) == 131072 &&
              qsa_host_tier_window_cap(ControllerMode::Auto, 1048576) == 32768 &&
              qsa_host_tier_window_cap(ControllerMode::Stable, 1048576) == 32768 &&
              qsa_host_tier_window_cap(ControllerMode::Performance, 1048576) == 131072,
          "runtime window cap follows the mode/geometry policy of the constructor");
    check(qsa_host_tier_pressure_window_target(131072, 4) == 65536 &&
              qsa_host_tier_pressure_window_target(300000, 200000) == 200000 &&
              qsa_host_tier_pressure_window_target(131072, 200000) == 131072 &&
              qsa_host_tier_pressure_window_target(3, 4) == 3,
          "pressure window target halves the baseline, floored at table rows");
    check(qsa_stream_pressure_slots_target(49152, 4) == 24576 &&
              qsa_stream_pressure_slots_target(4096, 8192) == 4096 &&
              qsa_stream_pressure_slots_target(0, 4) == 0,
          "pressure slot target halves the baseline, floored at table rows");

    // task-83: active QSA table rows follow the actual elastic StateImage residency, not the
    // startup C8 table. C8 state1 (table_rows=16, loop capacity 2) is the C1-equivalent 2 rows;
    // state2 -> 4; full state8 -> 16; no elastic info -> the full table (stock behaviour).
    const auto c8_state1_rows = qsa_active_table_rows(16, 2, 1);
    check(c8_state1_rows.lane_slots == 1 && c8_state1_rows.passes == 2 &&
              c8_state1_rows.max_concurrency == 8 && c8_state1_rows.rows == 2,
          "C8 state1 active QSA rows = 2 (C1-equivalent), stride 8");
    check(qsa_active_table_rows(16, 2, 2).rows == 4 &&
              qsa_active_table_rows(16, 2, 8).rows == 16 &&
              qsa_active_table_rows(16, 2, 0).rows == 16 &&
              qsa_active_table_rows(8, 2, 4).rows == 8 &&
              qsa_active_table_rows(8, 1, 1).rows == 1,
          "QSA active rows follow state residency (2/4/16, full fallback, C4, loop-off)");
    const auto auto_state1_target = qsa_state_profile_target(
        ControllerMode::Auto, 1, 2, 65536, 1048576);
    check(auto_state1_target.slots == 32768 && auto_state1_target.window_blocks == 131072,
          "state1 C8 QSA target is the C1/C2 profile (32768 slots, 131072 window)");
    const auto auto_state2_target = qsa_state_profile_target(
        ControllerMode::Auto, 2, 2, 65536, 1048576);
    check(auto_state2_target.slots == 32768 && auto_state2_target.window_blocks == 131072,
          "state2 C8 QSA target is the C2 profile (32768 slots, 131072 window)");
    const auto auto_state3_target = qsa_state_profile_target(
        ControllerMode::Auto, 3, 2, 65536, 1048576);
    check(auto_state3_target.slots == 0 && auto_state3_target.window_blocks == 0,
          "state>=3 keeps the construction C4/C8 QSA profile (no ladder target)");
    const auto perf_state1_target = qsa_state_profile_target(
        ControllerMode::Performance, 1, 2, 65536, 1048576);
    check(perf_state1_target.slots == 32768 && perf_state1_target.window_blocks == 131072,
          "performance state1 QSA target matches the C1 window cap");
    const auto loop_off_state1_target = qsa_state_profile_target(
        ControllerMode::Auto, 1, 1, 65536, 524288);
    check(loop_off_state1_target.slots == 32768 &&
              loop_off_state1_target.window_blocks == 65536,
          "loop-off state1 target uses the effective 1-row geometry");
    // task-92: any actual slots/window change invalidates the retained-checkpoint QSA geometry
    // epoch; an identical target (recapture-only) does not.
    check(qsa_geometry_changed(16384, 32768, 32768, 32768, 131072) &&
              qsa_geometry_changed(32768, 32768, 32768, 16384, 32768) &&
              qsa_geometry_changed(32768, 131072, 131072, 32768, 32768) &&
              !qsa_geometry_changed(16384, 131072, 131072, 16384, 131072) &&
              !qsa_geometry_changed(32768, 131072, 131072, 32768, 131072),
          "QSA geometry change detects slots/window changes and ignores identical geometry");

    // task-87: tri-state operator channel and default-on per mode. Unset/auto = Auto+Performance
    // on, Stable conservative; "0" opts out everywhere; any other value forces on (A/B, incl.
    // Stable). The env is read at call time, so repeated host checks exercise every state.
    set_env_value("NINFER_STATE_PROFILE_QSA", nullptr);
    check(qsa_state_profile_env_override() == -1,
          "unset NINFER_STATE_PROFILE_QSA is the default tri-state");
    check(qsa_state_profile_mode_enabled(ControllerMode::Auto, -1) &&
              qsa_state_profile_mode_enabled(ControllerMode::Performance, -1) &&
              !qsa_state_profile_mode_enabled(ControllerMode::Stable, -1),
          "default: Auto/Performance enable the state profile, Stable stays conservative");
    set_env_value("NINFER_STATE_PROFILE_QSA", "auto");
    check(qsa_state_profile_env_override() == -1 &&
              !qsa_state_profile_mode_enabled(ControllerMode::Stable, -1),
          "explicit auto equals the default gate");
    set_env_value("NINFER_STATE_PROFILE_QSA", "0");
    check(qsa_state_profile_env_override() == 0 &&
              !qsa_state_profile_mode_enabled(ControllerMode::Auto, 0) &&
              !qsa_state_profile_mode_enabled(ControllerMode::Performance, 0) &&
              !qsa_state_profile_mode_enabled(ControllerMode::Stable, 0),
          "NINFER_STATE_PROFILE_QSA=0 opts out for every mode");
    set_env_value("NINFER_STATE_PROFILE_QSA", "1");
    check(qsa_state_profile_env_override() == 1 &&
              qsa_state_profile_mode_enabled(ControllerMode::Auto, 1) &&
              qsa_state_profile_mode_enabled(ControllerMode::Performance, 1) &&
              qsa_state_profile_mode_enabled(ControllerMode::Stable, 1),
          "NINFER_STATE_PROFILE_QSA=1 forces the profile for every mode (A/B incl. Stable)");
    set_env_value("NINFER_STATE_PROFILE_QSA", "yes");
    check(qsa_state_profile_env_override() == 1,
          "any non-zero/non-auto value is the forced A/B gate");
    set_env_value("NINFER_STATE_PROFILE_QSA", nullptr);

    // task-96: profile-active small-state EC headroom floor defaults to 1400 MiB (LOW+550);
    // NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0 explicitly restores the mode band (opt-out).
    set_env_value("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB", nullptr);
    check(qsa_state_profile_headroom_floor_mib() == 1400.0,
          "unset QSA headroom floor defaults to 1400 MiB");
    set_env_value("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB", "0");
    check(qsa_state_profile_headroom_floor_mib() == 0.0,
          "NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB=0 opts out");
    set_env_value("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB", "1500");
    check(qsa_state_profile_headroom_floor_mib() == 1500.0,
          "explicit positive QSA headroom floor is honoured");
    set_env_value("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB", "bogus");
    check(qsa_state_profile_headroom_floor_mib() == 1400.0,
          "invalid QSA headroom floor falls back to the 1400 MiB default");
    set_env_value("NINFER_STATE_PROFILE_QSA_HEADROOM_FLOOR_MIB", nullptr);

    // task-87: state_lanes 1 and 2 share one small-state band/target; 3+ is construction.
    check(qsa_state_profile_band(0) == QsaStateProfileBand::Unknown &&
              qsa_state_profile_band(1) == QsaStateProfileBand::Small &&
              qsa_state_profile_band(2) == QsaStateProfileBand::Small &&
              qsa_state_profile_band(3) == QsaStateProfileBand::Construction &&
              qsa_state_profile_band(8) == QsaStateProfileBand::Construction,
          "state-profile bands: 1..2 small, 3.. construction, 0 unknown");
    check(std::strcmp(qsa_state_profile_band_name(QsaStateProfileBand::Small), "small(1..2)") == 0 &&
              std::strcmp(qsa_state_profile_band_name(QsaStateProfileBand::Construction),
                          "construction(3..)") == 0 &&
              std::strcmp(qsa_state_profile_band_name(QsaStateProfileBand::Unknown),
                          "unknown") == 0,
          "state-profile band names are the log vocabulary");
    check(qsa_state_profile_same_band(1, 2) && !qsa_state_profile_same_band(2, 3) &&
              !qsa_state_profile_same_band(0, 1) && qsa_state_profile_same_band(3, 8),
          "state_lanes 1 and 2 are the same state-profile band; 3+ is another band");
    const auto small1 = qsa_state_profile_target_for(ControllerMode::Auto, 1, 2, 65536,
                                                     1048576, 16384, 32768);
    const auto small2 = qsa_state_profile_target_for(ControllerMode::Auto, 2, 2, 65536,
                                                     1048576, 16384, 32768);
    const auto construction3 = qsa_state_profile_target_for(ControllerMode::Auto, 3, 2, 65536,
                                                            1048576, 16384, 32768);
    const auto construction8 = qsa_state_profile_target_for(ControllerMode::Auto, 8, 2, 65536,
                                                            1048576, 16384, 32768);
    check(small1.slots == 32768 && small1.window_blocks == 131072 &&
              small2.slots == 32768 && small2.window_blocks == 131072 &&
              small1.slots == small2.slots && small1.window_blocks == small2.window_blocks,
          "state1 and state2 share the same QSA target (32768/131072)");
    // Even with loop capacity 1 the 1..2 band is one target (the C2-equivalent rows); state1
    // must not get a smaller 65536 window that would bounce when the next request reaches 2.
    const auto loop_off1 = qsa_state_profile_target_for(ControllerMode::Auto, 1, 1, 65536,
                                                        1048576, 16384, 32768);
    const auto loop_off2 = qsa_state_profile_target_for(ControllerMode::Auto, 2, 1, 65536,
                                                        1048576, 16384, 32768);
    check(loop_off1.slots == 32768 && loop_off1.window_blocks == 131072 &&
              loop_off1.slots == loop_off2.slots &&
              loop_off1.window_blocks == loop_off2.window_blocks,
          "loop-off state1/state2 also share one target (C2-equivalent rows)");
    check(construction3.slots == 16384 && construction3.window_blocks == 32768 &&
              construction8.slots == 16384 && construction8.window_blocks == 32768,
          "state>=3 restores the construction profile (16384/32768, QSA16K C4 knee)");
    const auto fallback = qsa_state_profile_target_for(ControllerMode::Auto, 0, 2, 65536,
                                                       1048576, 16384, 32768);
    check(fallback.slots == 16384 && fallback.window_blocks == 32768,
          "no ladder target (state 0/non-elastic) falls back to the construction geometry");

    // task-87: exponential failure backoff 5 -> 10 -> 20 -> 40 -> 60 (capped).
    check(qsa_state_profile_retry_delay_ms(0) == 5000 &&
              qsa_state_profile_retry_delay_ms(1) == 5000 &&
              qsa_state_profile_retry_delay_ms(2) == 10000 &&
              qsa_state_profile_retry_delay_ms(3) == 20000 &&
              qsa_state_profile_retry_delay_ms(4) == 40000 &&
              qsa_state_profile_retry_delay_ms(5) == 60000 &&
              qsa_state_profile_retry_delay_ms(6) == 60000 &&
              qsa_state_profile_retry_delay_ms(99) == 60000,
          "state-profile failure backoff is 5/10/20/40/60 s capped");

    // task-87: gate priority (ownership -> timing -> capture/idle -> headroom).
    {
        using ninfer::QsaStateProfileDefer;
        using ninfer::QsaStateProfileGate;
        const auto decide = [](QsaStateProfileGate g) { return qsa_state_profile_gate(g); };
        QsaStateProfileGate base;
        base.enabled = true;
        base.eligible = true;
        check(decide(QsaStateProfileGate{}) == QsaStateProfileDefer::Disabled,
              "gate: disabled");
        check(decide(base) == QsaStateProfileDefer::None,
              "gate: enabled+eligible idle non-growth passes");
        auto g = base;
        g.already_at_target = true;
        check(decide(g) == QsaStateProfileDefer::AlreadyAtTarget, "gate: already-at-target");
        g = base;
        g.wddm_active = g.wddm_recovery = g.pending_resize = g.settling = g.capturing =
            g.idle = false;
        g.retry_ok = false;
        g.device_headroom_ok = false;
        check(decide(g) == QsaStateProfileDefer::RetryBackoff, "gate: retry backoff");
        g = base;
        g.wddm_active = true;
        g.wddm_recovery = true;
        g.pending_resize = true;
        g.settling = true;
        g.growth = true;
        g.cooldown_ok = false;
        g.capturing = true;
        g.idle = false;
        g.device_headroom_ok = false;
        g.host_headroom_ok = false;
        check(decide(g) == QsaStateProfileDefer::WddmActive,
              "gate: WDDM active wins over every other blocker");
        g = base;
        g.wddm_recovery = true;
        g.pending_resize = true;
        g.settling = true;
        g.capturing = true;
        g.idle = false;
        check(decide(g) == QsaStateProfileDefer::WddmRecovery,
              "gate: WDDM recovery wins over pending/settling/capture");
        g = base;
        g.pending_resize = true;
        g.settling = true;
        g.capturing = true;
        g.idle = false;
        check(decide(g) == QsaStateProfileDefer::PendingResize,
              "gate: another parked QSA resize owns the executor");
        g = base;
        g.settling = true;
        g.capturing = true;
        g.idle = false;
        check(decide(g) == QsaStateProfileDefer::Settling,
              "gate: settling/hysteresis wins over capture/idle");
        g = base;
        g.growth = true;
        g.cooldown_ok = false;
        g.capturing = true;
        g.idle = false;
        check(decide(g) == QsaStateProfileDefer::Cooldown, "gate: growth cooldown");
        g = base;
        g.growth = false;
        g.cooldown_ok = false;
        check(decide(g) == QsaStateProfileDefer::None,
              "gate: cooldown applies to growth only; restore/shrink may run");
        g = base;
        g.capturing = true;
        g.idle = false;
        check(decide(g) == QsaStateProfileDefer::Capturing,
              "gate: capturing wins over non-idle");
        g = base;
        g.idle = false;
        g.device_headroom_ok = false;
        g.host_headroom_ok = false;
        check(decide(g) == QsaStateProfileDefer::NonIdle, "gate: non-idle wins over headroom");
        g = base;
        g.device_headroom_ok = false;
        g.host_headroom_ok = false;
        check(decide(g) == QsaStateProfileDefer::DeviceHeadroom,
              "gate: device headroom refused before host");
        g = base;
        g.device_headroom_ok = true;
        g.host_headroom_ok = false;
        check(decide(g) == QsaStateProfileDefer::HostHeadroom, "gate: host headroom refused");
        g = base;
        g.growth = true;
        g.cooldown_ok = true;
        check(decide(g) == QsaStateProfileDefer::None, "gate: settled growth passes");
        check(std::strcmp(qsa_state_profile_defer_name(QsaStateProfileDefer::WddmActive),
                          "wddm-active") == 0 &&
                  std::strcmp(qsa_state_profile_defer_name(QsaStateProfileDefer::Cooldown),
                              "cooldown") == 0 &&
                  std::strcmp(qsa_state_profile_defer_name(QsaStateProfileDefer::DeviceHeadroom),
                              "device-headroom") == 0 &&
                  std::strcmp(qsa_state_profile_defer_name(QsaStateProfileDefer::HostHeadroom),
                              "host-headroom") == 0 &&
                  std::strcmp(qsa_state_profile_defer_name(QsaStateProfileDefer::None),
                              "none") == 0,
              "state-profile defer reasons are the log vocabulary");
    }

    // task-87/88: WDDM pressure slot target must honor the observed-residency target too. A
    // state-profile baseline 32768 (construction 16384, C8 rows) pressures to 16384, not 8192.
    check(ninfer::runtime::wddm_pressure_qsa_slots_target_for(8192, 16384, 32768) == 16384 &&
              ninfer::runtime::wddm_pressure_qsa_slots_target_for(24576, 14166, 28332) ==
                  24576 &&
              ninfer::runtime::wddm_pressure_qsa_slots_target_for(24576, 24576, 24576) ==
                  24576 &&
              ninfer::runtime::wddm_pressure_qsa_slots_target_for(14166, 14166, 24576) ==
                  14166 &&
              ninfer::runtime::wddm_pressure_qsa_slots_target_for(8192, 16384, 16384) ==
                  16384 &&
              ninfer::runtime::wddm_pressure_qsa_slots_target_for(0, 0, 32768) == 32768,
          "pressure slots target: state-profile baseline 32768 -> 16384; observed trade preserved");

    // 2026-12-26 q4native C4/262k long-context QSA matrix (132k prompt, EC14000): 16K is the knee
    // for all three modes (24K only +2.9% Perf / +1.2% Stable, no Auto gain, for ~170 MiB). Only
    // this validated scene gets the startup default; every other tier/context/variant stays auto.
    check(controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                     ControllerMode::Auto, 4, 262144) == 16384,
          "q4native C4/262k auto QSA startup default is 16384");
    check(controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                     ControllerMode::Performance, 4, 262144) ==
              16384,
          "q4native C4/262k performance QSA startup default is 16384 (same 16K knee)");
    check(controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                     ControllerMode::Stable, 4, 262144) == 16384,
          "q4native C4/262k stable QSA startup default is 16384");
    check(controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                     ControllerMode::Auto, 4, 131072) == 0 &&
              controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                         ControllerMode::Performance, 4,
                                                         131072) == 0 &&
              controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                         ControllerMode::Auto, 2, 262144) == 0 &&
              controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Q4Native,
                                                         ControllerMode::Auto, 8, 262144) == 0,
          "only q4native C4/262k gets the mode QSA default; other tiers/contexts stay auto");
    check(controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Precision,
                                                     ControllerMode::Auto, 4, 262144) == 0 &&
              controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::NativeE2,
                                                         ControllerMode::Auto, 4, 262144) == 0 &&
              controller_recipe_qsa_stream_slots_default(ControllerRecipeVariant::Qwen4ExpPrecision,
                                                         ControllerMode::Performance, 4,
                                                         262144) == 0,
          "other variants keep auto QSA slots");
    // task-56: task-55 measured the q4native C8 262k vision true-8 auto-safe near scene
    // (state_images=8, EC12800) at QSA 4096/8192/16384 -> makespan 235.8/184.3/160.3 s,
    // aggregate 3360/4298/4942 tok/s, TTFT median 231.7/178.4/156.4 s. 16384 held min WDDM free
    // 963.3 > LOW 850, enter 0, state 8/8, EC constant. Only this scene takes the 16K default.
    {
        ControllerRecipeStartup c8_true8{};
        c8_true8.applied = true;
        c8_true8.variant = ControllerRecipeVariant::Q4Native;
        c8_true8.concurrency = 8;
        c8_true8.max_context = 262144;
        c8_true8.auto_safe = true;
        c8_true8.auto_safe_tier = ControllerRecipeAutoSafeTier::Near;
        c8_true8.state_image_slots = 8;
        check(controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 262144, true, 8) ==
                  16384,
              "task-56 q4native C8/262k vision true-8 auto-safe near QSA default is 16384");
        check(controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 262144, false, 8) == 0,
              "task-56 non-vision C8 keeps the engine auto QSA default (not the 16K knee)");
        check(controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 131072, true, 8) == 0 &&
                  controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 1048576, true, 8) ==
                      0,
              "task-56 other C8 contexts keep the original 4096/auto QSA logic");
        check(controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 262144, true, 1) ==
                  16384,
              "task-56/R1 follow-up: an effective state1 (operator state-slot override) still "
              "takes the C8 near-vision 16K default");
        for (std::uint32_t effective = 1; effective <= 7; ++effective) {
            check(controller_recipe_c8_qsa_stream_slots_default(c8_true8, 8, 262144, true,
                                                                effective) == 16384,
                  "task-56/R1 follow-up: C8 near vision startup QSA default stays 16K for "
                  "effective state slots 1..7");
        }
        ControllerRecipeStartup c8_low = c8_true8;
        c8_low.auto_safe_tier = ControllerRecipeAutoSafeTier::Low;
        c8_low.state_image_slots = 1;
        check(controller_recipe_c8_qsa_stream_slots_default(c8_low, 8, 262144, true, 1) == 0,
              "task-56 C8 low (EC14000/state1) keeps the original 4096 QSA auto");
        ControllerRecipeStartup c8_full = c8_true8;
        c8_full.auto_safe = false;
        c8_full.auto_safe_tier = ControllerRecipeAutoSafeTier::Full;
        check(controller_recipe_c8_qsa_stream_slots_default(c8_full, 8, 262144, true, 8) == 0 &&
                  controller_recipe_c8_qsa_stream_slots_default(c8_full, 8, 262144, true, 1) ==
                      0,
              "task-56 C8 full (EC15300/state8, auto_safe=false) keeps the original 4096 QSA auto");
        ControllerRecipeStartup c8_not_applied = c8_true8;
        c8_not_applied.applied = false;
        check(controller_recipe_c8_qsa_stream_slots_default(c8_not_applied, 8, 262144, true, 8) ==
                  0,
              "task-56 the C8 16K default requires the applied q4native recipe");
        ControllerRecipeStartup c4 = c8_true8;
        c4.concurrency = 4;
        c4.state_image_slots = 4;
        check(controller_recipe_c8_qsa_stream_slots_default(c4, 4, 262144, true, 4) == 0 &&
                  controller_recipe_qsa_stream_slots_default(
                      ControllerRecipeVariant::Q4Native, ControllerMode::Auto, 4, 262144) ==
                      16384,
              "task-56 leaves the q4native C4/262k 16K QSA default unchanged");
        check(qsa_host_tier_policy(ControllerMode::Auto).large_geometry_window_cap_blocks ==
                      32768 &&
                  qsa_host_tier_window_cap(ControllerMode::Auto, 262144) == 131072,
              "task-56 keeps the C8 QSA host-tier window at 32768 blocks (policy unchanged)");
    }

    // task-102/R1/R5 + follow-up: generalized QSA startup defaults and the canonical state-profile
    // restore target. C8 near vision takes the 16K knee at startup even with an operator
    // state-slot override (effective state slots < 8), so the first prefill never runs at a 4096
    // transient; the restore target is the same recipe/scene canonical 16384, matching an 8-lane
    // startup. Non-vision/full/low still keep 8192/4096/4096.
    {
        ControllerRecipeStartup c8_near{};
        c8_near.applied = true;
        c8_near.variant = ControllerRecipeVariant::Q4Native;
        c8_near.concurrency = 8;
        c8_near.max_context = 262144;
        c8_near.auto_safe = true;
        c8_near.auto_safe_tier = ControllerRecipeAutoSafeTier::Near;
        c8_near.state_image_slots = 8;
        check(controller_recipe_q4native_stream_slots_default(
                  c8_near, 8, 262144, true, 8) == 16384,
              "task-102/R1: C8 near vision true-8 startup QSA slots = 16384");
        check(controller_recipe_q4native_stream_slots_default(
                  c8_near, 8, 262144, true, 1) == 16384,
              "task-102/R1 follow-up: C8 near vision state=1 startup takes the 16K knee (not 4096)");
        for (std::uint32_t effective = 1; effective <= 7; ++effective) {
            check(controller_recipe_q4native_stream_slots_default(c8_near, 8, 262144, true,
                                                                  effective) == 16384,
                  "task-102/R1 follow-up: C8 near vision effective state slots 1..7 startup QSA = 16K");
        }
        check(controller_recipe_q4native_stream_slots_default(
                  c8_near, 8, 262144, false, 1) == 8192,
              "task-102/R1: C8 non-vision state=1 keeps 8192 startup QSA slots");
        check(controller_recipe_q4native_stream_slots_default(
                  c8_near, 8, 262144, false, 8) == 8192,
              "task-102/R1: C8 non-vision keeps 8192 startup QSA slots");
        check(controller_recipe_qsa_restore_slots_default(c8_near, 8, 262144, true) == 16384,
              "task-102/R1: C8 near vision canonical restore slots = 16384");
        check(controller_recipe_qsa_restore_slots_default(c8_near, 8, 262144, false) == 8192,
              "task-102/R1: C8 near non-vision canonical restore slots = 8192");
        c8_near.auto_safe = false;
        c8_near.auto_safe_tier = ControllerRecipeAutoSafeTier::Full;
        check(controller_recipe_qsa_restore_slots_default(c8_near, 8, 262144, true) == 4096 &&
                  controller_recipe_qsa_restore_slots_default(c8_near, 8, 262144, false) == 8192,
              "task-102/R1: C8 full canonical restore keeps 4096/8192");
        ControllerRecipeStartup c8_low = c8_near;
        c8_low.auto_safe = true;
        c8_low.auto_safe_tier = ControllerRecipeAutoSafeTier::Low;
        c8_low.state_image_slots = 1;
        check(controller_recipe_qsa_restore_slots_default(c8_low, 8, 262144, true) == 4096 &&
                  controller_recipe_q4native_stream_slots_default(c8_low, 8, 262144, true, 1) ==
                      4096,
              "task-102/R1: C8 low keeps the 4096 vision geometry in startup and restore");

        ControllerRecipeStartup c3{};
        c3.applied = true;
        c3.variant = ControllerRecipeVariant::Q4Native;
        c3.concurrency = 3;
        c3.max_context = 262144;
        c3.auto_safe = true;
        c3.auto_safe_tier = ControllerRecipeAutoSafeTier::Near;
        c3.state_image_slots = 1;
        check(controller_recipe_q4native_stream_slots_default(c3, 3, 262144, true, 1) == 16384 &&
                  controller_recipe_q4native_stream_slots_default(c3, 3, 262144, false, 1) ==
                      16384 &&
                  controller_recipe_qsa_restore_slots_default(c3, 3, 262144, true) == 16384,
              "task-102/R5: C3 uses the 16K C4 knee in startup and restore");
        check(controller_recipe_qsa_stream_slots_default(
                  ControllerRecipeVariant::Q4Native, ControllerMode::Auto, 3, 262144) == 16384 &&
                  controller_recipe_qsa_stream_slots_default(
                      ControllerRecipeVariant::Q4Native, ControllerMode::Auto, 4, 262144) ==
                      16384 &&
                  controller_recipe_qsa_stream_slots_default(
                      ControllerRecipeVariant::Q4Native, ControllerMode::Auto, 5, 262144) ==
                      0,
              "task-102/R5: recipe_qsa_stream_slots_default covers C3/C4 only (C5-7 use the vision split)");
        for (std::uint32_t c = 5; c <= 7; ++c) {
            ControllerRecipeStartup startup{};
            startup.applied = true;
            startup.variant = ControllerRecipeVariant::Q4Native;
            startup.concurrency = c;
            startup.max_context = 262144;
            startup.auto_safe = true;
            startup.auto_safe_tier = ControllerRecipeAutoSafeTier::Near;
            startup.state_image_slots = c;
            check(controller_recipe_q4native_stream_slots_default(startup, c, 262144, true, c) ==
                          16384 &&
                      controller_recipe_q4native_stream_slots_default(startup, c, 262144, false,
                                                                    c) == 8192,
                  "task-102/R5: C5..C7 QSA startup slots vision 16K / non-vision 8192");
            check(controller_recipe_qsa_restore_slots_default(startup, c, 262144, true) == 16384 &&
                      controller_recipe_qsa_restore_slots_default(startup, c, 262144, false) ==
                          8192,
                  "task-102/R5: C5..C7 canonical restore matches startup QSA slots");
        }

        // Pure scene-target resolution: construction band uses the canonical slots and the
        // CURRENT mode's window cap; small band (1..2) stays 32768/131072.
        const auto auto_restore = qsa_state_profile_target_for_scene(
            ControllerMode::Auto, 8, 2, 65536, 1048576, 16384);
        const auto perf_restore = qsa_state_profile_target_for_scene(
            ControllerMode::Performance, 8, 2, 65536, 1048576, 16384);
        check(auto_restore.slots == 16384 && auto_restore.window_blocks == 32768 &&
                  perf_restore.slots == 16384 && perf_restore.window_blocks == 131072,
              "task-102/R1: canonical restore 16384 with Auto window 32768 / Performance 131072");
        const auto small_auto = qsa_state_profile_target_for_scene(
            ControllerMode::Auto, 1, 2, 65536, 1048576, 16384);
        const auto small_perf = qsa_state_profile_target_for_scene(
            ControllerMode::Performance, 1, 2, 65536, 1048576, 16384);
        check(small_auto.slots == 32768 && small_auto.window_blocks == 131072 &&
                  small_perf.slots == 32768 && small_perf.window_blocks == 131072,
              "task-102/R1: small band 1..2 keeps 32768/131072 in Auto and Performance");
        const auto clamped = qsa_state_profile_target_for_scene(
            ControllerMode::Auto, 8, 2, 1024, 8192, 16384);
        check(clamped.slots == 16384 && clamped.window_blocks == 8192,
              "task-102/R1: restore window is clamped to n_blocks");
    }

    // task-103: streamed-QSA dummy paged-KV all-resident rule (pure decision). GPU 2027-01-01:
    // default threshold 192 MiB AND startup effective physical state base slots must be 1..2
    // (state-profile small band / C1-C2 / operator override 1-2); startup state>=3 always keeps
    // the minimum residency cap because state=8's captured whole-step graph was slower.
    {
        constexpr std::uint64_t kPageBytes = 2560ULL;
        constexpr std::uint64_t kPageBytesBig = 5120ULL;
        const std::uint64_t max192 = 192ULL << 20;
        check(kDefaultKvDummyResidentMaxBytes == max192,
              "task-103: default dummy-resident threshold is 192 MiB");
        // C1 auto: startup_state_slots=1, extra 586 pages (~1.43 MiB) -> all-resident.
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 586, kPageBytes, max192, 1),
              "task-103: C1 auto (startup state slots 1) extra 586 pages stays device-resident");
        // C8/262k auto: extra 33354 pages x 5120 B = 162.9 MiB. Only the small-state band
        // (operator state=1/2) may uncap; startup state=8/3+ keeps the minimum cap.
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 33354, kPageBytesBig, max192, 1) &&
                  controller_streamed_qsa_dummy_kv_device_resident(true, 33354, kPageBytesBig,
                                                                   max192, 2),
              "task-103: C8/262k extra 162.9 MiB with startup state slots 1/2 is all-resident");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 33354, kPageBytesBig,
                                                                max192, 8),
              "task-103: C8/262k extra 162.9 MiB with startup state slots 8 keeps the cap");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 33354, kPageBytesBig,
                                                                max192, 3),
              "task-103: startup state slots 3 also keeps the minimum cap");
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 33354, kPageBytes, max192, 2),
              "task-103: C8/262k extra 33354 x 2560 B with startup state slots 2 is all-resident");
        // A small extra cost still must not uncap at startup state>=3.
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 28672, kPageBytes, max192, 1),
              "task-103: 28672 pages x 2560 B (~70 MiB) with startup state slots 1 is all-resident");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 28672, kPageBytes, max192, 8),
              "task-103: even a small extra with startup state slots 8 keeps the cap");
        // C8/1M default extra 133413 pages: over the threshold in every state.
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 133413, kPageBytesBig,
                                                                max192, 1) &&
                  !controller_streamed_qsa_dummy_kv_device_resident(true, 133413, kPageBytesBig,
                                                                    max192, 8),
              "task-103: C8/1M default extra (~650 MiB) keeps the cap at startup state 1 and 8");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 133413, kPageBytes, max192, 1),
              "task-103: C8/1M extra x 2560 B (~326 MiB) also exceeds the 192 MiB threshold");
        check(!controller_streamed_qsa_dummy_kv_device_resident(false, 586, kPageBytes, max192, 1),
              "task-103: a non-all-indexed scene keeps the existing cap");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 1, 0, max192, 1),
              "task-103: zero payload stride never claims the all-resident dummy path");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 586, kPageBytes, max192, 0),
              "task-103: unknown startup state slots (0) keep the existing cap");
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 0, kPageBytes, 0, 1),
              "task-103: extra=0 at startup state slots 1 is all-resident even with zero threshold");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 0, kPageBytes, max192, 8),
              "task-103: extra=0 still caps at startup state slots 8");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 586, kPageBytes, 0, 1),
              "task-103: env threshold 0 disables the dummy all-resident rule");
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 78644, kPageBytes, max192, 1),
              "task-103: threshold is inclusive at extra*payload <= max bytes");
        check(controller_streamed_qsa_dummy_kv_device_resident(true, 78643, kPageBytes, max192, 1),
              "task-103: extra*payload just below 192 MiB stays device-resident");
        const std::uint64_t max16 = 16ULL << 20;
        check(!controller_streamed_qsa_dummy_kv_device_resident(true, 6554, kPageBytes, max16, 1) &&
                  controller_streamed_qsa_dummy_kv_device_resident(true, 6553, kPageBytes, max16, 1),
              "task-103: an explicit 16 MiB threshold boundary still behaves as before");
        set_env_value("NINFER_KV_DUMMY_RESIDENT_MAX_MIB", "8");
        check(controller_recipe_kv_dummy_resident_max_bytes() == (8ULL << 20),
              "task-103: NINFER_KV_DUMMY_RESIDENT_MAX_MIB overrides the threshold");
        set_env_value("NINFER_KV_DUMMY_RESIDENT_MAX_MIB", "bogus");
        check(controller_recipe_kv_dummy_resident_max_bytes() == max192,
              "task-103: invalid threshold env falls back to 192 MiB");
        set_env_value("NINFER_KV_DUMMY_RESIDENT_MAX_MIB", nullptr);
        check(controller_recipe_kv_dummy_resident_max_bytes() == max192,
              "task-103: unset threshold env defaults to 192 MiB");
    }

    // task-102/R5: the q4native lane ladder covers every legal concurrency 1..8. C3 mirrors C4
    // (EC16000/14000/14000, state=c/full or 1/near|low); C5..C8 use EC15300 full / EC12800 near
    // with true-C state images. Other variants keep their measured 1/2/4/8 set.
    for (const auto mode : {ControllerMode::Auto, ControllerMode::Performance,
                            ControllerMode::Stable}) {
        for (std::uint32_t c = 1; c <= 8; ++c) {
            check(controller_recipe_profile(mode, c).supported,
                  "task-102/R5: every lane count 1..8 has a q4native profile");
        }
    }
    check(!controller_recipe_profile(ControllerMode::Auto, 0).supported &&
              !controller_recipe_profile(ControllerMode::Auto, 9).supported,
          "task-102/R5: lane counts outside 1..8 stay unsupported");
    check(!controller_recipe_profile_for(ControllerRecipeVariant::Precision,
                                         ControllerMode::Auto, 3)
               .supported,
          "non-q4native families keep their measured 1/2/4/8 recipe set");
    {
        for (std::uint32_t c = 1; c <= 8; ++c) {
            const auto full = controller_recipe_profile(ControllerMode::Auto, c);
            check(full.supported && full.concurrency == c && full.token_fast == (c >= 2U) &&
                      full.state_image_slots == c && full.prefill_chunk == 4096 &&
                      full.allow_big_prefill_chunk && full.lane_quantum == (c >= 2U ? 8 : 1) &&
                      full.keep_tail_capture == (c <= 4U) &&
                      full.expert_cache_mb == (c >= 5U ? 15300U : 16000U),
                  "task-102/R5: Auto full ladder fields");
            check(std::string(full.name) == "q4native-262k-c" + std::to_string(c),
                  "task-102/R5: Auto full profile name carries the actual C");
            const auto full_env = controller_recipe_env_defaults(full);
            check_env(full_env, "NINFER_EXPERT_CACHE_MB",
                      (c >= 5U ? "15300" : "16000"));
            check_env(full_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", std::to_string(c).c_str());
            check_env(full_env, "NINFER_CONTROLLER_ACTIVE_CONCURRENCY",
                      std::to_string(c).c_str());
            check_env(full_env, "NINFER_HOST_LEG_GRAPH_BATCH", std::to_string(c).c_str());
            check_env(full_env, "NINFER_HL_PIN_INCREMENTAL", "1");
            check_env(full_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
            check(env_value(full_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
                  "task-102/R5: q4native recipe leaves QSA stream slots to engine defaults");
            check(env_value(full_env, "NINFER_HEAT_SWAP_BUDGET") == nullptr,
                  "heat swap budget is a general framework default, not a q4native recipe env");
            if (c >= 2U) {
                check_env(full_env, "NINFER_MOE_TOKEN_FAST", "1");
                check_env(full_env, "NINFER_Q5_C8", "1");
                check_env(full_env, "NINFER_DEC_Q8_SHARED", "1");
            } else {
                check(env_value(full_env, "NINFER_MOE_TOKEN_FAST") == nullptr &&
                          env_value(full_env, "NINFER_Q5_C8") == nullptr &&
                          env_value(full_env, "NINFER_DEC_Q8_SHARED") == nullptr,
                      "task-102/R5: C1 still has no token-fast flags");
            }
            const auto near = controller_recipe_apply_auto_safe(
                full, ControllerRecipeAutoSafeTier::Near);
            const std::uint32_t near_ec = c >= 5U ? 12800U : (c >= 3U ? 14000U : 14900U);
            const std::uint32_t near_state = c >= 5U ? c : 1U;
            check(near.expert_cache_mb == near_ec && near.state_image_slots == near_state &&
                      near.prefill_chunk == 4096 && near.allow_big_prefill_chunk &&
                      near.keep_tail_capture == (c <= 4U),
                  "task-102/R5: Auto near ladder (C5..C7 true-C near like C8)");
            const auto low = controller_recipe_apply_auto_safe(
                full, ControllerRecipeAutoSafeTier::Low);
            check(low.expert_cache_mb == 14000U && low.state_image_slots == 1U &&
                      low.prefill_chunk == 4096 && low.allow_big_prefill_chunk,
                  "task-102/R5: Auto low ladder stays EC14000/state1 for every C");
            const auto stable = controller_recipe_profile(ControllerMode::Stable, c);
            check(stable.expert_cache_mb == 14000U && stable.state_image_slots == 1U &&
                      stable.prefill_chunk == 2048U && !stable.allow_big_prefill_chunk &&
                      stable.keep_tail_capture && stable.lane_quantum == 1U &&
                      stable.token_fast == (c >= 2U),
                  "task-102/R5: Stable ladder stays conservative for every C");
            const auto perf = controller_recipe_profile(ControllerMode::Performance, c);
            check(perf.expert_cache_mb == (c >= 5U ? 15300U : 16000U) &&
                      perf.state_image_slots == c && perf.prefill_chunk == 4096 &&
                      perf.allow_big_prefill_chunk && !perf.keep_tail_capture,
                  "task-102/R5: Performance ladder matches Auto memory/chunk, no tail capture");
            const auto perf_loop = controller_recipe_with_loop_capture(perf, true);
            check(perf_loop.keep_tail_capture == (c >= 5U) &&
                      perf_loop.loop_capture_override == (c >= 5U),
                  "task-102/R5: LOOP override keeps the tail for C5..C8 auto/performance");
        }
        const auto stable_loop = controller_recipe_with_loop_capture(
            controller_recipe_profile(ControllerMode::Stable, 6), true);
        check(stable_loop.keep_tail_capture && !stable_loop.loop_capture_override,
              "task-102/R5: Stable is unchanged by the LOOP capture override");
    }

    // auto = the measured 262k recipe: C1 gains incremental pin; C2/C4 get chunk4096+ALLOW_BIG;
    // C4 uses the console-tuned memory split; C8 uses the known-safe state8/EC15300 pair.
    // QSA stream slots are NOT recipe-owned: q4native leaves NINFER_QSA_STREAM_SLOTS unset and
    // the KV/engine auto logic chooses the count (QsaStreamRuntime min(n_blocks,32768), family
    // auto 8192 for C>=4 / 4096 for vision C>=8; task-56 raises only the C8 262k vision true-8
    // auto-safe near scene to the measured 16384 knee through the engine default).
    const auto c1 = controller_recipe_profile(ControllerMode::Auto, 1);
    check(c1.keep_tail_capture && c1.prefill_chunk == 4096 && c1.lane_quantum == 1 &&
              c1.state_image_slots == 1 && c1.qsa_stream_slots == 0 &&
              c1.expert_cache_mb == 16000,
          "auto C1 tuned recipe fields");
    const auto c1_env = controller_recipe_env_defaults(c1);
    check(env_value(c1_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "q4native recipe leaves QSA stream slots to KV/engine auto");
    check_env(c1_env, "NINFER_HL_PIN_INCREMENTAL", "1");
    check_env(c1_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check_env(c1_env, "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1");
    check_env(c1_env, "NINFER_DFLASH2_PACK_GRAPH", "1");
    check_env(c1_env, "NINFER_TIER_PLE", "1");  // docs 206: PLE/QSA sidecars default-on in recipe
    check(env_value(c1_env, "NINFER_PREFILL_LANE_QUANTUM") == nullptr,
          "lane quantum is live-owned, not an env default");
    check(env_value(c1_env, "NINFER_MOE_TOKEN_FAST") == nullptr,
          "C1 has no batch token-fast flags");
    // Unified recipe absorbs the console-tuned preset's extra q4native flags.
    check_env(c1_env, "NINFER_UPLOAD_ARENA_LEASE", "1");
    check_env(c1_env, "NINFER_MTP_RESIDENT_EXPERTS", "2");
    check(env_value(c1_env, "NINFER_AHEAD_BARRIER") == nullptr &&
              env_value(c1_env, "NINFER_SKIP_DRAFT_AHEAD") == nullptr &&
              env_value(c1_env, "NINFER_PUBLISH_FILL_WINDOW") == nullptr,
          "MTP-only console-tuned envs are not emitted for a non-MTP backend");

    const auto c2 = controller_recipe_profile(ControllerMode::Auto, 2);
    check(c2.state_image_slots == 2 && c2.prefill_chunk == 4096 && c2.allow_big_prefill_chunk &&
              c2.lane_quantum == 8 && c2.expert_cache_mb == 16000,
          "auto C2 tuned recipe fields");
    const auto c2_env = controller_recipe_env_defaults(c2);
    check_env(c2_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check_env(c2_env, "NINFER_MOE_TOKEN_FAST", "1");
    check_env(c2_env, "NINFER_Q5_C8", "1");
    check_env(c2_env, "NINFER_DEC_Q8_SHARED", "1");
    check_env(c2_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "2");
    check_env(c2_env, "NINFER_CONTROLLER_ACTIVE_CONCURRENCY", "2");
    check_env(c2_env, "NINFER_HOST_LEG_GRAPH_BATCH", "2");
    check(c2.qsa_stream_slots == 0 && env_value(c2_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "C2 QSA stream slots are auto, not a recipe literal");

    const auto c4 = controller_recipe_profile(ControllerMode::Auto, 4);
    check(c4.qsa_stream_slots == 0 && c4.expert_cache_mb == 16000 &&
              c4.state_image_slots == 4 && c4.prefill_chunk == 4096 && c4.keep_tail_capture,
          "auto C4 measured primary recipe with QSA slots left auto");
    const auto c4_env = controller_recipe_env_defaults(c4);
    check_env(c4_env, "NINFER_EXPERT_CACHE_MB", "16000");
    check(env_value(c4_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "C4 recipe no longer pins NINFER_QSA_STREAM_SLOTS=49152");
    check_env(c4_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "4");
    check_env(c4_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check(env_value(c4_env, "NINFER_QSA_HOST_TIER_WINDOW") == nullptr,
          "auto recipe lets qsa_host_tier_policy own the bounded host-tier window");
    check_env(c4_env, "NINFER_MIN_FREE_AFTER_MIB", "600");
    // MTP backend: the console-tuned MTP-only tuple travels with the q4native recipe.
    auto c4_mtp = c4;
    c4_mtp.mtp_backend = true;
    const auto c4_mtp_env = controller_recipe_env_defaults(c4_mtp);
    check_env(c4_mtp_env, "NINFER_AHEAD_BARRIER", "1");
    check_env(c4_mtp_env, "NINFER_SKIP_DRAFT_AHEAD", "1");
    check_env(c4_mtp_env, "NINFER_PUBLISH_FILL_WINDOW", "1");
    check_env(c4_mtp_env, "NINFER_SPEC_GRAPH", "1");
    check_env(c4_mtp_env, "NINFER_CPU_DOORBELL", "1");
    check_env(c4_mtp_env, "NINFER_CPU_DOORBELL_GRAPH", "1");
    check_env(c4_mtp_env, "NINFER_POOL_ADMIT", "1");
    check_env(c4_mtp_env, "NINFER_POOL_SEAT", "1");
    check_env(c4_mtp_env, "NINFER_POOL_UPLOAD", "1");

    // Unified q4native auto-safe tiers (console-tuned measurements): a 24 GB heavy scene (vision
    // or DFlash2) at ~23 GiB free must take the near tier, not the EC16000/state4 primary.
    ControllerRecipeAutoSafeThresholds thresholds;
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 23000.0, true, thresholds) ==
              ControllerRecipeAutoSafeTier::Near,
          "heavy q4native 23 GiB free is the near tier");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 23000.0, false, thresholds) ==
              ControllerRecipeAutoSafeTier::Full,
          "light q4native 23 GiB free keeps the full geometry");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 24300.0, true, thresholds) ==
              ControllerRecipeAutoSafeTier::Full &&
              controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                               ControllerMode::Auto, 24299.9, true,
                                               thresholds) ==
                  ControllerRecipeAutoSafeTier::Near,
          "heavy full threshold is 24300 MiB");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 23036.0, true, thresholds) ==
              ControllerRecipeAutoSafeTier::Near,
          "task-43 observed default C8 free_gpu_mib=23036 heavy is the near tier");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 22750.0, false, thresholds) ==
              ControllerRecipeAutoSafeTier::Full &&
              controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                               ControllerMode::Auto, 22749.9, false,
                                               thresholds) ==
                  ControllerRecipeAutoSafeTier::Near,
          "light full threshold is 22750 MiB");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, 22000.0, true, thresholds) ==
              ControllerRecipeAutoSafeTier::Near &&
              controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                               ControllerMode::Auto, 21999.9, true,
                                               thresholds) ==
                  ControllerRecipeAutoSafeTier::Low,
          "near floor is 22000 MiB; below it is the low tier");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Stable, 10000.0, true,
                                           thresholds) == ControllerRecipeAutoSafeTier::Full &&
              controller_recipe_auto_safe_tier(ControllerRecipeVariant::Precision,
                                               ControllerMode::Auto, 10000.0, true,
                                               thresholds) ==
                  ControllerRecipeAutoSafeTier::Full,
          "stable and non-q4native keep their own geometry");
    check(controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                           ControllerMode::Auto, -1.0, true, thresholds) ==
              ControllerRecipeAutoSafeTier::Full,
          "a failed VRAM probe does not downgrade");
    const auto c4_near = controller_recipe_apply_auto_safe(
        c4, controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                             ControllerMode::Auto, 23000.0, true, thresholds));
    check(c4_near.auto_safe && c4_near.auto_safe_tier == ControllerRecipeAutoSafeTier::Near &&
              c4_near.expert_cache_mb == 14000 && c4_near.qsa_stream_slots == 0 &&
              c4_near.state_image_slots == 1 && c4_near.prefill_chunk == 4096 &&
              c4_near.allow_big_prefill_chunk && c4_near.keep_tail_capture,
          "C4 near stable-EC tier is EC14000/state1 with QSA auto and keeps chunk4096+ALLOW_BIG");
    const auto c4_near_env = controller_recipe_env_defaults(c4_near);
    check_env(c4_near_env, "NINFER_EXPERT_CACHE_MB", "14000");
    check(env_value(c4_near_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "C4 near no longer pins NINFER_QSA_STREAM_SLOTS=49152");
    check_env(c4_near_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "1");
    check_env(c4_near_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    // task-44: C8 near is the true-8 default. task-43 proved EC14000/state1 is effectively C1
    // (state-slot-major admission grow deferred at ~1.4 GiB free), so the C8 near tier seeds and
    // holds all 8 StateImages and lowers EC to 12800 for WDDM margin. QSA stays auto in the
    // recipe; the engine default resolves this task-56 scene to 16384 slots / 32768 window
    // blocks, and chunk/ALLOW_BIG/keep-tail stay the C8 profile's values.
    const auto c8_near = controller_recipe_apply_auto_safe(
        controller_recipe_profile(ControllerMode::Auto, 8),
        ControllerRecipeAutoSafeTier::Near);
    check(c8_near.auto_safe && c8_near.auto_safe_tier == ControllerRecipeAutoSafeTier::Near &&
              c8_near.variant == ControllerRecipeVariant::Q4Native && c8_near.concurrency == 8 &&
              c8_near.expert_cache_mb == 12800 && c8_near.qsa_stream_slots == 0 &&
              c8_near.state_image_slots == 8 && c8_near.prefill_chunk == 4096 &&
              c8_near.allow_big_prefill_chunk && !c8_near.keep_tail_capture &&
              c8_near.lane_quantum == 8,
          "task-44 C8 near seeds state_images=8 with EC12800, QSA auto, chunk4096/ALLOW_BIG");
    const auto c8_near_env = controller_recipe_env_defaults(c8_near);
    check_env(c8_near_env, "NINFER_EXPERT_CACHE_MB", "12800");
    check_env(c8_near_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "8");
    check_env(c8_near_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check_env(c8_near_env, "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "0");
    check(env_value(c8_near_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "C8 near leaves QSA stream slots auto (task-56 engine default resolves 16384)");
    check(env_value(c8_near_env, "NINFER_QSA_HOST_TIER_WINDOW") == nullptr,
          "C8 near leaves the QSA host-tier window to qsa_host_tier_policy (32768 blocks)");
    const auto c8_low = controller_recipe_apply_auto_safe(
        controller_recipe_profile(ControllerMode::Auto, 8),
        controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                         ControllerMode::Auto, 20000.0, true, thresholds));
    check(c8_low.auto_safe && c8_low.auto_safe_tier == ControllerRecipeAutoSafeTier::Low &&
              c8_low.expert_cache_mb == 14000 && c8_low.qsa_stream_slots == 0 &&
              c8_low.state_image_slots == 1 && c8_low.prefill_chunk == 4096 &&
              c8_low.allow_big_prefill_chunk,
          "C8 low stays the conservative EC14000/state1 tier (below the 22000 near floor)");
    const auto c8_full = controller_recipe_apply_auto_safe(
        controller_recipe_profile(ControllerMode::Auto, 8), ControllerRecipeAutoSafeTier::Full);
    check(!c8_full.auto_safe && c8_full.state_image_slots == 8 &&
              c8_full.expert_cache_mb == 15300,
          "task-44 C8 full profile is unchanged (EC15300/state8)");
    // task-44: the C8 true-8 state reservation clamps the free-headroom pool dial ceiling to the
    // startup/live capacity (EC12800's pool) so an idle sample of ~1554 MiB cannot grow the pool
    // back toward ~13004 after 60 s. C4, C8 low and an operator state-slot override opt out.
    ControllerRecipeStartup c8_reserved{};
    c8_reserved.applied = true;
    c8_reserved.variant = ControllerRecipeVariant::Q4Native;
    c8_reserved.concurrency = 8;
    c8_reserved.state_image_slots = 8;
    check(controller_recipe_c8_true8_pool_growth_capped(c8_reserved, 8),
          "task-44 C8 state8 reservation caps the free-headroom pool growth");
    check(controller_recipe_pool_growth_ceiling_mb(c8_reserved, 8, 15999.0, 12750.25) ==
              12750.25,
          "task-44 C8 state8 pool-dial ceiling is the EC12800 startup capacity (~12750.25 MiB)");
    check(!controller_recipe_c8_true8_pool_growth_capped(c8_reserved, 4) &&
              controller_recipe_pool_growth_ceiling_mb(c8_reserved, 4, 15999.0, 12750.25) ==
                  15999.0,
          "task-44 C8 pool cap opts out without 8 effective state images");
    ControllerRecipeStartup c4_reserved = c8_reserved;
    c4_reserved.concurrency = 4;
    c4_reserved.state_image_slots = 4;
    check(!controller_recipe_c8_true8_pool_growth_capped(c4_reserved, 4) &&
              controller_recipe_pool_growth_ceiling_mb(c4_reserved, 4, 15999.0, 14000.0) ==
                  15999.0,
          "task-44 C4 startup never takes the C8 pool-growth clamp (Auto band unchanged)");
    ControllerRecipeStartup c8_low_reserved = c8_reserved;
    c8_low_reserved.state_image_slots = 1;
    check(!controller_recipe_c8_true8_pool_growth_capped(c8_low_reserved, 1) &&
              controller_recipe_pool_growth_ceiling_mb(c8_low_reserved, 1, 15999.0, 14000.0) ==
                  15999.0,
          "task-44 C8 low (state1) is not pool-growth clamped");
    check(controller_recipe_pool_growth_ceiling_mb(c8_reserved, 8, 12000.0, 12750.25) == 12000.0,
          "task-44 C8 pool cap never exceeds a smaller VMM ceiling");
    const auto c2_near = controller_recipe_apply_auto_safe(
        c2, controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                             ControllerMode::Auto, 23000.0, true, thresholds));
    check(c2_near.expert_cache_mb == 14900 && c2_near.qsa_stream_slots == 0 &&
              c2_near.state_image_slots == 1,
          "C1/C2 near tier is EC14900/state1 with QSA auto");
    const auto c4_low = controller_recipe_apply_auto_safe(
        c4, controller_recipe_auto_safe_tier(ControllerRecipeVariant::Q4Native,
                                             ControllerMode::Auto, 20000.0, true, thresholds));
    check(c4_low.auto_safe && c4_low.auto_safe_tier == ControllerRecipeAutoSafeTier::Low &&
              c4_low.expert_cache_mb == 14000 && c4_low.qsa_stream_slots == 0 &&
              c4_low.state_image_slots == 1 && c4_low.prefill_chunk == 4096 &&
              c4_low.allow_big_prefill_chunk,
          "C4 low tier is EC14000/state1 with QSA auto and keeps chunk4096+ALLOW_BIG");
    const auto c4_low_env = controller_recipe_env_defaults(c4_low);
    check_env(c4_low_env, "NINFER_EXPERT_CACHE_MB", "14000");
    check(env_value(c4_low_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "C4 low no longer pins NINFER_QSA_STREAM_SLOTS=32768");
    check_env(c4_low_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "1");
    check(!controller_recipe_apply_auto_safe(c4, ControllerRecipeAutoSafeTier::Full).auto_safe,
          "full tier leaves the pure profile, auto_safe=false");

    // Artifact variant recognition and the two non-q4native profiles. Precision (K-quant/GGML
    // host-leg) and native e2 (per-expert streamed) must not inherit q4native memory geometry or
    // QSA/host tuning; the recipe owns only scheduling/capture/chunk and the admission cap.
    check(controller_recipe_variant_from_artifact("qwen4_35b_a3b.ninfer") ==
              ControllerRecipeVariant::Precision,
          "precision artifact is recognized");
    check(controller_recipe_variant_from_artifact("qwen4_35b_a3b_q4native.ninfer") ==
              ControllerRecipeVariant::Q4Native,
          "q4native artifact is recognized");
    check(controller_recipe_variant_from_artifact("qwen4_35b_a3b_e2.ninfer") ==
              ControllerRecipeVariant::NativeE2,
          "native e2 artifact is recognized");
    check(controller_recipe_variant_from_artifact("qwen3_8_27b_v3.ninfer") ==
              ControllerRecipeVariant::Unknown,
          "foreign artifact is not a Qwen4-35B variant");

    const auto prec4 =
        controller_recipe_profile_for(ControllerRecipeVariant::Precision,
                                      ControllerMode::Auto, 4);
    check(prec4.supported && prec4.variant == ControllerRecipeVariant::Precision &&
              std::strcmp(prec4.name, "qwen4-precision-262k-c4") == 0 &&
              prec4.prefill_chunk == 4096 && prec4.lane_quantum == 8 &&
              prec4.keep_tail_capture && !prec4.allow_big_prefill_chunk &&
              !prec4.token_fast && prec4.expert_cache_mb == 0 &&
              prec4.qsa_stream_slots == 0 && prec4.state_image_slots == 0,
          "precision C4 auto recipe is variant-specific and leaves memory geometry to family");
    const auto prec4_env = controller_recipe_env_defaults(prec4);
    check_env(prec4_env, "NINFER_CONTROLLER_ACTIVE_CONCURRENCY", "4");
    check_env(prec4_env, "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1");
    for (const char* forbidden : {"NINFER_EXPERT_CACHE_MB", "NINFER_QSA_STREAM_SLOTS",
                                  "NINFER_STATE_IMAGE_DEVICE_SLOTS", "NINFER_QSA_HOST_TIER_WINDOW",
                                  "NINFER_ALLOW_BIG_PREFILL_CHUNK", "NINFER_HOST_FULL_PIN",
                                  "NINFER_EXPERT_HOST_ARENA_MB", "NINFER_TIER_PLE",
                                  "NINFER_MOE_TOKEN_FAST", "NINFER_UPLOAD_ARENA_LEASE",
                                  "NINFER_MTP_RESIDENT_EXPERTS", "NINFER_AHEAD_BARRIER",
                                  "NINFER_SKIP_DRAFT_AHEAD", "NINFER_PUBLISH_FILL_WINDOW",
                                  "NINFER_SPEC_GRAPH"}) {
        check(env_value(prec4_env, forbidden) == nullptr,
              "precision recipe must not emit q4native-specific env");
    }

    const auto prec1_stable =
        controller_recipe_profile_for(ControllerRecipeVariant::Precision,
                                      ControllerMode::Stable, 1);
    check(prec1_stable.supported && prec1_stable.prefill_chunk == 2048 &&
              prec1_stable.lane_quantum == 1 && prec1_stable.keep_tail_capture,
          "precision stable keeps memory-first chunk and scheduling");
    const auto e2_c1 =
        controller_recipe_profile_for(ControllerRecipeVariant::NativeE2,
                                      ControllerMode::Auto, 1);
    check(e2_c1.supported && std::strcmp(e2_c1.name, "qwen4-e2-262k-c1") == 0 &&
              e2_c1.prefill_chunk == 4096 && e2_c1.keep_tail_capture &&
              e2_c1.expert_cache_mb == 0 && e2_c1.qsa_stream_slots == 0 &&
              e2_c1.state_image_slots == 0,
          "native e2 explicit long-context recipe keeps chunk4096 and family streaming defaults");
    const auto e2_stable =
        controller_recipe_profile_for(ControllerRecipeVariant::NativeE2,
                                      ControllerMode::Stable, 4);
    check(e2_stable.supported && e2_stable.prefill_chunk == 4096 &&
              e2_stable.lane_quantum == 1 && e2_stable.keep_tail_capture,
          "native e2 stable retains its measured chunk4096");
    const auto e2_perf =
        controller_recipe_profile_for(ControllerRecipeVariant::NativeE2,
                                      ControllerMode::Performance, 4);
    check(e2_perf.supported && !e2_perf.keep_tail_capture && e2_perf.lane_quantum == 8,
          "native e2 performance follows the shared throughput scheduling/capture contract");
    check_env(controller_recipe_env_defaults(e2_c1),
              "NINFER_CONTROLLER_ACTIVE_CONCURRENCY", "1");

    set_controller_mode_runtime(ControllerMode::Auto);
    controller_recipe_mark_applied(ControllerMode::Auto, 4, 262144, &prec4);
    check(controller_recipe_startup().variant == ControllerRecipeVariant::Precision &&
              controller_recipe_startup().recognized,
          "startup record exposes the applied precision variant");
    check(controller_recipe_prefill_lane_quantum() == 8,
          "precision live quantum follows controller mode");
    set_controller_mode_runtime(ControllerMode::Stable);
    check(controller_recipe_prefill_lane_quantum() == 1,
          "precision stable live quantum is 1");
    set_controller_mode_runtime(ControllerMode::Auto);

    const auto c8 = controller_recipe_profile(ControllerMode::Auto, 8);
    check(c8.state_image_slots == 8 && c8.qsa_stream_slots == 0 &&
              c8.expert_cache_mb == 15300 && c8.prefill_chunk == 4096 &&
              c8.allow_big_prefill_chunk && !c8.keep_tail_capture && c8.lane_quantum == 8,
          "auto C8 uses the measured EC15300/chunk4096 primary and keeps the merge fold");
    const auto c8_env = controller_recipe_env_defaults(c8);
    check_env(c8_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check_env(c8_env, "NINFER_EXPERT_CACHE_MB", "15300");
    check_env(c8_env, "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "0");

    // performance: same measured memory placement as auto, gives up capture reuse for merged
    // prefill throughput, and is otherwise distinguished by the live controller bundle.
    const auto p4 = controller_recipe_profile(ControllerMode::Performance, 4);
    check(p4.supported && p4.qsa_stream_slots == 0 && p4.expert_cache_mb == 16000 &&
              p4.keep_tail_capture == false && p4.lane_quantum == 8 &&
              p4.state_image_slots == 4 && p4.prefill_chunk == 4096,
          "performance C4 keeps the measured memory placement, drops capture keep-tail");
    const auto p2 = controller_recipe_profile(ControllerMode::Performance, 2);
    check(!p2.keep_tail_capture && p2.prefill_chunk == 4096 && p2.lane_quantum == 8,
          "performance C2 keeps throughput scheduling and drops capture keep-tail");
    check_env(controller_recipe_env_defaults(p4), "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "0");
    // Task112: the DFlash2 pack-block graph is a controller-owned default in every mode, not an
    // env-only experiment. Explicit NINFER_DFLASH2_PACK_GRAPH=0 remains the engine debug opt-out.
    for (const ControllerMode mode :
         {ControllerMode::Auto, ControllerMode::Performance, ControllerMode::Stable}) {
        const auto profile = controller_recipe_profile(mode, 4);
        check(profile.dflash2_pack_graph, "DFlash2 pack graph policy is on in auto/perf/stable");
        check_env(controller_recipe_env_defaults(profile), "NINFER_DFLASH2_PACK_GRAPH", "1");
    }
    const auto p8 = controller_recipe_profile(ControllerMode::Performance, 8);
    check(p8.expert_cache_mb == 15300 && p8.prefill_chunk == 4096 &&
              p8.allow_big_prefill_chunk && !p8.keep_tail_capture &&
              p8.state_image_slots == 8 && p8.qsa_stream_slots == 0,
          "performance C8 uses the measured trimmed primary");

    // Loop runtime (adapter + experiment) keeps the capture point on C8 auto/performance only;
    // the pure non-loop C8 profile above remains KEEP_TAIL_CAPTURE=0. Explicit env still wins in
    // the integration path via set_env_default; this pure helper only chooses the default.
    const auto c8_loop = controller_recipe_with_loop_capture(c8, true);
    check(c8_loop.keep_tail_capture && c8_loop.loop_runtime_requested &&
              c8_loop.loop_capture_override,
          "C8 auto loop runtime keeps the prefix capture");
    check_env(controller_recipe_env_defaults(c8_loop), "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1");
    const auto p8_loop = controller_recipe_with_loop_capture(p8, true);
    check(p8_loop.keep_tail_capture && p8_loop.loop_runtime_requested &&
              p8_loop.loop_capture_override,
          "C8 performance loop runtime keeps the prefix capture");
    const auto s8_loop = controller_recipe_with_loop_capture(
        controller_recipe_profile(ControllerMode::Stable, 8), true);
    check(s8_loop.keep_tail_capture && s8_loop.loop_runtime_requested &&
              !s8_loop.loop_capture_override,
          "stable C8 already kept the tail; loop flag adds no extra override");
    const auto c4_loop = controller_recipe_with_loop_capture(c4, true);
    check(c4_loop.keep_tail_capture && c4_loop.loop_runtime_requested &&
              !c4_loop.loop_capture_override,
          "C4 already keeps the tail; loop flag does not alter its geometry");

    // The loop runtime is requested by a loaded adapter alone; there is no experiment env gate.
    set_env_value("NINFER_LOOP_ADAPTER", nullptr);
    check(!controller_recipe_loop_runtime_requested(), "no loop env means no loop override");
    set_env_value("NINFER_LOOP_ADAPTER", "dummy.safetensors");
    check(controller_recipe_loop_runtime_requested(),
          "adapter alone requests the loop runtime (no experiment gate)");
    set_env_value("NINFER_LOOP_ADAPTER", nullptr);
    check(!controller_recipe_loop_runtime_requested(),
          "no adapter is not a loaded loop runtime");

    // stable: memory headroom first, no big chunk, one StateImage, Q=1, no enlarged host window.
    const auto s4 = controller_recipe_profile(ControllerMode::Stable, 4);
    check(s4.supported && s4.qsa_stream_slots == 0 && s4.expert_cache_mb == 14000 &&
              s4.state_image_slots == 1 && s4.prefill_chunk == 2048 &&
              !s4.allow_big_prefill_chunk && s4.lane_quantum == 1 && s4.keep_tail_capture,
          "stable C4 memory-first recipe");
    const auto s4_env = controller_recipe_env_defaults(s4);
    check(env_value(s4_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK") == nullptr,
          "stable does not allow big prefill chunks");
    check(env_value(s4_env, "NINFER_QSA_HOST_TIER_WINDOW") == nullptr,
          "stable lets qsa_host_tier_policy keep the bounded host window");
    check_env(s4_env, "NINFER_HL_PIN_INCREMENTAL", "1");
    check_env(s4_env, "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1");
    check(env_value(s4_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "stable q4native leaves QSA stream slots to KV/engine auto");
    check_env(s4_env, "NINFER_EXPERT_CACHE_MB", "14000");

    // The live scheduler answer follows controller_mode() without touching any env. It is zero
    // without an applied gated startup scene, Q=8 in auto/performance for C>=2 and Q=1 in stable.
    set_controller_mode_runtime(ControllerMode::Auto);
    controller_recipe_mark_applied(ControllerMode::Auto, 4, 262144);
    check(controller_recipe_prefill_lane_quantum() == 8, "auto C4 live quantum is 8");
    set_controller_mode_runtime(ControllerMode::Performance);
    check(controller_recipe_prefill_lane_quantum() == 8, "performance C4 live quantum is 8");
    set_controller_mode_runtime(ControllerMode::Stable);
    check(controller_recipe_prefill_lane_quantum() == 1, "stable C4 live quantum is 1");
    set_controller_mode_runtime(ControllerMode::Auto);
    set_env_value("NINFER_CONTROLLER_RECIPE", "0");
    check(controller_recipe_prefill_lane_quantum() == 0, "live quantum is off without the gate");

    // The startup record describes the profile that was actually applied, including the auto-safe
    // free-memory downgrade; /control/state.recipe reads it back instead of the pure profile.
    auto safe = c4_near;
    safe.auto_safe_heavy = true;
    safe.auto_safe_free_mib = 23000.0f;
    safe.mtp_backend = true;
    controller_recipe_mark_applied(ControllerMode::Auto, 4, 262144, &safe);
    const auto recorded = controller_recipe_startup();
    check(recorded.auto_safe && recorded.prefill_chunk == 4096 &&
              recorded.expert_cache_mb == 14000 && recorded.qsa_stream_slots == 0 &&
              recorded.state_image_slots == 1 && recorded.allow_big_prefill_chunk &&
              recorded.auto_safe_tier == ControllerRecipeAutoSafeTier::Near &&
              recorded.auto_safe_heavy && recorded.auto_safe_free_mib == 23000.0f &&
              recorded.mtp_backend,
          "startup record keeps the auto-safe adjusted values");
    const auto applied = controller_recipe_startup_profile(recorded);
    check(applied.prefill_chunk == 4096 && applied.expert_cache_mb == 14000 &&
              applied.qsa_stream_slots == 0 && applied.state_image_slots == 1 &&
              applied.allow_big_prefill_chunk && applied.auto_safe &&
              applied.auto_safe_tier == ControllerRecipeAutoSafeTier::Near &&
              applied.auto_safe_heavy && applied.auto_safe_free_mib == 23000.0f &&
              applied.mtp_backend,
          "startup profile reflects the auto-safe downgrade");
    const auto applied_env = controller_recipe_env_defaults(applied);
    check_env(applied_env, "NINFER_ALLOW_BIG_PREFILL_CHUNK", "1");
    check_env(applied_env, "NINFER_EXPERT_CACHE_MB", "14000");
    check(env_value(applied_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "startup profile keeps QSA stream slots auto after auto-safe");
    check_env(applied_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "1");
    check_env(applied_env, "NINFER_QSA_INDEX_LEAF_HOST", "0");
    check(env_value(applied_env, "NINFER_QSA_INDEX_COARSE_HOST") == nullptr,
          "task-69 recipe keeps the Device leaf index default and leaves coarse placement alone");
    check_env(applied_env, "NINFER_AHEAD_BARRIER", "1");

    // task-44: the startup record must expose the true-8 C8 near geometry so /control/state.recipe
    // (startup_env_defaults and the reconstructed startup profile) reports state8 / EC12800, not
    // the old state1 / EC14000.
    controller_recipe_mark_applied(ControllerMode::Auto, 8, 262144, &c8_near);
    const auto c8_startup = controller_recipe_startup();
    check(c8_startup.applied && c8_startup.auto_safe && c8_startup.concurrency == 8 &&
              c8_startup.expert_cache_mb == 12800 && c8_startup.state_image_slots == 8 &&
              c8_startup.qsa_stream_slots == 0 &&
              c8_startup.auto_safe_tier == ControllerRecipeAutoSafeTier::Near,
          "task-44 startup record keeps C8 near state_images=8 / EC12800");
    const auto c8_started_profile = controller_recipe_startup_profile(c8_startup);
    check(c8_started_profile.state_image_slots == 8 && c8_started_profile.expert_cache_mb == 12800 &&
              c8_started_profile.qsa_stream_slots == 0 && c8_started_profile.auto_safe &&
              c8_started_profile.auto_safe_tier == ControllerRecipeAutoSafeTier::Near,
          "task-44 startup profile reconstructs C8 near at state8 / EC12800 / QSA auto");
    const auto c8_started_env = controller_recipe_env_defaults(c8_started_profile);
    check_env(c8_started_env, "NINFER_STATE_IMAGE_DEVICE_SLOTS", "8");
    check_env(c8_started_env, "NINFER_EXPERT_CACHE_MB", "12800");
    check_env(c8_started_env, "NINFER_QSA_INDEX_LEAF_HOST", "0");
    check(env_value(c8_started_env, "NINFER_QSA_INDEX_COARSE_HOST") == nullptr,
          "task-69 C8 recipe restores the v1.2.1 device leaf index default");
    check(env_value(c8_started_env, "NINFER_QSA_STREAM_SLOTS") == nullptr,
          "task-44 C8 startup profile keeps QSA stream slots auto");
    check(controller_recipe_c8_qsa_stream_slots_default(
              c8_startup, c8_startup.concurrency, c8_startup.max_context, true, 8) == 16384,
          "task-56 the real C8 near startup record selects the 16384 QSA engine default");

    // The startup record must carry the loop-runtime flag so /control/state reports keep-tail=1
    // and same-mode restart_required stays empty for a C8 loop launch.
    controller_recipe_mark_applied(ControllerMode::Auto, 8, 262144, &c8_loop);
    const auto loop_startup = controller_recipe_startup();
    check(loop_startup.loop_runtime_requested, "startup record keeps loop runtime requested");
    const auto loop_applied = controller_recipe_startup_profile(loop_startup);
    check(loop_applied.keep_tail_capture && loop_applied.loop_capture_override &&
              loop_applied.loop_runtime_requested,
          "startup profile shows C8 loop keep-tail override");
    check_env(controller_recipe_env_defaults(loop_applied),
              "NINFER_PREFILL_KEEP_TAIL_CAPTURE", "1");

    // task-69: only a LOOP startup that actually selects T>=2 gets the mapped-host QSA index
    // default (and the full-KV graph plan it pays for). Auto-discovery writes BYPASS=1 /
    // DEFAULT_PASSES=1, so the stock T=1 path stays on the recipe's Device leaf index; an explicit
    // bypass=0 + default depth>=2, or an explicit adapter without bypass/default=1, is looped.
    {
        set_env_value("NINFER_LOOP_BYPASS", nullptr);
        set_env_value("NINFER_LOOP_PASSES", nullptr);
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", nullptr);
        check(loop_startup_looped_requested(),
              "explicit adapter defaults to T>=2 (no bypass, default depth = passes >= 2)");
        set_env_value("NINFER_LOOP_PASSES", "4");
        check(loop_startup_looped_requested(), "NINFER_LOOP_PASSES=4 is a T>=2 startup");
        set_env_value("NINFER_LOOP_PASSES", "1");
        check(!loop_startup_looped_requested(), "NINFER_LOOP_PASSES=1 is not a looped startup");
        set_env_value("NINFER_LOOP_PASSES", nullptr);
        set_env_value("NINFER_LOOP_BYPASS", "1");
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", "2");
        check(!loop_startup_looped_requested(),
              "NINFER_LOOP_BYPASS=1 keeps stock T=1 even with DEFAULT_PASSES=2");
        set_env_value("NINFER_LOOP_BYPASS", "0");
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", "2");
        check(loop_startup_looped_requested(),
              "BYPASS=0 + DEFAULT_PASSES=2 is an explicit T>=2 startup");
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", "1");
        check(!loop_startup_looped_requested(), "BYPASS=0 + DEFAULT_PASSES=1 stays T=1");
        set_env_value("NINFER_LOOP_BYPASS", nullptr);
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", "1");
        check(!loop_startup_looped_requested(),
              "auto-discovery DEFAULT_PASSES=1 resolves to the stock T=1 schedule");
        set_env_value("NINFER_LOOP_DEFAULT_PASSES", nullptr);
        set_env_value("NINFER_LOOP_BYPASS", nullptr);
    }

    // General framework heat policy (GPU 2027-01-01): the adaptive hot-set swap budget defaults
    // to 8192 for every model/variant/scene; NINFER_HEAT_SWAP_BUDGET still overrides it. The
    // active-batch-slot smooth cap is now opt-in via NINFER_HEAT_SMOOTH_BUDGET=1 (task-107:
    // default bypass after GPU A/B proved the idle round's full budget effective).
    {
        using namespace ninfer::heat_policy;
        set_env_value("NINFER_HEAT_SWAP_BUDGET", nullptr);
        set_env_value("NINFER_HEAT_POLICY", nullptr);
        set_env_value("NINFER_HEAT_SMOOTH_BUDGET", nullptr);
        check(Config{}.configured_swaps == 8192,
              "heat policy: Config::configured_swaps defaults to 8192");
        const Config defaults = config_from_env();
        check(defaults.configured_swaps == 8192,
              "heat policy: unset NINFER_HEAT_SWAP_BUDGET resolves to 8192");
        check(defaults.enabled,
              "heat policy: adaptive hot-set is enabled by default (NINFER_HEAT_POLICY unset)");
        set_env_value("NINFER_HEAT_SWAP_BUDGET", "0");
        check(config_from_env().configured_swaps == 0,
              "heat policy: NINFER_HEAT_SWAP_BUDGET=0 is an explicit zero override");
        set_env_value("NINFER_HEAT_SWAP_BUDGET", "100");
        check(config_from_env().configured_swaps == 100,
              "heat policy: NINFER_HEAT_SWAP_BUDGET=100 overrides the default");
        set_env_value("NINFER_HEAT_SWAP_BUDGET", "8192");
        check(config_from_env().configured_swaps == 8192,
              "heat policy: NINFER_HEAT_SWAP_BUDGET=8192 resolves to 8192");
        for (const char* bad : {"bogus", "-1", "", "12x"}) {
            set_env_value("NINFER_HEAT_SWAP_BUDGET", bad);
            check(config_from_env().configured_swaps == 8192,
                  "heat policy: malformed/negative swap budget falls back to the 8192 default");
        }
        set_env_value("NINFER_HEAT_SWAP_BUDGET", nullptr);
        // task-107: default bypass of the smooth active-batch-slot cap. GPU A/B proved the idle
        // round's full budget effective; only an exact NINFER_HEAT_SMOOTH_BUDGET=1 restores the
        // old formula for A/B/debug, while unset/empty/"0"/invalid all bypass.
        check(!Config{}.smooth_budget,
              "heat policy: Config::smooth_budget defaults to false (bypass)");
        check(!config_from_env().smooth_budget,
              "heat policy: unset NINFER_HEAT_SMOOTH_BUDGET resolves to bypass");
        check(smooth_swap_budget(8192, 8) == 8192 && smooth_swap_budget(8192, 4) == 8192 &&
                  smooth_swap_budget(8192, 16) == 8192 && smooth_swap_budget(8192, 2) == 8192 &&
                  smooth_swap_budget(8192, 1) == 8192,
              "heat policy: default bypass returns configured_swaps for every active batch size");
        check(smooth_swap_budget(192, 8) == 192 && smooth_swap_budget(50, 16) == 50 &&
                  smooth_swap_budget(0, 8) == 0,
              "heat policy: default bypass returns the configured budget directly (zero stays zero)");
        set_env_value("NINFER_HEAT_SMOOTH_BUDGET", "0");
        check(!config_from_env().smooth_budget && smooth_swap_budget(8192, 8) == 8192,
              "heat policy: NINFER_HEAT_SMOOTH_BUDGET=0 bypasses the smooth budget cap");
        for (const char* bad : {"2", "-1", "", "bogus", "0.0", "01", "true"}) {
            set_env_value("NINFER_HEAT_SMOOTH_BUDGET", bad);
            check(!config_from_env().smooth_budget && smooth_swap_budget(8192, 8) == 8192,
                  "heat policy: invalid NINFER_HEAT_SMOOTH_BUDGET falls back to bypass");
        }
        set_env_value("NINFER_HEAT_SMOOTH_BUDGET", "1");
        check(config_from_env().smooth_budget,
              "heat policy: NINFER_HEAT_SMOOTH_BUDGET=1 enables the smooth budget cap");
        check(smooth_swap_budget(8192, 1) == 8192,
              "heat policy: C1 preserves the full 8192 budget");
        check(smooth_swap_budget(8192, 2) == 96 && smooth_swap_budget(8192, 3) == 96,
              "heat policy: C2..C3 keep the 96 cap");
        check(smooth_swap_budget(8192, 4) == 64 && smooth_swap_budget(8192, 15) == 64,
              "heat policy: C4..C15 keep the 64 cap");
        check(smooth_swap_budget(8192, 16) == 32,
              "heat policy: C16+ keeps the 32 cap");
        check(smooth_swap_budget(192, 2) == 96 && smooth_swap_budget(192, 4) == 64 &&
                  smooth_swap_budget(50, 4) == 50 && smooth_swap_budget(0, 1) == 0,
              "heat policy: smooth_swap_budget formula unchanged for smaller configured budgets");
        check(smooth_swap_budget(8192, 8, false) == 8192 &&
                  smooth_swap_budget(8192, 8, true) == 64,
              "heat policy: explicit smooth_budget overload bypasses/keeps the active-slot cap");
        {
            HeatTable empty_heat;
            const std::vector<std::uint32_t> empty_layers;
            const std::vector<std::vector<std::uint32_t>> empty_seats;
            const std::vector<float> no_per_bank;
            std::vector<std::vector<std::uint32_t>> target;
            CooldownTracker cooldown;
            // env is "1" here: both config_from_env() and a default-constructed Config apply the cap.
            const auto on_cfg = config_from_env();
            const auto on_sel = select_swaps(empty_heat, empty_layers, empty_seats, 1,
                                             no_per_bank, 8, on_cfg, cooldown, target);
            check(on_sel.stats.budget == 64,
                  "heat policy: select_swaps reports the 64 smooth budget when env=1");
            const Config raw_cfg;
            const auto raw_sel = select_swaps(empty_heat, empty_layers, empty_seats, 1,
                                              no_per_bank, 8, raw_cfg, cooldown, target);
            check(raw_sel.stats.budget == 64,
                  "heat policy: NINFER_HEAT_SMOOTH_BUDGET=1 applies even with a default Config");
            set_env_value("NINFER_HEAT_SMOOTH_BUDGET", nullptr);
            const auto off_cfg = config_from_env();
            const auto off_sel = select_swaps(empty_heat, empty_layers, empty_seats, 1,
                                              no_per_bank, 8, off_cfg, cooldown, target);
            check(off_sel.stats.budget == 8192,
                  "heat policy: select_swaps reports the full 8192 budget by default");
            const auto raw_off_sel = select_swaps(empty_heat, empty_layers, empty_seats, 1,
                                                  no_per_bank, 8, raw_cfg, cooldown, target);
            check(raw_off_sel.stats.budget == 8192,
                  "heat policy: default Config bypasses the smooth cap when env is unset");
        }
        set_env_value("NINFER_HEAT_SMOOTH_BUDGET", nullptr);
        check(!config_from_env().smooth_budget && smooth_swap_budget(8192, 8) == 8192,
              "heat policy: unset NINFER_HEAT_SMOOTH_BUDGET restores the default bypass");
    }

    if (failures == 0) {
        std::printf("controller recipe: ok\n");
        return 0;
    }
    std::fprintf(stderr, "controller recipe: %d failure(s)\n", failures);
    return 1;
}
