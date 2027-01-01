// Host checks for the controller's free-headroom-driven expert-pool growth policy.
//
// No device, model or worker is needed: the policy band and the SlowPoolDial state machine are
// pure host logic. The WDDM pressure/recovery baseline is represented by the real host state
// machine (runtime/engine/wddm_pressure_recovery.h) so a controller growth can be checked
// against a live recovery without touching a GPU.

#include "core/controller_mode.h"
#include "core/controller_recipe.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/param_bus.h"
#include "runtime/engine/wddm_pressure_recovery.h"
#include "runtime/engine/worker_thread_policy.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace {

using namespace ninfer::models::text_arch::execution;
using ninfer::ControllerMode;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

std::chrono::steady_clock::time_point fake_now{};

std::chrono::steady_clock::time_point fake_clock() { return fake_now; }

void configure(PolicyController& c, ControllerMode mode) {
    c.mode = mode;
    c.clock_now = &fake_clock;
    c.signals.decode_tps = 40.0;
    c.signals.miss_per_layer = 0.5;
    c.signals.upload_us_per_expert = 500.0;
}

// One 32-layer split-path window. q4native calls note_layer() then split_path_window() per layer;
// the latter ticks the bus (cooldown) and runs the slow pool dial on the window boundary.
void window(PolicyController& c) {
    for (int i = 0; i < 32; ++i) {
        c.note_layer();
        c.split_path_window();
    }
}

// The worker-side executor: the target is applied immediately for this host test; device free is
// driven separately through observe_device_pressure() so "applied" and "free sample updated" can
// be separated the way the live governor does.
void attach_pool(double& pool_now, double ceiling) {
    param_bus().attach_applier("expert_pool_mb", pool_now, 1024.0, ceiling,
                               [&pool_now](double value) {
                                   pool_now = value;
                                   return true;
                               });
}

constexpr std::uint64_t kMiB = 1048576ULL;

} // namespace

int main() {
    // task-23's QSA trade is paired with the static-replan pool step; unit tests exercise that
    // opt-in mode explicitly.
    _putenv_s("NINFER_WDDM_STATIC_REPLAN", "1");
    // Legacy expectations below pin the bare-band planner (default reserve 0: trigger 1364,
    // landing at the ~1300 MiB high edge). The opt-in reserve is verified explicitly below.
    _putenv_s("NINFER_POOL_HEADROOM_RESERVE_MIB", "0");

    // ---- task-92: opt-in pool growth reserve + WDDM drop-before-shrink/task-29 early drop ----
    {
        const auto reserved =
            pool_headroom_policy_for(ControllerMode::Auto, 1100.0, 384.0);
        require(reserved.allow_growth && reserved.reserve_mib == 384.0 &&
                    reserved.low_mib == 1200.0 && reserved.high_mib == 1300.0 &&
                    reserved.trigger_mib() == 1748.0,
                "task-92: 384 MiB reserve must raise the auto growth trigger to 1748 MiB "
                "(high 1300 + hysteresis 64 + reserve 384)");
        // Live v1.4.8 startup sample: free 1652.5 MiB grew the pool by 352 MiB through a
        // vision-reclaim static-seat replan. With the reserve it must not grow at all.
        const auto live_startup = plan_pool_headroom_growth(reserved, 1652.5, 12782.0, 15999.0);
        require(!live_startup.grow && live_startup.trigger_mib == 1748.0,
                "task-92: free 1652.5 MiB must not grow past the 384 MiB safety reserve");
        // A step preserves the reserve after landing: free 1900 -> step = 1900-1300-384.
        const auto cushioned = plan_pool_headroom_growth(reserved, 1900.0, 12782.0, 15999.0);
        require(cushioned.grow && cushioned.step_mb == 216.0 &&
                    cushioned.target_mb == 12998.0,
                "task-92: a 1900 MiB sample must leave 1300+384 free after the step");
        const auto at_trigger = plan_pool_headroom_growth(reserved, 1748.0, 12782.0, 15999.0);
        require(at_trigger.grow && at_trigger.step_mb == 64.0 &&
                    at_trigger.target_mb == 12846.0,
                "task-92: at the raised trigger the planner takes exactly the 64 MiB hysteresis");
        const auto capped = plan_pool_headroom_growth(reserved, 1748.0, 12782.0, 12790.0);
        require(!capped.grow, "task-92: reserve planner must respect the pool ceiling");
        // Explicit reserve 0 restores the legacy band.
        require(pool_headroom_policy_for(ControllerMode::Auto, 1100.0, 0.0).trigger_mib() ==
                    1364.0,
                "task-92: reserve 0 must restore the legacy 1364 MiB trigger");

        // WDDM ordering helpers: shrink/QSA pressure waits for the retained-cache drop.
        require(!wddm_shrink_allowed(true),
                "task-92: pool shrink/QSA must wait while the retained-cache drop is pending");
        require(wddm_shrink_allowed(false),
                "task-92: pool shrink/QSA must be allowed after the cache drop completed");
        require(wddm_early_cache_drop_due(999.0, 850.0, 150.0),
                "task-92: free below low+margin must request the early retained-cache drop");
        require(!wddm_early_cache_drop_due(1000.0, 850.0, 150.0),
                "task-92: free at low+margin must not request the early drop");
        require(wddm_early_cache_drop_due(0.0, 850.0, 150.0),
                "task-92: free=0.0 must request the early retained-cache drop");
        require(!wddm_early_cache_drop_due(500.0, 850.0, 0.0),
                "task-92: early drop margin 0 must disable the early trigger");
        require(!wddm_early_cache_drop_due(-1.0, 850.0, 150.0),
                "task-92: a failed (-1) free sample must not trigger the early drop");
    }

    // ---- mode bands and the pure one-step planner ----
    {
        const auto auto_band = pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        require(auto_band.allow_growth && auto_band.low_mib == 1200.0 &&
                    auto_band.high_mib == 1300.0 && auto_band.hysteresis_mib == 64.0 &&
                    auto_band.trigger_mib() == 1364.0,
                "auto headroom band is not the measured [1200, 1300] MiB / 64 MiB hysteresis band");
        const auto perf_band = pool_headroom_policy_for(ControllerMode::Performance, 1100.0);
        require(perf_band.allow_growth && perf_band.low_mib == 1400.0 &&
                    perf_band.high_mib == 1500.0 && perf_band.hysteresis_mib == 32.0 &&
                    perf_band.trigger_mib() == 1532.0 &&
                    perf_band.low_mib > auto_band.high_mib &&
                    perf_band.low_mib > 1100.0 + 16.0,
                "performance band is not the measured-safe [1400, 1500] MiB band above auto");
        require(!pool_headroom_policy_for(ControllerMode::Stable, 1100.0).allow_growth,
                "stable must not allow free-headroom growth");
        require(!pool_headroom_policy_for(ControllerMode::Auto, -1.0).allow_growth &&
                    !pool_headroom_policy_for(ControllerMode::Auto, 0.0).allow_growth,
                "headroom policy armed without a WDDM HIGH mark");
        // A raised HIGH pushes every band above HIGH + 16 MiB; safety wins for both modes.
        const auto raised_auto = pool_headroom_policy_for(ControllerMode::Auto, 1200.0);
        const auto raised_perf = pool_headroom_policy_for(ControllerMode::Performance, 1200.0);
        require(raised_auto.low_mib == 1216.0 && raised_auto.high_mib == 1316.0 &&
                    raised_perf.low_mib == 1400.0 && raised_perf.low_mib > 1200.0 &&
                    raised_perf.high_mib == 1500.0,
                "raised WDDM HIGH let a headroom band violate the pressure safety margin");
        const auto tight_perf = pool_headroom_policy_for(ControllerMode::Performance, 1450.0);
        require(tight_perf.low_mib == 1466.0 && tight_perf.high_mib == 1566.0,
                "a WDDM HIGH inside the performance band was not clamped above HIGH + 16 MiB");

        const auto auto_step = plan_pool_headroom_growth(auto_band, 1641.0, 14000.0, 15999.0);
        require(auto_step.grow && auto_step.step_mb == 341.0 &&
                    auto_step.target_mb == 14341.0,
                "auto planner did not aim the live 1641 MiB free sample at the 1300 MiB band edge");
        require(!plan_pool_headroom_growth(auto_band, 1300.0, 14341.0, 15999.0).grow &&
                    !plan_pool_headroom_growth(auto_band, 1363.0, 14341.0, 15999.0).grow,
                "auto planner grew at/inside the target band or inside the hysteresis margin");
        const auto auto_hyst = plan_pool_headroom_growth(auto_band, 1364.0, 14341.0, 15999.0);
        require(auto_hyst.grow && auto_hyst.step_mb == 64.0 &&
                    auto_hyst.target_mb == 14405.0,
                "auto planner did not take the bounded step once free cleared hysteresis");
        const auto capped = plan_pool_headroom_growth(auto_band, 1641.0, 14000.0, 14159.0);
        require(capped.grow && capped.step_mb == 159.0 && capped.target_mb == 14159.0,
                "auto planner crossed the pool ceiling instead of taking the remaining room");
        require(!plan_pool_headroom_growth(auto_band, 1641.0, 14159.0, 14159.0).grow &&
                    !plan_pool_headroom_growth(auto_band, 1641.0, 14000.0, 14020.0).grow,
                "auto planner grew at the pool ceiling or for a sub-minimum residual step");

        const auto perf_step = plan_pool_headroom_growth(perf_band, 1612.0, 14000.0, 15999.0);
        require(perf_step.grow && perf_step.step_mb == 112.0 &&
                    perf_step.target_mb == 14112.0 &&
                    perf_step.step_mb < auto_step.step_mb,
                "performance did not take the small safe 112 MiB step from the 1612 MiB free sample");
        require(!plan_pool_headroom_growth(perf_band, 1500.0, 14112.0, 15999.0).grow &&
                    !plan_pool_headroom_growth(perf_band, 1531.0, 14112.0, 15999.0).grow,
                "performance planner grew inside its band or hysteresis margin");
        const auto perf_ready = plan_pool_headroom_growth(perf_band, 1532.0, 14112.0, 15999.0);
        require(perf_ready.grow && perf_ready.step_mb == 32.0 &&
                    perf_ready.target_mb == 14144.0,
                "performance did not take the bounded step once free cleared its hysteresis");
        require(!plan_pool_headroom_growth(pool_headroom_policy_for(ControllerMode::Stable, 1100.0),
                                           5000.0, 8192.0, 15999.0)
                     .grow,
                "stable planner allowed a headroom step");
    }

    // ---- auto: adaptive 341 MiB step (QSA16K/EC14000 baseline), score-independent landing ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.observe_device_pressure(false, 1641.0, 1100.0);

        window(c); // observation epoch starts; no step before one full period
        require(!c.pool_dial.in_flight && pool == 14000.0,
                "auto stepped before its observation period ran out");
        fake_now += std::chrono::seconds{61};
        window(c);
        require(c.pool_dial.in_flight && c.pool_dial.up_by_headroom && pool == 14341.0 &&
                    c.pool_dial.headroom_step_mb == 341.0,
                "auto did not grow EC by the adaptive 341 MiB headroom step (14000 -> 14341)");

        // The score collapses after the step. A score revert here would oscillate EC between the
        // band and the mode's ceiling; the landing is judged by the worker's apply confirmation.
        c.signals.decode_tps = 20.0;
        fake_now += std::chrono::seconds{61};
        window(c);
        require(c.pool_dial.in_flight && pool == 14341.0 &&
                    c.pool_dial.blocked_unconfirmed > 0,
                "auto accepted or stacked a headroom step before the worker confirmed apply");
        c.observe_device_pressure(false, 1300.0, 1100.0);
        c.note_pool_resize_applied(14000.0, 14341.0);
        window(c);
        require(!c.pool_dial.in_flight && pool == 14341.0 &&
                    c.pool_dial.headroom_steps == 1 && c.pool_dial.up_paid,
                "auto reverted a landed headroom step on the score drop");

        for (int i = 0; i < 6; ++i) {
            fake_now += std::chrono::seconds{61};
            c.observe_device_pressure(false, 1200.0 + (i % 3) * 20.0, 1100.0);
            window(c);
            require(pool == 14341.0 && !c.pool_dial.in_flight,
                    "auto pool moved after the steady band was reached");
        }
        require(c.pool_dial.headroom_steps == 1, "auto headroom count changed while settled");

        c.observe_device_pressure(false, 1363.0, 1100.0);
        window(c);
        require(pool == 14341.0 && !c.pool_dial.in_flight,
                "auto grew inside the hysteresis band");
        c.observe_device_pressure(false, 1364.0, 1100.0);
        window(c);
        require(c.pool_dial.in_flight && c.pool_dial.up_by_headroom && pool == 14405.0,
                "auto did not take the small hysteresis step once free cleared the trigger");
        c.observe_device_pressure(false, 1300.0, 1100.0);
        c.note_pool_resize_applied(14341.0, 14405.0);
        fake_now += std::chrono::seconds{61};
        window(c);
        require(!c.pool_dial.in_flight && pool == 14405.0 && c.pool_dial.headroom_steps == 2,
                "auto second headroom step did not settle back in the band");
        for (int i = 0; i < 3; ++i) {
            fake_now += std::chrono::seconds{61};
            window(c);
        }
        require(pool == 14405.0 && c.pool_dial.headroom_steps == 2,
                "auto converged pool kept growing");
    }

    // ---- performance: measured-safe [1400, 1500] band → only a small 112 MiB EC step ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController p;
        configure(p, ControllerMode::Performance);
        p.observe_device_pressure(false, 1612.0, 1100.0);
        window(p);
        fake_now += std::chrono::seconds{31}; // Performance period is 30 s
        window(p);
        require(p.pool_dial.in_flight && p.pool_dial.up_by_headroom && pool == 14112.0,
                "performance did not grow the small safe 112 MiB EC from the 1612 free sample");
        p.observe_device_pressure(false, 1500.0, 1100.0);
        p.note_pool_resize_applied(14000.0, 14112.0);
        fake_now += std::chrono::seconds{31};
        window(p);
        require(!p.pool_dial.in_flight && pool == 14112.0 && p.pool_dial.headroom_steps == 1,
                "performance did not settle in its safe band");
        p.observe_device_pressure(false, 1532.0, 1100.0);
        window(p);
        require(p.pool_dial.in_flight && p.pool_dial.up_by_headroom && pool == 14144.0,
                "performance did not take the bounded step once free cleared its hysteresis");
        p.observe_device_pressure(false, 1500.0, 1100.0);
        p.note_pool_resize_applied(14112.0, 14144.0);
        fake_now += std::chrono::seconds{31};
        window(p);
        require(!p.pool_dial.in_flight && pool == 14144.0 &&
                    p.pool_dial.headroom_steps == 2,
                "performance second safe-band step did not settle");

        // Sanity: 1200 MiB free is below Auto's hysteresis trigger.
        double auto_pool = 14000.0;
        attach_pool(auto_pool, 15999.0);
        PolicyController a;
        configure(a, ControllerMode::Auto);
        a.observe_device_pressure(false, 1200.0, 1100.0);
        window(a);
        fake_now += std::chrono::seconds{61};
        window(a);
        require(!a.pool_dial.in_flight && auto_pool == 14000.0,
                "auto grew at 1200 MiB free, below its own hysteresis trigger");
    }

    // ---- stable: no EC growth even with loud host-alias evidence ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController s;
        configure(s, ControllerMode::Stable);
        s.observe_device_pressure(false, 5000.0, 1100.0);
        s.observe_host_alias(4, 20);
        s.observe_host_alias(5, 20);
        window(s);
        fake_now += std::chrono::seconds{61};
        window(s);
        fake_now += std::chrono::seconds{61};
        window(s);
        require(pool == 14000.0 && !s.pool_dial.in_flight && s.pool_dial.headroom_steps == 0,
                "stable moved EC");
    }

    // ---- pressure blocks, and WDDM recovery baseline survives a controller growth ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.observe_device_pressure(false, 1641.0, 1100.0);
        window(c);
        fake_now += std::chrono::seconds{61};
        window(c);
        require(c.pool_dial.in_flight && pool == 14341.0, "pressure setup did not grow");
        c.observe_device_pressure(false, 1300.0, 1100.0);
        c.note_pool_resize_applied(14000.0, 14341.0);
        fake_now += std::chrono::seconds{61};
        window(c);
        require(!c.pool_dial.in_flight && pool == 14341.0 &&
                    c.pool_dial.headroom_steps == 1,
                "pressure setup did not accept the first headroom step");

        ninfer::runtime::WddmPressureRecovery recovery;
        ninfer::runtime::WddmPressureSnapshot baseline;
        baseline.pool_bytes = 14341ULL * kMiB;
        baseline.qsa_enabled = true;
        baseline.qsa_slots = 16384;
        baseline.qsa_window_blocks = 32768;
        baseline.static_seats = true;
        require(recovery.on_pressure_enter(baseline),
                "pressure entry did not save the WDDM baseline");
        ninfer::runtime::WddmPressureSnapshot shrunk = baseline;
        shrunk.pool_bytes = 14200ULL * kMiB;
        shrunk.qsa_slots = 8192;
        shrunk.qsa_window_blocks = 16384;

        c.observe_device_pressure(true, 5000.0, 1100.0);
        fake_now += std::chrono::seconds{61};
        window(c);
        require(pool == 14341.0 && !c.pool_dial.in_flight &&
                    c.pool_dial.blocked_pressure > 0,
                "device pressure did not block free-headroom growth");

        c.note_pool_pressure_shrink(14341.0, 14200.0);
        param_bus().note_value("expert_pool_mb", 14200.0);
        pool = 14200.0;
        require(recovery.on_pressure_release(), "pressure release did not start recovery");
        require(recovery.recovery_pending(), "recovery is not pending after release");
        const auto restore = recovery.plan_restore(shrunk);
        require(restore.restore_pool && restore.pool_bytes == baseline.pool_bytes &&
                    restore.restore_qsa && restore.qsa_slots == baseline.qsa_slots &&
                    restore.qsa_window_blocks == baseline.qsa_window_blocks,
                "recovery plan does not match the saved pre-pressure baseline");

        // EngineCore keeps passing pressure_owner=true while recovery is pending. The controller
        // must not grow against the baseline during that window.
        c.observe_device_pressure(true, 5000.0, 1100.0);
        fake_now += std::chrono::seconds{61};
        window(c);
        fake_now += std::chrono::seconds{61};
        window(c);
        require(pool == 14200.0 && !c.pool_dial.in_flight,
                "controller grew while WDDM recovery was still pending");
        require(recovery.baseline().pool_bytes == baseline.pool_bytes &&
                    recovery.baseline().qsa_slots == baseline.qsa_slots &&
                    recovery.baseline().qsa_window_blocks == baseline.qsa_window_blocks,
                "headroom growth overwrote the WDDM recovery baseline");

        // Simulate the engine's idle restore of the baseline geometry, then finish recovery.
        param_bus().note_value("expert_pool_mb", 14341.0);
        pool = 14341.0;
        require(recovery.plan_restore(baseline).empty(),
                "restored geometry still plans a recovery action");
        require(recovery.finish_restore(baseline), "restored recovery did not finish");
        require(!recovery.has_baseline() && !recovery.recovery_pending(),
                "finished recovery kept a baseline or pending state");
        require(pool == 14341.0, "restored pool does not match the saved baseline");

        // A shrink resets the observation epoch. The first window after recovery only starts a
        // fresh epoch; the next one uses the restored capacity and its new free sample.
        c.observe_device_pressure(false, 1641.0, 1100.0);
        window(c);
        require(!c.pool_dial.in_flight && pool == 14341.0,
                "controller grew in the first window after recovery (epoch not reset)");
        fake_now += std::chrono::seconds{61};
        window(c);
        require(c.pool_dial.in_flight && c.pool_dial.up_by_headroom && pool == 14682.0,
                "controller did not resume headroom growth from the restored capacity");
    }

    // ---- non-pressure alias evidence cannot buy EC: only free headroom grows the pool ----
    {
        fake_now = {};
        double pool = 8192.0;
        attach_pool(pool, 11392.0);
        PolicyController c;
        configure(c, ControllerMode::Performance);
        c.observe_device_pressure(false, 1100.0, 1100.0);
        c.observe_host_alias(4, 20);
        c.observe_host_alias(5, 20);
        window(c);
        fake_now += std::chrono::seconds{31};
        window(c);
        require(pool == 8192.0 && !c.pool_dial.in_flight && c.pool_dial.headroom_steps == 0,
                "performance grew EC from alias evidence below the free-headroom trigger");
        require(c.pool_dial.blocked_headroom > 0,
                "the headroom gate was not the blocker on the high-alias window");
        c.observe_device_pressure(false, 1580.0, 1100.0);
        window(c);
        require(c.pool_dial.in_flight && c.pool_dial.up_by_headroom && pool == 8272.0,
                "free headroom did not grow EC by the adaptive 80 MiB Performance step");
    }

    // ---- graph-captured decode: worker-side headroom step with no FFN tick and no decode_tps ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.signals.decode_tps = -1.0; // graph decode never updates the score/tps
        c.signals.miss_per_layer = 0.0;
        c.signals.upload_us_per_expert = 0.0;
        c.signals.in_prefill = true; // even a stale prefill flag must not block the worker path
        c.observe_device_pressure(false, 1641.0, 1100.0);

        // No note_layer(), no split_path_window(), no bus.tick(), no decode_tps: the worker loop
        // calls only the headroom entry.
        c.slow_pool_headroom_step(); // first worker pass starts the observation epoch
        require(!c.pool_dial.in_flight && pool == 14000.0,
                "graph worker stepped before its observation window");
        for (int i = 0; i < 60; ++i) { c.slow_pool_headroom_step(); }
        require(!c.pool_dial.in_flight && pool == 14000.0,
                "graph worker stepped inside the 60s window");
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(c.pool_dial.in_flight && c.pool_dial.up_by_headroom && pool == 14341.0 &&
                    c.pool_dial.headroom_step_mb == 341.0,
                "graph worker did not grow EC by the adaptive 341 MiB Auto headroom step");

        c.observe_device_pressure(false, 1300.0, 1100.0);
        c.note_pool_resize_applied(14000.0, 14341.0);
        c.slow_pool_headroom_step();
        require(c.pool_dial.in_flight && pool == 14341.0,
                "graph worker accepted a step inside its wall-clock window");
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(!c.pool_dial.in_flight && pool == 14341.0 && c.pool_dial.headroom_steps == 1,
                "graph worker did not accept the applied step after its wall-clock window");

        // A later window must still work although no host FFN layer tick ever advanced the bus
        // cooldown (the headroom dial's own wall-clock period is the cooldown).
        c.observe_device_pressure(false, 1641.0, 1100.0);
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(c.pool_dial.in_flight && pool == 14682.0,
                "graph worker could not grow again without layer ticks (bus cooldown stuck)");
        c.observe_device_pressure(false, 1300.0, 1100.0);
        c.note_pool_resize_applied(14341.0, 14682.0);
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(!c.pool_dial.in_flight && pool == 14682.0 && c.pool_dial.headroom_steps == 2,
                "graph worker second window did not settle");

        c.mode = ControllerMode::Stable;
        c.signals.in_prefill = false;
        c.observe_device_pressure(false, 5000.0, 1100.0);
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(pool == 14682.0 && !c.pool_dial.in_flight,
                "stable graph worker grew EC");
    }

    // ---- graph-captured Performance: same worker entry, safe [1400,1500] band ----
    {
        fake_now = {};
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        PolicyController p;
        configure(p, ControllerMode::Performance);
        p.signals.decode_tps = -1.0;
        p.signals.in_prefill = true;
        p.observe_device_pressure(false, 1612.0, 1100.0);
        p.slow_pool_headroom_step();
        fake_now += std::chrono::seconds{31}; // Performance worker window is 30 s
        p.slow_pool_headroom_step();
        require(p.pool_dial.in_flight && p.pool_dial.up_by_headroom && pool == 14112.0 &&
                    p.pool_dial.headroom_step_mb == 112.0,
                "graph Performance worker did not grow the small safe 112 MiB step");
        p.observe_device_pressure(false, 1500.0, 1100.0);
        p.note_pool_resize_applied(14000.0, 14112.0);
        fake_now += std::chrono::seconds{31};
        p.slow_pool_headroom_step();
        require(!p.pool_dial.in_flight && pool == 14112.0 && p.pool_dial.headroom_steps == 1,
                "graph Performance worker did not settle after the applied step");
    }

    // ---- task-44: C8 true-8 state reservation holds EC12800 against Auto idle regrowth ----
    // task-43 measured the C8 burst trough at 812.9 MiB with EC13000/state8; EC12800 is expected
    // to leave ~1013. The C8 near default seeds all 8 StateImages. The Auto headroom band
    // [1200,1300] would take an idle sample of ~1554 and grow the pool ~254 MiB back toward
    // 13004 after its 60 s window, restoring the old trough - so the C8 reservation clamps the
    // dial's ceiling to the startup/live pool capacity. C4 and the Auto band stay untouched.
    {
        ninfer::ControllerRecipeStartup c8{};
        c8.applied = true;
        c8.variant = ninfer::ControllerRecipeVariant::Q4Native;
        c8.concurrency = 8;
        c8.state_image_slots = 8;
        constexpr double kC8Pool = 12750.25; // EC12800 named pool (task-43 EC13000 pool 12950.25 - 200)
        const auto auto_band = pool_headroom_policy_for(ControllerMode::Auto, 1100.0);
        // Control: without the reservation clamp the full VMM ceiling WOULD take the 254 MiB step.
        const auto would_grow = plan_pool_headroom_growth(auto_band, 1554.0, kC8Pool, 15999.0);
        require(would_grow.grow && would_grow.step_mb == 254.0 &&
                    would_grow.target_mb == 13004.0,
                "task-44 control: idle 1554 against the full VMM ceiling should plan the 254 MiB grow");
        const double c8_ceiling = ninfer::controller_recipe_pool_growth_ceiling_mb(
            c8, 8, 15999.0, kC8Pool);
        require(c8_ceiling == kC8Pool,
                "task-44 C8 true-8 did not clamp the pool-dial ceiling to the startup EC12800 pool");
        require(!plan_pool_headroom_growth(auto_band, 1554.0, kC8Pool, c8_ceiling).grow,
                "task-44 C8 true-8 ceiling still allowed a headroom growth step");

        // Host FFN/split-path window: >60 s at idle free 1554, the pool must remain at EC12800.
        fake_now = {};
        double pool = kC8Pool;
        attach_pool(pool, c8_ceiling);
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.observe_device_pressure(false, 1554.0, 1100.0);
        window(c); // starts the observation epoch
        for (int i = 0; i < 4; ++i) {
            fake_now += std::chrono::seconds{61};
            window(c);
            require(pool == kC8Pool && !c.pool_dial.in_flight &&
                        c.pool_dial.headroom_steps == 0,
                    "task-44 C8 true-8 pool changed while idle for >60 s at free 1554");
        }
        require(c.pool_dial.blocked_ceiling > 0,
                "task-44 C8 true-8 idle growth was not blocked by the pool ceiling");

        // Whole-step graph decode drives slow_pool_headroom_step() on the worker loop instead.
        fake_now = {};
        double worker_pool = kC8Pool;
        attach_pool(worker_pool, c8_ceiling);
        PolicyController w;
        configure(w, ControllerMode::Auto);
        w.signals.decode_tps = -1.0; // graph decode never updates the score/tps
        w.signals.in_prefill = true; // even a stale prefill flag must not let it grow
        w.observe_device_pressure(false, 1554.0, 1100.0);
        w.slow_pool_headroom_step(); // starts the observation epoch
        for (int i = 0; i < 5; ++i) {
            fake_now += std::chrono::seconds{61};
            w.slow_pool_headroom_step();
            require(worker_pool == kC8Pool && !w.pool_dial.in_flight &&
                        w.pool_dial.headroom_steps == 0,
                    "task-44 C8 true-8 worker headroom dial grew after >60 s at free 1554");
        }

        // C4 Auto band/ceiling unchanged: the helper returns the full VMM ceiling and the same
        // free sample still grows as before.
        auto c4 = c8;
        c4.concurrency = 4;
        c4.state_image_slots = 4;
        require(ninfer::controller_recipe_pool_growth_ceiling_mb(c4, 4, 15999.0, 14000.0) ==
                    15999.0,
                "task-44 changed the C4 Auto pool growth ceiling");
        require(plan_pool_headroom_growth(auto_band, 1554.0, 14000.0, 15999.0).grow,
                "task-44 changed C4 Auto free-headroom growth");
        // An operator state-slot override below 8 opts out; C8 low (state1) is not clamped.
        require(ninfer::controller_recipe_pool_growth_ceiling_mb(c8, 4, 15999.0, kC8Pool) ==
                    15999.0,
                "task-44 C8 clamp did not opt out for an operator state-slot override");
        auto c8_low = c8;
        c8_low.state_image_slots = 1;
        require(ninfer::controller_recipe_pool_growth_ceiling_mb(c8_low, 1, 15999.0, 14000.0) ==
                    15999.0,
                "task-44 C8 low (state1) was clamped");
    }

    // task-90: worker-thread park policy. park_expert_pool_resize/park_kv_resize_pages take
    // queue_mutex_ as a handshake with a *sleeping* worker; on the worker itself (the slow dial
    // runs there inside model execution and inside an idle-resize recapture that already owns
    // queue_mutex_) that re-lock throws EDEADLK (task-89 recapture failure). The thread-local
    // guard makes the handshake skip exactly on the worker thread; external threads keep it.
    {
        using ninfer::runtime::ScopedEngineWorkerThread;
        using ninfer::runtime::park_resize_needs_queue_mutex;
        require(park_resize_needs_queue_mutex(),
                "task-90 external thread must keep the queue lock+notify handshake");
        std::mutex queue;
        bool skipped_inside_worker = false;
        {
            std::lock_guard<std::mutex> outer(queue); // simulate an idle-resize holding queue_mutex_
            ScopedEngineWorkerThread worker_thread;
            require(!park_resize_needs_queue_mutex(),
                    "task-90 worker thread must skip the queue lock handshake");
            if (park_resize_needs_queue_mutex()) { std::lock_guard<std::mutex> inner(queue); }
            skipped_inside_worker = !park_resize_needs_queue_mutex();
        }
        require(skipped_inside_worker && park_resize_needs_queue_mutex(),
                "task-90 worker recapture path must not re-lock queue_mutex_; external restored");
        bool other_thread_skips = false;
        std::thread t([&] {
            std::lock_guard<std::mutex> outer(queue);
            ScopedEngineWorkerThread guard;
            if (!park_resize_needs_queue_mutex()) { skipped_inside_worker = true; }
            other_thread_skips = !park_resize_needs_queue_mutex();
        });
        t.join();
        require(other_thread_skips && park_resize_needs_queue_mutex(),
                "task-90 worker flag is thread_local and does not leak to other threads");
    }

    // task-91: the task-90 4 GiB host-physical reserve gate was removed (normal host
    // arena/pinned usage leaves ~1.8-2.1 GiB available and it deferred every recapture). Host
    // availability is diagnostic only now; the real task-89 bad-allocation fix is the
    // StateImage capture-slot gate below. Full device set with no droppable host-backed
    // checkpoint replica cannot reserve; a droppable replica or a free slot can.
    require(!state_image_recapture_can_reserve(4, 4, 0),
            "task-91 capture-slot gate: occupied==capacity with no droppable replica refuses");
    require(state_image_recapture_can_reserve(4, 4, 1) &&
                state_image_recapture_can_reserve(3, 4, 0),
            "task-91 capture-slot gate: a droppable replica or a free slot allows recapture");

    // task-90: recapture RAII suspends both slow dials. The eager warm/capture dry run must not
    // start a dial epoch, print a verdict, advance the ledger or park an EC/KV target; the
    // previous flag is restored on scope exit (nested guards preserve it) and the dials work again.
    {
        using ninfer::models::text_arch::execution::ScopedPolicyDialsSuspend;
        double pool = 14000.0;
        attach_pool(pool, 15999.0);
        double kv = 2048.0;
        param_bus().attach_applier("kv_pages", kv, 512.0, 4096.0,
                                   [&kv](double value) {
                                       kv = static_cast<double>(value);
                                       return true;
                                   });
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.signals.in_prefill = false;
        c.observe_device_pressure(false, 1663.8, 1100.0);
        fake_now = {};
        {
            ScopedPolicyDialsSuspend suspend(c);
            require(c.dials_are_suspended(), "task-90 recapture RAII suspends the policy dials");
            {
                ScopedPolicyDialsSuspend nested(c);
                require(c.dials_are_suspended(),
                        "task-90 nested recapture suspension stays active");
            }
            require(c.dials_are_suspended(),
                    "task-90 nested guard restores the previous (still suspended) value");
            window(c); // slow_pool_step returns before the epoch starts
            fake_now += std::chrono::seconds{61};
            window(c);
            c.slow_kv_step();
            require(pool == 14000.0 && kv == 2048.0 && !c.pool_dial.started &&
                        !c.pool_dial.in_flight && c.pool_dial.headroom_steps == 0 &&
                        !c.kv_dial.started && c.kv_dial.steps == 0,
                    "task-90 suspended slow_pool_step/slow_kv_step do not ledger or park");
        }
        require(!c.dials_are_suspended(),
                "task-90 recapture RAII restores the dials when the scope exits");
        fake_now = {};
        window(c); // dial epoch starts with the dials restored
        fake_now += std::chrono::seconds{61};
        window(c);
        require(pool > 14000.0 && c.pool_dial.in_flight && c.pool_dial.headroom_steps == 0,
                "task-90 dials work again after the recapture scope exits");
    }

    // task-90: state-profile EC headroom hold is enforced in pool_headroom_policy(), so BOTH the
    // host-split slow_pool_step (model execution) and the worker-loop slow_pool_headroom_step see
    // allow_growth=false; it never shrinks EC and does not fall through to the legacy miss-cost
    // direction. Releasing the hold restores the normal band and growth.
    {
        double pool = 13693.5;
        attach_pool(pool, 15999.0);
        PolicyController c;
        configure(c, ControllerMode::Auto);
        c.signals.in_prefill = false;
        c.observe_device_pressure(false, 1663.8, 1100.0);
        c.set_pool_headroom_hold(true);
        require(c.pool_headroom_is_held() && !c.pool_headroom_policy().allow_growth,
                "task-90 hold disables headroom growth at the policy choke point");
        fake_now = {};
        window(c); // would start the epoch without the hold
        fake_now += std::chrono::seconds{61};
        window(c);
        require(pool == 13693.5 && !c.pool_dial.started && !c.pool_dial.in_flight &&
                    c.pool_dial.headroom_steps == 0,
                "task-90 hold blocks the host-split slow_pool_step from parking EC growth");
        c.slow_pool_headroom_step();
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(pool == 13693.5 && !c.pool_dial.in_flight,
                "task-90 hold blocks the worker-loop headroom step");
        c.set_pool_headroom_hold(false);
        require(c.pool_headroom_policy().allow_growth,
                "task-90 hold release restores allow_growth at the choke point");
        c.slow_pool_headroom_step(); // starts the observation epoch
        fake_now += std::chrono::seconds{61};
        c.slow_pool_headroom_step();
        require(pool > 13693.5 && c.pool_dial.in_flight,
                "task-90 EC growth resumes normally after the hold is released");
    }

    // task-90: optional small-state profile floor raises the Auto band [1200..1300] to
    // [1400..1500] (trigger 1564); 0 restores the original band; Performance is already 1400/1500
    // and Stable never grows. The floor never shrinks EC and is not applied while dials are
    // suspended.
    {
        PolicyController f;
        configure(f, ControllerMode::Auto);
        f.observe_device_pressure(false, 1100.0, 1100.0);
        auto band = f.pool_headroom_policy();
        require(band.low_mib == 1200.0 && band.high_mib == 1300.0 &&
                    band.trigger_mib() == 1364.0,
                "task-90 base Auto band is unchanged before the floor");
        f.set_pool_headroom_floor_mib(1400.0);
        band = f.pool_headroom_policy();
        require(band.allow_growth && band.low_mib == 1400.0 && band.high_mib == 1500.0 &&
                    band.trigger_mib() == 1564.0,
                "task-90 floor 1400 raises the Auto band to [1400..1500] keeping its width");
        require(!plan_pool_headroom_growth(band, 1500.0, 13693.5, 15999.0).grow &&
                    !plan_pool_headroom_growth(band, 1563.0, 13693.5, 15999.0).grow,
                "task-90 floor refuses growth at/below the raised trigger");
        const auto floor_step = plan_pool_headroom_growth(band, 1663.8, 13693.5, 15999.0);
        require(floor_step.grow && floor_step.step_mb == 163.0 &&
                    floor_step.target_mb == 13856.0,
                "task-90 floor lands growth at the raised high edge (1663.8 -> step 163)");
        f.set_pool_headroom_floor_mib(0.0);
        band = f.pool_headroom_policy();
        require(band.low_mib == 1200.0 && band.high_mib == 1300.0 &&
                    band.trigger_mib() == 1364.0,
                "task-90 floor 0 restores the original Auto band");
        PolicyController st;
        configure(st, ControllerMode::Stable);
        st.observe_device_pressure(false, 1100.0, 1100.0);
        st.set_pool_headroom_floor_mib(1400.0);
        require(!st.pool_headroom_policy().allow_growth,
                "task-90 floor never enables EC growth in Stable");
        PolicyController pf;
        configure(pf, ControllerMode::Performance);
        pf.observe_device_pressure(false, 1100.0, 1100.0);
        pf.set_pool_headroom_floor_mib(1400.0);
        const auto pband = pf.pool_headroom_policy();
        require(pband.low_mib == 1400.0 && pband.high_mib == 1500.0,
                "task-90 Performance band is already [1400..1500]; floor leaves it unchanged");
        PolicyController susp;
        configure(susp, ControllerMode::Auto);
        susp.observe_device_pressure(false, 1100.0, 1100.0);
        susp.set_pool_headroom_floor_mib(1400.0);
        const ninfer::models::text_arch::execution::ScopedPolicyDialsSuspend guard(susp);
        require(!susp.pool_headroom_policy().allow_growth,
                "task-90 suspended dials report no growth even with a floor");
    }

    // task-90: post-resize free refresh. The task-89 default arm grew EC from a stale pre-QSA
    // sample (1663.8) after the QSA growth had already left 1324.8; publishing the fresh sample
    // via note_resize_device_free_mib blocks both the worker-loop and host-split slow dials.
    {
        double stale_pool = 13693.5;
        attach_pool(stale_pool, 15999.0);
        PolicyController stale;
        configure(stale, ControllerMode::Auto);
        stale.observe_device_pressure(false, 1663.8, 1100.0);
        fake_now = {};
        stale.slow_pool_headroom_step(); // starts the observation epoch
        fake_now += std::chrono::seconds{61};
        stale.slow_pool_headroom_step();
        require(stale_pool > 13693.5 && stale.pool_dial.in_flight,
                "task-90 control: stale pre-resize free sample still over-grows EC");
        double fresh_pool = 13693.5;
        attach_pool(fresh_pool, 15999.0);
        PolicyController fresh;
        configure(fresh, ControllerMode::Auto);
        fresh.observe_device_pressure(false, 1663.8, 1100.0);
        fake_now = {};
        fresh.slow_pool_headroom_step();
        fresh.note_resize_device_free_mib(1324.8); // post-QSA-growth sample
        fake_now += std::chrono::seconds{61};
        fresh.slow_pool_headroom_step();
        require(fresh_pool == 13693.5 && !fresh.pool_dial.in_flight &&
                    fresh.pool_dial.headroom_steps == 0,
                "task-90 fresh post-resize free blocks the worker-loop over-growth");
        double host_pool = 13693.5;
        attach_pool(host_pool, 15999.0);
        PolicyController host;
        configure(host, ControllerMode::Auto);
        host.signals.in_prefill = false;
        host.observe_device_pressure(false, 1663.8, 1100.0);
        fake_now = {};
        window(host); // host-split host_pool dial epoch starts
        host.note_resize_device_free_mib(1324.8);
        fake_now += std::chrono::seconds{61};
        window(host);
        require(host_pool == 13693.5 && !host.pool_dial.in_flight &&
                    host.pool_dial.headroom_steps == 0,
                "task-90 fresh post-resize free blocks the host-split slow_pool_step");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("controller headroom: all checks passed\n");
    return 0;
}
