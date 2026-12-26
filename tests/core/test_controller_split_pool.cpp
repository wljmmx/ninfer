// task-20 host checks for the q4native split path's SlowPoolDial wiring.
//
// The qwen3_5 test suite is no longer part of the CMake test list (CMakeLists.txt:10-12), so this
// small host-only check lives in the built core tests. No device, model or worker is needed: the
// split hook is the same PolicyController code the ffn split path calls once per layer.

#include "core/controller_mode.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/param_bus.h"

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace {

using namespace ninfer::models::text_arch::execution;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

} // namespace

int main() {
    // task-23 alias trade is paired with the static-replan pool step; unit tests exercise that
    // opt-in mode explicitly (the production default stays OFF).
    _putenv_s("NINFER_WDDM_STATIC_REPLAN", "1");
    static std::chrono::steady_clock::time_point fake_now{};
    const auto fake_clock = [] { return fake_now; };
    double pool_now = 8192.0;
    param_bus().attach_applier("expert_pool_mb", pool_now, 1024.0, 10240.0,
                               [&pool_now](double value) {
                                   pool_now = value;
                                   return true;
                               });
    PolicyController c;
    c.mode = ninfer::ControllerMode::Auto;
    c.clock_now = fake_clock;
    c.signals.decode_tps = 40.0;
    c.signals.miss_per_layer = 0.5;
    c.signals.upload_us_per_expert = 500.0;

    // Exactly what the q4native split path now calls after note_layer() for one layer.
    auto split_window = [&] {
        for (int i = 0; i < 32; ++i) {
            c.note_layer();
            c.split_path_window();
        }
    };
    const auto bus_before = param_bus().layers();
    split_window();
    require(c.layers == 32 && param_bus().layers() == bus_before + 32,
            "split_path_window did not tick the bus exactly once per layer");
    require(!c.pool_dial.in_flight && param_bus().get("expert_pool_mb") == 8192.0,
            "split path stepped before the first observation window");

    fake_now += std::chrono::seconds{61};
    split_window();
    require(c.pool_dial.in_flight && param_bus().get("expert_pool_mb") == 8704.0,
            "split_path_window did not run the 32-layer pool dial");

    // task-19 prefill host-alias evidence: relative to its own EWMA, no baked percentage.
    c.observe_host_alias(4, 20);
    require(c.signals.host_alias_pct == 20.0 && c.signals.host_alias_routes == 4 &&
                c.signals.host_alias_values == 20,
            "host-alias signal did not record routes/values");
        c.observe_host_alias(2, 20);
        require(c.signals.host_alias_pct == 10.0 && c.signals.host_alias_peak_pct == 20.0 &&
                    c.host_alias_excess_pct() > 0.0,
                "cold-chunk alias peak did not stay visible above the settled ratio");
    c.observe_host_alias(5, 20);
    require(c.host_alias_excess_pct() > 0.0,
            "host-alias excess did not become positive after a spike");

    c.observe_prefill(true);
    require(c.signals.in_prefill, "prefill marker was not recorded");
    c.observe_prefill(false);

    // Pressure gate on the same split hook: once the dial would be due to grow, a WDDM pressure
    // signal must block it (the governor's down direction owns the pool).
    {
        double pressure_pool = 8192.0;
        param_bus().attach_applier("expert_pool_mb", pressure_pool, 1024.0, 10240.0,
                                   [&pressure_pool](double value) {
                                       pressure_pool = value;
                                       return true;
                                   });
        PolicyController p;
        p.mode = ninfer::ControllerMode::Auto;
        p.clock_now = fake_clock;
        p.signals.decode_tps = 40.0;
        p.signals.miss_per_layer = 0.5;
        p.signals.upload_us_per_expert = 500.0;
        auto split_window = [&] {
            for (int i = 0; i < 32; ++i) {
                p.note_layer();
                p.split_path_window();
            }
        };
        split_window(); // start epoch, no pressure yet
        p.observe_device_pressure(true, 512.0);
        fake_now += std::chrono::seconds{61};
        split_window();
        require(!p.pool_dial.in_flight && param_bus().get("expert_pool_mb") == 8192.0,
                "split_path_window grew while WDDM pressure was active");
        require(p.pool_dial.blocked_pressure > 0,
                "the pressure gate was not the blocker on the split path");
    }

    // 2026-12-26: the non-pressure prefill-alias QSA trade is retired. Alias evidence and a
    // starved miss score must not move EC without free headroom; once free is above the band
    // trigger only the free-headroom policy grows the pool (Performance safe band [1400, 1500]).
    {
        double alias_pool = 8192.0;
        param_bus().attach_applier("expert_pool_mb", alias_pool, 1024.0, 10240.0,
                                   [&alias_pool](double value) {
                                       alias_pool = value;
                                       return true;
                                   });
        PolicyController t;
        t.mode = ninfer::ControllerMode::Performance;
        t.clock_now = fake_clock;
        t.signals.decode_tps = 40.0;
        t.signals.miss_per_layer = 0.0; // no miss benefit: free headroom is the only reason
        t.signals.upload_us_per_expert = 500.0;
        t.observe_device_pressure(false, 1100.0, 1100.0); // above HIGH, below Perf trigger 1532
        t.observe_host_alias(4, 20);
        t.observe_host_alias(5, 20); // jump above its own EWMA: alias evidence is loud
        auto trade_window = [&] {
            for (int i = 0; i < 32; ++i) {
                t.note_layer();
                t.split_path_window();
            }
        };
        trade_window(); // start epoch
        fake_now += std::chrono::seconds{31}; // Performance period is 30 s
        trade_window();
        require(!t.pool_dial.in_flight && alias_pool == 8192.0,
                "alias evidence grew EC below the free-headroom trigger (non-pressure QSA trade)");
        require(t.pool_dial.blocked_headroom > 0,
                "the headroom gate was not the blocker on the high-alias window");
        t.observe_device_pressure(false, 1580.0, 1100.0); // free now above the 1532 trigger
        trade_window();
        require(t.pool_dial.in_flight && t.pool_dial.up_by_headroom &&
                    param_bus().get("expert_pool_mb") == 8272.0,
                "free headroom did not grow EC by the adaptive 80 MiB Performance step");
        t.mode = ninfer::ControllerMode::Stable;
        t.observe_device_pressure(true, 1100.0, 1100.0);
        require(!t.pool_dial.in_flight,
                "pressure observation did not clear the in-flight headroom verdict");
    }

    // task-39: state-image physical-slot policy is a pure controller signal mapping; no fixed
    // slot count or EC/QSA literal is baked in. max_slots/active come from the runtime planner.
    {
        StateImageDemand d{.max_slots = 4, .active_slots = 2, .busy_lanes = 3,
                           .waiting_lanes = 1};
        require(state_image_slot_target(d, ninfer::ControllerMode::Auto) == 4,
                "auto grows state images to lane + waiting demand, capped at max_slots");
        d.busy_lanes = 1; d.waiting_lanes = 0;
        require(state_image_slot_target(d, ninfer::ControllerMode::Auto) == 1,
                "low demand releases tail state slots but keeps at least one");
        require(state_image_slot_target(d, ninfer::ControllerMode::Stable) == 1,
                "stable may shrink but never grows state images");
        d.active_slots = 2; d.busy_lanes = 4;
        require(state_image_slot_target(d, ninfer::ControllerMode::Stable) == 2,
                "stable keeps its current state slots against burst demand");
        d.memory_pressure = true; d.busy_lanes = 4; d.waiting_lanes = 0;
        require(state_image_slot_target(d, ninfer::ControllerMode::Auto) == 2,
                "memory pressure alone does not grow state images");
        d.busy_lanes = 0; d.waiting_lanes = 0; d.admission_shortfall = 1;
        require(state_image_slot_target(d, ninfer::ControllerMode::Auto) == 2,
                "memory pressure never grows state images even on admission shortfall");
        d.waiting_lanes = 3; d.admission_shortfall = 0;
        require(state_image_slot_target(d, ninfer::ControllerMode::Auto) == 2,
                "queued waiters under pressure do not grow state images");
        d.max_slots = 1; d.active_slots = 4; d.busy_lanes = 4; d.admission_shortfall = 4;
        require(state_image_slot_target(d, ninfer::ControllerMode::Performance) == 1,
                "state target is always clamped to the configured max");
    }

    // task-39 pure planner: optimistic demand -> state grow may be funded by QSA/expert bytes in
    // the standalone helper. The engine admission-pre path now passes zero releasable bytes
    // (2026-12-26): state growth uses free headroom only and defers when free is insufficient.
    {
        StateImageDemand d{.max_slots = 4, .active_slots = 1, .busy_lanes = 3,
                           .waiting_lanes = 1};
        const auto grow = plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100,
                                                   0, 150, 200);
        require(grow.grow && grow.target_slots == 4 && grow.bytes_needed == 300 &&
                    grow.feasible && grow.qsa_release_bytes == 150 &&
                    grow.expert_release_bytes == 150,
                "controller grows state slots by releasing QSA first then expert bytes");
        const auto short_plan = plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100,
                                                         100, 50, 100);
        require(!short_plan.feasible && short_plan.qsa_release_bytes == 50 &&
                    short_plan.expert_release_bytes == 100,
                "memory trade reports infeasible when QSA+expert bytes cannot cover the grow");
        const auto covered = plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100,
                                                      300, 200, 200);
        require(covered.feasible && covered.qsa_release_bytes == 0 &&
                    covered.expert_release_bytes == 0,
                "free device bytes cover the grow without releasing QSA/expert");
        // 2026-12-26: the admission-pre state-image grow path passes zero QSA/expert releasable
        // bytes: it may grow only from free headroom, not by shrinking QSA or EC. The same demand
        // therefore defers when free alone cannot cover it.
        const auto free_only_deferred = plan_state_image_elastic(
            d, ninfer::ControllerMode::Auto, 100, 100, /*qsa_releasable_bytes=*/0,
            /*expert_releasable_bytes=*/0);
        require(free_only_deferred.grow && !free_only_deferred.feasible &&
                    free_only_deferred.qsa_release_bytes == 0 &&
                    free_only_deferred.expert_release_bytes == 0,
                "state-image growth defers without releasing QSA/EC when free headroom is short");
        const auto free_only_ok =
            plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100, 300, 0, 0);
        require(free_only_ok.feasible && free_only_ok.bytes_needed == 300 &&
                    free_only_ok.qsa_release_bytes == 0 &&
                    free_only_ok.expert_release_bytes == 0,
                "state-image growth from free headroom alone succeeds when free covers the grow");
        StateImageDemand low{.max_slots = 4, .active_slots = 4, .busy_lanes = 1};
        const auto shrink = plan_state_image_elastic(low, ninfer::ControllerMode::Auto, 100,
                                                     0, 200, 200);
        require(shrink.shrink && shrink.target_slots == 1 && shrink.feasible &&
                    shrink.bytes_needed == 0 && shrink.qsa_release_bytes == 0,
                "low demand shrinks the tail without any memory trade");
        StateImageDemand stable{.max_slots = 4, .active_slots = 2, .busy_lanes = 4};
        const auto hold = plan_state_image_elastic(stable, ninfer::ControllerMode::Stable, 100,
                                                   0, 200, 200);
        require(!hold.grow && !hold.shrink && hold.target_slots == 2,
                "stable controller keeps its current state slots against burst demand");
        const auto adm = admission_pre_state_image_demand(4, 1, 4, false);
        require(adm.busy_lanes == 1 && adm.waiting_lanes == 4 &&
                    state_image_slot_target(adm, ninfer::ControllerMode::Auto) == 4,
                "admission-pre demand counts active+queued and grows active 1 to C=4");
        const auto adm_pressure = admission_pre_state_image_demand(4, 1, 4, true);
        require(state_image_slot_target(adm_pressure, ninfer::ControllerMode::Auto) == 1,
                "admission-pre demand under pressure does not grow");
        const auto reserved = plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100,
                                                       1000, 0, 0, 1000);
        require(!reserved.feasible && reserved.bytes_free == 0,
                "planner reserves WDDM safety headroom before spending free bytes");
        const auto traded = plan_state_image_elastic(d, ninfer::ControllerMode::Auto, 100,
                                                     1000, 200, 200, 1000);
        require(traded.feasible && traded.qsa_release_bytes == 200 &&
                    traded.expert_release_bytes == 100,
                "headroom deficit is covered by QSA then expert release (QSA 200 + expert 100)");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("controller split pool: all checks passed\n");
    return 0;
}
