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
    require(c.signals.host_alias_pct == 10.0 && c.host_alias_excess_pct() < 0.0,
            "host-alias excess did not fall below its EWMA");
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

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("controller split pool: all checks passed\n");
    return 0;
}
