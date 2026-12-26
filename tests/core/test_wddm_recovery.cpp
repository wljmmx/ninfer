// Host-only checks for the WDDM pressure recovery state machine
// (runtime/engine/wddm_pressure_recovery.h). No device, model or worker is needed: the state
// machine owns only the saved pre-pressure baseline and the restore plan that EngineCore applies
// through its existing idle contracts.

#include "runtime/engine/wddm_pressure_recovery.h"

#include <cstdint>
#include <cstdio>

namespace {

using ninfer::runtime::WddmPressureRecovery;
using ninfer::runtime::WddmPressureSnapshot;
using ninfer::runtime::WddmRestorePlan;
using ninfer::runtime::wddm_pressure_qsa_slots_target;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

constexpr std::uint64_t kMiB = 1048576ULL;

} // namespace

int main() {
    WddmPressureSnapshot base;
    base.pool_bytes = 14463ULL * kMiB;
    base.qsa_enabled = true;
    // Deliberately different from the construction capacity: the baseline is the live state at
    // pressure entry (the prefill alias trade may already have narrowed the host tier).
    base.qsa_slots = 28332;
    base.qsa_window_blocks = 131072;
    base.static_seats = true;
    base.graphs_released = false;
    base.graph_recapture_disabled = false;

    WddmPressureSnapshot shrunk = base;
    shrunk.pool_bytes = 13950ULL * kMiB;
    shrunk.qsa_slots = 14166;
    shrunk.qsa_window_blocks = 65536;

    {
        WddmPressureRecovery r;
        require(!r.pressured() && !r.recovery_pending() && !r.has_baseline(),
                "fresh state has no pressure or baseline");
        require(r.on_pressure_enter(base), "pressure entry saves the baseline once");
        require(r.pressured() && r.has_baseline(), "state is pressured with a baseline");
        require(r.baseline().pool_bytes == base.pool_bytes,
                "baseline keeps the pre-pressure pool capacity");
        require(r.plan_restore(shrunk).empty(),
                "no restore action is planned while pressure is active");
        require(!r.on_pressure_enter(shrunk), "pressure re-entry does not overwrite the baseline");
        require(r.baseline().pool_bytes == base.pool_bytes,
                "re-entry keeps the original pre-pressure pool capacity");
        require(r.on_pressure_release(), "pressure release starts recovery");
        require(r.recovery_pending() && !r.pressured(), "state is recovering");

        const WddmRestorePlan plan = r.plan_restore(shrunk);
        require(plan.restore_pool && plan.pool_bytes == base.pool_bytes,
                "release plans the pool restore to the saved baseline");
        require(plan.restore_qsa && plan.qsa_slots == base.qsa_slots &&
                    plan.qsa_window_blocks == base.qsa_window_blocks,
                "release plans the QSA host-tier restore to the pre-pressure baseline");
        require(!plan.recapture_graphs && !plan.reenable_graph_recapture,
                "a captured graph state needs no recapture action");
        require(!plan.empty(), "unrestored geometry is a pending restore step");

        WddmPressureSnapshot pool_only = base;
        pool_only.qsa_slots = shrunk.qsa_slots;
        pool_only.qsa_window_blocks = shrunk.qsa_window_blocks;
        const WddmRestorePlan step2 = r.plan_restore(pool_only);
        require(!step2.restore_pool && step2.restore_qsa,
                "after the pool step only the QSA step remains");

        require(r.plan_restore(base).empty(), "restored geometry needs no action");
        require(!r.finish_restore(shrunk), "cannot finish while geometry is still shrunk");
        require(r.recovery_pending() && r.has_baseline(),
                "an unfinished restore keeps the baseline");
        require(r.finish_restore(base), "finish_restore clears the baseline when settled");
        require(!r.has_baseline() && !r.recovery_pending() && !r.pressured(),
                "finished recovery returns to idle");
    }

    {
        // Graphs released during pressure must be recaptured; a failed recapture keeps recovery
        // pending (retryable) instead of silently finishing with decode eager.
        WddmPressureRecovery g;
        g.on_pressure_enter(base);
        WddmPressureSnapshot eager = base;
        eager.graphs_released = true;
        g.on_pressure_release();
        const WddmRestorePlan plan = g.plan_restore(eager);
        require(plan.recapture_graphs && !plan.reenable_graph_recapture,
                "released graphs plan a recapture");
        require(!g.finish_restore(eager), "eager graphs keep recovery pending");
        require(g.recovery_pending() && g.has_baseline(),
                "eager graphs keep the baseline for the next idle retry");
        require(g.finish_restore(base), "recaptured graphs let recovery finish");
    }

    {
        // One-way recapture flag alone must also be recovered (never treated as settled).
        WddmPressureRecovery f;
        f.on_pressure_enter(base);
        WddmPressureSnapshot disabled = base;
        disabled.graph_recapture_disabled = true;
        f.on_pressure_release();
        const WddmRestorePlan plan = f.plan_restore(disabled);
        require(plan.reenable_graph_recapture,
                "disabled recapture is reported for re-enabling");
        require(!plan.recapture_graphs,
                "captured graphs are not released just to re-enable the flag");
        require(!f.finish_restore(disabled),
                "recovery cannot finish while the recapture flag is disabled");
        require(f.finish_restore(base),
                "clearing the one-way flag lets recovery converge");
    }

    {
        // No pool/QSA/graph movement during a short pressure episode: nothing to restore.
        WddmPressureRecovery n;
        n.on_pressure_enter(base);
        n.on_pressure_release();
        require(n.plan_restore(base).empty(),
                "an unmodified scene plans no restore action");
        require(n.finish_restore(base), "an unmodified scene finishes recovery immediately");
    }

    {
        // Re-entry while recovery is still pending: keep the original baseline, cancel the
        // in-flight restore step, and resume the same restore on the next release.
        WddmPressureRecovery rr;
        rr.on_pressure_enter(base);
        rr.on_pressure_release();
        require(rr.plan_restore(shrunk).restore_pool,
                "first release plans the original pool baseline");
        require(!rr.on_pressure_enter(shrunk),
                "re-entry during recovery keeps the original baseline");
        require(rr.pressured() && !rr.recovery_pending(),
                "re-entry cancels the in-flight recovery step");
        require(rr.plan_restore(shrunk).empty(),
                "no restore action is planned while pressured again");
        require(rr.on_pressure_release(), "second release restarts recovery");
        const WddmRestorePlan resumed = rr.plan_restore(shrunk);
        require(resumed.restore_pool && resumed.pool_bytes == base.pool_bytes,
                "second release restores the original pre-pressure baseline");
        require(rr.finish_restore(base), "resumed recovery finishes on restored geometry");
    }

    {
        // A later pressure cycle captures the then-current state as its own baseline.
        WddmPressureRecovery c;
        c.on_pressure_enter(base);
        c.on_pressure_release();
        require(c.finish_restore(base), "first cycle finishes");
        require(!c.has_baseline(), "finish makes the baseline invalid");
        WddmPressureSnapshot next = base;
        next.pool_bytes = 15000ULL * kMiB;
        next.qsa_slots = 24576;
        next.qsa_window_blocks = 32768;
        require(c.on_pressure_enter(next), "second cycle captures a new baseline");
        c.on_pressure_release();
        WddmPressureSnapshot shrunk2 = next;
        shrunk2.pool_bytes = 14400ULL * kMiB;
        shrunk2.qsa_slots = 12288;
        shrunk2.qsa_window_blocks = 16384;
        const WddmRestorePlan plan = c.plan_restore(shrunk2);
        require(plan.pool_bytes == next.pool_bytes && plan.qsa_slots == next.qsa_slots &&
                    plan.qsa_window_blocks == next.qsa_window_blocks,
                "second cycle restores the second pre-pressure baseline");
    }

    {
        // A live mode change narrows the host-tier window ceiling; the saved window target is
        // clamped and the state machine converges on the capped value.
        WddmPressureRecovery m;
        m.on_pressure_enter(base);
        m.on_pressure_release();
        WddmPressureSnapshot after = base;
        after.qsa_slots = 14166;
        after.qsa_window_blocks = 65536;
        m.clamp_qsa_window(32768);
        require(m.baseline().qsa_window_blocks == 32768,
                "mode cap narrows the saved QSA window baseline");
        const WddmRestorePlan plan = m.plan_restore(after);
        require(plan.restore_qsa && plan.qsa_window_blocks == 32768 &&
                    plan.qsa_slots == base.qsa_slots,
                "QSA restore targets the clamped window and saved slots");
        WddmPressureSnapshot capped = base;
        capped.qsa_window_blocks = 32768;
        require(m.plan_restore(capped).empty(), "capped window is settled");
        require(m.finish_restore(capped), "capped window recovery finishes");
    }

    {
        // Static-seat fallback is surfaced as a diagnostic instead of fabricating a geometry
        // change; the grow path's replan is what restores the seat plan.
        WddmPressureRecovery s;
        s.on_pressure_enter(base);
        s.on_pressure_release();
        WddmPressureSnapshot fallback = base;
        fallback.static_seats = false;
        const WddmRestorePlan plan = s.plan_restore(fallback);
        require(plan.static_seats_missing, "static seat fallback is reported");
        require(plan.empty(), "seat fallback alone does not fabricate a resize target");
        require(s.finish_restore(fallback),
                "settled geometry can finish with the fallback diagnostic logged");
    }

    {
        WddmPressureSnapshot no_qsa = base;
        no_qsa.qsa_enabled = false;
        no_qsa.qsa_slots = 0;
        no_qsa.qsa_window_blocks = 0;
        WddmPressureRecovery q;
        q.on_pressure_enter(no_qsa);
        q.on_pressure_release();
        require(!q.plan_restore(no_qsa).restore_qsa,
                "a model without the QSA stream tier plans no QSA restore");
        require(q.finish_restore(no_qsa), "no-QSA recovery finishes");
    }

    {
        // QSA device-slot pressure target: derived from the construction baseline target and
        // capped by the observed pre-pressure geometry, never by halving an already-traded
        // baseline again. 49152 construction -> 24576; observed 28332 -> 24576 (not 14166).
        require(wddm_pressure_qsa_slots_target(24576, 28332) == 24576,
                "observed 28332 against construction 49152 targets 24576, not 14166");
        require(wddm_pressure_qsa_slots_target(24576, 24576) == 24576,
                "an observed baseline already at the target is not shrunk further");
        require(wddm_pressure_qsa_slots_target(24576, 14166) == 14166,
                "an observed baseline below the target is left alone");
        require(wddm_pressure_qsa_slots_target(32768, 49152) == 32768,
                "a recipe stable floor target still applies from construction 49152");
        require(wddm_pressure_qsa_slots_target(32768, 28332) == 28332,
                "a recipe scene at 28332 does not shrink below its stable floor");
    }

    if (failures == 0) {
        std::fprintf(stdout, "WDDM pressure recovery state machine: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
