# WDDM pressure recovery (pre-pressure baseline -> idle restore state machine)

Date: 2026-12-26. Status: host build and host tests are green, and the GPU gates pass:
`forced_wddm_2` PASS and the 147k default-threshold stress PASS with the QSA window-clear
recapture fix (`forced_wddm_1` failed and its root cause is documented in 2.3a). The subsequent
headroom-growth + repeated-WDDM gate (`task148_default2`) also passes after the capture-safety
fixes in 2.3b. Shared tree is **not committed**.

## 1. Incident this fixes

A 147,100-token prompt pushed free VRAM under the WDDM governor's low mark (694.8/635.2 MiB
against low=700 MiB) during a long prefill. The governor correctly entered pressure, but recovery
was one-way:

- the expert pool shrank (live case 14463 -> 13950 MiB) and never grew back;
- the static host-seat plan was replanned for the smaller pool;
- `resize_expert_pool_with_static_replan` called `Program::disable_decode_graph_recapture()`, so
  after pressure released decode remained eager permanently (measured ~10 tok/s instead of
  short-prompt ~80 tok/s);
- QSA host-tier pressure resize happened, mode/concurrency were restored, but the pool/graph
  downgrade stayed until a process restart.

Restarting restored pool 14463 MiB and the fast path. The fix below makes the pre-pressure state
a saved baseline and restores it at idle after pressure releases; it does not depend on restart.

## 2. Mechanism

### 2.1 Baseline saved at pressure entry

`EngineCore::wddm_governor_enter` calls `wddm_pressure_snapshot()` and
`WddmPressureRecovery::on_pressure_enter(snapshot)` before any governor mutation. `WddmPressureSnapshot`
holds:

- current expert-pool capacity (`instance_.expert_pool_capacity()`), the grow target;
- current QSA streamed host-tier geometry (`enabled`, `slots_after`, `window_blocks_after_min`);
- whether the host tier owns a static seat complement (`HostExpertResidency::static_seats()`);
- whether whole-step decode graphs are released and whether the one-way recapture flag is set
  (diagnostic baseline for the graph part).

The baseline is saved exactly once. A pressure re-entry while recovery is still pending keeps the
original baseline and cancels only the in-flight restore step. After a completed recovery the
baseline is cleared; a later pressure cycle captures the then-current state as its own baseline.

The pre-pressure QSA geometry also becomes the runtime `qsa_baseline_slots_` /
`qsa_baseline_window_blocks_` (so a post-recovery mode change cannot park a stale
construction-capacity target and undo the controller's QSA/pool alias trade). The saved window is
clamped to the restored mode's `qsa_host_tier_window_cap` at release, and to a narrower live mode
cap if one arrives during recovery.

`qsa_construction_slots_` / `qsa_construction_window_blocks_` remain fixed at the construction
geometry and are the only input to the pressure slot target. `qsa_baseline_*` is the last settled
actual runtime geometry: `resize_qsa_stream_capacity_checked()` and the state-slot-major direct QSA
release update it from the report, and pressure entry refreshes it from the snapshot.

### 2.1a Pressure QSA target rules (R1/R4)

The device-free WDDM band must not halve an already-traded QSA baseline:

> Follow-up (2026-12-26 later): the unified q4native recipe no longer emits
> `NINFER_QSA_STREAM_SLOTS` (profile value 0 = auto). C4 therefore constructs via the engine
> family auto count (8192; C1/C2 runtime auto min(n_blocks,32768); vision C>=8 4096), and the
> recipe stable floor (32768) below no longer applies to q4native. The generic half-of-observed-
> baseline target still applies; the examples below document the pre-follow-up geometry.

- **slots**: `pressure_target = min(observed_baseline_slots,
  qsa_pressure_slots_target_for(construction_slots, rows))` via
  `wddm_pressure_qsa_slots_target()`. Console-tuned (no recipe) construction 49152 -> 24576:
  observed 28332 -> 24576 (not 14166), already 24576 -> 24576, below target -> unchanged.
  Recipe-applied C4 (stable floor 32768): 49152 -> 32768, 28332 -> 28332. 14166 would halve the
  147k prefill resolver group 32 -> 16 and double demand groups/synchronises.
- **window**: the QSA window is pinned host memory and does not enter `cudaMemGetInfo`, so a
  device-free WDDM band no longer shrinks it. `target_window = min(observed_window, mode_cap)` only;
  the old half-window step freed no device bytes and lost the direct branch for 8k-16k prefixes.
  (The pressure helper in `controller_mode.h` and its unit test remain; EngineCore does not call it
  for WDDM pressure.)

Pool dial growth / state-slot-major growth are suspended while pressure or recovery owns the
geometry: `observe_device_pressure(wddm_governor_active_ || wddm_recovery_.recovery_pending(), ...)`
treats recovery as pressure for `PolicySignals`, and `observe_device_pressure(active)` clears
`pool_dial.in_flight`, `up_paid`, `up_by_headroom` and `headroom_applied` immediately so a stale
growth cannot land against the restored baseline. Non-pressure QSA trading was removed on
2026-12-26: QSA stays at its startup geometry and only this governor may shrink/restore it. The
state-slot-major admission-pre hook returns false while `wddm_governor_active_ || recovery_pending`.

### 2.2 Release starts a retryable recovery

`EngineCore::wddm_governor_release` still restores effective mode and concurrency immediately,
as before. It now:

1. clamps the saved QSA window to the restored mode's policy cap;
2. drops any QSA target parked under pressure (`pending_qsa_resize_`) and resets the QSA resize
   backoff, so a pressure target cannot land after release;
3. calls `WddmPressureRecovery::on_pressure_release()`, which moves `Recovering` only when a
   baseline exists;
4. logs the baseline and pending restore plan (`[wddm-governor] pressure recovery queued: ...`).

No pool/QSA restore is forced through the governor's pressure dial: the recovery state machine
owns it so it can use `allow_graph_release=true` and keep `drop_retained_context=false`.

### 2.3 Idle restore order

The worker's idle scheduling point calls `apply_pending_wddm_recovery()` from
`apply_pending_pool_resize()`. `wddm_recovery_due` participates in the idle gate and the idle wait
skip, so one step runs per idle scheduling pass. A busy engine leaves the step pending (the
baseline is kept); recovery is only attempted when the whole engine is idle
(`outstanding_==0`, no queued/resident/paused request, no context transaction).

Restore order, one idle-contract action per scheduling pass:

1. **Expert pool -> pre-pressure capacity** through
   `resize_expert_pool_checked(baseline_bytes, allow_graph_release=true,
   drop_retained_context=false)`. With graph-recovery's static-replan change this:
   releases whole-step graphs, grows the pool, rebuilds the static host-seat tables from the same
   saved adaptive profile rows for the baseline per-bank capacities, refreshes the streams,
   repivots the host-leg partition and recaptures the whole-step families under the restored
   geometry (and sets `expert_pool_pinned` from the capture result). Returns exactly the baseline
   capacity or the step is retried.
2. **QSA streamed host tier -> pre-pressure slots/window** through
   `resize_qsa_stream_capacity_checked(slots, window, drop_retained_context=false)`. This is the
   existing idle resize that releases/recaptures whole-step graphs around the QSA pointer change.
   The target is verified against the returned report; a clamp/mismatch is a retry, not a silent
   "done".
3. **Decode graph fallback recapture**. If the program still reports released decode graphs
   (e.g. the QSA step's recapture failed), `wddm_recapture_decode_graphs_checked()` enters the
   same execution+queue idle contract, verifies idleness again after `device_.synchronize()`,
   discards layer captures, calls `repivot_experts_for_pool_resize()`, then
   `Program::recapture_decode_graphs_for_memory()`. Success sets `expert_pool_pinned=true`;
   failure leaves decode safely eager and the baseline pending.
4. When the snapshot matches the baseline (pool, QSA, no released graphs, recapture flag clear)
   `finish_restore()` clears the baseline and logs
   `[wddm-governor] pressure recovery complete: ...`.

The pool grow, QSA restore and recapture all run through existing idle contracts; no Program
recapture internals are edited from EngineCore. The graph-recovery workstream owns the
`ModelInstance` side: it removes the `disable_decode_graph_recapture()` call, only recaptures when
the caller proved the engine idle (`recapture_decode_graphs` flag), and handles the `target ==
before` deferred-recapture case. The Program recapture-internals fix (repivot before/after
`prepare_graphs`, capture-state guard, no loop-bypass flip) is already committed at HEAD
(task141); no uncommitted Program change is expected. `WddmPressureRecovery` still treats a set
`decode_graph_recapture_disabled` flag as unsettled (keeps the baseline and backs off); EngineCore
does not clear that Program-private flag itself. With graph-recovery's change the only setter is
gone, so the flag stays false.

### 2.3a Recapture after a served long prompt (forced_wddm_1 failure and fix)

The first forced-WDDM GPU gate (`forced_wddm_1`, 133k prompt, low=1000/high=1300) exposed a
second recapture hazard, independent of the old one-way flag:

- after the long request the QSA host-tier pinned window is full of its blocks. A graph recapture
  dry run (`prepare_graphs`) pins representative verify prefixes through that window; with the
  window full, `pin_blocks()` has to evict, which calls `wait_window_release()`'s
  `cudaEventQuery`/`cudaEventSynchronize` inside stream capture -> `cudaErrorStreamCaptureInvalidated`
  (`text/layers/3 verify columns=13: kv stream host tier: window-release event wait failed`).
- the failed capture also left capture KV execution-row leases held in that build; the next
  request's binding threw `Paged KV execution row is already bound`, the worker failed, and
  subsequent requests got HTTP 503 (the observed after1 failure). The QSA pressure resize had not
  run at all: it was refused with `outstanding=1` because the next request was already submitted.

Fix (graph-recovery, shared tree): idle-only QSA host-tier window clear —
`KvStreamHostTier::drop_window_mappings()` (`flush_all()` unconditionally to the authoritative
backing, `reset()` slot mappings/pinned_count/clock, `window_release_pending_=false`,
`publish_mapping()`, `g_window_epoch++`) via
`QsaStreamRuntime::drop_host_tier_window_mappings()`, called inside
`Program::recapture_decode_graphs_for_memory()` after its entry `cudaDeviceSynchronize()` and
**before** the repivot / `prepare_graphs()` capture dry run (program.cpp). It covers every
recapture: pressure-shrink static replan, release pool grow, QSA resize/restore, vision deferred
recapture and the EngineCore fallback. The capture therefore starts from an empty window, as at
startup, and `pin_blocks()` does not need an eviction. The epoch bump invalidates the incremental
host-pin prefix cache. No EngineCore restore-order change is needed: pool grow -> QSA restore ->
fallback recapture remains valid.

Graph-recovery also added `CaptureKVGuard` / `CaptureAbortGuard` in `graphs.cpp`: on a failed
recapture the capture KV execution-row leases are deactivated/released and the PLE window/capture
flags restored, so a failure stays safe eager and the worker stays alive for the recovery retry
(and 503 is no longer expected after a failed recapture). Host pin caches/window state from the
served request are intentionally dropped; the host backing is authoritative and re-pinned on demand.

### 2.3b Headroom-growth recapture after a static seat replan

A second capture hazard appeared after the controller's graph-safe free-headroom pool growth was
enabled (`apply_pending_expert_pool_resize` now always passes `allow_graph_release=true`, so
ordinary controller grow steps also static-replan + repivot + recapture). Current live log
(`.temp/task119/task147-ec14000-qsaauto.log` lines ~763-775) showed the failure during a
**headroom growth** (14473 -> 14621), not during the preceding successful WDDM recovery:
`text/layers/0 verify columns=13: host-to-device copy synchronization failed:
cudaErrorStreamCaptureUnsupported`.

Root cause (confirmed by graph-recovery): a static seat replan bumps
`HostExpertResidency::layout_generation_` on every disable/enable even when the per-bank seat
counts (and therefore a split run's placement) are unchanged. `publish_split_run` only lazily
refreshes `ExpertStream::host_slot_offset_table()` when the placement `changed`; a stale stream
then first called it inside the verify capture dry run. `DeviceBuffer::copy_from_host` is a
synchronous H2D copy (`cudaMemcpy` + `cudaStreamSynchronize(nullptr)`), and that synchronise is
illegal while the stream is capturing -> `cudaErrorStreamCaptureUnsupported`, followed by the
stale-error cascade (`cudaErrorStreamCaptureInvalidated`, `prepare_ragged_prefix.cu:25`).

Fix (graph-recovery): public `ExpertStream::prepare_host_slot_offsets()` forces the upload for
the current host-tier layout generation; `ProgramImpl::prepare_graphs()` calls it for every
`text.layers` and `mtp->ffn` split stream before any capture starts. This covers every
recapture entry point, including the EngineCore fallback. Two related crash-cascade guards came
with it:

- `StateImageStore::drop_checkpoint_device_replicas(1)` when retained prefix checkpoints occupy
  every Device StateImage slot (their Host replica stays authoritative), avoiding a `bad_alloc`
  in the capture dry run without discarding the retained checkpoint;
- `Program::recapture_decode_graphs_for_memory()` clears `cudaGetLastError()` on its exception
  path so the stale `cudaErrorStreamCaptureUnsupported/Invalidated` does not get consumed by the
  next eager request's `CUDA_CHECK` (the `prepare_ragged_prefix` collapse / worker exit).

### 2.4 Retry/backoff, not one-way

Any refused/failed step (busy idle window, host upload lease still in flight, static replan
refusal, QSA resize refusal or capacity mismatch, recapture returning false) is logged with the
reason and keeps the baseline. `wddm_recovery_failures_` drives a backoff of 1, 2, 4, 8, 16, 32,
60 s (capped at 60 s). The worker keeps waking on its normal WDDM sample timer and retries at the
next idle point. A successful pool or QSA step resets the failure counter; a partial step never
clears the baseline. The `recovery_pending` flag remains visible through the control plane
during this time.

### 2.5 What is preserved

- **LMCache restore / prefix context**: recovery deliberately passes
  `drop_retained_context=false` for both the pool grow and the QSA restore, so retained prefix
  checkpoints / LMCache restores are kept across the geometry restore. Pressure entry still
  releases retained context in its safety path exactly as before; entries created after release
  survive the recovery. (QSA mode-change resizes already used `drop_retained_context=false`; this
  mirrors that precedent.)
- **Request semantics**: no live request is interrupted; recovery only runs after the idle
  contract proves no outstanding/pending/resident work. Recovery never grows beyond the saved
  baseline.
- **Stateless KV capacity**: the WDDM governor's pressure actions do not shrink KV pages, so KV
  page geometry is not part of this baseline (the KV dial has its own ledger/epoch). `wddm_pool_shrinks_`
  and the dial's pool ledger are unchanged; the dial recomputes from the restored capacity.

## 3. State machine helper and files

New host-only header `src/runtime/engine/wddm_pressure_recovery.h` owns the policy:
`WddmPressureSnapshot`, `WddmPressurePhase` (`Idle`/`Pressured`/`Recovering`), `WddmRestorePlan`
(`restore_pool`, `qsa_*`, `recapture_graphs`, `reenable_graph_recapture`, `static_seats_missing`),
`WddmPressureRecovery::on_pressure_enter/on_pressure_release/clamp_qsa_window/plan_restore/
finish_restore/reset`. It has no CUDA, Program or EngineCore dependency, which is what makes the
save/restore/recovery transitions host-testable.

Changed files (collaborative, uncommitted):

- `src/runtime/engine/engine_core.h`: baseline snapshot, enter/release wiring, idle recovery
  executor, retry backoff and logs, construction-vs-settled QSA baseline, R1 pressure target and
  R4 window policy, growth/trade gating hooks, `graph_on` now reports the actual
  `expert_pool_pinned` after a WDDM shrink (instead of assuming eager), control-state copies.
- `src/models/common/text_arch/execution/expert_path_control.h`: `observe_device_pressure(true)`
  immediately clears the pool dial's in-flight growth and alias-trade state (recovery is passed
  as pressure by EngineCore), so stale trade targets cannot ack against the restored baseline.
- `include/ninfer/engine.h`, `src/runtime/engine/engine.cpp`, `src/serve/control.cpp`: new
  control-plane fields (below).
- `src/runtime/engine/model_instance.cpp` / `.h`: graph-recovery's static-replan recapture
  safety change used by the recovery path; not authored by the WDDM recovery state-machine work.
- `src/models/common/text_arch/program/program.cpp`, `program/graphs.cpp`: graph-recovery's
  QSA window clear before recapture and failed-capture RAII cleanup.
- `src/models/common/text_arch/execution/expert_stream.{h,cpp}`,
  `src/models/common/text_arch/program/storage/state_store.h`: forced host slot-offset table
  refresh before capture, checkpoint Device-replica relief for capture, and recapture
  last-error clearing (2.3b).
- `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`,
  `src/models/common/text_arch/state/qsa_stream_runtime.{h,cpp}`: idle-only
  `drop_window_mappings()` / `drop_host_tier_window_mappings()`.
- `tests/core/test_wddm_recovery.cpp`, `tests/cmake/CoreTests.cmake`: new host test target.
- `tests/core/test_controller_split_pool.cpp`: asserts `observe_device_pressure(true)` clears
  stale alias-trade/in-flight growth state.

## 4. Control-plane fields

`GET /control/state` -> `controller.wddm_governor` now carries, in addition to `enabled`,
`active`, `free_mib`, `pool_shrinks`:

- `recovery_pending` (bool): a saved baseline exists and restore steps are still pending;
- `pool_restores` (uint): completed pool grow-back restores in this process;
- `qsa_restores` (uint): completed QSA baseline restores;
- `graph_restores` (uint): completed recaptures through the dedicated EngineCore fallback
  (`wddm_recapture_decode_graphs_checked`) only. A recapture that succeeded inside the pool-restore
  static replan or the QSA-restore checked call is counted by that step's `pool_restores` /
  `qsa_restores`, not here; in the validated 147k run the field stayed 0 for exactly that reason
  (recapture succeeded in both steps and `graphs=recaptured` was logged). It is a fallback-path
  counter, not a total graph-restore counter.

`active` remains the pressure state only; `recovery_pending` can be true after `active` becomes
false, which is the externally visible difference between "pressure released, still restoring"
and the old permanent downgrade. These fields are new and have only been compiled/checked on
host so far, not yet observed on a live pressure event.

Useful log lines:

- `[wddm-governor] pressure baseline saved: ...` — pool/QSA/static/graph baseline at entry;
- `[wddm-governor] pressure recover*` — release plan, per-step restore, retries, completion;
- `[wddm-governor] recovery: expert pool ... restored ...` / `recovery: QSA host tier ...` /
  `recovery: whole-step decode graphs recaptured ...`;
- `[wddm-governor] recovery step '...' deferred: ... retry in ...` — kept baseline + reason;
- `[wddm-governor] pressure recovery complete: ...` (mentions static fallback if it happened).

## 5. Host tests and build evidence

Host test `tests/core/test_wddm_recovery.cpp` is registered as
`ninfer_wddm_recovery_test` in `tests/cmake/CoreTests.cmake` (no libraries needed). It covers:

- baseline saved once on entry (pool + pre-pressure QSA, even when QSA differs from construction);
- no restore plan while pressured; re-entry keeps the original baseline;
- release plan restores pool and QSA targets; mid-restore partial snapshots keep only the
  remaining action; `finish_restore` refuses while geometry is still shrunk and clears only when
  settled;
- released-graph recapture plan; failed recapture keeps recovery pending for retry;
- disabled one-way recapture flag reported for re-enable and blocks completion until cleared;
- unchanged scene has no restore action and finishes immediately;
- pressure re-entry during recovery cancels the restore step but preserves the baseline, and the
  next release resumes the same baseline;
- a later pressure cycle captures the then-current state as its new baseline;
- live mode cap narrows the saved QSA window baseline and the plan converges on the capped value;
- static-seat fallback is reported as a diagnostic (`static_seats_missing`) instead of fabricating
  a resize;
- models without a QSA stream tier plan no QSA restore;
- QSA pressure slot target helper: 49152-construction target 24576 with observed 28332 -> 24576
  (not 14166), observed 24576 unchanged, observed below target unchanged, recipe floor 32768 with
  observed 28332 unchanged.

`test_controller_split_pool` additionally checks that `observe_device_pressure(true)` immediately
clears stale alias-trade and in-flight growth state.

Commands/results of the latest unified build (2026-12-26, both workstreams including R1/R6 and the
recapture-window clear fixes):

- reconfigure to register the new test: `cmake -S H:\repo-current -B H:\repo-current\build-win`
  (rc0);
- `cmake --build H:\repo-current\build-win --target ninfer-serve
  ninfer_wddm_recovery_test ninfer_controller_split_pool_test ninfer_controller_recipe_test
  --parallel 12` (rc0; log `.temp/wddm-recovery/build_final2.log`). Earlier in the same task,
  `ninfer`, `ninfer_bench` and `ninfer-perplexity` also built rc0 against the recovery header /
  engine-core changes;
- `build-win\tests\ninfer_wddm_recovery_test.exe` ->
  `WDDM pressure recovery state machine: all checks passed`;
- `ninfer_controller_split_pool_test` -> `controller split pool: all checks passed`;
- `ninfer_controller_recipe_test` -> `controller recipe: ok`.

All builds were run through `.temp/task131/resource_gate.py build -- ...`; the WDDM recovery
workstream ran no GPU command and did not restart live. The failed `forced_wddm_1` gate was run
by graph-recovery (artifacts `.temp/graph-recovery/runs/forced_wddm_1/`); live was restored to the
previous release by the lead. `git diff --check` is clean.

### GPU gate evidence (graph-recovery, 2026-12-26)

- `forced_wddm_2`: PASS. Shrink and release regrow both log `graphs=recaptured`;
  `recapture_failures=0`, `fatal=0`, no window-release / captureInvalid / IllegalAddress / 503.
  after0/after1 both HTTP 200; spec Finish rounds 53/53 graph=1.
  Artifacts: `.temp/graph-recovery/runs/forced_wddm_2/`.
- `wddm_147k` (146,711 prompt tokens, default thresholds): PASS. free 635.7 MiB -> shrink
  pool 14463 -> 13950 MiB; recovery pool 13951 -> 14464 and QSA 24576 -> 28332 restored; control
  after recovery: `recovery_pending=false`, `pool_restores=1`, `qsa_restores=1`,
  `graph_restores=0` (recaptured inside the pool/QSA restore steps, see section 4).
  Spec Finish rounds 85/85 graph=1; after0/after1 HTTP 200; no capture/window-release failures.
  Artifacts: `.temp/graph-recovery/runs/wddm_147k/`.
- `task148_default2` (QSA 16384 / EC 14000 auto-headroom, unified default profile; needs
  `NINFER_EXPERT_PROFILE` so seats are static and graphs captured): PASS. Two WDDM
  enter/release cycles (`pool_shrinks=2`, `pool_restores=2`, `qsa_restores=2`), then two
  headroom growths after retained checkpoints (13959 -> 14198 -> 14307); every static-replan
  logs `graphs=recaptured`; 26 recaptures, 0 failures, 0 fatal, no host-to-device /
  captureInvalid / bad allocation / 503; 205/205 Finish rounds graph=1; decode 45.2 -> 50.3/45.1
  after recoveries -> 45.7 tok/s after headroom. Artifacts:
  `.temp/graph-recovery/runs/task148_default2/`.

## 6. Limits / what this change does NOT do

- **GPU validation passed** for `forced_wddm_2`, the 147k default stress, and
  `task148_default2` (repeated WDDM cycles + headroom growth, section 5): shrink/release
  recapture, pool/QSA restore, recovery completion and post-recovery headroom growth were
  observed with no 503/fatal/capture errors. `forced_wddm_1` and the first headroom-growth
  failure are documented in 2.3a/2.3b and covered by the passing runs. This is not a broad soak:
  the validation scenes were exercised by graph-recovery, not a long-duration live soak.
- **Long-prompt prefill pre-trade/reserve is not implemented.** There is no validated
  prompt-token -> prefill peak byte model in the tree, and prefill is in flight while the idle
  contract refuses pool/QSA shrink. A safe pre-trade needs a measured free trace from the 147k
  run (and an admission-pre reserve plus a prefill-completion restore point that depends on
  `max_concurrency` / request plan, not a fixed 4). Blind threshold/byte guesses could hurt
  performance, so it is deferred until that measurement.
- **Static seats are replanned, not snapshotted as a list.** The grow path rebuilds them from the
  same profile rows and repivots. If that replan fails, the existing path falls back to the
  dynamic host tier, logs the reason, and recovery still completes; this change does not add a
  separate static-seat retry beyond the pool-step retry/backoff.
- **Recapture depends on graph-recovery's static-replan fix.** The state machine's
  re-enable/guard/backoff is in place, but clearing `Program::decode_graph_recapture_disabled`
  itself is owned by the Program side; the no-new-API design relies on its only setter being
  removed. If the flag is ever set again, recovery logs the stuck reason and keeps the baseline
  with backoff rather than pretending to succeed. Recapture also now clears the QSA host-tier
  window mappings inside `Program::recapture_decode_graphs_for_memory()` (section 2.3a); a failed
  capture is cleanup-guarded so it stays eager without failing the worker.
- **Recovery still requires true idle.** `apply_pending_wddm_recovery` runs only through the
  `idle_for_pool_dial` path (`pending_.empty()`, no resident/paused/outstanding request). R6
  stops other growth/trade actors from colliding during recovery, but a continuously queued
  stream could keep `pending_` non-empty and delay the restore (no admission-pre recovery window
  is added in this pass). This is a known follow-up if the GPU gate shows recovery starvation.
- **Transient costs remain**: a QSA window rebuild keeps old+new pinned maps briefly; a pool grow
  can be deferred by live host upload leases. Both are only attempted at idle and retried with
  backoff. Every whole-step recapture now flushes/drops the QSA pinned window mappings (host
  memcpy, ~713MB in the live geometry) and the next request re-pins on demand; retained
  prefix/checkpoints are unaffected because the backing is authoritative.
- **Baseline is the pre-pressure live state, not construction.** With the prefill alias trade,
  QSA slots can be below the construction value; recovery restores that saved (possibly reduced)
  baseline, clamped to the restored mode's window cap. It does not spontaneously grow beyond it.
- **KV pages and state-image slots are outside this baseline** (the WDDM governor's pressure
  action only moves the expert pool, QSA host tier and graphs; those other dials keep their own
  contracts).
- **QSA mode-change path** uses the last settled runtime `qsa_baseline_*`, which is updated from
  every successful QSA resize and refreshed at pressure entry; the construction geometry is kept
  separately only for the R1 pressure target. A mode change after recovery therefore no longer
  grows back to the stale construction slots (e.g. 49152 after a 28332 state-slot-major trade).
