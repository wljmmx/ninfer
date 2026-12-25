# task126 — DFlash2 Finish graph: CPU/source root-cause audit and fix plan

> Implementation and validation results for commit `e02f46a5f` are in
> [IMPLEMENTATION_AND_VALIDATION.md](IMPLEMENTATION_AND_VALIDATION.md). This file remains the
> pre-implementation root-cause audit/plan.

Date: 2026-12-25. HEAD `63f766181` (task122 docs; task116 code included). CPU/source and existing-log
analysis only: no GPU run, no build, no live service touch (PID 76608 not touched).
Inputs: task123 Phase A measurements/logs (HEAD `583ae275d`, same task116 code) and task57 notes.

## 1. Why target-only Finish graph is slower after task116

### What changed in eager

task116 treats every multi-column verification rectangle as a wide step:
`verification_wide = verification_pass() && tokens > 1`, `wide_step = tokens > 8 || verification_wide`.
For width 2..8 (DFlash2 k1..7, C1) eager now takes:

- `decode_step_ = false`, `tier_alias = false`;
- `seat_window = true`: `capacity = count_`, `hot_cap = min(count, distinct routes)` and the route
  union is installed by the host `ensure_split()` path (`prefill_alias` when tuned);
- `prefill_fast_set` route-first ordering, `device_only_step = true`;
- the upload turns are queued through the ordinary cache/stream pipeline; `wait_for_progress`
  only queues stream waits, it does not host-wait on a side stream.

That removed the old width<=8 static host-alias target-verify penalty (task116 4k verify
54..168 ms -> 24..37 ms) and is why task57's pre-task116 graph wins (k3 93.4 vs 49.4 tok/s,
k6 80.2 vs 38.1) cannot be used as evidence now.

### What the captured graph path still does

At runtime `decode.cpp:2143-2158` requires
`speculative_finish_graphs.covers(batch, frontier) && spec_verify_device_prepare(parameters, stream)`.
Inside the captured Finish body `spec_verify_place` (`ffn.cpp:3361-3410`) bypasses `ensure()` and
uses the **old device-only admission/seat/upload path**. That path did not receive task116's
seat_window/eager changes and carries graph-specific work the new fast eager path does not:

1. **Per-round pre-stage: at least 40 whole-device synchronizations.**
   `spec_verify_device_prepare()` (`ffn.cpp:5789-5870`) runs once per graph round, before Forward.
   For every routed stream (40 streams on q4native, plus MTP block if present) it calls `admit_seed`
   (`ffn.cpp:1765-1884`). `admit_seed` builds a ~46 KiB staging image per layer, issues three H2D
   copies into the runtime with default stream (`core::copy_bytes(..., nullptr)`), and ends with
   **`(void)cudaStreamSynchronize(nullptr);` at ffn.cpp:1884**. Therefore a graph round performs at
   least 40 device-wide host syncs plus 40×3 H2D copies before it even launches Forward.
   `spec_verify_device_prepare` also runs two `resync_split_set_from_seats()` passes over all
   40×3 runs (each scans 256 experts and calls `cache_->expert_slot`), and one `ensure(nullptr,
   top_k, 1)` per stream. None of this exists in the eager route-union path.
2. **Per-layer host upload service round-trip in the captured verify.**
   Each captured verify layer runs `moe_pool_admit -> moe_pool_seat -> expand -> wait`; the host
   `CpuDoorbellRuntime::seat_upload_loop` (`ffn.cpp:2317-2445`) services each layer:
   `split_seat_host_upload_layer` (`expert_stream.cpp:984-1110`) does `cache_->prepare(keys,
   side_stream)`, `cache_->wait_for_progress(side_stream)`, then **`cudaStreamSynchronize(side_stream)`
   at expert_stream.cpp:1048** before raising the done word. The captured wait kernel on the GPU
   spins until that word arrives. task57 measured this service path as ~1.09 s over a k12 run
   (~0.77 s side-stream sync + ~0.29 s wait_for_progress); the upload wait was the critical-path
   gap (skipping it gave >90 tok/s in that pre-task116 build). The eager seat-window path does not
   host-synchronize a per-layer side stream.
3. **Extra host barriers specific to graph Finish.**
   - `decode.cpp:2268-2274`: graph Finish calls `dflash_draft_handoff->ready.synchronize()` every
     round to read host drafts before staging PLE. A normal unconstrained eager round enqueues
     Finish directly behind Forward on the same stream, without that host wait.
   - `decode.cpp:2298-2333`: host builds the PLE verify window and calls
     `ple->stage().begin(..., defer_ready=false)` before the Finish graph launch.
   - `decode.cpp:2288-2306`: `pre_pin_qsa_verify()` runs only when `finish != nullptr` (graph
     arm) and can add host work/copies per round. It is another graph-only fixed cost.
   - `spec_verify_device_prepare` also re-arms/rebuilds the host-leg partition and seeds
     admission mirrors every round; a captured graph round is not just one `cudaGraphLaunch`.
4. **Captured wait kernels themselves** add GPU polling nodes, but task57's ablation indicates the
   host upload wait/service is the larger component. They are not inherently free.

### Per-k profile/launch accounting (not the cause)

- `dflash_graph_profiles` for DFlash2 ignores `draft_window` except validation; all k=1..7 get the
  same six frontier bands `[0..96], [97..511], [512..2047], [2048..8191], [8192..32767],
  [32768..262143]`.
- `graphs.cpp:611-619` then collapses `finish_profiles.topology_class = 0` for !MTP, and the
  capture loop sets `topology_class = planned.topology_class * max_concurrency + batch -1`:
  C1 = **one** topology class with six profiles; C4 = **four** topology classes with 24 profiles.
  Profile count is independent of k. At 4k the active frontier stays in `[2048..8191]` for all k,
  so no per-k profile switching/update is happening.
- Therefore per-k differences are admission/upload volume and baseline geometry, not number of
  profiles. `DecodeGraphFamily::install()` returns the already-installed executable when the
  profile index is unchanged; launch is one `cudaGraphLaunch` — graph launch itself is unlikely to
  be slower.
- Measured task123 extra decode time per round (all k, 4k bench): C1
  k1 +0.03 ms, k2 +2.24, k3 +3.17, k4 +3.55, k5 +3.58, k6 +3.56, k7 +0.65 ms/round;
  C4 k1..4 +1.91..2.36 ms/round. This is a fixed-ish per-round overhead, exactly the shape of
  the per-round `spec_verify_device_prepare`/`admit_seed` synchronization (40 device syncs) plus
  graph-only host staging. The 40-sync hypothesis is not yet instrumented (task123 did not set
  `NINFER_POOL_UPLOAD_TIMING`); it must be timed before changing code.

### First fix target (after token)

1. Instrument `spec_verify_device_prepare` phases and `admit_seed` per-layer time (temporary
   env-gated steady-clock prints) alongside existing `NINFER_POOL_UPLOAD_TIMING`, on C1 k3/k6.
   Expect tens of µs × 40 syncs to dominate the 2–3.6 ms bracket; confirm.
2. Replace per-layer synchronous `admit_seed` staging with async batching:
   keep the 3×~46 KiB staging images in persistent/pinned buffers owned by the runtime (or one
   contiguous staging allocation), enqueue all 40×3 H2D copies on `device.stream` (the stream
   already passed to `spec_verify_device_prepare`) and do **one** synchronization/event wait
   before Forward starts instead of 40 × `cudaStreamSynchronize(nullptr)`. Do not free staging
   until that wait. This preserves exact seat snapshot values and only changes timing.
3. If still below eager, profile the two `resync_split_set_from_seats` passes and the per-layer
   `cudaStreamSynchronize(side_stream)` in `split_seat_host_upload_layer`. Options: avoid the
   redundant pre/post resync (seed from the last known seat state), or reduce host service waits.
   task57's `NINFER_POOL_DONE_DEVICE=1` was correct but slightly slower at that time; rerun that
   A/B only for the new path, do not assume it will win.
4. A structural alternative — making the captured verify use the new seat_window route-union
   path — is not directly capture-safe: route IDs are only known on device after the router, and
   eager's `ensure_split` needs a host readback/upload turn. The device-doorbell path is the
   capture-safe implementation; optimize it before attempting a new design.
5. Re-A/B after each change; only claim a win if it beats post-task116 eager on both bench and
   server, with exact hashes/acceptance and no teardown crash.

## 2. Teardown `0xC0000005`

Observed in task123 Phase A: all 11 graph-enabled `ninfer_bench` arms (C1 k1..7 + C4 k1..4)
printed results JSON and `[static-placement]` destructor lines, then exited with
`3221225477` (`0xC0000005`); all 11 eager arms exited 0. It is after result output, not mid-request.
`task54_run.py` force-terminates its server (`proc.terminate()/kill()`), which hides this during
server harness tests. So a graceful shutdown test is required.

Leading source-level cause (high confidence, to confirm with a debugger/dump next token):

- `CpuDoorbellRuntime::instance()` is deliberately leaked (`ffn.cpp:1498-1504`) and starts
  process-lifetime threads: `service_`, and when `NINFER_CPU_DOORBELL_GRAPH` is set,
  `graph_service_` and `seat_upload_thread_` (`ffn.cpp:2487-2512`). There is **no destructor, stop
  flag, or join** for `graph_service_`/`seat_upload_thread_`; their loops are infinite
  (`graph_service_loop` at :2263, `seat_upload_loop` at :2317).
- `admit_seed()` stores raw `ExpertStream*` in `seat_upload_streams_` (`ffn.cpp:1875`), and the
  service reads `seat_upload_streams_[layer_slot]` then calls
  `split_seat_host_upload_layer()` on it (`ffn.cpp:2343-2392`). It also holds `graph_jobs_` jobs
  tied to the captured body. These point at Program/ModelInstance-owned state, which is destroyed
  when `ninfer_bench` returns while the leaked threads are still alive. The task123 logs show the
  `[static-placement]` destructors and `[tier-backfill] done` during teardown immediately before
  the 0xC0000005. A service thread touching a destroyed `ExpertStream`/cache/job after that is a
  direct use-after-free candidate.
- Eager does not create the graph worker threads (no `NINFER_CPU_DOORBELL_GRAPH`), so it exits
  cleanly; this matches the graph-only crash.

Fix plan:
1. Before changing code, confirm with a crash dump/debugger or a short instrumented run (once GPU
   token is available). Record which thread faults and whether it is `seat_upload_loop` or
   `graph_service_loop`.
2. Add an explicit shutdown path for the graph workers: stop flags (atomic/condition variable),
   wake/join `graph_service_` and `seat_upload_thread_` before any Program/ExpertStream/cache
   destruction, clear `seat_upload_streams_` raw pointers and queued jobs. Call it from the owning
   Engine/ModelInstance teardown path **before** the model/program destruction, not from a static
   destructor (the runtime is intentionally leaked so CUDA context ordering stays safe).
   If multiple Engine instances can exist in one process, make the graph-side runtime either
   per-engine or reference-counted so a shutdown cannot race another active engine.
3. Keep the pre-existing `service_`/CpuExecutor lifetime as-is unless the dump implicates it.
4. Validation: graph-enabled `ninfer_bench` exits 0 for C1/C4 arms (not just JSON written), repeated
   fresh-process runs; a graceful `ninfer-serve` stop (not `TerminateProcess`) also exits cleanly;
   rerun the eager controls and 24-id/PPL gates.

## 3. Capture memory exceeds the 392 MiB allowance

Measurement from task123: C1 capture `+548.0..+554.5 MiB`, C4 `+594.8..+628.4 MiB`, while
`[graph] capture measured ... (allowance 392.0 MiB)` and the warning says exceed by
154.2–236.4 MiB.

Root cause is a stale/mismatched planning formula in
`src/models/common/text_arch/program/planning/startup.cpp:1388-1422`:

- It calls `dflash_graph_profiles(...)` and `graph_topology_allowance(..., 64 MiB per topology
  class)`. For DFlash2, that helper currently emits six `topology_class` values (one per frontier
  band), so allowance = 6×64 + 8 MiB = 392 MiB.
- But `graphs.cpp:611-619` collapses `finish_profiles[*].topology_class = 0` when `!mtp`; the
  actual captured family is `speculative_finish_graphs` with topology class
  `0*max_concurrency + batch -1` — i.e. **one executable topology per batch** (C1: 1 class with
  6 profiles; C4: 4 classes with 24 profiles). `forward_profiles`/six forward classes are not
  captured for DFlash2 at all (only finish). So the 6-class ×64 MiB formula is counting the wrong
  thing; its comment about `+100.1 MiB` measured for a whole family is stale relative to the
  current six-profile Finish family.
- The measured family cost also has a large one-time part + per-batch growth: ~548–555 MiB at C1
  (1 batch topology), ~595–628 MiB at C4 (4 batch topologies). That is ~24 MiB per extra batch
  topology after a ~550 MiB baseline, plus capture/module overhead. Current reserve is nearly
  160–240 MiB too low.

Fix plan (after token; no default change):
1. Re-measure capture growth across C1, C2, C4, C8 (and maybe 8k/114k context once) with the fixed
   graph arm to fit a conservative allowance; do not hard-code only the C1/C4 points. A provisional
   formula that covers all task123 observed values with small margin is
   `allowance = 576 MiB + 24 MiB * (max_concurrency - 1)` → C1 576, C4 648 MiB (C1 max observed
   554.5, C4 max 628.4). **This is provisional** until C2/C8 measured and must be checked against
   the actual `graph_prepare_increment_bytes` accounting.
2. Update `startup.cpp` DFlash2 branch to charge this measured Finish-family envelope (and keep
   the ordinary-fallback/additional `12 MiB * max_concurrency` allowance separate), replacing the
   stale per-forward-class formula/comment. Because graph_allowance is part of
   `device_reservation_bytes`, the capacity planner will then reserve the 0.55–0.63 GiB instead of
   spending startup/KV headroom on it; confirm 262k KV capacity and near-tier pool still fit.
3. Alternative if reserving +~250 MiB is unacceptable: reduce actual captured memory by capturing
   fewer frontier bands/profiles or otherwise shrinking the Finish family; that needs its own A/B
   and is not a quick fix. First correct the accounting; then decide with measured capacity.
4. Validate: `[graph] capture measured <= allowance` for C1/C4/C8, no WDDM governor, free memory
   matches expectation, 24-id/PPL gates unchanged.

## 4. Validation sequence after lead grants token

1. Confirm teardown root cause with a debugger/crash dump; implement worker shutdown/join; repeat
   graph bench C1 k1..7 + C4 k1..4 → all exit code 0. Test graceful server stop and `ninfer.exe`
   CLI exit. No default changes.
2. Instrument `spec_verify_device_prepare`/`admit_seed`; implement batched/async seed copies with
   single sync; measure again. Then (if needed) per-layer seat upload service profiling/A-B.
   Re-run C1 k1..7 bench at 4k/32k/80k and natural server A/B vs current eager.
3. Update DFlash2 capture allowance per measurements; verify C1/C4/C8 capture ≤ allowance, no WDDM
   governor, exact outputs.
4. Re-A/B C1 k1..7 and C4 k1..7. Note current seat guard permits captured C4 only k1..4
   (`(k+1)*4*8 <=164`; k5..7 require 192/224/256 seats and will stay eager). C4 exactness needs a
   deterministic driver: task123's task54 concurrency-4 harness produced different hashes even
   between two eager-only repeats, so its hashes cannot gate graph exactness until the harness /
   cache reuse is controlled (disable LMCache/prefix reuse, check generated IDs per request, or use
   a deterministic single-request-per-run test). C1 hash/acceptance was exact and remains the
   primary exactness gate.
5. Run 24-id/PPL gates for q4native/precision/e2 and compare to final7 baseline; confirm default
   no-spec behavior untouched. If all pass and graph now wins, report recommended opt-in/default
   change for lead approval only — do not change defaults or release artifacts in this task.

## Key source anchors

- `ffn.cpp:5789-5870` `spec_verify_device_prepare` (per-round prep; loops every stream), `:1884`
  `admit_seed` unconditional `cudaStreamSynchronize(nullptr)`, `:2317-2445` seat upload service,
  `:1498-1504` leaked singleton, `:2487-2512` graph worker thread creation,
  `:2263-2305` graph service loop.
- `decode.cpp:2143-2158` Finish graph selection/pre-stage, `:2268-2333` host draft wait + PLE
  staging (graph-only), `:2288-2306` `pre_pin_qsa_verify` graph-only.
- `expert_stream.cpp:984-1110` `split_seat_host_upload_layer`, `:1048` side-stream host sync.
- `graphs.cpp:611-619` DFlash2 finish topology collapse, `:851-886` six-profile per-batch capture,
  `:1373-1422` startup graph allowance (stale 64 MiB/topology formula).
- `docs/maintainer/task57-device-verify-p2.md:203-290` prior measured per-layer upload service
  cost and graph performance; `:291-340` pre-task116 k3/k6 wins (not valid post-task116).
- `.temp/task123/PHASE_A_REPORT.md`, `phaseA_summary.json`, `t123_*` logs for the task123 A/B.
