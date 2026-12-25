# graph-recovery — safe decode-graph recapture after startup QSA / StateImage resize

Date: 2026-12-25. Base HEAD: `b90a13591` (follow-up to task140's eager fallback caveat).

## Problem

Default-on StateImage elasticity + LMCache v2 at startup (q4native tuned C4, graphs ON):

- The serve warmup's first pending request enters the admission-pre StateImage grow.
  It releases the whole-step decode graphs, shrinks the QSA stream slots (three times,
  49152 -> 42212 -> 35272 -> 28332) and grows the StateImage base slots 1 -> 2 -> 3 -> 4.
- `Program::recapture_decode_graphs_for_memory()` previously captured without rebuilding the
  permanent host-leg expert partition, while `pivot_partition()`'s fast path validates the cached
  `static_set_` against the current seat table.  After the graph dry-run seat churn / idle resize
  it reported `[pivot] permanent partition no longer intact; refusing the host-leg form`.
- The resulting dynamic split path executes a route read-back with
  `cudaStreamSynchronize()` inside capture (`ffn.cpp fetch_ids_only`), which fails with
  `cudaErrorStreamCaptureUnsupported`.
- HEAD's interim guard (`disable_decode_graph_recapture()` after QSA/StateImage resize) made the
  fallback safe but permanent: live decode stayed eager (~21-24 tok/s vs ~65 with graphs).
- A second, independent recapture fault: the old recapture temporarily turned the loop bypass off
  to record the T>=2 ordinary family.  At WDDM idle/shutdown time the startup capture had run
  under T1 bypass, and a batched recurrent pass has no loop-pass bindings outside a real request,
  so the dry run threw `loop: a batched recurrent pass is missing active bindings`.

## Fix (no commit; files below)

- `src/models/common/text_arch/program/program.cpp`
  - `recapture_decode_graphs_for_memory()` rebuilds the permanent host-leg partition
    (`repivot_experts_for_decode`) **before** `prepare_graphs()`, so the warm capture round takes
    the resident host-leg form instead of the synchronising dynamic split path.
  - It rebuilds the partition again **after** the capture: the verify-admission dry runs churn the
    device seat list, so the pre-capture install is no longer the seat-plan complement.  The next
    request (including a cached prefix with a 2..4-token prefill tail that takes the host-leg
    `validate/ensure` fast path without resetting the pivot) then sees a real installed partition.
  - It no longer flips the loop bypass for capture.  Recapture now records exactly the families the
    live schedule had before the resize (startup does the same: T1 bypass -> ordinary family=0,
    speculative finish family captured; explicit T>=2 loop switch releases graphs by design).
  - The "already captured" early return checks all graph families (ordinary and speculative), and
    the success line reports ordinary + speculative family counts.
- `src/models/common/text_arch/program/program.h` — updated recapture contract comment.
- `src/runtime/engine/engine_core.h`
  - `resize_qsa_stream_capacity_checked()` and the admission-pre StateImage grow now call
    `recapture_decode_graphs_for_memory()` after the resize instead of
    `disable_decode_graph_recapture()`.  The one-way disable remains only for the vision
    static-seat replan path (`resize_expert_pool_with_static_replan`), which is documented unsafe.
- `src/models/common/text_arch/program/graphs.cpp`
  - Capture uses up to `min(max_concurrency, free device state slots)` images instead of demanding
    `max_concurrency` free slots: runtime recapture after requests can have retained checkpoints
    occupying slots (this previously threw `bad allocation`).
  - An RAII guard releases the reserved capture StateImage handles on an exception path so a
    failed recapture cannot leak the device state budget and starve request admission.
- `docs/maintainer/graph-recovery-startup-recapture.md` — this record.

## Evidence (build-win, tuned q4native C4, default env; no `--no-cuda-graph`)

Startup only (new process each probe):

- HEAD before fix: ready 13.78 s; 3 admission-pre grows 1->4 with QSA 49152->28332, graphs
  released and never recaptured; WDDM inactive, free 1357.3 MiB.
- Fixed: ready 11.6-13.6 s; same 3 grows + QSA 49152->28332, each followed by
  `[wddm-governor] decode graphs recaptured ... (ordinary graph families=0, speculative families=6)`;
  no `permanent partition`, no `falling back to the dynamic split path`, no `cudaError*`/FATAL;
  WDDM inactive `wddm-governor enter=0`, free ~1141-1284 MiB.

Short chat probe (`fix3_chat`, sequential, 210/379-token prompts, 32-128 output, max concurrency 4):

- decode **112.1 / 101.8 / 77.5 / 103.3 tok/s** (was ~21-24 eager in task140 live);
  TTFT 438 ms / 1.2 s / 1.1 s / 1.0 s (cached prefix after the first);
- `NINFER_SPEC_ROUND_TIMING=1`: **118/118** DFlash2 finish rounds `graph=1`;
- no recapture failure, no fatal marker, WDDM enter 0.

C=4 4x2k default burst gate (graphs ON, fresh prompts per process):

- run `fix3_gate`: ready 12.19 s; cold TTFT 4.06/6.72/9.53/5.29 s, warm
  3.41/0.46/0.16/0.46 s (3/4 cache hits; p0 missed), peak cold 3 / warm 3; WDDM inactive
  `wddm_enters=0`, free 1140.9 MiB; 3 recaptures, 0 failures, 0 fatal.
- run `fix3_gate2`: ready 11.86 s; cold 4.67/6.09/3.50/7.97 s, warm 0.15/0.41/3.29/0.41 s
  (3/4 hits; p3 missed), peak cold 4 / warm 3; WDDM inactive, free 1084.1 MiB.
- earlier `fix2_gate2` (same fix): warm 0.70/0.70/0.70/0.15 s, 4/4 hits, peak 4, WDDM inactive.
- The 4-prompt warm-hit shortfall is not caused by graphs: two `--no-cuda-graph` runs on the same
  binary produced 4/4 and 1/4 warm hits (warm TTFT 1.06/1.06/1.06/0.24 s and
  3.40/5.05/0.20/6.36 s), both WDDM inactive, no failures.  It is state-slot retention variance.

Manual StateImage shrink/grow with graphs ON (`POST /control/state-image-slots` 2 -> 1 -> 4):

- all three HTTP 200; per-resize recapture plus admission-pre regrow recaptures all succeeded
  (0 recapture failures, 0 fatal), WDDM inactive, all 64/64 finish rounds `graph=1`,
  decode 84.5 / 87.3 / 87.9 tok/s.

Commands: builds and GPU runs used the shared `.temp/task131/resource_gate.py` lock; artifacts are under
`.temp/graph-recovery/` (`graph_on_gate.py`, `chat_probe.py`, `manual_resize_probe.py`, `runs/`).
No live process was restarted and no commit was made.

## Residual

- Startup with loop adapter T1 bypass captures only the DFlash2 Finish family (ordinary=0), as
  before the regression.  An explicit T>=2 loop switch still releases graphs itself.
- The vision-triggered static-seat replan keeps its one-way eager fallback (known illegal-address
  history); this change does not re-enable that recapture.
- Capture KV address-space handles are still not exception-guarded (only the StateImage capture
  handles are); a failed recapture can still leave KV address-space allocations behind.
