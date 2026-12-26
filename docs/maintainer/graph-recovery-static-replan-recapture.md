# graph-recovery — static-host-seat replan recapture (WDDM shrink / 147k prompt)

Date: 2026-12-26. Follows `graph-recovery-startup-recapture.md` and the WDDM pressure-recovery
work on the same day.

## Problem

A 147k-token prompt on the default tuned C4 live engine tripped the WDDM governor:

```
expert_pool shrink 14463 -> 13950
[vision-reclaim] expert pool ... static_host_seats=replanned, graphs=eager
  (recapture disabled after static replan)
```

`ModelInstance::resize_expert_pool_with_static_replan()` called
`program->disable_decode_graph_recapture()`. That was the last one-way recapture gate (task111,
introduced when an earlier recapture after static replan faulted); it made decode permanently
eager after every WDDM shrink (observed 10 tok/s, host 100%) and also skipped
`apply_pending_vision_recapture()`.

Re-enabling recapture after real traffic exposed a second failure (forced_wddm_1):
`decode graph recapture failed: text/layers/3 verify columns=13: kv stream host tier:
window-release event wait failed` → `CUDA cleanup failed during cudaStreamEndCapture(discard):
cudaErrorStreamCaptureInvalidated`. After a 133k prompt the QSA host-tier working window
(32,768 blocks) held the request's pinned blocks; the capture dry run pins representative verify
prefixes through that tier, so with no free slot it called `pin_blocks()`'s eviction path, which
calls `wait_window_release()` (cudaEventQuery/Synchronize) — illegal while a stream is capturing.
The failed capture then leaked the capture KV execution-row leases/address spaces, so the next
request failed binding with `Paged KV execution row is already bound` (worker death, later 503).

## Fix

- `src/ops/softmax_attention/qsa/kv_stream_host_tier.{h,cpp}`:
  new idle-only `KvStreamHostTier::drop_window_mappings()` — `flush_all()` (the pinned window may
  be the only up-to-date copy: copy every mapped slot to backing), `reset()` (clear slot table /
  window map / pinned count / release event pending), `publish_mapping()`, and bump
  `qsa_host_tier_window_epoch()` so incremental host-pin caches reset.
- `src/models/common/text_arch/state/qsa_stream_runtime.{h,cpp}`:
  `QsaStreamRuntime::drop_host_tier_window_mappings()` loops the tiered layers.
- `src/models/common/text_arch/program/program.cpp`:
  `Program::recapture_decode_graphs_for_memory()` (device already synchronized at entry) flushes
  and drops the QSA host-tier window mappings before `prepare_graphs()`. A recapture dry run now
  sees the same empty window as the startup capture, for every caller (static-replan shrink,
  release pool/QSA regrow, vision deferred recapture, adaptive hot set). No EngineCore ordering
  change was needed; normal request-time eviction still waits safely outside capture.
- `src/models/common/text_arch/program/graphs.cpp`: a failed recapture no longer poisons the
  worker: RAII `CaptureKVGuard` deactivates/releases the capture KV address spaces and their
  execution-row leases on exception (the `Paged KV execution row is already bound` cause); a
  `CaptureAbortGuard` aborts the open PLE capture window and restores the capture-only
  `window_capture` / `ple_window_preset` flags on unwind. The earlier capture-StateImage handle
  guard remains.
- `src/runtime/engine/model_instance.{h,cpp}`: `resize_expert_pool_with_static_replan()` no longer
  calls `disable_decode_graph_recapture()`. It takes `recapture_decode_graphs` (true only on a
  caller-proven idle contract: `resize_expert_pool(..., allow_graph_release=true)`); after the
  replan + repivot it calls `Program::recapture_decode_graphs_for_memory()` and sets
  `expert_pool_pinned = graphed`. `reclaim_expert_pool_for_vision()` keeps the flag false
  (binding path can hold live StateImages; a capture dry run zeroes them) and EngineCore's
  existing deferred idle `apply_pending_vision_recapture()` call now actually recaptures because
  the `target == before` early branch repivots + recaptures instead of returning.
  Log: `graphs=recaptured | eager (recapture failed) | eager (recapture deferred to idle) |
  none (no whole-step families)`.

## Evidence (build-win unified tree, tuned q4native C4, graphs ON, live stopped)

`forced_wddm_2` (forced low=1000 / high=1300, 600,000 chars = 133,378-token prompt):

- ready 14.55 s; shrink 14463→13438: `static_host_seats=replanned, graphs=recaptured`; recovery
  regrow 13438→14464: `graphs=recaptured`; 5 recaptures all
  `decode graphs recaptured ... speculative families=6`; recapture failures 0, fatal markers 0,
  no window-release / captureInvalidated / IllegalAddress / 503; after0/after1 HTTP 200.
- decode before 60.0, after0 51.6, after1 58.8 tok/s; spec finish rounds 53/53 `graph=1`.

`wddm_147k` (default low=700 / high=1000, 146,711-token prompt):

- WDDM enter at free 635.7 MiB → shrink 14463→13950 with
  `static_host_seats=replanned, graphs=recaptured`; recovery pool 13951→14464 `graphs=recaptured`;
  QSA slots 24576→28332 restored. 7 recaptures all succeeded; 0 failures/fatal; no 503.
- control after recovery: `recovery_pending=false, pool_restores=1, qsa_restores=1,
  graph_restores=0`. `graph_restores` counts only the dedicated fallback recapture path in
  `engine_core.h`; here the graphs were recaptured by the static-replan/QSA-restore paths, so the
  telemetry counter stays 0 (known follow-up; correctness unaffected).
- decode before 60.8, after release 62.3 then 67.5 tok/s; 85/85 finish rounds `graph=1`.

Logs: `.temp/graph-recovery/{forced_wddm_2.out,runs/forced_wddm_2,wddm_147k.out,runs/wddm_147k}`.
No commit made; live was not restarted by this work.
