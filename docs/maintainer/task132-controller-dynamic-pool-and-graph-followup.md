# task132 — controller-driven expert pool, and separate prefill / DFlash2-graph follow-up

Date: 2026-12-25. Corrects the task131 wording that EC15700/17000 should be made a default tier.
The policy is **controller-driven**, not a static EC. Live was stopped for the GPU smoke window and
restored from final7 on PID 79864 (`/health` ok).

## 1. What the controller already owns, and what was not wired

- `PolicyController::SlowPoolDial` (`expert_path_control.h:490-701`) grows the pool by 512 MiB on a
  60 s window (30 s in Performance) when measured miss cost is positive and tps is healthy; Stable
  never grows. The direction is applied by the engine worker through `param_bus` -> idle contract
  -> `ModelInstance::resize_expert_pool` (`engine_core.h:2865-2935`).
- The engine worker advertised a hard-coded `hi=19456 MiB` for `expert_pool_mb`
  (`engine_core.h:4578-4588`), while the actual VMM reservation made at construction is
  `capacity_limit` in `ModelInstance` (`model_instance.cpp:587`). With the tuned initial EC14900
  (`[ctl] ... attached at 14800 MiB`), the actual ceiling is **15999 MiB**, so the dial can grow
  15312, 15824 and be clamped at 15999; EC17000 is not reachable by that pool. This is a memory
  geometry fact, not a reason to hard-code a larger EC in the console.
- WDDM pressure was not a PolicyController input. The worker could park a grow while the governor
  wanted memory back; in loop mode the dialect could keep Auto/Performance active under pressure.
  The governor's shrink also bypassed the dial's ledger/epoch.
- **Downward shrink remains structurally blocked for q4native**: `adaptive_pool_floor_mib()` returns
  the current capacity for non-precision variants, because the static host seat plan (11040 seats)
  cannot simply be resized. Live logs show `capacity=14800 floor=14800 ... cannot shrink further`.
  A true downward dynamic range needs a static-seat replan/repivot (reuse
  `reclaim_expert_pool_for_vision`'s path) plus gates; this task did not fake that.

## 2. Controller wiring patch (in source, not yet a live release)

`.temp/task132/controller-pool/01-pool-controller-wiring.patch` was applied to HEAD
`ef3803e56`:

- expose the actual aligned VMM ceiling (`ModelInstance::expert_pool_limit()`) and attach the
  `expert_pool_mb` row with that hi, not 19456;
- feed WDDM pressure/free samples into `PolicyController` (`observe_device_pressure`);
  Auto grows on miss cost at 60 s, Performance at 30 s, Stable does not grow, all modes keep the
  governor's safety shrink;
- refuse/cancel a parked grow while pressure is active; after a WDDM shrink reset the dial epoch
  and record the step in the bus ledger so the next grow is judged on a fresh observation;
- add a host-only `test_param_bus.cpp` case for dynamic range, pressure gating, shrink epoch and
  the three mode rules. The C++ test target is not configured in `build-win`; the patch compiled
  through `ninfer_bench` and a C1 smoke run passed, but the new test executable was not run here.

The optional console patch (`02-console-initial-not-tier.patch`, initial EC14000 for all auto-safe
bands) was **not applied**: with the controller wiring, the measured-safe EC14900 start already
has a 14800→15999 MiB growth range. Lowering the start is a separate risk/benefit decision, not a
hardcoded answer.

Smoke evidence (`t132_controller_smoke`, C1 4K warm1 reps1): prefill 1933.5 tok/s, decode 121.53,
total 2.773 s, rc0; startup now logs
`[ctl] expert pool dial attached at 14800 MiB (ceiling 15999 MiB)`.

QSA follow-up from the same audit: `NINFER_QSA_STREAM_SLOTS` and host-tier window are still
construction-time allocations, and the console preset's `NINFER_QSA_HOST_TIER_WINDOW=524288` can
bypass the policy cap. Real pressure-driven QSA resizing needs a runtime reserve/setter; it is not
a ParamBus fake dial.

## 3. DFlash2 graph专项 follow-up

Task131's positive opt-in path remains: `NINFER_POOL_NODE_FUSE=1` + `NINFER_MTP_GRAPH_ROUND=1` for
MTP. For DFlash2, the next attempt was to move the unfused shared-expert gate/up/SiLU/down before
the seat-upload wait (`NINFER_SPEC_SHARED_EARLY=1`, `.temp/task132/dflash-graph/`). It compiled and
ran, but **regressed** the controlled arms:

- C1 graph+fuse: decode 118.22 vs 122.1 tok/s before, total 2.904 vs 2.693 s;
- C4 graph+fuse: prefill 629 vs 715 tok/s, decode 70.95 vs 77.43, total 9.44 vs 9.71 s (mixed,
  not a net gain).
The patch was reverted and is not in source. The remaining gap is still the per-layer device-side
admit/seat/mirror/doorbell path plus the graph-vs-eager C4 bench difference (graph 77.4 decode /
9.71 s vs eager 86.2 / 8.94 s); node fusion is a gain inside the graph, not yet enough to make the
Finish graph a default.

## 4. Prefill专项 follow-up (separate from EC policy)

The task131/132 audits confirm the 4K first chunk is the issue, not steady-state: QSA op time is
0.07–0.21 ms/layer, DFlash feature copy 0.02 ms, drafter context ~0.1 ms/256 rows; ~1.5 s is
FFN/expert-stream route-union -> seat/upload/ensure/alias. C4's 4×1024 merged passes remain slower
than the steady state (passes 1.85/2.32/1.90/1.29 s) and must be profiled separately.

A proposed host-tier per-layer union prewarm (`NINFER_PREFILL_UNION_PREWARM`) is documented in
`.temp/task132/prefill/` but not applied: it first needs the `NINFER_PREFILL_GPU=1
NINFER_STAGE_TIMING=1 NINFER_PREFILL_TIMING=1 NINFER_SPLIT_TIMING=1` run to distinguish host-tier
SSD fill from PCIe alias reads, and any prewarm must be wired to the controller's hot-set state
rather than become another static default.

## 5. Deliverable state

- Source HEAD after this task: controller wiring in `expert_path_control.h`, `engine_core.h`,
  `model_instance.cpp/h`, and the added test case; task131 node fusion / MTP round remain opt-in.
- Build `build-win/bench/ninfer_bench.exe` compiled with the controller patch after reverting the
  failed shared-early experiment. `ninfer-serve`/release/live remain the confirmed final7 binaries.
- Live restored: PID 79864, `/health` ok, tuned EC14900 / six Finish envs absent / pack-block graph
  captured; resource gate log contains all builds and GPU runs serialized.

## 6. Stage-2 follow-up (still same day, after the user asked to continue all tracks)

### Controller shrink, gated

The q4native downward-shrink patch (`03-q4native-wddm-shrink.patch`) was applied: a WDDM shrink
now walks the same static-seat replan/repivot path as the vision reclaim instead of refusing at
`floor=current_mb`; static host-in-flight leases refuse before mutation. It has a real cost/risk:
the first static replan leaves decode eager, and changing the pool geometry can change greedy
results. It is therefore gated behind **`NINFER_WDDM_STATIC_REPLAN=1`** (default off) until a
WDDM-pressure + exactness gate is run. The compiled build has the gate; the ungated experiment
was never left live. QSA window/slots remain construction-time allocations; the reviewed
`04-qsa-window-controller.patch` (remove the 524288 env bypass so policy cap applies) and the
console initial-EC change were not applied without their own GPU gates.

### DFlash2 batch-1 Finish policy

`proposed-finish-batch1.patch` is in source: default `NINFER_DFLASH2_FINISH_BATCH_MAX=1`, `0=all`.
It captures only batch-1 profiles (C4: 6 profiles / 1 topology / 640 MiB allowance instead of 24 /
4 / 736), logs `[spec-finish] batch_limit=1 ... captured_batches=1`; wider batches log one fallback
and take eager Finish with no graph reload. C1 graph behavior is unchanged. The controlled C4
bench with graph env + fuse was still slower than eager (prefill 613.8 vs 706.3 tok/s, decode
79.0 vs 86.2, total 10.05 vs 8.94 s), because the captured graph's memory/shape changes prefill even
though batch4 is eager. So this policy is a building block for a C1/single-active-request recipe,
not a default for the C4 live engine.

### Shared-expert early and skip-host-fill A/B were negative

- `NINFER_SPEC_SHARED_EARLY=1` did not reduce graph time (C1 decode 118.22 vs 122.1; C4 mixed);
  the patch was reverted and is not in source.
- `NINFER_PREFILL_SKIP_HOST_FILL=1` on q4native was slower: C1 4K 1946 vs ~2028 tok/s baseline,
  C4 667 vs 706. The Qwen4Exp-only +25% result does not transfer; not adopted.
- `NINFER_PREFILL_UNION_PREWARM` remains only a proposed patch (host-tier per-layer union from
  the previous prompt, controller/adaptive gate); it has not been built or run. The first required
  measurement is still `NINFER_PREFILL_GPU=1 NINFER_STAGE_TIMING=1 NINFER_PREFILL_TIMING=1
  NINFER_SPLIT_TIMING=1` to determine whether first-chunk cost is host-tier fill or device alias.

Live after the stage-2 window is the unchanged final7 release on PID 14480 (`/health` ok);
`build-win` has the gated controller/batch1 changes for the next validation window.
