# task126 implementation + validation report (2026-12-25)

**Commit:** `e02f46a5f7e9aaaa5a6346e057c76c0971c30720`
(`fix(graph): join doorbell workers and budget DFlash2 Finish captures (task126)`)
Branch `qsa-host-tier-batch-pager`, worktree clean, no defaults/release changes in this commit.
Live engine was stopped by lead before validation; console PID 18940 was left running. No ninfer
processes remain at handoff; GPU free ~22.7 GiB.

**Recommendation: keep the DFlash2 Finish graph OFF by default and off in the release7 launch.**
Teardown and memory-budget fixes work, and the performance path improved, but the graph is not a
consistent win: C1 natural server mostly wins (5/7), C1 bench still loses k3-7, and C4 bench loses
every k. Ship the fixes under the existing opt-in gate if desired; do not enable the six graph envs
for the production launch.

## 1. Root causes (from CPU/source audit; see REPORT.md for detail)

1. **Teardown `0xC0000005`:** `CpuDoorbellRuntime::instance()` is deliberately leaked, but its
   `graph_service_` and `seat_upload_thread_` loops had no stop/join. `seat_upload_streams_` stores
   raw `ExpertStream*` (ffn.cpp) and `graph_jobs_` holds Program-owned pointers. `ninfer_bench`
   destroyed Program/ExpertStream while those threads were alive; all 11 task123 graph bench arms
   died with 0xC0000005 after writing results (eager arms rc0).
2. **Performance:** captured Finish uses the old device-only admit/seat/upload path; task116's new
   eager verify gets `wide_step`/`seat_window` route-union install and does not host-wait a
   per-layer upload side stream. `spec_verify_device_prepare()` ran once per round and:
   - called `admit_seed` for all ~40 streams; every call did `cudaStreamSynchronize(nullptr)` after
     local-vector H2D copies (40 whole-device syncs + 120 H2D copies per round);
   - called `ensure()` for all 40 text streams, each `pivot_partition()` fast path validating the
     permanent partition across ALL registered streams (O(streams^2) per round; measured ~2 ms/round).
   - graph-only host costs also include `dflash_draft_handoff->ready.synchronize()` before PLE
     staging and `pre_pin_qsa_verify`; captured devices also use the CPU-doorbell upload service
     whose per-layer `split_seat_host_upload_layer()` host-syncs `side_stream` (task57 measured this
     as the large old cost; it remains for any remaining correctness margin).
   - Profile count is not per-k: all k get six frontier profiles; C1 has one topology/6 profiles,
     C4 four/24 profiles (graphs.cpp collapses finish topology_class to 0). Active 4k frontier stays
     in one band, so no per-k profile switching/update.
3. **Capture memory:** `startup.cpp` charged six `dflash_graph_profiles` topology classes × 64 MiB
   + 8 = **392 MiB**, but actual Finish capture has one executable topology per batch and measured
   up to **695 MiB at C4**, **742.3 MiB at C8**. The formula was stale/mismatched; capture growth
   exceeded the plan reservation by 154–236 MiB.

## 2. Code changes (6 files, commit e02f46a5f)

### A. Lifecycle / teardown fix
- `ffn.cpp` `CpuDoorbellRuntime`:
  - `graph_service_loop` and `seat_upload_loop` now test `graph_workers_stop_`.
  - `ensure_graph_workers()` (restartable) and `stop_graph_workers()` added.
  - Stop path sets stop, joins both graph workers, clears `seat_upload_streams_`, clears
    `seat_upload_previous_`, clears `graph_jobs_`, resets `graph_last_wanted_`, zeroes
    `graph_ring_` and `seat_mirror_` mapped state; worker start preserved buffers and can restart
    through `instance()` for a later Engine in the same process.
  - fixed an unrelated indentation of `seat_upload_streams_.assign(...)` while editing.
- `ffn.h`: declares `shutdown_cpu_doorbell_graph_workers() noexcept`.
- `ffn.cpp` bottom: wrapper calls `CpuDoorbellRuntime::shutdown_graph_workers_if_created()`.
- `runtime/engine/model_instance.cpp` ModelInstance destructor: calls shutdown after existing
  prefetch queue release and **before any member destruction**.

**Validation:** all C1 k1-7 graph bench arms (7), C4 k1-7 graph arms (7), C1/C2/C4/C8 memory graph
arms and final C1 bench metrics all returned **rc 0**. Previously every graph bench arm crashed
with 0xC0000005. A graceful `ninfer-serve` graph k3 run with `CTRL_BREAK_EVENT` (not
`TerminateProcess`) completed and returned **rc 0** (`t126_srv_grace_graph_k3.json`, ok=True,
accepted 142/339). This is the strongest teardown evidence.

### B. Performance changes
- `admit_seed()` now takes optional `copy_stream` and `synchronize`; staging moved from local
  vectors to persistent per-layer/per-run `PinnedHostBuffer`s; H2D copies use the passed stream.
  `spec_verify_device_prepare()` queues all 40 seeds on `device.stream` and does **one**
  `cudaStreamSynchronize(stream)` (with sync on error path if some copies were already staged).
- `ExpertStream::rebase_host_leg_partition()` added. `spec_verify_device_prepare()` now calls
  `ensure(nullptr, top_k, 1, stream)` only for the first host-leg stream (its pivot validation
  walks all registered streams), then uses the cheap rebase (plus `decode_step_=true`,
  `last_cost_=StepCost{}`) for the other text streams. Draft-block stream still gets its own
  `ensure(..., zero_routes)`.
- New `NINFER_POOL_UPLOAD_TIMING` report:
  `[poolupload-prepare] call=... streams=40 per-round ms=... (resync1 ... ensure ... resync2 ...
  seed ... sync ...)`; existing `[poolupload-svc-layer]` remains.
- `t126_graph_k3_timing2.out` (pre-single-ensure) normal rounds: prepare ~2.95–3.04 ms,
  ensure ~1.94–1.99 ms, seed ~0.71–0.82 ms, sync ~0.004–0.03 ms.
  After single-ensure optimization (`t126_graph_k3_v2_timing.out`): prepare ~1.27–1.45 ms,
  ensure ~0.21 ms, seed ~0.80–0.95 ms, resyncs ~0.25 ms, sync ~0.004 ms.
- C1 k3 clean graph: before single-ensure optimization 103.09 tok/s, after 109.28 tok/s
  (eager 114.51 same run); relative gap narrowed from -9.1% (task123) to about -4.6%.
- Optional `NINFER_POOL_DONE_DEVICE=1` was tried on k3: 106.16 tok/s vs 109.28 regular, so the
  default side-stream host sync remains. Side-stream sync was not removed; see backlog.

### C. Measured capture allowance fix
`src/models/common/text_arch/program/planning/startup.cpp` DFlash2 branch now charges:
`640 MiB + 32 MiB * (max_concurrency - 1)` → **640 / 672 / 736 / 864 MiB** for C1/C2/C4/C8.
Comment records the measured envelope and the structural topology mistake.

Final-build measurements (actual `[graph] capture measured`):
| config | captured | allowance | margin |
|---|---:|---:|---:|
| C1 k3 | +472.6 MiB | 640 | 167.4 |
| C2 k3 | +316.4 MiB | 672 | 355.6 |
| C4 k1 | +588.3 MiB | 736 | 147.7 |
| C8 k3 | +764.0 MiB | 864 | 100.0 |

Historical max observed over task126 runs: C1 554.5, C2 412.0, C4 **695.0** (k1 before final
margin raise), C8 742.3. The new formula covers all observed maxima with 41–360 MiB margin.
C8 test required test-only `NINFER_STATE_IMAGE_DEVICE_SLOTS=8` (near4 sets 4; otherwise startup
correctly refuses 8 lanes). No `[wddm-governor] enter` in task126 graph runs; minfree C8 ~286 MiB
during capture is low and C8 is not a normal release configuration. Capture measurement is noisy
(driver/allocator/backing state), so use measured maximum rather than a single delta.

## 3. Validation numbers

### C1 bench 4k (optimized code matrix — before final margin constant and decode_step_=true patch;
### same execution path; files `t126v2_*`)

| k | eager tok/s | graph tok/s | delta | acceptance e/g |
|---:|---:|---:|---:|---:|
| 1 | 74.7 | 77.2 | +3.3% | 31/31 equal |
| 2 | 89.9 | 92.2 | +2.6% | 40/40 equal |
| 3 | 116.1 | 111.6 | -3.9% | 46/46 equal |
| 4 | 122.4 | 118.4 | -3.3% | 49/49 equal |
| 5 | 132.0 | 128.3 | -2.8% | 51/51 equal |
| 6 | 144.2 | 137.6 | -4.6% | 53/53 equal |
| 7 | 136.1 | 131.5 | -3.4% | 53/53 equal |

All 14 arms rc0. C1 bench rounds matched for every k. Before fix task123 C1 loss was up to -9.1%;
now k1/k2 win and k3-7 lose only 2.8–4.6%, but still not a full bench win.

### C1 natural server (final build e02f46a5f) — exact hash/acceptance + decode

| k | hash equal | accepted/total e/g | eager dec | graph dec | delta | eager wall | graph wall |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 1 | yes | 103/151 both | 74.3 | 82.8 | +11.4% | 4.76 | 4.54 |
| 2 | yes | 146/217 both | 101.0 | 108.7 | +7.6% | 4.18 | 3.82 |
| 3 | yes | 142/339 both | 87.4 | 90.0 | +3.0% | 4.37 | 4.25 |
| 4 | yes | 142/451 both | 84.5 | 80.0 | -5.3% | 4.44 | 4.52 |
| 5 | yes | 68/225 both | 94.4 | 90.9 | -3.7% | 2.62 | 2.50 |
| 6 | yes | 74/258 both | 91.8 | 100.7 | +9.7% | 2.68 | 2.48 |
| 7 | yes | 68/315 both | 88.6 | 88.2 | -0.5% | 2.67 | 2.54 |

Hashes matched for all seven (same as task123 goldens: ae13e3e8064f8a71, 2b67e3d032c98ec9,
2c517c121b315c20, 96475b5d9c09b7ef, e20003ade6e4253b, acf2262d4b574bc3, e20003ade6e4253b).
Files `.temp/task54/t126_final_srv_{eager,graph}_k*.json`. Natural server wins 5/7 decode and
wall mostly faster; k4 still loses 5.3%, k5 3.7%, k7 flat. This is a real improvement over task123
(k2 +6, k3 -10, k4 -11, k6 -2.8, k7 -7.3 then).

### C4 bench near4 (optimized code matrix `t126v2_c4_*`, all rc0)

| k | eager | graph | delta | acceptance e/g | rounds e/g | profiles captured |
|---:|---:|---:|---:|---|---|---:|
| 1 | 54.7 | 50.5 | -7.7% | 125/128 both | 128/128 | 24 |
| 2 | 64.4 | 54.5 | -15.5% | 165/178 vs 164/176 | 89/88 | 24 |
| 3 | 73.7 | 65.6 | -11.1% | 184/204 both | 68/68 | 24 |
| 4 | 82.9 | 75.9 | -8.4% | 200/216 both | 56/56 | 24 |
| 5 | 90.3 | 88.8 | -1.6% | 207/225 vs 206/230 | 45/46 | 18 |
| 6 | 91.8 | 73.8 | -19.6% | 212/254 both | 44/44 | 12 |
| 7 | 99.4 | 79.7 | -19.8% | 219/247 both | 37/37 | 12 |

C4 remains a clear regression. k5–7 only capture a subset of batches because the seat guard
(columns/topk vs capacity): their graph arm mixes captured and eager rounds, so they are not a
full graph result. C4 acceptance mismatch at k2/k5 and round-count difference is consistent with
the known concurrent harness nondeterminism (task123 even two eager-only repeats differed); no
C4 hash exactness claim can be made from task54 concurrency4 until a deterministic harness exists.
Graph is not approved for C4 by performance regardless.

### Exit codes / teardown / memory
- All task126 C1 k1-7 + C4 k1-7 bench eager/graph matrix arms returned rc0; all final
  memory-validation graph runs returned rc0.
- Graceful server CTRL_BREAK graph k3 rc0, ok=True, accepted 142/339.
- Capture under allowance for all final C1/C2/C4/C8 runs; no WDDM governor entered (C4 matrix and
  final memory tail checked). GPU left free; no ninfer processes.

### 24-id / PPL gates (clean env, current build)
- q4native: 24-id rc0 exact `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`; PPL rc0 exact `0.161607 / 1.175399` (1441 scored).
- precision: 24-id rc0 exact `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`; PPL rc0 exact `0.163670 / 1.177825`.
- e2: PPL rc0 exact `0.161579 / 1.175366`; 24-id first invocation returned `0xC0000005` after
  printing all output (`t126_gate_24id_e2.log`), then two clean reruns returned rc0 with exact
  golden ids `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`
  (`t126_gate_24id_e2_rerun.log`, `..._rerun2.log`). This e2 invocation does not use the graph
  env; the transient exit crash is recorded as a residual flake/risk, not reproduced on rerun.
  Files `.temp/task126/t126_gate_*.log`, `t126_variant_gates.json`.

## 4. What is still not fixed / backlog for task127 performance handoff

1. **Graph still not a consistent win.** Natural server improved to 5/7 wins, bench only k1/k2.
   Remaining per-round cost after optimization is about:
   - C1 k1 -0.86 ms, k2 -0.77 ms (wins), k3 +1.31, k4 +1.19, k5 +1.09, k6 +1.95, k7 +1.49 ms.
   - C4 k1 +0.80, k2 +2.11, k3 +1.73, k4 +1.49, k5 +0.18 (partial), k6 +3.81, k7 +4.27 ms.
2. **Remaining prepare cost (~1.3 ms/round):** seed ~0.8–0.95 ms (40 layers ×3 H2D copies and
   shadow rebuild), resync1+2 ~0.25 ms, ensure ~0.21 ms. Candidate next steps: one contiguous
   persistent pinned staging allocation + one H2D per layer (or batched H2D across layers);
   avoid rebuilding `admit_shadow_`/local vectors every round unless `NINFER_POOL_ADMIT_CHECK` is
   enabled; skip the second `resync_split_set_from_seats()` when the ensure was the already-built
   fast path (ensure did not move seats; ~0.12 ms). Measure with `NINFER_POOL_UPLOAD_TIMING`.
3. **Side-stream upload service remains on the graph critical path.** `split_seat_host_upload_layer`
   still does per-layer `cudaStreamSynchronize(side_stream)` (~0.20–0.56 ms/layer in k3,
   `poolupload-svc-layer`; early rounds worst, tail ~0.1 ms). `NINFER_POOL_DONE_DEVICE=1` measured
   slower (106.2 vs109.3 tok/s) and was not adopted. Need a better device-completion / overlap path
   or per-layer upload prefetch; likely main C4 gap after prepare optimization.
4. **Other graph-only fixed costs not yet profiled/removed:** `dflash_draft_handoff->ready.synchronize`
   before PLE staging, host `ple->stage().begin` and `pre_pin_qsa_verify`; graph launch count is
   likely not the issue, but add per-round timing before touching.
5. **C4 concurrency exactness harness** remains nondeterministic even eager; create deterministic
   driver (disable prefix/LMCache reuse, per-request generated-id comparison, repeated eager
   baseline) before any C4 exactness gate. C4 k5–7 partial capture guard is a feature/backlog item.
6. **C8 is not a normal release config:** 8 lanes required test-only `NINFER_STATE_IMAGE_DEVICE_SLOTS=8`;
   minfree ~286 MiB during capture; no WDDM entry recorded in final run but risky. Raising graph
   allowance also changes planning reservation (device_reservation_bytes); pool remained 19680
   hosts in C1 checks, but capacity impact should be rechecked before any default change.
7. **e2 24id transient exit crash** (one in three invocations; no graph env) needs separate watch.
   The task126 shutdown fix was validated only for graph-enabled bench/server paths; if the e2
   crash reproduces, capture a dump and determine whether it shares any teardown issue.
8. **Decode graph unit test target** `ninfer_decode_graph_test` failed to link in this build with
   existing unresolved `ninfer_layer_gpu_report` (unrelated to task126); planning unit test passes.
   Tests run: `ninfer_joint_planning_test` (`ok`, rc0); `ninfer_decode_graph_test` target build
   failed at link as above.

## 5. Release guidance (for release-final)

- Use commit `e02f46a5f7e9aaaa5a6346e057c76c0971c30720` if updating the release with task126 fixes.
- **Do not enable the Finish graph for the release7 abliterated launch.** Leave the six envs off;
  do not pass `--eager` change defaults; no flag needed for default eager behavior.
- Optional experimental flags if explicitly testing graph: `NINFER_SPEC_GRAPH=1`,
  `NINFER_CPU_DOORBELL=1`, `NINFER_CPU_DOORBELL_GRAPH=1`, `NINFER_POOL_ADMIT=1`,
  `NINFER_POOL_SEAT=1`, `NINFER_POOL_UPLOAD=1` (and omit `--eager`). Not recommended for C4/live.
- Rebuild all apps from this commit (`ninfer_bench`, `ninfer-serve`, `ninfer`,
  `ninfer-perplexity`); release-final handles manifest/SHA/docs/restart. Runtime remains default
  DFlash2 eager k4 / 262k / C4 / vision as currently configured; graph envs must not be present.
- Evidence paths: `.temp/task126/IMPLEMENTATION_AND_VALIDATION.md` (this file),
  `.temp/task126/REPORT.md` (root-cause audit), `FINAL_REPORT` handoff data,
  `.temp/task126/t126v2_*` bench matrices, `.temp/task126/t126_final_mem_*` memory runs,
  `.temp/task54/t126_final_srv_*`, `.temp/task54/t126_srv_grace_graph_k3.json`,
  `.temp/task126/t126_gate_*`.
