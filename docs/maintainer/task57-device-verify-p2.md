# task-57 — P0 guard + P2 device-only verify placement (working notes)

> **Status at final5 HEAD (`9fc7ef42f`, 2026-12-23):** P0/P0d guard fixes
> (`07ad89498`, `0cfd84dbb`, `709c5cfcb`, `8b706780d`) and **only the P2 sizing
> groundwork** (`9fc7ef42f`) are committed. The full P2 device-only verify integration
> gates in this document are **not implemented and not claimed**; no speculative graph
> is enabled. `task65` (`ae1f4ab81`, vision-span checkpoint reuse after QSA streamed-row
> snapshot fix) is independent of this P2 work.
>
> **P2 stage (2026-12-23, this worktree):** the capture scaffolding from `14c6193aa` is
> restored WITHOUT its host-leg wide-verify hunks (the ~3x regression cause), and the
> device-only verify placement path is implemented (split_moe_ffn admit/seat/expand →
> mask-and3-after-seat → masked routed_swiglu, host pre-stage that arms the permanent
> partition and seeds `CpuDoorbellRuntime::admit_seed` for all routed streams incl. the
> MTP draft block). **DFlash2 k12 C1 near-tier graph is captured and replayed** and matches
> eager exactly (same content hash, same accepted count), but it is **slower than eager**
> at that geometry (details and numbers in "P2 stage result" at the end of this file).
> C4 / MTP are not yet validated.

## P0 validated baseline (commit 709c5cfcb, P0d 8b706780d on top)

- `VerificationPassScope` marks the target-verify rectangle and the MTP alignment block;
  `ExpertStream::host_leg_decode` refuses wide verify (and `draft_block_` streams). Ordinary C4
  decode keeps the host-leg fast path (same column count as k3 verify, so the phase flag, not the
  column count, is the discriminator).
- The fused MTP draft block has its own `ExpertStream::draft_block_` flag (routed_moe with
  `layer == nullopt`). It is excluded from the permanent host-leg pivot (`pivot_partition` filters
  it), its `host_leg_decode` always returns false, and `ffn()`'s routed split path sets
  `MtpDraftBlockScope` while executing it.
- The q4native+MTP profile (120 banks) is extended by the last complete layer's same-role rows to
  the 123-bank seat plan at startup and (task-60) at vision reclaim.
- P0d hardening: `pivot_partition()` calls `cache_->wait_for_progress(stream)` and
  `cudaStreamSynchronize(stream)` before `pivot_install()` rewrites pool sets. Motivation: a rare
  (`1/3` reported by c1 once, not reproducible in 18 P0c + 10 P0d short MTP runs) warmup crash
  right after the first post-prefill pivot could be an in-flight prefill upload writing into a
  just-reassigned slot. Keep the hardening; do not claim it is proven to be that race's cause.

## P2 goal

Capture a whole speculative verify family (DFlash2 Finish / MTP Round) without the permanent
host-leg partition (which reads the host alias through PCIe for wide verify and regressed ~3x on
near tier), and without any host readback/ensure inside the capture.

The fast eager verify path is the split path's dynamic placement: route ids are read back on the
host, `ensure_split` selects the pool window and `prepare` uploads the missing experts. A whole
token graph cannot include those waits.

### Existing device-only prototype to extend

`CpuDoorbellRuntime` (`ffn.cpp`, ~1717+) already has per (layer, run) device state:

- `ops::moe_pool_admit`: advances the wanted set from GPU router ids.
- `ops::moe_pool_seat`: assigns pool slots/free list and emits placement.
- `ExpertStream::expand_split_from_device`: rewrites mask/offsets in the captured stream.
- `moe_pool_seat_publish_mirror` + `seat_upload_loop` + `split_seat_host_upload`: the mapped seat
  mirror and CPU upload service; a `moe_doorbell_graph_wait` node keeps the GEMM on the stream
  until the uploaded slot is done.
- Currently reachable only from the O1/doorbell capture branch (`ffn.cpp` ~3260-3291) and seeded
  only after an eager `ensure_split` when `graph_doorbell_on && columns == 1`.

### P2 first change (groundwork, this commit)

`AdmitLayer`/`seat_mirror_` were sized for 32 route ids and 40 layer slots. A verify rectangle
routes `top_k * columns` ids (k12 C4 = 8 * 52 = 416; a future C8 k12 = 832), and the fused MTP
draft block is the 41st layer slot (banks 120-122). We raised the fixed cap to 1024 ids and 41
slots (`kAdmitLayerSlots`, `kAdmitMaxIds`), including the seat mirror words
(`2624 + kAdmitMaxIds`), the mirror count (`41 * 3`), default `NINFER_POOL_SEAT_LAYERS` and
`seat_upload_streams_`. This is inert for the existing columns==1 prototype; it removes the
hard limits that would silently truncate a verify round's routes or skip MTP's draft banks.

## Required P2 integration gates (not yet implemented)

1. Enter the device-placement path for verify (`verification_pass()`), for `columns > 1`, with
   no host readback/ensure: use device admit/seat + mirror upload and a masked `routed_swiglu`
   with the refreshed `and3` masks. Recompute the mask **after** admit/seat (the current
   `mask_span` and3 is captured before `admit_launch`; do not rely on the stale mask).
2. Seed the admit state for the actual verify route shape on the host outside capture, and for
   every layer including the MTP draft block (`draft_block()` banks). Upload capacity and the
   doorbell work-ring must cover the verify miss set; do not silently drop a route.
3. MTP draft streams use `planned_tier` lazy `static_set_` after a pivot; the device path must
   keep the MTP banks' admission/seat state consistent with the text layers' permanent partition
   (or run the draft block through its own device placement).
4. Fallback at a round boundary if the ring/slots cannot cover the verify width; no mid-capture
   fallback. Verify exact acceptance/token content against eager, then 24-id/PPL gates.
5. Memory: the admission state grows by ~0.5 MB and the seat mirrors to ~1.8 MB; negligible
   against the expert pool, but verify must not allocate per-round device state or use host alias.

## Validation order after P2 code

- 4000/32 k3 MTP C1 eager: stable (10/10 after P0d); 13500/256 dec 52.1, acc 54.5% (P0d).
- DFlash2 eager C1 13500/256 dec 77.2, acc 16.8% (P0d); k12 columns13 stays on the split path.
- Then dev-only prototype: single layer admission/seat unit check vs eager masks; then DFlash2
  Finish capture C1/C4, MTP Round capture C1; compare acceptance and content hashes.

## P2 stage result (2026-12-23)

### What was restored / added

- Capture scaffolding from `14c6193aa` (no host-leg wide-verify hunks): PLE verify pre-stage
  (`ple_window_preset`), `stage_spec_ple_window`/`release_spec_ple_window` in graphs.cpp,
  `commit_verify_capture` + `finish_verify_after_graph` in ple_state, DFlash2 Forward/Finish
  phase split (draft eager / Finish verify+accept captured), MTP Round-only capture, host QSA
  metadata mirrors + pre-pin, PLE step scratch caching up to 16 tokens, DFlash Finish per-batch
  one-profile topology classes, graph prepare/warm for the spec families.
- Model gate is **opt-in**: `NINFER_SPEC_GRAPH=1` is only honoured together with
  `NINFER_CPU_DOORBELL=1 NINFER_CPU_DOORBELL_GRAPH=1 NINFER_POOL_ADMIT=1 NINFER_POOL_SEAT=1
  NINFER_POOL_UPLOAD=1` (`spec_verify_device_env_ready()` in layer_capture.h). Without the full
  set the pre-P2 eager gate applies unchanged.
- Device-only verify placement (task-57 P2):
  - `SpecVerifyGraphScope` marks a captured/replayed DFlash2 Finish or MTP Round body.
  - `split_moe_ffn` verify branch (scoped to `verification_pass()` / `mtp_draft_block()`):
    `CpuDoorbellRuntime::admit_launch(layer, stream, routes.ids, top_k*columns, stream)` →
    `moe_split_mask_and3` on the REFRESHED device masks → masked `routed_swiglu`
    (`MaskOnes`, AddResidual). The split artifact's shared expert stays in its own pair applied
    after the routed term (same as the eager split form; `fused_shared()` is only for fused
    artifacts).
  - Host pre-stage `spec_verify_device_prepare(parameters, stream)` (outside any capture, per
    graph launch): per text-layer stream `ensure(nullptr, top_k, 1, stream)` arms the permanent
    partition (host_leg pivot); the fused MTP draft block arms its `planned_tier` static set
    with a synthetic host route list; then per stream `resync_split_set_from_seats()` and
    `admit_seed(gate bank, stream)` for all routed streams (draft banks 120-122 included).
  - `spec_verify_device_columns_covered`: a batch is captured only when every routed stream's
    per-bank seat capacity covers the worst-case distinct count
    (`min(top_k * columns, count)`). Uncovered batches are NOT captured and `decode.cpp`
    checks `covers()` before installing: the round boundary falls back to the eager body.
  - `admit_seed` returns validity; seat mirror id cap raised from 32 to max_ids (1024) in
    `moe_pool_seat_mirror_kernel` and in `split_seat_host_upload`.
  - Seat upload completion: the async side-stream `moe_doorbell_signal` completion write to the
    mapped done word was NOT observed by the captured `moe_doorbell_graph_wait` kernel - the
    first replay hung after the service thread had uploaded all 3 runs of layer 0. The service
    thread now synchronises the side stream and raises done_gen on the host (the O1 prototype's
    proven form); `NINFER_POOL_VERIFY=1` still adds the byte-validation pass.

### Measurements (build-win, same harness .temp/task54/task54_run.py, EC14900/slots49152/state1, 13500 chars / 256 new, C1)

| arm | decode tok/s | TTFT s | wall s | accepted | content sha16 |
|---|---|---|---|---|---|
| DFlash2 k12 EAGER (`--no-cuda-graph`) | 81.7 | 1.296 | 4.49 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| DFlash2 k12 GRAPH (NINFER_SPEC_GRAPH=1 + doorbell/admit/seat/upload) | 66.5 | 1.297 | 5.21 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |

- Correctness: graph and eager produced the same content hash and the same acceptance at C1
  (also a 4k/32 C1 smoke: 21/91, hash b3d665a7f4abcfc1 both arms).
- The graph arm is SLOWER than eager: the device admission set is the 164-seat per-bank core,
  while a k12 C1 verify routes 104 values (distinct ~90+) per layer per round, so the admit
  kernel evicts ~50 core members a layer every round and the next round wants many of them
  again. 415,146 expert uploads over the run (10680 service calls with uploaded>0). That churn
  costs more than the graph saves. This is a negative result for the current admission design,
  not a measurement of the graph floor.
- `[graph] speculative family captured: backend=dflash2 mode=finish(verify+accept)
  batch_profiles=1 profiles=6` ; capture measured ~+484..516 MiB (planned allowance 392 MiB).
- C4: k12 width 52 columns needs 256 (min(8*52,256)) seats but the per-bank capacity is 164 ->
  `spec_verify_device_columns_covered` refuses batches 2..4, only batch 1 is captured, and a
  C4 round (batch=4) falls back to eager by `covers()`. A C4 graph arm is therefore the eager
  body today (not measured as a graph arm).
- MTP k3: not yet run after this stage (next).

### Additional arms (same build/harness, 13500 chars / 256 new, near geometry)

C1 (EC14900/slots49152/state1):
| arm | decode tok/s | TTFT s | wall s | accepted | sha16 |
|---|---|---|---|---|---|
| A no-spec + normal CUDA graph (host-leg graph) | 73.9 | 1.410 | 4.90 | n/a | a8bbefed690109cf |
| B DFlash2 k12 EAGER | 81.7 | 1.296 | 4.49 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| C DFlash2 k12 GRAPH | 66.5 | 1.297 | 5.21 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| D MTP k3 EAGER | 51.7 | 2.527 | 7.50 | 158/290 (54.5%) | f3b6713c263e4b9e |
| E MTP k3 GRAPH | FAILED to become ready | | | | |

C4 (4 concurrent prompts):
| arm | wall s | per-request decode tok/s | TTFT s (requests) |
|---|---|---|---|
| A no-spec + graph | 14.61 | 74.3, 123.6, 109.2, 68.4 | 1.33, 10.84, 8.35, 6.03 |
| B DFlash2 k12 EAGER | 17.41 | 73.3, 83.0, 81.6, 78.9 | 14.14, 6.24, 10.51, 1.46 |
| C DFlash2 k12 GRAPH env | 20.58 | 65.5, 67.5, 59.4, 63.8 | 1.35, 6.62, 17.38, 11.81 |
| D MTP k3 EAGER | 25.22 | 50.9, 71.5, 72.0, 46.4 | 2.58, 19.69, 15.38, 10.76 |
| E MTP k3 GRAPH | FAILED to become ready | | |

- C4 DFlash2 "GRAPH" is NOT a graph arm for the batch-4 rounds: `spec_verify_device_columns_covered`
  refused batches 2..4 at capture ("batch=2 verify width=26 exceeds the device placement seat
  capacity ... batch=4 verify width=52 ..."), only batch 1 (6 frontier profiles) was captured.
  `covers()` therefore sends a 4-lane round to the eager body. The 20.58 s wall is the eager body
  plus any 1-lane graph rounds in between (which are slower, see C1). Content hashes of the 4
  prompts are identical to eager (aeaae1a5e66a10e6, 92e671caf29c8293, b05c439c86987ef7,
  c06e80a560658feb) and acceptance per prompt is identical.
- MTP k3 GRAPH C1: capture succeeded ("backend=mtp mode=round batch_profiles=1 profiles=8"),
  warmup ran graph rounds; after the warmup the next post-prefill re-pivot occurred
  ("[pivot] streams=40 pool=21640 host=9080 uploads=6221") and the following round died with
  `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure: unspecified launch
  failure` (device.cu:201). Reproduced in 3 runs (2 C1 short, 1 with upload trace: the last
  service activity was the MTP draft-block mirrors idx 120-122, gen 9, mvalues=8, uploaded=8;
  the crash follows the draft block's device-placement body). Not fixed.
- MTP k3 GRAPH C4: capture/startup dies earlier with
  `FATAL server failed during startup | hc_mix: invalid tensor shape or dtype` (before listening).
  This looks like the batch>1 MTP warm/capture path, not the verify placement (MTP eager C4 works).
- So E is not measured: no MTP graph numbers exist; MTP eager C1/C4 are the reference numbers.
- Files: `H:\dshworkfiles\...` not used for results; all runs are in `.temp/task54/`
  (`t57_p2_*.json/.err/.out`) with guard records in `.temp/task57/guard_p2_*.json`; summary in
  `.temp/task57/p2_summary.json`. Runner for the no-spec arm (task54_run refuses --spec none with
  --draft-tokens): `.temp/task57/task57_run_nospec.py` (copy of task54_run with the draft-token
  flag conditional).
- All runs used `bench_mutex.py` + `bench_guard.py --min-free-mb 6000 --start-min-free-mb 16000`.
  No build ran concurrently with a GPU run.

## P2b follow-up (2026-12-23, same worktree)

### What changed

- **Layer-batched seat upload** (`CpuDoorbellRuntime::seat_upload_loop` +
  `ExpertStream::split_seat_host_upload_layer`): the three run mirrors of one layer are serviced in
  ONE `prepare` / `wait_for_progress` / stream-sync turn (the loop requires all three gens equal as
  the layer-ready barrier); the host raises one layer done word (the gate run's
  `kSeatMirrorDoneWord`) that all three captured wait kernels observe. Previously one service call
  per (layer, run) paid three host round trips per layer on the GPU critical path. The old per-run
  `split_seat_host_upload` (only called from that loop) is removed.
- **Admission kernel fast path** (`moe_pool_admit_kernel`): the per-bank decision runs from shared
  memory (the block stages set / chosen / route ids in parallel and writes back in parallel) and
  the victim test uses a routed-id bitmap built from this step's ids (O(1) per candidate) instead
  of rescanning the route list per candidate. Decisions unchanged.
- Diagnostic only (env-gated, inert): `NINFER_POOL_UPLOAD_TIMING` prints per-layer service phases
  and actual cache uploads; `NINFER_POOL_UPLOAD_TRACE` now prints one line per layer.
  `NINFER_SPEC_GRAPH` gating unchanged.

### What the cost actually is

- The P2 note's "415,146 expert uploads" was `keys.size()` on the per-(layer, run) trace (the
  routed keys the service *names*), not transfers. Instrumenting `cache_->last_uploaded()` over a
  C1 graph run: **~34,996 actually-uploaded expert images vs ~35,633 for eager** - the two paths
  move the same volume. Admission churn is not what makes the graph slower.
- Per-layer service time (`NINFER_POOL_UPLOAD_TIMING`, layer-batched, EC14900 C1): ~1.09 s over the
  run - `cudaStreamSynchronize(side_stream)` ~0.77 s, `wait_for_progress` ~0.29 s, `prepare` ~0.01 s,
  restore/keys/sort ~0.01 s. The ~5.6 missing experts/layer copies sit on the critical path and the
  host blocks on them; the eager body queues the same copies on a side stream and does not
  host-wait (its `wait_for_progress` only queues stream waits).
- Ablations (diagnostic envs, removed from the committed tree): skipping the captured upload wait
  gave **91.5 tok/s**; skipping the admit kernel (which also empties the upload list via stale ids)
  gave 94.5 tok/s. So the current graph body can run at >90 tok/s; the upload wait is the gap.
- Tried again to make the completion device-side so the host need not block: a side-stream
  completion kernel writing the mapped done word, also with a system-scope `ld.acquire.sys` load
  in the wait kernel. Replay hangs at layer 0 both times; the upload watchdog shows the copy
  stream's turn events and `consumer_event` pending and a staging slab still collecting - the
  cache's copy pipeline does not drain without the host `cudaStreamSynchronize(consumer)`. Not
  fixed; host sync kept.

### Numbers (build-win/apps/ninfer-serve.exe at this commit, same harness, EC14900 / slots49152 / state1, 13500 chars / 256 new)

C1:

| arm | decode tok/s | TTFT s | wall s | accepted | sha16 |
|---|---|---|---|---|---|
| A no-spec + CUDA graph | 70.4 | 1.176 | 4.84 | n/a | a8bbefed690109cf |
| B DFlash2 k12 EAGER | 78.8 | 1.382 | 4.66 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| C DFlash2 k12 GRAPH | 71.7 | 1.269 / 1.364 | 4.89 / 5.02 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| D MTP k3 EAGER | 51.7 (P2, path unchanged) | 2.527 | 7.50 | 158/290 (54.5%) | f3b6713c263e4b9e |
| E MTP k3 GRAPH | not ready (post-pivot launch failure, below) | | | | |

- C1 graph: 71.7 tok/s in two consecutive runs (P2: 66.5); content hash and acceptance identical
  to eager. Within this build's matrix: +1.8% vs no-spec (70.4), -9% vs eager (78.8). Run-to-run
  spread on this box is ~4% (P2 runs: no-spec 73.9, eager 81.7). So the graph arm is now **at
  no-spec parity and still below eager**; it does not reliably beat either.

C4 (same build):

| arm | wall s | per-request decode tok/s |
|---|---|---|
| A no-spec + graph | 15.66 | 62.8, 117.5, 106.4, 70.2 |
| B DFlash2 k12 EAGER | 17.96 | 75.6, 78.4, 78.5, 72.2 |
| C DFlash2 k12 GRAPH env | 20.34 | 60.8, 67.5, 67.9, 70.6 |
| D MTP k3 EAGER | 25.22 (P2) | 50.9, 71.5, 72.0, 46.4 |
| E MTP k3 GRAPH | not ready | |

- C4 graph hashes equal eager's exactly (aeaae1a5e66a10e6, 92e671caf29c8293, b05c439c86987ef7,
  c06e80a560658feb) and the per-prompt acceptance sets are identical.
- C4 graph still captures only batch 1: the same three refusals ("batch=2/3/4 verify width=26/39/52
  exceeds the device placement seat capacity") remain, so a 4-lane round runs the eager body. The
  20.34 s is the eager body plus 1-lane graph rounds; still slower than eager C4.
- EC side experiment (not the standard context): with `--ec 16000` (the tuned value; the spec
  runner's auto-safe had lowered it to 14900) graph 73.9, eager 80.8, **no-spec 93.7** tok/s: pool
  capacity (~176 vs 164 seats/bank) dominates no-spec decode. `--ec 16800` triggers the WDDM
  governor (TTFT 2.6 s, 62.1 tok/s). Not adopted; recorded as the capacity bound.
- MTP k3 GRAPH C1 with this build: still not ready. Capture + warmup graph rounds succeed, then the
  post-prefill re-pivot ("[pivot] streams=40 pool=21640 host=9080 uploads=6221") is followed by
  `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure` (device.cu:201).
  MTP k3 GRAPH C4: still `FATAL server failed during startup | hc_mix: invalid tensor shape or
  dtype`. Both unchanged; no MTP graph numbers exist.
- Gates on this build (clean env): 24-id ids match the golden sequence; PPL 0.161607 / 1.175399
  match (`gates_p2b.json`, `gate24_p2b.log`, `gateppl_p2b.log`; `ninfer-perplexity.exe` rebuilt).
- Files: `.temp/task54/t57_p2b_final_*.json/.err/.out`, probes `t57_p2b_graph_*_c1.*`; guards
  `.temp/task57/guard_p2b_*.json`; gate JSON `.temp/task54/gates_p2b.json`; summary
  `.temp/task57/p2b_summary.json`. All runs under bench_mutex + guard(6000/16000); no concurrent
  build/GPU.

## P2c (2026-12-23): smaller draft widths make the speculative graph a win; device completion found

No default changed. Same build/harness/context (EC14900, slots49152, state1, 13500 chars / 256
new). Speculative graph stays opt-in (`NINFER_SPEC_GRAPH=1` + the doorbell/admit/seat/upload env).

### DFlash2 k3 / k6 graph arms

C1:

| arm | decode tok/s | TTFT s | wall s | accepted | sha16 |
|---|---|---|---|---|---|
| A no-spec + CUDA graph | 70.4 | 1.176 | 4.84 | n/a | a8bbefed690109cf |
| B DFlash2 k12 EAGER | 78.8 | 1.382 | 4.66 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| C DFlash2 k12 GRAPH | 71.7 | 1.269 | 4.89 | 168/1002 (16.8%) | aeaae1a5e66a10e6 |
| B DFlash2 k3 EAGER | 49.4 | 1.256 | 6.47 | 151/311 (48.6%) | 98e931a7f28774ed |
| C DFlash2 k3 GRAPH | **93.4** | 1.417 | 4.21 | 151/311 (48.6%) | 98e931a7f28774ed |
| B DFlash2 k6 EAGER | 38.1 | 1.287 | 8.02 | 157/584 (26.9%) | f039c95befba5a50 |
| C DFlash2 k6 GRAPH | **80.2** | 1.227 | 4.45 | 157/584 (26.9%) | f039c95befba5a50 |
| D MTP k3 EAGER | 51.7 (P2) | 2.527 | 7.50 | 158/290 (54.5%) | f3b6713c263e4b9e |
| E MTP k3 GRAPH | not ready | | | | |

C4 (4 concurrent prompts):

| arm | wall s | per-request decode tok/s | captured batch profiles |
|---|---|---|---|
| A no-spec + graph | 15.66 | 62.8, 117.5, 106.4, 70.2 | n/a |
| B DFlash2 k12 EAGER | 17.96 | 75.6, 78.4, 78.5, 72.2 | n/a |
| C DFlash2 k12 GRAPH | 20.34 | 60.8, 67.5, 67.9, 70.6 | 1 only (batches 2-4 refused) |
| B DFlash2 k3 EAGER | 19.08 | 49.2, 88.2, 49.4, 82.5 | n/a |
| C DFlash2 k3 GRAPH | **14.17** | 91.9, 82.6, 95.0, 95.6 | all 4 (`batch_profiles=4 profiles=24`) |
| B DFlash2 k6 EAGER | 23.19 | 75.5, 62.7, 37.8, 38.2 | n/a |
| C DFlash2 k6 GRAPH | **15.01** | 79.8, 100.6, 75.4, 87.4 | 4 profiles; batches 3/4 refused |
| D MTP k3 EAGER | 25.22 (P2) | 50.9, 71.5, 72.0, 46.4 | n/a |
| E MTP k3 GRAPH | not ready | | |

- Correctness: graph hashes equal eager's exactly in every arm (C1 k3 `98e931a7f28774ed`; C4 k3
  `98e931a7f28774ed, f5d75d149cadeb30, 7895439d1785561c, 0ba54aaffe51e769`; C1 k6
  `f039c95befba5a50`; C4 k6 `f039c95befba5a50, dfe704b6c65c812d, 3493d040b8a8347b, 9658a48d02daa41f`)
  and the per-prompt acceptance counts are identical.
- The graph pays roughly one fixed per-verify-round cost independent of the draft width; eager's
  per-round host cost dominates when the round is short, so the smaller widths are where the graph
  wins: **k3 C1 93.4 vs no-spec 70.4 = +32.7%** (vs eager +89%); **k6 C1 80.2 vs no-spec 70.4 =
  +13.9%** (vs eager +110%). C4: **k3 graph 14.17 s vs no-spec 15.66 s = 9.5% less wall** (vs eager
  −25.7%); **k6 graph 15.01 s vs no-spec 15.66 s = 4.1% less wall** (vs eager −35.3%). k12 stays
  +1.8% over no-spec C1 / −9% vs eager C1 and −28% wall vs no-spec C4.
- k3 C4 fits the device seat capacity (batch 4 verify width 16 columns → 128 values ≤ 164 seats),
  hence all four batch profiles capture. k6 batch 3 (width 21 → 168 values) and batch 4 (28 → 224)
  are refused by `spec_verify_device_columns_covered` and run eagerly; k12 batches 2-4 refuse.

### Device completion (no host sync) — found, correct, but not faster

- `NINFER_POOL_DONE_DEVICE=1` (opt-in, default off): the captured wait's done word is raised by
  `cuStreamWriteValue32` on the seat-upload stream after the copies (`moe_doorbell_stream_write`),
  the service thread no longer calls `cudaStreamSynchronize` and the host does not write the word.
  Verified exact on k12 C1: accepted 168/1002, sha `aeaae1a5e66a10e6`, served.
- A **kernel** writing the mapped-pinned done word is NOT observable by the captured wait kernel
  (tried volatile, `ld.acquire.sys`, `ld.global.cv`; even with a host sync before the kernel), so
  the P2 hang was the device write visibility, not the copy pipeline. The stream memory write is
  the primitive that works. The cache-volatile load was much slower for the host-write path
  (67.0 vs 69.8-71.7 tok/s), so the wait kernel is back to its plain volatile load.
- Speed with device completion: 68.2 (async staging on) / 66.3 / 68.0 tok/s vs 69.8-71.7 with the
  host sync. **No gain (slightly worse)** → the host sync was not what limits the k12 graph; the
  copies themselves stay on the critical path. The skip-wait ablation (91.5) remains the ceiling.
  Default stays host sync + host write; the device path is env-gated.

### C4 capacity 256: bound

- pool seats: EC14900 → 19680 (164/bank, complement 92); EC16000 → 21240 (177/bank);
  EC16800 → 22200 (185/bank) and the WDDM governor fires (TTFT 2.6 s, 62.1 tok/s). total ids are
  30720 (120 banks × 256).
- **Corrected pool math (P2d).** The earlier 23.1 GiB figure multiplied an average slot cost by
  all 30720 ids. The engine's own numbers: DFlash (120 banks) has a uniform 768 KiB slot
  (`[budget] ... slot 768 KiB`, `[pool]` not printed because the layout is homogeneous) → all
  30720 seats = 30720 × 768 KiB = **22.5 GiB** (`[experts] slot=786432`). The MTP geometry (123
  banks, heterogeneous strides 655360..1179648, `[pool] per-bank layout ... widest stride 1152.0
  KiB`) prints its real sum: `[pool] SUM entry=18.0 GB slots=20.8 GB ratio=1.16` → all 31488 ids
  = **20.8 GiB** (the ~19-20 GiB recollection). Both still exceed what fits: in the C4 run the
  fixed resident memory is weights 2.62 GiB + QSA-streamed 1.42 GiB (1458.1 MiB) + KV pages 1.66
  GiB (C1 1.48) + staging 0.75 GiB + per-bank pool 14.45 GiB (14800 MiB) + workspace; full-fit
  pool 22.5 GiB + ~6.5 GiB fixed ≈ 29 GiB > 24.5 GiB total VRAM → **impossible** for DFlash;
  MTP 20.8 GiB + ~5.8 GiB fixed ≈ 26.6 GiB > 24.5 GiB → also impossible. The max usable pool
  observed
  is EC16000 (177 seats/bank), far short of 256, so the k6/k12 batch-3/4 capture refusal cannot be
  lifted by the seat layout within this budget. (k3 does not need it: 128 ≤ 164.)
- Files: `.temp/task54/t57_p2c_*.json/.err/.out`, guards `.temp/task57/guard_p2c_*.json`.
- Re-verified on the final P2c build (`infer-serve.exe` sha256 `7672733a7adbe68a…`): k3 graph C1
  93.6 tok/s (hash `98e931a7f28774ed`), C4 wall 14.31 s (same four hashes); default (host-sync)
  k12 C1 ~69.8-71.7 tok/s. k3/k6/k12 eager runs and no-spec runs were all on the P2b build, whose
  default path is unchanged by P2c (only the opt-in device-completion branch was added).
- Gates on the final P2c build (clean env, `ninfer.exe` + rebuilt `ninfer-perplexity.exe`):
  24-id ids match golden; PPL 0.161607 / 1.175399 match (`gates_p2c.json`, pass).

## P2d (2026-12-23): MTP k3 graph — batch>1 `hc_mix` shape fixed; C4 reaches post-repivot crash

No default changed; MTP graph still opt-in (same env set).

### Fixed

1. **MTP C4 startup `hc_mix: invalid tensor shape or dtype`** — the alignment draft block's final
   mixer was handed `alignment_hidden` with shape `[hidden, width, batch]` (decode-batch frame) where
   `hc_mix` requires `[hidden, T, 1]`, T = width × batch. Only batch == 1 made the two shapes
   numerically equal (`[2048,4,1]` vs `[2048,4,1]`), which is why the C1 capture worked. The hc path
   of `mtp_forward_core` now passes `mtp_hidden.view({hidden, T})` into `mtp_hc_tail`; the hc_mix
   operand errors also print got/want shapes now. After the fix the MTP round family captures for
   batch 1..3 (`profiles=24` = 3 × 8): **batch 4 is refused** by the coverage guard — draft banks
   120-122 have **106 seats** (`[pool] ... total=31488 pool=21958` = 120 text + 3×106; alignment
   width 16 × top_k 8 = 128 > 106), so batch 4's round runs eagerly by design.
2. **MTP C4 startup `cpu doorbell service failed: routed_swiglu CPU: no A8 kernel for this gate/up
   format`** — the *eager* warm round that `graphs.cpp` runs before capture (batch 1..max_concurrency,
   `run(Round, ..., nullptr)`) ran without `SpecVerifyGraphScope`. The draft block then took the
   ordinary eager split path; a route outside its 106-seat set fell to the CPU half, which has no
   kernel for this format (banks=120,121,122 tokens=1 top_k=8). The MTP eager warm `run` is now
   wrapped in `SpecVerifyGraphScope` (same device-placement branch the capture bakes). No pre-stage
   is needed for that dry run. C1 completes its warm loop either way (fewer draft steps = no miss).
3. Diagnostics: `[cpu-doorbell-fail] cols/tokens/top_k/banks` on the service exception;
   `NINFER_SEAT_DEBUG=1` prints `[admit-seed] layer/run host_set/capacity/seat_count`.

### Still blocked: post-prefill re-pivot launch failure (C1 and, after the warm fix, C4)

- C1: capture + graph warm replays succeed (`backend=mtp mode=round batch_profiles=1 profiles=8`);
  after the request's prefill the first decode round calls `spec_verify_device_prepare` → the
  re-pivot (`[pivot] streams=40 pool=21640 host=9080 uploads=1624`) and the following sync dies:
  `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure` (device.cu:201).
  Unchanged by P2d; reproduced with `NINFER_SEAT_DEBUG=1`: after the re-pivot `admit-seed` for the
  draft block shows `host_set=106 capacity=106 seat_count=106` (so no >capacity set), and the
  text layers seed normally.
- C4 (after fixes 1+2): capture reports the family, engine becomes ready, then the same post-pivot
  point dies — with `CUDA_LAUNCH_BLOCKING=1` the process fast-fails (0xC0000409) right after
  `[layer-graph] enabled=1` with no CUDA message; both C1 and C4 fail on the first decode round
  after the re-pivot. The last upload trace before the crash is draft-block layer_slot 40
  (gen 1..3, mvalues 32 then 8), the same shape as C1's P2 trace.
- Not fixed. Next minimal step: bisect which captured node fails after the re-pivot (e.g.
  `compute-sanitizer` on a single C1 round, or re-capture after the re-pivot then replay to see
  whether the failure is the captured body's baked state or the post-pivot device tables).

### Actual per-bank distinct union (measured, not worst case)

From the eager k12 C4 and k6 C4 runs with `NINFER_SPLIT_LAYER_TRACE=1` (same hashes/acceptance as
graph: the routes are identical), each `[ensure-layer] ... distinct` is the per-bank distinct
union of that step's route ids:

- k12 C4: the verify steps that actually ran were `tokens=13` (13-column, batch 1) — **no 52-column
  (batch 4) verify step occurred in this harness run**, so the guard's 208/256 worst case was not
  exercised. n=13320 bank-steps: min 13, p50 40, p95 56, p99 65, **max 82**, mean 40.1 (values=104).
- k6 C4: verify steps ran `tokens=7`: n=12120, min 11, p50 28, p95 39, p99 45, **max 53**, mean
  28.7 (values=56). (tokens=22 is the 22-token "hi" warmup PLE window, not verify; prefill chunks
  tokens>4000 reach distinct 241.)
- So the observed verify union is far below the worst-case guard (max 82 vs capacity 164 for k12
  batch 1), but the guard is used at capture for widths the runtime did not exercise. **Not
  relaxed**: a device-side runtime check that the admit kernel's set fits/nothing was dropped
  would be needed for safety; the current guard stands.
- Files: `.temp/task54/t57_p2d_*` (incl. `t57_p2d_distinct_eager_k12_c4`, `..._k6_c4`),
  `.temp/task54/t57_p2c_*`, guards `.temp/task57/guard_p2d_*.json`.
- Gates on the P2d build (`ninfer.exe` + rebuilt `ninfer-perplexity.exe`, clean env): 24-id + PPL pass
  (`gates_p2d.json`).

## P2e note: what the worst-case coverage guard actually blocked

- The measured runtime (eager k12 C4 / k6 C4 traces) only ever issued verify steps with `tokens =
  draft_window+1` (13 columns for k12, 7 for k6) — i.e. **batch 1** rounds. No 26/39/52-column
  (batch 2/3/4) verify ran in the harness, so the guard's refusals for those widths blocked only
  profiles the measured workload never selects. The batch-1 profile (13 columns → 104 values ≤ 164)
  is accepted by the guard and is what the measured "k12 C4 graph" arm uses (20.34 s wall vs eager
  17.96 s / no-spec 15.66 s: the graph is used only for the quick batch-1 rounds, and a batch-1
  graph round is 71.7 vs eager 78.8 tok/s — consistent).
- Actual per-bank union (from the same runs' `[ensure-layer] distinct`): k12 tokens=13 n=13320
  max 82 (p95 56, p99 65, mean 40, values=104); k6 tokens=7 n=12120 max 53 (p95 39, p99 45, mean
  28.7). So capacity 164 has headroom for every observed verify union; the worst-case 208/256 was
  never exercised.
- Guard redesign is **not landed**: allowing the actual-union path needs a runtime proof that no
  routed id is dropped. The admit kernel can compute a per-round "routed but not chosen" count and
  write it to a mapped word, but a graph round has already mutated KV/state by the time the round
  boundary can read it; a safe fallback needs the whole-round snapshot/restore + eager replay (the
  O1 path has this only for single-lane non-graph-doorbell steps). Until that exists the worst-case
  guard stays; removing it would turn an overflow into silently missing routes (the masked
  `routed_swiglu` skips mask-0 experts without a host fallback).

## P2f note: MTP post-repivot crash bisect (not fixed)

Localization attempts on MTP k3 C1 graph (same env), all reproduce the crash:

- `NINFER_POOL_SEAT_LAYERS=40` (seat/upload off for the draft block only): still crashes.
- `NINFER_POOL_SEAT_LAYERS=0` (admit only; no seat kernel / mirror / upload): still crashes, so the
  seat/upload path is not the cause. The capture resolves (batch1 profiles=8) in both cases.
- `NINFER_SEAT_DEBUG=1` in `spec_verify_device_prepare`: slot bias/stride are unchanged across all
  9 prepares (bank 0 bias=1000341504 stride=655360 cap=191; draft bank 120 bias=0 stride=1179648
  cap=106, set=106) — so the seat-window/bias hypothesis is ruled out; admit-seed for the draft
  block is host_set=106 == capacity=106 both before and after the re-pivot.
- `compute-sanitizer` is not installed in this CUDA toolkit (v13.5 dirs have none); no sanitizer
  run. `CUDA_LAUNCH_BLOCKING=1` turns the failure into a fast-fail (0xC0000409) right after
  `[layer-graph] enabled=1` with no CUDA message.
- Remaining suspects: captured body state that the post-prefill re-pivot changes outside the seat
  path (host-leg table publication / PLE verify window / draft-block planned-tier state), or a
  stale captured-node parameter. Next step: re-capture the speculative round family after a
  re-pivot (needs a capture entry point from decode) and/or an external sanitizer/driver debugger.
- Probes committed: `ExpertStream::split_slot_bias/stride`, `[spec-prepare]` line behind
  `NINFER_SEAT_DEBUG`.

## P2g: opt-in actual-union capture bound (experiment, not default, not yet runtime-safe)

- `NINFER_SPEC_VERIFY_UNION_BOUND=<n>` caps the per-stream coverage `need` in
  `spec_verify_device_columns_covered` at n (default 0 = the old worst-case guard, unchanged;
  k3/k6 results and hashes unaffected). `NINFER_SPEC_UNION_WATCH=1` prints
  `[spec-union] ... ROUTE-DROPPED values=N` from the seat service loop when a routed id has no
  seat after the seat step (host-side observation only).
- k12 C4 with `--extra-env NINFER_SPEC_VERIFY_UNION_BOUND=96` (+ watch): capture now reports
  `batch_profiles=4 profiles=24` (all four batch profiles; no refusals), run completes, hashes
  identical to eager (aeaae1a5…, 92e671ca…, b05c439c…, c06e80a5…), **no ROUTE-DROPPED lines**
  observed; wall 19.83 s vs 20.34 s for the batch1-only capture (eager 17.96, no-spec 15.66). Still
  slower than eager; the bound only unlocks capture, it does not change the batch1 round cost.
- Safety status: the bound is an explicit opt-in risk acceptance. A device-side "routed but not
  chosen" check and a round snapshot/rollback are still NOT implemented, so an over-capacity
  round would still silently skip a route. Keep default 0; do not ship the bound without that
  validation. MTP k3 with the bound was not re-tested (post-repivot crash unchanged).
- Files: `.temp/task54/t57_p2g_graph_k12_c4_union96.json/.err`,
  `.temp/task57/guard_p2g_graph_k12_c4_union96.json`.

## P2h analysis note (CPU only, GPU token held by controller-wire)

- Failure-mode change since P2b worth noting: the P2b build's MTP k3 C1 graph died after the
  post-prefill re-pivot with `[pivot] ... uploads=6221` then `CUDA_CHECK(cudaStreamSynchronize)
  failed: cudaErrorLaunchFailure` (device.cu:201). After P2d (hc_mix + MTP warm `SpecVerifyGraph`
  scope) the same point shows `[pivot] ... uploads=1624` and a fast-fail `0xC0000409` (no CUDA
  message). The warm-scope change alters the pre-prefill seat state (pivot upload count 6221 ->
  1624), so it may have shifted the symptom; a clean A/B (warm scope on/off) is the next GPU test.
- Other quick tests queued for when the token frees: MTP graph C1 with `--draft 2` (k-dependent?),
  `NINFER_SPEC_VERIFY_UNION_BOUND=96` MTP k3 C4 capture all batches (draft cap 106 >= 96),
  `NINFER_HOST_LEG_PREFILL=1` / `NINFER_QWEN4EXP_LEGACY_STATIC_SEATS=1` (avoid the post-prefill
  re-pivot reset), and a recapture-after-pivot entry point if one can be added cheaply.
- `o1_take_prefill_rearm()` at decode.cpp:1799 re-ensures text streams after
  `spec_verify_device_prepare` (both just rebase when pivot state==2) -- same block exists in the
  DFlash Finish path (2156), which works after prefill.

## P2i: warm-scope A/B (task67 build) and DFlash k12 budget re-read

- MTP k3 C1 graph with `NINFER_MTP_WARM_VERIFY_SCOPE=0` (pre-P2d warm, env gate added):
  capture OK (`backend=mtp mode=round batch_profiles=1 profiles=8`), still dies with rc
  0xC0000409 after the post-prefill re-pivot -> the warm scope change is NOT the cause of the
  fast-fail; resuming MTP later.
- DFlash k12 C1 budget (same P2 builds, EC14900, 13500 chars / 256 new):
  accept 168/1002 (16.8%) -> 1+12*0.168 = 3.0 tokens/round -> ~85 rounds; decode 3.57 s (71.7
  tok/s) -> ~42 ms/round vs eager 3.25 s (78.8) -> 38 ms/round vs no-spec 3.64 s (70.4).
  Upload service total ~1.09 s (0.77 sync + 0.29 wait_for_progress) -> ~13 ms/round; skip-wait
  ablation 91.5 tok/s -> 2.80 s -> ~33 ms/round. So per round: ~33 ms compute+launch, ~9 ms
  upload wait. The k3/k6 arms have smaller verify width (4/7 columns vs 13) and higher accept
  per round (2.46 / 2.61 tokens per round at 93.4 / 80.2 tok/s -> ~26 / ~32 ms per round), so the
  same ~9 ms upload wait is a smaller fraction and the graph's fixed launch saving wins.
  k12's gap vs eager is the upload wait on the critical path (copies ~35k experts ~= eager's
  35.6k); actual-union capture / device completion / larger pool all tried, no net win.
  No new k12 fix landed in this pass.

## P2j: bounded k12 follow-up — partial host-alias / split masked GEMM: no-go (not implemented)

- **Partial host-alias for the actual misses.** After the pivot the text runs hold a fixed host-leg
  partition: pool core 164 + host complement 92 (per 256). In the device-verify path
  `moe_pool_seat_kernel` writes a placement word that encodes only `slot` or
  `kPoolAdmitAbsentSlot` (`moe_expand_expert_placements` would turn
  `kExpertPlacementHost|slot` into mask=1 + host offsets/flags, and `routed_swiglu` can read those
  through the mapped alias). The seat kernel has no host placements, so host-seated non-admitted
  experts get mask 0. Serving misses by alias therefore means NOT admitting them -> the fixed
  pool-core + host-complement partition -> exactly the P0-abandoned wide host-leg verify
  (`host_leg_decode(columns>1)` refused because verify's sparse routes hit PCIe host alias far more
  often and measured ~3x decode regression). Keeping admission AND alias fallback would need host
  placements seeded into the seat kernel/placement word; but the host complement is static while
  device admission churns the core (evicts core members that are not host-seated), so the fraction
  the alias can serve is unstable. Not a bounded change; no-go.
- **Split masked GEMM (resident routes compute while misses upload).** Would need a snapshot of the
  previous round's device mask (`mask_before`), GEMM1 with `mask_before` (no wait), the existing
  upload wait, GEMM2 with `mask_after & ~mask_before` (second AddResidual pass), plus a diff kernel
  and extra mask workspace; all inside the captured body. Ceiling is the skip-wait ablation 91.5
  tok/s -> removing the ~9 ms/round wait gives at best ~78-80 tok/s for k12 (eager 78.8), i.e. a
  win over no-spec 70.4 but only eager parity, with regression risk to k3/k6 (93.4/80.2). Not
  implemented in this pass; remains the only promising k12 lever.
- Recommendation unchanged: DFlash speculative GRAPH default = k3 (93.4, +32.7% vs no-spec) / k6
  (80.2, +13.9%); k12 stays eager/no-spec (graph 71.7).

## P2k: DFlash2 draft-vs-verify phase split measured (eager k12 C1, existing NINFER_DFLASH_PHASE_TIMER)

`NINFER_DFLASH_PHASE_TIMER=<csv>` on eager DFlash2 k12 C1 (13500 chars / 256 new, 88 rounds):
- draft phase (prepare_ragged_prefix + append_context_impl + propose_batch_impl + draft D2H +
  verify-input prep) **mean 1.80 ms/round (4.6%)**, p50 1.68, p95 2.48;
- target verify (36.9 ms mean, p50 35.7, p95 41.1 = **95.2%**);
- accept 0.07 ms (0.2%). Sum 3.41 s = decode time ~3.43 s for 256 tokens (74.7 tok/s).

So the audit premise that the eager draft/context/block/head/selector phase dominates the round
is **not supported on this build**: closing the k12 graph-vs-eager gap (3.57 s vs 3.43 s = ~0.14 s,
~1.6 ms/round) by capturing only the draft phase has a ceiling of ~4.6% (~0.16 s -> ~78 tok/s,
about eager parity), not the ~10% the audit implies. The verify rectangle (incl. its device-seat
upload wait) is 95% of the round. Draft-phase capture (`Forward` is eager, only `Finish` is
captured) is therefore not the main lever; the split masked GEMM / host-alias route (P2j) remains
the only path to a k12 win. No code change in this pass; measurement only.
- Files: `.temp/task54/t57_p2k_phase_eager_k12_c1.*`, `.temp/task54/dflash_phase_eager_k12_c1.csv`,
  guard `.temp/task57/guard_p2k_phase_eager_k12_c1.json`.

## P2l: target-verify internals — eager k3/k6/k12 C1 (NINFER_SPLIT_TIMING + NINFER_DFLASH_PHASE_TIMER)

Per-round phase timer (eager): draft ~1.5-1.8 ms always; accept ~0.07; **verify ms/round is NOT
monotonic in width**: k3 (4 cols) 47.9 ms (p50 53.7), k6 (7 cols) 67.6 ms (p50 65.2), k12 (13
cols) **36.9 ms** (p50 35.7). This matches the observed eager tok/s (k3 49.1, k6 37.2, k12 78.8):
eager k3/k6 are slow per round, not because their verify is wider.

Host-side `[split]` timing over the eager verify rounds (sum / per-round):
- upload wait: k12 0.569 s -> 6.5 ms/round; k6 0.150 s -> 1.5 ms/round; k3 0.156 s -> 1.5 ms/round.
- layout (ensure_split host layout): k12 0.845 s -> 9.6 ms/round; k6 0.344 s -> 3.5; k3 0.353 -> 3.4.
So k12 does have the largest upload wait (matches the graph k12 floor), but its eager verify is
still the cheapest per round -> the k3/k6 eager slowness is the other side of the
`kSplitSetUpdateTokens = 8` split: tokens<=8 (k3=4, k6=7) makes the verify step a *decode* step
(planned/static seat path, host-leg refused, misses to CPU/ensure), while tokens=13 (k12) takes
the seat-window path (capacity=count_=256, `set_resident_experts` window growth) — the same path
that can borrow seats across the stride class. That is why graph k3/k6 win big (they remove the
slow eager decode-step verify path) and k12 does not: its eager verify already uses the dynamic
window, while the device seat path is capped at the fixed per-bank capacity (164) -> more
uploads -> ~6.5 ms/round wait.

Candidate fix (large): give the device verify the same window semantics (allow per-bank seats to
grow across class-mates up to the actual union, or a dynamic capacity) so the k12 device set can
cover 82 with a 256-seat window like eager; or split masked GEMM / host alias (P2j). Not a small
change; default unchanged. Files: t57_p2l_* (.temp/task54), guards guard_p2l_*.

## P2m: MTP "target-verify-only graph, draft eager" split — code facts / plan (not implemented)

- MTP body phases (`mtp.cpp` `mtp_decode_batch_body`): `Forward` = target verify only (returns at
  line ~267); `Round` = verify + accept + alignment/AR draft (what the captured family records);
  `Finish` (neither Forward nor Round) = accept + alignment/AR draft, no verify. decode_mtp_batch
  submits a single `Round` launch only.
- DFlash is split: `Forward` = draft only (returns at draft.cpp ~1581); `Finish` = verify + accept
  and is the captured family. So "verify(+accept)-only graph + eager draft" for MTP means:
  1. a body stop after `target_accept` for a new captured phase (skip alignment/AR; the draft part
     then runs in a second eager body call);
  2. split decode_mtp_batch's single `mtp_decode_batch(..., Round)` into graph verify+accept +
     eager draft (keep the PLE verify window staging/commit and `o1_take_prefill_rearm` before the
     eager draft);
  3. capture the new phase family in graphs.cpp for mtp (currently only "round").
  Changes land in mtp.cpp, decode.cpp, graphs.cpp (+ execution_context.h phase enum) — moderate,
  not started in this pass.
- Why this experiment helps: the last upload trace before the post-prefill crash is the draft-block
  layer_slot 40 (banks 120-122), and P2f showed even admit-only (SEAT_LAYERS=0) still crashes, so
  the failure is in the captured body (text verify or draft part). A verify-only graph isolates
  which half stamps the crash: if it survives the re-pivot, the draft-block capture is the culprit
  and can stay eager; if not, the text-verify part is.
- Later (audit): specialize MTP graphs by actual verify width T (draft_conf extents) instead of
  fixed k; draft-bank private resident experts (106 seats) + grouped kernels; QSA own-KV draft
  attention; per-step events. No default/R change.

## P2n: zero-source P0 seat-window experiment, DFlash2 k12 C1 (same harness, 4 arms)

| arm | decode tok/s | wall s | sha16 / accepted | uploads total | verify ms/round |
|---|---|---|---|---|---|
| A eager, window on (default) | 76.3 | 4.81 | aeaae1a5e66a10e6 / 168/1002 | 35,633 | 36.32 |
| B eager, `NINFER_EXPERT_LAYER_WINDOW=0` | **89.3** | 4.38 | aeaae1a5e66a10e6 / 168/1002 | 27,876 | 30.76 |
| C graph, window on | 70.6 | 5.05 | aeaae1a5e66a10e6 / 168/1002 | 34,996 (service) | — |
| D graph, window off | 69.5 | 5.13 | aeaae1a5e66a10e6 / 168/1002 | 35,000 (service) | — |

- Eager window on: `[split]` upload wait 0.578 s total, layout 0.917 s; verify (phase timer) 36.32 ms/round.
  Eager window off: upload wait 0.238 s, layout 0.771 s; verify 30.76 ms/round; uploads 27,876 (-22%).
- Graph window on/off: service total 1.094 / 1.092 s (unchanged; the device path does not use the
  window), 34,996 / 35,000 actual uploads.
- Union (tokens=13) identical across the eager arms: n=3520 bank-steps, max 82, mean 38.7 (graph
  capture-time distinct max 80); all four hashes/acceptance identical.

**Conclusion: seat-window hypothesis is falsified** — turning the window OFF makes eager *faster*
(76.3 -> 89.3 tok/s, verify 36.3 -> 30.8 ms/round, uploads -22%), not slower; the window is costing
eager, not giving it the k12 advantage. The graph arms are unchanged by the switch (~70). So do NOT
fund a device-window implementation; per the decision rule the next candidate is the split masked
GEMM (P2j). Side finding (not a default change): `NINFER_EXPERT_LAYER_WINDOW=0` is a large eager
k12 win (89.3), needs k3/k6/C4 validation before any default decision.
- Files: `.temp/task54/t57_p0_*`, `p0_eager_win_{on,off}_phase.csv`, guards `guard_p0_*`.

## P2o: NINFER_EXPERT_LAYER_WINDOW=0 validation across k3/k6/k12, C1/C4, no-spec, MTP

| arm | window ON | window OFF | hash |
|---|---|---|---|
| C1 k3 eager | 49.4 | 49.1 | 98e931a7f28774ed same |
| C1 k3 graph | 93.4 | 92.6 | same |
| C1 k6 eager | 38.1 | 38.2 | f039c95befba5a50 same |
| C1 k6 graph | 80.2 | 79.9 | same |
| C1 k12 eager | 76.3 | **89.3** | aeaae1a5e66a10e6 same |
| C1 k12 graph | 70.6 | 69.5 | same |
| C4 k3 eager / graph (wall s) | 19.08 / 14.17 | 19.15 / 13.96 | same 4 hashes |
| C4 k6 eager / graph | 23.19 / 15.01 | 23.18 / 15.11 | same 4 hashes |
| C4 k12 eager / graph | 17.96 / 20.34 | **16.12** / 19.67 | same 4 hashes |
| no-spec C1 graph | 70.3 | **84.0** | **a8bbefed690109cf -> 6e423d031a0f1301 (DIFFERS)** |
| no-spec C4 graph (wall) | 15.47 | 14.37 | **all 4 hashes differ** |
| MTP k3 eager C1 | 51.7 | 48.7 | f3b6713c263e4b9e same |

- gov 0, free_after > 2.2 GiB in every arm; acceptance lists identical for the spec arms.
- Gates with `NINFER_EXPERT_LAYER_WINDOW=0` (env set around CLI): 24-id ids match the golden
  sequence; PPL 0.161607 / 1.175399 match.
- **No-spec hashes drift** with the window off (C1 a8bbefed... vs 6e423d03...; C4 all four change)
  although gates pass -> window off is not a no-drift change for the no-spec decode path (likely
  different placement/CPU-vs-device split). For DFlash2 spec arms the hash/acceptance are exact.
- Recommendation: the win is **k12 DFlash eager** (C1 76.3->89.3 +17%, C4 17.96->16.12 wall);
  k3/k6/C4 unaffected; MTP not improved. Do NOT flip the global default now: no-spec numerics
  drift (hash changes) even though gates pass; a recipe-level setting would need the recipe to
  accept that drift for no-spec or to scope the switch to DFlash2. One more repeat of k12 eager
  window-off C1 would confirm variance (measured twice: 89.3; window on 76.3/77.4).
- Files: `.temp/task54/t57_p0v_*`, guards `.temp/task57/guard_p0v_*`.

## P2p: scoped window-off default for DFlash2 with draft>8 (implemented + validated)

- Patch: `apply_family_decode_defaults` (model_instance.cpp) now chooses the
  `NINFER_EXPERT_LAYER_WINDOW` default as "0" only when
  `options.speculative.backend == SpeculativeBackend::DFlash2 && options.speculative.draft_tokens > 8`,
  else "1" as before; explicit env still wins (set_env_default).
- Validation without any window env (scoped default active):
  k12 eager C1 85.8 tok/s (window-off explicit 89.3, window-on 76.3), hash aeaae1a5...;
  k12 graph C1 72.3; k12 eager C4 16.19 s (off 16.12, on 17.96), graph C4 19.62 s; all hashes
  exact (aeaae1a5..., 92e671ca..., b05c439c..., c06e80a5...).
  k3 graph C1 4.15 s / C4 14.24 s; k6 graph C1 4.62 s / C4 15.48 s — unchanged from window-on
  (k3 4.22/13.96-14.17, k6 4.5/15.01-15.11); acceptance identical.
  no-spec C1 graph 69.5 tok/s, hash **a8bbefed690109cf** (window still on for no-spec; no drift).
  gov 0, free_after >2.2 GiB in all runs.
- Gates: run with the scoped default build later (24-id/PPL were validated on the window-off
  env before; scoped default only touches DFlash2/wide-draft processes).
- Caveat: k12 eager C1 85.8 vs the 89.3 explicit window-off measurement is within run variance
  (window-on 76.3/77.4); C4 16.19 matches 16.12.
- Files: `.temp/task54/t57_p0w_*`, guards `.temp/task57/guard_p0w_*`.
Gates on the P2p scoped-default build: 24-id + PPL pass (`gates_p0w.json`; `ninfer-perplexity.exe` rebuilt).

## P2q: MTP verify+accept-only graph split (P2m experiment) — crash persists, draft block ruled out

- Added `SpeculativePhase::VerifyAccept` (ingress + target verify + target accept, returns before draft)
  and `SpeculativePhase::Draft` (alignment/AR proposal only, no verify/accept) in mtp.cpp.
  decode_mtp_batch now launches `mtp_decode_batch(...VerifyAccept...)` (captured family when `round`)
  then `mtp_decode_batch(...Draft...)` eagerly. graphs.cpp captures
  `capture_mtp_decode_batch(...VerifyAccept...)` for the MTP family; warm loop warms both halves.
  Diagnostic `NINFER_MTP_SKIP_DRAFT=1` drops the Draft call (wrong output, crash-location only).
- Results (MTP k3 C1 graph, same env):
  - verify+accept-only graph + eager Draft: capture OK (profiles=8), still dies after the
    post-prefill re-pivot (fast-fail rc 0xC0000409) — same as the merged Round graph.
  - with `NINFER_MTP_SKIP_DRAFT=1` (no draft call at all): **still dies** at the same point.
  => the captured **target-verify (+accept) half** — the device-only verify placement path — is the
  culprit, not the captured draft block (banks 120-122). The eager draft body with verify scope
  (`spec_verify_place` eager) is not the trigger either.
- Implication: the next fix must look at the verify path after a post-prefill pivot: the captured
  verify path (admit -> seat -> expand -> mask3 -> wait -> masked routed_swiglu) crashes where the
  eager verify (normal ensure_split path) works. Admit-only (SEAT_LAYERS=0) still crashed earlier,
  so the admit kernel / masked GEMM / captured table state after pivot is the suspect, not the
  upload service.
Gates on the P2q build (`ninfer.exe` + rebuilt `ninfer-perplexity.exe`): 24-id + PPL pass (`gates_p2q.json`).

## P2r: the MTP post-prefill crash is in the PREFILL path (warmup), not the captured verify graph

Temporary traces (reverted after the runs; all gated experiments kept in the log below):
`serve warmup enter` (GenerationService::warmup), `advance_prefill_raw enter/done`,
`advance_prefill_batch`, `decode`/`decode_raw`/`decode_mtp_batch` entry, and
`ensure host_leg_decode tokens=N`. MTP k3 C1 graph run (`NINFER_SPEC_GRAPH` + doorbell/pool envs):

- `serve warmup enter` -> `advance_prefill_raw enter lane=0` -> **400 x `ensure host_leg_decode
  tokens=1`** -> `[pivot] ... uploads=1624` installed at ensure #362 -> `[layer-graph] enabled=1`
  -> crash. **`decode_raw` / `decode_mtp_batch` / `resolve_pending_raw` / `advance_prefill_batch`
  never ran.**
- So the warmup "hi" request dies inside `advance_prefill` (after the 40-layer pass that follows
  the mid-prefill pivot), before any decode round. The captured verify body is not executed.
- This re-reads P2f-P2q: seat/upload-layer bisects, bias probe, verify+accept-only graph and
  skip-draft all left the outcome unchanged because the crash happens before decode. The earlier
  "post-prefill re-pivot crash in the captured target-verify half" conclusion is wrong.
- Eager run: same prefill flow, same pivot position (uploads=1357 vs 1624 -> state differs after
  capture), then continues OK -> the difference is state left behind by graph capture (seat
  state/admit seed) at the mid-prefill pivot. Next: trace inside the prefill tail
  (`mtp_bridge_and_propose` / sample path after the chunk) to find the exact statement, and
  compare the eagre-vs-graph state at the pivot (1632 vs 1357 uploads).

## P2s: MTP crash localized to the 2nd prefill chunk's MTP AR step (mtp_forward_ar_step) after the pivot

Env-gated (`NINFER_SPEC_TRACE`) trace in text.cpp prefill/tail + prefill.cpp, MTP k3 C1 graph:
- chunk 1 (22 tokens): `prefill_text_chunk returned processed=22 final=0`, `prefill_impl after final sync`.
- chunk 2 (len=1): `[pivot] ... uploads=1624` -> `[layer-graph] enabled=1` ->
  `mtp_prefill_chunk begin extent=2 len=1` -> `mtp_prefill_chunk done` -> `ar step 1 begin`
  -> (normal) `ar step 1 done` -> `mtp proposal block done` -> `chunk post-mtp` ->
  `prefill_impl before final sync t0=1` -> **crash before `after final sync`**.
- With `CUDA_LAUNCH_BLOCKING=1`: trace stops at `ar step 1 begin` (aborts inside the AR step).
=> the failing statement is inside the MTP AR step (`TextContext::mtp_forward_ar_step` ->
`mtp_forward_core`) of the last-token chunk, after the mid-prefill pivot changed the seat state.
The rest of the proposal block (after step 1) is submitted before the async error surfaces, so the
"after sync" crash is just the sync reporting the AR step's device error.
- Also: `cuda_check` now flushes stderr before abort (no CUDA_CHECK line had been visible from the
  abort path); rebuilt and it still shows no message at the AR step with blocking -> the abort is
  not from cuda_check (likely std::terminate/abort from an exception or assert).
- State difference at the pivot (eager vs graph): uploads 1357 vs 1624 (capture's device seat calls
  left the streams in a different state). Next: trace inside mtp_forward_core (draft block layers
  120-122 / attention / PLE) for the AR step, and diff the state after capture.
Gates on the P2s build (`gates_p2s.json`): 24-id + PPL pass; trace code reverted, only the cuda_check fflush kept.

## P2t: AR-step crash chain — after capture the draft-block ensure leaves missing=3/8 -> CPU doorbell path -> merge kernel crash

Env-gated (`NINFER_SPEC_TRACE`) traces kept in text.cpp (mtp_hc_tail sub-steps, proposal_argmax) and ffn.cpp
(split draft-block enter, ensure before/after, admit_seed, missing count, doorbell branch, finish steps).

MTP k3 C1 graph, AR step 1 (draft block banks 120-122, columns=1, top_k=8):
- hc stem -> projection -> attention -> attn mix -> ffn ... (all completed in async mode; blocking shows
  the abort is inside this ffn) -> `split draft-block enter columns=1 bank=120 resident=0 host_leg=0
  fully=0 spec_graph=0` -> `draft-block ensure before ids0=180` -> `ensure after ok=1` ->
  `admit_seed begin/done` -> **`draft-block missing=3 values=8`**.
- missing>0 path: `doorbell=1 host_term=1 host=1` -> `doorbell begin done` -> `masked device done` ->
  `finish enter gen=1 slot=0` -> `after throw_if_failed` -> `after wait` -> **crash inside
  ops::moe_merge_host_term** (never reaches `after merge`).
- Eager run (no graph env), same AR step: **`draft-block missing=0 values=8`** (302 entries, all 0) ->
  never takes the doorbell path. So the graph-capture state change (capture's device seat/admit calls
  for the draft-block streams) leaves the draft banks' seats unable to cover 3 of the 8 AR routes in
  the eager ensure; the CPU doorbell path then ends in the merge kernel crash.
- Next: (1) why the post-capture eager ensure of banks 120-122 leaves missing=3 (static_set_/seats
  after capture's spec_verify_device_prepare + admit_seed; probably restore the draft-block seat state
  after capture or reseed from host), (2) why the doorbell `finish` merge crashes on that path.
Gates on the P2t build (`gates_p2t.json`): 24-id + PPL pass. Traces are env-gated (NINFER_SPEC_TRACE) and default-silent.

## P2u: draft-block seat restore after capture fixes the AR-step missing=3 -> new blocker: Draft-phase hang

- New `ExpertStream::reset_split_planned_set()` (clears static_set_) + in graphs.cpp after the MTP
  `warm_family`: clear the draft block's (banks 120-122) cached static set and
  `ensure(nullptr, top_k, 1, stream, zero_routes)` so the planned-tier branch rebuilds the core from
  the installed seat plan and re-seats it (startup path). Log: `[spec-graph] draft-block seat
  restored from the seat plan (set=106)`.
- Result: AR step now `draft-block missing=0 values=8` (was 3), prefill AR completes, no crash in
  the merge; the run reaches the first decode round.
- New blocker: **hang in the first decode round Draft phase** at the draft block columns=4:
  - with the verify scope around Draft: `split draft-block enter columns=4 bank=120 ... spec_graph=1`
    -> hang ([hang] no scheduling pass for 20 s, phase=decode round).
  - moved Draft out of `SpecVerifyGraphScope` (decode.cpp: scope only around VerifyAccept; same in
    graphs.cpp warm) -> `... spec_graph=0` -> still hangs (no further trace line after the
    split draft-block enter).
  - So the P2q VerifyAccept/Draft split's eager Draft body at width 4 stalls in the draft-block
    ffn (columns=1 AR path works, columns=4 does not). Next: trace the columns=4 branch
    (ids_first? mask? doorbell? seat upload wait?) to name the blocking statement.
- Files changed: expert_stream.h (method), graphs.cpp (restore + warm scope), decode.cpp (scope).
Gates on the P2u build (`gates_p2u.json`): 24-id + PPL pass.

## P2v: Draft-phase columns=4 hang was missing sync after VerifyAccept graph; MTP k3 graph now COMPLETES

- Traces: hang was after `after route-select columns=4` and before the routed_swiglu workspace
  alloc: the only code between is `route_ids_pipeline().issue(...)` (first host CUDA API call
  after the graph launch) — with `device.synchronize()` inserted right after the VerifyAccept graph
  call, the VerifyAccept graph completes and the Draft body runs.
- Fix: in decode_mtp_batch, after the VerifyAccept call (round != nullptr) `device.synchronize()`
  before the eager Draft call (decode.cpp). Kept env-gated traces.
- MTP k3 C1 graph (no trace): **dec 60.1 tok/s**, accepted 158/290 (54.5%, = eager), hash
  f3b6713c263e4b9e = eager hash. (eager 51.7 window-on / 48.7 winoff; graph did not run before).
- MTP k3 C4 graph: completes, 4/4 requests, wall 25.01 s (eager 26.0 s this run), accepted
  [84/189,151/311,93/234,144/330], hashes b71e4ae9..., 595b40c9..., 3ea60743..., 45837cb9...
  **BUT eager C4 hashes are f3b6713c..., efd884a1..., 847685d7..., 45837cb9... — 3 of 4 differ and
  acceptance differs (eager [84/189,145/328,158/290,97/204]). So C4 graph is not yet
  hash-equivalent to eager; needs investigation (batching/scheduling or a correctness issue).
- Next: reconcile C4 hashes/acceptance (e.g. compare per-request, check whether graph batching
  changes lane composition), then rerun gates. No default/R change.
Gates on the P2v build (`gates_p2v.json`): 24-id + PPL pass. Eager MTP C4 repeat gave the same 4 hashes (deterministic), so the graph C4 hash drift is real.

## P2w: C4/C2 drift is NOT batching — all rounds batch=1 graph=1; second request is nondeterministic across runs

- Added a NINFER_SPEC_TRACE-gated `[spec-mtp] round batch=%zu frontier=%u graph=%d` print in
  decode_mtp_batch. C2 graph trace: **every round is batch=1 graph=1** (two lanes' rounds interleave
  in the frontier log, but never form a batch>1 round). So the C4 hash drift is not a batch>=2
  geometry/accept issue — no batch>1 round ever runs.
- Results: C2 graph run 1: prompt 4034 -> f3b6713c (158/290 = eager), prompt 4089 -> 111c0549
  (155/298). C2 graph trace run: 4034 -> f3b6713c (158/290), 4089 -> eef438c0 (151/310). Eager C2
  (two runs): 4034 -> f3b6713c (158/290), 4089 -> efd884a1 (145/328) deterministic.
  => the **second** request is nondeterministic in graph mode (three different values across
  runs); the first request is always exactly the eager result.
- Likely cause: state left by request 1 (device seat state / static_set after the captured verify's
  device admission + resync_split_set_from_seats), interacting with the next request's prefill
  ensure with timing-dependent uploads. Next: dump/compare seat & static_set state at the request
  boundary graph vs eager; consider restoring the planned sets after a request (same recipe as the
  draft-block post-capture restore) or resetting device seat state at request start.
- No default/R change; gates not rerun (only a gated trace print added since P2v gates).

## P2x: cross-request drift — draft-block seat/missing hypothesis eliminated; next probes named

- C2 graph trace (`t57_p2w_mtp_c2_graph_trace.err`): every `draft-block missing=` line over 203
  rounds is `missing=0` (values=8 x416 AR steps, values=32 x204 Draft steps, 16/64 prefill) and
  there is no `draft-block doorbell=` line, no second seat restore. So request 2 does NOT hit the
  CPU doorbell path for the draft block -> the P2u-style seat/missing issue is not the source of
  the request-2 nondeterminism.
- Also: all rounds batch=1 graph=1 (P2w); request 1 always exact (f3b6713c / 158-290); request 2
  differs across runs (111c0549 155/298, eef438c0 151/310 vs eager efd884a1 145/328).
- Remaining suspects for the cross-request state: text-stream `static_set_` (resync_split_set_from_seats
  overwrote the pivot set with device-churned seats at every spec_verify_device_prepare) vs the
  eager ensure path's own set evolution; device admit/seat mirror generation words after the last
  round of request 1 (stale done/gen allowing an early wait?); `miss_fraction` / ids_first statics.
- Candidate experiments: (a) dump text-stream static_set_/seat state at the request boundary
  (first o1_take_prefill_rearm round) graph vs eager; (b) at the rearm block (decode.cpp ~1799)
  restore text streams like P2u (clear set + rebuild from seat plan via pivot_install/pivot_reset);
  (c) check the seat-upload done word generation across requests.
- No code change this turn (only this note; git tree clean at 1f2fde41b).

## P2y: text-stream static_set_ churns in graph rounds; boundary re-pivot does NOT fix request 2

- Probe (NINFER_SPEC_TRACE, top of decode_mtp_batch): text layer 0 and draft stream static set
  hash / mask / capacity / resident per round. C2 graph vs eager:
  - eager: text0 static_set_ = constant 327c341717b0ef08 for all 209 rounds (set=191, cap=191);
    draft = constant c29efb49d4201212 (set=106).
  - graph: text0 hash changes almost every round (190 distinct over 203 rounds) — each
    spec_verify_device_prepare's resync_split_set_from_seats() copies the device-churned seats into
    static_set_; draft block stays constant.
  - At the first decode round of each request text0 is already back to 327c (the boundary looks
    like eager) — both requests.
- Tried the boundary restore: call `execution::repivot_experts_for_decode(device.stream)` in the
  `o1_take_prefill_rearm()` block (first decode round after prefill, graph only): 8 pivot lines
  (uploads 14451/13676 ~700 ms + zero-upload re-installs). Result: request 2 still 111c0549
  (155/298) vs eager efd884a1 (145/328) — **re-pivot after prefill does not fix it** (reverted the
  call; probe kept).
- Implication: the divergence is already set before that boundary — i.e. during request 2's
  **prefill**, which runs on the churned seat state left by request 1's graph rounds. Next: move
  the restore to before the prefill (request start), or dump state at prefill start and see which
  ensure path (seat_window) differs; also compare seat slot tables (not just sets).

## P2z: request-start repivot (before prefill) also does NOT fix request 2

- Tried the "before prefill" restore: in `initialize_prefill` (binding.cpp), when
  speculative_backend == Mtp and NINFER_SPEC_GRAPH is set, call
  `execution::repivot_experts_for_decode(device.stream)` (pivot_reset + pivot_install, rebuilds
  static_set_ = seat-plan complement and republishes). Log shows 9 [pivot] lines (extra installs
  at request start, uploads 536/73/2450/2590 etc).
- Result C2 graph: request 1 = f3b6713c 158/290 (exact), request 2 = 6e6191b6 144/329 — still not
  eager efd884a1 145/328. Request 2 keeps coming out differently every run (111c0549, eef438c0,
  7d5dbcd7, 6e6191b6 ...). Reverted the repivot call (negative; keep tree clean).
- Also: one run (stale P2y exe while the build failed) gave request 1 = 464bb5a4 / 145/328 — so the
  nondeterminism can hit request 1 too once two lanes overlap; C1 (single request) stays exact.
- Conclusion so far: neither text static_set_ nor the pivot partition state at request start is the
  cause. Remaining: slot tables / seat window state at prefill start; interleaved-lane shared
  device admission state (admit_seed host_set from churned static_set); seat-upload done word gen.

## P2aa: (a) sequential two-request test — drift WITHOUT overlap; (b) safe fallback gate: MTP graph only at max_concurrency == 1

- (a) Wrote `.temp/task54/task54_run_seq.py` (task54_run with the worker loop run sequentially).
  Two requests, no overlap (ttft 2.9 / 3.0 s): request 1 = f3b6713c 158/290 (exact), request 2 = 7d5dbcd7
  149/312 != eager efd884a1 145/328. So the drift needs NO lane overlap — it is "second request
  after a prior request in the same process" (cross-request state).
- (b) Safe fallback: MTP graph selection now also requires `max_concurrency == 1`
  (`decode_mtp_batch`, decode.cpp). Wider engines fall back to the eager split-phase path.
  Results (graph env set):
  - C1 (max_concurrency 1): graph still used — 60.4 tok/s, hash f3b6713c263e4b9e, accepted 158/290.
  - C2 (max_concurrency 2): eager fallback — 4034 f3b6713c 158/290, 4089 efd884a1 145/328; repeat
    run identical; wall 16.27 / 16.25 (eager 16.03).
  - C4: eager fallback — hashes f3b6713c, efd884a1, 847685d7, 45837cb9 = eager; accepted
    [97/204, 84/189, 145/328, 158/290] = eager set; wall 26.17 (eager 25.93–26.0).
- So: C1 MTP graph is usable (exact, 60.4 tok/s); C2/C4 use eager until the cross-request state is
  found. No default change (graph only when NINFER_SPEC_GRAPH env set).
Gates on the P2aa build (`gates_p2aa.json`): 24-id + PPL pass. Worktree clean; default/R unchanged.

## P2ab: gate hole confirmed — max_concurrency==1 + two sequential requests drifts; tightening to first-request-only makes request 2 crash in the eager fallback

- Test (gate P2aa build, --max-concurrency 1, two sequential requests via task54_run_seq.py
  --seq-requests 2, no overlap ttft 2.9/3.0 s): request 1 = f3b6713c 158/290 (exact), request 2 =
  **7d5dbcd7 149/312** != eager efd884a1 145/328. The max_concurrency==1 gate is NOT safe for a
  long-lived C1 server.
- Tightened: new ProgramImpl member `request_starts_` (incremented in initialize_prefill) and the
  MTP graph gate now requires `request_starts_ == 1 && max_concurrency == 1`.
- Result: request 1 graph normal; **request 2 (now eager fallback after graph rounds) crashes**:
  `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure` right after
  `[pivot] ... uploads=6221` (the old P2b-style post-pivot crash: state left by request 1's graph
  rounds is incompatible with the eager path). Run rc 0xC0000409 "not ready".
- So after the request-1 graph rounds, neither the graph (drift) nor the eager path (crash) works
  for request 2 -> the cross-request state is the blocker for any multi-request use. No usable
  multi-request fallback yet; C1 single-request graph remains exact (60.4 tok/s) but must not be
  advertised as a server fallback.
Gates on the P2ab build (`gates_p2ab.json`): 24-id + PPL pass. Worktree clean; default/R unchanged.

## P2ac: safety revert — no MTP graph gate / fallback claim; graph is env-only EXPERIMENTAL, default stays eager

- Reverted P2aa/P2ab gates: removed `request_starts_` (member + increment) and the
  max_concurrency==1 / first-request-only conditions from the MTP graph selection. The MTP
  verify+accept graph is again only reachable behind the explicit research env
  (NINFER_SPEC_GRAPH + NINFER_CPU_DOORBELL + NINFER_CPU_DOORBELL_GRAPH + NINFER_POOL_ADMIT/SEAT/UPLOAD).
- On first use the graph now prints a warning:
  `[spec-graph] MTP verify+accept graph is EXPERIMENTAL: single-request process only (a second
  request in the same process drifts/crashes). Do not use as a fallback.`
- Verified: default MTP C1 (no env) -> `[graph] disabled: speculative decoding (mtp) runs the draft
  path eagerly`, dec 48.5 tok/s, hash f3b6713c, 158/290; graph-env C1 -> 59.4 tok/s, hash f3b6713c,
  158/290 with the warning line. Gates `gates_p2ac.json` pass.
- One default MTP C1 run crashed once (cudaErrorLaunchFailure after `[pivot] uploads=6213`) and did
  not reproduce on the immediate re-run (ok, hash exact) — noted as a possible flake, not tracked.
- Status: MTP verify+accept graph = EXPERIMENTAL / no-go for multi-request; not a fallback. Root
  cause of the state left after graph rounds (device admit/seat arrays, done_gen/mirrors, static
  sets, PLE windows, replay maps) not found; subsequent eager after graph rounds crashes after the
  pivot (P2ab).
Gates on the P2ac build (`gates_p2ac.json`): 24-id + PPL pass. Worktree clean; default/R unchanged.

## P2ad: cross-request root cause found + fixed: graph-churned `static_set_` was treated as the seat-plan core (sequential C1/C2 now exact; C2/C4 concurrent admission still drifts)

- **Root cause.** `spec_verify_device_prepare()` (ffn.cpp) calls `resync_split_set_from_seats()`
  before and after its arm `ensure()` on every graph round. The device seat kernels churn the pool's
  seats each round, and resync copies that churned list into `ExpertStream::static_set_`. For the
  text streams that cache is only consumed by `admit_seed` *during* graph rounds (their arm ensure
  takes the `host_leg_decode(1)` -> pivot path and never rebuilds static_set_), but it is left
  churned at the end of the request. The next request's prefill: the big chunk (> 8 columns) is the
  dynamic path (wanted = its route union), then its tail steps (<= 8 columns) take the
  `planned_tier` branch. That branch uses a non-empty `static_set_` as the seat-plan core and never
  rebuilds it, so the tail treats the graph-churned seat list as the planned decode core. Routes to
  pool-core experts that are absent from that list are in neither the pool nor the host's static
  seat plan (the host plan seats only the profile complement) -> unaddressable -> the CPU half
  computes them, changing numerics (and, for the MTP draft block, the next draft proposals). Eager
  request 1/2 and a request after an eager request have `static_set_` = the seat-plan complement, so
  their tails are fully addressable.
- **Evidence (pre-fix, build 3f495ebdb P2ac).** Sequential C1, 2 requests, all-graph
  (`t70_p1_graph_trace`, also `t70_seq2_graph_base`): request 1 = f3b6713c 158/290, request 2 =
  7d5dbcd7 149/312 vs eager efd884a1 145/328. `NINFER_SPLIT_LAYER_TRACE=1`: request 2's prefill tail
  (tokens=5) bank 0 = `wanted=191/191/159 host=1 addr=33/40` (eager: `host=3 addr=40/40`), 39/40
  text layers had `addr < values`; request 1's tails were all full. New `[spec-mtp] round-in` trace
  (NINFER_SPEC_TRACE): request 2's first round anchor/drafts had already changed (graph anchor=40
  drafts 1144,3150,498 vs eager anchor=2 drafts 13190,220,17) -> the divergence is in the request's
  prefill, before its first verify round. Request 2 under eager decode but after a graph request 1
  (ordinal probe gate) gave the same 7d5dbcd7 with all `graph=0`, i.e. decode-mode independent.
- **Fix.** `expert_stream.cpp` only: drop the cached planned-tier `static_set_` (a) in
  `note_request_begin()` (the accepted-request boundary) and (b) in `ensure_split()` next to
  `pivot_reset()` when a non-decode (prefill) chunk resets the pivot. Both gated to `split_banks_ &&
  static_host_seats_ && host_ && host_->seat_plan_installed()` so other placement recipes (legacy
  static placement / no seat plan) are untouched. The following `planned_tier` ensure then rebuilds
  the plan complement (membership fixed by the plan; order from the ranking, which only reorders
  slot assignment). The P2u draft-block `reset_split_planned_set()` after capture/warm stays.
- **Verified after the fix** (build on HEAD 9ad06f557 incl. task75 default-on q4native host-mapped
  token embedding and task72's default-off load hook; `ninfer-serve` sha256 95aea5a7231ca746...,
  468964864 B):
  - C1 sequential 2 requests, graph env (`NINFER_SPEC_GRAPH=1` + CPU_DOORBELL/GRAPH +
    POOL_ADMIT/SEAT/UPLOAD), `--max-concurrency 1`: 209/209 rounds graph=1; request 1 = f3b6713c
    158/290, request 2 = efd884a1 145/328 (== eager) - reproduced twice on the fix build, then a
    third time on the cleaned HEAD build (`t70_final_c1seq2`, same hashes/acceptance). Request 2
    prefill tail bank 0 now `host=3 addr=40/40`, 0/150 tail layers with `addr < values`; request 2
    first round-in anchor=2 drafts=13190,220,17 == eager.
  - `max_concurrency=2` sequential 2 requests (task54_run_seq `--concurrency 2 --seq-requests 2`):
    f3b6713c 158/290 + efd884a1 145/328 = eager (`t70_f2_c2seq`).
  - Eager C2 (2 concurrent, no graph env) with the fix: 145/328 + 158/290 = the eager hashes
    (`t70_f3_c2_eager_trace`); no eager regression from the boundary reset (it clears only the
    planned-tier cache; plan membership is rebuilt identically).
  - C2 concurrent probes (order per run): all-graph request 1 is always exact (whichever prompt runs
    first); request 2 after concurrent admission still drifts: 4089 second -> 55e68c7d 155/299 /
    52a8601d 151/311, 4034 second -> fb2cf5cf 115/276 / 4f96db86 102/210 (hashes never equal
    efd884a1/f3b6713c unless noted). With request 1 eager and request 2 graph (ordinal probe gate,
    C2 concurrent) both requests are exact (`t70_f6_c2skip3`: f3b6713c + efd884a1, request 2 = 110
    graph rounds). So the remaining issue needs request 1 to have *decoded with the graph* while
    request 2 was already admitted concurrently.
- **Remaining blocker (C2/C4 concurrent admission).** After the fix the concurrent second request's
  prefill tail is fully addressable again (`addr=40/40`, `t70_f5_c2_lane2`), but its first round-in
  drafts differ from eager: 4089 second = `[13190,13190,220]` vs eager `[13190,220,17]` (the first
  draft duplicated / the chain shifted by one), 4034 second = `[1144,310,3150]` vs eager
  `[1144,264,498]`; sometimes the anchor itself is wrong (2 vs 40). C2 sequential and C1 sequential
  are exact, so this is not seat addressability: it looks like MTP draft-chain state
  (`io_.mtp->draft_tokens` / `ar_conditioning`), or per-request state fixed at concurrent admission
  that the graph request 1 invalidates. Next probes: capture the prefill AR-step draft chain +
  `io_.mtp` buffers for the second concurrently-admitted request (graph request 1 vs eager request
  1, same prompt order), and diff the admission-time staging (`initialize_prefill`/plan) against
  actual prefill time. **No gate/fallback relaxation: the graph stays env-only EXPERIMENTAL; default
  eager; no R/final5 change.**
- **P2ab correction.** The P2ab gated run (`request_starts_ == 1`) never became ready: json
  `ready=false, rc=0xC0000409, requests=0`, and the log ends at the 4th pivot (`uploads=6221`)
  before `warmup complete` - it crashed in the startup warmup, i.e. the eager warmup flake task71
  later characterized (last line `[pivot] ... uploads~6213`, warmup complete never prints). The
  claim "request 2 eager fallback crashes after graph rounds" was therefore not established: with
  the graph kept on for warmup + request 1 and request 2 eager (max_concurrency 1) request 2 did not
  crash, it produced the same drifted 7d5dbcd7 as graph request 2 (pre-fix). P2ac's
  single-request-process warning is updated to: sequential max_concurrency=1 exact, second request
  after concurrent admission (C2/C4) still drifts.
- **Probe-only knobs used then removed:** `NINFER_SPEC_GRAPH_SKIP_REQUESTS` /
  `NINFER_SPEC_GRAPH_MAX_REQUESTS` (with a temporary `request_starts_` counter) were used for the
  A/B (ordinals: warmup requests 1,2; accepted requests 3,4). Kept: env-gated `[spec-mtp] round-in
  ... lane/state_src/state_dst/text_row/mtp_row` and `round-out ...` trace lines (NINFER_SPEC_TRACE
  only; default silent).
- Gates on the fix build (`gates_t70_fix.json`): 24-id ids exact (760 1156 ... 12 18) and PPL
  0.161607/1.175399 exact (1441 scored), pass. `ninfer.exe` sha256 72fe9825b730f31a...,
  `ninfer-perplexity.exe` sha256 377374c86de400b3...
- No default/R change; worktree: expert_stream.cpp + decode.cpp (trace lines/comment) + this doc.

## P2ae: C2/C4 concurrent-admission drift — lane/state hypothesis falsified; host fill-ahead implicated (still open)

- Probes added for this pass (env `NINFER_SPEC_STATE_PROBE`, all reverted after the pass; saved diff
  `.temp/task70/c2_probe.patch`): `initialize_prefill` lane; at each prefill call the lane, state
  selectors (`state_src/dst`), target/MTP KV rows, extent; the draft-token AR chain of the prefill
  final chunk (D2H copies queued on the compute stream, read back after the chunk's sync); and the
  `initial_drafts` vs `sequence.mtp_drafts` compare at prefill exit.
- **Lane/state-selector hypothesis falsified.** Every request (warmup + the two accepted requests)
  is
  bound sequentially to `lane=0`; `state_src=state_dst=0`, `text_row=mtp_row=0` at every prefill and
  every round-in; the second concurrently-admitted request never runs on lane 1. C2 sequential and
  C2 concurrent have the same lane/state selectors, so the remaining drift is not a lane rehome or a
  state-slot/KV-row mismatch. (max_concurrency=2 still runs every decode round with batch=1.)
- **The prefill draft AR chain can already be wrong (run f5/g1).** Exact C1 seq2 (4089 second):
  `ar-chain 13190@4089,220@4090,17@4091` = eager. C2 concurrent all-graph (4089 second):
  `13190@4089,13190@4090,220@4091` - draft0 right, then the chain lags by one (draft1 repeats
draft0,
  draft2 = eager draft1); positions are correct. Another run (h1, 4034 second) had both requests'
  AR chains correct yet request 2 still drifted later (153/305 vs 158/290 eager), so the corruption
  is not always in the prefill draft chain. Some earlier runs' round-in anchor was also wrong
  (`anchor=2` for 4034 instead of 40).
- **Host fill-ahead is implicated.** C2 concurrent all-graph after the P2ad fix drifted in 6/6 runs
  tried with defaults (4089 second: 155/299, 151/311, 151/311; 4034 second: 115/276, 102/210,
  153/305). With `NINFER_HOST_FILL_AHEAD=0`: exact twice (`t70_g4_c2_ahead0`,
`t70_g5_c2_ahead0_rep`;
  158/290 + 145/328, AR chains correct). With `NINFER_HOST_FILL_ASYNC=0`: exact once
  (`t70_g3_c2_fill_async0`; 145/328 + 158/290). So the background host-fill producer (ledger 117's
  fire-and-forget `submit_fill(..., ahead=true)` jobs for the next layer's banks; `fill_barrier()`
  never waits them) is involved. During the big prefill chunk the last text layer (banks 117-119)
  ahead-fills banks 120-122 (the MTP draft block) with text routes.
- A publish-race probe (re-snapshot host slots after `hold_slots`, print host-placed experts whose
  slot moved + `fill_ahead_outstanding`) saw **0 moved slots** and no bank-120 publish with ahead
  outstanding in a drifting run (h1) -> the simple snapshot->hold re-claim window is not the
  observed failure. The exact ahead-fill mechanism is still open.
- Candidate fixes to test next (need build+GPU): (1) wait for outstanding ahead fills at the
  prefill->decode boundary / before a request's first decode step (new ahead barrier; `fill_barrier`
  only waits step jobs), (2) do not ahead-fill the MTP draft banks 120-122 from the last text layer,
  (3) serialize `publish_split_run`'s snapshot..hold against fills (needs a public fill-window
  guard; not yet justified by the probe). Must then verify C4 concurrent + default/eager.
- No new code commit beyond `e8642dd7c` (probes reverted, worktree clean); graph stays env-only
  EXPERIMENTAL; default eager; no R/final5 change.

## P2af: host fill-ahead fix candidates A/B/C (env-gated) — C2 now exact 5/5; C4 concurrent still drifts on one of four

- Built `candidate_all_gated` on HEAD `5c897f9ee` (HEAD at build time): default-OFF env-gated candidates
  in `expert_stream.cpp` + `host_expert_residency.h`:
  A `NINFER_AHEAD_BARRIER=1`: `HostExpertResidency::fill_barrier_all()` waits for every queued fill
  (including `ahead` jobs) and `ensure_split` calls it at the top of a small (<= 8 column) step when
  `fill_ahead_outstanding() != 0`.
  B `NINFER_SKIP_DRAFT_AHEAD=1`: the ahead-fill loop skips the next bank group when it is the trailing
  `step_banks` group of the host tier (the MTP draft block; probe-only identification).
  C `NINFER_PUBLISH_FILL_WINDOW=1`: `HostExpertResidency::FillWindowGuard` (takes
  `backfill_window_mutex_`, the mutex every fill path takes) held from before the host slot snapshot
  of `publish_split_run` through after `hold_slots(run.placed_slots)`.
- C2 concurrent all-graph (max_concurrency 2, graph env + doorbell/pool), exact means both hashes equal
  eager f3b6713c/efd884a1 (or the prompt's eager answer):
  - control (no candidate env) 0/2 exact (drift 155/299; 67/144).
  - A 0/2 exact; B 0/2 exact.
  - C 5/7 exact (r1 drift 151/307, r7 drift 120/273; r2-r6 exact).
  - A+B+C 5/5 exact (k5 r1-r4 + v3 C2 r5).
- C1 sequential 2 requests with A+B+C: exact (`f3b6713c` 158/290 + `efd884a1` 145/328).
- C4 concurrent with A+B+C: 2 runs, 3 of 4 prompts exact each; `p4076` (`847685d7`/165 eager) drifts
  (`0a6e8092`/173 and `b79d0a0d`/256 in the two runs; the other three prompts match f3b6713c,
  efd884a1, 45837cb9). C4 with `NINFER_HOST_FILL_AHEAD=0` (candidate build): `p4034` drifts
  (`94169ae1`/256 vs f3b6713c) while the other three match. So C4 concurrent is NOT fixed by these
  candidates (pre-candidate C4 drifted 3/4; now 1/4 per run); C4 still needs its own root cause.
- The candidate code is committed **default-OFF / env-gated** (A/B/C separate envs), no default or
  eager change; the graph remains env-only EXPERIMENTAL. Next: C4-only drift (third request /
  whichever runs late with max_concurrency 4) with the same probe style (lane/state at admission, AR
  chain, host fill timing), plus test whether enabling A+B+C by default in the graph recipe is safe.

## P2ag: C4 follow-up — same "next request after a graph request" boundary contamination, not a lane/state-slot issue; requests 3/4 are exact

- C4 concurrent all-graph with A+B+C and the `NINFER_SPEC_STATE_PROBE` / SPEC_TRACE probes (run
  `t70_x1_c4_ABC_probe`): all 4 accepted requests are bound sequentially to `lane=0`
  (`initialize_prefill lane=0`), `state_src=state_dst=0`, `text_row=mtp_row=0` at every prefill and
  every round-in; all 344 rounds batch=1 graph=1. So C4 is NOT a lane/state-slot/KV-row ownership
  mismatch either. Request prefill order was 4089, 4034, 4059, 4076.
- Drift was **only the 2nd-in-time request** (4034). Its first round-in is `anchor=2
  drafts=13190,220,16` (= request 1/4089's values; eager 4034 = anchor 40, drafts 1144,264,498),
  and its prefill AR chain is `13190@4034,220@4035,16@4036` in its own positions. Eager C4 chains
  (run `t70_x2_c4_eager_probe`): 4059 `1144,310,3150`, 4089 `13190,220,17`, 4034 `1144,264,498`,
  4076 `1459,248046,2`. Requests 3 and 4 (4059, 4076) in the graph run produced exactly their eager
  chains and hashes -> they are exact; only the request immediately after the first graph request is
  contaminated. (Earlier ABC C4 runs drifted on p4076 instead of p4034, i.e. whichever prompt was
  second-in-time.)
- So the remaining C4 "one of four" drift is the same one-shot boundary effect as C2, not a new
  concurrency-4 mechanism; A+B+C reduces its frequency (C2 5/5, C4 1/4 of prompts per run) but
  does not close it. The symptom is the whole *prefill finalize* of request 2 reading request 1's
  outputs (anchor + draft chain = previous request's), i.e. stale io/token/drafts or state-image
  handoff at the request boundary after graph decode.
- Tried `NINFER_STATE_IMAGE_DEVICE_SLOTS=4` as a state-image probe: invalid (capture found no
  covered profile → eager fallback + cudaErrorIllegalAddress crash); do not use this env here.
- Next probes: hash/D2H `io.token`, `io.mtp->draft_tokens`, `ar_conditioning`, `prefill_hidden` at
  request-1 end and request-2 prefill finalize (before/after the final `mtp_prefill_chunk`), and the
  StateImageStore handle identity/epoch at bind + prefill for both requests; compare graph vs eager.
  Until then the candidate code stays default-OFF env-gated; graph env-only EXPERIMENTAL; no R.

## P2ah: finalize-buffer / StateImageStore probes — C4 has two drift flavours (prefill contamination or decode Draft proposals); state handles match eager

- Probes added (env `NINFER_SPEC_STATE_PROBE`, reverted): at the prefill finalize print D2H `io.token`,
  `io.pos`, `io.rope_pos`, hashes of `xf` (`prefill_hidden` window), `io.mtp->ar_conditioning`,
  `io.mtp->ar_hidden`, and `io.mtp->draft_tokens` before and after the `prepare_mtp_prompt` block;
  StateImageStore handle info (descriptor index, content epoch, device/host residency, physical slot,
  fork flag, store occupancy/capacity) at `install_binding`, and at prefill enter/exit.
- C4 graph + A+B+C run `t70_y1_c4_ABC_probe2` (order 4059, 4089, 4076, 4034; max_concurrency 4):
  only the 2nd-in-time request **4089** drifted (`1d4779e7`/256, acc 152/308 vs eager `efd884a1`
  145/328); others exact (f3b6713c, 847685d7, 45837cb9).
  - Its **prefill finalize was correct**: finalize-pre `token=2` (its own first token), new `xf`
    hash; finalize-post `ac=6020e13a…`, drafts `13190,220,17` = eager chain; AR chain correct;
    prefill-exit drafts correct. The stale `ar_conditioning`/`draft_tokens` left by request 1
    (4059's `0a4a4d46…`/`1144,310,3150`) were present before its block and fully overwritten -
    the same leftover pattern eager shows. So this run is NOT the prefill-finalize flavour.
  - Round-ins matched eager for rel 0-1; first divergence at round rel 2 (3rd draft 18 vs 16, rel 3
    all differ), while **round-outs (sampled tokens) matched until rel 9**, then diverged. That is a
    **decode Draft-phase draft-proposal divergence**: the eager Draft phase produces different
    next-draft proposals for the 2nd-in-time request under graph mode while the target argmax is
    still the same for several rounds. Next probe: hash `mtp_host_egress->target_hidden` /
    `target_continuation_hidden` / `next_hidden` per round (graph vs eager) and layer-level verify
    hidden to find where the hidden difference enters; also whether the draft-block ffn's host/pool
    placement differs on those rounds.
- The earlier C4 probe run `t70_x1_c4_ABC_probe` (order 4089, 4034, 4059, 4076) drifted on the
  2nd-in-time **4034** via the other flavour: its first round-in anchor=2 and drafts
  `13190,220,16` = request 1's values, AR chain `13190@4034,220@4035,16@4036` = request 1's chain.
  So the 2nd-in-time request can be hit by (a) full prefill-finalize contamination (previous
  request's anchor/chain) or (b) a decode Draft-proposal divergence after a correct prefill.
- StateImageStore handles: every install has read==write, descriptor 0, `dev_resident=1`,
  `host_resident=0`, slot 0, fork=0; epochs increment monotonically (2,3,4,7,10,13 in one run);
  occupancy shows 2 states once several requests are admitted (device 1 + host 1-2). During a
  request's two prefill chunks the descriptor/epoch advances (e.g. desc0/epoch7 -> desc2/epoch8,
  occ 2 -> 1). **Eager C4 (`t70_y2_c4_eager_probe2`, all four hashes exact) shows the identical
  descriptor/epoch/occupancy pattern**, so there is no graph-specific StateImageStore handle or
  epoch anomaly at this granularity. (StateImageStore handle identity is therefore not the cause.)
- Graph stays env-only EXPERIMENTAL; candidates remain default-OFF env-gated; no R/final5 change.

## P2ai: per-round MTP hidden-frame hashes (graph vs eager) — drift run reproduced the prefill-draft flavour; when prefill is right the hidden frames match round for round

- New probe (env `NINFER_SPEC_HIDDEN_PROBE`, reverted): per MTP round, row-0 D2H FNV hashes of
  `target_hidden` (th, 65536 B), `target_continuation_hidden` (tch, 16384 B), `next_hidden` (nh),
  `ar_hidden` (ah), `ar_conditioning` (ac) - printed `pre-draft` (after VerifyAccept+sync) and
  `post-draft` (after the eager Draft pass).
- C4 graph + A+B+C run `t70_z1_c4_ABC_hidden` (order 4034, 4076, 4089, 4059): drift on the
  2nd-in-time **4076** (132 tok, acc 72/180 vs eager 165 tok, 97/204; hash not compared). Its round-in
  rel 0 is `anchor=40 drafts=1459,914,498` vs eager `1459,248046,2`: **draft0 correct, drafts 1-2
  wrong** (the wrong draft2 `498` equals the previous request 4034's draft2 = its chain's last
  draft). So this run again is a **prefill-draft contamination** (round-in differs from rel 0); all
  hidden hashes differ from rel 0 as a consequence. It is a *partial* overwrite of the previous
  request's `io.mtp->draft_tokens`, not the whole previous chain.
- Exact requests: 4034 (1st) had all 97 rounds identical graph vs eager in round-in/out and all five
  hashes. 4089 and 4059 (3rd/4th in time): round-ins/outs and all hashes equal every round except
  `pre-draft` at rel 0, where only the leftover scratch fields (nh/ah/ac from the previous request's
  Draft; overwritten by this request's Draft, post equals eager) differ; th/tch match. So when the
  prefill drafts are right, the verify hidden frames are bit-identical per round - no hidden-level
  divergence was observed in a matched-input round, so the y1 "decode Draft-proposal divergence"
  flavour (round-ins equal rel 0-1, drafts differ at rel 2) did not reproduce in this run.
- Draft-block stream state at round start (`[spec-mtp] state ... mtp bank=120 set=106
  h=c29efb49d4201212 cap=106 resident=106`) is **identical in graph and eager every round**; text0
  state hashes differ only after the drafts/routing differ (expected). No draft-block stream set
  difference at round granularity. (SPLIT_LAYER_TRACE host/pool address comparison not run.)
- Probe overhead changed which flavour reproduces (z1 with the hidden syncs: prefill-draft
  contamination; y1 with the state-probe syncs: decode Draft divergence) -> timing sensitive.
- Conclusion: no fix isolated. Remaining leak is the shared per-program MTP scratch
  (`io.mtp->draft_tokens` / `ar_conditioning` / `ar_hidden` / `next_hidden`) being read by the next
  request while it still holds (a possibly partial mix of) the previous request's values; the fix
  direction is a proper per-request reset/ownership of that scratch at prefill start (or a
  request-boundary sync that drains before the next prefill finalize), not the verify graph hidden.

## P2aj (CPU-only, not built): candidate D prepared — per-request MTP scratch reset + request-boundary sync

- Patch `.temp/task70/candidate_D_reset_mtp_scratch.patch` against HEAD `b3fb2a372` (git apply --check
  OK, binding.cpp +40 lines); README `.temp/task70/CANDIDATES.md`. HEAD already has candidates A/B/C
  (b7c6fc794) env-gated default OFF, so D applies on top of them.
- Hook `ProgramImpl::initialize_prefill(lane, base)` (called once per request at prefill start):
  - `NINFER_RESET_MTP_SCRATCH=1`: cudaMemsetAsync(0) the shared MTP scratch at request start:
    `io.mtp` draft_tokens/ar_hidden/ar_conditioning/position/target_input_ids/target_positions and
    `io.mtp_decode` ar_hidden/ar_conditioning/next_hidden/ar_positions/ar_rope_positions/
    ar_valid_columns.
  - `NINFER_REQUEST_BOUNDARY_SYNC=1`: `device.synchronize()` at the same point before any reset.
  - Both read the env once (static), default OFF; no default/eager change. No build/GPU run in this
    pass (GPU slot went to task80).
- Test plan on the next task70 GPU slot: build with D (+A/B/C envs); C4 concurrent all-graph +
  A+B+C + NINFER_RESET_MTP_SCRATCH=1 (2-3 runs; compare round-in rel0 vs eager 4076 `1459,248046,2`,
  4034 `1144,264,498`, 4089 `13190,220,17`, 4059 `1144,310,3150`); then add
  NINFER_REQUEST_BOUNDARY_SYNC=1; if exact, C2 concurrent, C1 seq2, eager, gates.

## P2ak: candidate D (MTP scratch reset / request-boundary sync) — negative for C4, both drift flavours persist

- Applied `.temp/task70/candidate_D_reset_mtp_scratch.patch` on HEAD `e71e0466b` (with A+B+C envs) and
  built `ninfer-serve`. Both arms drifted on the 2nd-in-time request; D is reverted (not committed,
  patch kept in `.temp/task70/`).
- `t70_d1_C4_ABC_reset_r1` (A+B+C + `NINFER_RESET_MTP_SCRATCH=1`, order 4059, 4089, 4034, 4076):
  4089 (2nd) drifted `619ae90b`/256, acc 152/309 (eager `efd884a1` 145/328); 4034/4076/4059 exact.
  Its round-in rel0: `anchor=2 drafts=13190,220,98151` vs eager `13190,220,17` -> draft0/1 right,
  draft2 wrong (prefill AR-chain partial contamination still present after zeroing the scratch).
- `t70_d2_C4_ABC_reset_sync_r1` (+ `NINFER_REQUEST_BOUNDARY_SYNC=1`, order 4089, 4034, 4059, 4076):
  4034 (2nd) drifted `a04d5d94`/256, acc 147/322 (eager `f3b6713c` 158/290); others exact. Round-ins
  match eager through rel 2; first divergence at rel 3 (draft1/2: 424,579 vs 3050,1928), round-outs
  match until rel 5 -> the decode Draft-divergence flavour persists as well.
- So zeroing the shared MTP scratch at request start and/or synchronizing the device at the request
  boundary does not remove the C4 2nd-in-time drift; both the prefill-AR-chain and the decode-Draft
  flavours remain. Candidate D not committed; A/B/C stay env-gated default-OFF (`b7c6fc794`).

## P2al (CPU-only): analysis after candidate D negative + next hypotheses + containment gate patch

- D reset only io.mtp/io.mtp_decode tensors and the boundary sync; neither flavour can be
  explained by stale values at request start (d1: AR draft0/1 correct then draft2 wrong ->
  produced inside the loop; d2: rounds 0-2 exact, divergence at rel3 -> after many rounds).
- Shared state NOT reset by D: other RoundState fields (io.token/pos/rope_pos/logits/table rows,
  io.ordinary), persistent prefill_hidden (xf)/hc_.residual/head_sample_output_/work_, **the text
  and MTP KV cache contents** (AR envelope reads visible=P+i; previous request's valid MTP KV up
  to its frontier remains), remaining MtpDecodeState fields (target/alignment/proposal/candidate),
  host ingress/egress arrays, state-image content/host replicas (C4 occ 2-3), host-tier/seat/pivot
  state, and graph capture/replay state (captured verify graph tables; default-ON
  PrefillLayerGraphs cache keyed on len + 4 pointers, all four prompts have tail T=2).
- Top next probe X1: per-AR-step hashes (ar_conditioning/ar_hidden/position/draft output, xf/
  mtp_ids) + MTP KV slice hash at positions P..P+2 graph vs eager; arm X1b: env-gated zero of the
  MTP KV row before prefill; cheap arm: NINFER_PREFILL_GRAPH=0. Discriminates: same step inputs
  but different output -> MTP KV residue; different step input -> mtp_prefill_chunk/xf.
  X2: repeat hidden-probe run until decode-Draft flavour repeats, compare pre/post at the
  divergence round; pre-draft equal + post differs -> Draft pass; pre differs -> verify graph.
  Details in `.temp/task70/D_negative_analysis.md`.
- Containment patch prepared (not applied): `.temp/task70/containment_graph_single_request.patch`
  (decode.cpp +21/-2, git apply --check OK): the MTP graph round is only taken when
  max_concurrency == 1; with a larger admission window the round runs eagerly with a one-time
  message. Evidence: C1 and sequential C1 seq2 exact at max_concurrency=1; C2 concurrent exact
  only with ABC envs; C4 concurrent drifted 7/7. Recommendation: apply the gate, keep default
  eager and graph env-only EXPERIMENTAL; only spend another GPU slot on X1 if still worthwhile.

## P2am: containment gate applied and validated — the MTP graph round is taken only when max_concurrency == 1

- Applied `.temp/task70/containment_graph_single_request.patch` (decode.cpp +21/-2): in
  decode_mtp_batch, `single_request_only = max_concurrency == 1`; only then may a captured MTP
  round be taken. Otherwise a one-time message
  `[spec-graph] max_concurrency=N > 1: MTP round graph disabled for containment (single-request
  admission only); this round runs eagerly` is printed and the round runs the eager body. Default
  (no NINFER_SPEC_GRAPH env) was already eager; graph stays env-only EXPERIMENTAL; candidates
  A/B/C remain env-gated default OFF; D is reverted.
- Validation (graph env = NINFER_SPEC_GRAPH=1 NINFER_CPU_DOORBELL=1 NINFER_CPU_DOORBELL_GRAPH=1
  NINFER_POOL_ADMIT=1 NINFER_POOL_SEAT=1 NINFER_POOL_UPLOAD=1):
  - C1 single graph `t70_c1_containment`: p4034 `f3b6713c` 158/290 exact; EXPERIMENTAL warning
    present, no containment message -> graph round used.
  - C1 seq2 graph `t70_c1seq2_containment_r2`: `f3b6713c` 158/290 + `efd884a1` 145/328 exact.
    (First attempt `t70_c1seq2_containment` died with the pre-existing flaky
    `cudaErrorLaunchFailure: unspecified launch failure` at a pivot; rerun passed. Same flake hit
    `t70_c4_containment` first attempt; rerun passed.)
  - C2 concurrent graph `t70_c2_containment`: `f3b6713c` + `efd884a1` exact; containment message
    present, no EXPERIMENTAL warning -> eager fallback.
  - C4 concurrent graph `t70_c4_containment_r2`: all four eager hashes exact (`f3b6713c`,
    `efd884a1`, `847685d7`, `45837cb9`; 84/189, 145/328, 158/290, 97/204); containment message
    present. C4 graph + A+B+C env `t70_c4_containment_abc`: same four exact hashes.
  - Default no-env C2 `t70_eager_c2_containment`: exact `f3b6713c` + `efd884a1`.
  - Gates `t70_containment`: 24-id exact; PPL 0.161607/1.175399 (1441 scored) pass.
- Conclusion: C2/C4 concurrent with graph env now run the eager round and are exact; graph still
  exact for single-request admission (C1, C1 seq2). Graph stays env-only EXPERIMENTAL.

## P2an (CPU-only): root-cause audit after D — invariant/ownership table, ranked candidates, targeted tests

- Full table + sources in `.temp/task70/rootcause_audit.md`.
- Key audit facts: prefill layer graphs are inactive here (`layer_stack_capturable()` comes from
  `expert_cache->all_experts_resident()`, model_instance.cpp:5756 -> false for the host-tier runs).
  The only graph-only state consists of: the captured verify+accept family (speculative_round_graphs),
  the device admission/seat kernels + CpuDoorbellRuntime mirrors seeded by
  `spec_verify_device_prepare` (ffn.cpp:5789-5869), and the graph-captured pointers into the
  RoundState/MtpDecodeState.
- CF1 (top): `spec_verify_device_prepare` calls `resync_split_set_from_seats()` on EVERY graph
  round (ffn.cpp:5814/5832) which overwrites `static_set_` for all streams incl. the draft block
  (expert_stream.cpp:968-982). P2ad clears it at note_request_begin and in ensure_split when
  !decode_step_, so a small (<=8 col) Draft/prefill-tail step (decode_step_==true) can still use
  the graph-churned static set. T1: print draft-block split_set hash + decode_step_ at Draft entry
  in a decode-flavour run (round-start state line was identical graph vs eager in z1, but z1 was
  the prefill flavour; Draft entry was never printed).
- CF2: candidate C only holds the backfill window across publish snapshot->hold; graph rounds run
  no ensure_split, so device_held_/begin_layer generations do not rotate and the seat snapshot
  used for placements is the graph-churned one. T2: snapshots of seats/device_held at request1
  end, request2 start, first Draft vs eager.
- CF3: MTP KV residue (not reset by D): AR/prefill appends write positions P..P+2 with envelope
  visible=base_i+T+i; any position not rewritten shows the previous request's KV; draft0 always
  correct (mtp_prefill_chunk on the prompt columns) and the error starts at AR step 1/2. T3 = hash
  MTP KV at P-2..P+2 around the AR loop + env-gated zero of the request's MTP KV row at
  initialize_prefill.
- CF4 state-image content/host replica (labels matched eager), CF5 RoundState members outside D's
  reset list (io.token/pos/rope_delta/logits, prefill_hidden, work_, host arrays) - lower priority;
  T = P2ah finalize hash extended to xf/mtp_ids/positions in a prefill-flavour run.
- Rule out list: lane/state-slot, handle epochs, hidden hashes, scratch reset alone, prefill layer
  graph cache, draft-block round-start state line. Recommended next slot: T1 + T3 in one build.

## P2ao: T1/T3 targeted verification + NINFER_HOST_FILL_THREADS=1 arm — xf already differs (prefill residual), T1 bookkeeping identical, threads=1 still drifts

- Built with the containment gate plus a TEMPORARY probe-only escape hatch
  (`NINFER_GRAPH_MULTI_PROBE`, decode.cpp, UNCOMMITTED, removed before any commit) so the graph round
  can run at max_concurrency>1 again. T1 probe (NINFER_T1_PROBE): draft-block stream Gate split_set
  hash / mask hash / cap / resident / decode_step / planned_tier / device_held counts at round-start,
  draft-entry and post-draft (host-only reads). T3 probe (NINFER_T3_PROBE): per-AR-step D2H hashes in
  the prefill final chunk (draft, ar_conditioning, ar_hidden, xf) + positions.
- T1 result: **zero differences** graph vs eager in any round (incl. all rounds of the drifting
  2nd-in-time request) in three C4 graph ABC runs: t1c (order 4076,4059,4089,4034; drift 4059
  round-in rel0 anchor=2 drafts=13190,220,19), t1d & t1e (order 4034,4076,4089,4059; drift 4076
  round-in rel0 drafts=1459,914,248046 vs eager 1459,248046,2). CF1/CF2 bookkeeping not the carrier.
- T3 result (KEY): in t1e the drifting 4076's final prefill chunk already has a different
  conditioning frame: graph `step=0 base=4074 T=2 draft=1459 ac=783b3b99… ah=83fe5745… 
  xf=03193c79b4425480` vs eager `draft=1459 ac=d19564d6… ah=834b0ca4… xf=533403975d5c0b9a`.
  draft0 is the same (1459) but xf (the residual/MTP frame from prefill_hidden) differs BEFORE the
  MTP block; ac/ah then follow. The other requests' xf hashes equal eager (4034 b6865f17…, 4089
  169da0fb…, 4059 a6737f9c…). => the corruption is **upstream in the target prefill forward /
  residual frame** of the 2nd-in-time request (wrong expert bytes or state), not the MTP AR/KV.
- NINFER_HOST_FILL_THREADS=1 arm (task81's decisive test): the env makes ensure/fill_ahead use
  fill_locked with mutex_ held across the whole fill (host_expert_residency.h:988-1013). With the
  guard floors it could not finish: free memory collapses to ~1-3 GB during threads=1 startup (the
  serial fill demand-pages the mapped artifact; guard kills at its 6000/3500/1200 MB floors at
  18-31 s, minfree 1.0 GB last try). One unguarded run completed (t70_ft1_c4_ABC_noguard, order
  4059,4034,4089,4076): **still drifted** - 4034 (2nd) `204183fa`, 4089 (3rd) `dfbee9fe`, 4059 and
  4076 exact (free_after 1911 MB). => under threads=1 snapshot_slots/arena_image (both lock mutex_)
  cannot observe a mid-fill slot, yet drift persists: the "phase2 unlocked publish-before-bytes"
  window is not sufficient to explain the drift (or another window remains: pivot snapshot->hold,
  which candidate C does not cover).
- Next candidates: (a) pending-slot probe (fill_pending bitmap counted at snapshot_slots/arena_image)
  to see if pending slots are actually named in the drifting request; (b) cover the pivot
  snapshot->hold class (audit 2.1/2.3) the same way C covers publish; (c) implement the readiness
  bitmap as correctness hardening and retest.

## P2ap: escape hatch removed + clean rebuild; layer-level hash probe prepared (CPU-only, compile-checked)

- Reverted the temporary `NINFER_GRAPH_MULTI_PROBE` escape hatch from decode.cpp; tree is clean at
  `7f5e302e8`; rebuilt all three exes clean (no probe/escape strings; containment message present):
  ninfer-serve 08ca5d3a7c92f06d…, ninfer 791725e7bb25576b…, ninfer-perplexity 90b67b60646c1457…
- Next probe prepared: `.temp/task70/probe_layer_hash.patch` (text.cpp +48, compile-checked then
  reverted; `git apply --check` OK), env `NINFER_LAYER_HASH_PROBE=1`, only for small prefill chunks
  (`x.ne[1] <= 8`, the final chunk):
  - `[layerhash-start] base_i=.. len=.. T=..` before the layer stack in prefill_impl;
  - `[layerhash-seed] tokens=.. x=.. res=.. norm=.. in=.. out=.. inj=..` right after `hc_stem`
    (hashes the embedding x and hc_ roots before layer 0);
  - `[layerhash] layer=.. tokens=.. res=.. norm=.. in=.. out=.. inj=..` after each `run_one_layer`
    in `run_layers`; FNV over tensor bytes (D2H+sync). First differing layer/field vs eager names
    the operator (mixer/FFN/hc combine) that first corrupts the residual.
- hc seeding audit notes: hc_stem (qwen3_8_flash/execution/hc.cpp:33) -> workspace::text_hc_roots(
  work_, config_, tokens); hc_=roots; hc_fused_pending_=false; verify_dump_step()=0;
  ops::hc_expand_norm(embedding, weight, eps, residual, normed) writes residual+normalized.
  text_hc_roots allocates residual/normalized [width*streams,tokens] BF16, input/output [width,
  tokens] BF16, injection [count=4,tokens] FP32 from the work_ bump arena; input/output/injection
  are NOT zeroed at seed (hc_mix_into writes input+injection; mixer/FFN write product; hc_combine
  reads injection+product). hc_ is re-seeded by every run_layers call (per chunk/pass).
- To run the probe under C4 graph, bypass the containment gate temporarily with
  `.temp/task70/graph_multi_escape.patch` (same `NINFER_GRAPH_MULTI_PROBE` override, NOT for commit).
  Plan: apply both patches, build serve; C4 graph ABC + layer probe + SPEC_TRACE, and an eager run
  with the same probe; compare seed + per-layer hashes for the drifting 2nd-in-time request.

## P2aq: layer-hash probe result — first difference at layer 1 (linear_attention / GDN mixer), inputs equal, product differs

- Applied probe_layer_hash.patch (layer hashes) + graph_multi_escape.patch (temporary), built serve.
  Runs: `t70_lh1_c4_graph` (C4 graph ABC + probe, order 4089,4059,4034,4076; drift 4059 2nd-in-time
  `2b2dd811`), `t70_lh2_c4_eager` (same probe, eager, all exact); stage addition:
  `t70_lh3_c4_graph_stage` (order 4076,4059,4089,4034; drift 4059 `28a98641`) and
  `t70_lh4_c4_eager_stage`.
- Layer hashes (small prefill chunks len<=8: the last two chunks of each prompt: base 4052 len5 and
  base 4057 len2 for 4059; likewise 4027/4032, 4069/4074, 4082/4087): for the drifting prompt both
  chunks have layer 0 equal to eager, **first differing layer = 1**; all other prompts' chunks all
  layers equal. Seed (x, residual, normalized) equal for all. (seed in/out/inj are uninitialized
  work_ leftovers - in/out/inj differ in the final chunk but that is not meaningful.)
- Stage hashes inside layer 1 (linear_attention, GDN; layer_types from artifact metadata: L0..2
  linear_attention, L3 indexed_attention, 10 indexed/30 linear):
  - after the mixer combine (stage=mixer): `hc_.input` and `hc_.injection` are EQUAL to eager;
    `hc_.output` (the GDN mixer product), `hc_.residual`, `hc_.normalized` DIFFER.
  - layer 0 mixer stage and all other stages before layer 1 equal.
  => the first operator whose output differs is **the GDN mixer (gdn_mix) of layer 1**, with the
  same mixer input/injection. Not hc_stem, not hc_mix_into, not MoE/FFN (host expert bytes),
  not an attention layer (indexed layers are 3,7,...).
- Caveat: only len<=8 chunks were hashed (cost); the first big chunk (len 4052) was not probed, so
  the divergence may have started there (layer 1 GDN state update) and only becomes visible in the
  following chunk. Remaining candidates: GDN linear-attention state (conv/SSM state slice of layer 1
  in the state image) or its per-chunk valid-columns/envelope/slot binding after a graph request.
- Probe state: probe_layer_hash_stage.patch (+ stage hashes) saved in .temp/task70; all patches
  reverted, tree clean, exes rebuilt (serve 2f14bbe3f87e4372…, ninfer 4868536f1646a361…,
  ninfer-perplexity 43ccc125ecfe193c…), containment message present.

## P2ar: GDN state probe — initial state zero/same; first wrong value is layer-1 recurrent (SSM) state after the big chunk's gated_delta_net; conv state same

- Probe `probe_gdn_state.patch` (temp; env NINFER_GST_PROBE): `[gst-start] base_i len T` before the
  layer stack for EVERY chunk (no <=8 filter); `[gst-in]` right before layer 1's mixer: hashes
  `state_.conv_slot` / `recurrent_slot(gidx=compact 1, linear_state_source_slot_)` plus layer 0's
  (compact 0) state for reference; `[gst-out]` after gdn_mix: hashes the destination slot conv +
  recurrent for layer 1.
- Runs: `t70_gst1_c4_graph` (C4 graph ABC + probe + escape; order 4076,4034,4089,4059; drift 4034
  `2fbca443`), `t70_gst2_c4_eager` (same probe, eager, order 4059,4089,4034,4076).
- Grouped by prompt (chunk lens): every prompt except the drifting 4034 has identical in/out hash
  for every chunk. For 4034 (chunks 4027,5,2):
  - chunk 4027: gst-in conv1=b1c3695b6c660383 rec1=16369f44951d0383 which are EXACTLY the FNV of
    zeros (state reset is correct; same as eager); conv0/rec0 also same as eager.
    gst-out: conv1=aba049069464ff00 SAME as eager; **rec1 G=3ff215bc397133c7 vs E=727be02c6646ef8f DIFF**.
  - chunks 5 and 2 inherit the rec1 difference (conv1 still equal: bef8b431…, 626120a7…).
  - src=dst=0 in both runs (same slot binding); base_i/len/frontier same.
- => state image content is NOT stale and NOT mis-addressed (initial state zero in both, same
  selectors). The first wrong result is the **recurrent (SSM) state write of layer 1 inside the
  big chunk's gated_delta_net**, while its conv state and layer 0's state are equal. That bad
  state is what makes the layer-1 mixer output differ in the following chunks.
- Next discriminator: hash q/k/v/g/beta before gated_delta_net for layer 1 of the big chunk (control
  projection + conv outputs) graph vs eager; if all equal -> inside gated_delta_net chunked path /
  workspace; else projection/conv. Also check the other 29 GDN layers' state after the big chunk.

## P2as: GDN input probe — q/k/v/g/beta AND h already differ at layer 1 of the big chunk (so not the chunked recurrence); all GDN layers except layer 0 differ after big chunk

- Probe `probe_gdn_input_state.patch` (temp; env NINFER_GDN_IN_PROBE + NINFER_GDN_ST_PROBE on top of the
  gst probe): [gdn-in] just before `ops::gated_delta_net` for gidx==1 hashes the full-T operands
  `h, q_recurrent, k_recurrent, vv, g, beta`; [gdn-st] after every linear layer for tokens>8 hashes
  conv+recurrent state (destination slot) of that layer.
- Runs: `t70_gdnin1_c4_graph` (C4 graph ABC; order 4034,4059,4076,4089; drift 4059 `eccdac71`,
  ctok 111) and `t70_gdnin2_c4_eager` (order 4059,4089,4076,4034).
- Every prompt except the drifting 4059: [gdn-in] equal and [gdn-st] equal for all chunks.
- Drifting 4059, big chunk (len 4052):
  - gst-in state same zeros (conv1=b1c3695b… rec1=16369f44…) and conv0/rec0 equal;
  - **[gdn-in] ALL of h,q,k,v,g,beta DIFFER** (not only q/k/v tails; h differs too);
  - gst-out conv1 equal, rec1 differs; [gdn-st] after the big chunk differs for all 30 linear
    layers EXCEPT layer 0 (layer0 conv/rec state equal) -> layer 1 is NOT unique; the diff
    cascades.
- Because the operands differ (h included), the gated_delta_net chunked kernel is not the cause
  in this run: the divergence is upstream of layer 1's gdn_mix. layer0's GDN state equal but
  layer1's input h (= hc_.input after layer0's post-mixer combine/FFN + hc_mix_into) differs,
  so the difference arose between layer0's GDN mixer state write and layer1's mixer input
  (layer0 hc_combine / FFN / post-attention hc mix).
- Contrast P2aq (same prompt 4059 drift, another run): layer0 fully equal, layer1 mixer `in`
  equal but product differed -> first difference at layer1 mixer. So the first-difference
  location varies run to run (layer0 post-mixer here, layer1 mixer there) - a nondeterministic /
  race corruption in the prefill forward (FFN/MoE or hc combine path), not a deterministic GDN
  defect. GDN chunk-width env arms (16/64) not run: inputs already differ, so chunking is moot.
- Next: probe layer0 after its mixer (product/residual after hc_combine, after FFN, post-attn hc
  mix / normalized) for the big chunk to see whether the divergence is layer0's FFN product
  (expert path) or the combine.

## P2at: layer0 stage probe — first difference = layer0 FFN (MoE) product with FFN input/injection equal (mixer/combine equal)

- Probe `probe_layer0_stage.patch` (temp; env NINFER_L0_STAGE_PROBE, layer 0, prefill tokens>8):
  [l0a] after `hc_combine(product, block.post_attention_norm)` (mixer combine);
  [l0b] after `hc_mix_into(*block.post_attention_hc)` (FFN input mix);
  [l0c] after `mlp_tail` (FFN/expert product); [l0d] after the final `hc_combine`.
- Runs: `t70_l0s1_c4_graph` (C4 graph ABC; order 4034,4089,4076,4059; **drift 4089 `9af8d3c2`**)
  and `t70_l0s2_c4_eager` (order 4059,4034,4089,4076).
- Per token count (4082 = prompt 4089's big chunk): l0a equal, l0b equal, **l0c differs in `out`
  only** (`in`, `inj`, `res`, `norm` equal), l0d differs (res/norm/out) -> downstream.
  => first corrupted operator = **layer 0's FFN / MoE expert product** in the big chunk; its input
  and injection are equal, the GDN mixer output (l0a) is equal.
- This is a different first location than the P2aq run (drift 4059: layer0 fully equal then layer1
  mixer) - consistent with the run-to-run varying, nondeterministic corruption seen in P2as.
  In this run the FFN/MoE path is the first to differ (host-expert bytes / routes / placement).
- Next: probe inside layer0's FFN for the big chunk: route ids / expert placement table / host slot
  addresses during that FFN (bank 0,1,2), and compare the FFN product against a recomputation or
  eager; correlate with host-fill/ahead state at that moment.

## P2au: layer0 FFN internals probe + task83-H1 discriminators — routes identical; big chunk has host=0 and addr=values; alias0 / async0 still drift on C4

- Probe `probe_l0ffn.patch` (temp; env NINFER_L0_FFN_PROBE, bank 0, columns>=1000), taken just after the
  router: hash ids / coefficients / shared_coeff; split set/mask hash; per-expert slot map hash +
  host-slot snapshot hash for all 3 roles; host_routes/cpu_routes; fill_ahead/fill_pending.
  - `t70_l0f2_c4_graph` (order 4059,4089,4034,4076; drift 4089 `7c340a2a`) vs `t70_l0f3_c4_eager`:
    **ids/coef/shared hashes are EQUAL for every prompt incl. the drifting one** -> router output
    identical. mask hash equal; set hash / slot-map hashes / host-snapshot hashes differ (pool
    seating churn, same semantics: mask equal). Drifting 4082 chunk: host_routes=3 both,
    cpu_routes=0, fill_ahead=0, fill_pending=0 at this point.
- Task83 H1 discriminators (C4 graph ABC + escape):
  - `t70_h1_splitlayer_graph` (NINFER_SPLIT_LAYER_TRACE=1; drift 4034 `53df7bf9`, 160/283) vs eager
    reference: for the big chunks (4027/4082/4069) **host=0 everywhere and addr==values everywhere**
    (no addressability loss, no host placement used); only distinct/seats counters differ slightly
    (seat churn; e.g. 4027 bank6 distinct 197 G vs 196 E; 4082 bank3 seats 183/191/183 G vs
    183/183/183 E). tokens=4052, 4096, 486 identical.
  - `t70_h1_alias0_graph` (NINFER_PREFILL_HOST_ALIAS=0): still drifts (4034 `601a8ec0`, 150/311).
  - `t70_h1_async0_graph` (NINFER_HOST_FILL_ASYNC=0): still drifts on C4 (4034 `0b9d459e`, 155/298);
    earlier it fixed C2 only.
  => H1 (host-placement published before this layer's async fill) does not explain the big-chunk
  FFN corruption: the big chunk runs entirely on the device pool (host=0), all routes addressed
  (addr=values), and alias0/async0 do not fix C4.
- Next: the device-pool FFN compute itself: seat maps differ graph vs eager (seats counters above),
  check the device expert weights/upload/seat mapping for the big chunk (e.g. whether the wrong
  product corresponds to stale device expert bytes), or recompute the FFN product on device.

## P2av: task84-T1 probe — validate_slot_bytes TRUE for all sampled routed experts, offsets consistent; FORCE_REUPLOAD does not fix → stale-ready not confirmed

- Probe `probe_l0_validate.patch` (temp): adds temp `ExpertStream::probe_cache()` accessor; after the
  layer-0 ensure() for the big chunk (columns>=1000, bank 0): sample the first 8 distinct routed
  experts of fetch.ids; for Gate/Up/Down print entry_state(offset,ready,queued), expert_slot,
  `validate_slot_bytes(...)` (vs artifact), run.offsets vs cache->slot_offset, layout/bank
  generations, seat count. Env NINFER_L0_VALIDATE_PROBE.
- Runs: `t70_l0val1_c4_graph` (order 4034,4059,4089,4076; **drift 4059 `7615f0a2`**, ctok 184) vs
  `t70_l0val2_c4_eager` (all exact).
  - graph: 120 validate rows (5 big chunks x 3 roles x 8): **ready=1 120/120, queued=0,
    valid=1 120/120** (`validate_slot_bytes` true), run_off == slot_off == entry_off for all,
    unready=0. eager also 120/120 valid.
  - laygen graph 378,846,1201,1574,1961 vs eager 366,834,1189,1562,1949 (+12), bankgen equal;
    seat counts slightly differ (e.g. 196 vs 197) — seat churn, not wrong bytes.
  => sampled routed experts' device slot bytes match the artifact and the offsets agree.
- `t70_l0fr1_c4_graph` with NINFER_FORCE_REUPLOAD=1 (invalidate_ready for every mask=1 expert of the
  three roles + prepare(keys) + wait_for_progress before the GEMM; [force-reupload] bank0 keys
  679..709 per chunk): **still drifts twice** (4076 `b3fbd6d5`, 4034 `d4b0a595`; 4059 + 4089 exact)
  => re-uploading the whole wanted set does not fix; T1 (stale ready) not confirmed.
- (t70_l0dev1_c4_graph ran the device-pool pointer/offset probe with no eager reference - not
  analysed; superseded by the validate probe above.)
- Next: task84 T2 (in-flight arena upload source / uploads_settled window), device offset table
  generation / expand changed-only, and other seat/upload ordering arms.

## P2aw: task84-T2 env arms all drift; T4 device offsets/mask probe shows device==host (mism 0) after ensure in drifting graph runs; FORCE_EXPAND does not fix

- T2 arms (C4 graph ABC + escape):
  - `t70_t2_tailwait_graph` (NINFER_UPLOAD_TAIL_WAIT=1): drift 4089 `59440f42` (151/310).
  - `t70_t2_stagingsync_graph` (NINFER_STAGING_SYNC=1): drift 4059 `d9c71154` (131/261).
  - `t70_t2_singlesubmit0_graph` (NINFER_UPLOAD_SINGLE_SUBMIT=0): drift 4089 `0b8d4b76`.
  -> no upload-ordering arm removes the drift (T2 not confirmed).
- T4 probe `probe_t4_offtbl_forceexpand.patch` (env NINFER_L0_OFFTBL_PROBE): after layer-0 ensure
  for the big chunk, D2H `view.offsets` (device) and `mask_device` and compare with host
  `split_offsets_host` / `split_mask_host` per role; print mismatch counts + bias/stride/codes ptr.
  - `t70_l0off1_c4_graph`: no drift (all exact); 15 rows mism=0 maskMism=0.
  - `t70_l0off2_c4_graph`: drift 4059 `0113217f`; still mism=0 maskMism=0 (15 rows).
  - `t70_l0off3_c4_graph`: drift 4034 `8d4cb6ef`; mism=0 maskMism=0.
  - `t70_l0offE_c4_eager`: exact; mism=0.
  => the device offsets/mask tables equal host after ensure even in drifting graph runs; the
  "stale verify table" T4 state is not observed for layer 0 (changed/placement_published flags
  were not printed).
- FORCE_EXPAND: temp env at the `if (changed)` gate in publish_split_run (changed=true
  unconditionally): `t70_forceexp1_c4_graph` still drifts (4059 `5f6120c9`, 65/159).
  => T4 not confirmed by the force-expand arm either.
- T2 and T4 both negative on their direct probes; next suspects: host_flags/host_offsets device
  tables (host=0 -> should be all zero), routed_swiglu device-side `routes.coefficients` buffer,
  or the seat/offset device table at non-zero layers.

## P2ax: device router data equal; all-layer device offset/mask tables equal host (T4 negative everywhere); S1 seat-upload busy probe 0 hits; no-seat env arm disables graph

- Probe `probe_routerdev_seatrace.patch` (env NINFER_L0_ROUTERDEV_PROBE), after layer-0 ensure for the
  big chunk: D2H routes.ids (compare with host fetch.ids) / routes.coefficients / shared_coeff;
  D2H view.host_flags / host_offsets (nonzero counts); for ALL banks+layers D2H view.offsets and
  mask_device vs host mirrors (print only mismatches).
- Runs: `t70_l0rd1_c4_graph` (order 4089,4034,4076,4059; **drift 4034 `2dccc325`, 4076 `1fcc8cf7`**)
  vs `t70_l0rd2_c4_eager` (all exact).
  - routes.ids: idmism=0 every chunk (hostIdsH == devIdsH); devCoefH and devSharedH equal graph vs
    eager for every chunk -> the device-side router data the FFN consumes is correct.
  - host_flags/host_offsets device tables are NOT zero and their nonzero counts differ graph vs
    eager per chunk (4096: 48 vs 49; 4082: 26 vs 61; 4027: 31 vs 58; 4069: 59 vs 26; 4052: 60 vs
    26) - the host-leg placement depends on seat churn (no host mirror was read to compare).
  - `[l0devtbl]` mismatch lines: 0 -> device offsets/mask equal host for all 3 roles of ALL layers
    and chunks -> T4 negative beyond layer 0 as well.
- S1 attempts:
  - env arm without NINFER_POOL_SEAT / NINFER_POOL_UPLOAD: graph disabled ("[graph] disabled:
    speculative decoding (mtp) runs the draft path eagerly"), run failed ready=False -> invalid arm.
  - busy counter: globals g_t70_seat_upload_busy / g_t70_seat_upload_entries around
    split_seat_host_upload_layer; print in publish_split_run when busy != 0 during prefill
    (NINFER_SEAT_RACE_PROBE). `t70_seatrace1_c4_graph` (drift 4076 `f7a7ea1a`): **0 hits** -> the
    seat upload service was not inside split_seat_host_upload_layer at any prefill publish; did not
    record entries>0 (service activity not confirmed).
  - S1 not confirmed.
- Next: confirm the seat service is active (NINFER_POOL_UPLOAD_TRACE), or add an explicit drain of the
  service at graph round end / a generation handshake, then re-test.

## P2ay: S2 host_flags device table equals host mirror (mism 0) at layer 0; seat upload service active (29600 poolupload-t lines)

- Probe `probe_l0_hosttbl.patch` (env NINFER_L0_HOSTTBL_PROBE; temp accessor split_host_flags_host):
  after layer-0 ensure for the big chunk, D2H view.host_flags and host_offsets, compare host_flags
  with the host run.host_flags mirror (mism, nonzero counts, devNonzeroHostZero, ptr null flags).
- `t70_l0ht1_c4_graph` (C4 graph ABC + NINFER_POOL_UPLOAD_TRACE=1; order 4089,4076,4034,4059;
  drift 4076 `35b2ef01`): 15 rows (5 chunks x 3 roles): hostNZ == devNZ (4096 48/48/72; 4082
  26/26/40; 4069 30/30/44; 4027 58/58/58; ...), **mism=0, devNonzeroHostZero=0**, flagsNull=0,
  offsNull=0 (host_leg true). The nonzero counts differ graph vs eager legitimately (host-leg
  placement set differs with seat churn).
- `NINFER_POOL_UPLOAD_TRACE=1` gives 29600 `[poolupload-t]` lines -> the seat-upload service is
  active (uploads happen). P2ax busy probe (busy==0 at prefill publish) still 0 hits in a drifting
  run.

## P2az: S2 all-layer check — device host_flags == host mirror for all 40 layers (mism 0), host_leg=1 everywhere

- Probe `probe_all_hosttbl.patch` (env NINFER_ALL_HT_PROBE; temp accessors split_host_leg /
  split_host_flags_host): after ensure for every big-chunk layer, per role: D2H device host_flags
  vs host run.host_flags -> mism / hostNZ / devNZ / dNZhZ / host_leg / flagsNull.
- `t70_allht1_c4_graph` (C4 graph ABC; drift 4059 `f446d6af`, ctok 256): 600 rows (5 chunks x 40
  layers x 3 roles): **mism=0, dNZhZ=0, host_leg=0 rows: 0 (host_leg=1 everywhere), flagsNull=0**.
- => no stale host_flags in any layer of the drifting request; the "host_leg false with leftover
  device host_flags" state does not occur in this configuration. S2 not confirmed.

## P2ba: S1 seat-upload drain at initialize_prefill — pending=0 already (drain no-op), drift persists

- Patch `probe_seat_drain.patch` (temp): global g_t70_seat_pending_slots updated at each
  seat_upload_loop pass = number of layer slots whose mirror gen != last processed gen;
  CpuDoorbellRuntime::seat_upload_drain() spins until pending == 0;
  execution::seat_upload_drain()/seat_upload_pending_count() exported; called at the top of
  ProgramImpl::initialize_prefill when NINFER_SEAT_DRAIN=1 (before the prefill ensure), printing
  pending before and after.
- `t70_drain1_c4_graph` (C4 graph ABC + escape + NINFER_SEAT_DRAIN=1): all 6 initialize_prefill
  calls print **pending=0** before and after -> there were no unprocessed seat-mirror generations
  at prefill start (drain was a no-op). The run still drifted: 4059 `a25ca373`, ctok 256.
- => explicit drain of seat-upload generations before prefill changes nothing; S1 (late mirror
  application) not confirmed. (Service active per 29600 poolupload-t lines; busy 0 at publish.)

## P2bb: split FFN stages — pre-state zero & equal; routed-expert product differs (final differs); shared stage not implicated

- Patch `probe_split_ffn_stages.patch` (env NINFER_SPLIT_FFN_PROBE; layer 0 bank 0, columns>=1000):
  hash `residual` in split_moe_ffn at entry (pre), just before the shared-expert section (routed =
  routed device GEMM + CPU half accumulated, residual still zero-based), and just before
  predict_next/after shared (final).
- `t70_ffnp1_c4_graph` (order 4059,4034,4089,4076; **drift 4034 `258aba40`, ctok 148**) vs
  `t70_ffnp2_c4_eager`:
  - pre equal for every chunk and equal to the FNV of zeros (out buffer zeroed before the FFN in
    both graph and eager -> no stale output/accumulation residue).
  - the other 4 chunks (4096,4052,4082,4069): pre/routed/final all equal.
  - drifting 4027 chunk: pre equal; **routed differs** (G `0d459a1cd54d959e` vs E
    `cbaa4eb0a5f09f4e`); final differs (G `3acfa5c475c7530e` vs E `200764356e95fbcd`).
  => the wrong value appears in the routed-expert product (device routed GEMM + CPU half) before the
  shared expert adds anything; the shared stage is not implicated; out-buffer pre-state is zero in
  both.

## P2bc: M1 flags are off in this run env; M4 cudaDeviceSynchronize at initialize_prefill still drifts

- M1: the run json's tuned_env/extra_env contain none of NINFER_PREFILL_SEGMENTED (default off in
  code), NINFER_EXPERT_RING (nullptr default), NINFER_PREFILL_PLAN (default off). So the layer-0
  big-chunk FFN runs the single-mask GEMM path (not segmented, no ring, no prefill plan).
- M4: temporary code at the top of ProgramImpl::initialize_prefill: if NINFER_DEVICE_SYNC ->
  cudaDeviceSynchronize() and print rc. `t70_devsync1_c4_graph` (C4 graph ABC + escape + env):
  6 lines `[devsync] initialize_prefill rc=0`; drift persisted: 4034 `19cd4e42` (ctok 256;
  4089/4059/4076 exact).
  => a full device synchronize at prefill start does not remove the drift; a device-wide sync would
  have drained every side stream, so M4 (pending side-stream write at request boundary) is not
  supported by this arm.

## P2bd: numeric magnitude of the routed-product difference — 10 of 4027 tokens differ (all 2048 rows), maxabs 0.0188; other 4 chunks bitwise equal

- Probe `probe_ffn_dump.patch` (env NINFER_FFN_DUMP=<prefix>): D2H layer-0 big-chunk `residual`
  right before the shared-expert section (routed device GEMM + CPU half product; pre-state zero) to
  <prefix>.<columns>.bin (BF16, rows=2048) and print columns/rows/dtype/bytes/host-slot count.
- Runs: `t70_ffnd1_c4_graph` (order 4089,4034,4059,4076; drift 4034 `149/317` -> dump 4027) vs
  `t70_ffnd3_c4_eager` (all exact; first eager attempt `t70_ffnd2_c4_eager` crashed with the
  pre-existing flaky cudaErrorLaunchFailure).
- Compare (BF16 bit-exact via numpy):
  - cols 4096/4052/4082/4069: diff_bits=0.
  - cols 4027: diff_bits=20210 of 8247296 (0.245%), confined to **10 token columns** (tok
    1065..3924); all 2048 rows of these columns differ; the other 4017 tokens are bitwise equal.
    maxabs 0.0188, mean abs diff 0.00288 (mean |x| 0.0219, rms 0.0316); rms(diff) 1.81e-4 (~0.57%
    of rms); |diff|>0.01: 203 elements; >0.1: 0; maxrel ~1067 (near-zero denominators).
  - hostslots (host placements Gate) 157/221/219/236/256 across the graph chunks.
- => not a uniform tiny rounding difference (4017/4027 tokens bit-identical): a localized wrong
  contribution for 10 specific tokens (all 2048 rows), magnitude ~0.003 mean abs / 0.019 max —
  consistent with one wrong expert contribution hitting exactly the tokens routed to it.
- Dispatch: missing==0 (addr=values) -> the single `ops::routed_swiglu(... AddResidual, residual)`
  resident-form call (not segmented, ring off); host_leg=1 with differing host placements (seat churn).

## P2be: the 10 differing tokens are EXACTLY the tokens routed to expert 233 (only 10 tokens globally route it)

- Dumped route ids/coefficients (`NINFER_ROUTE_DUMP`, from `t70_routed1_c4_eager`; ids deterministic and
  equal graph vs eager in earlier probes) for prompt 4034 chunk 4027 and crossed them with the
  P2bd diff-token set [1065,2224,2303,2510,2945,3179,3203,3251,3496,3924].
- Expert 233 is routed by exactly those 10 tokens (global token count 10; set equality True).
  Other common experts cover more tokens: 136 (71 tokens, all 10 in diff), 200 (26, 10 in diff),
  232 (61, 4), 249 (874, 8), 206 (295, 7), 251 (672, 6), 254 (386, 5).
- => the wrong contribution is expert 233's route for those tokens (a hot-but-rare expert).
  Next: inspect expert 233's slot/address/host flag/bytes (validate_slot_bytes) and view offsets in
  the drift run; whether its seat/address is wrong or its bytes stale.

## P2bf: expert 233 slot bytes validate true (all roles/chunks), host flag 0, 256-aligned; in the run's drifting chunk its slot/offset are identical to eager

- Probe `probe_e233.patch` (env NINFER_E233_PROBE; after layer-0 ensure for the big chunk): for
  e=233 per role Gate/Up/Down: expert_slot, entry_state, validate_slot_bytes, offsets,
  view.codes + offset address + alignment, device host flag, host slot snapshot.
- Runs: `t70_e233a_c4_graph` (order 4089,4059,4034,4076; **drift 4059 130/285**, ctok 225) vs
  `t70_e233b_c4_eager` (all exact).
- All 15 rows: ready=1, queued=0, **valid=1** (validate_slot_bytes true), hflag=0, addr aligned 16
  and 256, stride 655360 (gate/up) / 786432 (down).
- Drifting chunk columns=4052: expert-233 slot identical graph vs eager (gate 7229, up 6847,
  down 487), offsets/entry_off/address identical, hflag=0 both.
- Other chunks: slots differ graph vs eager (seat churn) but valid=1 everywhere.
- Weight-slice hash did not run (condition off+256 <= code_stride false; off ~5.7e9 >> stride;
  blen=0) - validate_slot_bytes covers bytes.
- Caveat: this run's drift prompt is 4059 (chunk 4052), while the P2be e233 token-diff was for
  prompt 4034 chunk 4027 in an earlier run; but e233's slot bytes validate everywhere anyway.

## P2bg: same-run diff->routes cross-check — this run's bad expert is 243 (817 tokens); single expert again (not fixed to 233)

- Probe `probe_rundump.patch` (env NINFER_RUN_DUMP=<prefix>): one build/run writes route ids/.coef and
  prints per-expert slot/offset/host-flag/host-slot for all 3 roles after layer-0 ensure for each big
  chunk, plus the routed product (residual before shared) .routed.bin.
- Same graph run `t70_rund1_c4_graph` drifted on 4034 `c5443cb3` and 4089 `bb3e4797` (4059, 4076 exact).
  vs `t70_rund2_c4_eager` (all exact).
  - routed product diff: only chunk 4027 (prompt 4034): diffbits 1651578; diff tokens **817**.
  - chunk 4082 (prompt 4089) routed product is bitwise equal although 4089 drifted -> that drift is
    later-stage, not layer-0 FFN.
  - routes.ids equal graph vs eager; experts whose token set == diff set: **[243] only**
    (expert 243 is routed by exactly those 817 tokens, avg weight ~0.11-0.16, positions mostly 1..6).
  - e243 slots in the drifting chunk differ graph vs eager: gate 7177 vs 6795 (off 5703860224 vs
    5453512704), up 6795 vs 6993, down 435 = 435; hflag=0 both; host-slot snapshot differs.
- Across runs: e233 = 10 tokens (rare), e243 = 817 tokens (common) — the bad expert is not fixed;
  in each drifting run exactly one expert's token set equals the differing token set.
- Next: validate_slot_bytes for the found expert in the same run (probe used only slot/flags here),
  and per-route contrib/gate/up isolation for e243.

## P2bh: e243 gate & up seat bytes validate FALSE — the ONLY invalid slots with a seat in the drifting run; down valid; eager all valid

- Same-run probe `probe_rundump_evalall.patch` (rundump + env NINFER_EVALALL_PROBE): after layer-0
  ensure for each big chunk validate_slot_bytes for ALL 256 experts x 3 roles (plus tok count from
  fetch.ids, slot, offset), and the routed product dump.
- `t70_ev1_c4_graph` (order 4059,4034,4089,4076; **drift 4034 97/216**, ctok 169) vs
  `t70_ev2_c4_eager` (all exact).
  - routed-product diff: only chunk 4027, diffbits 1652218, 817 tokens = token set of expert 243
    (exactly one expert again, identical to P2bg).
  - validate: graph 3840 rows; valid=0 mostly absent (slot=-1). Among rows with a slot>=0:
    **exactly 2 invalid**: e243 gate slot 7177 valid=0, up slot 6795 valid=0 (hflag 0, hslot 5778 /
    5780); down slot 435 valid=1. Eager: **0 invalid with slot** (same down slot 435 valid=1;
    eager gate 6795 / up 6993 valid=1).
  - the bad slots belong uniquely to e243 (one slot per expert); graph gate 7177 / up 6795 are not
    any other expert's slot in that role.
- => e243's gate/up seat bytes are stale/wrong (not its artifact image) in the drifting run; the
  down seat is right. The 817-token product diff is exactly the tokens routed to e243.
- Next: identify what image is in slots 7177/6795 (validate against other experts), trace who wrote
  them (seat restore / upload timing).

## P2bi: the stale seat holds ANOTHER expert's image — e233 down slot 486 == e249 image, ready=1 queued=0 (drift 4089/4082)

- Probe `probe_inv_match.patch` (env NINFER_INV_PROBE): after layer-0 ensure for the big chunk,
  validate all slot-bearing experts (per role); for each invalid seat brute-force which other
  expert's artifact image matches that slot; print ready/queued/entry_off/off.
- `t70_inv1_c4_graph` (order 4034,4089,4076,4059; **drift 4089 3503f423**, ctok 256) had exactly one
  `[inv]` line: columns=4082 role=2 (down) e=233 slot=486 valid=0 first=0 got=15 ref=10
  **match_e=249** ready=1 queued=0 entry_off=507248640 off=507248640.
  => slot 486 (e233's down seat) contains **expert 249's down image**; the ready bit is 1 so the
  upload is skipped and the GEMM reads e249's down weights for e233's routes.
- Earlier run: e243 gate/up invalid (match not computed then). So the invalid seat is always an
  OTHER expert's image with ready=1 (same-seat ready shortcut) — stale seat content confirmed.
- Next/fix candidate: invalidate ready whenever a slot's occupant changes on a seat move (seat
  generation / slot owner generation in ready), or validate-on-publish and re-upload on mismatch;
  remove the same-seat keep-ready shortcut in restore_seat_state / split_seat_host_upload_layer.

## P2bj: churn-full-reupload hook makes C4 graph EXACT (all 4 goldens) but is very slow; real fix = generation-aware ready

- Fix-candidate hook `NINFER_SEAT_CHURN_UPLOAD_ALL=1` in `split_seat_host_upload_layer`: when the seat
  snapshot differs from `previous_slots`, invalidate_ready + key + upload ALL experts of the three
  roles (not only the changed-seat set). Tested with `t70_churnall1_c4_graph` (C4 graph ABC + escape):
  all four hashes exact: 4059 45837cb9, 4089 efd884a1, 4076 847685d7, 4034 f3b6713c.
  -> the stale seat content (e233 down slot486 == e249 image, ready=1) is the drift cause and
  invalidating ready + reuploading the whole set removes it.
- Cost: wall 247 s (vs ~28 s), decode 3.7 tok/s -> unshippable as-is; needs a cheaper
  generation-aware ready (slot-owner/seat generation tag) so only the experts whose slot occupant
  changed between host observations are invalidated (the host snapshot compare misses a slot that
  went A->B->A or was overwritten between observations).
- Containment fallback (max_concurrency>1 eager round) remains in place.
- Patch saved: `.temp/task70/probe_churn_upload_all.patch`.

## P2bk: owner-aware ready invalidation (WIP) — slot_expert_owner tagged at upload publish; C4 graph still drifted once (4089), 3/4 exact; incomplete

- WIP patch `.temp/task70/wip_slot_owner_fix.patch`:
  - ExpertCache::Impl gains `slot_expert_owner[slot]` (kAbsentSlot default), written wherever ready=true
    is published after an upload (single path and the staged publish block), sized with slot_role.
  - `ExpertCache::slot_expert_owner_of(slot)` query.
  - `split_seat_host_upload_layer`: the same-seat skip now requires
    `previous[e] == new_slots[e]` AND `slot_expert_owner_of(new_slots[e]) == e`; otherwise
    invalidate_ready + key + upload.
- Test: rebuilt with escape (graph enabled), `t70_ownerfix2_c4_graph` (C4 graph ABC): wall 29.2 s
  (normal speed), **3/4 exact**: 4076 847685d7, 4034 f3b6713c, 4059 45837cb9 exact, but 4089 drifted
  050d4958. (The previous t70_ownerfix1 run had containment active → eager, all exact, not a test.)
- => owner tag at the upload-publish sites is not sufficient: some stale-seat path is not covered
  (e.g. a ready bit set by adopt_slot/ring, or a seat upload that doesn't go through this loop /
  different ordering). Fix reverted for now; containment still in place; clean tree.
- Next: find the uncovered ready-setting path (adopt_slot, set_resident / ensure upload publish
  path, etc.), or invalidate on seat-generation boundary as well.

## P2bl: owner tags also at adopt_slot ready sites — C4 run1 all 4 exact (29.3 s), run2 drifted 4076 -> still incomplete, reverted

- On top of P2bk (slot_expert_owner at upload publish sites), added owner writes at adopt_slot's two
  ready=true sites (expert_cache.cpp ~2946/2957). Patch `wip_slot_owner_fix2.patch`.
- `t70_ownerfix3_c4_graph` (C4 graph ABC, escape): **all 4 exact** (4059 45837cb9, 4076 847685d7,
  4089 efd884a1, 4034 f3b6713c), wall 29.3 s (normal).
- `t70_ownerfix4_c4_graph` (repeat): **drift 4076 7d2def83** (ctok 119); 4089/4059/4034 exact.
  => still incomplete: another ready-setting / ownership path remains uncovered.
- Remaining ready=true write sites in expert_cache.cpp: upload publish (3764, 6721), adopt_slot
  (2946, 2957) - all tagged now; so the hole is elsewhere (e.g. a slot reassigned in set_resident
  without upload keeps its old owner tag == the expert, or a non-upload path sets bytes).
- Fix reverted; containment intact; tree clean.

## P2bm: owner cleared on set_resident/restore_seat_state slot reassignments — C4 run drifted 4059 -> still incomplete, reverted

- Patch `wip_slot_owner_fix3.patch` (on top of wip2): whenever set_resident releases/assigns a slot
  (both release branches + the free-list assignment) or restore_seat_state changes a row, clear
  slot_expert_owner[old slot] and slot_expert_owner[new slot] to kAbsentSlot.
- `t70_ownerfix5_c4_graph` (C4 graph ABC, escape): **drift 4059 508b0f6c** (ctok 256);
  4034 f3b6713c, 4089 efd884a1, 4076 847685d7 exact. wall 31 s.
  => clearing owner on every reassignment still leaves a stale-seat path; fix reverted, tree clean,
  containment intact.
- Same-run all-slot validate to find the remaining invalid seat was not run in this pass.

## P2bn: owner-v3 same-run validate — remaining invalid seat has owner==expert (e244 gate slot 7203 valid=0 owner=244 ready=1)

- Applied owner-tag v3 (wip3: owner at upload publish, adopt_slot, cleared on set_resident/restore
  reassignments) + all-slot validate/owner probe after layer-0 ensure for the big chunk.
- `t70_ownerfix6_c4_graph` (C4 graph ABC, escape): drift 4059 **e8753e98** (4059 ctok 256);
  4089 efd884a1, 4076 847685d7, 4034 f3b6713c exact.
- Exactly one `[valowner]` line: columns=4052 role=0 e=244 slot=7203 valid=0 **owner=244** ready=1
  queued=0 off=5720899584.
  => the remaining invalid seat carries owner == the expected expert: the owner tag was set to 244
  although the slot bytes are not 244's image (or bytes were overwritten after the tag was set).
  Owner-tag invalidation cannot catch this: bytes and owner disagree.
- Next: find what writes slot 7203 bytes without the owner stamp (upload source corruption, a
  non-upload path, or stamp before copy completes).

## P2bp: owner-v3 valowner+match_e run — invalid seat e233 down slot460 holds e231 image, owner says 233

- Reran after cooldown (`t70_ownerfix8_c4_graph`, C4 graph ABC, escape, owner-v3 + all-slot validate
  with owner and match_e brute force). order 4034,4076,4089,4059; **drift 4076 b9fad789** (ctok 165);
  4034 f3b6713c, 4089 efd884a1, 4059 45837cb9 exact. wall 29.2 s.
- Exactly one [valowner] line: columns=4069 role=2 (down) e=233 slot=460 valid=0 **owner=233**
  **match_e=231** ready=1 queued=0 off=486801408.
  => the slot holds **expert 231's down image** while the owner tag says 233 (the expected expert)
  and ready=1. So the upload stamped owner=233 but the bytes in slot460 are 231's: stale/incorrect
  source or a late overwrite after the stamp.
- Previous run (ownerfix6): e244 gate slot7203 valid=0 owner=244 (match not computed).
- Next: trace the upload that stamped owner 233 into slot 460: source (arena_image / staging),
  turn/destination/completion order; check whether the source bytes were 231's image.

## P2bq: post-cooldown rerun of the owner-v3 valowner+match_e probe (ownerfix8) and arena-verify arm

- `t70_ownerfix8_c4_graph` (after the flaky crash rerun): drift 4076 b9fad789; one [valowner]
  line e233 down slot460 valid=0 owner=233 match_e=231 ready=1 (details P2bp).
- `t70_arenaverify2_c4_graph` (escape, NINFER_ARENA_VERIFY=1, no owner probe): drift 4089 1d4779e7;
  arena verify only ran 3 checks (first 40 hits, banks 120) all "match", 0 MISMATCH -> not conclusive
  for e233 down (probe caps at 40 hits).
- Next: per-key arena source hash for the exact (bank 2, expert 233) upload.

## P2br: per-key bank2 expert233 upload trace — 45 uploads, arena source hash mostly != e233 image (2/45 same233=1), 13 with arena_bytes=0

- Patch `probe_trace233.patch` (env NINFER_TRACE_233): in upload_one, for key (bank==2, expert==233)
  hash the arena_image source, compare memcmp to artifact image of 233 and 231, print slot.
- `t70_trace233a_c4_graph` (C4 graph ABC + escape): order 4076,4034,4059,4089; **drift 4034
  c983e741**; 45 [trace233] upload lines for bank2/e233: only 2 have same233=1 (slot 506 and 460,
  arenaH ab66d83b30e6caa0), 43 have same233=0 (13 of them arena_bytes=0 -> artifact fallback), with
  several distinct arena source hashes (bb87dde8..., 0fde787108cdfca0, ...) that are neither 233's
  nor 231's image by memcmp (could also be size mismatch: same233 only computed when
  arena_bytes == image_bytes).
- => the pinned arena source handed to upload_one for expert233 looked different from the artifact
  in most uploads; candidate root: arena_image returns wrong/stale bytes for some experts.

## P2bs (task-90): arena_image_copy snapshot fix — root cause closed, C4 graph ABC 12/12 exact

- Root cause fix (shared `HostExpertResidency` / `ExpertCache` layer, generic to every model using
  the host expert tier):
  - `src/core/expert_file.h:159`: new `ExpertArenaSource::arena_image_copy(bank, expert, dst,
    capacity, &bytes)` virtual; the default returns false so a source without validated snapshots
    keeps the existing artifact fallback.
  - `src/models/common/text_arch/execution/host_expert_residency.h:1899`: implementation takes
    `backfill_window_mutex_` **then** `mutex_` (same order as every fill entry point), validates
    bank/expert/slot range, `slot_of[expert] == slot`, `slot_bank_[slot] == bank`,
    `slot_expert_[slot] == expert`, image/capacity/slot-stride and arena bounds, records
    `slot_generation_` before the memcpy and rejects if it changed, then memcpy's into the caller's
    buffer. It needs no in-flight lease: the bytes are in the caller's buffer before either lock is
    released. `backfill_window_mutex_` is now mutable only so this const uploader view can take it.
    The old raw-pointer `arena_image()` is left intact for its other callers.
  - `src/core/expert_cache.cpp:3809`: `upload_one` snapshots into this turn's slice of the pinned
    staging slab (same slab + `note_staged()` completion event that already gives artifact reads
    their lifetime), then pushes `{base, snapshot, arena_bytes}` into the batch. There is no raw
    arena slot pointer in the upload batch any more. `arena_image_copy` refusal/mismatch falls
    through to the existing artifact path. `NINFER_ARENA_NO_READ` still forces that fallback.
- Why this closes the observed drift: the fill path's middle phase (`fill_parallel`) writes slot
  bytes holding only `backfill_window_mutex_`; `arena_image()` only took `mutex_`, so it could
  return slot460 for expert233 and the fill could overwrite it with expert231's image before
  upload_one copied. The snapshot now excludes that writer for the actual memcpy and re-validates
  the key/owner/slot mapping first. `uploads_settled()`'s wholesale in-flight clear no longer
  touches this upload path (it is not leased), so it cannot release a slot while upload_one is
  reading it.
- Temporary validation-only escape: `.temp/task70/graph_multi_escape.patch` (adds
  `NINFER_GRAPH_MULTI_PROBE` to `single_request_only`) was applied only for the C4/C2 graph runs
  below, then reverted and the final build rebuilt clean. Containment (`max_concurrency == 1` for
  the MTP round graph), graph default off, final5 and R: were not changed. Final source has no
  escape hatch and `decode.cpp` is unchanged from HEAD.
- Build: MSVC vcvars64 (`H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat`) + `cmake --build build-win
  --target ninfer-serve ninfer ninfer-perplexity`, rc=0. Validation (with-escape) serve sha256
  `6c61bf77…5e02`; final no-escape serve `d5055d75…ebb1`, ninfer `e69f636f…7563`,
  ninfer-perplexity `afeed3fb…6635`.
- C4 MTP graph ABC (concurrency 4, chars 13500, max-new 256, draft 3, graph env + escape, all
  tuned env): three arms all 4/4 responses exact against the eager goldens:
  - `t90_c4_graph_a` wall 30.63 s: 4034 -> `f3b6713c263e4b9e` (256), 4089 ->
    `efd884a101edc6c5` (256), 4076 -> `847685d7133dd673` (165), 4059 -> `45837cb946c8289a` (147)
  - `t90_c4_graph_b` wall 30.97 s: same four hashes (order random).
  - `t90_c4_graph_c` wall 30.73 s: same four hashes.
  - Before the fix the same arms drifted almost every run (P2bp/P2br: e.g. 4076 `b9fad789`,
    4034 `c983e741`); `t70_churnall1_c4_graph` showed full re-upload also makes all 4 exact but cost
    247.09 s. The snapshot fix is 12/12 exact at ~31 s.
- C1/C2 (with-escape build unless stated):
  - C1 graph `t90_c1`: 4034 `f3b6713c263e4b9e`, wall 8.66 s.
  - C1 two sequential requests `t90_c1seq2`: 4034 `f3b6713c…` and 4089 `efd884a1…`, wall 18.28 s.
  - C2 graph escape: two pre-ready warmup aborts hit the known pre-existing
    `cudaErrorLaunchFailure` at a `[pivot] uploads=6221` (error only, not a token mismatch); third
    run `t90_c2c` passed with 4034 `f3b6713c…` + 4089 `efd884a1…`, wall 17.44 s. With the arena
    disabled (`NINFER_ARENA_NO_READ=1`) a fourth attempt `t90_c2_escape_noread` was also exact.
  - C2 containment (no escape) `t90_c2_contain`: both exact, wall 19.26 s (graph round declined
    for containment, eager body).
  - Final no-escape C1 graph `t90_final_c1`: 4034 exact, wall 8.84 s; final no-escape C4 with graph
    env runs the containment eager body (`t90_final_c4_containment`) and is 4/4 exact, wall 34.38 s.
- Gates on the final no-escape build (clean env):
  - q4native 24-id exact (`760 1156 682 … 12 18`), PPL `0.161607 / 1.175399` (1441), pass
    (`source: .temp/task90/gates_t90_final.json`).
  - precision 24-id exact (`760 1156 369 30506 … 20 33`), PPL `0.163670 / 1.177825` (1441), pass
    (`.temp/task90/gates_precision.json`; script `.temp/task90/gate_precision.py`, final5 goldens
    read only).
  - non-MTP sanity q4native serve `--spec none`, C1 4034 prompt, 64 new tokens: ready/ok, wall
    2.51 s, content sha16 `336ef2beaed909fb` (`.temp/task54/t90_nomtp_c1.json`).
- Extra copy cost: `[upload-src]` cum ram per C4 run is 73.3–74.1 GB (the snapshot copy; pre-fix
  trace233 was 72.1 GB). At the documented 25–35 GB/s host memcpy rate that is ~2.1–3.0 s of CPU
  copy work per C4 run, inside upload_one's pick loop and under the two locks; observed wall is
  30.6–31.0 s vs the pre-fix normal C4 band 28–29.3 s (full historical band 25.7–32.7 s). The
  conservative artifact fallback (`NINFER_ARENA_NO_READ=1`, `t90_c4_noread`) is all 4 exact but
  slower at 34.77 s; snapshot is still ~4 s faster than that. No 247 s re-upload cost.
- Scope: applies to every model whose expert uploads go through `ExpertCache::upload_one` with a
  `HostExpertResidency` host tier (the shared `common/text_arch` path; q4native/precision gates
  above covered). It does not cover no-host / Strata engines, which do not use this class. Other
  `arena_image()` users (ring direct feed, probes/preheat) were not converted in this focused fix;
  `uploads_settled()` wholesale clear still applies to those leases.

## P2bt (task-91): containment gate removed after arena snapshot fix — C4 graph 5x/20 exact, C2 3x/6 exact

- `src/models/common/text_arch/program/decode.cpp`: removed the task-70 `single_request_only =
  max_concurrency == 1` containment gate added by 79d4f20be. The MTP round graph now takes the
  captured path whenever `speculative_round_graphs.covers(batch, maximum_frontier)` and
  `spec_verify_device_prepare()` succeed, for any admission width, when the graph is explicitly
  env-enabled. The default remains eager (NINFER_SPEC_GRAPH is still the research opt-in); the
  stale warning claiming C2/C4 still drifts was replaced with the validated status. No other
  default or release changed.
- Regression test: new `tests/test_arena_snapshot.cpp` + `ninfer_arena_snapshot_test` target in
  `tests/cmake/CoreTests.cmake`. It attaches a fake `ExpertArenaSource` to `ExpertCache`, whose
  raw `arena_image()` returns a 0xEE poison buffer while `arena_image_copy()` delivers the image
  and then overwrites the live buffer (the fill's post-copy overwrite). Asserts: both experts use
  `arena_image_copy` with the correct (bank, expert) key and capacity; raw `arena_image()` is never
  called; device slots match the artifact via `validate_slot_bytes`; refused snapshot falls back to
  the artifact; a legacy source using the default `arena_image_copy` (returns false) also falls
  back to the artifact and never reads the raw pointer. Run result:
  `arena snapshot test: snapshots=2 raw_calls=0 fallback=ok legacy_default=ok`, guard rc=0, 0.3 s.
- Build: MSVC vcvars64, `ninfer-serve ninfer ninfer-perplexity` + `ninfer_arena_snapshot_test`,
  rc=0. No-containment serve sha256 `96288e57…ea`; ninfer `defb70ec…e506`; ninfer-perplexity
  `9e06f889…b002`.
- Full graph regression without any escape env (base graph env from P2bs: SPEC_GRAPH + DOORBELL +
  POOL_ADMIT/SEAT/UPLOAD + AHEAD_BARRIER + SKIP_DRAFT_AHEAD + PUBLISH_FILL_WINDOW):
  - C4 `t91_c4_smoke`, `t91_c4_graph_2..5`: **5/5 runs, 20/20 responses exact** (4034
    `f3b6713c263e4b9e`, 4089 `efd884a101edc6c5`, 4076 `847685d7133dd673`, 4059
    `45837cb946c8289a`, completion 256/256/165/147). Walls **30.71, 31.76, 31.26, 31.44, 31.89 s**
    (mean 31.41 s). All 5 logs show the new graph-validated warning and zero "containment" /
    "runs eagerly" lines.
  - C2 `t91_c2_graph_1..3`: **3/3 runs, 6/6 responses exact** (4034 + 4089 hashes above), walls
    **18.12, 18.02, 17.82 s**, all graph (no containment/eager line).
  - C1 graph `t91_c1_graph`: 4034 exact, wall 8.81 s. C1 two-sequential `t91_c1seq2_graph`: 4034
    + 4089 exact, wall 17.94 s.
  - No pre-ready crash occurred in these 8 concurrent graph runs (5 C4 + 3 C2). The two pre-ready
    warmup `cudaErrorLaunchFailure` aborts seen in task90 on the temporary escape build did not
    reproduce here; they were at `[pivot]` before requests and not token drift. Recorded as the
    separate pre-existing warmup flake (task70/mtp-flake-specialist), not caused by the graph
    gate and not a reason to retain the upload-source containment.
- Gates on this no-containment build (clean env): q4native 24-id exact + PPL `0.161607 / 1.175399`
  (1441); precision 24-id exact + PPL `0.163670 / 1.177825` (1441); both pass
  (`.temp/task90/gates_t91_final.json`, `.temp/task90/gates_precision.json`).
- No-spec sanity: q4native serve `--spec none`, C1 4034 prompt, 64 new tokens, ready/ok, wall
  2.29 s, hash `336ef2beaed909fb` (same as P2bs).
- Speed status: exact C4 graph now ~31.4 s vs pre-fix 28–29.3 s normal band; task90/93 account
  this to the 73–74 GiB snapshot memcpy (arena-perf task93 is optimizing the lease-backed
  zero-copy path separately). No default/release/final5/R changes; no ninfer processes left.

## P2bu (task-94): residual arena safety — per-token ring/upload leases, async ring settle, non-leasing probes

- Audit (task92) residuals closed in this pass:
  - `ring_wait_ready()`'s `make_consumer_wait()` branch returned without recording
    `ring_ready_event` or setting `ring_pending_bits`; ahead-ring arena leases were invisible to
    `wait_for_progress()` and could be cleared by the old wholesale `uploads_settled()`.
  - `ffn.cpp` mirror probe and `model_instance.cpp` preheat / ring2 walks called `arena_image()`
    (accidental leases, no settle for the ring2 walk), and the preheat called `uploads_settled()`.
  - `arena_image_device()` set `in_flight_` without counting it / without `arena_device_pending_`
    check; `uploads_settled()` cleared every mark.
- Lease core:
  - `src/core/expert_file.h`: `ArenaLease` (move-only ticket: bank/expert/slot/generation/
    host_ptr/device_ptr/bytes/owner_token) plus virtuals `arena_lease_image`,
    `arena_lease_image_device`, `release_leases(owner_token)`, and non-leasing
    `arena_probe_image`. Legacy `arena_image`/`arena_image_device`/`uploads_settled` remain only
    as compatibility wrappers (below).
  - `host_expert_residency.h`: `in_flight_` is now a per-slot lease **count**; a token -> slots map
    makes `release_leases(token)` token-scoped, unknown/already-released-safe, and idempotent.
    `arena_lease_image` validates under `backfill_window_mutex_` then `mutex_` (same bucket/key/
    owner/generation/stride/arena/readiness checks as the snapshot) and returns a counted ticket;
    the device form additionally requires the published alias and per-slot DMA readiness. Both
    update `in_flight_count_`/peak.
  - Lease-aware slots: dynamic victim scan (already), static-seat claim returns `kNone` when the
    seat is leased, fresh/rewound bump slots skip leased entries, promotion refuses a leased
    source and skips leased room targets, `set_seat_partition` preserves leased dynamic slots
    through a pivot, and runtime enable/disable static-seat transitions refuse while any lease is
    live. A routed fill that sees only leased slots refuses instead of waiting.
  - `uploads_settled()` now releases **only** the reserved legacy token (`1<<62`) used by the
    legacy raw-pointer wrappers; it never clears ring or task-93 pool-token counts. Internal
    callers were converted: `expert_cache.cpp` ring feed, `ffn.cpp:5082` mirror probe,
    `model_instance.cpp` preheat and ring2 walks, and the host prefill-full path no longer call it.
    Probes now use `arena_probe_image()` (no lease, no peak, no last-use stamp).
- Ring and settle:
  - `ring_feed_layer` takes one ring token per feed (low namespace, never the top bit used by
    task-93 pool tokens), uses `arena_lease_image_device` for direct DMA or `arena_lease_image`
    for the stager path, and stores the token per layer until `ring_wait_ready`.
  - `ring_wait_ready`'s sync **and** async consumer-wait branches now record `ring_ready_event`
    on the copy stream and set `ring_pending_bits`; the token is attached to the event slot.
    `wait_for_progress` queries that event and calls `release_ring_slot_lease(bit)` only after it
    lands. `settled_now` now also requires `stage_inflight.empty()` and no un-attached
    `ring_feed_token`; the wholesale call was removed. `~Impl` device-synchronizes any still
    pending ring tokens before releasing them (never releases leases before their copies land).
- Regression tests (all pass on the final build):
  - `tests/test_host_arena_lease.cpp` / `ninfer_host_arena_lease_test`: synthetic pageable
    HostExpertResidency, 4 experts, 2 slots. Probes take no lease; lease on the survivor prevents
    eviction and fill leaves its bytes identical; token-scoped release leaves a second token
    live; double/unknown release is a no-op; legacy token is released only by
    `uploads_settled()`. Output: `lease=ok claim_skip=ok probe_nonleasing=ok token_release=ok
    legacy=ok`.
  - `tests/test_expert_cache_ring_lease.cpp` / `ninfer_expert_cache_ring_lease_test`: synthetic
    2-layer x 3-bank RING2 cache (6 banks, 8 experts/bank, 1 seat/bank) with a fake lease arena;
    sync layer 0 + async/ahead layer 1 each take complement leases (42 total). All are released
    only after their recorded completion events are queried; output `leases=42 released=42
    sync=ok async=ok`.
  - `ninfer_arena_snapshot_test` still passes: `snapshots=2 raw_calls=0 fallback=ok
    legacy_default=ok`.
- Gates and MTP regression on final task-94 build: serve sha256 `e234419a…7d2c`, ninfer
  `910ddc4b…dee1` (see `.temp/task90/gates_t94f_final.json`), ninfer-perplexity
  `95899b38…356a`; q4native 24-id exact + PPL `0.161607 / 1.175399`; precision 24-id exact +
  PPL `0.163670 / 1.177825`. Final C4 graph `t94f_final_c4`: all 4 hashes exact, wall 30.90 s;
  task-94 core build C4 runs 31.42 / 31.19 s exact and C1 8.75 s exact (speed unchanged: the
  lease-backed upload path is task-93, not yet enabled by default). Direct `NINFER_RING2=1` on
  q4native is not a usable geometry (its artifact yields one contiguous ring layer -> pre-existing
  warmup error); ring safety is covered by the synthetic two-layer test above.
- No default/release/final5/R changes. task-93 may now use `arena_lease_image` /
  `arena_lease_image_device` + per-token `release_leases`; pool tokens using the top bit do not
  collide with ring or legacy tokens.

## P2bv (task-93): lease-backed direct DMA for pinned arena uploads — C4 30.7→27.6 s, exact 12/12

- `NINFER_UPLOAD_ARENA_LEASE=1` (opt-in, default off) lets `upload_one` use the validated
  `arena_lease_image(bank, expert, token)` host pointer directly as the H2D source for
  `arena_image_dma_ready()` slots instead of taking the task-90 snapshot copy. Pageable arenas,
  capture/consumer-stream turns, and any lease refusal keep the existing snapshot path.
  `NINFER_ARENA_COPY_STATS=1` (window/mutex/memcpy split inside `arena_image_copy`) and
  `NINFER_ARENA_LEASE_TRACE=1` (`[arena-lease]` count/bytes) are env-gated diagnostics.
- Token lifecycle (`src/core/expert_cache.cpp`):
  - One pool owner token per picked `StageTurn`, `(1ULL<<63) | turn->turn` (top bit reserved for
    pool; ring/legacy tokens stay below 1<<62). The `StageTurn` owns a small `ArenaLeaseToken`
    RAII guard, so an exception in the pick loop or a picked turn that dies before submit calls
    `release_leases(token)`.
  - At submit the guard is disarmed and a local `LeaseReleaseGuard` owns the token until the turn
    event is recorded and `turn_pending_bits[slab]` is set; any throw before that drains the copy
    stream and releases. The token is then stored in `turn_lease_token[slab]`.
  - `wait_for_progress` calls `release_slab_lease(i)` in the same event-query success branch that
    clears the pending bit; tail-wait, settle-guard, `settled_now`, and slab reuse (after waiting
    the staging event, which is recorded after the copies) release pool tokens too. ~Impl drains
    turn events/device before releasing leftover slab tokens; `settled_now` release is pool-only,
    not a global in-flight clear. No per-slab `ArenaLease` handles are stored: the token registry
    is authoritative.
- C4 A/B (same binary, q4native MTP graph, concurrency 4, chars 13500, max-new 256, draft 3,
  task-54 tuned env + graph env; no containment/escape env; three runs per arm):

| arm | walls (s) | mean (s) | exact responses | `[arena-copy]` | `[arena-lease]` |
|---|---|---:|---|---|---|
| snapshot (default) | 30.86 / 30.88 / 30.49 | **30.74** | 12/12 | n=122,880, 72,255–72,316 MiB, avg 0.04 ms/call, 15.0–16.0 GB/s, wait_window 0.01 ms, wait_mutex 0.00 ms | — |
| `NINFER_UPLOAD_ARENA_LEASE=1` | 27.29 / 27.83 / 27.54 | **27.55** | 12/12 | **no calls** (zero snapshot bytes) | n=122,880, 72,286–72,299 MiB; final `cum ram` 71,277–74,395 MiB, `staged=0` |

  Mean wall improvement **-3.19 s (-10.4%)**; lease arm recovers the pre-fix 28–29 s class and
  edges below it. All 12 lease-arm responses are exact: 4034 `f3b6713c263e4b9e` (256),
  4089 `efd884a101edc6c5` (256), 4076 `847685d7133dd673` (165), 4059 `45837cb946c8289a` (147),
  same in snapshot arms. Snapshot `[upload-src]` final `cum ram` 72,851–73,990 MiB (the full copy
  volume; ~76–78e9 bytes decimal); lease arms move the same RAM bytes with zero host memcpy.
  All runs `rc=0`, guard `killed=False`, min free 14,033–14,467 MiB, no "every slot is in flight"
  or CUDA errors. Instrumentation shows the copy is the cost, not the fill-window wait: at
  n=122,880 `wait_window=0.01 ms` and `wait_mutex=0.00 ms` per call vs `memcpy=0.04 ms`.
- Build (MSVC vcvars64, task91+task94 base): ninfer-serve sha256 `4fec0cde…70c6bf`,
  ninfer `39f03728…8cd934`, ninfer-perplexity `541f7b2d…865f0e`.
- Gates (both clean default env and with `NINFER_UPLOAD_ARENA_LEASE=1`):
  - q4native 24-id exact `760 1156 682 … 12 18`, PPL `0.161607 / 1.175399` (1441), pass
    (`.temp/task93/gates_t93_q4_default.json`, `gates_t93_q4_lease.json`).
  - precision 24-id exact `760 1156 369 … 20 33`, PPL `0.163670 / 1.177825` (1441), pass
    (`.temp/task90/gates_precision.json` and `.temp/task93/gates_precision.json`).
- Evidence: `.temp/task54/t93_c4_{snap,lease}_{1,2,3}.{json,err}`,
  `.temp/task90/{gate24_t93_q4_default,gate24_t93_q4_lease,gateppl_t93_q4_default,gateppl_t93_q4_lease}.log`,
  `.temp/task93/gates_precision.json`; guard logs `.temp/task93/guard_*.json`. No default,
  final5, R, or release changes; only env-gated lease + env-gated instrumentation.

## P2bw (task-95): enable lease path for tuned near recipe/precision + final-fit regression

- Enabling:
  - `tools/console/lmcache_console.py`: `_Q4NATIVE_C4_TUNED_ENV` now includes
    `NINFER_UPLOAD_ARENA_LEASE=1`, so the opt-in tuned q4native 262k/C4 near scene gets the
    lease direct-DMA path (the plain untuned console default is unchanged). Operator
    `NINFER_UPLOAD_ARENA_LEASE=0` still wins over the preset via `apply_console_startup_env`;
    `tools/console/test_console_env.py` asserts both the tuned key and the opt-out precedence
    (`console startup env: ok`).
  - `src/runtime/engine/model_instance.cpp`: for the Qwen4-35B K-quant/host-leg-prefill family
    (precision), `set_env_default("NINFER_UPLOAD_ARENA_LEASE", "1")`. An explicit env 0 opts out.
    q4native is not in that family default (it is the tuned console preset above).
  - Runtime gating is unchanged: lease-direct only for batch/turn uploads with
    `arena_image_dma_ready()` (pinned), non-capture and a separate copy stream; pageable tiers,
    capture/consumer-stream turns, and lease refusals keep the task90 snapshot. To turn the new
    path off, set `NINFER_UPLOAD_ARENA_LEASE=0` in the process environment (or explicitly 0 in
    the tuned recipe); no new CLI flag. Instrumentation remains opt-in via
    `NINFER_ARENA_COPY_STATS=1` / `NINFER_ARENA_LEASE_TRACE=1`.
- Final-fit graph regression with the tuned q4native recipe (lease now included; guard rc=0
  `killed=False`; all arms exact against the same four hashes):

| arm | walls (s) | exact / responses | copy/lease evidence |
|---|---|---:|---|
| C4 graph x3 | 27.04 / 27.61 / 26.59 (mean 27.08) | 12/12 | no `[arena-copy]`; `[arena-lease]` n=114,688–122,880, 67,479–72,354 MiB at last print |
| C2 graph x3 | 15.30 / 15.53 / 15.70 (mean 15.51) | 6/6 | no `[arena-copy]`; `[arena-lease]` n=65,536 |
| C1 graph | 7.67 | 1/1 (4034) | no copy; `[arena-lease]` n=32,768 |
| C1 seq2 graph | 16.03 | 2/2 (4034+4089) | no copy; `[arena-lease]` n=57,344 |
| C1 no-spec (`--spec none`, 64 new) | 1.84 | 1/1 hash `336ef2beaed909fb` | no copy; `[arena-lease]` n=40,960 |
| C4 **opt-out** (`NINFER_UPLOAD_ARENA_LEASE=0`) | 30.57 | 4/4 | snapshot restored: `[arena-copy]` n=122,880, 72,255.65 MiB, 0.04 ms/call, 15.11 GB/s |

  - C4 hash/completion set: 4034 `f3b6713c263e4b9e` (256), 4089 `efd884a101edc6c5` (256),
    4076 `847685d7133dd673` (165), 4059 `45837cb946c8289a` (147). C2 uses the first two.
  - Lease-arm guard min free: C4 13,917–13,923 MiB, C2 16,764–16,961 MiB, C1 16,976 MiB,
    seq2 18,174 MiB, opt-out 13,960 MiB. One earlier C4 attempt with the task93 13,825 MiB
    floor was guard-killed at 13,743 MiB before producing a result; rerun with task91's
    6,000 MiB floor completed all three C4 arms (not counted as data).
- Gates on final build:
  - q4native clean default 24-id exact + PPL `0.161607 / 1.175399`, pass
    (`.temp/task93/gates_t95_q4_default.json`); explicit lease-on gate also pass
    (`gates_t95_q4_lease.json`).
  - precision clean default 24-id exact + PPL `0.163670 / 1.177825`, pass
    (`.temp/task93/gates_precision_t95_default.json`; the short gate made no arena-hit uploads
    — `cum ram=0` — so its 24-id/PPL history is unchanged; the lease path itself is covered by
    the q4native graph arms above).
- Final build (MSVC vcvars64, task91+task94+task93+task95): ninfer-serve sha256
  `d9bd42068e5241e877ac35aa5606af8e39709c51b7c0bc12436233153cfbc687`, ninfer
  `5982d798382a759198b5dedab4745d7ce0765f32a2d7df62005f7f4ccb70856a`, ninfer-perplexity
  `89daf3fb937633f543f618a8efa8c60330954739e04a5465764f53c62ddb0326`.
- Evidence: `.temp/task54/t95_*.{json,err}`, `.temp/task93/t95_fit_summary_all.json`,
  `.temp/task93/guard_t95_*.json`, `.temp/task93/gate_t95_*.log`,
  `.temp/task93/run_t95_fit.log`, `.temp/task93/run_t95_fit_remaining.log`. No final5/R/release
  change; opt-out is `NINFER_UPLOAD_ARENA_LEASE=0`.
