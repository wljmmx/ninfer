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
