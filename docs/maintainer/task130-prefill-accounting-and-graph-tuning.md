# task130 — merged-prefill accounting, graph boundary tuning and the 7k-vs-2k question

Date: 2026-12-25. Base: `d7bfca63e` (code parent `e02f46a5f`). Host GPU: RTX 4090 24 GB
(sm_89), CUDA 13.5, driver 621.47. All timings were run under `bench_mutex.py` and
`bench_guard.py --min-free-mb 8000 --start-min-free-mb 16000 --poll-ms 250` with the live engine
stopped; the original final7 release was restored at the end. 40+ arm results are in
`.temp/task130/arms/`.

## 1. Why the test said ~7–8k and the user saw ~2k

The “7–8k” C4 prefill number was a **measurement bug**, not a real speedup.

- `ProgramImpl::advance_prefill_batch()` (`program/prefill.cpp`) executed the merged prefill,
  timed it in the local `batch_started`/`[prefill-merged-time]` block, but never added that
  elapsed time to each row’s `RequestControl::Prefill::elapsed_seconds`.
- Only the single-lane path (`advance_prefill_raw`) accumulated `elapsed_seconds`.
  At completion, the merged branch published `request.timings.prefill_seconds =
  staged.elapsed_seconds`, so a row completed by merged passes retained **zero or only an
  earlier single-lane fragment**.
- `ninfer_bench` computes `n_prompt / rep.timings.prefill_seconds` and silently drops zero
  samples (`bench/inference/ninfer_bench_support.cpp:733-741`). In task126 C4 eager k4 only
  **one of four rows** had a non-zero 0.509 s fragment: reported 8046.8 tok/s, while
  `total_seconds_mean` was 9.87 s and decode was only 0.776 s. The missing ~8.97 s was the
  merged prefill work.
- Example evidence: `.temp/task126/t126v2_c4_eager_k4.json` and `.out`;
  an instrumented rerun (`base_c4_k4_ch4096_probe.out`) showed merged passes of
  3×1024 columns / 1850 ms, 4×1024 / 2324 ms, 4×1024 / 1899 ms and 4×1024 / 1292 ms.
  Its row-visible prefill was a single 0.509 s fragment.

After the fix, the same C4 geometry measured **7.06 s prefill / 589 tok/s per lane** in
`p2_c4_k4_eager` (`prefill_tok_s_mean 589.07`, `prefill_tok_s_stddev 0`,
`prefill_seconds_stddev 0.934` across the four rows, `total_seconds_mean 10.29 s`). That is
roughly **2.3–2.4k aggregate** across four lanes, not 8k. Warm C1 4K measured 1.86–2.02k tok/s
(`p2_c1_k4_eager_r3`, `p5_c1_k4_eager_ctx256_fix_r3`), i.e. the user’s ~2k is the real throughput
of this 262k/C4/host-tier geometry for a 4K first prompt.

Other contributors (smaller, documented by the read-only audit):
- Bench `prefill_seconds` is engine phase timing; server `prompt_per_second` is all-in wall
  including queue/materialization/vision, and console throughput is interval wall including idle.
- Long single-lane warmed prompts can average ~6–7k; a 76k live prompt’s first-chunk fixed
  costs are amortized over 19 chunks. The 4K single-request run is one cold first chunk.
- Real chat loops cache most of a long prompt and still pay host/queue/materialize overhead;
  those are not present in `ninfer_bench` (prefix reuse is disabled there).
- `NINFER_PREFILL_FIRST_CHUNK=1024/2048` and `--prefill-chunk 1024/2048` did **not** beat the
  warm 4096 baseline in this geometry (`p2`/chunk/`first*` arms), so do not “fix” 2k by
  shrinking chunks.

## 2. Code change in this task (three files)

1. **`program/prefill.cpp`** — add the merged pass wall time to every selected row’s
   `elapsed_seconds` before the finish/zero-fragment logic. This is the reporting fix above.
   `total_seconds − prefill − decode` still contains per-request scheduling/host time; do not
   interpret the remainder as pure prefill.
2. **`execution/ffn.cpp`**
   - `admit_seed` now builds one contiguous pinned staging buffer per layer (three runs share
     it) and issues **one H2D copy per layer instead of three**; the `NINFER_POOL_ADMIT_CHECK`
     shadow vectors are built only when that diagnostic is enabled (nothing else reads them).
     Measured `seed` segment: **1.29 ms → 0.36 ms/round** (task126 timing baseline vs
     `p2_c1_k4_graph.out`; the following stream sync then waits for the already-queued Forward,
     so total prepare time is not 1.29+0.36).
   - Do not start the O1 work-ring poller for DFlash2 Finish / MTP VerifyAccept: those use
     `spec_verify_place`, never `begin_graph`. O1 keeps starting it when
     `NINFER_O1_GRAPH` + `NINFER_O1_SKIP` are set.
3. **`program/decode.cpp`**
   - DFlash2 Forward (draft-only, eager) is submitted **before** the Finish graph pre-stage;
     `spec_verify_device_prepare` now overlaps its host admission work with the draft pass,
     and its final stream sync also publishes the draft D2H ready event.
   - Forward and eager Finish keep the exact frontier envelope; only the captured Finish uses
     the profile’s widened envelope. (For the Qwen4/QSA artifact the envelope barely matters,
     but this matches the eager semantics.)
   - New opt-in `NINFER_SPEC_ROUND_TIMING` host clock stamps: ingress, forward queued,
     finish prepare done, draft ready, QSA pre-pin, PLE staged, Finish queued, device done.
     No effect when unset.

The merged-prefill host-work accounting (`ProgramCallScope`/`prefill_units`) remains a small
follow-up; this change fixes the user-visible timing field only.

## 3. Graph/CUDA measurements after the change

Warm-repeat C1, 4K prompt + 64 generated, DFlash2, tuned q4native 262k geometry:

| arm | prefill tok/s | decode tok/s | total s | note |
|---|---:|---:|---:|---|
| eager k4 (3 reps, warm) | 1980.1 | 122.67 | 2.711 | baseline `p2_c1_k4_eager_r3` |
| DFlash2 Finish graph k4 | 1863.6–1864.9 | 116.3–117.2 | 2.828–2.836 | `p2/p3`; still slower |
| eager k1 (2 reps, warm) | 2022.3 | 74.75 | 2.982 | |
| graph k1 | 1831.7 | **77.07 (+3.1%)** | 3.141 | decode wins, prefill/total lose |
| eager k6 (2 reps, warm) | 2055.9 | 144.60 | 2.558 | |
| graph k6 | 1929.2 | 136.03 (−5.9%) | 2.686 | loses |

Graph timing (`probe_c1_k4_graph_round.out`): per measured round, prepare+Forward event is
~1.5 ms, draft-ready ~10 µs more, PLE staging ~0.1–0.3 ms, and the GPU verify/accept round is
~36 ms; 15 measured rounds sum 543.5 ms vs eager 530.4 ms. The residual gap is ~0.9 ms/round,
not the old ~1.3 ms prepare number; batching the seed recovered that host work but did not
turn k3–k7/C4 positive. `ncu`/cuBLAS tuning was not needed for this conclusion: QSA OP timing
showed only ~0.17–0.21 ms/layer and the graph regression is in the device placement/upload
path, not the dense GEMMs.

C4, near4, 4K+64, DFlash2 k4:
- eager: prefill 589.1 tok/s/lane (7.06 s), decode 82.65, total 10.29 s;
- Finish graph: prefill 570.6 tok/s/lane (7.28 s), decode 74.55, total 10.70 s.
`[graph] capture measured +552 MiB` (C1, allowance 640) / `+562 MiB` (C4, allowance 736);
one-profile diagnostic still measured the same +552 MiB, so profile count is not the footprint
driver. The extra graph allocation consistently coincides with a ~5–6% prefill slowdown
(`--no-cuda-graph` in the same six-env recipe restored prefill 2005 tok/s), which matters for
short chats even when decode is longer.

MTP C1 k3, same geometry, nine-key recipe, graph actually captured
(`backend=mtp mode=round profiles=8`, +14.1 MiB / allowance 82):
- graph: prefill 1833 tok/s, decode **94.39**, total 3.005 s;
- eager: prefill 2008 tok/s, decode **105.23**, total 2.768 s.
So the current MTP VerifyAccept graph is also **not** a win at this HEAD; its sync after verify
before eager Draft remains.

Correctness gates on the modified build (clean env): all three variants rc0, exact 24-id and PPL:
q4native `0.161607 / 1.175399`; precision `0.163670 / 1.177825`; e2 `0.161579 / 1.175366`
(`.temp/task130/variant_gates.json`, guard rc0, min host free 16464 MiB). Natural server C1 k4
graph and eager both produced hash `96475b5d9c09b7ef`, accepted `142/451`, graceful rc0
(`.temp/task54/task130_srv_{graph,eager}_k4.json`); decode 80.6 vs 81.6 tok/s, wall 4.66 vs
4.59 s — exact but not faster. No WDDM governor enter was recorded in these runs.

## 4. Decision on “开图”

- **Do not enable the DFlash2 Finish graph / six graph envs in live default yet.** Across warmed
  C1/C4 k1–k7 and MTP k3, the only positive cell is k1 decode (+3.1%); every total is slower
  because of prefill/graph-memory pressure and remaining ~0.9 ms/round device-path cost. Enabling
  it would violate “stable gain”.
- **Keep `NINFER_DFLASH2_PACK_GRAPH=1`** (draft-only graph, default-on) and O1/ordinary graph
  paths unchanged. MTP tuned nine-key graph remains an explicit opt-in and is validated here as
  captured/exactness-capable but slower.
- To make Finish/MTP graphs default, the next work is the remaining device-side per-layer
  wait/upload path and the graph-memory effect on prefill (e.g. a smaller-lifetime capture or
  a measured memory tradeoff); host-side seed/prepare is no longer the dominant gap.

The live service was stopped only for the controlled benchmarks and restarted from the original
confirmed release: new engine PID 72048, `/health` ok, six graph envs absent, pack-block graph
captured (`[pack-graph] captured seq=0 rows=8`), no `[pf-mirror]` lines in the restored segment.
