# task-71 — MTP eager `cudaErrorLaunchFailure` is a startup-warmup GPU fault (reproduced, not fixed)

Date: 2026-12-23. Baseline code: **3f495ebdb** (task57 P2ac), clean private source worktree
`.temp/task71/src_p2ac`; clean rebuild `ninfer-serve.exe` sha256 `5365c8e42296…`
(`build_p2ac.cmd`, 15:35; 3f495ebdb's original P2ac binary `fbf5657b…` was overwritten by later
builds and not preserved). No default / R: / final5 change. Graph-mode cross-request state is
task70 and is separate (uploads 6221 vs 6213).

## Summary

- All historical **MTP eager** `cudaErrorLaunchFailure` occurrences are **server-startup warmup**
  crashes, not request-time crashes. Each: `ready=false`, `rc=0xC0000409`, last stderr line
  `[pivot] streams=40 pool=21640 host=9080 uploads=6213 (4189.6 MB)`, then
  `CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure` (device.cu:201/202).
  `[ckpt] program finish | req 2`, `warmup complete` and `listening` never print.
- The P2ac "default MTP C1 failed once after pivot, immediate rerun OK `f3b6713c/158/290`" is this
  warmup crash; no user request was served.
- Each historical crash coincides (0.0–0.5 s) with three Windows **nvlddmkm Event ID 153**
  entries ("Error occurred on GPUID: 100") → a real GPU fault/driver reset, not a host-only
  exception and not a stale build/runner artifact.
- **Reproduced on the clean P2ac rebuild** with fresh server processes (one per trial, exact P2ac
  default env, MTP k=3, C1): 82 baseline skip-request trials → **4 crashes (4.9 %, Wilson 95 %
  CI 1.9–11.9 %)**; 40 trials with the existing trace envs → **1 traced crash** (2.5 %);
  4 full-request trials → all exact (`f3b6713c263e4b9e`, accepted 158/290 = 54.5 %, prompt 4034).
  Total 126 fresh servers, 5 crashes, all at the same `[pivot] uploads=6213` point.
- The traced crash (t71_b_037) shows the failure is after **all 40 text layers of the final
  single-token tail pass** (the pass whose first `ensure_split` triggers the pivot) were
  submitted, and before `[prefill-call] … complete=1`. No post-pivot `[spec-mtp]` line. So the
  failing work is the T=1 host-leg layer GEMMs / the lm_head+sample / the MTP-draft `mtp_prefill_chunk`
  KV bulk / the tail copies, surfacing at the first stream sync. Root cause still unknown; no fix.

## Historical classification (`.temp/task54` + one `.temp/qsa_stream` log)

| run | first seen | build | last pivot | evidence |
|---|---|---|---|---|
| t53_mtp_eager / 2 / 3 | 12-22 21:00–21:03 | f0f59af5 / 782e6ddb / 4ac9a86e | 41/21958/9530/6213 | ready=false, CUDA_CHECK, nvlddmkm×3 |
| t56_mtp_eager_off | 21:12 | 2c2a5419 | 41/…/6213 | same |
| t57_p0_mtp_eager_c1 | 22:09 | 1c93ddcb | 41/…/6213 | same |
| t57_p0b_mtp_eager_c1 | 22:12 | 330f5b09 | 41/…/6213 | same |
| t57_mtp_eager_c1 | 22:20 | 36f6b5d3 (P0c) | 40/21640/9080/6213 | same |
| t56_mtp_diag1 (`.temp/qsa_stream`) | 21:23 | task56 wave | 41/…/6213 | same; cuda_graph=false, C1, prompt 1255 / new 8 |
| t57_p2ac_mtp_c1_default | 13:45 | fbf5657b (P2ac) | 40/…/6213 | same |

- Eager-path runs in `.temp/task54`: 8/63 crashed. Since P0c (22:17): 2/56 = 3.6 % (P0c build
  36f6b5d3 1/22; P0d build 272d720d 0/11; P2ac fbf5657b 1/3). P0d's pivot drain/sync is in P2ac,
  which still crashed → not proven to fix it. No eager run with `ready=true` ever printed a CUDA
  error (0/54 ready runs). `t53_mtp_final4e` (0 pivot, 28 s after the previous TDR) is collateral.
- `nvlddmkm` ID 153 is written ×3 at the same second as each eager crash's `.err` mtime
  (`correlate_tdr.txt`); e.g. P2ac: 13:45:51.505–.595 vs err 13:45:51, engine ready 13:45:48.662.
- Historical covariate: 8/9 crashes ended <10 min after an earlier TDR cluster vs 8/54 passes;
  P(crash | prior TDR ≤10 min)=8/16=50 % vs 1/46≈2 %. Confounded with experimenter activity;
  neither of our two first controlled crashes followed a TDR within 10 min (A: no cluster for
  84 min; B: 14 min after A's own reset). Not required.

## Where in the path — exact passing sequence (traced run t71_b_010)

`[pass] 3 t0=0 len=4096 T=4096 chunk=4096` → `[prefill-call] lane=0 before=4583 processed=4096
after=487 complete=0` → `[pass] 4 t0=0 len=486 T=487 chunk=4096` (stops at a capture/split
frontier of one token) → **`[pass] 5 t0=0 len=1 T=1 chunk=4096`** → **`[pivot] … uploads=6213`**
→ `[ffn] 25.4 ms/layer columns=1` (40 host-leg layers, five 8-layer groups, `[layer]`/`[mixer]`
lines) → `[prefill-call] lane=0 before=487 processed=487 after=0 complete=1` → `[ckpt] program
finish | req 2 | 4583 page(s)` → `warmup complete`.

- Warmup req 2 prompt = **4583 tokens** (local tokenizer: 4561 text tokens from "The quick brown
  fox…"×456 + 22 template tokens; the log's `4583 page(s)` is `prompt_tokens` —
  `report_boundary_work`'s fourth argument is `summary().prompt_tokens`, engine_core.h:2032-2037).
- The pivot is invoked **inside the final single-token tail pass**, by the first text layer's
  `ensure_split(tokens=1)` → `host_leg_decode(1)` → `pivot_partition(stream)`. It is not at a
  chunk boundary. Everything before (4096-token and 486-token passes) ran the ordinary prefill
  window path (`decode_step_=false` → `host_->set_seat_partition(false)` + `pivot_reset()`).
- After the pivot the rest of the T=1 pass runs on the newly published permanent host-leg
  partition: the 40 text layers take the blocked host-leg `routed_swiglu` path, then the MTP
  `mtp_prefill_chunk` T=1 KV bulk, sample, tail copies, and the first stream sync at device.cu:202.
- NINFER_TIER_PLE=0 in these runs (the `[ple] window` line still prints). Exact default env:
  tuned env from `.temp/task50/tuned_env_t52.json` + EC14900 / slots 49152 / state 1 +
  `NINFER_CONSOLE_AUTO_SAFE=1` + `NINFER_EXPERT_PROFILE` + `NINFER_TIER_PLE=0`;
  `--spec mtp --draft-tokens 3 --max-concurrency 1 --max-context 262144 --prefill-chunk 4096
  --kv-dtype rk4v4 --preserve-thinking --vision` (P2ac default; no spec-graph env).

## Reproduced GPU stress (bench_mutex + bench_guard 6000/16000, 15:43–16:22)

`stress_mtp_eager.py`: one fresh server per trial (the crash is at startup, so only fresh
starts exercise it); same env/CLI as `.temp/task54/task54_run.py`; records rc/ready/ready_s,
pivots, `warmup_complete`/`req2_ckpt`/`listening`, request hashes/acceptance, and Windows
`nvlddmkm` events inside the trial window; 20 s cooldown after a crash; `--skip-request` stops as
soon as `/v1/models` answers (both warmups done → crash point passed).
`--auto-trace-after-crash 12` switches the next trials to the existing trace envs
(`NINFER_SPEC_TRACE=1 NINFER_PREFILL_BATCH=all NINFER_STAGE_TIMING=1`).

| arm | trials | crashes | notes |
|---|---|---|---|
| A baseline, skip-request | 60 | **1** (idx 46) | 59 ready-OK; guard min_free 14605 MiB; 942 s |
| traced, after A crash | 12 | 0 | traced trials all ready |
| full-request C1 13500/256 (no trace) | 4 | 0 | all hash `f3b6713c263e4b9e`, accepted 158/290, prompt 4034 |
| B baseline (`--auto-trace-after-crash 12`) | 50 total: 22 baseline + 28 auto-traced | **4** | baseline crashes at 009/029/045; **traced crash at 037** |
| **all** | **126** | **5** | baseline 4/82=4.9 %; traced 1/40=2.5 %; full 0/4 |

- crash times (nvlddmkm ×3): 15:54:58 (A-046, baseline), 16:08:58 (B-009, baseline), 16:14:26
  (B-029, baseline), 16:16:52 (B-037, **traced**), 16:19:17 (B-045, baseline). Each has
  `ready=false`, `rc=0xC0000409`, last pivot 6213, `warmup_complete=false`, `req2_ckpt=false`,
  `listening=false`; log's last events equal the adjacent passing trial up to pivot 6213 and then
  the CUDA_CHECK. `t71_a_046` started 15:54:48 after 45 identical passes; the immediately next
  trial (20 s later) passed → not "first run after build/start", not a stale runner.
- The only traced crash **t71_b_037** (557 lines): after `[pass] 5 … T=1`, `[pivot] uploads=6213`
  and all five columns=1 layer groups (`[ffn] 25.7 → 0.2 → 0.1 → 0.1 → 0.1 ms/layer`,
  the 5th `[mixer] … post=1.699 ms`), the next line is the CUDA_CHECK. There is **no**
  `[prefill-call] … complete=1`, no `[spec-mtp]` post-pivot line, no `[ckpt]`. So the fault is
  after all 40 T=1 text-layer launches (host-leg partition) were submitted and before the pass
  completed: candidates are the T=1 host-leg `routed_swiglu` kernels, the lm_head+sample, the
  `mtp_prefill_chunk` T=1 KV bulk (no draft FFN when `final_chunk=false`), or the tail copies.
- Burst observation: 0 crashes in the first 46 baseline trials (15:43–15:54), then 5 in the
  remaining 76 (15:54:58–16:19:17), four of them within 10 min 21 s. Baseline after the first
  crash 3/35 vs before 0/46 (two-sided Fisher p=0.077, not significant) — suggestive of a
  post-reset / sustained-stress susceptibility state; not established. The 40 traced trials had
  1 crash (not protective evidence; small).

## Interpretation

- The failure is a real GPU fault in the **first post-pivot T=1 host-leg pass**, not in the
  request, not graph-mode state, not the 4096/486-token window passes (they completed), not a
  host-only exception. P0c/P0d did not eliminate it. Root cause at the kernel/table level is not
  identified — the failing `CUDA_CHECK` is the first stream sync, so any of the async T=1 pass
  kernels can be the culprit.
- Next instrumentation (needs a build slot, not done here): env-gated markers after each T=1
  layer's submission, between the layer loop / lm_head+sample / `mtp_prefill_chunk` / tail copies
  / sync; a per-stream `cudaStreamQuery` after the text layers would split "T=1 host-leg GEMMs"
  from "tail". The stress script already auto-switches to the existing trace envs after a crash.
- `compute-sanitizer.exe` **does exist** in CUDA v13.5 (`compute-sanitizer/`), contrary to earlier
  notes; a 4583-token warmup under memcheck is slow, so it is a last resort.
- No source change was made for task71; no fix; default unchanged.

## Reproduce / artifacts

- Code/plan: `.temp/task71/PLAN.md` (plan, hypotheses, corrected path), `.temp/task71/REPORT_CPU.md`
  (earlier CPU report), `.temp/task71/DOC_DRAFT.md`.
- Scripts: `stress_mtp_eager.py` (fresh-server stress, `--skip-request`,
  `--auto-trace-after-crash N`, nvlddmkm logging), `analyze_history.py` / `analyze_history.txt`
  (classification of 126 MTP runs), `correlate_tdr.py` / `.txt`, `tdr_context*.py`,
  `build_p2ac.cmd` + `src_p2ac` worktree + `build_p2ac` build dir.
- Runs: `.temp/task71/runs/t71_a_*.{json,err}`, `t71_tr_*`, `t71_full_*`, `t71_b_*`; summaries
  `t71_a_summary.jsonl`, `t71_tr_summary.jsonl`, `t71_full_summary.jsonl`,
  `t71_b_summary.jsonl`; guards `guard_stress_a1.json`, `guard_stress_tr1.json`,
  `guard_stress_full1.json`, `guard_stress_b1.json`; stdout `stress_a1.out`, `stress_tr1.out`,
  `stress_full1.out`, `stress_b1.out`.
