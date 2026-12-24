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

## Addendum (2026-12-24): sampler trap ← all-NaN logits ← layer-0 FFN NaN after pivot; current build does not reproduce

Follow-up after the first phase (reproduced 5/126 on clean P2ac). Builds below are private
`src_p2ac` (3f495ebdb) + env-gated `NINFER_FLAKE_PROBE` markers only; default path unchanged.
Main worktree was untouched; current build used for the last comparison is the existing
`build-win/apps/ninfer-serve.exe` sha256 `d9bd42068e52…` (built 00:40 from ~HEAD c2114f814,
i.e. includes the task90 arena-snapshot + task91/93/94 lease work; task95 default flip was after).

### Probe builds

| exe sha16 | additions (all env-gated, NINFER_FLAKE_PROBE=1) |
|---|---|
| 5dd3e5186e54 | per-stage markers + non-blocking `cudaStreamQuery` after each T=1 layer (`t1-layer a=0..39`), `t1-layers-done`, `lm-head-sample`, `mtp-prefill-chunk`, `prefill-before-sync`, `after-prefill-text-chunk`, `copy-round-token`, `tail-copies-done`, `resolve-pivot` |
| 72b4abb5741d | + host-side finite check of the lm_head logits after `project` (`[flake-probe] logits n=… nan=… inf=… finite=… min=… max=…`) |
| dfc6d6aeff30 / c89b8aa6d1f2 | + NINFER_NAN_PROBE gated to the T=1 (columns=1) prefill pass only (local run_layers probes in text.cpp; diagnostics.cpp `nan_probe_tensor` col==1 gate) |
| de2c15d4be94 | + `post-ffn-product` (hc_.output), `post-ffn-injection`, `post-moe-combine-residual`, `post-moe-combine-normed` probes |

### Results (all P2ac baseline, exact P2ac default env, MTP k3 C1, skip-request)

| arm | env | trials | crashes | where |
|---|---|---|---|---|
| probe-only | NINFER_FLAKE_PROBE=1 | 80 | 1 (idx 78) | all queries 600 until sync; `prefill-before-sync` 600 → device.cu:202; no error visible before sync |
| probe + blocking | + CUDA_LAUNCH_BLOCKING=1 | 60 | 4 (idx 1,18,28,37) | t1-layer 0..39 **query=0**, t1-layers-done 0 → **sampling.cu:51** `sampling_group_finalize_sample_kernel` fails |
| probe2 + blocking | + logits check | 60 | 3 | crash run logits: **n=248320 nan=248320 inf=0 finite=0**; passing: nan=0 finite=248320 min≈-10 max≈25.5 (hi pass always finite) |
| NAN_PROBE + blocking (probe4) | + NINFER_NAN_PROBE=1 | 60 | 1 (idx 45) | first bad probe `layer=1 hc-normed` (8192 NaN); layer-0 local probes all finite |
| NAN_PROBE + blocking (probe5) | + post-ffn product probes | 46 (killed after hit) | 1 (idx 28) | first propagating bad = **`layer=0 post-ffn-product`** right after `[pivot] uploads=6213`; all earlier layer-0 probes finite; logits all NaN |

- Under `CUDA_LAUNCH_BLOCKING=1` every T=1 layer returns `query=0`, so the 40 host-leg layers
  complete without a CUDA error; the failure is the sampling launch (`sampling.cu:48-51`,
  `sampling_group_finalize_sample_kernel`) — a trap in `sampling_normalize_support` when the
  support is non-finite, not an illegal access in the sampling buffer.
- With the logits check, the same crash shows **all 248,320 logits NaN**. So the sampling failure
  is downstream of a numeric corruption. (Warmup requests use the model-default thinking sampling,
  temperature 1.0 → non-greedy multiblock path; greedy would have taken another trap site.)
- NAN_PROBE=1 on the T=1 pass: the first propagating non-finite value is the **layer-0 FFN
  product (`hc_.output`)** in warmup req2's T=1 tail pass, immediately after the pivot (6213
  uploads) that pass's first `ensure_split` installs. Everything before it in layer 0
  (mixers, residual, normalized, pre-combine, post-mixer, injection, post-ffn-product) is
  finite; the "hi" warmup's T=1 pass and logits are finite. NaN then propagates through layer 1
  onward (first seen at `layer=1 hc-normed` in the probe4 run).
  One non-propagating false positive to ignore: `post-ffn-injection` shows NaN at layer 26 in
  both passes (leftover injection buffer) without affecting anything.
- So the first numeric corruption is the **layer-0 routed FFN output in the first T=1 pass after
  the pivot**. That FFN reads the host-leg partition just installed by
  pivot_install → materialise (6213 uploads) → publish. Candidate mechanism: a wrong/stale expert
  image or seat/ready publication after the pivot — the same family as task70's stale-seat root
  cause (`e233 down slot460 holds e231 image while owner=233 ready=1`), fixed by task90's arena
  snapshot copy + task91/93/94/95 lease work.

### Current build does not reproduce (2026-12-24 02:12–02:5x)

Same stress harness/env, no probe env, `build-win/apps/ninfer-serve.exe` d9bd42068e52:
**0 crashes in 60 + 120 = 180 skip-request fresh-server trials** (0.0 %, exact 95 % Wilson CI
0.0–2.1 %). P2ac baseline for comparison: 4/82 skip-request baseline (4.9 %, CI 1.9–11.9 %);
all P2ac baseline+traced 5/126. Two-sided Fisher exact 0/180 vs 4/82: p≈0.009; 0/180 vs 5/126:
p≈0.011. So on the tested evidence the current build (task90 snapshot + lease fixes) no longer
shows the startup-warmup flake; the P2ac flake is consistent with a stale-seat/upload-snapshot
race that those fixes cover. Not a proof of the exact micro-mechanism (no kernel-level proof that
the layer-0 FFN read a stale image), but the numeric localization and the build comparison agree.

No source change was made for task96; default unchanged. Recommendation: keep task90+ lease fixes;
if this flake is ever seen again on a current build, use the probe exe path
(`.temp/task71/PROBE_NOTES.md`, `analyze_nan_crash.py`) with CUDA_LAUNCH_BLOCKING=1 +
NINFER_FLAKE_PROBE=1 + NINFER_NAN_PROBE=1 and read the first non-finite `nan-probe` line.


## Addendum 2 (2026-12-24 07:21–08:35): current-build recurrence, layer0 FFN NaN again, + pivot-install
## window-eviction pathology; NINFER_EXPERT_LAYER_WINDOW=0 attribution

**Recurrence.** task72's `t72b_off_c1` (`.temp/task54/t72b_off_c1.*`, guard
`.temp/task72/guard_t72b_off_c1.json`): exe d9bd42068e52, MTP k3 C1 13500/256, mode2 off, tuned
env incl. `NINFER_UPLOAD_ARENA_LEASE=1`, rc 0xC0000409, no request ran, `[pivot] … uploads=6213`
→ `device.cu:202 CUDA_CHECK(cudaStreamSynchronize(stream)) failed: cudaErrorLaunchFailure`,
nvlddmkm Event153 ×3 at 07:13:01.643–.765; retry `t72b_off_c1_rep` passed exact. Env is the same
as h1/h2 (both read the same tuned file including lease=1) → the earlier 0/180 was underpowered,
not a config difference.

**Current-HEAD probe (af0af9c07 + the same env-gated probe files).** Private worktree
`.temp/task71/src_head` + `.temp/task71/build_head` (`build_head.cmd`), exe sha16
352acec0560b0df0 (probe1 set) and later builds with extra layer0 instrumentation (b2811d08,
8dc16c55, b5854ccb, 6b68d603, 7930ead1, d5960f07; file size ~468.99 MB).
`NINFER_FLAKE_PROBE=1 CUDA_LAUNCH_BLOCKING=1 NINFER_NAN_PROBE=1` on the current-HEAD probe:
**2 crashes in 18 trials** (`t71_hp1_014`, `_017`). Both: t1-layer 0..39 query=0, t1-layers-done
0 → first propagating NaN = `layer=0 post-ffn-product` (hc_.output) immediately after
`[pivot] uploads=6213`; post-moe-combine residual/normed NaN; hi pass finite; logits all NaN;
sampling.cu:51 finalize launch fails. Same chain as P2ac (layer 26 post-ffn-injection false
positive again). So task90+lease did not eliminate the layer-0 FFN NaN; rate is just lower.

**Layer-0 address/state probe (NINFER_L0_T1_PROBE).** After the FFN's ensure (which is where
pivot 6213 happens, in the `else if (resident)` branch), for layer0 gate bank0 (and roles 1/2)
prints routed ids/coefs and per-role: expert_slot, slot_offset, split_offsets_host, device
view.offsets[e], entry_state, validate_slot_bytes, host_flags/host_offsets, mask, mapped count,
layout/bank generation. In BOTH pass and crash after pivot 6213: `seats=0, mapped=0, slot=-1,
dev_off=0, run_off=0, host_flag=0, host_off=0, mask=0, ready=0` for all 8 routed experts — the
post-pivot mapping is gone. The pre-6213 hi-pass pivot showed the coherent state (mapped=191,
slot/offset match, validate=1; host_flag=1 for the host expert). Post-FFN reads the same zeros.
A full-request trial with all these probe envs still gives exact hash f3b6713c / 158-290 accepted.
(Contradiction not yet explained: either addressing is restored after the probe point or the
effective path reads something other than these fields.)

**Layer-graph replay is NOT implicated.** The per-layer host-leg graph is gated on
`NINFER_HOST_LEG_LAYER_GRAPH` (not set); tuned `NINFER_HOST_LEG_GRAPH=1` is the whole-token
doorbell switch. Instrumented `LayerGraphs::run` (key components, capture/replay) printed no
`[l0t1-graph]`/`[l0t1-key]` lines → `resident_run()` executes directly for layer0 T=1.

**Pivot-install window-eviction bug (found via set_resident/pivot_install prints).** Default
`NINFER_EXPERT_LAYER_WINDOW` on, `residency=1 (hot)`, `layer_window=1`. At the post-prefill
pivot, `decode_pinned=0` (the `set_decode_residency(decode_step)` at ensure_split ~6450 is
skipped by the host-leg early return). `set_resident_experts(bank0)` maps 191 → 191, then the
very next `set_resident_experts(bank1)` print shows `mapped0=0`: inside set_resident,
`place_window(bank, want)` runs (pinned_home false), moves the window and evicts the owners'
windows → wipes earlier banks. After the 120-call install loop `mapped0=0` (install/hold/
materialise/publish all 0). With `NINFER_EXPERT_LAYER_WINDOW=0`: after the same pivot install
`mapped0=191`, post-ensure/post-FFN `gate.off89=58,327,040`, `cache_slot89=89` (coherent),
uploads=4956 (was 6213). So the default-window pivot thrashes its own installed partition.

**Attribution (blocking+probe+nan stress, skip-request):**
- default window: hp1 2/18 + wc 0/25 = **2/43** crashes.
- `NINFER_EXPERT_LAYER_WINDOW=0`: **0/40** crashes; full-request with WINDOW=0 + probes gives
  exact hash f3b6713c, 158/290 accepted.
Fisher 0/40 vs 2/43 p≈0.26 one-sided → suggestive only, not significant; the state check above
is the strong mechanistic evidence. Candidate root cause to pursue: post-prefill pivot calls
set_resident_experts while decode_pinned=0 with layer window on → place_window evicts the sets
the pivot just installed → stale/absent addressing for layer 0 → NaN FFN.

Artifacts: `stress_hp1.out`, `stress_l0s.out`, `stress_l0t.out`, `stress_l0u.out`,
`stress_l0g.out`, `stress_l0i.out`, `stress_l0p.out`, `stress_l0q.out`, `stress_l0r.out`,
`stress_w0.out`, `stress_w0f.out`, `stress_w0l.out`, `stress_wc.out`; runs t71_hp1_*,
t71_l0s_*, t71_l0t_*, t71_l0u_*, t71_l0g_*, t71_l0i_*, t71_l0p_*, t71_l0q_*, t71_l0r_*,
t71_w0_*, t71_w0f_*, t71_w0l_*, t71_wc_*; summaries t71_*_summary.jsonl; guards
guard_headprobe_hp1.json, guard_l0*.json, guard_w0*.json; probe source diff in src_head
(probe-only, env-gated).


## Addendum 3 (2026-12-24 ~08:20–09:15): causal proof + task-97 root fix committed (56ece5c6a)

**Causal proof (same routes, different addressing → different logits).**
- Routed ids/coefs at the warmup T=1 layer-0 FFN are identical in every case
  (`89(0.5283) 8(0.1211) 116(0.06686) 96(0.06499) 65(0.05958) 202(0.05483) 185(0.05347) 61(0.05088)`).
- Default window (post-prefill pivot install wiped): after `ensure` → `mapped0=0`, device
  `view.offsets[89]=0`; post-FFN same zeros; `[l0t1-entry]` (at the routed_swiglu call) all offsets 0.
  Warmup T=1 logits **min −15.5 / max 26.5**.
- `NINFER_EXPERT_LAYER_WINDOW=0` → after pivot `mapped0=191`, slot=expert identity, offsets
  non-zero, `validate_slot_bytes valid=1`; logits **min −14.625 / max 25.125**.
- Diagnostic settle-first variant (see below) → mapped0=191, offsets non-zero, logits the same
  **−14.625..25.125**. The only difference between the two logit sets is the addressing state.
- Wipe → offsets 0 → layer-0 T=1 FFN reads expert offset 0 for every route → wrong-but-finite
  logits in passing runs; **all-NaN logits** in the crash runs (sampling normalize trap →
  cudaErrorLaunchFailure).  `NINFER_EXPERT_LAYER_WINDOW=0`: **0/100** blocking+probe+nan trials
  (t71_w0 40 + t71_w0b 60), with coherent state and full-request hash f3b6713c/158-290.
- **Why a default-window full request still hashes exact:** the final request decode under MTP
  runs columns=2; `host_leg_decode(columns>1)` returns false while `verification_pass()`
  (expert_stream.cpp:4292), so the request decode does not consume the wiped host-leg T=1
  partition (log after the request prefill pivot shows T=2 linear; no host-leg T=1 steps). The
  defect affects the T=1 warmup passes only → the trace sample can be wrong/NaN while the
  returned request output matches. (Same −12.3125..22.25 request logits in default and window0.)

**task-97 root fix (committed 56ece5c6a, main worktree, only `expert_stream.cpp`).**
- `ExpertStream::pivot_partition`: after the drain/sync, before the pivot_install loop:
  `cache_->set_decode_residency(true); (void)cache_->settle_home_windows();` — covers every
  caller (ensure_split host-leg branch, pivot_experts_for_decode, startup pivot, repivot/resize).
  Without this, the host-leg early return in ensure_split skips the normal decode settle, so
  decode_pinned stays false and windows are not home → each set_resident_experts invokes
  place_window, which evicts other banks' windows (the wipe).
- Invariant gates: after the install loop every `static_set_` expert must have a slot; after
  pivot_publish no `placement_published[e] == kExpertPlacementAbsent`; the `pivot_state()==2` fast
  path re-checks both and, on violation, sets `host_leg_refused_` for all streams and returns false
  (dynamic fallback). Refusal messages `[pivot] permanent partition no longer intact…` /
  `[pivot] refused: installed partition lost…` / `[pivot] refused: published table has an absent…`.

**Validation on the fixed build (`src_head` at fix; exe sha16 5f9e4a1642377e1e for stress/gates).**
- blocking+probe+nan stress: **40/40 OK** (`t71_t97s`; mapped0=191 all pivots, no refusal).
- sanity with NINFER_L0_T1_PROBE: after pivot install/hold/materialise/publish `mapped0=191`;
  `[l0t1-entry] ids= 89:g=5428609024:u=5553782784:d=417595392:hf=0 8:…`; post-FFN nonzero offsets;
  logits −14.625..25.125; `[l0t1-fastpath] intact=1 streams=40` ×80 (fast path verified).
- unblocked default-window MTP: `t97_c1` ready+ok, hash **f3b6713c263e4b9e**, accepted 158/290,
  TTFT 3.2 s, decode 48.3 tok/s (t97_c1.json). `t97_c4` ready+ok, hashes
  [f3b6713c263e4b9e, efd884a101edc6c5, 847685d7133dd673, 45837cb946c8289a] identical to
  task72's `t72b_off_c4` run, accepted pairs multiset equal (158/290, 145/328, 84/189, 97/204).
  Both runs contain the fixed pivot lines (uploads 21640, 1357, 13197, 12367), no `refused`/
  `no longer intact`/`absent expert` lines.
- `task72_gates.py` with `ninfer.exe`/`ninfer-perplexity.exe` from build_head: **24-id gate match
  true, PPL 1.175399 / nll 0.161607 match true** (`gates_t97fix.out`, outdir `.temp/task71`).

**Notes.** Regression evidence for now is the probe-based repro (blocking+probe+nan, L0 probe
mapped0/entry offsets/logits; window0 0/100) rather than a new unit test - no existing test
fixture exercises the layer-window/settle/pivot-install path. Candidate settle was first tried
in ensure_split (40/40 OK, t71_fxs) then moved to pivot_partition per task-97 to cover all callers
and the state==2 fast path. Artifacts: stress_t97s.out, runs/t71_t97s_*, runs/t71_r97_*/t71_r97b_*,
gates_t97fix.out, gate24_t97fix.log, gateppl_t97fix.log, t97_c1.json, t97_c4.json,
build_head_extra.log; probe source diff in src_head (debug env-gated).

