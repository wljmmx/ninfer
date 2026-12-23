# task-73 — DFlash2 target verify: expert-deduplicated N≤16 path

Status: **CPU-only initial prototype/benchmark**. No build, GPU run, default, or
release change yet. The env-gated dispatch patch and the CPU scripts are ready
for a builder/GPU slot. The patch is kept out of the shared tree for now so
other task probe builds are not exposed to an unbuilt change.

## Decision

Do not start by writing a q4lite-style new verify kernel. First reuse the
**existing q4native expert-grouped q4/q5 path at speculative-verify widths**.

The current q4/q5 shape uses its token kernels below `kGroupedFirst = 47`:
for 13 columns (k12) that is the route-major `token_swiglu` path. The grouped path
already buckets active routes by expert and shares each expert's Q4 gate/up and
Q5 down weight rows; it also has grouped shared-expert handling, masked-subset
plumbing, BF16 MMA, and the prefill/down reduction path. Enabling it at 13
columns is therefore a much smaller experiment than porting q4lite's
`m16n8k32` kernels or writing another SIMT weight-sharing kernel.

The shipped threshold, its workspace boundaries and its two shared-expert tile
settings are left unchanged. The experiment is `NINFER_MOE_GROUPED_FIRST=13`
(valid 13..47; unset or invalid restores the shipped shape).

## CPU evidence

Measured per-bank `distinct` from the existing P2n/P2d verify traces:

| trace | routes R | mean distinct U | unique/routes | routes per unique | p95 U | max U |
|---|---:|---:|---:|---:|---:|---:|
| k12 C1, tokens 13 (`t57_p0_eager_win_off_c1.err`) | 104 | 38.73 | 0.372 | 2.69× | 54 | 82 |
| k12 C4, tokens 13 (`t57_p2d_distinct_eager_k12_c4.err`) | 104 | 40.05 | 0.385 | 2.60× | 56 | 82 |
| k6 C4, tokens 7 (`t57_p2d_distinct_eager_k6_c4.err`) | 56 | 28.72 | 0.513 | 1.95× | 39 | 53 |

These are measured route counts, not a synthetic workload. They say that the
current k12 token path issues about **2.69×** the routed weight-row loads that
the distinct experts in the layer need.

q4native storage geometry (Qwen4-35B-A3B, H=2048, I=512, E=256, K=8):

- q4_g64 row = H/2 + H/32 = 1088 B; one expert's gate+up = 1,114,112 B.
- q5_g64 row = I/2 + I/8 + I/32 = 336 B; one expert's down = 688,128 B.
- q8_g32 row = I + I/16 (32-wide groups); shared gate+up+down = 3,342,336 B.
- one routed expert gate+up+down = 1,802,240 B.

The CPU model (`verify_dedup_model.py`) counts **issued weight-row load bytes**
and **launched CTAs**, not time:

| k12 C1, 88 rounds × 40 layers | MiB/layer | total | reduction vs token |
|---|---:|---:|---:|
| current token path | 220.19 | 812.71 GB | — |
| full expert-dedup (ideal) | 69.76 | 257.48 GB | −68.3% |
| grouped-first hybrid (adaptive rule below) | 96.61 | 356.59 GB | −56.1% |

The routed-only part is 178.75 → 66.57 MiB/layer (−62.8%). The shared expert is
13 × 3.34 MiB/layer in the token path versus once with the grouped 32-column
shared tile, 41.44 → 3.19 MiB/layer, which is why the shared term matters.

### Existing grouped adaptive rule

The grouped path is adaptive below 128 tokens. `GroupCountScan` sets
`direct=1` when `jobs * 16 > 7 * assignments`; then the adaptive token path
runs instead of grouped kernels. With 32-column jobs and at most 16 routed
assignments per expert, `jobs == distinct experts` for our N≤16 widths. For
k12 (104 assignments) the threshold is U > 45.5. On the 3520 measured layer
steps, **2787 (79.2%) have U≤45 and take the grouped kernels; 733 (20.8%) take
the adaptive token path.** The grouped layers have mean U=35.4. Thus the first
experiment is a hybrid, not full dedup, and the model applies the same rule.

CTA launch counts from the current dispatch (SM=128, queued 32/SM):

- current token, N=13 with shared: gate-up 19,968 CTAs + down 13,312 = 33,280.
- grouped-first hybrid mean: gate-up 3,789 + down 3,801 = 7,590.
- ratio 4.38× fewer launched CTAs. (For grouped layers many launched CTAs exit
  when `blockIdx.x >= actual work`; this is a schedule count, not occupancy.)

### Prior negative evidence that bounds the conclusion

This is not the first weight-sharing attempt:

- `NINFER_MOE_TOKEN_SHARE` (Q4-only, gate/up only, 2-warp block, no shared/mask,
  no down) was **not faster**: C8 4k nsys gate-up 6.12 vs 5.88 ms; 262k C8
  decode 35.7–37.9 vs 48.5–51.6 tok/s FAST(P8). See the maintainer ledger
  sections 165–167.
- The existing grouped BF16-MMA path is a different mechanism: it covers gate,
  up, down and the shared term, uses persistent CTAs and TC, and has already
  been used at ≥47 tokens. Still, issued load-byte reduction is not a runtime
  prediction: duplicate loads can hit L2, and ALU/occupancy/latency are not
  modelled.

## Exactness constraint (must gate on GPU)

The grouped q4/q5 path is **not bit-identical** to the token path: grouped uses
BF16 MMA and grouped reductions; token uses SIMT FMA/warp reductions. Existing
ledger §102 measured grouped vs resident token PPL differences in an earlier
q4native kernel generation. Therefore enabling grouped at 13 columns may change
spec acceptance/hashes and possibly 24-id/PPL on any short-batch call.

No claim of exactness is made from the CPU model. The CPU bit-exact prototype
only checks a *different*, route-major-vs-expert-major scalar schedule that
keeps each route's dot and the down reduction order — it is not the existing
MMA grouped kernel. Before any default, require:

- no-spec 24-id and PPL golden;
- DFlash k12 C1/C4 spec hashes and acceptance identical to the pre-change arm;
- if acceptance differs, stop and treat it as a numerical contract change, not
  a free optimization.

If strict bit-exactness is mandatory and the grouped MMA path drifts, the
follow-up is a route-major-identical expert-major SIMT kernel (or no-go). The
prior SIMT share negative makes that lower-confidence.

## Prototype changes

Proposed patch (saved as `.temp/task73/grouped_first.patch`; **not applied**):
`src/ops/moe/routed_swiglu/cuda/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp`:

- `NINFER_MOE_GROUPED_FIRST` (13..47) overrides the per-shape threshold, default
  47. Its `allocation_boundaries` follow the override so workspace sizing prices
  both sides of the transition (otherwise grouped scratch can be under-sized).
- For grouped calls below 16 tokens, `plan.integer.shared.columns` is 32
  instead of 0. `with_column_tile` already supports 32; 0 throws.
- No kernel source changed. No default enabled. Only the q4_q5 H2048 shape is
  touched (not the 35B q4_q6 or the Qwen4Exp widths).
- The patch touches only this dispatch file; it has not been built here.

CPU helpers (ignored scratch, not products):

- `.temp/task73/verify_dedup_model.py`: parses the measured logs and prints the
  tables above.
- `.temp/task73/dedup_schedule_prototype.cpp`: scalar bitwise route-major vs
  expert-major regroup check. Result: PASS, 104 routes, 94 active, 16 expert
  groups; metadata bucketing ~1.8 µs per layer on this CPU. This validates the
  grouping/reduction-order idea only, not a GPU implementation.

## GPU/builder plan

1. Builder builds the env-gated dispatch; no default changes.
2. k12 C1 eager, no CUDA graph, `NINFER_EXPERT_LAYER_WINDOW=0` as in P2n/P2p:
   control vs `NINFER_MOE_GROUPED_FIRST=13`. Use `NINFER_DFLASH_PHASE_TIMER`,
   `NINFER_SPLIT_TIMING`, `NINFER_MOE_SPLIT_TIMING` to read verify ms, gate-up,
   down and `[split] columns=32`. Record startup/free VRAM and WDDM.
3. Exactness first: 24-id/PPL, k12 hash/acceptance, then k12 C1/C4 and k3/k6
   (4/7 columns should not enter the grouped path because 4,7 < 13). C4's
   26-column rounds will enter grouped; test them too.
4. If control/hash equal and verify time drops, scope grouped-first to
   speculative verify rather than leaving a global q4/q5 threshold env for all
   short prefill/decode calls. That scoping is a separate change and needs its
   own gates.
5. If hash/acceptance differs, stop for numeric-contract decision. If speed is
   neutral or worse, stop and move to the next portable item (tree/chain or
   draft-only kernels); do not fund the larger q4lite-style kernel port on the
   strength of load byte counts alone.

## CPU-only readiness review

Follow-up review while task71/task72 hold the builder/GPU:

### Patch correctness checked in source

- **Plan and capacity see the same threshold.** `select_plan` and
  `allocation_boundaries()` both call the one process-static `grouped_first()`.
  `interval_capacity` prices `boundary - 1` and `boundary`; with an override of
  13 it therefore prices both the token plan at 12 and the grouped plan at 13.
  Without that boundary change a grouped call could be allocated only the
  token workspace. The default (unset/invalid) array is still `{47, 768}`.
- **Shared expert below 16 is valid with 32-column tiles.** `with_column_tile`
  accepts 32 and 64, and 0 throws. `allocate_grouped` sizes
  `shared_activation` by tokens (two BF16 planes), not by `shared_columns`, so
  changing 0 to 32 when `grouped && tokens < 16` does not under-allocate.
  `grouped_q8_gate_up` handles partial `cols` and the paired high/low output
  planes. For direct layers `group_count_scan` has `info.direct`, and the
  grouped gate/down/shared/reduce kernels (including reduce) all return early,
  so only the adaptive token call runs.
- **Single job per expert at these widths.** With at most 16 assignments per
  expert and 32-column jobs, every active expert has one job; the adaptive
  `direct` test is therefore `U * 16 > 7 * assignments`, exactly what the CPU
  model uses. At width 13 this gives the measured 733/3520 (20.8%) direct
  layer-steps. No multi-job expert-column splitting is involved at N≤16.
- **Blast radius is one shape and one env.** Only the q4_q5 H2048/I512/E256/K8
  policy reads the variable; q4_q6 and H2560 are untouched. The variable is
  read once at shape-policy initialization, so each A/B arm must be a fresh
  process. Values outside 13..47 are ignored. Default is 47.
- **Do not combine first-arm envs.** The A/B should not set
  `NINFER_MOE_INT8_MMA`, `NINFER_MOE_TOKEN_FAST`, `..._PATHS`, `..._DEDUP` or
  `..._SHARE`; those change a different plan or rely on token-only storage.
  Keep the existing P2p/P2n window-off configuration for k12 eager, because
  that is the baseline whose 30.8 ms verify time this experiment targets.

### Exactness and attribution risks that remain

- The grouped q4/q5 kernels use BF16 MMA, grouped shared/down reductions and
  the grouped shared Q8 path. The token path uses SIMT `fmaf` and warp
  reduction. The two are **not expected to be bit-identical**. The prior
  resident-vs-grouped PPL difference is direct evidence that the arithmetic
  differs (different code generation/order). This is the main unknown.
- The 20.8% direct layer-steps take the *adaptive token* path, not the original
  token plan. That plan uses the same token kernels but `output_rows=4` instead
  of 2 for down; per-row FMA/reduction order looks preserved in source, but it
  still needs the exactness gate. Attributing a speed win to grouped kernels
  without separating these layers is not possible from wall time alone; nsys
  kernel names or a gated direct-count trace can separate them.
- **The env is process-global and not spec-only.** Setting it to 13 changes any
  routed call with 13..46 tokens, including short no-spec prompts/prefill
  remainders. Therefore:
  - no-spec 24-id/PPL must pass on the **unset-default** build (unchanged
    shipped path);
  - running 24-id/PPL with `NINFER_MOE_GROUPED_FIRST=13` is a diagnostic
    numeric-drift measurement, not an expected same-result gate;
  - the spec arm must be gated separately: DFlash k12 hashes and acceptance
    counts must equal the unset control.
  If a win requires changing no-spec numerical results, it is not a portable
  dropdown; scope the switch to the speculative verify call in a later patch.
- Memory: grouped workspace is larger than the token boundary at 13..46. The
  boundary fix makes capacity correct, but it can reduce free VRAM at near-tier
  (`EC14900`) and trigger WDDM/OOM. Record startup/free-after and do not judge
  speed from an OOM/slow-state arm.
- C4 may issue 26/39/52-column rounds in other harnesses (P2e says that
  particular harness did not, but the code can). With env=13 those enter the
  grouped path too (`jobs` can split at >32); they should be included in the C4
  hash/acceptance check.

### Pre-registered test matrix

| # | Arm | Purpose / pass condition |
|---|---|---|
| T0 | default, no env | Build + default gates: 24-id/PPL and DFlash k12 baseline unchanged. `NINFER_MOE_GROUPED_FIRST` absent means old plan/workspace. |
| T1 | policy/capacity unit (no GPU if a host test exists) | env=13: `select_plan(13,true)` has grouped=true, adaptive=true, token paths=3, shared.columns=32; policy capacity covers grouped scratch; invalid values (`12`,`48`,`x`) fall back to 47. |
| T2 | k12 C1 eager, window off; control vs env=13 | Primary A/B. Exact hash/accepted count; phase-timer verify ms; `[split] columns=32 gate_up/down`; nsys/grouped kernel fraction; free VRAM. |
| T3 | k12 C4 eager; control vs env=13 | 13- and any 26/39/52-column rounds: hashes/acceptance exact; wall/verify; memory. |
| T4 | k3 (4 cols) and k6 (7 cols), eager and graph, env=13 | They are below 13, so must stay bit-identical in hash, acceptance, and timing; this is the blast-radius control. |
| T5 | k12 graph, env=13 after T2 | Only if eager passes. Masked subset changes `assignments`; verify direct/grouped mix and exactness. Do not combine with MTP. |
| T6 | no-spec 24-id/PPL with env=13 | Diagnostic only: record any drift and confirm whether global env can ever be a product switch. Do not waive the default no-env gates. |

Stop conditions: build/capacity mismatch; spec token hash or accepted count
changes; no-env gates change; near-tier OOM/free-after collapse; or verify time
is neutral/worse in the primary C1 arm. In any of those cases, do not default or
write a new kernel; report the numeric or performance stop and move to the next
portable item.

## Builder handoff (prepared, not run)

The patch is saved outside the source tree so queued task72/task79 and task71's
probe builds cannot pick up an unbuilt edit. Before applying, the builder should
confirm the intended HEAD and that no other source change occupies this file.

1. From `H:\repo-current`, `git apply --check .temp/task73/grouped_first.patch`
   then `git apply .temp/task73/grouped_first.patch` (only the q4_q5 H2048
   dispatch file; default remains off).
2. Incremental build in `build-win` for `ninfer`, `ninfer-perplexity` and
   `ninfer-serve` (Ninja; the q4_q5 dispatch object and dependants rebuild).
   Record binary hashes and the exact command. No test framework, MTP or
   unrelated kernel is touched.
3. Keep **one binary for both A/B arms**: control is the same build with
   `NINFER_MOE_GROUPED_FIRST` absent; arm is a fresh process with it set to 13.
   This removes build drift between the arms. `NINFER_MOE_GROUPED_FIRST=47`
   (and invalid values) must match the absent arm.
4. Use the existing P2n/P2p k12 eager setup (window-off/scoped default,
   `NINFER_DFLASH_PHASE_TIMER`, `NINFER_SPLIT_TIMING`, optionally
   `NINFER_MOE_SPLIT_TIMING` for the grouped columns=32/64 timing). Do not set
   other MoE token/int8 envs in the primary A/B. Save json/err/guard artifacts
   under `.temp/task73/` and snapshot the built executables there.
5. Apply T0–T6 above. T0/T6 are the default no-env gates; T2 is the primary
   speed/exactness gate; T4 is the k3/k6 blast-radius control. The source edit
   is one reversible file, so a failed numeric result is a clean `git apply -R`
   (after preserving the evidence) rather than a merged default change.

## GPU result — STOP (2026-12-23)

Task-73 received the slot after task72. The one-file patch was applied and
built incrementally with vcvars64/Ninja (`ninfer.exe`, `ninfer-perplexity.exe`,
`ninfer-serve.exe`). Patched binary snapshot and hashes are in `.temp/task73/`
(`built/`), with build log `build_vcvars.log`.

### Passed

- **T0 default no-env gates:** 24-id matches and PPL is
  `overall 1441 0.161607 1.175399`; pass.
- **T1 policy unit:** compiled `dispatch.cpp` on CPU with a test main.
  env=13 gives `grouped=1, adaptive=1, token.paths=3, token.rows=4,
  shared.columns=32`, and boundaries `[13,768]`; unset/47/12/48/garbage give
  the shipped boundaries `[47,768]` with 13 columns still grouped=0. The
  policy fields match the plan.

### T2 primary A/B — both exactness and speed fail

Same binary, k12 C1 eager, window-off config, 13,500 chars / 256 new, c=1:

| arm | hash | accepted | decode tok/s | wall s | rounds | verify ms/round | total verify ms |
|---|---|---|---:|---:|---:|---:|---:|
| control (env absent) | `aeaae1a5e66a10e6` | 168/1002 (16.8%) | 86.7 | 4.49 | 88 | 31.68 | 2787.5 |
| `NINFER_MOE_GROUPED_FIRST=13` | `dcfa0fd38470f2ac` | 163/1076 (15.1%) | 76.3 | 4.87 | 93 | 34.15 | 3175.7 |

- Exactness gate fails: content hash and acceptance both drift. Control
  reproduces the known k12 hash.
- Speed also regresses: verify is ~7.8% slower per round, and lower acceptance
  adds five rounds, so wall rises from 4.49 to 4.87 s and decode falls
  86.7→76.3 tok/s.
- `NINFER_MOE_SPLIT_TIMING` was not set in this first arm, so it cannot say
  how much of the regression is grouped vs adaptive-token; the go/no-go does
  not depend on that attribution.

### Stop action

Per the pre-registered stop rule, I did **not** run T3/T4/T5 or continue
seeking a speed result. The patch was reverted, the three binaries rebuilt
from the reverted source, and no ninfer process was left running. The built
patched binaries, control/arm json/err, phase CSVs, T0/T1 logs and reverted
baseline binary snapshot are under `.temp/task73/`.

Conclusion: the existing grouped q4/q5 path is not a drop-in verify win for
k12: its BF16-MMA arithmetic changes tokens and it is slower here. Do not
pursue a new dedup kernel on the strength of the CPU load-byte model; move to
the next portable item and keep the default unchanged.
