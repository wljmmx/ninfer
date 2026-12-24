# task-101 — DFlash/DFlash2 Strata backlog after task-73

Status: **PARKED / closed — no active draft-optimization item.** Low-risk wins
delivered: pack-block CUDA graph (env-gated) and Q5 top-k tile24 narrow default
(columns 9..24, exact C1/C4/width gates). Split attention, bit-plane head,
block env knobs and fixed-width Q4 GEMM were rejected/not profitable. Large
rewrites (C2–C5) parked without approval. Release/R unchanged.

## GPU result (2026-12-24) — pack-block graph PASSES, env-gated only

After task99/task100 released the token, the one-file patch was applied and
built incrementally with vcvars64/Ninja. `NINFER_DFLASH2_PACK_GRAPH=1` was
tested on the P2n/P2p k12 C1 eager setup (13,500 chars, 256 new, window-off,
control = same binary with the env absent):

| run | arm | content hash | accepted | decode | wall s | draft ms/round |
|---|---|---|---:|---:|---:|---:|
| 1 | control | `aeaae1a5e66a10e6` | 168/1002 | 87.9 | 4.379 | 1.933 |
| 1 | graph | `aeaae1a5e66a10e6` | 168/1002 | 91.7 | 4.117 | 1.646 |
| 2 | control | `aeaae1a5e66a10e6` | 168/1002 | 90.3 | 4.146 | 1.858 |
| 2 | graph | `aeaae1a5e66a10e6` | 168/1002 | 92.1 | 4.183 | 1.555 |

Mean control
decode 89.1 vs graph 91.9 tok/s (+2.8 tok/s, +3.1%); mean wall 4.263 -> 4.150 s
(-2.6%); mean draft phase 1.896 -> 1.601 ms/round (-0.295 ms, -15.6%). The
content hash and accepted counts are identical in every k12 run.

The 8-row path was also exercised: k6 C1 eager with `NINFER_DFLASH2_PACK_GRAPH=1`
captured `rows=8` and reproduced the known k6 hash `f039c95befba5a50`
(157/584). Capture log: `[pack-graph] captured seq=0 rows=16` for k12 and
`rows=8` for k6. No capture fallback was triggered. No WDDM governor entered
(gov 0), free-after stayed in the same ~3 GiB range as control.

The measured win is draft-only and below the 4.6% phase ceiling; it does not
change the target verify path. The env-gated patch is kept applied for
follow-up, not defaulted. Evidence is under `.temp/task101/` (`built/`,
`ab_summary.*`, `phase_summary.*`, k12/k6 json/err, phase CSVs, logs).

## Draft subphase profile (2026-12-24, graph-block arm)

Env `NINFER_DFLASH2_SUBPHASE_TIMER=<csv>` (requires the existing
`NINFER_DFLASH_PHASE_TIMER` too; eager C1 only; batch>1 is deliberately not
armed) records: prep, context, proposal total, block, head, select, proposal-
other, D2H, verify-input prep. The probe is compiled out of the default behavior
by env; the existing phase timer's accept sync supplies the final
synchronization. k12 C1, graph capture on, medians excluding the capture round:

| draft piece | median ms/round | share of draft |
|---|---:|---:|
| block (pack drafter, graph replay) | 0.641 | 42.9% |
| head (`ops::linear_topk` A16, Q5 full head) | 0.585 | 39.2% |
| context append | 0.141 | 9.4% |
| select / proposal-other / D2H / prep | 0.109 | remainder |
| **draft total** | **1.494** | 100% |

Mean totals (including occasional outliers): block 0.644, head 0.660, context
0.153, total 1.577 ms. So **head and block are co-dominant**; context is only
~0.14 ms. A draft-only change to attention or context cannot deliver the
remaining upside alone.

### 65-chunk attention split + fast merge: rejected

Backported upstream's `attn_part_tc_single32_kernel` / `attn_merge_fast_kernel`
behind `STRATA_DF2_ATTN_SPLIT=1` (65 x 32-key chunks; 65-chunk part buffer).
Compiled; 24-id/PPL default gates passed. On k12 C1 (graph block on), split
attention:

- changed the content hash `aeaae1a5e66a10e6` → `7a2770e54f5cd082` and acceptance
  168/1002 → 164/1071; exactness gate failed;
- block median barely moved 0.645 → 0.635 ms (about 0.01 ms, ~1.6%) and decode
  was 89.3 → 87.8 tok/s. No benefit.

The split-attention source and allocation changes were reverted (attempt saved
at `.temp/task101/attn_split_attempt.patch`); the binaries were rebuilt with
the block graph + timing probe only. Do not pursue 65-chunk attention further.

### Next candidate after profile

The **draft head is now the next largest draft-only target** (~0.59–0.66 ms out
of 1.49–1.58 ms): it reads the full 248,320-row Q5_G64 output head (333.7 MB)
once per round. The artifact also has a full-vocab q4_g64 `proposal.head`
(270.2 MB) but using it would be a numeric substitution, not an exact
optimization. Next CPU step if funded: q5-g64 exact/bit-plane top-k PoC (or
demonstrate it cannot beat the current A16 head); keep q4lite vhead excluded.
Design and cost analysis: [task101-dflash-head-bitplane-design.md](task101-dflash-head-bitplane-design.md).
**Update (2026-12-24): real-head CPU replay rejected the top-16 bit-plane path**
(hi4 candidate mean 74,796 rows/token; union 65.3% of vocab; stage1+union
stage2 traffic exceeds the current head). Next: block GEMM/conv or direct
`q5_m64_linear_topk_kernel` tuning. Details in the design document.
KV fuse is below head/block in anticipated payoff because context is only
~0.15 ms.

## What is already decided

- Task-57 P2k: eager k12 draft is ~1.8 ms/round (4.6%); target verify is
  95.2%. Any draft-only item has an overall ceiling below ~4.6% unless it also
  changes acceptance or target work.
- Task-73 (grouped q4/q5 verify at 13 columns): STOP/no-go. It changed the token
  hash (`aeaae1a5…` → `dcfa0f…`), acceptance (168/1002 → 163/1076) and slower
  verify (31.68 → 34.15 ms/round). The existing grouped path is not a drop-in
  target-verify win; see [task73-verify-dedup.md](task73-verify-dedup.md).
- Seat-window growth (P2n) was falsified: window-off made eager faster and the
  device graph unaffected. No device-window work.
- Do not wholesale-port q4lite: its target engine, Q4S/weight formats and
  Blackwell bit-plane head are a different execution stack. Our real 16-row pack
  block is an extension beyond upstream's trained eight-row block; do not replace
  it with q4lite's eight-row DFlash2.

## Backlog priority

| Rank | Item | Expected size / why | Feasibility now | Decision |
|---:|---|---|---|---|
| **1** | **CUDA-graph the pack draft block** | Removes per-round launch gaps from the 5-layer block forward, inside the 1.8 ms draft budget. No arithmetic change (same kernels). Upstream already captures its context+block draft per context-row count (`engine/src/core/dflash2.cpp:1274-1325`); our host driver deliberately stripped graphs (`src/ops/dflash2/pack_drafter.cu:1-5`). | Small, self-contained in `src/ops/dflash2`; CPU patch prepared | **First A/B.** Env `NINFER_DFLASH2_PACK_GRAPH=1`, default off |
| 2 | Draft subphase timing (context vs block vs head vs D2H) | The 1.8 ms split is not known; needed to rank 3–6 and measure item 1's isolated effect | CPU instrumentation; no kernel port | Add/measure with GPU slot |
| 3 | 65-chunk split DFlash attention + fast merge | Upstream's opt-in `STRATA_DF2_ATTN_SPLIT` uses 65 chunks for NKV≤4 instead of 17; only 68 CTAs at 17 chunks for QH=16/KV=2 on a 128-SM card. Could cut block attention latency | Needs a kernel backport from newer `dflash2.cu` (the vendored 0.1.79 snapshot has no `attn_part_tc_single32_kernel` / fast merge); build risk | Next if block graph gain is small |
| 4 | All-layer KV fuse (`STRATA_DF2_KV_FUSE`) | Upstream replaces per-layer context K/V projection with fused launches. Draft-context only | Needs descriptor/all-layer kernels absent in vendored file | Later; smaller than block forward |
| 5 | Remove redundant context D2H syncs | `append_context_impl` already D2H-syncs commit counts; `PackDrafter::context` D2H-syncs positions again. Removing one is numerically free | Requires an API change in `execution/draft.cpp` (outside this task's initial scopes; coordinate task100) | Low-risk follow-up after graph A/B |
| 6 | VHEAD / shortlist head PoC | Head is inside draft budget. Strata q4lite vhead is Blackwell/S8_K; general shortlist is opt-in and needs supported target-head types. Our artifact's head is Q5_G64 and the pack has no draft-vocab file | CPU algorithm PoC possible; uncertain; not drop-in | Reject q4lite vhead. A q5-g64-only PoC only if draft head is profiled large |
| 7 | Tree / 2-block chain / fork plumbing | Tree can buy accepted tokens per round but needs per-path KV + GDN state forks/commit; upstream's own register is mixed and reopened only with a major fork redesign (`docs/maintainer/dflash.md:277-321,773-887`). Our real 16-row chain already gives 12/15 drafts; two-block chaining adds no width beyond that. | Large target work, outside a draft-only loop | Park until a target tree-verify design is funded |
| 8 | q4lite verify kernels / bit-plane target head wholesale | Different format + target engine; task73 already showed existing grouped path drifts/loses | Not portable without a new engine/format contract | Do not start |

## Chosen CPU prototype: draft-block graph capture

Why first: it is a real Strata mechanism that is missing from our vendored
host driver, it needs no new arithmetic, and its blast radius is a block of DFlash
draft code rather than target verification. The measured ceiling is only the draft
part of 4.6%; the win may be small, so the GPU gate is strict.

### Proposed mechanics (`NINFER_DFLASH2_PACK_GRAPH=1`, default off)

`PackDrafter::block()` currently runs about five layers of kernels (QKV, conv/norm,
attention, MLP, etc.) as separate launches for every draft round. The patch:

- allocates three small stable device buffers only when the env is on: anchor
  token, block position, and `hidden × kBlockRowsMax` BF16 embeddings;
- copies those inputs to the stable buffers on the stream each call;
- records `block()`'s existing kernel sequence once per **(bound sequence, rows)**
  with `cudaStreamBeginCapture` / `cudaGraphInstantiate`, caches the exec, and
  launches it (including on the recording call);
- leaves the same `block()` body and kernels untouched; the graph is just their
  recorded launch sequence;
- falls back permanently to the unchanged eager path if capture/instantiate
  fails; skips graph handling when the stream is already capturing (so it cannot
  nest inside a target graph capture);
- destroys cached execs before freeing graph input buffers.

The cache key is needed because the five K/V ring pointers differ per sequence
(`bind_sequence`), and rows=8 vs 16 select different kernel paths. No target,
head, context or MTP code is touched.

### Limits

- This captures **block only**, not `context()`, head `linear_topk`, selector or
  D2H. It cannot reach the full 4.6% draft ceiling by itself.
- D2D input copies (two words + up to 64 KiB) still occur per round.
- It changes no floating-point operation; exactness is expected to be identical,
  but the spec hashes/acceptance gate is still mandatory.
- First use pays graph capture; warmup/capture costs can show up in the first
  round's timing. Use a multi-round run and compare round mean after warmup or
  report both first-round and steady state.
- If the graph captures only a small fraction of the 1.8 ms, stop; do not fund
  deeper graph work.

## GPU/build plan when token is available

1. Confirm task99/task100 are done with the token; apply the one-file patch from
   `H:\repo-current`, build the three binaries incrementally with vcvars64.
2. T0: default gates (24-id/PPL) with env absent, then `NINFER_DFLASH2_PACK_GRAPH=1`.
   The env is draft-only; no-spec gates should be unaffected. Record hashes.
3. DFlash k12 C1 eager window-off (P2n config) same binary:
   control env absent vs `NINFER_DFLASH2_PACK_GRAPH=1`. Fresh processes.
   Require identical hash and accepted count. Record `NINFER_DFLASH_PHASE_TIMER`
   draft mean, `[pack-graph] captured seq=.. rows=..` and round count.
4. Repeat k6/k3 or k12 graph only if k12 C1 passes and the patch shows a draft
   gain; do not mix with other MoE envs.
5. If exact or speed pass: keep env-gated for follow-up. If capture fails (`[pack-graph] capture failed`), capture the CUDA error and revert; fallback
   should still produce the exact eager result.
6. Revert the file and rebuild baseline if the A/B fails, as in task73.

No new numbers are claimed yet: the only current measurement is P2k's 1.8 ms
draft total, not a block sub-time. The CPU patch is not compiled; static review
and `git apply --check` are the only checks so far.

## Direct Q5 linear-topk tile tuning — exact win (2026-12-24)

After the bit-plane no-go, the next low-risk exact candidate was the existing
`q5_m64_linear_topk_kernel` itself. For 12 columns `linear_topk` plans
`(rows=64, tile=16, block_k=128)`. An env-gated tile selector
(`NINFER_LINEAR_TOPK_Q5_TILE`, default off, values 8..128 step 8) compiled
unchanged Q5 arithmetic; the only change is the MMA column tile/warp split.

k12 C1, same binary, graph-block on, window-off (two runs each):

| arm | hash | accepted | decode | wall | head median | head mean | draft median |
|---|---|---|---:|---:|---:|---:|---:|
| control tile16 | `aeaae1a5e66a10e6` | 168/1002 | 87.0 / 90.0 | 4.417 / 4.329 s | 0.586 ms | 0.645 / 0.713 ms | 1.494 / 1.498 ms |
| tile24 | `aeaae1a5e66a10e6` | 168/1002 | 91.0 / 91.1 | 4.361 / 4.297 s | **0.471 ms** | 0.544 / 0.554 ms | 1.377 / 1.381 ms |

Head median: **0.586 → 0.4715 ms (−19.5%)**. Draft median:
**1.496 → 1.379 ms (−0.117 ms, −7.8%)**. Mean decode 88.5 → 91.05 tok/s
(+2.9%), mean wall 4.373 → 4.329 s. Hash and acceptance are identical.

Tile32 was not better overall: head median 0.482 ms (mean 0.528) but its single
run was 4.641 s / 81.7 tok/s, likely awkward occupancy; do not pick it from the
head-only number. Tile24 also improved k6 C1: head median 0.594 → 0.458 ms,
draft 1.267 → 1.129 ms, same hash `f039c95befba5a50` / acceptance 157/584,
decode 36.9 → 37.5. So tile24 is not a k6 regression.

The override is still available, but the **narrow default is now enabled**:
columns 9..24 use tile24; columns <=8 stay tile8 (broad tile24 regressed k3 C1
graph, so k3 was excluded). C1/C4 k3/k6/k12 gates were exact, governor 0 and
free-after stable. No release/R change. Evidence under `.temp/task101/q5tile*`
and `matrix_*`. Details: [task101-q5tile24-default-plan.md](task101-q5tile24-default-plan.md).
Remaining reachable widths 9..11 and 13..15 were also exact; width16 is
unreachable (`kDFlashDecodeMaximumDrafts=15`).

### Block GEMM/conv follow-up — no exact low-risk win (2026-12-24)

The raw nsys share of `gemm_tc_kernel<true>` (~70% of Strata kernels) is
**prompt-context construction, not steady block** (call-site audit: prefer_tc
is only set in `record_context`); the prompt-heavy `kv_ring`/`rms_quant` counts
have the same caveat. Steady block's Q4 GEMM is `gemm4_rows_kernel<2,2,2>`
(~0.18 ms/round). The existing `STRATA_DF2_GEMM*` env sweep still produced no
exact win (`GEMM_TC=1` changed the hash); no source/default change was made.
Details: [task101-dflash-block-gemm-profile.md](task101-dflash-block-gemm-profile.md)
and the next-candidate scoping note
[task101-next-gemm-scope.md](task101-next-gemm-scope.md).

## Closing summary (2026-12-24) — task101 parked

C1 CPU spike closed: `gemm4_rows_kernel<2,2,2>` already computes all 8 columns
with fully unrolled loops; `ncols` is used only in the epilogue store branch,
so fixed-width specialization has effectively zero upside (<0.1% overall at
best, not worth a build/GPU slot). No source change.

Final accounting: draft is ~4.1% of a k12 C1 round; block ceiling ~1.9%,
steady Q4 GEMM ~0.18 ms (~0.53% ceiling), head ~0.47 ms (~1.4%), context ~0.14
ms (~0.42%). With the easy wins already taken, no remaining low-risk
draft-only item has meaningful end-to-end upside. **Task101 is parked with no
active item; larger exact kernel/fusion rewrites require separate lead
approval and a non-draft-only scope is needed for material decode gains.**
