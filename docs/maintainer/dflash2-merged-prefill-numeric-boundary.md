# DFlash2 k12 spec-on C2/C4 drift — boundary: merged-rectangle prefill vs single-lane prefill (2026-12-26)

Source base: `H:\repo-current` HEAD `217f4a9b9` + the other P0 determinism diffs present at
13:59; snapshot exe SHA-256
`EBCFDCE9CA7BE9591818F8F7150DF02B8D64C8AB8C0A6D401EF6CAD5C0B66105`
(`build-win/apps/ninfer-serve.exe`, 13:59:12). No production code change (no commit, no plan or
route edit, no live restart). Evidence: `.temp/task131/dflash-determinism/` (`probe_runs/dfprobe1`,
`probe_runs/dfprobe2`, `REPORT.md`).

## Result

After the P0 fixes, spec-off C1/C2/C4 pass but spec-on DFlash2 k12 C2/C4 still varied. The
residual is **not** decode batch width, the DFlash2 draft proposal, acceptance, or the
routed-SwiGLU / linear_add T routes. It is the **merged-rectangle prefill** (concurrent prompts
prefilled in one rectangle) taking a numerically different branch than the single-lane prefill:

| arm (same prompt, C2, k12, eager) | single-lane prefill | merged prefill |
|---|---|---|
| D2 C2 (5 rounds, distinct prompts) | rounds 0,1,2,4 → `9f1158edcc…` / `d898d03fd9…` | only round 3 → `99d11532b6…` / `c6b59ddd09…` (acceptance [1,0…] vs [6,3,3…]) |
| E1 C2 all-same, `NINFER_PREFILL_BATCH_EXEC=1` | rounds 0,1 → `9f1158edcc` both slots | round 2 → `99d11532b6` both slots (= D2 round 3 slot0) |
| E2 C2 all-same, `NINFER_PREFILL_ADMIT_FIRST=1` | all rounds → `9f1158edcc` both slots (stable) | — (merge pinned off) |

- D2 round 3 is the only round whose prefill merges: `[pack-probe] append batch=2 width=1024
  live=1024` ×2 then `batch=2 width=512 live=462`; other rounds are `batch=1 width=2508`
  (round 0 also 4096+486). Decode verify rounds with `batch=2` (rows 4..14 etc. of
  `phase_timer.csv`) reproduce the batch=1 hash → decode T is not the source.
- `[feat-tok] lane=0 pos=0`: single-lane `d8ccec978f802185` vs merged `e971a417c762b16e` — the
  first target tap feature (pos 0) already differs; the first generated token diverges (2 vs 10)
  and the whole greedy continuation differs.
- Repeated merged rounds are deterministic (`99d11532b6` in both slots and across runs) — this
  is a deterministic branch contract, not a race.

## Numeric contract / near-tie

- E1 target verify top1−top2 margins (n=466 valid columns): min 0.0625 (1 BF16 ulp at top1 8..16),
  median 1.25 on top1≈18 (6.9% of top1), 12.4% ≤ 0.25, 24.2% ≤ 0.5. Greedy decisions live in a
  near-tie regime, so a low-bit difference from a different prefill branch flips the first token;
  DFlash2 features/draft/acceptance then follow that different branch. No NaN/Inf/crash; both
  branches produce coherent, individually reproducible sequences.
- PPL (`ninfer-perplexity`) is single-lane and does not enter the merged rectangle; task143's fit
  gate with merged prefill default-on reported 24id/PPL baseline match.
- Accepted numeric contract: with merged prefill on, concurrent requests may receive the merged
  branch's alternate (low-bit-different) greedy sequence. Do **not** unify the branches or cut
  merged prefill for hash equality.

## Performance (why merged prefill stays)

- E1 merged round: `[prefill-merged-time] rows=2 width=1024 wall_ms=556.1`, `…1024…414.1`,
  `rows=2 width=512 wall_ms=273.3` → 1.243 s for 2×2510 tokens; E2 two single-lane prefills
  1.568 s mean → −20.7% prefill wall, TTFT mean 1.263 vs 1.527 s (−17.3%).
  D2 distinct-prompt round: 1.385 s vs ≈1.52 s pair (≈−9%).
- task143 fit gate: 18,077/26,771 = 67.5% prompt tokens covered by 8 merged passes (lanes
  {2:3,3:3,4:2}, width 1024/512/128/16); controller enables merge only when measured
  `merged_ms < 0.95 × separate_ms`.

## Gate recommendation

A cross-round token-hash gate must not mix prefill compositions: either pin
`NINFER_PREFILL_ADMIT_FIRST=1` (verified stable: E2 both slots 3/3 = C1 `9f1158edcc`), or keep
merge on and compare runs with the same prefill decomposition (logged by `[pack-probe] append
batch=… width=…` / `[prefill-merged-time]`). Merged-vs-single-lane token equality is not a
required invariant.

## Not changed / ruled out

- `src/ops/moe/routed_swiglu/cuda/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp` `select_plan`
  T branches (grouped ≥47, adaptive ≤128, token.output_rows, shared.columns): untouched (user
  clarification: width-specialised branches are design; only real arithmetic/rounding errors
  would be fixed). D2 batch=2 verify rounds hash-identical to batch=1 and E2 stable confirm they
  are not this drift.
- Q5 `linear_add` T routes: q4native is HC-enabled (normalized != nullptr) → plain
  `ops::linear`; T=13..52 all use the same `launch_q5_mma_r64_c128` template. Not on this path.
- DFlash2 pack proposal is per-lane fixed shape (batch=1, k=12 → block_rows=16, real_columns=12);
  it only changes because the target tap features changed.
- GDN target verify, QSA decode splits, attn-input T buckets, HC mix: untouched and not the source.
- Residual: the exact first differing op/layer inside the merged rectangle was not attributed
  (would need a per-layer row-hash probe; drafted then reverted before build/run). Plausible
  T-sensitive prefill branches for a later audit: QSA `sparse_gqa_plan` `visible <= 2051`
  FullPrefix vs Mma and other prefill-width thresholds — not claimed as root cause.
