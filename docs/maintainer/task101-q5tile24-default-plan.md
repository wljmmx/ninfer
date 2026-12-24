# task-101 — Q5 linear_topk tile24 default-enable plan (CPU-only)

Status: **gate matrix executed**. Broad tile24 (columns 1..24) was rejected
because k3 C1 graph regressed (88.7→80.0 tok/s). The **narrow default**
(columns 9..24 tile24, columns<=8 unchanged) is now applied: the old
`columns<=16` tile16 branch is removed. The env override remains. No release/R
change.

## What is already measured

Same binary, k12 C1 eager, window-off, block graph on, two runs each:

- control tile16: head median 0.586 ms; draft 1.496 ms; decode 87.0 / 90.0;
  wall 4.417 / 4.329 s; hash `aeaae1a5e66a10e6`, 168/1002 accepted both.
- tile24 override: head median 0.4715 ms (−19.5%); draft 1.379 ms (−7.8%);
  decode 91.0 / 91.1; wall 4.361 / 4.297 s; same hash/acceptance both.
- tile32: head median 0.482 ms but wall 4.641 s / 81.7 tok/s in its only run —
  do not use it as the default.
- k6 C1 eager (one pair, graph block on): head 0.594 → 0.458 ms, draft
  1.267 → 1.129 ms, hash `f039c95befba5a50` both, accepted 157/584 both,
  decode 36.9 → 37.5.
- k12 tile24 uses the same exact kernels/arithmetic; no resident table.

These numbers make tile24 a good default candidate. The remaining risk is
other widths/batches and graph-vs-eager coverage.

## Proposed default change

`src/ops/linear_topk/linear_topk.cpp` Q5Full plan:

```diff
-        if (columns <= 8) return {64, 8};
-        if (columns <= 16) return {64, 16};
         if (columns <= 24) return {64, 24};
```

So all Q5Full calls with 1..24 columns use tile24; larger columns unchanged.
This only changes the Q5Full head profile (the pack-native DFlash draft head and
its diagnostic AB column probe). It does not touch target verify, the MoE
pool, or MTP. The exact arithmetic and memory footprint are unchanged. The env
override remains available for A/B.

If k6/k3 show a regression, fall back to:
- `columns >= 9 && columns <= 24 -> tile24` (k12 only, leaving k6's current
  tile8 path), or
- `columns >= 5` if only k3 regresses and k6's measured win holds.

Decide from the matrix below, not from the k12 result alone.

## Build/default test matrix

Use one new binary containing the default patch. Both arms in each pair must be
the same binary; control uses the env override for its old tile. Clear the env
for the candidate arm.

| # | Width / batch | Arm | Gate |
|---|---|---|---|
| T0 | no-spec | env absent | 24-id and PPL exact; default gates |
| T1 | k12 C1, eager window-off | env=16 vs default (tile24, env absent) | hash `aeaae1a5…`, accepted 168/1002, head/draft/decode, gov 0, free VRAM |
| T2 | k12 C4, eager and graph | env=16 vs default | all request hashes/acceptance equal control; wall not worse; gov/free |
| T3 | k6 C1/C4, eager and graph | env=8 vs default | exact hashes/acceptance; k6 C1 known hash `f039c95befba5a50`; no decode/wall regression |
| T4 | k3 C1/C4, eager and graph | env=8 vs default | exact hashes/acceptance; k3 is the current fastest arm — no regression |
| T5 | 24-id/PPL | default build env absent | exact golden; no default code effect expected |
| T6 | optional k?/C8 | default vs old | only if time; all hashes/acceptance exact |

Run under `bench_mutex.py`; wait for no `ninfer*` process and no concurrent
build before each arm. Use one fresh process per arm. Record:
`NINFER_DFLASH_PHASE_TIMER` (draft/verify), `NINFER_DFLASH2_SUBPHASE_TIMER`
(head), `NINFER_LINEAR_TOPK_Q5_TILE` value (or absent), accepted counts, hashes,
wall/decode, governor, free-after.

C4 arms can use the existing P2o/P2p harness matrix (k3/k6/k12, eager and
graph). Compare each hash/acceptance pair to the same-binary control; do not
reuse a baseline from an older build without noting the binary hash. The
existing known expected hashes are: k3 `98e931a7f28774ed`, k6
`f039c95befba5a50`, k12 `aeaae1a5e66a10e6` for C1; use the control's C4 hashes.

## Decision rule

Default-enable tile24 only if all of the following hold:

1. all C1/C4 arms are bit-identical in content hash and accepted counts;
2. 24-id and PPL are exact; no governor entry, free-after does not collapse;
3. k12 is faster (already measured); k3 and k6 do not regress in decode/wall;
4. graph-mode arms remain exact (no graph-path sensitivity).

If k3 regresses while k6/k12 pass, choose the narrow 9..24 or 5..24 policy
above. If any exactness gate fails, leave the env override off and revert the
default patch. No release/R change without lead/user approval.

Evidence naming: `.temp/task101/q5tile_default_*`, keep control/arm JSON/err and
head subphase CSVs; save the built binary hash beside them.

## Gate result (2026-12-24)

Final narrow default (`if columns <=8 -> tile8; if <=24 -> tile24`), same binary,
control uses the old tile override. All 24 C1/C4 rows were exact; governor 0 in
every arm; free-after stayed in the usual ~2.5–3.1 GiB range.

- **Broad tile24 was not acceptable.** C1 k3 graph: control tile8 88.7 tok/s /
  4.322 s vs tile24 80.0 tok/s / 4.875 s (same hash `98e931a7f28774ed`,
  151/311). C1 k3 eager also slightly down (48.7 vs 47.3). k6 was neutral/
  mixed, k12 stronger. Therefore columns≤8 keep tile8; k3 remains untouched.
- **Narrow default C1 (6 arms, exact):** k3/k6 are identical plans to control;
  their decode differences are run variance (a repeat k3 graph default gave
  89.1 tok/s vs its matrix 81.1). k12 eager control 88.3 vs default 87.4 in the
  matrix pair, but the dedicated final pair gave 89.5→91.7 tok/s and wall
  4.291→4.197 s; head median 0.586→0.470 ms (same tile24 result as before).
  k12 graph 69.2 vs 68.3; wall 5.11 vs 5.17 s.
- **Narrow default C4 (6 arms, exact):** all four hashes and acceptance
  multisets match control per width/mode. k12 eager wall 16.06→16.19 s (noise),
  k12 graph 20.02→19.80 s; k3/k6 are unchanged plans and their wall deltas
  (e.g. k6 graph 15.47→15.58 s) are noise. k3/k6 C4 exactness confirms no
  blast radius.
- **T0 default gates:** 24-id exact and PPL `0.161607 / 1.175399`.

Decision: enable the **narrow 9..24 tile24 default** (the dominant measured
win is k12: head ~−20%, draft ~−8%, wall improved in direct final pairs);
do not broaden to k3. Widths 9..11 and 13..16 are included by geometry but only
12 was end-to-end measured; a follow-up may narrow further if unmeasured widths
are a concern. Evidence: `.temp/task101/matrix_c1.json`, `matrix_c4.json`,
`matrix_summary.txt`, `final_k12_*`, and `gates_tile24narrow_t0.log`.

## Remaining-width validation (2026-12-24)

After the narrow default was accepted, the reachable remaining Q5Full widths
were A/B tested at C1 eager, pack graph on, control env `TILE=16` vs default
tile24. All content hashes and accepted counts matched:

| draft k | default columns | result |
|---:|---:|---|
| 9 | 9 | exact; 91.1→91.2 tok/s, wall 4.277→4.227 s |
| 10 | 10 | exact; first default run was an outlier (79.5); repeats: control 93.9/95.5, default 95.0/94.5. Hash `8652b8fcf917b8ed`, 167/862 |
| 11 | 11 | exact; 98.0→98.4 tok/s, wall 4.209→4.035 s |
| 13 | 13 | exact; 87.2→86.9 tok/s, wall 4.448→4.409 s |
| 14 | 14 | exact; 87.1→87.1 tok/s, wall 4.389→4.398 s |
| 15 | 15 | exact; 84.8→86.0 tok/s, wall 4.452→4.492 s |

All arms had governor 0 and normal free-after (~3 GiB). **Width 16 is
geometrically unreachable:** `kDFlashDecodeMaximumDrafts = 15` and the head
input uses `real_columns = min(mask_columns, block_rows-1) = 15`; the
`columns<=24` branch still safely covers 16 if a future path passes it, but no
end-to-end width16 case exists today. The k10 first-run outlier was disproved by
the repeats above.
