# task-101 — Q5 linear_topk tile24 default-enable plan (CPU-only)

Status: **plan only**. The env-gated tile override is committed
(`NINFER_LINEAR_TOPK_Q5_TILE`, default off). Default plan is unchanged; no
build/GPU run in this pass. A candidate default patch is saved at
`.temp/task101/default_tile24.patch` and passes `git apply --check`.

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
