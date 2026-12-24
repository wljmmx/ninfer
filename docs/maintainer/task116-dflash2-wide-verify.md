# task116 — width<=8 target verify is decode_step_-misclassified and uses the slow fixed host-alias path

Date: 2026-12-24. Fix commit `3e98e1641` on `qsa-host-tier-batch-pager`.
Source changed: `src/models/common/text_arch/execution/expert_stream.cpp` only.
Evidence: `.temp/task116/` (bench JSON/meta/env/out + phase CSV per arm, task54 exact JSON under `.temp/task54/t116_*`, gate JSON under `.temp/release_final/t116_variant_gates.json`).

## Root cause

`kSplitSetUpdateTokens = 8` and `decode_step_ = tokens <= 8` classify every target
verify rectangle of width 2..8 (DFlash2 k1..k7, width = k+1) as a token-decode step.
For a verification pass that kept:

- `tier_alias`/`placement_mode` on the permanent static host-leg partition (pool core fixed to the
  profile prefix, everything else addressed through the mapped host alias),
- `seat_window` off (no route-union re-seat/upload of this rectangle),
- `prefill_fast_set` / device-only / async host fill off.

At width 2..8 the verify route union spills outside that fixed core; the overflow is read through
the PCIe host alias. Target verify latency rose linearly with width while the draft block stayed
~1.2 ms:

| k | width | old verify ms | new verify ms |
|---:|---:|---:|---:|
| 1 | 2 | 54.4 | 24.1 |
| 2 | 3 | 75.2 | 26.5 |
| 3 | 4 | 94.4 | 27.8 |
| 4 | 5 | 115.2 | 31.5 |
| 5 | 6 | 136.9 | 32.3 |
| 6 | 7 | 165.1 | 36.3 |
| 7 | 8 | 168.7 | 36.8 |

Width 9/10 (k8/k9) was already `decode_step_ == false` and took the seat-window route-union
upload path: 35-39 ms verify. `NINFER_ENSURE_SPLIT=1` at k7 gave only 0.085 ms/layer of host
ensure work, so the cost is the GPU host-alias compute path, not ensure bookkeeping.
`NINFER_SKIP_PLACEMENT=1` at k7 cut verify 168->82 ms and decode 34.7->68.5 tok/s, confirming
the alias path is the dominant component; the remaining gap was the static-branch selection.

## Fix

In `ExpertStream::ensure_split`, add a local `verification_wide = verification_pass() && tokens > 1`
and `wide_step = tokens > kSplitSetUpdateTokens || verification_wide`. Set `decode_step_` false for
multi-column verify rectangles and route the width-conditioned choices (`seat_window`,
`prefill_alias`, `device_only_step`, `prefill_fast_set`, static-decode set selection, ring
snapshot, fill/ahead predicates, prediction bookkeeping) through `wide_step`/`decode_step_` instead
of raw `tokens<=8` / `tokens>8`. Same change is applied to `prefill_segment_masks` for consistency.

No padding of the verify rectangle to width 9; no change to `kSplitSetUpdateTokens`, default
speculation mode, k8/k9 dispatch, or the pack rows. Ordinary one-token decode and non-verify
prefill keep their original thresholds.

## Exactness / acceptance gates

Old = final7 binary `ninfer-serve_final7.exe`; new = rebuilt `ninfer-serve.exe`. Task54 natural
prompt fixture (13,500 chars, C1, eager, default pack, 256 new). Every old/new pair has identical
hash and accepted/total:

| arm | hash | accepted/total |
|---|---|---:|
| DFlash2 k1 | ae13e3e8064f8a71 | 103/151 |
| DFlash2 k2 | 2b67e3d032c98ec9 | 146/217 |
| DFlash2 k3 | 2c517c121b315c20 | 142/339 |
| DFlash2 k4 | 96475b5d9c09b7ef | 142/451 |
| DFlash2 k5 | e20003ade6e4253b | 68/225 |
| DFlash2 k6 | acf2262d4b574bc3 | 74/258 |
| DFlash2 k7 | e20003ade6e4253b | 68/315 |
| DFlash2 k8 | 70340f134adffd50 | 156/788 |
| DFlash2 k9 | f5faa49c762e0a95 | 138/1037 |
| MTP k1 | 0e0d5d1feef990f0 | 125/130 |
| MTP k3 | 64c3ffa335f705ec | 148/319 |

Long natural server (384,000 chars -> 114,698 prompt tokens, C1, eager, 256 new):
- DFlash2 k7: hash `2d1e98c9444d021f`, accepted 163/634 (same as task115); decode
  31.1 -> 88.9 tok/s, verify 113.1 -> 28.8 ms.
- DFlash2 k9: hash `14b278465c79c122`, accepted 155/845 (same as task115); decode
  79.3 tok/s (old 76.2), verify 28.8 ms (unchanged). k8/k9 remain intact.

24-id and PPL gates (`variant_gates.py`, all three variants): byte-identical to
`.temp/release_final/final7_variant_gates.json`; q4native/precision/e2 `rc=0`.

## Curves after fix (ninfer_bench, near tier, C1, 64 gen, 1 rep)

Decode output tok/s:

| k | 4k | 8k | 32k | 80k | 112k | 160k |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 70.0 | 71.7 | 73.2 | 69.4 | 79.0 | 68.1 |
| 2 | 91.2 | 82.9 | 95.3 | 81.1 | 89.2 | 89.4 |
| 3 | 114.4 | 84.8 | 118.7 | 90.0 | 112.0 | 90.0 |
| 4 | 116.9 | 73.6 | 110.3 | 95.9 | 109.1 | 91.0 |
| 5 | 128.7 | 77.6 | 126.0 | 96.2 | 101.4 | 82.7 |
| 6 | 141.4 | 72.5 | 146.9 | 93.6 | 102.7 | 86.7 |
| 7 | 123.5 | 71.6 | 135.3 | 92.8 | 95.1 | 82.9 |

Accepted tokens/round (mean):

| k | 4k | 8k | 32k | 80k | 112k | 160k |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.97 | 1.91 | 1.97 | 1.88 | 2.00 | 1.88 |
| 2 | 2.74 | 2.37 | 2.78 | 2.46 | 2.74 | 2.67 |
| 3 | 3.71 | 2.67 | 3.76 | 3.05 | 3.56 | 2.91 |
| 4 | 4.27 | 2.74 | 4.27 | 3.71 | 3.94 | 3.32 |
| 5 | 4.92 | 2.78 | 4.92 | 3.94 | 3.76 | 3.15 |
| 6 | 5.82 | 2.67 | 5.82 | 4.00 | 4.27 | 3.50 |
| 7 | 5.82 | 2.78 | 5.82 | 4.20 | 3.94 | 3.50 |

No-spec 4k control: 38.4 tok/s (final7 baseline 39.1). DFlash2 k9 4k control: 151.6
tok/s (baseline 147.7). k8 4k: 140.9 tok/s (baseline 144.4). C4 DFlash2 k7 4k: 99.1
tok/s (near4; no regression). Selected MTP 4k controls: k1 72.5, k3 91.2, k6 68.5,
k7 64.5 tok/s.

Old-vs-new speedups where task114 baseline exists: k1 1.87-2.01x, k3 2.40-2.99x,
k6 2.68-3.74x, k7 2.67-3.55x across 4k/8k/32k/80k; k7 112k/160k 26.9/25.6 ->
95.1/82.9 tok/s (3.5x/3.2x). k2/k4/k5 were previously unmeasured; their new curves
are above in the table.

## Caveats

- Single repetition per benchmark arm; host thermal/clock variation remains. Old k1 on the
  13.5k natural server prompt was ~76-80 tok/s vs ~65-70 new (bench k1 improved 35->70);
  long-context and all bench curves are strongly improved. Release gates are exact.
- Full C4 multi-context matrix was not rerun; one C4 k7 4k control was (99.1 tok/s).
- No default was changed; no lead approval requested for default change.
