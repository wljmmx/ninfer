# task135 — DFlash2 long-context draft default (`k12`) and decode-curve semantics

Date: 2026-12-25. No source/binary change; launch configuration and explanation only.

## What was actually running

The live q4native 262k/C4 launcher (`task119_launch.py`) passed an explicit
`--draft-tokens 4`. The console's tuned default (`cap_console_draft_tokens`,
`_Q4NATIVE_DFLASH2_LONG_DRAFT_DEFAULT=12`) deliberately **does not override an explicit
`--draft-tokens`** — it only fills the flag when absent. Therefore the live command showed
`--draft-tokens 4` / `draft_tokens 4 [argv]`, even though the tuned long-context default is **k12**
(task50: at 262k, C4 mean 67.2 tok/s and C1 69.1 with k12; k6 decode was only ~30–40).
The launch script was changed to omit the explicit flag; a new launch produced
`--draft-tokens 12` and the log confirms `draft_tokens 12 [argv:30]`.

Controlled bench (q4native, graph/recipe defaults, k4 vs k12; warmup1 reps2):
- C1 decode **132.6 vs 145.5 tok/s** (k4→k12, +9.7%); bench prefill 1987→1667 tok/s and total
  2.663→3.049 s (short 4K prompt, prefill-vs-decode trade; k12 is the long-context default).
- C4 decode **79.6 vs 124.3 tok/s** (+56%); total 9.420→9.284 s; prefill 669→724 tok/s.

## Decode-curve semantics (not a plotting bug)

The console curve is the engine's **service-interval wall average**:
`Δcommitted_decode_tokens / Δwall` from the 1 Hz `/monitor/snapshot` counters, including idle,
prefill wait and other requests (this is task-62's documented basis). It is not a per-request
decode rate. After the k12 restart, a 128-output-token short chat completed in **0.83 s**
(~150+ active tok/s) but the 5 s wall-average curve showed only ~25 tok/s after the burst because
the following samples were idle; the 1 s peak was 101 tok/s. Under sustained load (or the earlier
K12 run) the curve is higher; comparing a bursty wall average to a request's active decode speed
is apples-to-oranges. The model page's "最近完成请求" active-work line and hover definitions are the
places to read per-request decode.

The chart geometry itself was fixed in task134: one performance SVG has two **independent** Y
axes (left decode tok/s, right prefill tok/s), so a 100 vs 2000 scale difference cannot flatten
the decode line.

## Live state

k12 launch, console PID 73592 / engine PID 74888: draft_tokens 12, Loop loaded=true bypass=true
max_passes=2, Finish graph captured (+620.0 MiB / allowance 640), WDDM active=false/shrinks=0,
health ok. No code or binary rebuild was needed for this correction.
