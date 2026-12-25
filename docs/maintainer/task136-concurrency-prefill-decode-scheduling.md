# task136 — real concurrent prefill/decode on the 262k/C4 console scene

Date: 2026-12-25. Source code HEAD: `e952bb8b5` (docs commit follows).

## Reported failure

With several chat sessions sending at once, the console showed one active request, all others
waiting in prefill/queue, long TTFT and some sessions failing client-side. `/control/state`
reported four lanes, but the engine actually admitted only one.

## Root causes found by reproducing on the live model

1. **Only one physical StateImage was allocated.** The console tuned preset reduces
   `NINFER_STATE_IMAGE_DEVICE_SLOTS` to `1` for 262k/C4 in both the healthy-near and low-memory
   branches (`lmcache_console.py`), and the q4native family default also sets one image for that
   geometry. With one image the store returns `state_slots=1` and reports
   `[admit] capacity short: state_slots=1 ... held state 1/1`; admission of a second lane fails
   even though `max_concurrency=4` and controller `active_concurrency=4`. Prefill is therefore
   strictly one lane at a time and all other sessions wait.
2. **Increasing state slots exposed two further stalls:**
   - `prefill_hold_active` held single-lane prefill for as long as anything was pending, without
     bounding to the merge window. If the next lane could not bind (context transaction busy /
     state capacity full), the bound lane sat with `rem7` unchanged and the admission counters
     showed `tx_busy` — a 50 s "boundary" wait (`phases boundary 1m18s` observed).
   - LMCache state restore on a multi-image scene fetches the whole state images repeatedly
     (observed 149 MB per fetch x many; 2+ s each, 299 MB at 4 images). With LMCache restore on,
     a four-request 2k burst took **50–98 s** with only one lane progressing, even with two/three
     state slots. This is the second form of "stuck in prefill/decode with no output".
3. In the pure one-image configuration, requests did complete, but they were serial: e.g. four
   distinct 1.5–2k prompts took 5.7 s with `running=1 waiting=3` throughout, TTFT 1.0/2.2/3.6/4.9 s.

## Changes committed

- `engine_core.h`: the prefill hold is a **finite merge window** (`kMergeWindowPasses`) instead of
  open-ended while pending; after the window a single-lane prefill turn is allowed. This removed
  the 50 s `tx_busy`/rem7 solver spin when a second lane could not bind.
- `lmcache_console.py`: near-memory tuned tuned preset now uses **2 physical state images**
  (one was the serialization bug). The healthy 4-image and low-memory 1-image cases keep their
  existing geometry. When the preset has >1 image, LMCache state restore is set to `0`:
  multi-image LMCache restore is not concurrency-safe (whole-state fetch serialises and stalls
  the burst). Local prefix/checkpoint reuse and the controller still run; single-image scenes
  keep their previous auto restore behaviour.
- `test_console_env.py` updated for state slots 2 and the LMCache restore opt-out.

## Measured result (same live model, 262k/C4, DFlash2 k12, LOOP auto-loaded T2/bypass)

- 1 image (old): four distinct ~1.5–2k-token prompts, one at a time, **5.7 s**, `max_running=1`.
- 2 images + LMCache restore off: the same four-prompt burst **4.63 s**, samples show
  `running=2 / prefilling=1 / waiting=2` then `running=2` at the end; per-request TTFT
  0.86 / 2.1 / 3.3 / 4.4 s, all HTTP 200.
- 3 images + restore off: no WDDM, graph capture 625 MiB/allow 640, but measured max_running
  still 2; not selected. 4 images + LOOP + graph enters WDDM shrink at startup (free 486 MiB);
  not selected.
- Final deployed geometry: state images **2**, tuned EC14900/QSA slots49152, k12, LOOP
  auto-loaded bypass/T2 max2, Finish graph captured **605.1 MiB / allowance 640**, no WDDM
  enter/shrink, free ~960 MiB, `LMCache=local/off(restore=0)`, health ok.

## Remaining scope (honest)

- This makes **two lanes** genuinely concurrent/overlapped instead of one, without WDDM pressure.
  `max_concurrency` is still 4 as a configuration cap; a fourth simultaneous long prompt queues
  behind the two physical state slots. Four physical images would allow four, but on this 24 GB
  262k scene with LOOP T2 + Finish graph it triggers WDDM shrink (free 486 < 700) and is not
  safe as a default.
- LMCache state **restore** is disabled on multi-image tuned runs until the restore path can fetch
  state per lane without serializing the engine queue; the LMCache service remains available and
  local prefix checkpoints still apply. Re-enabling LMCache restore for concurrency is the next
  cache/scheduler fix.
- Prefill merge itself is on (controller); on these bursts it does not form a 4-row rectangle,
  so the observed parallelism is two-lane overlap, not four-way prefill merge. Further work
  should price merge with only two state slots and the bounded hold window.
