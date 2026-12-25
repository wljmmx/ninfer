# task133 — controller-owned base capabilities and final7 release gate

Date: 2026-12-25. Source HEAD at gate: **a8624ce79** (plus docs commit). This is an in-place
update of `R:\infer-a3b-release-20261224-final7`.

## Principle (user correction)

No environment-variable recipe is the feature switch. These are base capabilities: the engine and
controller decide from model/backend capability, measured memory pressure, demand and mode. The
old env names remain only as explicit experiment **opt-outs** (`=0`); console/recipe do not inject
them. Applies to every model with the required backend/static-placement capability, not only
tuned q4native.

## Controller dynamic memory (default on)

- Real construction VMM ceiling is attached to `expert_pool_mb` (tuned case 14800→15999 MiB, not the
  stale 19456); WDDM pressure is an input to `SlowPoolDial`. Auto 60 s / Performance 30 s growth,
  Stable never grows; pressure blocks/cancels grow and the governor owns downward movement.
- Static-seat shrink/grow/replan is **default on** for every static-host-seat model. `expert_cache->
  wait_for_progress(nullptr)` releases landed per-slab host lease tokens before the idle check;
  in-flight leases still refuse, then retry via `ExpertPoolLeaseBusy` (20×25 ms re-park) and the
  dial verdict epoch is extended. `NINFER_WDDM_STATIC_REPLAN=0` is the only opt-out.
- First static replan disables decode-graph recapture and continues eager (documented fallback).
- Prefill host-alias evidence is fed from the split path; when alias excess is positive, mode is
  Auto/Performance, no pressure, free is above the governor high mark, the controller first parks
  QSA stream-slot reduction, reads the **actual** freed slot bytes on ack, then allows the existing
  +512 MiB pool step. No hard-coded EC/QSA value.
- q4native split path feeds decode tps and calls the 32-layer slow window; before this, every pool
  window was blocked at tps=0.
- QSA runtime resize is real: `KvStreamHostTier::resize_window` (new pinned mapped window, keep
  `[0,keep)` slots, unconditional flush of evicted blocks, rollback on failure) +
  `QsaStreamRuntime::resize_capacity` (prealloc new device states, swap once) + Engine idle
  executor; WDDM pressure and mode changes park targets. Forced-pressure test moved
  slots 49152→32768 and window 131072→65536, freed 348 MiB free, rebuilt peak free 1898 vs 2570
  baseline, and reproduced baseline token sha256/acceptance exactly.
- QSA host-tier window is no longer pinned by recipe/console to 524288; `qsa_host_tier_policy(mode)`
  owns the cap (Auto/Stable 131072, large geometry 32768, Performance 131072).
- Gated GPU evidence: shrink 14800→13776, release then grow 13776→14288 with lease retry 1/20,
  2/20, token hash all equal, det PASS; graph-captured shrink now succeeds after the lease fix
  (deferred=0, in-flight rejections=0, 180 request_done hashes stable); 24-id/PPL unchanged.

## Graph capabilities (default on, no env list)

- DFlash2 Finish graph, six placement/doorbell/pool services, node fuse, batch1-only capture and
  MTP merged Round graph are engine defaults for every supported backend; explicit `=0` opts out.
- `pool_admit_kernel` now evicts the lowest non-routed expert id, matching eager
  `ExpertCache::set_resident`; previously it evicted the highest id from the sorted set, causing
  120/120 bank seat-map divergence and host_routes 9329 vs eager ~8.7k. admit-low returns
  host_routes to 8832, C1 prefill +2.9%, total −2.7%, acceptance identical.
- Natural serve with **no graph env**: q4native C1 wall 1.938 vs eager 2.111 s (−8.2%); C4 7.081 vs
  7.796 s (−9.2%); token hashes/acceptance/serial-control all equal. Task26 tuned gate: C1 wall
  1.838 vs 2.003 s; C4 6.763 vs 7.498 s.
- MTP Round graph is captured with no env; C1/C4 token hashes exact.
- Honest residual: C4 warmed bench is not a win: universal defaults C4 auto 9.616 vs eager
  9.257/9.342 s (+3–4%); earlier tuned-only batch1 C4 was parity (+0.7%). C1 bench wins
  (2.644 vs 2.703 s; task26 2.524 vs 2.787). Precision (`qwen4_35b_a3b`) still does not capture a
  Finish graph: it lacks structural host-leg/static-placement/full-pin/profile prerequisites; this
  is a capability gap, not an env/model-name gate. Precision 24-id/PPL outputs unchanged.
- Capture measured C1 546–553 MiB, C4 497–507 MiB (allowance 640); no WDDM governor entry in the
  final natural runs. `HOST_LEG_GRAPH` was NOT globally defaulted (reverted as out-of-scope).

## Prefill findings (task16)

Host fill/SSD is not the first-chunk cost: upload-src ssd=0 MB, host fill ~30 ms; first-chunk
FFN is GPU side with host_routes 8712/32768 (26.6%) vs ~10% steady → PCIe host-alias reads.
16K control: first chunk 2510 ms, steady ~1.0 s. EC17000+QSA32768 diagnostic gave +31.5% prefill
but triggered WDDM and is not a fixed recipe; controller now decides the QSA↔pool trade.
Union prewarm and wide merged route-pipeline were rejected (no gain / negative); skip-host-fill
was negative for q4native and not adopted.

## Failed graph experiments (not in source)

shared-expert early scheduling (regressed), coarse repivot prefill restore (−0.500 s prefill,
total +19.3%), existing `restore_seat_state` snapshot rollback (acceptance changed), and
host-route-based state guesses. All reverted; only the lowest-id admission kernel and generic
capability defaults were kept.

## Release gate (this build)

- Final build rc0 for ninfer, ninfer-serve, ninfer-perplexity, ninfer_bench and five unit tests.
- Tests: `controller recipe: ok`; `controller split pool: all checks passed`; `layer capture
  defaults: ok`; `QSA stream host tier: PASS`; `QSA stream runtime resize: PASS`.
- Clean-env 24-id/PPL all rc0: q4native ids `760 1156 682 8194 … 33`, PPL overall 1441
  0.161607/1.175399; precision ids `760 1156 369 30506 … 33`, PPL 0.163670/1.177825; e2 ids
  `760 1156 369 30506 … 33`, PPL 0.161579/1.175366.
- Final live restored from the release dir with console tuned preset; see manifest.liveLaunch for
  PIDs, capture and health evidence. Default graph now auto-captures with no env; the live log is
  inspected for `spec-finish`/`graph speculative family captured`, pack-graph rows and health.

Residual risks recorded for the operator: C4 warmed bench +3–4%; precision lacks host-leg/static
placement prerequisites for Finish graph; first static-seat pool shrink/replan sets decode eager;
QSA runtime window rebuild has old+new pinned peak (~0.67 GiB briefly); QSA pressure policy halves
window and may lower slots to the recipe floor (C4 49152→32768); `NINFER_WDDM_STATIC_REPLAN=0`
and graph `=0` are only opt-out experiment switches, never required defaults.
