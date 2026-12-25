# task137 — LMCache restore / prefix reuse restored while state-image elasticity is designed

Date: 2026-12-25. Source code HEAD: `d9d710d9c` (docs commit follows).

## Why this revert is required

Task136 temporarily set `NINFER_LMCACHE_RESTORE=0` for multi-image tuned scenes to avoid the
whole-state fetch stalling concurrent lanes. That is **not an acceptable product trade**: LMCache
state restore, local/external prefix reuse and TTFT are existing capabilities. The console tuned
preset has been reverted to the pre-task136 single-image geometry with LMCache auto restore
enabled; the temporary `LMCACHE_RESTORE=0` block and state-slot=2 change were removed.

## Restored live capabilities (verified)

- `/control/state.recipe.lmcache`: `mode=attached`, `policy=auto`; engine log shows
  `[lmcache] attached ... chunk 128 token(s)`, `[lmcache] store(async) 71.4 MiB ...`.
- Prefix reuse probe (309-token prompt, three sequential requests):
  - cold: `cached_tokens=0`, **TTFT 565 ms**, total 669 ms;
  - repeat: `cached_tokens=302` (97.7%), **TTFT 114 ms**, total 247 ms;
  - repeat: cache 302 (97.7%), **TTFT 90.9 ms**, total 169 ms.
- LOOP auto-loaded (`loaded=true`, bypass T1, max_passes=2), k12, Finish graph captured
  +636.6 MiB / allowance 640, WDDM inactive (free ~1097 MiB), health ok.
- Current live PIDs: console 3492 / engine 3188 (log `final7-live-engine7.log`).

## State-image elasticity (task39, in progress)

The remaining concurrency issue is architectural, not a reason to disable LMCache. StateImage
count must be controller-owned at runtime: reserve address space for C images at startup, commit
additional physical images by taking bytes from expert/QSA pools when queue/admission pressure is
high, and return tail-free images to those pools when concurrency is low. The task39 design must
include **concurrent-safe LMCache state restore and prefix reuse as an acceptance gate** (LMCache
must stay enabled and TTFT/prefix reuse must not regress during state-image growth), rather than
solving state-image concurrency by disabling LMCache. The fixed state-slot=1/2 settings are
explicitly temporary until that controller path lands.

The prefill-hold bounded-window fix from task136 (`engine_core.h`) remains in source; it is a
scheduler safety fix independent of the LMCache restore decision.
