# task142 — v1 fallback local reuse and v1→v2 migration (final)

Date: 2026-12-25. Source: `584b24b70` (docs commit follows).

## Fixes

- Restored LMCache prefixes were imported as default `Continuation` and their private carried
  points were dropped by `prepare_source()` (owner==0), so the 302-token prefix never entered the
  local owner/index and the next request refetched v1 whole state.
  - `adopt_checkpoint_source` accepts an explicit `CheckpointRole`; external restored prefixes
    are imported as `LongAnchor` (carried across adoption).
  - `prepare_source()` merges `source.private_points` for owner==0 restored candidates.
- v1→v2 migration: after a successful v1 fallback restore with a usable suffix
  (`valid_tokens < prompt`), asynchronously publish the restored state image+sidecar+KV under the
  v2 salts/shards via the v2 primary bridge. Full-prompt records are never migrated/published.
  Migration is best-effort, skipped under `NINFER_LMCACHE_ASYNC_WRITE=0` or >64MiB KV.
- Lazy prefetch: submit no longer unconditionally starts an external fetch; the first admission
  candidates() starts it on the prefetch worker only if no local checkpoint is usable. Local
  prefix hits no longer launch a background 299MB v1 fetch. Pending recheck (20ms) remains.
- Graph recovery from task141 stays: repivot before/after recapture; graphs recaptured after
  each startup StateImage grow; no permanent eager fallback.

## Measured live (default-on, q4native 262k/C4, graph ON, LMCache auto)

Same 309-token prompt (old v1 entry) three sequential requests:
- req1: v1 fallback 299,570,184 B in 5.04s; `migrate v1->v2: 309 prompt token(s), valid302 -> async publish`;
  TTFT 5.4s, total5.5s.
- req2: local checkpoint hit 302/309 (97.7%); TTFT **120 ms**, total189 ms; no external fetch.
- req3: local hit; TTFT **96.3 ms**, total164 ms.
- `[lmcache] publish skipped: record covers 310 of 309` still logs full-prompt finish records
  (expected policy; usable 302 capture preserved).
- Graph recaptured after all three startup grows (ordinary=0, speculative=6); WDDM inactive,
  free≈1462MiB; health ok.

Live final: console 87508, engine 87476. Release refreshed with binaries from 584b24b70.

Residual: the very first hit of an old v1 prompt still pays the 299MB whole-state fallback
(~5s) once; later hits use local retention (and v2 migration if the v2 writer store succeeds).
C4 cold burst peak variance (3 vs4) remains a prefetch-startup fill effect; warm 4/4 cache hits
observed. Cross-round hash drift remains the known old-path behavior.
