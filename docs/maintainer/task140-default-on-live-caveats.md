# task140 — default-on integration: live graph/eager and v1 fallback caveats

Date: 2026-12-25. Source: through `6022015a1` (docs commit follows). Follows task139.

## What changed since task139

- Default-on state-image/LMCache v2 gate fixes:
  - full-prompt v2 records no longer publish/overwrite usable suffix captures
    (`lmcache_publishable_prefix`); this was the cause of v2 primary misses and repeated
                299MB v1 fallback traffic;
  - v1 fallback bridge now has C connections, not 1; default LMCache connections = C*C,
    each request reserves a header lease, header parts ≤ connections/C → C=2 now reaches
    peak running 2;
  - C2..C4 tuned preset parameterized (C2 uses 14900 expert MiB); C4 near tier uses
    14500 MiB to keep WDDM headroom with four dynamic state slots + async prefetch;
  - staging reserve includes (pending+C)*shard staging +64MiB;
  - guard: no admission-pre state resize during graph-capture decisions;
  - after QSA idle resize or state-image grow, graph recapture is disabled and the engine stays
    eager (avoiding `cudaStreamCaptureUnsupported` from the invalidated host-leg pivot partition).
- Final default-on gate results are in task139:
  - C4: WDDM0, warm burst 4/4 cache hits (1.05/1.05/0.21/1.05s), peak4; cold burst peak3.
  - C2: peak2, warm 0.36/0.19s.
  - 24id/PPL baseline match; tail shrink C→1→min(2,C) HTTP 200.
- Live restarted with default-on release: console 87508, engine 54328, health ok,
  LMCache attached/auto, k12, LOOP loaded, state-image grew to base4/active8, free≈1478MiB,
  WDDM inactive.

## Live caveats observed after restart (not hidden)

1. **Decode graph eager fallback.** The default live startup runs QSA idle resize during/after
   graph capture; the host-leg pivot partition is invalidated, so the engine permanently stays
   eager after releasing the decode graphs. Short chat decode was ~21–24 tok/s vs ~65 tok/s
   before (graphs enabled). This is a safe correctness fallback, but a performance regression;
   a correct recapture of the non-host-leg families (or avoiding the startup QSA resize) is
   required to recover graph speed. Do not simply re-enable the old recapture path (it crashes
   with cudaErrorStreamCaptureUnsupported).
2. **Old v1 whole-object fallback for previously seen prompts.** Probe with a 309-token prompt
   that only exists in the old v1 LMCache cache took ~4.8s TTFT: v2 primary miss → v1 fallback
   restored the 299,570,184 B whole object in ~4.2s before the local 302-token checkpoint could
   be used. New fresh prompts exercise the v2 primary path (task139 gate); the v1 fallback is
   functional but expensive for old entries. Fast local-checkpoint priority over an in-flight
   external prefetch and/or migration of v1 entries to v2 shards is still needed.
3. The cold C4 burst peak is 3 (prefetch startup fill); warm burst is peak4. Cross-round token
   hash drift is the known old-path behavior; the old path is no longer selectable after
   default-on. 24id/PPL match baseline.

## Release state

- `R:\infer-a3b-release-20261224-final7` has default-on binaries and docs task138–140.
- Live is running (PID 54328) but with caveats 1–2 above; the manifest's liveLaunch records
  this state. These are the remaining follow-ups before claiming the default-on wrap-up is
  performance-complete.
