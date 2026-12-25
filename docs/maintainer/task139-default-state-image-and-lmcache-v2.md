# task139 — default-on StateImage elasticity + LMCache v2 + async prefetch (final wrap-up)

Date: 2026-12-25. Source: through `89046b5ef` (docs commit follows). Follows task138.

## User's closing requirements

- Remove `NINFER_STATE_IMAGE_SLOT_MAJOR` opt-in/env control: automatic StateImage elasticity must be
  the default for supported models (not a fixed state1 fallback).
- LMCache v2 must be default too; keep LMCache restore, prefix reuse and TTFT features.
- Remove the burst1 queue_wait/admission-prefill serialization (async prefetch).
- Do not hardcode C=4; capacity/target/max running follow startup `--max-concurrency` C.
- Per-lane wording resolved: a checkpoint state image is lane-agnostic; do **not** replicate C
  copies. v2 shards stay per state-pass; the optional destination slot hint is plumbed for
  binding but shard bytes do not depend on a lane.
- v2 mode must still read old v1 whole-object entries.
- Finish final old-equivalent/bounded, 24id/PPL, tail shrink and C=2/C=4 gates.

## Default-on changes

- `startup.cpp`: QSA tail state slots are always reserved for
  `max(state_image_slots, max_concurrency) × loop_passes`; no env branch.
- `ProgramImpl`: unconditionally builds the descriptor + `StateImageVmmBlockArena` + single
  slot-major `StateImageDevicePool`; `replay_fold`/`dflash` bind only to this final pool.
- `persistent_layout`: legacy layer-major state-image Device block is no longer allocated;
  `StateImageHostLayout` metadata is preserved; `state_image_vmm_bytes` is included in device
  reservation; removes ~143 MiB duplicate state allocation on the Qwen4 geometry.
- `generation_service`: LMCache v2 is always on; v1 whole-object entries remain readable through
  a second v1 Bridge with C connections. v2 uses a model-name alias to avoid LMCache's one
  layout descriptor per model name; old opt-in v2 entries under the old alias can miss, but old
  v1 entries are read via fallback.
- v2 shard payload is per-pass; optional `destination_slot` hint is accepted/validated (0..C-1)
  and threaded through the fetch interface, without creating C replicas. C is taken from
  `CacheGeometry.max_concurrency` (obstacle/header parts/connections all parameterized).
- LMCache pools: default C×C connections, per-request header lease reservation so two requests
  cannot starve each other; header parts capped by `connections/C`; C=2 → 2 parts with4 conns.
- Full-prompt checkpoint records no longer overwrite a usable shorter suffix capture
  (`lmcache_publishable_prefix`: `valid_tokens < prompt_tokens` required for byte records).
- Async prefetch: new bounded `checkpoint_prefetch` cache in ResourceManager; capacity and worker
  count = C; request submission starts external fetch before pending is visible; key includes
  tokens + loop_key + optional destination slot; single-flight dedupe; ready/failed LRU;
  admission consumes ready tickets instead of calling LMCache synchronously. Streamed fill
  remains at import on the worker (documented residual). Local-hit claims are dropped.
- Tuned console preset: applies to C2..C4, labels `q4native-262k-c{C}`; C4 near tier EC lowered
  from 14900→14500 MiB to leave headroom for 4 dynamic state slots + async prefetch; C2 stays
  14900. WDDM staging reserve = high + (pending + C)×shard staging + 64 MiB.

## Final gates (default path, no opt-in env; fresh prompts)

### C=4, 4×2k distinct, LMCache attached, prefix reuse enabled

- burst0 cold TTFT: 5.24 / 7.44 / 6.34 / 3.09 s; peak running **3** (cold prefetch startup
  fill; the 4th request had not been admitted before a first request finished).
- burst1 warm TTFT: 1.05 / 1.05 / 0.21 / 1.05 s; **4/4 cache hits**, peak running **4**.
- WDDM enter/shrink: **none**; no 299MB v1 fallback, no retry, no publish skip, no illegal/FATAL.
- The earlier C4 with EC14900 triggered WDDM at free 685.9–695.8; EC14500 removes it.

### C=2, 2×2k distinct

- burst0 TTFT: 3.04 / 4.05 s; burst1: 0.36 / 0.19 s (cache hits); peak running **2** both
  rounds; LMCache attached. This verifies capacity follows C rather than a hardcoded 4.

### Correctness / resize

- 24id rc=0: `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286
  2414 3376 48 16451 19 12 18`.
- PPL rc=0: `overall 1441 0.161607 1.175399` (baseline match).
- tail shrink via HTTP (C=4): base 4→1→2 all 200; no illegal/errors; default path supports
  dynamic tail shrink. (No request-level hash in the resize-only gate.)

## Known residual

- Cold burst0 C4 peak was 3, not 4, because one request's prefetch had not completed before a
  first request finished; warm burst1 reaches 4/4. No further change was made to delay
  admission for all C prefetches.
- Cross-round token hash drift remains; this was already present in the old path even on strict
  serial rounds (`aef89122…` vs `3b8612b4…`), and the old implementation is no longer selectable
  after default-on, so a final same-binary old-vs-new comparison is unavailable. Same-sequence
  old/opt-in comparisons before default-on matched; 24id/PPL match baseline.
- Streamed fill remains synchronous on the worker at import; header/whole-fetch is async.
  Prefetch is count-bounded (C) not byte-bounded.
- v2 remains per-pass; destination hint does not select lane-specific shard data because the
  checkpoint image is lane-agnostic. Old v1 reads are supported via fallback; old opt-in v2
  entries under the former alias may miss.
- C2/C4 tuned preset does not cover C>4 (left to controller), as a measured-scene limit, not an
  env/feature gate.
