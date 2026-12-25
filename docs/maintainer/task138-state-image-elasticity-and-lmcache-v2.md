# task138 — controller-owned StateImage elasticity and LMCache v2 state shards

Date: 2026-12-25. Source: commits `d32cb5d5d` through `754dc5db3` (docs commit follows).
This is the wrap-up report; the design/measurement history is in
`.temp/task132/controller-pool/TASK39-STATE-ELASTIC-DESIGN.md` (§§1–36).

## What was requested

The user rejected a model-specific per-layer VMM shortcut: StateImage count must be a generic
controller-managed capability for every model family, growing with concurrency/queue pressure by
taking bytes from weight/expert or KV/QSA pools (up to the startup max C), returning tail slots
when concurrency is low. LMCache restore, prefix reuse and TTFT optimizations must stay enabled.

## Implemented (generic, no Qwen4 geometry constants)

### StateImage slot-major layout and arena

- `state_image_slot_layout.h`: model-independent `StateImageSlotLayoutSpec/Layout` over
  `GdnConv`, `GdnRecurrent`, `QsaState`, `ContinuationHidden`, `DFlashLocalK/V`, `QsaTailKeys`,
  `QsaTailFirstRope`, `Other`; aligned component offsets, padded slot size, descriptor-aware
  `StateImageVmmBlockPlan`, sparse `StateImageVmmBlockArena` (reserve max, map/unmap tail),
  `StateImageSlotBlockView` / `StateImageSlotPool` explicit stride and per-slot component views.
  Non-aligned and dense/no-GDN models are covered by descriptor padding, not a fixed fallback.
- VMM granularity is queried from the CUDA driver (`vmm_allocation_granularity`), not hardcoded.
- `LinearAttentionStatePool` slot-major binding; explicit conv/recurrent slot stride through
  GDN recurrent/conv, all fused q4/q5/q8/fp8/nvfp4 conv backends, replay-fold, and explicit
  hidden-scatter destination stride. DFlash local cyclic K/V slot-major with explicit stride in
  all its consumers. Opt-in QSA tail slot reservation to max base × passes.
- `StateImageDevicePool` slot-major construction; `StateImageStore` dynamic tail free slots
  (`max_device_capacity`, grow/shrink only free tail slots; active/pin/transfer untouched).
- `ProgramImpl::resize_state_image_slots` / `EngineCore` idle executor (resize mutex + execution
  try-lock + quiescent admission-pre window; release decode graphs/captures, resize, recapture).
  Operator test route `POST /control/state-image-slots {"base_slots":N}`.
- Controller policy: `StateImageDemand`, `state_image_slot_target`, reservation/headroom,
  admission-pre demand, `plan_state_image_elastic` (free bytes → QSA → expert trade).
  WDDM safety reserve = high (1000 MiB default) + pending × shard staging bytes.
- `try_resize_state_images_before_admission` in the worker's quiescent admission-pre window
  (pending allowed, no resident/context transaction): collect actual pending lanes → planner →
  synchronize → release decode graphs/captures → QSA/expert resize as needed → grow state
  images → recapture → normal admission. Stable never grows; pressure never grows.

### LMCache (opt-in `NINFER_STATE_IMAGE_SLOT_MAJOR=1`; default v1 untouched)

- v2 state shard payload and group layout: `{slot_index, slot_bytes, sidecar_slice_bytes,
  qsa_tail_offset/bytes, valid_tokens}`, fixed shard shape, per-slot salt `:v2sN:2`, old v1
  `l7b1/q54s` decoder retained.
- `generation_service` opt-in registers v2 shape, stores per-pass shards, restores only target
  pass shards via independent leases (parallel with `std::async`); default v1 whole object path
  byte-for-byte unchanged.
- KV-only streamed fill: removes the duplicate full 142MB state fetch during `restore_into`.
- Correct `Connection::has` hit parsing (`wait_prefetch_status`, partial-hit rejection), retry
  only for `prepare_retrieve missed` (5 attempts, per-request lease, no global lock).
- finish checkpoint handling: skip a finish-record publish that would overwrite a usable capture
  checkpoint; use detached local QSA stream fallback if capture publish never occurred.
- 2-way parallel v2 header fetch (env `NINFER_LMCACHE_V2_HEADER_PARTS`, default 2).

## Measured (q4native abliterated DFlash2, 262k/C4, opt-in slot-major unless noted)

- Auto grow: base1→4 / active8; QSA release 150,994,944 B twice; WDDM not triggered after
  staging reserve; no 503/illegal/CUDA/OOM/FATAL.
- 4×2k distinct burst + LMCache auto restore enabled + prefix reuse:
  - state fetch reduced 299,570,184 B whole object → 142,005,296 B single-pass shard;
  - TTFT: burst0 6.63/3.32/6.63/6.63 s; burst1 5.33/8.46/8.46/8.46 s;
  - peak `ninfer_requests_running` = 4 both bursts;
  - no retries, no publish-skipped, no WDDM enter/shrink in the final run;
  - burst1 slow request: queue_wait 6.72 s, engine boundary 1.36 s, state h2d 0.0032 s
    (LMCache shard restore largely overlapped queue wait). Remaining latency is worker
    admission/prefill serialization, not the old whole-state fetch.
- Numerical gates before the final LMCache optimizations: non-DFlash Qwen3.8 27B old/opt-in hash
  equal; q4native DFlash2 serial old/opt-in equal per same sequence; old path itself drifts
  across rounds (`aef89122…` vs `3b8612b4…`), so cross-round hash comparisons are not a
  slot-major regression signal. 24-id and PPL equal to baseline
  (`760 1156 … 33`; `0.161607 / 1.175399`). 24-id/PPL/tail-shrink were not rerun after the
  last LMCache fixes (tail shrink 4→1→2 and 24id/PPL passed earlier).
- Tail shrink HTTP gate: base4→1→2 all 200, active transitions 8→2→4, released 432 MiB,
  mapped 144 MiB, no illegal; no request-level hash in that gate.
- Opt-in DFlash2 old smoke: 21 tokens, hash identical (`32466b04…`), EOS identical; non-DFlash
  old/opt-in hash identical (`32466b04…`).

## Important limits / not claimed

- **Default remains the old layer-major state+1 image path.** `NINFER_STATE_IMAGE_SLOT_MAJOR=1`
  and the v2 LMCache path are opt-in. The generic controller path is not yet the default; it must
  not be presented as already enabled for every model.
- In v2 opt-in mode, legacy v1 LMCache entries cannot be read (new salt/shape); they clean-miss.
  No second v1 bridge/layout is registered. v2 shards are per *state pass* (base image + loop
  pass), not per runtime lane; per-lane destination sharding and KV-only split-part fill remain
  follow-ups.
- Second-burst TTFT is dominated by worker admission/prefill serialization (queue_wait 6.72s);
  async prefetch/parallel admission is future work. Full old-bounded same-sequence comparison and
  24-id/PPL/tail-shrink after the final LMCache fixes were not rerun in the last window.
- LMCache auto restore, prefix reuse and TTFT paths are enabled; no restore switch was disabled.

## Release

Release `R:\infer-a3b-release-20261224-final7` is refreshed with builds from this source and
docs task138. Live was restarted from the refreshed release after the last gate; manifest
`liveLaunch` records the new PID and configuration.
