# Strata 0.2.40 → 0.2.47 port summary (2026-12-31)

Strata baseline: `715c2c3b1` (v0.2.40, vendored pin). Latest verified:
`03bfd7fa6` (v0.2.47, engine/control 0.1.99), 866 commits ahead.

## Ported and enabled

- **Windows stream-wait tick (28e603d6e, already ported in 3c2fbba66).**
  `wait_decode_stream` / `wait_warm_stream` use `_mm_pause` then `yield` on Windows instead of
  `sleep_for(1ms)`. Controlled 1030/64 MTP T1 C8 262K: decode 45.5 → 52.5 tok/s.
- **67c2a95ce + e24c03943 host/WDDM memory guards (task-1).**
  - `host_arena_budget.h`: DXGI non-local shared-segment allowance + 2 GiB driver-refusal
    backoff, plus a Windows commit/WDDM ceiling for the derived default host KV budget.
  - `model_instance.cpp`: only the CUDA-pinned prefix is capped under the WDDM shared segment
    when the whole arena does not fit; the arena size is unchanged and the tail stays pageable
    host RAM. Mapped-alias/freeze whole-pin semantics are preserved (warning only on overflow).
    Explicit `NINFER_HOST_PIN_GIB`, `NINFER_HOST_FULL_PIN`, `NINFER_EXPERT_HOST_ARENA_MB`,
    `--host-context-mib` keep priority. New knobs: `NINFER_WDDM_PIN_CAP=0` disables the new cap,
    `NINFER_WDDM_SHARED_RESERVE_MIB` (default 1536 MiB).
  - Existing defaults 19000 MiB host arena, full-pin=1, ~1300 MiB WDDM headroom band stay
    unchanged.
- **Ada sm_89 MTP cost-aware window (009bb3212 SPEC_COST, task-3).**
  New `speculative/mtp_cost_window.h` implements the Strata `DraftPolicy` cost/acceptance
  buckets, context buckets, robust cold-round sampling and probe/margin rules. New env
  `NINFER_MTP_SPEC_COST=1` selects between the planned wide/low MTP frames (old two-frame
  prototype is unchanged when off); `NINFER_MTP_SPEC_COST_LOG=1` logs decisions. Default is
  now ON for MTP on Ada sm_89 with >=64 SM (RTX 4080/4090/L40S); an explicit env wins.
  Loop T>=2 keeps its existing `NINFER_MTP_ADAPTIVE_LOOP` guard (wide frame by default).
  Same 1030/64 MTP T1 C8 262K request: decode **54.2 → 76.5 tok/s**, accepted 28.6% → 41.5%.
  Two-tier draft vocab was already covered by ninfer's P1 `MtpTier0VocabPolicy`; not duplicated.
- **GDN TC chunked prepare scheduling (task-2, bit-exact local optimization).**
  Strata 2456fee3d's Ada `GDN_TC=1` / `GDN_CONVL2=2` are platform defaults for kernels ninfer
  already runs (TC chunked GDN + fused QK norm) and afc468308's Q8 HC path does not exist here.
  Instead `chunked/prepare.cu` distributes Gram-MMA over all 8 warps, keeping per-fragment
  accumulation order (bit-identical); CH=64 register use drops ~196 → 89.

## Implemented but not wired

- **b2f155e9c + d539b6847 DFlash2 Tree-16 (task-4).** New `src/ops/dflash2/dflash2_tree16.{h,cu}`
  host selector/GPU kernels (compiled, compiled-unwired) and host test; full tree verify needs
  draft tree mode, per-node KV/GDN state, tree attention visibility and depth-keyed sampling.
  Default stays OFF; see `docs/maintainer/dflash2-tree16-v0247-port.md`.

## Assessed and not applicable

- 3a0641e4f / 43a8c2095 QSA q4_lite kernels, 238ad2d52 Ampere i8 cache, c2dd6efdb/4eb9306ab
  BankedSlabs, fec7f23e7 GDN split commit, f0a7f4a8f Linux madvise, plus ncx/nemochonk/DSV41/
  glimmer/HIP/Metal/SYCL/vision/web items. See
  `docs/maintainer/strata-0-2-47-conditional-port-review.md` for evidence and priorities.

## Verification (RTX 4090 24 GB, q4native abliterated 262K/C8, MTP k7)

- Build: `ninfer`, `ninfer-serve`, `ninfer-perplexity`, `ninfer_bench` rebuilt, exit 0
  (includes new `dflash2_tree16.cu`).
- Unit: `ninfer_mtp_cost_window_test` OK; `ninfer_host_arena_budget_test` OK;
  `ninfer_gdn_replay_records_test` exit 0; `ninfer_gdn_replay_fold_test` OK.
- Default T=1 (no env overrides): graph=True, loop.loaded=true/default=1/active=1, free
  ~1376 MiB, WDDM active=false; WDDM probe measured allowance 45825 MiB so whole-block pin is
  unchanged on this 64 GiB box; decode 77.7 tok/s (1030/64 MTP).
- T=2 switch: `graphs=recaptured`, graph=True, active=2, bypass=false, free ~1262 MiB,
  WDDM active=false.
