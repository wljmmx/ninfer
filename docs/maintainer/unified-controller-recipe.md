# Unified controller recipe + console-tuned (task146)

## Goal
One default path for q4native 262k, based on console-tuned's dynamic/safe geometry and absorbing
controller-recipe's measured profiles, extra flags and live mode control. Legacy console-tuned is
kept only as an explicit opt-in fallback.

## Gate
- `NINFER_CONTROLLER_RECIPE` unset/empty -> `gate=default`: **only q4native** auto-enables.
- explicit `1` -> old behavior for all recognized variants; explicit `0` -> off.
- Console default sends no gate env; optional select on/off; legacy checkbox forces
  `NINFER_CONSOLE_TUNED=1` + `NINFER_CONTROLLER_RECIPE=0`.
- Old localStorage forced tuned=true migrates off (schema 2).

## What the unified q4native recipe includes
- Profiles C1/2/4/8 × auto/performance/stable (as before).
- Extra flags absorbed from console-tuned: UPLOAD_ARENA_LEASE=1, MTP_RESIDENT_EXPERTS=2,
  PREFILL_KEEP_TAIL_CAPTURE per profile, HOST_LEG_GRAPH_BATCH=C, active concurrency=C,
  MOE_TOKEN_FAST/Q5_C8/DEC_Q8_SHARED for C>=2, TIER_PLE=1, DFLASH2_PACK_GRAPH=1; MTP backend
  adds MTP graph flags. NINFER_PREFILL_LANE_QUANTUM stays live-owned via control state.
- `NINFER_QSA_STREAM_SLOTS` is **not** emitted by the q4native recipe: the profile field is 0
  (auto) and QSA stream capacity is chosen by the KV/engine auto logic (see the QSA follow-up
  below): QsaStreamRuntime default `min(n_blocks,32768)` for C1/C2, family auto 8192 for C>=4
  (4096 for vision C>=8). An explicit operator env still wins.
- Auto-safe from console-tuned's NVML tiers, using cudaMemGetInfo and
  heavy = enable_vision || speculative.backend==DFlash2:
  - full threshold light 22750 / heavy 24300 MiB;
  - free >= full: profile full (e.g. C4 EC16000/state4);
  - free < full and >=22000: near => **C4 EC14800 (stable-EC), C8 EC14000, C1/C2 EC14900**,
    state1, chunk4096, ALLOW_BIG kept (state1 grows dynamically); QSA auto;
  - free <22000: low => EC14000/state1, chunk4096/ALLOW_BIG kept; QSA auto;
  - overrides NINFER_RECIPE_AUTO_SAFE, _FULL_BELOW_MIB, _HEAVY_FULL_BELOW_MIB, _NEAR_FLOOR_MIB.
- No NINFER_EXPERT_PROFILE is set by the unified recipe itself: without an operator/console
  profile env the hot-set stays dynamic (bootstrap/learning/profiled). Console-default launches
  load `q4_expert_profile.bin` (console-side `NINFER_EXPERT_PROFILE`), i.e. fixed-env and
  `dynamic=false`; an explicit page/operator `NINFER_EXPERT_PROFILE`,
  `NINFER_EXPERT_PROFILE_POLICY` or `NINFER_EXPERT_PROFILE_ADAPTIVE` still opts out of that
  default. Legacy console-tuned carries its own fixed profile too.
- `/control/state.recipe`: gate, default_enabled, enabled, unified, dynamic, plus auto_safe,
  auto_safe_tier (full|near|low), auto_safe_heavy, auto_safe_free_mib, mtp_backend when applied.
- Console unified default restores DFlash2 k12 draft default for q4native 262k only when
  `--draft-tokens` is not explicit; explicit operator/UI values still win.

## Validation (2026-12-26)
- Fresh launch with no gate env: gate=default, enabled/applied=true, unified=true,
  profile=q4native-262k-c4, auto_safe=true tier=near heavy=true free=23036.0MiB,
  initial near geometry EC14500 (then-pinned QSA49152; now auto, see follow-ups), state1/chunk4096
  (later tuned to EC14000 then C4 EC14800 after fresh launch, see below), 39 recipe env defaults, dynamic=true phase=learning
  (env_locked=false), hot_set route_samples collecting; lmcache attached/tier_ple effective on.
  This validation predates the console default fixed-profile change: console-default launches
  now send `NINFER_EXPERT_PROFILE` (fixed-env / dynamic=false); API/CLI launches without a
  profile env still start dynamic.
- q4native 24-id baseline exact; PPL `1441 0.161607 1.175399`.
- Short 737-token prompts on fresh unified default: decode 61.8-64.6 tok/s, DFlash2 accepted
  41/208, 44/204; WDDM inactive, free≈740 MiB.
- Console tests: test_console_env.py, test_console_control_state.mjs, test_console_loop.mjs
  passed (incl. gate tri-state, legacy migration, auto-safe/dynamic state, k12 default).
- Engine tests: ninfer_controller_recipe_test "controller recipe: ok"; ctest controller_recipe/
  controller_split_pool/wddm_recovery 3/3 passed.

## Earlier stable-EC tuning (2026-12-26): C4/C8 near = 14000 MiB
- Long requests on the unified default near tier (C4 EC14500/QSA49152/state1) triggered WDDM
  enter six times (recovery succeeded each time, but the repeated pressure is not acceptable).
- At this step C4/C8 near used **EC14000** (`stable-EC`), keeping state1/chunk4096/ALLOW_BIG
  unchanged. C1/C2 near EC14900 and low EC14000/state1 were unchanged. C4 is later raised to
  EC14800 by the fresh-launch section below; C8 keeps EC14000.
- Code/tests at this step: `controller_recipe_apply_auto_safe` C>=4 near = 14000; unit tests
  assert the stable-EC value and the startup record/env default (updated again for EC14800).
- This follow-up changes only the C>=4 near expert-cache budget; no live engine was restarted
  and no fresh GPU stress was run here. The task145 146k WDDM evidence was measured on the old
  EC14500 near geometry.

## QSA stream auto follow-up (2026-12-26 later)
- The user correction: QSA49152 must not be hard-coded; QSA stream should follow the KV/engine
  auto setting. The unified q4native recipe no longer emits `NINFER_QSA_STREAM_SLOTS` for any
  mode/tier (full, near, low, stable). Profile `qsa_stream_slots = 0` means "auto/unset".
- Auto source: `QsaStreamRuntime` uses `min(n_blocks,32768)` when the env is absent; the engine
  family QSA auto (`apply_qsa_streamed_profile_defaults`) sets 8192 for C>=4 (4096 for vision
  C>=8). An explicit operator `NINFER_QSA_STREAM_SLOTS` still wins through `set_env_default`.
- State-slot-major dynamic grow/trade and WDDM pressure/recovery now use the real allocated
  QSA capacity. The old recipe stable floor (32768) no longer applies because the q4native
  profile field is 0; the generic pressure target halves the observed baseline.
- At this step EC14000 near (C4/C8), C1/C2 EC14900 near, and low geometry were unchanged from
  the previous follow-up except that QSA is auto in all of them. C4 EC is raised to 14800 by
  the fresh-launch section below; C8 keeps EC14000.
- Unit tests assert q4native profiles and near/low auto-safe tiers keep `qsa_stream_slots == 0`
  and never emit `NINFER_QSA_STREAM_SLOTS` (while precision/e2 still do not emit it and q4x
  explicit auto-safe retains its own path).

## Fresh-launch tuning (2026-12-26, lead GPU measurement): C4 near = 14800 MiB
- Fresh launch with the EC14000+QSAauto layout (QSA 8192, fixed console profile, C4 unified):
  `free_after_mib=2823.0`, warm idle NVML free≈1979.8 MiB, pool 13959 MiB, QSA 8192,
  hot_set fixed/env_locked.
- The long-term target is idle free ~1.1–1.2 GiB. Raising C4 near EC by ~800 MiB to **EC14800**
  (pool≈14759) is expected to land warm idle≈1.18 GiB. This is **C4-only**: C8 stays EC14000,
  C1/C2 near stay EC14900, low stays EC14000; QSA auto/state1/chunk4096/ALLOW_BIG unchanged.
- WDDM LOW/HIGH defaults remain 700/1000 here; retuning is pending a 147k min-free measurement
  on the new EC14800 layout.
- Engine code/tests updated for the C4-only value; fresh launch verification of the new layout
  is performed by the lead.

## Notes / residual
- Runtime WDDM governor thresholds were **not changed** in these follow-ups: the defaults remain
  `NINFER_WDDM_GOVERNOR_LOW_MIB=700` / `HIGH_MIB=1000` (env override and `high<=low -> low+300`
  still apply). The 1024 MiB figure is the startup planning headroom / WDDM pool floor, not the
  runtime low watermark. LOW/HIGH retuning is pending the 147k worst-case free measurement on
  the new EC14800 layout (the previous EC14000 layout measured fresh-launch startup free_after
  2823.0 MiB and warm idle NVML free≈1979.8 MiB).
- Long 146k WDDM recovery itself was validated by task145 on the old near geometry
  (EC14500/QSA49152/state1 at the time; QSA is now auto, see above; WDDM recovery + graphs
  recaptured); a fresh 146k stress on the unified default hot-set was not repeated in this task.
- Dynamic hot-set starts in learning (5120/65536 route samples at launch) and may change
  placement after collection; benchmark with identical hot-set phase when comparing.
- Recipe eligibility remains max_context==262144 generation for q4native (not widened to 131072).


## Final measured tuning (task147, 2026-12-26)

Final 262k C4: **EC14000 + QSA auto (8192 at C4/vision) + state1 dynamic grow + fixed
q4_expert_profile + chunk4096**. Fresh launch startup free_after 2823.0 MiB; settled idle free
~1106–1156 MiB (target 1.1–1.2 GiB); 132,037-token prompt min free 928 MiB; WDDM enter=0,
recapture failures=0. WDDM defaults now **LOW=850 / HIGH=1100 MiB** (sample200ms, trigger3,
release10, step512, pool_floor1024): LOW is ~78MiB below measured long-prompt transient, HIGH
below the target band so release is reachable. EC14500 and EC14700 with QSA auto failed at
startup because state-slot-major traded QSA slots 8192→6372→436 (EC14700: →7229→289→1) and
the resolver overflowed at a single-query group; EC14000 is the stable-EC point. QSA auto is
not a fixed 49152, and default q4native context files also stay model-driven for thinking budget
(unset by default; request/global overrides only).
