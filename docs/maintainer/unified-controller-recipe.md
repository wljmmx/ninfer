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
- Auto-safe from console-tuned's NVML tiers, using cudaMemGetInfo and
  heavy = enable_vision || speculative.backend==DFlash2:
  - full threshold light 22750 / heavy 24300 MiB;
  - free >= full: profile full (e.g. C4 EC16000/QSA49152/state4);
  - free < full and >=22000: near => C4 EC14500, C1/C2 EC14900, QSA49152, state1, chunk4096,
    ALLOW_BIG kept (state1 grows dynamically);
  - free <22000: low => EC14000/QSA32768/state1;
  - overrides NINFER_RECIPE_AUTO_SAFE, _FULL_BELOW_MIB, _HEAVY_FULL_BELOW_MIB, _NEAR_FLOOR_MIB.
- No NINFER_EXPERT_PROFILE is set by unified recipe: hot-set stays dynamic (bootstrap/learning/
  profiled); legacy fixed profile remains via console legacy.
- `/control/state.recipe`: gate, default_enabled, enabled, unified, dynamic, plus auto_safe,
  auto_safe_tier (full|near|low), auto_safe_heavy, auto_safe_free_mib, mtp_backend when applied.
- Console unified default restores DFlash2 k12 draft default for q4native 262k only when
  `--draft-tokens` is not explicit; explicit operator/UI values still win.

## Validation (2026-12-26)
- Fresh launch with no gate env: gate=default, enabled/applied=true, unified=true,
  profile=q4native-262k-c4, auto_safe=true tier=near heavy=true free=23036.0MiB,
  EC14500/QSA49152/state1/chunk4096, 39 recipe env defaults, dynamic=true phase=learning
  (env_locked=false), hot_set route_samples collecting; lmcache attached/tier_ple effective on.
- q4native 24-id baseline exact; PPL `1441 0.161607 1.175399`.
- Short 737-token prompts on fresh unified default: decode 61.8-64.6 tok/s, DFlash2 accepted
  41/208, 44/204; WDDM inactive, free≈740 MiB.
- Console tests: test_console_env.py, test_console_control_state.mjs, test_console_loop.mjs
  passed (incl. gate tri-state, legacy migration, auto-safe/dynamic state, k12 default).
- Engine tests: ninfer_controller_recipe_test "controller recipe: ok"; ctest controller_recipe/
  controller_split_pool/wddm_recovery 3/3 passed.

## Notes / residual
- Long 146k WDDM recovery itself was validated by task145 on the same near geometry
  (EC14500/QSA49152/state1, WDDM recovery + graphs recaptured); a fresh 146k stress on the
  unified default hot-set was not repeated in this task.
- Dynamic hot-set starts in learning (5120/65536 route samples at launch) and may change
  placement after collection; benchmark with identical hot-set phase when comparing.
- Recipe eligibility remains max_context==262144 generation for q4native (not widened to 131072).
