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
  (4096 for vision C>=8); task-56 raises only the C8 262k vision true-8 auto-safe near scene to
  16384. An explicit operator env still wins.
- Auto-safe from console-tuned's NVML tiers, using cudaMemGetInfo and
  heavy = enable_vision || speculative.backend==DFlash2:
  - full threshold light 22750 / heavy 24300 MiB;
  - free >= full: profile full (e.g. C4 EC16000/state4);
  - free < full and >=22000: near => **C4 EC14000 (final task147), C8 EC12800 + state8 (task-44
    true-8 default, see the last section), C1/C2 EC14900**; C1/C2/C4 keep state1 (grows
    dynamically), chunk4096, ALLOW_BIG; QSA auto;
  - free <22000: low => EC14000/state1, chunk4096/ALLOW_BIG kept (C8 included); QSA auto;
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

## C8 true-8 auto-safe default (task-44, 2026-12-27)

task-43 measured the literal unified C8 262k / vision DFlash2 launch at `free_gpu_mib=23036`
(heavy -> **near**): the old near geometry **EC14000 / state1** left the state-slot-major
admission grow deferred (`active=1 queued=8 target=8 need=1008 MiB free~1396 MiB`, QSA/EC
release disabled), so the burst ran `max_running=1`, `max_prefilling=1`, `waiting=7` and no
merged pass could form (effectively C1). True C8 only worked with the test-only overrides
`NINFER_STATE_IMAGE_DEVICE_SLOTS=8` + `NINFER_EXPERT_CACHE_MB=13000`: state base 8/8,
pool 12950.25 MiB, QSA 4096 / window 32768, 8 long prompts merged 4x1024 with equal service,
but sampled min WDDM free **812.9 MiB** (below LOW 850; enter 0 only because trigger=3 did not
accumulate).

Code-level default (no env override), `controller_recipe_apply_auto_safe(Near)`:

- **C8 (concurrency >= 8) near seeds and holds `state_image_slots = concurrency = 8`** and
  **`expert_cache_mb = 12800`**. All 8 lanes bind at admission; there is no grow to defer.
- QSA is still **auto/unset** for q4native: at this step the engine family auto selects **4096
  stream slots** and `qsa_host_tier_policy` the **32768-block window** for vision C>=8. No QSA
  literal is emitted by the recipe; C4's validated 16K QSA startup default is untouched.
  (task-56 later raises only this C8 scene's default to 16384; see the next section.)
- `chunk4096`, `ALLOW_BIG=1`, `keep_tail=0`, live quantum 8 stay the C8 profile's values.
- **C8-only headroom guard** (`controller_recipe_c8_true8_pool_growth_capped` /
  `controller_recipe_pool_growth_ceiling_mb`, used at the engine worker's `expert_pool_mb` bus
  attach): the Auto free-headroom pool dial's band [1200,1300] (trigger 1364, 60 s window) would
  take the idle EC12800 sample ~1554 MiB and grow the pool by ~254 MiB back toward ~13004 MiB
  after 60 s idle, restoring the old 813 MiB trough. When the applied q4native recipe is C8 and
  the engine really holds 8 base StateImages (an operator state-slot override below 8 opts out),
  the dial's ceiling is clamped to the startup/live pool capacity; no headroom growth above
  EC12800. The VMM reservation and the WDDM shrink/recovery baseline are unchanged (recovery can
  still restore the saved baseline), and C1/C2/C4 + the Auto band [1200,1300] are untouched.
- C4 near stays **EC14000 / state1** (C4 behavior unchanged); C1/C2 near stay EC14900 / state1.
  C8 **low** (`free < 22000`) stays the conservative EC14000 / state1 tier, and C8 **full**
  (`free >= 24300` heavy) stays the pure profile EC15300 / state8.

Expected budget: task-43's device plan cap is 16920 MiB and its KV leg was already at the
declared 37450-page ceiling with EC13000 / state8, so the 200 MiB taken out of the named expert
pool (12950.25 -> ~12750.25 MiB) returns directly to free memory. Expected idle WDDM free
~1554 MiB and expected burst min ~1013 MiB (812.91 + ~200), i.e. ~163 MiB above LOW 850;
EC12900 would be only ~913 MiB (~63 above LOW). Expected runtime: EC pool 12750.25 MiB,
state base 8/8, QSA 4096 at this step (task-56 -> 16384) / window 32768, 8/8 max_running.

Host validation: `tests/test_controller_recipe.cpp` covers C8 near state8 / EC12800 / QSA auto /
window-unset / chunk / keep-tail, the startup record and reconstructed startup profile, C8 low
stays state1, C8 full unchanged, C4 near unchanged, the observed 23036 MiB -> near tier, and the
C8 state8 pool-growth ceiling clamp (C4 / C8 low / state-slot override opt out).
`tests/core/test_controller_headroom.cpp` simulates C8 state8 + EC12800 with idle free 1554 MiB
for >60 s on both the split-path and the worker/graph headroom dial: the pool stays at
12750.25 MiB (control without the clamp plans the 254 MiB grow to 13004); C4 Auto growth is
unchanged. Build and test ran through `.temp/task131/resource_gate.py`
(`ninfer_controller_recipe_test`, `ninfer_controller_headroom_test`, ninfer-serve). Remaining
**GPU validation is task-45**: the same default C8 burst without
`NINFER_STATE_IMAGE_DEVICE_SLOTS` / `NINFER_EXPERT_CACHE_MB` overrides, confirming state8/8,
max_running=8 / prefilling=8, merged 4x1024 fairness, min WDDM free > 850 with WDDM enter=0,
EC ~12800 (pool ~12750 MiB), QSA 4096 at this step / 32768 not folded, recapture 0. Also include a
post-idle-wait arm: wait >60 s after ready (no requests) before the 8x132k burst and confirm the
pool stays ~12750.25 MiB (no `[ctl] pool headroom up` for the C8 state8 scene) and the min free
stays ~1013 MiB above LOW 850.

## C8 true-8 QSA 16K default (task-56, 2026-12-27)

task-55 A/B on HEAD `ba2959732` (C8 262k vision DFlash2, task-44 defaults state8/EC12800, **no
state/EC override**; explicit `NINFER_QSA_STREAM_SLOTS=4096/8192/16384`; 8x100k simultaneous
uncached prompts, merged 4x1024):

| QSA slots | makespan | aggregate | TTFT median | min WDDM free |
|---:|---:|---:|---:|---:|
| 4096 (old default) | 235.8 s | 3360 tok/s | 231.7 s | 1234.9 MiB |
| 8192 | 184.3 s | 4298 tok/s | 178.4 s | 1206.2 MiB |
| **16384** | **160.3 s** | **4942 tok/s** | **156.4 s** | **963.3 MiB** |

All three: state base 8/8, EC pool 12782.25 MiB constant, host-tier window 32768 blocks, WDDM
enter 0, recapture/fatal 0, no QSA fold; merged 4x1024 fair (92-97 passes per lane, all lanes
first served by pass 13). 16384 costs +255 MiB slot storage vs 4096 and leaves 113 MiB above
LOW 850 (task-55 report: `.temp/prefill-validation/REPORT-task55.md`).

Code-level default (no env override):

- `controller_recipe_c8_qsa_stream_slots_default(startup, concurrency, max_context,
  enable_vision, effective_state_image_slots)` returns **16384** only when the applied q4native
  recipe is C8, 262144 context, vision, auto-safe **near**, the recorded `state_image_slots` is
  8, and the effective Device state images (`device_state_image_slots(max_concurrency)`, an
  operator `NINFER_STATE_IMAGE_DEVICE_SLOTS` included) are still >= 8. Otherwise it returns 0.
- `model_instance.cpp` (`apply_qsa_streamed_profile_defaults`) consults that helper before the
  existing C4 default and writes `NINFER_QSA_STREAM_SLOTS` through the normal `set_env_default`
  path (an explicit operator env still wins). Log: `[defaults] q4native C8/262k vision true-8
  auto-safe near: QSA stream slots -> 16384 (task-55 measured 16K knee; window stays 32768
  blocks; NINFER_QSA_STREAM_SLOTS env wins)`.
- The recipe still emits no `NINFER_QSA_STREAM_SLOTS` (profile field 0 = auto). The QSA
  host-tier window stays **32768 blocks**; C8 **low** (state1), C8 **full** (`auto_safe=false`,
  EC15300/state8), non-vision C8 (engine auto 8192), all other contexts (131072, 1M, ...) keep
  their original 4096/auto logic; C4's validated 16K QSA default is unchanged. Merge shape/gate,
  EC12800, state8 and the task-44 headroom ceiling clamp are not touched; other variants are
  unchanged.

Host validation: `tests/test_controller_recipe.cpp` adds a task-56 block asserting the 16384
result only for C8 262k vision auto-safe near with effective state8, and 0 for non-vision,
131072/1M contexts, effective state1, C8 low, C8 full, recipe-not-applied and C4; it also
asserts the 32768-block window policy and C4's 16384 default are unchanged.
`resource_gate.py` build (2026-12-27 11:57): `ninfer_controller_recipe_test`,
`ninfer_controller_headroom_test`, `ninfer-serve` rc 0; new serve sha256
`97438ADAD6F3C8C02536956293E92E3458B07A3668B323B138C15A8D25652540` (mtime 11:57:51).
Tests PASS: `controller recipe: ok`, `controller headroom: all checks passed`, split-pool,
scheduler, prefill host-tier serial and `console startup env: ok`. No GPU/live run.

GPU validation is task-57: the no-override default C8 262k vision burst (8x100k) must show
actual QSA **16384** / window **32768**, state 8/8, max_running/max_prefilling 8, merged 4x1024
fairness, TTFT ~156 s / makespan ~160 s / aggregate ~4942 tok/s, min WDDM free > 850 (~963,
repeat twice), WDDM enter 0, recapture/fatal 0, EC constant.
