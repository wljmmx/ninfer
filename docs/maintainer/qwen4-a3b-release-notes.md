# ninfer Qwen4-35B-A3B (Strata port) — release notes

## 2026-12-31 — v1.3.1: C8+1M/262K auto KV, three-tier KV closure, QSA dirty write-back

- **Automatic KV capacity covers C8+1M.** In the controller-selected streamed-QSA profile,
  `--kv-capacity auto` now defaults `NINFER_KV_AUTO_LANE_TOKENS=max` (explicit env wins), so
  each extra lane gets its full `max_context`. C8+1M: `maximum=149797` pages =
  **9,587,008 tokens** (covers 8×1,048,576; old default gave 22,821 pages / 1,460,544 tokens,
  17.4%). 262K/8K and non-streamed sizing remain capacity-driven.
- **Reserve standards are unchanged.** Default auto headroom stays 1024 MiB, residency slack
  stays `device/12` (C1 ~2046 MiB) / 512 MiB (C>1 family default), startup planning headroom
  1024/768 MiB, WDDM LOW/HIGH 850/1100 MiB, Auto expert-pool free band [1200,1300] MiB.
  The automatic-headroom retry is only allowed down to the headroom that keeps
  `residency_slack + headroom >= 1300 MiB`: C1 keeps the historical 0 MiB retry (8K stock
  free 2.21 GiB, LOOP autoload free 2.11 GiB, graph captured, sha `9e3d0ce622e11e19`); C>1
  would retry with 788 MiB; non-tiered plans never relax. The earlier 512 MiB half-headroom
  experiment was removed.
- **Streamed QSA keeps the legacy plane mostly off Device.** `KvResidencyStrides::
  resident_cap_page_groups` caps the legacy paged plane at the curve minimum (one lane's
  max_context) for automatic streamed-QSA plans; extra logical pages are backed by the Host
  KV arena / auto SSD spill. Host-budget feasibility is re-checked after the cap (auto degrades
  `logical`, explicit refuses). C8+1M: resident 16,384 of 149,797 pages, `device=592.5 MB`,
  `host_payload=341.5 MB` (uncapped auto capacity spent 934.1 MB and left 942.6 MiB free after
  8 requests). 8 concurrent ~300-token requests: 8/8 HTTP 200, wall 14.2–14.3 s, WDDM free
  1898.3→1567.5 MiB (build4) / 1849.0→1540.2 MiB (build6), expert pool 16,986.75 or 16,935.75
  MiB; no cudaError/fallback. GPU startup `free 20.1 GiB` before the expert pool is attached.
- **C8+1M three-tier KV accounting.** Real QSA KV: Device slots+index ~331 MiB; pinned host
  window 680 MiB + slot table 80 MiB + leaf/coarse host index 2640+660 MiB = **4060 MiB pinned**;
  backing 42.5 GiB temp-file mmap (10 files, `DELETE_ON_CLOSE`; OS page cache is the RAM tier,
  the file the SSD tier). `[qsa-stream] host_tier ... pinned_host_total_mib=4060.0 backing=file
  path=...` and `[qsa-stream] host_mem avail_phys_mib=...` now report the actual split.
  Per-layer backing creation requires `free >= layer_bytes + 2 GiB`; `NINFER_QSA_HOST_TIER_DIR`
  selects an existing data-SSD directory, errors name path/requirement/Win32 code, stale
  `ninfer_qsa_tier_*.bin` files are only warned about, and normal exit removes the files.
  Legacy paged KV (auxiliary 2560 B/page plane): 16,384 device pages + ~341 MB host-backed
  pages; auto lazy `KVSpillFile` (646 MiB capacity at C8+1M) is created only on the first spill.
- **QSA dirty write-back fixed.** `qsa_layer` direct prepare now marks each written
  `(table_row, position/4)` block dirty; `decode.cpp` captured ordinary replay marks active rows
  + loop pass rows after pinning; `pre_pin_qsa_verify` (MTP/DFlash captured verify) gained
  `first_positions` and marks `[first,last]` including loop pass rows. Before this, crossing the
  direct limit (C8+1M/262K auto: 32768 blocks / 8 rows = 16384 tokens/lane) let demand-path
  eviction drop direct-written KV blocks. Tests: `test_qsa_stream_host_tier` dirty/clean/
  mark-all/missing-dir; unit `ninfer_kv_capacity_test` resident-cap cases (host-limited
  degradation, explicit refusal, zero-host, cap-below-minimum, unbounded host).
- **Legacy KV third tier closed and hardened.** `KVSpillFile`: free-slot-only `try_write`
  (full file refuses instead of overwriting a live slot; `write` throws), fixed-length file with
  a **2 GiB disk headroom check before creation** (NTFS SetEndOfFile charges full length), read
  length check, constructor RAII cleanup. `HostKVExtentStore`: auto lazy spill sized from the
  logical KV capacity (main×loop passes + backend) + host payload; cross-store
  (main/backend) eviction candidates; spill/restore exception-safe rollbacks; zero-reference
  spilled-marker reclaim; `allocate_with_spill` retry; writable-tail `drop_spilled_replica`.
  `checkpoint_export` reads spilled pages before the host-resident branch; descriptor budget
  includes host+spill. `Program::kv_spill_status()` exposes enabled/automatic/file_created/
  capacity/extents/spilled/restored/path. Explicit `NINFER_KV_SPILL_MB>0` keeps its fixed
  capacity/name, `=0` disables, unset = automatic lazy. See
  `docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`.
- **QSA indexer chunking and no dense mask (verified).** `indexer_plan` chunks by query window
  (default 64, optional up to 256; q4native 262K recipe sets 256 and refine-split 16) and
  allocates only `scores[columns, window*batch]` FP32 + `candidates[selected, partitions, rows]`
  I64: 64K default 4+1 MiB (max window 16+4 MiB), 262K recipe 64+16 MiB, 1M default 64+16 MiB
  (max window 256+64 MiB) — far below the dense 36.5 GiB reference. Top-k `block_ids`
  `[selected, tokens, rows]` go straight to `qsa_sparse_gqa`/streamed; no `[B,S,S]` mask is
  built. Dense read is only the explicit `NINFER_QSA_DENSE_READ` diagnostic / short no-indexer
  arm.
- **262K behaviour unchanged where it was measured**: C1 clean auto no auto retry, no KV
  shortage; `[graph] skipped: layer needs host fetch` remains (expert residency, not KV);
  C1+LOOP T2 (`resident=4096 host_payload=3000320 device=1104887040`, host_tier window
  2720.0..2720.0 total 2725.0, graph skipped, T1/T2/T1 sha `cfa9cfbc83308002` /
  `6399868d788ebfd0` / `cfa9cfbc83308002`) and C8 262K (`resident=4096
  host_payload=85386240`, host_tier 700 MiB, 8/8 HTTP 200 wall 3.70 s, free 2194→2142 MiB,
  pool 15136.5 MiB unchanged) pass. C1 262K startup free ~2.0–2.1 GiB;
  `[qsa-stream] host_tier window 1360.0 ... total 1362.5` (was 136.0/138.5).
- **Verification**: build WIN Release/Ninja sm_89; ctest 7/7 PASS (`controller_recipe`,
  `kv_spill_file`, `kv_capacity`, `qsa_stream_runtime_resize`, `qsa_stream_host_tier`,
  `qsa_kv_stream_host_upload`, `qsa_eager_pin`); C8+1M clean 8/8 HTTP 200 (wall 14.2–14.3 s);
  8K stock/LOOP T1/T2/T1 all 200, sha `9e3d0ce622e11e19`, graph captured.
  **QSA dirty numerical gate PASS** (deterministic single-lane C1 262K, `--no-cuda-graph`,
  85k-char / 20,939-token prompt, max 16): Arm A forced `NINFER_QSA_HOST_TIER_WINDOW=4096`
  (`window_blocks=4096..4096 pinned_window_mib=85.0 slot_table_mib=2.5 total=87.5`,
  crosses the direct→demand boundary at 16,384 tokens) cold and warm (cache 20,932) both
  `f0222320d8eb0568`; Arm B window=65536 (no eviction, 1360.0/1362.5) cold/warm also
  `f0222320d8eb0568`. C8 multi-lane greedy shows the known multi-outcome spread across runs
  (A/A2/B differ per lane but all 8/8 HTTP 200), so the deterministic single-lane arm is the
  gate. `NINFER_QSA_HOST_TIER_DIR`: R: directory appears in the path log and files are removed
  on exit; a missing directory aborts startup with the path named.
  24-id precision with `--max-context 8192` (streamed-expert fallback) generated
  `760 1156 682 3106 ... 4434 279` identical to the pre-fix build; q4native PPL(512/256)
  overall 1441 tokens 0.161607 / 1.175399; the canonical `regress.py --tier fast` gate ran
  after build7: **exit 0, 72.7 s**, `default PPL 7.405974 expect 7.405974 PASS`,
  `selector-off dump 86c4842591aa9cd3 PASS`, accuracy working/T/R/BLEND all PASS,
  `regressions: 0` (`verify-c8-1m-regress-fast.log`, pre-push copy
  `H:\TeleAgentWorks\.temp\kv\pre-push-gate.log`). MTP/DFlash smoke (`--spec mtp --draft-tokens 2`,
  `--spec dflash2`) exits 0 with expected ids (`verify-c8-1m-mtp-smoke.log` /
  `-dflash2-smoke.log`).
- **Legacy KV spill end-to-end fixed and passing (post-release hotfix).** Root cause: for a
  precision artifact whose KV dtype has no measured `profiles/` candidate (bf16 at 65K),
  the precision-seed policy dropped the all-zero legacy root `expert-profile.bin` and stayed
  in dynamic bootstrap — host-only experts were then fetched from the host tier every step
  (24-token prompt prefill 7.4 tok/s; a 14.7k prompt takes ~33 minutes and looks hung).
  Separately, the harness default `NINFER_EXPERT_HOST_ARENA_MB=1024` makes the 4292-expert
  complement exceed the ~1474 host routed slots, so static host-leg is infeasible (dynamic
  window + 4292 unslotted experts + WDDM pressure stalls in `materializing 1`).
  Fix: when precision has no direct candidate, seed from the nearest measured bucket profile
  in `profiles/` (fp8 -> int8 -> rk4v4), logged as `policy candidate ... (measured kv
  fallback for bf16)`; run the harness with `-KeepFamilyDefaults` (family host arena
  ~28.9 GiB, static seats 4292) and `NINFER_LMCACHE_RESTORE=0` so the second request is cold.
  Verified: req#1 8.0 s (prefill 3.21k tok/s), req#2 3.4 s with `[spill] need=82575360
  freed=82575360 candidates=2`; pool dump `spilled_pages=205 spilled_bytes=268697600
  fetched_pages=1`; spill file 267,386,880 B; `-HostMb 1024` control does not spill and both
  arms produce identical r1 contents (r2 varies run-to-run even in the 2026-12-14 evidence,
  so it is not a bit-exact gate). Unit tests pass.
- **Known/residual**: 8K LOOP autoload T=2 first request still logs one WDDM transient free
  602–614 MiB (< LOW 850), handled by the existing governor (graph release/recapture/cache
  invalidation); captured pin/dirty coverage is the 24 GB paths (O1/host-leg ordinary graph +
  MTP/DFlash verify) — an every_layer large-VRAM ordinary/prefill graph has no pin/dirty hook
  yet; C8 multi-lane greedy outputs are not bit-deterministic across runs (pre-existing
  multi-outcome behaviour; single-lane arm is deterministic); C8+1M post-8-request free VRAM
  varies by run: build4/5/6 1551–1567 MiB, build7 1007.9 MiB (all 8 requests cold, state
  1/8→8/8; still above WDDM LOW 850, no WDDM enter, pool 16986.75 unchanged; old build 1477);
  this is the runtime StateImage/checkpoint mapping + cold-request transient, not the legacy
  KV (device KV 592.5 MB vs 609.0 MB before); a real 1M-token prompt was not
  generated this round; a persistent checkpoint state restored under both HEAD and the new
  build gives the same `cef46a860541efa1`, while new-build cold/self-restore both give
  `cfa9cfbc83308002` (same as old-build cold) — the restore-vs-cold difference is pre-existing;
  legacy spill E2E passes with the corrected harness invocation (family expert defaults +
  cold second request); the harness's 1024 MiB expert-arena override remains an infeasible
  static-host-leg configuration (documented, not a spill-code defect).

## 2026-12-31 — v1.3.0 decode fixes: LOOP autoload (T=1 default, T=2 graph), eager QSA pin, auto KV graph capture

Team work on the stock no-spec decode regression (RTX 4090 24 GB, master):

- **LOOP adapter autoload is default-on with T=1 default (follow-up: restored, default depth
  T=1).** `discover_loop_adapter_for_artifact()` runs by default; explicit `NINFER_LOOP_ADAPTER`
  always wins and `NINFER_LOOP_AUTOLOAD=0` opts out. Auto-discovered adapters start in T=1
  bypass and default to T=1 (`NINFER_LOOP_DEFAULT_PASSES=1`, capacity T=2), so `/control/loop
  auto` resolves to T=1 and explicit `t2` switches at runtime. On streamed-QSA large C8 scenes
  the LOOP graph plan keeps KV fully device-resident (clearing the host-residency graph guard),
  moves the QSA index planes to mapped host memory, and trims the expert cache by 576 MiB
  (`NINFER_LOOP_GRAPH_EC_TRIM_MB`; 0 disables), so T=1 and runtime T=2 capture/replay graphs
  without WDDM pressure. The old `loaded && bypass` forced-eager gate stays removed. A launch
  with no adapter (or `NINFER_LOOP_AUTOLOAD=0`) keeps the stock 8K no-spec memory
  151.6/85.6 MiB sequence/KV and the captured graph.
- **T=1 bypass graph and runtime switching.** `graphs.cpp` captures the schedule currently
  installed (T=1 bypass -> stock single pass; T>=2 -> looped schedule), and `prepare_graphs()`
  drops QSA host-tier mappings each capture generation (epoch guard against runtime address
  reuse in the captured pin-prefix cache). Captured pin prefixes commit only after
  `pin_blocks()` succeeds; reset is exception-safe. `set_loop_mode` releases/refolds/recaptures
  and replans frozen requests; controller-mode auto refresh is deferred to the worker, so
  `/control/mode` no longer blocks the HTTP thread on a 10-minute wait. Explicit
  `/control/loop off|tN` wins over a queued auto refresh; bypass/off startups keep T=1 until
  `/control/loop auto|tN` opts in.
- **Eager host-tier QSA incremental pin.** When `NINFER_HL_PIN_INCREMENTAL=1` and the pinned
  window covers the whole block table, the eager direct path remembers the pinned prefix per
  `(layer, table row, window epoch)` and pins only the new tail; epoch publishes after `assign()`
  success, prefixes advance only after `pin_blocks()` success. New
  `ninfer_qsa_eager_pin_test` plus full-window stream host-tier tests; host ctest 5/5 PASS.
- **`--kv-capacity auto` automatically keeps the graph capturable.** The default 1024 MiB
  automatic headroom could make the 8K serve plan miss its KV anchor once LOOP T=2 geometry is
  loaded, falling back to host-RAM experts and skipping graph capture. `model_instance.cpp` now
  retries the same WDDM-evictable budget with 0 MiB automatic headroom when the configured
  headroom is the default and the anchor still fails; resident experts and graph capture are
  preserved. Effective headroom is recorded in `KvCapacityResolution`. Explicit capacity,
  non-default headroom, and `NINFER_NO_WDDM_EVICTABLE` are unchanged. Verified 8K serve auto:
  stock 165.1 tok/s, LOOP autoload 142.6 / 92.3 / 146.2 tok/s at T1 bypass / T2 / T1, all
  graph-captured, identical greedy output sha `9e3d0ce622e11e19`; no `[fallback]` or
  `[graph] skipped`.
- **262K q4native Generation:** the candidate default static host-leg recipe (plus id-prefix
  seat plan) was measured slower than the dynamic host-fetch path (C1 42.8/1675 vs 48.9/2013
  tok/s; C4/C8 14.8/8.8) and reverted; the engine capability and routing count remain for
  explicit env/profile/console paths. Default clean C1 remains dynamic eager
  (`[graph] skipped`; short bench 44.5-49.2 tok/s, 262K serve 46-47 tok/s). Stage timing shows
  the default path is ~20 ms/token (host+GPU) and a captured host-leg graph ~18.85 ms vs
  historical ~7.36 ms; QSA slots/window A/B (65536/524288) and eager runs showed no
  improvement. Follow-up layer-GPU/nsys plan is in
  `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`.
- **Verification (build 2026-12-31 08:39-08:40):** 8K clean no-LOOP bench 160.6 tok/s /
  pp9855.8 and LOOP-autoload bench 160.8 / pp9921.8 (GPU clock range across runs 157-184);
  D1 262K clean short 44.53 / pp1788.13 (expected skip); D3 262K serve 46.3 tok/s; PPL q4native
  1.175399 (1441 tokens, mean_nll 0.161607); 24-id precision output not matching the old
  model-card golden (artifact/doc drift suspected; no pre-change binary with that artifact);
  `git diff --check` clean.
- **Known limits:** preloaded LOOP still reserves T=2 startup geometry (true T=1 stock geometry
  + dynamic grow on T>=2 is not implemented; default autoload offsets the extra KV residency
  with the expert-cache trim, and `NINFER_LOOP_AUTOLOAD=0` opts out); 262K host-expert
  graph skip remains; C2/C>1 long, MTP/DFlash2, and LOOP+262K combinations were not re-verified
  in this round. Docs: `docs/maintainer/qwen4-stock-decode-loop-autoload.md`,
  `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`.

## 2026-12-27 — task-56: C8 true-8 QSA default 16384 (was 4096)

task-55 measured the q4native C8 262k vision true-8 auto-safe near scene (state8/EC12800, no
state/EC override) with explicit QSA 4096/8192/16384: makespan 235.8/184.3/160.3 s, aggregate
3360/4298/4942 tok/s, TTFT median 231.7/178.4/156.4 s; 16384 held min WDDM free 963.3 MiB
(> LOW 850), WDDM enter 0, recapture/fatal 0, state 8/8, EC pool 12782.25 MiB constant, window
32768 blocks, +255 MiB slot storage. The engine default now resolves this scene to **16384**
QSA stream slots via `controller_recipe_c8_qsa_stream_slots_default` (applied q4native C8,
262k, vision, auto_safe near, state_image_slots 8, effective state slots >= 8), called from
`apply_qsa_streamed_profile_defaults` (explicit `NINFER_QSA_STREAM_SLOTS` still wins). The recipe
still emits no QSA literal; C8 low/state1, C8 full, non-vision C8, other contexts and C4's 16K
default are unchanged. Window stays 32768 blocks; merge gate, EC, state and headroom unchanged.
Host tests updated; GPU repeat (no env override) is task-57. See
`docs/maintainer/unified-controller-recipe.md`.

## 2026-12-27 — task-44: C8 near true-8 default (state8 / EC12800)

task-43 proved the unified C8 262k / vision default at free23036 MiB took auto-safe near
EC14000 / state1 and could not grow (state-slot-major admission grow deferred at free ~1396 MiB;
max_running1, 0 merged passes). The C8 near tier now seeds and holds **state_images=8** and uses
**EC12800** so the eight lanes bind without any grow. QSA stays auto (vision C8 engine default
4096 slots / 32768 block window; no QSA literal emitted); chunk4096/ALLOW_BIG/keep_tail=0/live
quantum8 unchanged. C4 near stays EC14000/state1 with its 16K QSA default untouched; C1/C2 near
EC14900/state1; C8 low (<22000 MiB free) stays EC14000/state1; C8 full stays EC15300/state8.
The task-43 true-8 arm EC13000/state8 measured min WDDM free 812.9 MiB (below LOW 850, enter0);
with the 16920 MiB device cap already holding KV at its 37450-page ceiling, EC12800 returns
~200 MiB to free: expected min ~1013 MiB (~163 above LOW), idle ~1554 MiB, pool ~12750.25 MiB.
Because the Auto free-headroom pool dial (band [1200,1300], trigger 1364, 60 s window) would
otherwise grow the pool ~254 MiB back toward ~13004 after idle from that ~1554 sample and
restore the old trough, the C8 true-8 reservation clamps the dial ceiling to the startup/live
pool capacity (C8-only: applied q4native C8 + 8 base StateImages; C4/C1/C2 and the Auto band
are unchanged; VMM and WDDM recovery baseline unchanged). Host-tested (recipe + headroom tests:
C8 state8/EC12800 with idle 1554 for >60 s stays at 12750.25; C4 unchanged; split-pool/scheduler;
resource gate build). GPU validation of the no-override default, including a >60 s post-idle
wait then the C8 burst, is task-45. See `docs/maintainer/unified-controller-recipe.md`.

## 2026-12-26 — final7 task147: EC/QSA-auto/WDDM final tuning (measured)

Unified q4native 262k C4 final layout: EC14000, QSA auto (8192 at C4/vision), state1 dynamic grow, fixed q4_expert_profile, chunk4096. Fresh launch: startup free_after2823MiB, settled idle free ~1106–1156MiB (target1.1–1.2GiB), after 132,037-token prompt min free 928MiB; WDDM enter count0, no recapture failures. Final WDDM defaults: LOW=850MiB, HIGH=1100MiB, sample200ms, trigger3, release10, step512, pool_floor1024. (850 gives ~78MiB below measured132k transient floor; 1100 is below target band so release is reachable.) EC14500/14700 + QSA auto failed at startup: state-slot-major traded QSA 8192→6372→436 (or →289→1) causing QSA demand resolver overflow at single-query group; reverted to EC14000. EC14000 + QSA auto is the stable-EC point meeting the1.1–1.2GiB target. Default output: model-driven thinking_budget unset; OpenAI Chat top-level thinking_budget documented/supported; global --default-thinking-budget range0..262144; default_max_tokens config files262144 with hard context clamp separate. See unified-controller-recipe.md and presets.

## 2026-12-26 — final7 task146 follow-up 3: C4 near EC14800 after fresh-launch free measurement

Fresh launch with EC14000 + QSAauto=8192 + fixed console profile (C4 unified) measured startup
`free_after=2823.0 MiB`, warm idle NVML free≈1979.8 MiB, pool 13959 MiB, QSA 8192,
hot_set fixed/env_locked. Against the long-term idle target 1.1–1.2 GiB, C4 near EC is raised
by ~800 MiB to **EC14800** (pool≈14759, expected idle≈1.18 GiB). This is C4-only: C8 near stays
EC14000, C1/C2 near EC14900, low EC14000/state1, QSA auto/state1/chunk4096/ALLOW_BIG unchanged.
WDDM LOW/HIGH defaults remain 700/1000; retuning waits for the new layout's 147k min-free.
Verified here by build + unit tests; fresh launch is run by the lead.

## 2026-12-26 — final7 task146 follow-up 2: q4native recipe stops pinning QSA stream slots (KV auto)

QSA49152 must not be hard-coded: the unified q4native recipe no longer emits
`NINFER_QSA_STREAM_SLOTS` for any mode/tier (full, near, low, stable; profile field
`qsa_stream_slots=0`). QSA stream capacity now follows the KV/engine auto logic:
`QsaStreamRuntime` defaults to `min(n_blocks,32768)` for C1/C2, and
`apply_qsa_streamed_profile_defaults` sets 8192 for C>=4 (4096 for vision C>=8); an explicit
operator `NINFER_QSA_STREAM_SLOTS` still wins. State-slot-major dynamic grow/trade and WDDM
pressure/recovery use the actual allocated capacity; the old recipe stable QSA floor no longer
applies. At this step EC14000 stable-EC near (C4/C8) is retained; C1/C2 near EC14900, low EC14000/state1,
chunk4096/ALLOW_BIG unchanged; QSA49152/QSA32768 fixed literals removed from the recipe.
Verified by build + `ninfer_controller_recipe_test`/ctest only; no live restart or GPU run.
See `docs/unified-controller-recipe.md`.

## 2026-12-26 — final7 task146 follow-up: q4native C4 near EC14000 (stable-EC)

Long requests on the unified default near tier (C4 EC14500/QSA49152/state1) triggered WDDM
enter six times (recovery succeeded each time). At this step the q4native C4/C8 near tier used
EC14000 (**stable-EC**; C4 later raised to EC14800, see follow-up 3 above) with
state1/chunk4096/ALLOW_BIG unchanged (QSA stream now auto, see follow-up 2
above); C1/C2 near EC14900 is unchanged and the low tier remains EC14000/state1. `auto_safe_tier` stays `near`.
Console default also now loads the measured `q4_expert_profile.bin` (console-side
`NINFER_EXPERT_PROFILE`; fixed-env, `dynamic=false`) for the unified q4native 262k scene; an
explicit page/operator profile/policy/adaptive env opts out. The engine recipe itself does not
set NINFER_EXPERT_PROFILE. This follow-up is code/unit-test verified only: no live restart and
no fresh GPU long-context stress was run here. See `docs/unified-controller-recipe.md`.

## 2026-12-26 — final7 task146: unified controller recipe default-enabled; console-tuned absorbed

Controller recipe and the legacy console-tuned preset are now one default path for q4native
262k. `NINFER_CONTROLLER_RECIPE` unset = gate default: q4native auto-enabled, precision/e2 keep
old defaults; explicit 1 = old all-variant behavior, 0 = off. The q4native recipe now carries the
console-tuned extra flags (UPLOAD_ARENA_LEASE=1, MTP_RESIDENT_EXPERTS=2, MTP graph flags when
mtp, PREFILL_KEEP_TAIL_CAPTURE=1, HOST_LEG_GRAPH_BATCH=C, active concurrency=C, token-fast for
C>=2, TIER_PLE=1, DFLASH2_PACK_GRAPH=1), plus its own measured profile (C1/2/4/8 ×
auto/performance/stable). Auto-safe ports the console NVML tiers to cudaMemGetInfo:
heavy=vision|DFlash2 → full<24300, light<22750; near>=22000 → C4 EC14800 final stable-EC
(initial EC14500 → intermediate EC14000; see follow-ups above)/C1-C2 EC14900,
state1; low → EC14000/state1; chunk4096+ALLOW_BIG kept; QSA stream slots are auto/unset (see
follow-up 2 above); state1 grows
dynamically. The unified recipe itself does not set NINFER_EXPERT_PROFILE: without a profile env
the hot-set is dynamic bootstrap→learning→profiled (`dynamic=true`, phase=learning); console
default later loads q4_expert_profile (fixed-env, `dynamic=false`, see follow-up above) and
legacy fixed profile remains via NINFER_CONSOLE_TUNED=1 (console forces recipe=0).
`/control/state.recipe` now exposes gate,
default_enabled, unified, auto_safe(_tier/_heavy/_free_mib), dynamic, mtp_backend.
Console HTML: default recipe gate auto (no env), optional on/off select; old tuned checkbox is
legacy opt-in default off; old localStorage forced-tuned migrates off; recipe auto-safe/dynamic
status shown. Unified default also restores DFlash2 k12 draft default for q4native 262k when
`--draft-tokens` is not explicit. Verified: fresh live default launch gate=default, enabled/
applied unified, auto_safe=near (free23036, initial EC14500 with then-pinned QSA49152/state1,
39 env defaults; QSA is auto since follow-up 2),
dynamic=true phase=learning (no env lock; before the console fixed-profile default change);
short 737-token prompt decode 61.8-64.6 tok/s,
PPL `1441 0.161607 1.175399`, q4native 24id baseline exact. See
`docs/unified-controller-recipe.md`.

## 2026-12-26 — final7 task145: WDDM pressure recovery + exception-safe recapture

A 147k-token prefill hit WDDM low (free 635MiB): expert pool shrank 14463→13950,
static_host_seats=replanned, graphs=eager (recapture disabled) and the pool never regrew; following
decode dropped to 10 tok/s (host-heavy eager) although short prompts stayed ~80. Root fixes:
EngineCore saves the pre-pressure baseline (pool, QSA slots/window, static seats, graph state) and
restores it through the idle contract in pool→QSA→graph order (backoff on busy/failure; no
permanent one-way disable). Static replan recapture now rebuilds repivot and the QSA host-tier
window is cleared at idle before capture (`drop_window_mappings`: flush/reset/pending=false/
publish/epoch++), so the capture dry-run no longer evicts a full window → no
wait_window_release/captureInvalid. Capture exceptions return KV execution-row leases/address
spaces and abort PLE/capture flags (prevents worker-death/503). QSA pressure target is
min(observed baseline, pressure target from construction baseline): console 28332→24576 (not
14166), window 32768 not halved by WDDM; recovery_pending gates trade/growth.
GPU: `forced_wddm_2` PASS — shrink and release regrow both `graphs=recaptured`, 5 recaptures, 0
failures/fatal, after0/after1 HTTP200, decode 60.0 before / 51.6 after0 / 58.8 after1 tok/s,
53/53 finish rounds graph=1. `wddm_147k` PASS — 146,711 prompt tokens: shrink free635.7→pool
13950 with `graphs=recaptured`, recovery pool14464 + QSA28332, recovery_pending=false,
pool_restores1/qsa_restores1, 7 recaptures, 0 failures, no 503, 85/85 finish rounds graph=1,
decode60.8 before /62.3 after release /67.5 after. (graph_restores counter is dedicated fallback
only; the successful recaptures occurred inside pool/QSA restore paths.) Long-prompt pre-trade
remains a follow-up pending measured free traces. See `docs/wddm-pressure-recovery.md`.

## 2026-12-26 — final7 task144: branch specialization is design; accepted numeric contract; perf-preserving fixes only

Hash-drift investigation concluded: merged-rectangle prefill vs single-lane prefill choose
different optimized kernels and differ in low bits at pos0 (margin median1.25, min1 BF16 ulp),
flipping greedy near-ties and cascading through DFlash; 24id/PPL exact, no arithmetic error.
Merged prefill is 20.7% faster prefill (TTFT 1.263 vs1.527s), so it stays. Cross-round token-hash
gates must pin the prefill decomposition (merge on/off); branch-specialized numeric differences
are an accepted contract. Kept performance-positive/true fixes: GDN C per-column FP32 conv
epilogue (C4 aggregate +2.2%), GDN record compose A (C1 spec decode +25.7%, total −19.5%),
QSA D=64 splits (Q52 −16.7%, Q13 −12.9%; mid-width small cost), attention input T49..64
(T52 −10.7%, T64 −6.4%), Q5 linear_add FP32 residual rounding (26-boundary oracle). Reverted
performance-losing branch flattening: GDN U (24id changed), attention T65..128 (T104 +19.5%),
router T1 (restored Vector; 24id old baseline restored) and T33..64, HC mix T1..32 (−15% C1 graph).
routed_swiglu plan and Q5 route tables untouched. Final 24id old baseline and PPL
`1441 0.161607 1.175399`. See `docs/task144-numeric-contract-and-performance.md`.

## 2026-12-26 — final7 task143: short v1 fallback, meaningful prefill merge, drift boundary

Default-on additions: short prompt now skips waiting for a slow v1 299MB fallback and cold
prefills (long prefixes still wait); abandoned fetches finalize/migrate in background; lazy
prefetch starts only after local-miss admission. Prefill merge now uses the same all-lane,
boundary-clamped candidate counts as the executor; fit gates advance_prefill_batch; KEEP tail
capture is preserved. F fit-gate (KEEP1, tuned C4, 26,771 prompt tokens): **67.5% merged tokens**,
lanes {2:3,3:3,4:2}, width1024 passes; repeat prefix **903/910 (99.2%) 82.7ms** unchanged; TTFT
near old baseline; continuous batching normal; WDDM0; 24id/PPL baseline match. Hash drift
root boundary: C1 serial stable; C4/C2 concurrent drifts even all features off; active=1 stable
with state grow to4 — likely multi-row MoE/GEMM/attention reduction, not state slots/DFlash/
graph/cache/sampling. See `docs/task143-v1-fallback-prefill-merge-drift.md`.

## 2026-12-25 — final7 task142: v1 fallback local reuse + v1→v2 migration

Restored external prefixes are now imported as `LongAnchor` and their private carried points
survive `prepare_source()`, so the 302-token prefix enters the local owner/index. After a
successful v1 fallback with usable suffix, the restored state is asynchronously migrated to v2
shards. Submit no longer unconditionally starts an external fetch; the first admission with no
local candidate starts prefetch on the worker, while local hits avoid the 299MB fetch entirely.
Live (default-on, graph ON): same old 309-token v1 prompt: request1 5.4s (v1 fallback299MB,
`migrate v1->v2`), request2 **120ms**, request3 **96.3ms** local 302/309 checkpoint; graph
recaptured after3 grows, WDDM0, health ok. Release refreshed; live console87508 engine87476.
Residual: first old-v1 hit still ~5s once; later hits local/v2. See
`docs/task142-local-reuse-and-v1-migration.md`.

## 2026-12-25 — final7 task141: graph recapture restored; local-hit admission fixed; old-v1 fallback still slow

`Program::recapture_decode_graphs_for_memory()` now rebuilds the host-leg pivot allocation before
capture (and again after dry-run seat churn), does not flip loop bypass during recapture, and
limits capture to free state slots with an exception-safe guard. QSA resize / StateImage grow now
recapture instead of permanently disabling graphs. Graph-ON default C4 startup: three grows,
three successful recaptures, ready; short-chat decode 74–112 tok/s with all DFlash2 finish rounds
graph=1; WDDM0; 24id/PPL/tail shrink unchanged. Manual 2→1→4 shrink/grow recaptures succeed.
Local-checkpoint admission now rechecks every 20ms during pending prefetch and never defers when
a checkpoint candidate is usable; host tests cover local hit + pending external fetch.
Residual: a pre-existing 309-token prompt stored only in old v1 LMCache still takes ~4.8s TTFT
every repeat (v2 primary miss → v1 299MB whole-object fallback; v1 read itself is enabled). The
local 302-token checkpoint generated from that restore is not selected on the next request;
fast local reuse / v1→v2 migration for previously cached prompts remains open. See
`docs/graph-recovery-startup-recapture.md` and task140 caveats.

## 2026-12-25 — final7 task140: default-on live started; graph-eager and old-v1-fallback caveats

Default-on startup was verified with graphs ON after adding a safe fallback: after QSA idle
resize/state-image grow the invalidated host-leg pivot partition no longer triggers a crashing
graph recapture; the engine permanently stays eager (decode ~21–24 tok/s vs ~65 with graphs).
Also a 309-token prompt present only in old v1 LMCache took ~4.8s TTFT: v2 primary miss fell
back to the 299MB whole object before the local checkpoint was used. New fresh prompts use v2
(task139 C4 warm 4/4 cache hits 0.21–1.05s, peak4, WDDM0; C2 peak2). 24id/PPL baseline match,
tail shrink C→1→min(2,C) 200. Other default-path fixes: full-prompt v2 records no longer
overwrite suffix captures, v1 fallback connections=C, C*C connection pool + per-request header
lease, tuned C2..C4 (EC14500 for C4), state staging reserve margin, capture-decision guard.
Live running default-on: console87508 engine54328, health ok, state base4/active8, WDDM0,
LMCache attached/auto; caveats documented in `docs/task140-default-on-live-caveats.md`.

## 2026-12-25 — final7 task139: default-on state-image elasticity, LMCache v2, async prefetch

The env-gated experiment is now the default: `NINFER_STATE_IMAGE_SLOT_MAJOR` is gone; QSA tail
max reservation, slot-major VMM StateImage, dynamic grow/shrink, admission-pre demand and
LMCache v2 are active for supported models. Legacy layer-major state-image persistent block is
no longer allocated (host metadata preserved; Device reservation includes VMM bytes). LMCache
v2 is default; old v1 whole-object entries are read via a second v1 Bridge with C connections;
full-prompt records cannot overwrite usable shorter captures. New async checkpoint prefetch
starts LMCache work at submission (cache/workers = max_concurrency C, dedupe, ready tickets,
independent leases), removing blocking fetch from admission. C is taken from
--max-concurrency (no hardcoded4): C×C connections, per-request header lease, parts≤connections/C,
and tuned memory preset applies to C2..C4 (C4 near EC14500 for WDDM headroom; C2 14900).
Final default gates: C4 warm burst 4/4 prefix hits TTFT 1.05/1.05/0.21/1.05s, peak4, WDDM0,
no fallback/retry/publish-skip; C4 cold burst peak3 (prefetch startup fill) TTFT
5.24/7.44/6.34/3.09s. C2 peak2 both rounds, warm 0.36/0.19s. 24id/PPL baseline match; tail
shrink base4→1→2 all200. Residual: C4 cold peak3 vs warm4; old path no longer selectable for
old-vs-new hash comparison (known cross-round drift; same-sequence comparisons matched before
default switch; 24id/PPL match); streamed fill still on worker at import; prefetch count-bound
not byte-bound; v2 per-pass shard not per-lane (checkpoint image is lane-agnostic).
See `docs/task139-default-state-image-and-lmcache-v2.md`.

## 2026-12-25 — final7 task138: generic StateImage elasticity + LMCache v2 opt-in shards

Generic (all model families, no Qwen4 constants) StateImage slot-major runtime elasticity and
an opt-in LMCache v2 state-shard path are included; **both are opt-in** via
`NINFER_STATE_IMAGE_SLOT_MAJOR=1`; default remains the old layer-major state1 path. Implemented:
descriptor/VMM arena, slot-major StateImageDevicePool/LinearAttention/DFlash local, explicit
slot strides through GDN conv/recurrent/replay-fold/hidden scatter/all fused quantization paths,
dynamic StateImageStore tail free slots, idle resize executor, admission-pre controller grow
with QSA→expert trade and WDDM staging reserve, operator resize route, plus LMCache v2 per-pass
shards, KV-only fill (no duplicate state fetch), correct prefetch-hit parsing and retries.
Measured opt-in 4×2k burst: state 299.6MB → 142.0MB/shard; TTFT burst0 6.63/3.32/6.63/6.63s,
burst1 5.33/8.46/8.46/8.46s; peak running4; no WDDM/retry/publish-skip; auto grow to base4/
active8 with QSA trade; tail shrink 4→1→2 passed. Limits: opt-in not default; v1 LMCache entries
not read in v2; v2 shards are per state pass not per lane; burst1 TTFT is queue_wait dominated
(6.72s) by worker admission/prefill serialization; final old-bounded/24id/PPL/tail reruns
after the last fixes remain follow-ups. LMCache restore/prefix reuse/TTFT stay enabled.
See `docs/task138-state-image-elasticity-and-lmcache-v2.md`.

## 2026-12-25 — final7 correction (task137): restore LMCache/TTFT/prefix reuse; state images stay controller-owned

The temporary task136 trade (disabling LMCache state restore and fixing state slots=2) was
rejected because LMCache, TTFT optimization and prefix reuse are existing capabilities that must
not be lost. The tuned preset is reverted to state slots=1 with `NINFER_LMCACHE_RESTORE` auto
enabled. Live verification: `lmcache mode=attached/policy=auto`; a 309-token prompt took
**TTFT 565 ms → 114 ms → 90.9 ms** on repeats with **302/309 cached tokens (97.7%)**; LOOP loaded
bypass/T2 max2, k12, Finish graph +636.6 MiB/allowance640, WDDM not active, health ok. State-image
elasticity remains task39: startup reserves max-C address space; controller commits more physical
state images from expert/QSA pool bytes under queue pressure and returns them when idle, with
LMCache concurrent-safe restore, prefix reuse and TTFT as acceptance gates (LMCache must stay on).
The bounded prefill-hold scheduler fix from task136 remains in source. See
`docs/task137-lmcache-restore-restored.md`.

## 2026-12-25 — final7 concurrency correction (task136): real prefill/decode lanes on 262k/C4

- **Root cause:** the tuned preset / q4native default allocated only **one physical StateImage**
  (`NINFER_STATE_IMAGE_DEVICE_SLOTS=1`). Even with `max_concurrency=4` and controller
  `active_concurrency=4`, admission reported `state_slots=1 ... held state 1/1`; all other
  sessions waited and prefills ran strictly serially. A second stall (50 s boundary wait with
  `rem7` unchanged / `tx_busy`) came from the prefill hold being open-ended while pending; a
  third (state2/3 only) was LMCache whole-state restore: 149 MB state fetches repeated for each
  request, 50–98 s bursts with one lane running.
- **Fix:** prefill hold is bounded to the merge window; near-memory 262k/C4 tuned runs now use
  **2 physical state images**; for multi-image tuned scenes `NINFER_LMCACHE_RESTORE=0` (LMCache
  state restore was serialising; local prefix/checkpoint reuse and controller remain; one-image
  low-memory scenes keep old auto restore). Low-memory 1-image branch and healthy 4-image branch
  keep their geometry. LMCache restore for concurrent images remains future work.
- **Measured:** four distinct ~1.5–2k-token prompts: old 1-image serial **5.7 s, max_running=1**;
  new 2-image config **4.63 s**, `running=2/prefilling=1/waiting=2`, all 200, TTFT
  0.86/2.1/3.3/4.4 s. 3 images no WDDM but max_running still 2; 4 images + LOOP/graph causes
  WDDM shrink (free 486 MiB) and is not default. Final live: 2 state images, k12, LOOP loaded
  bypass/T2 max2, Finish graph 605.1 MiB/allowance640, no WDDM enter/shrink, free ~960 MiB,
  LMCache local/restore off, health ok. See `docs/task136-concurrency-prefill-decode-scheduling.md`.
- **Limit stated:** two lanes are genuinely concurrent; configured C4 has two further sessions
  queue behind the two physical slots until a memory-safe four-image (or LMCache-restore-safe)
  path is validated.

## 2026-12-25 — final7 live correction (task135): DFlash2 long-context draft back to k12 + decode curve basis

- The live launcher had been passing an explicit `--draft-tokens 4`, so the console's tuned q4native
  262k/C4 default (`cap_console_draft_tokens`, k12) correctly did not override it. The launcher now
  omits the flag; the new live launch command contains `--draft-tokens 12` and the engine log
  reports `draft_tokens 12`.
- Same-build k4→k12 bench: C1 decode **132.6→145.5 tok/s**, C4 decode **79.6→124.3 tok/s**
  (+56%), C4 total 9.420→9.284 s. C1 short-4K prefill is lower with k12 (1667 vs 1987 tok/s), but
  task50's long-context measurement established k12 as the 262k tuned default (k4/k6 were slower).
- Curve clarification: the console line is **service-interval wall average** (`Δcommitted_decode_
  tokens/Δwall`, idle/prefill wait included), not request active-work speed. A 128-token live
  request after restart completed in 0.83 s (~150+ active tok/s) while the 5 s wall curve fell to
  ~25 tok/s in the following idle samples; the 1 s peak was 101 tok/s. The chart's left/right axes
  are independent, so scale flattening is fixed; compare a request's active speed in the "最近完成
  请求" line, not directly with the idle-inclusive curve.
- Live after correction: console PID 73592, engine PID 74888, k12, Loop loaded/bypass T1 max2,
  Finish graph captured +620.0 MiB/allowance640, WDDM active=false/shrinks=0, health ok. See
  `docs/task135-k12-draft-default-and-decode-curve.md`.

## 2026-12-25 — final7 update (task134): LOOP auto-load/runtime switch + console dashboard rework

Source code HEAD: **`ce9230177`** (docs commit follows). This update is applied in place to
final7; the release binaries and `console/console.html` were refreshed.

- **LOOP no longer needs a startup env recipe.** The engine auto-discovers a looped adapter beside
  the artifact (`looped/` or `../loop/<family-prefix>`; explicit `NINFER_LOOP_ADAPTER` still wins),
  loads it with `bypass=true` (stock T=1) and defaults planned capacity to **T=2** (`PASSES=2`,
  `MAX_PASSES=2`). The `NINFER_LOOP_EXPERIMENT` gate is removed. `/control/loop` switches
  off/auto/t2 from the top bar after startup. T3 requires an explicit MAX_PASSES=3 and is not the
  memory-safe default on 262k/C4 (x3 KV/state would push WDDM).
- **DFlash2 × LOOP correctness.** T2 under DFlash2 now releases the T1 captured graph on bypass
  change and routes decode to the ordinary loop-capable body (draft disabled) because verify lacks
  per-pass bindings. Live tuned 262k/C4, no loop env: loaded=true/bypass=true/max2, capture +605.1
  MiB, no WDDM enter/shrink, free ≈1.15 GiB; T1/off hash equal and T2 hash different (HTTP 200);
  T2 ~30 tok/s vs T1 ~200 tok/s, and decode stays eager after switching off until restart. T1
  baseline 24-id/PPL unchanged.
- **Console UI:** LOOP select enabled from live state with no env text; decode/prefill cards show
  compact numbers (full definitions on hover); model page has **one performance chart with separate
  left decode (tok/s) and right prefill (tok/s) axes** (synthetic check 0–100 vs 0–2000 both lines
  visible) and a shorter auxiliary chart. Global page now keeps only cluster/GPU/matrix/alerts/
  LMCache/launch/DSV41; Recipe/Hot-set/WDDM, latest request, curves, cache, policy and logs live
  on the 模型页. Tests and headless screenshots pass; full details:
  `docs/task134-console-loop-and-dashboard.md`.
- Final exe hashes/live PIDs are in `manifest.json` task134 block; build/tests rc0.

## 2026-12-25 — final7 in-place update (task132/133): controller-owned dynamic memory + generic graph capability defaults

Runtime/source HEAD: **`a8624ce79`** (docs commit follows). Final7 updated in place; exes rebuilt
from that source at 2026-12-25 13:51 +08. This release has **no env feature switches**: controller
and engine decide; the historical env names are only explicit `=0` experiment opt-outs. Console
and recipe defaults were cleared (no `NINFER_WDDM_STATIC_REPLAN` or DFlash2 graph env list).

### Controller dynamic memory (default on)

- Expert pool: real VMM ceiling in ParamBus; WDDM pressure fed to `SlowPoolDial`; Auto/Performance
  grow on miss cost, Stable never grows; pressure blocks/cancels growth. Static-seat shrink/grow
  replan is default for all static-host-seat models. `ExpertCache::wait_for_progress(nullptr)`
  releases landed per-slab leases; in-flight leases defer and retry without bypassing the safety
  check. First static replan falls back to eager decode (documented).
- Prefill host-alias signal drives a memory trade: auto/performance, no pressure, free above the
  governor high mark and positive alias excess → park QSA stream-slot reduction → on ack use the
  measured freed slot bytes → allow the existing +512 MiB pool step. No fixed EC/QSA recipe.
- QSA host tier is runtime-resizable: pinned mapped window rebuild (`resize_window`, retain
  prefix, flush evicted blocks, rollback on failure) and device-state resize (`resize_capacity`),
  through the engine idle executor; WDDM pressure/mode changes park targets. Forced-pressure
  evidence: 49152→32768 slots, window 131072→65536, **+348 MiB free**, baseline token hashes and
  acceptance exact. QSA window policy (not the old 524288 env) owns the cap.
- GPU gates: shrink 14800→13776, release→grow 13776→14288 with lease retry 1/20, 2/20; hash all
  equal, det PASS. Graph-captured shrink succeeds after the lease fix (deferred=0, 180
  request_done hashes stable). 24-id/PPL exact.

### Graph base capabilities (default on for every supported backend)

- DFlash2 Finish graph, six placement/doorbell/pool services, node fuse, batch1-only capture and
  MTP merged Round graph are engine/controller defaults (not a q4native/tuned list; explicit `=0`
  opts out). `pool_admit_kernel` now evicts the lowest non-routed id to match eager seats; this
  restored host_routes 9329→8832 and C1 prefill +2.9%, acceptance unchanged.
- Natural serve without graph env: q4native C1 wall **1.938 vs eager 2.111 s (−8.2%)**; C4
  **7.081 vs 7.796 s (−9.2%)**; hashes/acceptance/serial-control identical. MTP Round captures
  with no env, hashes exact. Capture C1 546–553 MiB / C4 497–507 MiB (allowance 640); no WDDM
  entry in final natural runs.
- Residual (not hidden): C4 warmed bench under universal defaults **9.616 s vs eager
  9.257/9.342 s (+3–4%)**, whereas tuned-only batch1 C4 was parity (+0.7%); C1 bench wins
  (2.644 vs 2.703 s). Precision qwen4_35b_a3b still lacks host-leg/static-placement/full-pin/
  profile prerequisites for Finish capture; outputs unchanged. `HOST_LEG_GRAPH` was not globally
  defaulted.

### Prefill conclusion and rejected work

First-chunk cost is PCIe host-alias reads (host_routes 26.6% vs ~10% steady; upload-src ssd=0;
host fill ~30 ms), not SSD/host fill; 16K steady chunk ~1.0 s. Static EC17000 is not the answer:
the controller aliases memory from QSA slots only under its measured conditions. Host union
prewarm, wide merged route-pipeline, q4native skip-host-fill, shared-expert early scheduling,
coarse repivot restore and existing `restore_seat_state` rollback were all rejected (no gain or
acceptance change); source contains only the validated changes.

### Final gate

Build rc0 for ninfer/ninfer-serve/ninfer-perplexity/ninfer_bench + five unit tests
(`controller recipe: ok`, `controller split pool: all checks passed`, `layer capture defaults: ok`,
`QSA stream host tier: PASS`, `QSA stream runtime resize: PASS`). Clean-env 24-id/PPL rc0:
q4native 24-id `760 1156 682 8194 … 33`, PPL `overall 1441 0.161607 1.175399`; precision 24-id
`760 1156 369 30506 … 33`, PPL 0.163670/1.177825; e2 PPL 0.161579/1.175366. Full details:
`docs/task133-controller-base-capabilities-release.md`.

## 2026-12-25 — final7 in-place update (task126/127/128): DFlash2 Finish graph teardown/capture/perf fixes, live restart, performance handover + Strata v0.2.42 evidence

Runtime/source HEAD: **`e02f46a5f7e9aaaa5a6346e057c76c0971c30720`** (task126 on task122
`583ae275d` / task119 `ea7f85bfc` / task117 `6d8d0f6bd` / task121 `3abdb657f` / task116 `3e98e1641`);
prior final7 manifest `5c620791…bd234f`. Final7 updated in place; exes rebuilt at 2026-12-25
08:36:28–46 +08 (only task126 graph teardown/capture/perf changes beyond task122; no live
Finish graph). Docs commit follows.

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,441,152 | 08:36:28 | `6ad98b78fc23311f4cf0e3dd903b5498481fcc411fa4581488c59286f88565da` |
| `ninfer-serve.exe` | 469,217,280 | 08:36:37 | `5b093ab2f4bf9cfcb5fdffc72aa67062cd2ae3241ac755d9d74e7246894b4e4f` |
| `ninfer-perplexity.exe` | 465,543,168 | 08:36:42 | `5de1c0972a17dc112cb49c494c00a9384c3f63ba01d9d292694badc4b02ee1cb` |
| `ninfer_bench.exe` | 466,798,592 | 08:36:46 | `86fd95de489028e7bf371bab70db4f73c509c56602613ec6abca08c89e272803` |

### Task126 — DFlash2 target-only Finish graph: fixes and decision

- **Teardown 0xC0000005 root cause/fix:** `CpuDoorbellRuntime` graph/seat-upload workers had no
  stop/join and held raw ExpertStream/Program pointers; Program was destroyed while workers lived.
  Added stop/join, pointer clearing/reset; ModelInstance destructor shuts workers down before
  member destruction. All C1/C4 graph bench arms now rc0; graceful server CTRL_BREAK graph k3
  rc0 (accepted142/339), versus all 11 task123 graph arms crashing after JSON.
- **Capture allowance fix:** previously charged 392 MiB; actual Finish topology is one executable
  per batch and measured up to 695 MiB C4 /742 C8. New DFlash2 budget `640+32*(B-1)` → C1 640,
  C2 672, C4 736, C8 864 MiB. Final captured C1 472.6 / C2 316.4 / C4k1 588.3 / C8 764.0 MiB
  (margins 167.4/355.6/147.7/100.0); C8 used test-only state slots8 and is not normal release.
- **Why graph was slower:** Finish uses old device-only `spec_verify_place` admit/seat/upload
  path, not task116's wide-step seat-window/route-union eager path. `spec_verify_device_prepare`
  once/round did 40×3 H2D + 40 `cudaStreamSynchronize(nullptr)`, `ensure()` for all ~40 streams
  O(streams²), graph-only handoff→PLE sync/pre_pin_qsa_verify, and per-layer upload side-stream
  sync. Profile count is not per-k (C1 one topology/6 profiles; C4 four/24).
- **Partial performance fix:** persistent pinned staging, batched H2D/one sync, single ensure +
  cheap rebase; prepare ~2.95–3.04→~1.27–1.45 ms, ensure ~1.94→0.21 ms. C1 k3 graph 103.09→109.28
  tok/s (eager 114.51), gap -9.1%→~-4.6%; still not enough. Task126 final: C1 bench k1/k2 win
  (+3.3/+2.6%), k3–k7 lose 2.8–4.6%; natural C1 server wins 5/7 decode (all seven hashes exact;
  k4 −5.3%); C4 bench loses every k (−7.7..−19.8%, k5–7 partial capture); C4 deterministic
  harness missing. **Decision: keep DFlash2 Finish graph OFF for final7/live — six graph envs
  unset, no --eager.**
- **Residual:** e2 24-id first task126 invocation transient `0xC0000005` after output; two
  clean reruns exact IDs. Task127 post-rebuild gate was clean rc0 on all three variants.
  `decode_graph_test` link failure (`ninfer_layer_gpu_report`) remains; C4 concurrent harness
  nondeterminism remains; C8 test-only state slots. Full root-cause/validation reports included:
  [task126-REPORT.md](task126-REPORT.md), [task126-IMPLEMENTATION_AND_VALIDATION.md](task126-IMPLEMENTATION_AND_VALIDATION.md).

### Task127 deployment / gates / live state

- Gates on rebuilt exes: q4native/precision/e2 **24-id/PPL exact** (q4native 1441
  0.161607/1.175399; precision 0.163670/1.177825; e2 0.161579/1.175366; guard min14802.6 MiB,
  killed=false, 93.9 s); console loop/state/env, sidecar8, recipe, inline3 pass. Live sanity:
  `/health` ok, chat `OK`, tuned preset applied 43 env (EC14900), `[pack-graph] captured seq=0
  rows=8`, **0 `[pf-mirror]` lines**; no Finish graph envs/flag, no WDDM enter in this launch.
- Release now **82 files**, docs22 (added task126 audit/implementation, task129 Strata report and
  preflight, task128 handover); manifest SHA-256
  **`5a712bd43000df13e52237fa639161a69ea57d87211feea36976f6f4411c7796`**. DSV41 artifacts
  unchanged (`fa5bddd5…3c1470`, `5ce38777…ba22`). Previous final7 backup at
  `.temp/release_final/final7_pre119_backup`; final5/final6 absent at task119 start.
- **Live service left running:** console http://127.0.0.1:8099/ PID **18940** (unchanged);
  engine http://127.0.0.1:11438/ PID **72504**, restarted 08:39:04 +08, ready 08:39:14. Same
  abliterated model, 262144/C4/prefill4096/rk4v4, `--vision --spec dflash2 --draft-tokens 4`,
  controller auto/tuned 43 env/no `--no-cuda-graph`, **DFlash2 Finish graph OFF**; health ok;
  sanity chat OK; pack capture rows8; no pf-mirror lines. Log
  `.temp/task119/final7-live-engine2.log` (new 08:39 segment).
- **Task128 performance handover:** [handoff-performance-2026-12-25.md](handoff-performance-2026-12-25.md)
  — current state/artifact/PIDs, measured baselines (DFlash2 k4 curves, no-spec, canonical185
  context caveat), task126 root cause/fix/results, memory math/full-residency, prioritized
  roadmap P0–P4 for simultaneous target+draft graph (Finish target-only, full-round only after
  host syncs/PLE/mask/handoff fixed, MTP six-env tuned spec graph), success criteria/gates,
  commands/evidence, risks/non-claims.
- **Strata v0.2.42 same-model comparison (task129; external, not our release):** report
  [strata-v0.2.42-qwen4-abliterated-REPORT.md](strata-v0.2.42-qwen4-abliterated-REPORT.md)
  (preflight linked copy). C4+vision: 7690/10240 experts (75.1%) VRAM, NOT fully resident,
  prefill7757.2 tok/s/lane, steady decode62.7/lane agg237.8, wall175.92 s; C1+vision:
  9255/10240 (90.4%), prefill7704.3, decode129.9, wall34.548 s; C4 no-vision: 7760 slots,
  prefill7537.7, decode61.9/agg231.0, wall182.452 s. Vision is CPU/RAM in Strata (enabled, no
  image sent); all10240 experts need 32 GB; PLE lock error1314 used touching-pages fallback;
  no service/default/release change by task129. No Strata/NInfer parity claim.

### Limits / non-claims

- Finish graph not shipped default/live; task126 fixes teardown/capture and reduces graph cost
  but still loses C4 every k and C1 bench k3–k7. Full-round graph, MTP graph default, QSA
  own-KV/offload, wider graph defaults, and canonical Strata parity are not claimed. Task126 e2
  transient exit crash is recorded, not fixed; C4 exactness harness remains nondeterministic.
- DFlash2 k4 single-rep choice, old IQ4_NL token embed/widened MTP Q5_K/old base DFlash2 pack,
  live long-vision samples single-run, task119/122 artifact caveats and DSV41 task108/110
  non-claims carry forward. No new canonical benchmark; task119 long-vision numbers were taken
  on task119 exes, not re-labelled for task126. Finish/forward roadmap items are proposals until
  gated; task128 handover states them as such.

## 2026-12-25 — final7 in-place update (task122): pf-mirror diagnostic log gate + graph-scope display, live restart

Runtime code HEAD: **`583ae275de13ba02a305ba7299ed7910b45c0b39`** (task122 on task119
`ea7f85bfc` / task117 `6d8d0f6bd` / task121 `3abdb657f` / task116 `3e98e1641`). Final7 updated
in place; previous final7 manifest SHA `e8b2adb8…9224c`. Four exes rebuilt at 2026-12-25
07:19:21–40 +08 (only expert_stream diagnostic gate changed; task122 also updates console HTML
and a test):

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,439,616 | 07:19:21 | `66cb79c45435cf8ffdce0ff3f20d02136e4262b6281c4908d87d319b791fa54c` |
| `ninfer-serve.exe` | 469,215,744 | 07:19:31 | `6c39db3520359332d181394ee4c9c47379274403988f8ba3e827f3b992a0f3b1` |
| `ninfer-perplexity.exe` | 465,541,120 | 07:19:36 | `665b4d35134113a20e3777c2c86bd0949a86e63040529fabdc5b0bc9dab1422d` |
| `ninfer_bench.exe` | 466,797,056 | 07:19:40 | `50d66d2a877900c22b56a3a92a5083e4b932662e33966587b5487cfa0e1f0b90` |

### Changes in task122

- **[pf-mirror] summary is opt-in** (`ExpertStream::gh1_report`): previously printed the
  `[pf-mirror] banks=...` summary every 8 calls on every run. Now default **off**; enable with
  `NINFER_PF_MIRROR_LOG=1` (any non-empty value except `0`), with `NINFER_PF_MIRROR_LOG_EVERY`
  default `64` and `NINFER_PF_MIRROR_LOG_MIN_MS` default `1000` (`0` disables the time gate).
  `sync_slot_mirror(stream)` synchronization remains unconditional and unchanged; disabling the
  summary only skips counter read-backs and the print. No arithmetic/default change.
- **Console graph display explains scopes**: `renderInstanceLive()` now routes both graph cells
  through `engineGraphDisplayFromInfo()` and reads
  `/monitor/info.configuration["speculative.backend"]`:
  DFlash2 + `engine.cuda_graph=false` → whole-step target/spec eager while the separate
  DFlash2 pack-block draft graph is default-on (`NINFER_DFLASH2_PACK_GRAPH=1`; `=0` debug opt-out);
  MTP + false → MTP target/spec eager and MTP verify+accept graph experimental/old tuned
  mtp-only; MTP + true → experimental MTP spec graph; no-spec/unknown keeps the old wording
  (backend in detail where published). Page never adds `--no-cuda-graph`. Display only.
- **Tests/docs included**: `test_console_control_state.mjs` extended for DFlash2/MTP/no-spec/
  missing-backend explanatory text and helper use; `tools/console/README.md` updated;
  `docs/task122-pfmirror-gate-and-graph-display.md` added to release docs;
  `console/test_console_control_state.mjs` now packaged in `console/`.

### Final7 task122 gates/sanity

- **24-id/PPL all exact** after rebuild (q4native/precision/e2; guard min_free15162.4 MiB,
  killed=false, 94.4 s): q4native `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`;
  e2 `1441 0.161579 1.175366`.
- **Console/unit:** loop/state/env OK (task122 control-state graph-scope assertions pass);
  sidecar8 OK; recipe `controller recipe: ok`; inline syntax3 OK.
- **Live sanity after restart:** `/health` → `{"status":"ok"}`; quick chat `OK`; page HTTP200
  contains task122 `engineGraphDisplayFromInfo`; new launch log has **0** `[pf-mirror]` lines;
  tuned preset applied 43 env (`NINFER_EXPERT_CACHE_MB=14900`); `[pack-graph] captured seq=0
  rows=8`; no DFlash2 Finish graph enabled.
- **Package:** final7 now **77 files**, docs17 (added task122 report), console has
  `test_console_control_state.mjs`; manifest SHA-256
  `5c6207912812681216c746cb6da3ccc2faddd26f1854177776b2889ba1bd234f`. Task122 manifest records
  prior final7 manifest `e8b2adb8…9224c`. DSV41 artifacts unchanged. final7 pre-task119 backup
  remains in `.temp/release_final/final7_pre119_backup`; final5/final6 absent at task119 start.
- **Live service (left running):** console **http://127.0.0.1:8099/** PID **18940** (unchanged);
  engine **http://127.0.0.1:11438/** PID **76608**. Stopped old engine PID 78764 through
  `/api/launch/stop`; relaunched 07:22:08 +08, engine ready 07:22:19. Same abliterated model,
  `--max-context 262144 --max-concurrency 4 --prefill-chunk 4096 --kv-dtype rk4v4 --vision
  --spec dflash2 --draft-tokens 4 --controller-mode auto --kv-capacity auto
  --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking --default-max-tokens 32768`,
  `NINFER_CONSOLE_TUNED=1` (43 env vars), no `--no-cuda-graph`. Log
  `.temp/task119/final7-live-engine2.log` (new launch segment, no pf-mirror lines). Health ok;
  running/alive true; DFlash2 Finish graph NOT enabled. Long vision-on 76k/90k results and
  task119 artifact hashes carry forward (task122 exes differ only in the diagnostic log gate;
  the long/vision measurements were taken on task119 exes and are not re-labelled as new).
- **Limits:** task122 is logging/display only; no arithmetic/default/perf change and no new
  canonical benchmark. Prior final7/task119/task117 limits carry forward. This task122 notes
  update is docs/console/release only; task122 did not enable Finish graph or alter DSV41.

## 2026-12-25 — final7 in-place update (task119): task116 wide-verify fix, task121 short console copy, abliterated UD-Q4_K_M + DFlash2 k4 live

Runtime/source HEAD (before the final docs commit): **`ea7f85bfcedfcb0eda30c60332d39f0342f84dae`**
(task119 tuned-gate console fix on top of task117 converter `6d8d0f6bd`, task121 console.html
`3abdb657f`, task116 `3e98e1641`); final7 exes were rebuilt from task116 source at 2026-12-24
23:39:29–45 +08 (and are the binaries for all gates below). Final7 directory was updated **in place** under user
authorization; previous final7 manifest SHA-256 `67a18f6c…5637` (backup in repo `.temp/release_final/
final7_pre119_backup`). Final5/final6 were already absent from R: at task119 start and were not
touched. Runtime exes:

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,592 | 23:39:29 | `cb342dcdc5f0415a3644b1c74175cb52e9fb647852a5afb218164492d26cee8a` |
| `ninfer-serve.exe` | 469,215,232 | 23:39:36 | `a23c178173f66f4307b5db624d9e165e38762ca15366139ef5069288cba5d6de` |
| `ninfer-perplexity.exe` | 465,540,608 | 23:39:41 | `fb5f8bc07247eaf49b603f25871c2daf323aabb59208513ef86a69a6c5212fbb` |
| `ninfer_bench.exe` | 466,796,032 | 23:39:45 | `0cad5f656c5cd4cb09a51b3b9c733c9033e6a0da01fd3db089372af485f1aa5d` |

### Changes in this in-place update

- **task116 DFlash2 wide-verify fix (`3e98e1641`).** Target verify rectangles of width 2..8
  (DFlash2 k1..k7) were misclassified as token-decode steps and read through the slow fixed
  host-alias path; `ExpertStream::ensure_split` now treats multi-column verify rectangles as
  wide steps (same seat-window/route-union path as width9/10; no padding, no k8/k9 change,
  ordinary decode/prefill unchanged). Repair makes k1..k7 usable; k4 chosen for the live
  launch (below). Every old/new pair in the task116 report had identical hash and accepted/total
  (k1..k9, MTP k1/k3); k7 long-context decode 31.1→88.9 tok/s, verify 113.1→28.8 ms;
  k4 C1 curve 80k/112k/160k = 95.9/109.1/91.0 tok/s (accepted/round 3.71/3.94/3.32).
  Full report: [task116-dflash2-wide-verify.md](task116-dflash2-wide-verify.md).
- **task118 — no Strata DSV41 vendor bump.** v0.2.41 is tag `b931c3063`; under
  `engine/src/dsv41` only SYCL files changed (5 files), no CUDA/CMake change for Windows CUDA;
  the 5 changed shared headers are not included by the vendored CUDA sources. v0.2.40 /
  `715c2c3b1` remains; DSV41 artifacts/wheel/engine in final7 unchanged (FA5B…3C1470 / 5CE387…BA22).
- **task120 — DFlash2 draft k = 4** for the abliterated q4native 262k/C4 vision-on launch.
  Long-context weighted 80/112/160k C1 curves: k4 mean98.7 vs k3 97.3, k6 94.3, k9 86.1;
  accepted/round k4 3.71/3.94/3.32. Within-noise; k3 is the fallback if post-conversion long
  C4/vision validation shows k4 underperforming. Single-rep base-q4native text C1 curves; new
  abliterated weights/vision/C4 may shift the sweet spot. Requires task116 fix (without it k4
  width5 takes the 115.2ms verify slow path; fixed 31.5ms).
- **task121 — console copy shortened (`3abdb657f`, only `tools/console/console.html`).**
  Chinese UI wording/verbose explanation shortened (~41% note chars), long notes collapsed in
  `<details>`; no behavior/API/ID/class/defaults change. Console SHA-256
  `c0e59bfb9b6e7ff9b38f68f44a4b951497c17b17dd0d7242d3c0c1ddf45d49b4`; packaged in final7.
- **task117 — abliterated UD-Q4_K_M → NInfer conversion (`6d8d0f6bd`; report linked).**
  Source SC117 `Qwen4-35B-A3B-abliterated-UD-GGUF`: shard1 `93808e18…37f4a` (23,664,328,800 B),
  shard2 `419b9385…b4b4` (11,520,258,240 B), mmproj `db3c…a70e` (902,822,144 B) — all verified.
  An earlier Xunlei shard1 had the right size but WRONG SHA `47fe0022…b981`; rejected, never used.
  Valid shard1 came through hf-cdn.sufy.com/Abel715 exact-oid mirror. Artifact dir
  `R:\model\qwen4_35b_a3b_abliterated_q4native\` contains only:
  `qwen4_35b_a3b_abliterated_q4native.ninfer` **21,029,692,928 B**
  SHA-256 `958428b954b5cfab79eb3a9164caf35c74550c3b072b80cdd3a5b555ab62ae69`, and `.part-0001`
  **14,557,588,504 B** SHA-256 `0597e0bf7ed5ba962f4954ef03554e9991bbef75914cc083779157343184effc`.
  The dir has 1231 objects/1568 bindings/1038 uses (33.14 GiB), components `text`, `mtp`,
  `dflash2`, `vision` + text proposal head. Text weights = new abliterated UD-Q4_K_M (80
  q4_g64_fp16 gate/up + 40 q5_g64_fp16 down native experts); `text.token_embd` is the **old
  q4native IQ4_NL table** because the new Q5_K token table crashed current engine; MTP = new
  block40 weights with QKV q8_g32 and its Q5_K matrices widened to Q8_0 (raw Q5_K MTP crashed);
  DFlash2 = **old base-model pack** 405,419,008 B SHA `0396fbc9…1d29` + old p48 config;
  vision = new mmproj expanded to same 333-object component. Converter `--verify`: 149 sampled
  plain + 124 folded norm objects 0 mismatched; 1087 transformed/authored objects not
  sample-verified. Full report: [qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md](
  qwen4-35b-abliterated-ud-q4km-ninfer-2026-12-25.md). Old q4native artifact untouched.
- **task119 — abliterated q4native tuned-preset recognition (`ea7f85bfc`).** The console's opt-in
  262k/C4 tuned gate only matched the old exact `qwen4_35b_a3b_q4native` filename; the new
  `qwen4_35b_a3b_abliterated_q4native.ninfer` initially launched untuned. Fixed to accept all
  `*_q4native.ninfer` artifacts (same Qwen4-35B geometry/recipe), added an abliterated regression
  test; test_console_env OK. Relaunch log then showed `q4native 262k/C4 tuned preset applied
  (q4native-262k-c4, 43 env var(s))`, `NINFER_EXPERT_CACHE_MB=14900`, pack capture, and engine
  ready `weights 2.36 GiB`.

### Final7 task119 gates (task116-fixed exes)

- **24-id / PPL exact again** (q4native/precision/e2; guard min_free11535.5 MiB, killed=false,
  97.7 s): q4native `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`; e2
  `1441 0.161579 1.175366`.
- **Vision+MTP PASS** for untuned 8192/C1 fp8, 4096/C1 fp8, 8192 nolease, tuned 262144/C4 rk4v4:
  all five requests pass (image1 white cache0 → text OK → same image cache96 → red cache0 → text
  after OK); tuned image2 content `' white'` (still expected white), all others white/OK/ red as
  before. No guard kills.
- **DFlash2 exact after task116:** k4 C1 default hash `96475b5d9c09b7ef`, accepted 142/451
  (= task116 expected), pack capture rows8, `PACK_GRAPH=0` same hash/acceptance no capture
  (decode 98.9 vs 87.3 single-run; not a speed claim). k12 C1 golden unchanged
  `8fa33f12e1098a5e`, accepted 159/1127, rows16.
- **Units/console:** controller_recipe, arena lease, snapshot, ring-lease, MTP policy, kv
  checkpoint all rc0; console loop/state/env OK; sidecar8 OK; inline syntax3; DSV41 80 tests OK.

### Packaged/live verification

- **In-place package updated:** final7 has **75 files**, **74 SHA256SUMS entries** (all verify),
  no unlisted files; docs 16 (added task116 + task117 reports), updated console.html and
  lmcache_console.py (tuned gate fix) included. Manifest SHA-256 `e8b2adb88b5ef724a05ae1098058fc7d3dfa32c92d64260c11d30c8d0fc9224c`; SHA256SUMS verifies all 74 entries.
- **Packaged sidecar smoke PASS after update:** auto-detected release app/exe/model; safe
  defaults (32768/parallel1/guard on); start port18441→health200 (service78276, engine43472);
  `/api/launch` exclusion payload; stop `stopped:true` 1.14s; outer guard killed=false,
  min_free36502.6, elapsed18.1s; process gone. (`.temp/release_final/final7u_sidecar_smoke/`).
- **Live launch (left running):** final7 console on **0.0.0.0:8099**, engine on
  **0.0.0.0:11438** (console PID **18940**, engine PID **77220**, launched 02:44:50; engine ready
  02:45:02). Command: final7 `ninfer-serve.exe` + abliterated model, `--max-context 262144
  --max-concurrency 4 --prefill-chunk 4096 --kv-dtype rk4v4 --vision --spec dflash2
  --draft-tokens 4 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto
  --kv-evict auto --preserve-thinking --default-max-tokens 32768`; tuned preset applied (43 env),
  no `--no-cuda-graph`. Engine info: max_context262144, max_concurrency4,
  resident_tokens262144. Log: `[pack-graph] captured seq=0 rows=8`, vision host-resident 333
  objects/267.7 MiB; no WDDM governor entry/errors; `/health` status ok; launch status running
  true/alive true.
- **Live chat/vision/k4 validation:** text `OK` (finish stop, draft_n4 accepted2); vision
  sequence: image1 `white` cache0 → text OK → same image `white` cache96 → red `red` cache0 →
  text OK (cached21). Long vision-on requests through live k4: **76,104 prompt tokens → `white`**,
  wall11.761 s, prefill6679.7 tok/s, DFlash2 2/4; **90,104 prompt tokens → `White`**, wall13.406 s,
  prefill6905.8 tok/s, DFlash2 2/4. This tests k4 in the 80–112k band with vision/C4; keep k4
  (k3 is within-noise fallback from task120 if later evidence shows otherwise). No stop was
  issued; console+engine remain running for user.

### Limits / non-claims

- k4 chosen from single-rep task116 C1 base-q4native text curves; new abliterated weights/vision/
  C4 can shift sweet spot. Long vision-on live samples above are single samples (76k/90k), not a
  benchmark; k4 works, no k3 head-to-head was run. DFlash2 pack graph default/exact is task112/116
  inherited; k4 width5 needs task116 fix (present). MTP Q5_K matrices were up-widened to Q8_0
  (not bit-exact original quant), token embed is old IQ4_NL, DFlash2 pack is old base-model
  drafter (task117 non-claims). No new canonical benchmark.
- task118 no vendor bump: v0.2.40/715c2c3b1 retained; v0.2.41 changes only SYCL files under
  engine/src/dsv41 and no Windows CUDA/CMake change; DSV41 wheel/engine artifacts unchanged.
- final6/final5 were absent from R: at task119 start; not recreated/touched. The earlier Xunlei
  wrong-SHA shard1 file remains untouched at raw download dir and must never be used.
- DSV41 task108/110/112/116 non-claims carry forward (unsigned, Task Scheduler not SCM,
  dependencies not vendored, bounded quality/soak/long-context, DSpark no speed win, no 1M exact
  chat/vision); final7's in-place update leaves previous final7 history in the backup and logs.

## 2026-12-24 — final7 release: task112 controller/default wiring (DFlash2 pack-block graph + arena lease), full env audit, console copy

Runtime code HEAD: **`dbfb77af4ecbcf58ebccb537956b1d5688de774d`** (task112 on top of final6 runtime `53377caee`; final6 remains on disk untouched **by task113/final7** at `R:\infer-a3b-release-20261224-final6`, manifest `47223c82…0249`; a separately running pre-existing final6 console wrote its own `console.log` there, which final7 excludes). Final7 exes rebuilt from the frozen task112 tree at 2026-12-24 20:30:26–41 +08:00 (31-step incremental build after task112's source build; log `.temp/release_final/build_final7.log`). Release folder: **`R:\infer-a3b-release-20261224-final7`**.

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,080 | 20:30:26 | `97e405ddc9bc075d3bcd0595f186706503f9505356aa035a7b7323d53503adf7` |
| `ninfer-serve.exe` | 469,214,720 | 20:30:32 | `27146745e357830b214e37692a4744b14143b0f6f734e73572899e914bacd15c` |
| `ninfer-perplexity.exe` | 465,540,096 | 20:30:36 | `062c7491c72db2c919dbb1e23023a5096099622501417bcc501789556f43ae97` |
| `ninfer_bench.exe` | 466,795,520 | 20:30:41 | `51ed533e06227350e88cc946295ef340429689aba5dbf326657a7a37a64aa1dd` |

### What changed since final6 — task112 env audit and controller defaults

Task112 audited every direct `NINFER_*` read/default call site in `src/` (764 distinct names;
machine inventory [task112-env-inventory.tsv](task112-env-inventory.tsv), triage/plan
[task112-env-audit.md](task112-env-audit.md), both packaged). Classification: controller-recipe
env 31, new default/controller policy 2, diagnostics/probes/timing 180, family/geometry knobs 65,
experimental MTP/spec graph 8, QSA/no-go 60, numeric/experiment/geometry 413, proven policy
default (Q5 tile24 narrow) 1, tuned/controller-wire candidate (MTP mode2) 1, tuned console env 3.
Only evidence-backed defaults were promoted; experimental/numeric/QSA knobs stay opt-in/diagnostic.

- **`NINFER_DFLASH2_PACK_GRAPH` is now ON by default for every normal DFlash2 run** (task112):
  the draft-only pack-block CUDA graph is set by `normalize_engine_options` independent of the
  opt-in recipe gate, recorded by controller recipe env defaults in all controller modes
  (auto/performance/stable), and recorded by the tuned console DFlash2 recipe. Explicit
  `NINFER_DFLASH2_PACK_GRAPH=0` remains the debug opt-out and is not overwritten by console
  defaults. It is draft-only; DFlash2 target/spec decode stays eager (`engine.cuda_graph=false`).
  Evidence: task101 k12 C1 exact hashes/acceptance with mean draft −15.6%, decode +3.1%,
  wall −2.6%; task112 and final7 verified `[pack-graph] captured seq=0 rows=16` for k12
  (C1/C4) and `rows=8` for k6 C1; default vs `=0` content hash and acceptance exact.
- **`NINFER_UPLOAD_ARENA_LEASE` is now ON by default for all modes/backends** (task112; was
  q4native-tuned precision/recipe only). Snapshot fallback is retained; explicit `=0` opt-out.
  Task95 exact 12/12 and C4 mean 30.74→27.55 s remain the perf evidence; final7 DFlash2 k6
  C1 with `NINFER_ARENA_LEASE_TRACE=1` logged 6 `[arena-lease]` lines (default active).
- **Q5 draft-head tile24 narrow (columns 9..24) was already the unconditional default**
  (`linear_topk.cpp`; `NINFER_LINEAR_TOPK_Q5_TILE` override only) — confirmed, no change.
- **Not defaulted:** MTP mode2 (`NINFER_MTP_RESIDENT_EXPERTS=2`) remains tuned-console-only
  (needs Q8_0 banks + 816 MiB geometry; task112 P1 candidate); MTP/spec 9-key graph stays
  experimental env-only (tuned q4native `--spec mtp` recipe only); QSA own-KV/offload stays
  default OFF; diagnostics/timing/probe and numeric GEMM/attention experiments stay debug-only.
- Console tuned DFlash2 env now records `NINFER_DFLASH2_PACK_GRAPH=1` (explicit operator `0`
  wins; tuned MTP does not get the DFlash2 env). Console README/log-note copy documents the new
  defaults (and that arena lease is engine-default, not only tuned). DFlash2 pack graph stays
  scoped to DFlash2 in the console; normal untuned DFlash2 gets it from the engine default.
- Final6 features/gates (task111 vision fix, MTP graph/mode2 tuned recipe, DSV41 standalone
  service + console sidecar) carry forward; see final6 section below. No DSV41 package changes.

### Final7 gates on the task112 exes

- **24-id/PPL exact again** (q4native/precision/e2; guard min_free14015.6 MiB, killed=false,
  94.1 s): q4native `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`; e2
  `1441 0.161579 1.175366`; 24-id lists unchanged (`.temp/release_final/
  final7_variant_gates.out`).
- **Vision+MTP regression PASS** for untuned 8192/C1 fp8, 4096/C1 fp8, 8192 nolease, tuned
  262144/C4 rk4v4: all 5-request sequences exact — image1 `white` cache0 → text OK → same
  image `white` **cache96** → red ` red` **cache0** → text-after OK (cached21); guard min_free
  21093.0 / 21225.7 / 20938.5 / 15342.6 MiB, no kill. Tuned log: mode2
  `NINFER_MTP_RESIDENT_EXPERTS=2`, `[spec-graph] ... EXPERIMENTAL`, reclaim shrink
  14800.5→13776.0, upload allowed/promoted, graphs eager after static replan.
- **DFlash2 pack-graph default matrix PASS** (task54 q4native 262k tuned scene, `--eager`
  target graph, `NINFER_EXPERT_LAYER_WINDOW=0`; guard floor8000):
  k12 C1 default hash `8fa33f12e1098a5e`, accepted 159/1127, capture rows16 vs `=0` same
  hash/acceptance, no capture (wall 4.513 vs 4.415, single-run noise; decode 84.2 vs 84.1).
  k12 C4 default all four content hashes identical to off (`8fa33f12…`, `1e84f30d…`,
  `3ff39d7b…`, `d5d9da31…`) and same acceptance multiset (161/1097, 192/749, 159/1127,
  171/993 in completion order), capture rows16 vs off none; wall_total 16.14 vs 16.24.
  k6 C1 default hash `acf2262d4b574bc3`, accepted 74/258, rows8 vs off same hash/acceptance,
  no capture (wall 2.679 vs 2.674). Single sample decode/wall deltas are noise and not claimed
  as a speed win; default capture/exactness and task101/task112 evidence are.
- **Unit/console:** `ninfer_controller_recipe_test` `controller recipe: ok`;
  `ninfer_host_arena_lease_test` rc0 (`lease=ok claim_skip=ok probe_nonleasing=ok token_release=ok
  legacy=ok`); `ninfer_arena_snapshot_test` rc0 (snapshots2 fallback/legacy ok);
  `ninfer_expert_cache_ring_lease_test` rc0 (leases42 sync/async ok); `ninfer_mtp_resident_policy_test`
  rc0 (off/1/2 modes); console loop/state/env tests ok (env includes DFlash2 pack=1, explicit 0
  opt-out, mtp env no pack, untuned {}); sidecar 8 tests OK; inline scripts syntax 3; DSV41
  service 80 tests OK (unchanged).
- **Packaged final7 console / DSV41 sidecar smoke — PASS.** From the frozen release
  `R:\infer-a3b-release-20261224-final7\console` (`--engine none`; task105 venv as interpreter),
  `GET /api/dsv41/status.json` auto-detected release app `apps\strata-dsv41-service`, engine
  `build-strata-dsv41\strata-dsv41.exe`, IQ1_S model, Engram and CUDA v13.5, and all safe
  defaults were true (port 18441, 32768, parallel1, guard on, DSpark/vision off). Page HTTP200
  had `d41Card` and safe 32K field. `POST /api/dsv41/start {"port":63091}` → HTTP200; health
  200, service PID74224, engine PID63908 (port 63091); while running `/api/launch` returned
  `{"ok":false,"error":"DSV41 sidecar is running; stop it before starting ninfer-serve"}`;
  `POST /api/dsv41/stop` → HTTP200 `stopped:true`, `health_down:true` in 0.53 s; next status
  running false. The immediate end-of-script process snapshot still showed engine PID63908
  terminating; a fresh check after ~10 s showed no `strata-dsv41.exe` and no `ninfer`/`strata`
  process. Outer guard killed=false, min_free 42456.9 MiB, elapsed16.3 s (summary
  `.temp/release_final/final7_sidecar_smoke/summary_console_smoke.json`). Packaged
  `--dsv41-disable`: status `enabled:false`, start HTTP503; invalid `app_dir` → HTTP400
  `service directory is not a DSV41 app checkout: C:\__definitely_missing_dsv41_app__`; both
  leave no process.
- **Final7 package verification.** 73 files (4 programs, 13 runtime DLLs, `console/` 7 files,
  `docs/` 14: release notes + canonical + updated final-audit + 9 DSV41 docs +
  task112-env-audit + task112-env-inventory, `apps/strata-dsv41-service`, packages wheel,
  build-strata-dsv41 engine, profile, LICENSE, manifest, SHA256SUMS); 72 checksummed entries
  all verify. Wheel 77,141 B `fa5bd...3c1470`; engine 29,425,152 B `5ce387...ba22` unchanged.
  Manifest SHA-256 **`67a18f6cc26ccf5df79ce8b3964dcaa9c38c852d4deebacef971879211735637`**.
  Smoke-generated `console/dsv41-service.log` and app `__pycache__` were removed before final
  checksum; no unlisted files remain. Final report:
  `docs/maintainer/final-report-2026-12-24-final7.md`.

### Limits / non-claims

- DFlash2 pack-block graph default is exact and capture-confirmed but this release's single
  wall/decode samples show noise (one C4 off sample faster); rely on task101/task112 multi-run
  evidence, not a new speed claim. DFlash2 target graph remains eager; MTP graph stays
  experimental/tuned-mtp-only; MTP mode2 stays tuned-only; QSA remains off.
- Task111 vision validation remains scoped to the four listed configs; no exact full-1M vision,
  no new DFlash2+vision run in final7. No new canonical benchmark is claimed for final7.
- DSV41 task108/110 non-claims carry forward unchanged (unsigned, Task Scheduler not SCM,
  dependencies not vendored, bounded quality/soak/long-context, exact full-1M chat not run,
  DSpark no speed win, Anthropic/vision gaps). Final6 release directory is preserved untouched.

## 2026-12-24 — final6 release: task111 vision+MTP fix, MTP graph/arena-lease tuned recipe, DSV41 production service + standalone console sidecar

Runtime/packaging code HEAD: **`53377caee51ffdebb7d67d01cbe712d856830d65`** (task111 vision fix on top of task110 `d3cf5b621` / task108 `2661a229d` / task95+98+102 tuned-env and task70–104 work; worktree clean). Final six rebuild after task111: 97-step incremental build from the frozen tree, exes linked 2026-12-24 18:19:14–18:19:29 +08:00 (log `.temp/release_final/build_final6_fixed.log`). Release folder: **`R:\infer-a3b-release-20261224-final6`**; final5 (`...-20261223-final5`) is kept untouched and intact.

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,080 | 18:19:14 | `33b49be422d0c65292e7e418b563a886ed3a896ae7afe4ea7a3578cab6728251` |
| `ninfer-serve.exe` | 469,214,720 | 18:19:20 | `85adafb26525f41b8750d0285aa881c384c7e2f567b8cea40895682547f987b0` |
| `ninfer-perplexity.exe` | 465,540,096 | 18:19:25 | `22fce070df75c8b35af11396e1d19438c630a1600e08e09e3f4a9c0c47dc8869` |
| `ninfer_bench.exe` | 466,795,520 | 18:19:29 | `86b0d642522c6052cb359412184bd932ec6980cb3406bc527a164e3b6d2ce6c3` |

### What changed since final5

- **Task111 vision headroom + reclaim safety fix (final6 blocker resolution).** Resident-vision plans
  now preflight the deferred upload need plus the configured free floor and take the existing
  host-expert fallback when no pool can be shrunk (untuned 8K/4K: `[fallback] resident weights
  leave no room for the requested KV capacity (vision upload headroom requires more free Device
  memory than the resident plan leaves after startup); retrying with the routed experts in host
  RAM`). Shared-slot pool shrinks prune stale required keys, refresh the per-bank capacity hint
  and drop old residency before the static-seat replan, preventing overbooking/binding hang.
  Vision pool replans keep decode eager because recapturing the replanned graph families faults
  (`graphs=eager (recapture disabled after static replan)`). This restores both prior final5
  untuned 8192/4096 vision+MTP and tuned 262k/C4 vision+MTP.
- **MTP/DFlash2 performance and stability work since final5 (task70–104).** Arena snapshot copy +
  token-owned arena lease fix the C4/C2 MTP graph cross-request drift; `NINFER_UPLOAD_ARENA_LEASE=1`
  uses validated lease direct DMA (measured C4 30.7→27.6 s; −10.4% A/B). The post-prefill host-leg
  pivot root fix restored eager MTP; mode2 raw GGML_Q8_0 device-resident MTP draft experts
  (`NINFER_MTP_RESIDENT_EXPERTS=2`, 3 banks/816 MiB) are exact and enabled in the tuned q4native
  preset. The nine-key MTP verify+accept graph env (`_Q4NATIVE_MTP_GRAPH_ENV`) is enabled only
  in the opt-in tuned q4native 262k/C4 recipe with `--spec mtp`; untuned/other models/DFlash2 stay
  eager. **Mode2 remains in the global tuned tuple by task98 design (inert without MTP draft
  banks); graph is mtp-only.** DFlash2 defaults: tuned `--spec dflash2` with no `--draft-tokens`
  gets **k12** (explicit 1..15 pass through untouched); pack-block CUDA graph stays env-gated
  default OFF; Q5 draft-head tile24 narrow default for columns 9..24; no speculative graph for
  DFlash2. QSA own-KV stays env-gated/default OFF. Full device-only verify has no new default;
  final-audit-2026-12-24 records the accepted/no-go items (bit-plane/split/grouped-first/fixed-width
  no-gain or rejected; exactness gates retained). Console never auto-adds `--no-cuda-graph`
  (source and tests assert it); the engine reports `engine.cuda_graph` truthfully, MTP graph logs
  `[spec-graph] ... EXPERIMENTAL` and is only the tuned+`--spec mtp` recipe.
- **DSV41 standalone production service (task105–108) + console sidecar (task110), packaged here.**
  The official Strata DSV41 v0.2.40 standalone engine is vendored and built as
  `strata-dsv41.exe` (29,425,152 bytes, SHA-256 `5ce38777924a3c6e14122e0fe62b4efcaa6b8d52dd9bc3ebe45f34dab187ba22`);
  a standalone Python supervisor + HTTP service (OpenAI chat/completions/stream/tools, Anthropic
  `/v1/messages` + `count_tokens` incl. user image blocks, vision, DSpark opt-in, queue limits,
  Job Object kill-on-close, memory guard) is packaged as a wheel + runtime app. Defaults remain
  **max-context 32768, parallel 1, DSpark off, vision off, guard on**. Task108 evidence:
  80 CPU tests OK; 24/24 greedy text/token parity (strict 23/24, NFKC 24/24); bounded PPL
  3.7363/top1 0.6739 over 371 positions; 120-request soak p50 0.63/p95 1.451/p99 2.216 s;
  32K/64K/128K HTTP 28.05/47.38/89.74 s with 16-token decode; 952,209-token near-1M chat `4`
  in 1184.16 s; real GPU Job kill (service PID60560, engine PID50808 dead by 2 s); DSpark 39/51
  drafts but slower than baseline; Anthropic image `Red` 3.57 s. Residual gaps stay explicit:
  exact full-1,048,576-token chat not run; PPL is a custom 371-position probe; 92 s soak not
  multi-hour; DSpark no speed win; no SCM Windows service and no signed artifact (Task Scheduler
  current-user logon launcher via install script; wheel not signed); Anthropic signatures placeholder,
  tool_choice any|tool and tool_result images/multi-turn vision unqualified.
- **HTML console DSV41 sidecar support (task110).** New “DSV41 独立 sidecar” card and routes
  `GET /api/dsv41/status.json`, `POST /api/dsv41/start`, `POST /api/dsv41/stop`; body fields/python,
  app_dir, exe, model, engram, port, max_context, parallel, dspark, dspark_path, vision,
  mmproj_path, guard. Defaults port 18441, 32768/parallel1, DSpark/vision off, guard on, loopback
  only. Sidecar is never auto-started; mutual exclusion with console-managed ninfer (409 either
  way); `--dsv41-disable` removes the capability and leaves existing behavior untouched. Auto-detects
  app `<release>/apps/strata-dsv41-service`, engine `<release>/build-strata-dsv41/strata-dsv41.exe`,
  IQ1_S model/Engram under models roots, CUDA v13.5. Starts under `tools/memory_guard.py` with
  timeout disabled and safe floors (6/8 GiB host, 128 MiB VRAM, 40 GiB RSS, 65 GiB tree commit).
  Console CLI flags `--dsv41-python/-app/-exe/-model/-engram/-dspark/-mmproj/-cuda-bin/-port/
  -context/-parallel/-disable`. Release layout: `console/` and `apps/strata-dsv41-service/`
  next to `strata-dsv41.exe`; service app includes source, tools, README, pyproject and requirements.
- **Carried final5 features (see final5 section below):** generic adaptive-seat auto default,
  six-artifact controller/hot-set, LMCache T1/T2 6/6 + auto T1 4/4, PLE LRU, KV host tier,
  task58/60 lazy vision + reclaim, task62/63 throughput/console audit, task65 vision-span reuse
  (default on; `NINFER_VISION_PREFIX_REUSE=0` opt-out). Limits recorded below remain.

### Final6 gates on the task111-fixed exes

- **24-id/PPL — all exact** (q4native/precision/e2; bench_mutex+guard floor8000; guard min_free
  14016.6 MiB, killed=false, 93.6 s; `.temp/release_final/final6_variant_gates_fixed.out`):
  q4native PPL `1441 0.161607 1.175399`; precision `1441 0.163670 1.177825`; e2 `1441 0.161579 1.175366`;
  token IDs identical to the final5 goldens (see final5 section above).
- **Vision+MTP regression — all configs PASS** (q4native, all use `--vision --spec mtp`,
  bench_mutex+guard floor8000). Full sequence in each: image1 white cached0 → text OK → same image2
  white **cache96** → different red `Red` **cache0** → text-after OK (cached21). Configs:
  untuned 8192/C1 fp8 draft2 (guard min_free19674.6, 29.8 s); untuned 4096/C1 fp8 draft2
  (20013.3, 22.0 s); untuned 8192/C1 with `NINFER_UPLOAD_ARENA_LEASE=0` (19629.4, 22.3 s);
  tuned 262144/C4 **rk4v4** draft3 + `NINFER_CONSOLE_TUNED=1` (13765.2, 20.8 s; logs mode2
  `NINFER_MTP_RESIDENT_EXPERTS=2`, `[spec-graph] ... EXPERIMENTAL`, shrink 14800.5→14288,
  upload allowed, promote; recapture disabled after static replan ⇒ eager until restart).
  Evidence `.temp/release_final/final6_vision*_fixed.out` etc.; pre-fix blocker logs retained in
  `.temp/release_final/final6_vision*_blocked` and `final6_blocker.md`.
- **Console/unit/Sidecar tests:** `test_console_loop.mjs` ok; `test_console_control_state.mjs` ok;
  `test_console_env.py` ok (tuned env assertions: arena lease, MTP mode2, 9-key graph mtp-only,
  DFlash2 k12 default/explicit pass-through, no auto `--no-cuda-graph`); `test_dsv41_sidecar.py`
  8 tests OK; inline scripts syntax ok 3; `ninfer_controller_recipe_test` → `controller recipe: ok`;
  `ninfer_kv_checkpoint_test` → `ALL OK`; DSV41 service CPU suite 80 tests OK.
- **Packaged final6 sidecar/console smoke — PASS.** From the frozen release
  `R:\infer-a3b-release-20261224-final6\console` (console `--engine none`; task105 venv
  as `--dsv41-python`), `GET /api/dsv41/status.json` auto-detected the release
  `apps\strata-dsv41-service`, `build-strata-dsv41\strata-dsv41.exe`, IQ1_S model, Engram,
  CUDA v13.5 and returned all safe defaults (port 18441, 32768, parallel1, guard on,
  DSpark off, vision off; all checks true). Page HTTP200 had `d41Card` and safe 32K value.
  `POST /api/dsv41/start {"port":52462}` → HTTP200, health 200, engine PID59016, service
  PID44504; while running `/api/launch` returned
  `{"ok":false,"error":"DSV41 sidecar is running; stop it before starting ninfer-serve"}`;
  `POST /api/dsv41/stop` → HTTP200 `stopped:true`, `health_down:true` in 1.13 s; next status
  running false; no `strata-dsv41.exe` remained. Outer guard: killed=false, min_free
  41892.4 MiB, elapsed 18.6 s (summary `.temp/release_final/final6_sidecar_smoke/
  summary_console_smoke.json`). Packaged `--dsv41-disable`: status `enabled:false`,
  start → HTTP503; invalid `app_dir` → HTTP400 `service directory is not a DSV41 app checkout:
  C:\__definitely_missing_dsv41_app__`; both leave no process.
- **Final6 package verification.** 71 files (4 programs, 13 runtime DLLs, `console/` with
  `test_dsv41_sidecar.py`, `docs/` with release notes + canonical + final-audit + 9 DSV41 docs,
  `apps/strata-dsv41-service`, `packages/strata_dsv41_service-0.1.0-py3-none-any.whl`,
  `build-strata-dsv41/strata-dsv41.exe`, `profiles/q4_expert_profile.bin`, `LICENSE`,
  `manifest.json`, `SHA256SUMS.txt`); 70 checksummed entries all verify. Packaged exe/wheel/
  engine hashes equal the gate binaries/handoff (above; wheel 77,141 B
  `fa5bd...3c1470`; engine 29,425,152 B `5ce387...ba22`). Manifest SHA-256
  **`47223c823c66f3ff7cad19361df92a71fe0d8c3e188eb46f3c45d29f38d50249`**. Smoke-generated
  `console/dsv41-service.log` and app `__pycache__` were removed before final checksum.
  Final report: `docs/maintainer/final-report-2026-12-24.md`.

### Limits / non-claims

- P2 device-only verify remains groundwork only; no speculative graph for general/DFlash2 paths.
  Tuned MTP graph is `EXPERIMENTAL` and limited to the opt-in q4native 262k/C4 + `--spec mtp`
  recipe; after vision pool replan decode stays eager until restart. Mode2 tuned-tuple scoping is
  documented above (task98/102).
- Task108 DSV41 non-claims as listed above: no SCM service, no signed artifacts, bounded quality
  (24 prompts / 371 positions), 92 s soak, DSpark no speed win, exact full-1M chat not tested,
  Anthropic/tool/vision gaps, defaults 32K/parallel1/DSpark+vision off, Python 3.10+ and external
  models/CUDA dependencies required. Dependencies (`regex==2026.9.10`, `jinja2==3.1.6`,
  `pillow==13.0.0`, guard `psutil==7.2.2` plus transitive) are not vendored wheels; install from
  `requirements*.txt` or preinstall. Wheel built with task108, not signed.
- Task111 fix validated at 8192/C1 fp8 untuned, 4096/C1 fp8 untuned, 8192 nolease, and tuned
  262144/C4 rk4v4; exact full-1M Qwen vision not tested; DFlash2 + vision not newly rerun in
  final6. Final5 canonical numbers are not re-claimed for final6 (see final report auxiliary note).
- No final5 files changed, no R paths other than final6 created.

## 2026-12-23 — final5 release: task57 P0/P0d MTP guards + P2 sizing groundwork, host-resident lazy vision + dynamic reclaim, task65 vision-span cache re-enabled, task62/63 throughput+console audit

Runtime code: **`9fc7ef42fed44f1b2d4351d560c40d2ae4cd73cf`** (task65 `ae1f4ab81` + P0d `8b706780d` + P2 sizing groundwork `9fc7ef42f`); packaging docs/copy HEAD **`78a5c33d0a6d93e6b1390cd588847858c01cb3f4`** (task66 on top; only docs/copy after `9fc7ef42f`). Branch `qsa-host-tier-batch-pager`; worktree clean. Full **`--clean-first`** rebuild from this tree: all four programs linked 2026-12-23 00:43:01–00:43:13 +08:00 (13.7 min; 1168-step build log `.temp/release_final/build_final5.log`); both unit test exes were built at 00:37 and pass.

Release folder: **`R:\infer-a3b-release-20261223-final5`** (28-file shape: 4 programs, 13 runtime DLLs, `console/`, `docs/`, `profiles\q4_expert_profile.bin`, `manifest.json`, `SHA256SUMS.txt`). **Final5 is the sole release directory in `R:\`**: the prior `R:\infer-a3b-release-20261222-final4` was verified and then removed per user cleanup after final5 passed; the other five old release dirs were already absent. `model/`, `.temp/`, `Unsloth` etc. were untouched.

All four final5 executables were rebuilt from the clean object set; hashes below are the gate binaries. The bench is the newly built `ninfer_bench.exe` (not a carried-forward final4 binary).

| program | bytes | SHA-256 |
|---|---:|---|
| `ninfer.exe` | 467,109,888 | `a5888cb6ba63058d12418aceb0933dc6e517ae6d51ae52cf20a53aa72f901529` |
| `ninfer-serve.exe` | 468,885,504 | `a17aa8c33740f72273b56577929fc240092f298c277a1ce6beadc2737299110f` |
| `ninfer-perplexity.exe` | 465,209,856 | `f03629e4b6dcd5e9566378b18de14fa4c0ff2b7d2dfd64b6e58d6a086a8f1a85` |
| `ninfer_bench.exe` | 466,467,840 | `58deb842806e8b3ad409d3e8720a4db124af022a160749a0619cf538a01e9dac` |

### What changed since final4

- **MTP verify guard — P0/P0b/P0c + P0d (task57), graph remains disabled for spec.** `VerificationPassScope`
  marks the target-verify rectangle; host-leg wide verify and MTP alignment block are refused;
  the fused MTP draft block has its own `draft_block_` flag (excluded from the permanent
  host-leg pivot / static-seat partition). The 120-bank MTP profile is extended to 123 banks at
  startup and again at vision reclaim. **P0d (`8b706780d`)** drains in-flight upload turns and
  synchronizes the stream before `pivot_install` rewrites pool sets. This is **hardening** for a
  rare warmup crash seen once in a c1 run and **not reproduced in 18 P0c + 10 P0d short MTP
  runs**; do not claim it is proven to be that race's cause. MTP eager is stable: 4000/32 k3 C1
  10/10 after P0d; 13500/256 decode 52.1 tok/s / acceptance 54.5%; DFlash2 eager C1 13500/256
  decode 77.2 / acceptance 16.8% (k12 columns13 stays split path).
- **P2 is sizing groundwork only — full device-only verify and speculative graph are NOT
  implemented.** `9fc7ef42f` raises fixed device admission/seat-mirror capacity to 1024 route ids
  and 41 layer slots (mirror words `2624+kAdmitMaxIds`; mirror count `41*3`; default
  `NINFER_POOL_SEAT_LAYERS`/`seat_upload_streams_`), including the MTP draft layer slot. It is
  inert for the existing columns==1 prototype and is not an enabled verify path. The earlier
  speculative-graph experiment `14c6193aa` was reverted (`702edd3f0`). **No speculative graph is
  enabled or claimed**; the engine still logs `[graph] disabled: speculative decoding (mtp)
  runs the draft path eagerly` and `/monitor/info.configuration.engine.cuda_graph=false` on
  the MTP path. Console never auto-adds `--no-cuda-graph` (task51/63); only an explicit operator
  flag is passed through.
- **Host-resident vision weights with first-image lazy promotion (task58).** All 441 vision
  bindings / 333 unique objects (280,664,992 B = 267.66 MiB) bind `Residency::Host`; the first
  image request promotes them to device singleflight (`[vision] host-resident weights: ...
  device upload deferred to first image request` → `[vision] promoted host-resident weights to
  device: ... resident for reuse`). Pure-text requests never promote/upload; text path is untouched.
- **Task60 dynamic MoE reclaim guard for the first vision upload.** Before allocating the
  promotion arena, the engine runs a singleflight guard; with insufficient headroom it shrinks
  the MoE expert pool in 512 MiB steps (floor 1024 MiB), replans static host seats and does the
  graph recapture at a real idle boundary, then logs `[vision-reclaim] ... -> upload allowed`
  and promotes. With enough free memory it logs `... -> no shrink`; if it still cannot make room
  the request is refused at request level (HTTP 503), the worker stays alive, and text after
  succeeds. MTP profiles load before the 123-bank extension; deferred recapture / drain fixes
  are in this set. See `.temp/task58/REPORT.md` and `docs/maintainer/console-audit...`.
- **Vision-span checkpoint cache re-enabled (task65, after task64).** Task64's wrong
  second-image answer was not an image-digest collision: local streamed-QSA rows were snapshotted
  only when the loop adapter was loaded, so the non-loop q4native T1 checkpoint had no
  `local_qsa_stream` sidecar and depended on a lane row overwritten by intervening text.
  `capture.cpp`/`pause.cpp` now snapshot local QSA stream rows for every enabled streamed-QSA
  mode (passes=1 + loop passes) and restore resets the replay map. **Default now reuses the
  validated media span**: first image `White` cache0; same image after an intervening text
  request `White` **cache96**; a different red image `Red` **cache0** (no image collision);
  24-id/PPL exact. The old task64 refusal is only the opt-out **`NINFER_VISION_PREFIX_REUSE=0`**
  (text-only prefixes stay reusable); set it in the operator environment that starts the
  console/engine (it is not in the validated startup-env widget whitelist). Task66 updated the
  console/README/audit copy to this default; no “disabled” claim remains.
- **Throughput observability task62 + full console audit task63.** Engine throughput line and JSONL
  keep raw tokens but add `rate_basis="service_interval_wall"` / `idle_included=true`; the
  `/api/engine.json` rate exposes legacy 5 s plus `rolling_15s`, `rolling_30s`, `cumulative` and
  a 5 s band (1 s min–max). The console renders 30 s wall avg as primary, 15 s/5 s/cumulative in
  the sub-line, separate 30 s vs 5 s chart series/labels, and a last-completed line using
  active-work denominators (`computed_prefill_tokens/prefill_seconds`; `max(completion_tokens-1,0)/
  decode_seconds`). The task63 audit fixed stale/misleading copy across cards/help/README:
  removed old plan strip and hard-coded policy values, fixed the `TTFT p99` field to actually use
  p99, replaced `CUDA Graph 未发布` with `/monitor/info.configuration.engine.cuda_graph`,
  corrected hot-set/draft-token/auto-spec labels, added the task65 vision note and near-tier
  / reclaim / log hints. Code helpers and contract tests are in `test_console_control_state.mjs`;
  console/runtime semantics were not changed.
- **Carried forward from final4 (see the final4 section below):** generic adaptive-seat auto default
  (task44–49; precision keeps static, v6 IQ3/q4native dynamic, 139 s precision forced-dynamic bug
  fixed), six-artifact controller state switching + runtime `/control/hot_set`, LMCache T1 6/6 +
  T2 6/6 (e2v5 via L1=4, guard floor8000) and auto T1 4/4, Q4X learning fixes, PLE RowReader LRU,
  Qwen4Exp KV host tier, and all final3 features. LMCache T2 no-env remains unverified; 262K
  auto seat policy was not separately retested in this audit.

### Final5 gates on the clean-built executables

- **24-id / PPL — all PASS** (clean env; bench_mutex + guard floor8000; guard min_free 14241.4 MiB,
  killed=false, 89.6 s; logs `.temp/release_final/final5_variant_gates.out`, `final5_gate_*`):
  - q4native 24-id: `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161607 1.175399`.
  - precision 24-id: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`;
    PPL `overall 1441 0.163670 1.177825`.
  - e2 24-id: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161579 1.175366`.
- **Vision smoke on final5 (console launch, q4native max_context8192 C1 fp8, `--vision --spec mtp
  --draft-tokens 2 --no-thinking`; guard min_free 21380.5, killed=false, 26.8 s):**
  image1 white cache0 (prompt103) → text_between OK → **same image2 white cache96** (0.089 s) →
  **different red image3 `Red` cache0** → text_after OK (cached21). Response
  `usage.prompt_tokens_details.cached_tokens` used; launch argv has **no `--no-cuda-graph`**.
  Logs: `[vision] host-resident ...`, `[vision-reclaim] free=815.6 ... shrink expert pool
  17692.0 -> 17180.0 MiB`, `upload allowed (pool 17183.9)`, `[vision] promoted ... resident for
  reuse`; `[prefix-match] vision-span checkpoint reuse enabled frontier=96 prompt=103`;
  `[graph] disabled: speculative decoding (mtp) runs the draft path eagerly`. Evidence
  `.temp/release_final/final5_vision/` + `final5_vision.out` + `final5_vision_guard.json`.
- **Canonical clean benchmark** (newly built `ninfer_bench.exe`, q4native weights, -p4096 -n128
  --kv-dtype fp8 --max-ctx8192 -r3 --warmup1, clean env): run1 pp4096 **12337.52 ± 139.50** /
  tg128 **185.40 ± 0.35**; run2 **12330.04 ± 142.15** / **185.53 ± 0.35**.
- **Console / throughput / no-auto-no-graph**:
  `test_console_loop.mjs` → `console loop dropdown: ok`; `test_console_control_state.mjs` →
  `console recipe/hot_set state: ok`; `test_console_env.py` → `console startup env: ok`; inline
  scripts syntax ok: 2. These include task62 rate/helper assertions and the task63/66 copy +
  no-auto-`--no-cuda-graph` / near-tier-guard assertions. Evidence
  `.temp/release_final/final5_console_*.log`.
- **Unit tests from the same clean build** (`final5_unit_recipe.log` / `final5_unit_kv.log`):
  `controller recipe: ok` (exit 0), `ninfer_kv_checkpoint_test` → `ALL OK`. Both unit exes were
  built in the same clean build; additional non-gating tests were not separately rebuilt.
- **Packaged final5 re-verification PASS:** packaged `ninfer.exe` / `ninfer-perplexity.exe` 24-id/PPL
  all exact (guard min_free14206.8, killed=false, 89.4 s); packaged `ninfer-serve.exe` vision
  smoke same sequence exact (image1 cache0 → same image cache96 → red cache0 → text-after OK;
  guard min_free21075.7, 26.0 s, launch argv no `--no-cuda-graph`); packaged `ninfer_bench.exe`
  canonical clean run pp4096 **12380.88 ± 9.21** / tg128 **185.43 ± 0.17**; `SHA256SUMS.txt`
  verifies all 27 checksummed files. Manifest SHA-256
  **`cc3fd4b2ba3ad5e03f8d4a2bc91b11f8738c6b78e6930b74346b3a72396461b2`**; package bytes/count,
  final SHA and cleanup evidence are in `docs/maintainer/final-report-2026-12-23.md` / the task61 report.

### Limits / explicit non-claims

- **No speculative graph / no full device-only verify path:** P0/P0b/P0c/P0d are security/guard
  hardening; P2 `9fc7ef42f` is sizing groundwork only. Spec decode runs the eager draft path and
  reports `engine.cuda_graph=false`; the graph must not be described as enabled for spec.
- P0d's drain/sync hardening is not proven to be the cause of the once-seen warmup flake; the
  flake was not reproduced in 18 P0c + 10 P0d short MTP runs. Do not claim a fixed root cause.
- Vision-span reuse is same-media only (first image cache0; second same image cache96); a
  different image stays cache0 and must not collide. `NINFER_VISION_PREFIX_REUSE=0` restores the
  task64 refusal. This release uses task65 default; task64's refusal text is obsolete.
- LMCache T2 no-env paired remains unverified, 262K auto seat policy was not separately retested
  here, and all final4 no-go records (R4/R5/R6/R8/R9/R10/T4, R1/R2 etc.) remain. See final4
  section for carried limits, evidence and no-go records.
- `model/`, `.temp/`, `Unsloth` and R-root non-release directories were not modified; the only
  removed path is the superseded final4 release directory after final5 verification.

## 2026-12-22 — final4 release: generic adaptive-seat auto default, six-artifact state switching, LMCache T1/T2 6/6 + auto T1, Q4X learning fixes, PLE LRU

Runtime build: HEAD **`b51bfc7f5`** (`b51bfc7f533129404590a79c63811f6adcff6491`, branch
`qsa-host-tier-batch-pager`; clean tree). Executable source is identical to `3606c53b5`;
`b51bfc7f5` changes only `tests/test_controller_recipe.cpp` (universal-governor expectation). Final rebuild of all four programs from this tree was run at
2026-12-22 17:03:07–17:03:22 +08:00 and the follow-up build check reported `ninja: no work to do`.
Release folder: **`R:\infer-a3b-release-20261222-final4`** (new; `...-20261222-final3`,
`...-20261221-final2`, `...-20261221`, `...-20261217` and `...-UNPUBLISHED-TEST` are kept unchanged).
Contents (same 28-file shape as final3): four programs, 13 runtime DLLs, `console/`,
`docs/`, `profiles\q4_expert_profile.bin`, `manifest.json`, `SHA256SUMS.txt`.

The fresh link from the 3606c53b5 executable source has new PE link timestamps relative to controller-wire's
16:54 gate binaries (`74DA7C93…` serve / `E9EBAE8D…` CLI / `FD913514…` ppl); the source is identical.
All required gates below were re-run on these freshly rebuilt final4 binaries.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `c11517728d4e5557a9413e2bc404eb5bc522fbf79ab7a58231731f7cd8839160` |
| `ninfer-serve.exe` | `9cc7258dcb7a98ff8e1c62f08efa2e94f9492d0059012ba5b6fbf9b9eaccf1d3` |
| `ninfer-perplexity.exe` | `e8e94c51ef44c92bf45a2719159395ffa247827d14ef43ac59a053faace3b87f` |
| `ninfer_bench.exe` | `e2a214302fa43ff31d7de023abcdd5b8e3c026fa0c4377bfc636dc6de3291ea2` |

### What changed since final3

- **Generic adaptive-seat auto default (task44–49, the headline change).** `NINFER_ADAPTIVE_SEAT_POLICY`
  now means **auto when unset/empty**; the runtime cost model uses only runtime capabilities/measurements,
  with no variant-name or bucket constants. Rules: dynamic unsupported → static; no static seats and
  dynamic supported → dynamic-resident; static seats already installed but static-vs-dynamic benefit is
  unknown → **keep static**; known-benefit comparisons only when the benefit signal exists; errors → static
  fallback. Observed no-env defaults (4K C1, guard floor 8 GiB): **precision keeps static** (auto
  `10.91 s`, `adaptive://route-counts`, no 139 s regression), **v6 IQ3 no-static → dynamic-resident**
  (`11.365 s`; prior auto-static path was ~15.4 s), **q4native → dynamic-resident** (`5.559 s`, static
  6.164/dynamic 5.456 controls), **v6 IQ3 32K → dynamic** (`19.183 s`; 262K auto policy was not
  separately tested). Explicit `NINFER_ADAPTIVE_SEAT_POLICY=static|dynamic|cost|log` override/debug/opt-out
  remains; the legacy `NINFER_Q4X_IQ3_DYNAMIC_LEARN` compatibility override is test-only. This supersedes
  the intermediate task44/45/46 state (default static) and the task46 **139.063 s** precision forced-dynamic
  regression: task48 fixed evaluation before prompt evidence (`deferred pre-prompt, samples=0`), kept
  existing static when benefit is unknown, and corrected `applied=actual`; task49 enabled the default.
  `applied=actual` logging now reflects the effective choice (including e2v5 static-available=0).
- **Six-artifact runtime state switching is complete (task18, docs §261–279).** All six variants
  (`q4native`, `precision`, `e2`, `qwen4exp-iq3`, `qwen4exp-e2`, `qwen4exp-native`) have controller
  recipes, WDDM governor enabled by default (safe pool floor; precision's adaptive geometry floor
  ~17807 MiB), startup auto-safe on the six artifacts, adaptive learning and the **six-artifact
  `/control/hot_set` runtime API**. Q4 e2 / Q4X use the dynamic-resident adapter where static seats are
  unavailable/infeasible; all six 24-id/PPL gates passed and GPU learning path checks are recorded.
- **Runtime hot-set API + console (task12/15).** `GET /control/state.recipe.hot_set` adds
  `pending`, `pending_action`, `applied`, `profiles`, `env_locked`, `env_lock_reason`; `POST
  /control/hot_set` accepts optional `adaptive`, `policy:"auto"|"off"`, `action:"relearn"|"reprofile"|"fallback"`,
  `profile` (from `profiles`, `""` clears) and returns `ok/accepted/applied/queued/detail/hot_set`
  (200 applied / 202 queued / 400 invalid / 409 env-locked). The HTML console now has real runtime
  controls (adaptive on/off, policy auto/off, relearn/reprofile/fallback dynamic, profile set/clear),
  shows pending/applied/lock/generation/switches, disables controls on env lock, and proxies via
  `/api/control/hot_set`; startup env controls remain as advanced opt-out. Live HTTP passed.
- **LMCache coverage complete: T1 6/6 and T2 6/6 (task13/20/34/40).** The final missing arm,
  **Qwen4Exp e2v5 T2**, passes with **L1=4**, arena8192, upload2, full 3571-token prompt and lead-authorized
  guard floor 8000 (min_free 8836.0 MiB, 500.2 s): restore1/2 cached 3562, optout/off cached 0; T1 6/6.
  L1=1 could store but fresh restore missed; L1=4 was the capacity fix. Covers q4native/precision/e2 +
  Qwen4Exp IQ3/e2v5/native; all passed arms used fresh processes ×2.
- **LMCache auto/no-env wiring (task35 limited → task41 complete).** Bounded TCP probe (250 ms default)
  before attach, auto only after successful probe+configure, safe local fallback if absent/unreachable,
  auto PLE sidecar for Qwen4Exp only after successful probe/attach (state reports
  `tier_ple_effective/basis/requested`); explicit `NINFER_TIER_PLE=0`/`RESTORE=0` opt-outs verified.
  **Healthy-service auto T1 is 4/4 PASS**: q4native recipe (cached 1249), Qwen4Exp e2v5 (1030),
  native full (1030), IQ3 full with **L1=1** (1030; L1=2 still pin-denied, guard-safe). **T2 no-env
  paired remains unverified**: healthy state reports `t2_supported=false`,
  `t2_support=requires_loop_adapter`; it needs an explicit loop adapter env (no auto loop selection);
  task40's e2v5 T2 PASS is an env/L1=4 result, not an auto no-env T2 validation. Fake TCP listener /
  forced-absent with wrong protocol still costs the configure timeout (~30 s, server ready ~43–45 s)
  then falls back local with PLE off; `task35` is closed **limited** (L0/L1 + unit probe only; L2 auto
  PLE was delivered under task41, L2/L3 full no-env policies not claimed).
- **Q4X learning path fixed and measured (task42/43).** Prefix-cache preservation across adaptive
  seat-only transitions is effective (next-request hits retained). Static Q4X IQ3 learning cost was
  preload ~4.25 s + repivot ~2.55 s, total 15.58 s vs 11.55 s dynamic; the test-only dynamic-resident
  candidate (`NINFER_Q4X_IQ3_DYNAMIC_LEARN=1`) removed that and gave **11.56 s ≈ baseline 11.55 s**
  (`adaptive://dynamic-resident`, coverage 1.0, cache preserved, no static install/preload lines).
  The generic cost policy later **auto-selects dynamic for no-static v6 IQ3** and **keeps static for
  precision** (see first bullet); task44/45/46 remain recorded as limited historical arms (hard-coded
  IQ3 4k default was rejected/reverted; no default before task49). Remaining Q4X limits: route samples
  are about 2× counted, `reason` may still show the collecting wording after `profiled`, and learning
  performance at 262K / other variants was not separately gate-judged.
- **PLE RowReader auto 8-way true LRU (task24).** With no env, budget ≥1152 B selects 8-way LRU
  (64 MiB: 466,032 rows vs 419,428 at 4-way; 300k-char hit 80.229%, +0.15–0.32 pp), small budgets
  auto-fall back to 4-way; `NINFER_PLE_ROW_LRU` is override/opt-out only. No-env 24-id/PPL goldens
  unchanged; `/control/state.recipe.ple_row_cache` exposes mode/selection/reasons.
- **KV host tier is universal across the six artifacts (task17/19).** Q4-35B q4native/precision and
  q4 e2 (per-expert default streamed-QSA path fixed), Qwen4Exp IQ3/e2v5/native all have 262k-config
  host-tier evidence; pageable dynamic-window placement for e2v5/native avoids impossible static
  geometry and uses the 16 GiB margin cap; 262K configuration evidence is not the same as a
  full-262K-token prompt (see limits).
- **Other retained wins/fixes:** final3's Qwen4Exp 4K prefill +25% defaults, precision seed prior,
  all-variant WDDM floor and console state card remain. Final3→final4 also contains the full Strata
  0.2.37 audit/porting plan and no-go records (below), plus `task-24` LRU and the six-variant
  controller/console work.

### Final gates on the final4 rebuilt binaries

- **24-id golden + PPL — all PASS** (clean env, `bench_mutex` + guard floor 8000; guard
  min_free=14472.0 MiB, elapsed 86.1 s):
  - q4native 24-id: `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161607 1.175399`.
  - precision 24-id: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`;
    PPL `overall 1441 0.163670 1.177825`.
  - e2 24-id: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161579 1.175366`.
- **Canonical clean benchmark** (`ninfer_bench --weights <q4native> -p 4096 -n 128 --kv-dtype fp8
  --max-ctx 8192 -r 3 --warmup 1`, clean env, guard/mutex): run1 pp4096 **12389.59 ± 7.92** /
  tg128 **185.23 ± 0.17**; run2 pp4096 **12309.46 ± 142.53** / tg128 **185.49 ± 0.26**. Decode is
  restored to the clean ~185 level (final2 had regressed to 145; §246/§250/§253 fix chain).
- **Console smoke:** `test_console_loop.mjs` → `console loop dropdown: ok`;
  `test_console_control_state.mjs` → `console recipe/hot_set state: ok`; `test_console_env.py` →
  `console startup env: ok`; inline scripts syntax ok (2). Coverage includes the final runtime
  hot-set controls, pending/applied/env_lock, proxy route, and generic auto state fields.
- **Unit gate:** `controller_recipe` unit → `controller recipe: ok` (exit 0);
  `kv_checkpoint` unit → `ALL OK`. The earlier stale assertion `no recipe gate means no runtime
  governor` was a pre-task-18 expectation (task-18 made the governor universal, docs §261); lead
  updated it in **`b51bfc7f5`** (test-only commit, no executable source change) and the rebuilt unit
  passes. `ninja: no work to do` after the test rebuild; all four exe hashes are unchanged.
- Evidence: `.temp/release_final/final4_variant_gates.out` / `final4_variant_gates_guard.json`,
  `final4_bench_run1.log` / `final4_bench_run2.log` (+ guard JSON), `final4_unit_*`; task49 default
  no-env gates `.temp/controller_recipe/variant_gates_task49_default.json` (exact same goldens).

### Limits, closed directions and no-go records

- **LMCache:** T1 6/6 and T2 6/6 is coverage, not a claim of every-auto default: T2 **no-env paired**
  remains unverified (needs loop adapter env + loop_passes2 + PLE; auto does not load loop adapters);
  `t2_supported=false / requires_loop_adapter` in the healthy auto state. Fake/forced absent service
  has ~30 s configure timeout before local fallback. IQ3 auto T1 requires L1=1; e2v5 T2 requires
  L1=4 + guard floor 8000 (not the old 12000). task35 limited (L0/L1 only); L2 auto PLE is the task41
  addition, L2/L3 full no-env policy not claimed.
- **Adaptive auto:** 262K auto seat policy was **not separately tested**; auto rules are conservative
  (static benefit unknown with static installed → keep static; no static + dynamic supported → dynamic;
  unsupported/errors → static). Precision **forced** `dynamic` remains severely slow (139 s vs 7.4 s
  static) — that is a known cost-model boundary, the no-env **auto** path now keeps precision static
  and is healthy. Q4X dynamic-resident learning's long-context/other-variant performance is not
  gate-judged; route counts ~2×.
- **No-go / closed (recorded, no code/default):** **R4** CPU-miss (T1a: 16.35/15.97/15.93 tok/s, no
  win); **R5** layer-major (HC four-stream state 1.56 GiB > available, non-bitwise); **R6** auto-KV
  (host ceiling arithmetic; device headroom 0–58 MiB, no safe auto); **R8** QSA selector (no-go, no
  implementation); **R9** VHEAD q5_g64 (head only 0.36–0.50 ms, bound fails, ≤~1% round, q5_g64 not
  supported upstream; task-39 offset bug corrected, artifact is intact); **R10** HC BF16TC (strict
  golden prohibits non-bit-exact; rank/geometry guard); **T4** W8A8 dense prefill (ceiling ~3–4%,
  cache doesn't fit 24 GB, needs new lossy contract). **R1/R2 prompt-warm** (cache preserved but
  ~0.76 s idle transition makes 2-turn net-negative; default OFF), **T1a/R4**, **T4** and the earlier
  **T2/R1-1b** records stay closed; task33 (Q4X learning diag) is **limited/no-go**; task44/45/46 were
  limited historical arms before task48/49 resolved the precision 139 s bug and enabled generic auto.
- **Carried forward:** 262K auto policy not measured; full-262K-token prompts only tested for
  Q4native/precision in prior matrices (Qwen4Exp and q4 e2 full-262K not claimed); 24-id/PPL are the
  new Qwen4Exp baselines, not old goldens; WDDM pool shrink is one-way until restart; loop T>8 rejected
  and earlier loop/adaptive limits in the final3 notes below still apply. The baseline status report
  `status-report-2026-12-22.md` predates tasks 29–49; see `final-report-2026-12-22.md` for the
  authoritative final task/evidence summary.

## 2026-12-22 — final3 release: controller-owned adaptive hot-set, precision seed-prior recovery, all-variant WDDM floor, Qwen4Exp prefill, console state panel

Runtime build: commit **`ad35a24eb`** (`ad35a24eb1b5e930fa94aeae80c8ebb2087a6097`). The final gate
artifacts were linked 2026-12-22 02:30:47–02:31:09 +08:00 and their SHA-256 values are the gate
hashes recorded in docs §258. Release folder: **`R:\infer-a3b-release-20261222-final3`** (new; the
older `...-20261221-final2`, `...-20261221`, `...-20261217` and the never-released
`...-UNPUBLISHED-TEST` are kept unchanged). Contents (28 files): four programs (`ninfer.exe`,
`ninfer-serve.exe`, `ninfer-perplexity.exe`, `ninfer_bench.exe`), 13 runtime DLLs, `console/`
(state panel + proxy), `docs/`, `profiles\q4_expert_profile.bin`, `manifest.json`,
`SHA256SUMS.txt`. Console fix commit **`86964a78f`** is included; the release tree is clean.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `13f0129cf07a7c428b330a9d1d1f33b52959da5cf6baf53ed8b01e6333f89536` |
| `ninfer-serve.exe` | `93f6d85138a4aacfc1080e0ae97eb6ee8e97816788bb0f0a29ea50f2cb122378` |
| `ninfer-perplexity.exe` | `958f217f391a4a0e8c384dc015b8d779420a7fd73a86fc715e5e871ad7772a93` |
| `ninfer_bench.exe` | `6e945f06a9feab4936b3a96eb196101dc8afb65da1b435b801a8d06f5303cd01` |

Build integrity: those four hashes are the exact gate binaries. A post-gate verification rebuild
at 02:58 from unchanged sources re-linked the programs and changed only the PE link timestamp
fields (TimeDateStamp and its debug copy), not executable code bytes. Restoring the original gate
link seconds reproduced all four gate SHA-256 values byte-for-byte; the subsequent rebuild check
reported `ninja: no work to do` (`.temp/release_final/final3_build_recheck_after_timestamp.log`).

### What changed since final2

- **Adaptive hot-set is a controller state machine, not an env-gated recipe feature.** For
  q4native, the default is `policy=dynamic`, `phase=bootstrap`, `adaptive=true`; decode route
  counts are collected and the controller moves to `phase=profiled`
  (`profile=adaptive://route-counts`) at an idle boundary. Default sample floors are 65,536 total
  and 1,024 per layer (env-overridable); coverage monitoring keeps the seat set, rebuilds on
  drift, or falls back to dynamic placement. Explicit `NINFER_EXPERT_PROFILE`,
  `NINFER_EXPERT_PROFILE_ADAPTIVE=0` and `NINFER_EXPERT_PROFILE_POLICY=off` still override; a
  named `policy=auto` still selects static bucket/KV files.
- **Precision is a first-class long-context line again.** Its default selection is
  `policy=auto-seed`, `phase=profiled`, `adaptive=true`, seeded from the existing model profiles
  directory **`R:\model\qwen4_35b_a3b\profiles\expert-profile-4k-rk4v4.bin`** by the controller
  (bucket/KV policy candidate; **no env gate**). After the startup WDDM shrink, the idle geometry
  reconcile re-plans seats; state then reports `profile=adaptive://route-counts`, switches 1,
  generation 2 while policy remains `auto-seed`. The seed is a prior, not a fixed profile:
  adaptive monitoring/rebuild/fallback stays enabled.
- **e2 has no static host seats and remains outside the adaptive hot-set.** Its matrix state
  shows `adaptive=false` and empty policy/phase/profile fields (not applicable); the streamed
  per-expert path is unchanged. The q4native + precision state machine replaces the old
  precision governor-disable workaround from the intermediate candidate.
- **WDDM governor is enabled for all variants under an applied controller recipe.**
  `NINFER_CONTROLLER_RECIPE=1` + an applied recipe is still the governor gate; all
  q4native/precision/e2 matrix state snapshots show `wddm_governor.enabled=true`, and
  `NINFER_WDDM_GOVERNOR=0` remains the diagnostic opt-out. For precision adaptive, shrink is
  bounded by the adaptive seat-geometry floor: request `18280 -> 17802` MiB, applied
  **`18280 -> 17807` MiB**, `active=true`, `pool_shrinks=1`; the governor remains enabled and
  will not shrink below 17807. q4native/e2 stayed enabled/inactive in the matrix. Pool shrink is
  in-process one-way until restart.
- **Qwen4Exp 4K prefill is ~25% faster**: `4fdd1808c` defaults skip the residency scan and build
  the upload key list from the district route union; `e98d64fcd` makes the prefill-only skip of
  the host-tier fill the Qwen4Exp default, removing tier-mutex contention with `upload_one`.
  A/B prefill 2,070/2,120 -> 2,630/2,610 tok/s (+25%); PPL
  `58.44482751939437`, tsv sha `5b5c10854d47c256`, bit-identical to baseline; 24-id anchor
  unchanged. Qwen4-35B paths are unaffected.
- **Console state panel / startup controls** (docs §252 and below): the card shows recipe,
  hot-set state-machine fields, WDDM governor, controller requested→effective mode, and loop
  capacity; the operator-selected precision artifact is no longer redirected to q4native at
  long context (docs §259).

### Final gates on the ad35a24eb gate binaries (docs §258, single bench_mutex)

- **24-id golden + PPL, all PASS**:
  - q4native: `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161607 1.175399`.
  - precision: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`;
    PPL `overall 1441 0.163670 1.177825`.
  - native e2: `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`;
    PPL `overall 1441 0.161579 1.175366`.
- **q4native loop C4 parity: 43/43 PASS**; WDDM enabled=true active=false, pool_shrinks=0,
  `available_passes=[2]`.
- **clean4k continuous (no recipe/profile env)**: bootstrap → round1 wall **29.01 s**, decode
  **78.0 tok/s** → `phase=profiled, switches=1, generation=2, bucket=4k, coverage=.99945,
  route_samples=661760` → round2 **26.58 s / 87.5**, round3 **25.77 s / 92.3**; no hang/pivot
  refusal. The old pre-fix getenv loop was hoisted (`7e03fbb1e`).
- **Canonical clean short bench** (`ninfer_bench.exe --weights <q4native> -p 4096 -n 128
  --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`), dynamic placement:
  run1 pp4096 **12380.05 ± 12.26**, tg128 **185.19 ± 0.10**;
  run2 pp4096 **12366.29 ± 28.05**, tg128 **185.19 ± 0.23**. This is the clean-env decode
  restored from the final2 145.29 regression: `038fdf95a` limits automatic static route-profile
  selection to an applied controller recipe, so canonical clean again uses dynamic placement.
  These are window-specific single runs, not a new long-term mean.

### Precision recovery — final measurements (ad35a24eb, docs §248 addendum / §257–§258)

On the prior `7e03fbb1e` candidate, precision 4k had `new_suffix` 218.94 s (42 host-0 windows),
32k single hung >10 min, and 262k single did not finish. `ad35a24eb` fixes selection by adding
the controller-managed startup seed prior, precision route counting during dynamic bootstrap,
WDDM geometry reconciliation, and the adaptive shrink floor. Final matrix values (ad35 precision
serve gate hash above):

| precision arm (ad35) | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s | grow2/grow3 s | new_suffix s | again s | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k C1 | 20.6 | 6.720 | 1030 | 94.6 | 0.175 | 0.171 / 0.134 | **0.786** | 0.082 | 1 |
| 32k C1 | 21.1 | **12.646** | 3200 | 89.6 | 0.069 | 0.217 / 0.159 | 4.968 | 0.104 | 0 |
| 262k single | 19.1 | **206.880** | 1280 | 80.1 | — | — | — | — | 0 |

All six 4k/32k requests returned HTTP 200 with a 32-token budget; both 32k full C1 and the 4k
sequence now pass. The independent c1-decode final gate on the same binary recorded precision
4k `new_suffix` 0.82 s (host0=1), 32k single TTFT/wall 22.88/23.23 s, and 262k single
TTFT/wall 210.52/210.88 s, WDDM enabled+active, pool_shrinks=1, no cudaError/hang. The 262k
single is deliberately a single cold request, not a multi-turn 262k precision gate.

### Stability / performance matrix — Qwen4 and Flash-Next (docs §248 + report addendum)

Protocol: fresh server per arm; temperature 0, seed 123, no thinking, no speculative; C1
sequence = prime → same_prefix → grow_turn2 → grow_turn3 → new_suffix → same_prefix_again.
All 4k rows below are complete 6-request C1 sequences; all 32k rows completed. `warm` is cached
prefix-hit TTFT. Numbers are one window, not multi-rep means.

**4k C1** (prompt ≈4,039 tok; warm cached 4,027 for Qwen4 / 4,013 for Flash-Next):

| artifact | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s | new_suffix s | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | 8.6 | 1.011 | 4140 | 52.6 | 0.109 | 0.706 | 0 |
| Qwen4 precision (ad35) | 20.6 | 6.720 | 1030 | 94.6 | 0.175 | 0.786 | 1 |
| Qwen4 e2 | 33.2 | 3.434 | 1190 | 56.5 | 0.030 | 3.210 | 0 |
| Qwen4Exp IQ3 full | 16.6 | 2.933 | 1940 | 28.8 | 0.166 | 0.394 | 0 |
| Qwen4Exp e2 v5 | 87.3 | 26.360 | 154 | 9.7 | 0.407 | 0.873 | 4 |
| Qwen4Exp native full | 17.2 | 3.709 | 1110 | 15.6 | 0.216 | 0.601 | 0 |

**32k C1** (prompt ≈31,038 tok; warm cached 31,031 for Qwen4 / 31,017 for Flash-Next):

| artifact | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s | new_suffix s | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | 8.1 | 4.188 | 7450 | 54.1 | 0.105 | 3.695 | 0 |
| Qwen4 precision (ad35) | 21.1 | 12.646 | 3200 | 89.6 | 0.069 | 4.968 | 0 |
| Qwen4 e2 | 36.2 | 17.166 | 1810 | 54.3 | 0.051 | 16.939 | 0 |
| Qwen4Exp IQ3 full | 16.6 | 10.639 | 3190 | 23.2 | 0.195 | 0.399 | 0 |
| Qwen4Exp e2 v5 | 60.1 | 144.575 | 215 | 4.7 | 0.734 | 0.921 | 20 (hang 3) |
| Qwen4Exp native full | 16.6 | 14.333 | 2170 | 20.8 | 0.189 | 0.537 | 0 |

**262k cold (≈261,554 tok)**: q4native full sequence cold **34.083 s** / 7690 tok/s prefill /
52.1 decode; warm hit 0.149 s (261,547 cached), grow2/grow3 0.328/0.234 s, new_suffix 33.592 s
(cached 0), same_prefix_again 0.193 s (261,547 cached). Qwen4 q4 e2 single cold **148.883 s** /
1760 tok/s; ad35 precision single cold **206.880 s** / 1280 tok/s (see above). Warm/grow at
262k were not run for e2 or precision. **Flash-Next 262k was not run** (already known ~96 MiB
free and ≥20 min prefill; not counted as pass or fail).

**C8 4k (q4native only)**: ready 11.6 s; two waves of 8 requests = **16/16 HTTP 200**,
32-token budget; wall **9.57 s → 8.56 s**; prefill 3,610–5,550 (mean 4,941) tok/s, decode
24.8–84.9 (mean 42.4) tok/s, TTFT 1.2–8.6 s; **wave 2 cached=0 on all 8 lanes (no C8 prefix
reuse observed)**; no error/hang. No other variant's C8 was tested.

**Memory / state**: Qwen4 q4native ready free 1,278–1,312 MiB; q4 e2 free 935–957 MiB, host
free 38–45 GB. Precision ad35 `free_after_mib=0.0`, WDDM active, one shrink to the 17,807 MiB
floor, free 227.6–248.5 MiB (tight but functional), host free ~12.6 GB. Qwen4Exp e2 v5 has
only 1.56–2.20 GB host free and is the slow boundary config; IQ3 full leaves 17.9–24.6 GB;
native full leaves 20.9–21.6 GB. Qwen4 recipe governor is enabled for all three; Flash-Next has
no recipe, so its `wddm_free=-1` means not applicable. Native full warmup has 60/61 non-fatal
`[preheat] tier fill … every slot is in flight` messages; zero cudaError, all requests 200.

**Provenance — the matrix is two builds, not one.** The 13 successful non-precision arms
(Qwen4 q4native/e2, three Flash-Next artifacts, C8) and the LMCache run use **7e03fbb1e** serve
sha `C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`; only the three precision
rows were re-run on **ad35a24eb** serve sha `93F6D851…22378`. ad35 changes precision selection
only; the other five artifacts/C8/LMCache were not re-run on ad35. Do not read the table as
same-exe data for every row. Full per-arm commands/state JSON are under
`.temp/stability_ttft/mx/` and the report `docs/maintainer/qwen4-variant-stability-matrix-2026-12-21.md`.

**LMCache (7e03 build, q4native, 262k config, T1)**: new-process restore two requests both
`cached=6008`, content OK, TTFT 4.38/4.35 s (queue 4.1/4.0 s; engine-wall 0.29/0.37 s); cold
store 1.47 s. T2/DiskKvTier roundtrip was not repeated. The `NINFER_TIER_PLE=0` off arm failed
to start with the host-arena allowance snapshot error; it is not claimed as complete.

### Console — state panel, startup-only controls, precision artifact kept

- The fleet card is driven by verbatim `/api/control/state`: recipe (enabled/applied/variant/
  family policy/profile/startup→active mode/concurrency/chunk/auto-safe/restart_required/live
  fields), hot-set state machine (phase/policy/adaptive/bucket/kv/mode/coverage/baseline/
  confidence/low_windows/generation/switches/route_samples/last_switch_ms/profile/key/reason),
  loop (mode/active_passes/bypass/max/default/available), WDDM governor (enabled/active/free/
  pool_shrinks), and controller requested→effective/live/mode_live/sequence/detail. Header mode
  buttons follow `requested_mode`; WDDM's effective-stable overlay no longer mislabels auto.
- Hot-set adaptive/policy/profile controls are **startup-only** env choices (validated
  `console_env` white-list): adaptive 0/1/default, policy default/auto/off, bucket 4k/32k/262k
  (explicit auto only), explicit profile existing file, WDDM 0/1/default, legacy preset 1.
  There is **no runtime hot-set API**; restart is required. Explicit page values override the
  preset, and an explicit operator env wins over both. The old q4native 262k/C4 tuned preset is
  opt-in only (`NINFER_CONSOLE_TUNED=1` or checkbox); default stays dynamic/adaptive.
- The console no longer silently redirects a selected precision model to q4native when
  `max_context >= 20480` (old 2026-12-16 auto-line removed; helper keeps the operator's Path and
  only annotates q4native; README and `test_console_env.py` updated). Live verification
  **`.temp/release_final/console_live_final3b.out` → `console live integration: ok`**:
  default `recipe=q4native/q4native-262k-c4 hot_set=dynamic/bootstrap adaptive=True`,
  WDDM enabled true/active false/pool_shrinks 0; explicit console_env =>
  `hot_set=auto bucket=4k adaptive=False`, WDDM enabled false; precision default =>
  `recipe=precision hot_set=auto-seed/profiled profile=adaptive://route-counts`,
  WDDM enabled true/active true/pool_shrinks 1. `console_live_results.json` has `ok=true`
  and records the precision launch model as `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`.
  The earlier `.temp/release_final/console_live_final3.out` failed exactly on this assertion
  because the old auto-line launched q4native; final3b is the fixed passing run.
- CPU tests: `python tools\console\test_console_env.py` → `console startup env: ok`;
  `node tools\console\test_console_loop.mjs` → `console loop dropdown: ok`;
  `node tools\console\test_console_control_state.mjs` → `console recipe/hot_set state: ok`.
  The console remains control-path only (no CUDA context).

### Qwen4Exp and Flash-Next artifacts / performance work

- **Qwen4Exp prefill defaults**: see the ~25% result above (`4fdd1808c`, `e98d64fcd`); earlier
  ensure-scan/route-union default was +4–9% at 4K before the host-fill skip. This does not alter
  numeric decisions (same reads/set/order; PPL bit-identical).
- **Flash-Next IQ3 full artifact is complete**: GGML IQ2/IQ3/IQ4 experts with
  `text+vision+mtp+dflash2` components, 73.09 GiB / 4 files, at
  `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_full.ninfer` (with its
  `expert-profile.bin` sibling). Matrix: healthy at 4k/32k; no C8/262k run.
- **Native Path A full artifact is complete/loadable but performance-negative on this host**:
  q4native-style q4_g64_fp16 gate/up + q5_g64_fp16 down, 97.57 GiB / 5 files, at
  `R:\model\qwen3_8_flash_next_iq3xxs_native_full\...\...native_full.ninfer`. On 4090 24 GB /
  64 GB host it is ~−61% 4K prefill and ~−74% decode vs IQ3 full because static seats are
  disabled (20k slots for a 36k complement; host grant ~29.7 GiB cannot pin the complement).
  It is experimental, not a replacement for the IQ3 full performance line.
- **Path B fused int8-IQ prompt experts is opt-in only**: `NINFER_GGML_GROUPED_IQINT8=1`
  (Flash-Next only; default off). Kernel event −36% median / −26% trimmed mean, but
  end-to-end prefill only **+2–4% (noise-limited)**; PPL −0.51% (58.44483→58.14662) and
  **not bit-exact** (greedy diverges at token 7). Requires hidden=2560/inter=640/gate-up
  in {6..10}/down in {3,4}; Qwen4-35B paths unchanged. Not a default.
- Other retained work from final2 remains: all-variant separate recipes and earlier WDDM
  per-bank shrink; runtime multi-T loop console/auto; Qwen4 dual-coda T2/T3 only (T>3
  unsupported); Qwen3.8-27B dense loop T2/T4/T8 C1–C4 (C8 untested); Flash-Next qwen4_exp hc4
  loop T2/T4/T8 C1 max-context 8192 (no golden, multi-outcome accepted); external
  tier/LMCache T2 C1/C2 + T3 C1; `NINFER_TIER_PLE=1` default only under the eligible recipe.
  See the final2 section below and docs §250–§258 for the state-machine/precision changes.

### Known limits / not claimed

- **Precision 262k is single-cold only (206.88 s matrix / 210.52 s gate), not a full multi-turn
  262k precision gate.** 32k full C1 now passes and 4k full C1 passes; 262k warm/grow were not
  run. Its WDDM margin is only ~228–248 MiB and `free_after=0` at startup; treat as tight.
- **Flash-Next 262k not run** for any of the three artifacts; C8 only q4native 4k, where wave 2
  had no prefix reuse (cached 0 on all 8 lanes). No other C8 variants.
- **Matrix provenance is two builds**: only precision rows are ad35; the remaining five
  variants, C8 and LMCache are 7e03. ad35's other-variant absence of changes is lead scope
  evidence, not a fresh same-exe rerun. Matrix is single-run per arm with WDDM clock
  variability; use for feasibility/boundaries, not high-precision benchmarking.
- **LMCache** evidence is q4native T1/262k-config only (7e03); not rerun on ad35, T2/other
  variants not retested, and the `NINFER_TIER_PLE=0` off arm did not start due to host arena.
- **Qwen4Exp e2 v5 is a heavy boundary config**: 118 GB artifact, host free 1.56–2.20 GB,
  32k cold 144.6 s with 20 host-0 windows and 3 hangs (all requests still 200); not a stable
  production recommendation. Native full has 60/61 non-fatal preheat refusals and is
  performance-negative; Path B stays opt-in and non-bit-exact.
- **Hot-set is not applicable to e2** (no static host seats; matrix state `adaptive=false` with
  empty policy/phase), and it is not part of the q4native/precision controller learning path.
  Adaptive evidence is 4k/clean + C1 gate
  sequences; precision 262k uses the 4k seed prior, and a full cross-bucket long-run
  precision sequence was not recorded. WDDM governor only exists under an applied controller
  recipe; without `NINFER_CONTROLLER_RECIPE=1` it is off even though adaptive hot-set operates.
- Console hot-set/profile controls are **startup-only**; no runtime API exists. The console
  only observes generation-related loop settings and does not submit requests; per-request
  `loop_passes` is API-client only. Old tuned preset explicitly opt-in.
- T3 C2/C4/C8, full-262k loop long prompt, 27B C8 and Flash-Next golden remain previous
  limitations. `NINFER_TIER_PLE`/sidecar scope is unchanged.

## 2026-12-21 — final2 release: adaptive hot-set default (q4native+precision), all-variant WDDM governor, multi-T console, 27B/Flash-Next loops, IQ3 full

Build: commit **`2d5e62586`** (`2d5e62586aba3f2477bb48c95d70df8a6fa0abc2`, clean worktree; final rebuild
verified `ninja: no work to do`). Release folder: **`R:\infer-a3b-release-20261221-final2`** (new; the
older `...-20261221`, `...-20261217` and the never-released `...-UNPUBLISHED-TEST` are kept unchanged).
Contents: four programs (`ninfer.exe`, `ninfer-serve.exe`, `ninfer-perplexity.exe`, `ninfer_bench.exe`),
runtime DLLs, `console/` (HTML multi-T loop selector + proxy), `docs/`, `profiles\q4_expert_profile.bin`,
`manifest.json`, `SHA256SUMS.txt`.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `b70437cc0f8bee5eddadcbdc6648aceb707835607986d5bc04aaba9ba0aaa6a5` |
| `ninfer-serve.exe` | `8c33aa4e75669862f71e2f25cbcdaa47c9164eb40fa22543e0456cdec8ffa3b5` |
| `ninfer-perplexity.exe` | `b496b566720f14935bbc6442e3a197bc9253f7f31802fd7a67086977d23064fa` |
| `ninfer_bench.exe` | `ec5ac5befd0c2bb4dcf8babe018cbba6f53d4c2bd5b6ae975f76bfa9bb1b54b1` |

### Final gates on this build (clean env unless noted)

- **24-id golden**: q4native `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
  precision `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`;
  native e2 `760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`.
- **PPL**: q4native `overall 1441 0.161607 1.175399`; precision `overall 1441 0.163670 1.177825`;
  native e2 `overall 1441 0.161579 1.175366`.
- **Unit**: `ninfer_controller_recipe_test.exe` → `controller recipe: ok`;
  `ninfer_kv_checkpoint_test.exe` → `ALL OK`.
- **Canonical short bench** (clean env, q4native,
  `ninfer_bench.exe --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`):
  run1 `12309.31 ± 162.40 / 131.55 ± 3.38`; run2 `12378.37 ± 5.43 / 145.29 ± 4.19`; run3
  `12349.99 ± 2.82 / 144.47 ± 1.86` (pp4096 / tg128). Prefill remains ~12.35k; **decode is lower than the
  previous release (184.80 → 145.29)** with the new default route-profile policy (clean env now selects the
  artifact `profiles/` hot set); recorded as measured, not forced to the old value.
- **Strict-recipe graph hash**: C1 4k64 1/1 sha `839c71ae…` (known pool); C8 4k24 8/8 wall 5.47 s,
  hashes `83349930 fa7111e2 95327eb9 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930` (all in the
  known outcome pool).
- **Recipe smokes** (`NINFER_CONTROLLER_RECIPE=1` + explicit legacy profile path as harness uses):
  auto free_after C1 **1134.9**, C2 **922.3** (2/2), C4 **887.3** (4/4), C8 **1001.3 MiB** (8/8);
  `auto_safe=false`, chunk=4096, startup `NINFER_TIER_PLE=1`, `restart_required=[]`, non-loop
  `controller.wddm_governor enabled=true active=false` (`free` 1006/765/741/821 MiB). C1 three-mode
  roundtrip: all POST 200, 24-token hash `83349930`, live Q=1, turns 3→8→1→3, order
  mixed-batch→mixed-batch-aggressive→serial-decode-first→mixed-batch, freeze 4→0→4→4; restart_required
  `[]` → `[NINFER_PREFILL_KEEP_TAIL_CAPTURE]` → `[EC, STREAM_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG,
  PREFILL_CHUNK (option)]` → `[]`.
- **Adaptive policy default**: launching with `NINFER_CONTROLLER_RECIPE=1` and **no**
  `NINFER_EXPERT_PROFILE` gives `/control/state.recipe.hot_set`: `policy=auto`, `adaptive=true`,
  `bucket=4k`, `kv_dtype=rk4v4`, `profile=R:\model\qwen4_35b_a3b_q4native\profiles\expert-profile-4k-rk4v4.bin`,
  key `q4native/4k/rk4v4/auto/...`, generation 1, switches 0; chunk=4096, auto_safe=false, governor
  enabled=true active=false.
- **q4native C4 loop gate** (final build, no explicit WDDM env): `run_loop_parity.py --lanes 4 --t2-cache`
  → **43/43**; `controller.wddm_governor enabled=true active=false free=876.1 MiB`, pool_shrinks=0; hot_set
  fixed-env/adaptive=false (the harness passes explicit legacy profile, so adaptive is intentionally off).
- **Console JS**: `node tools/console/test_console_loop.mjs` → `console loop dropdown: ok`.
- **DFlash2 console smoke**: ready 11.1 s; 139-token prompt → `OK` (2 tokens, stop, 2.10 s).
- **Referenced gates (not re-run in full on this exact exe; docs/evidence)**: Qwen4 C1/C2/C4/C8 loop and
  27B/Flash-Next smokes below; precision C1 262k WDDM off/on and adaptive switch via docs §235/§243/§244
  (`diag_c4_task11_final2.json`, `precision_gates_task11_final*.log`); 27B C1/C2/C4 T2/T4/T8 and
  Flash-Next T2/T4/T8 via `.temp/flashnext_loop/` logs and §220/§223/§217-219. The earlier-loop
  T1 sampling caveat (40/43 vs matched-stock 43/43) is unchanged.

### Task-11: adaptive expert hot-set (default for q4native + precision in the recipe)

- **Policy auto** (`NINFER_EXPERT_PROFILE_POLICY=auto`, default): picks the per-variant, per-context-bucket,
  per-KV-dtype file from `<artifact>/profiles/expert-profile-<bucket>-<kv>.bin` (bucket ≤8192→`4k`,
  ≤32768→`32k`, else `262k`; KV dtype bf16/int8/fp8/rk4v4…). Startup bucket comes from the launch
  ceiling (262k ceiling starts at 4k); runtime bucket uses the **actual request prompt_tokens** at the next
  idle boundary. Root `expert-profile.bin` (precision all-zero) is untouched and remains the legacy fallback.
  Candidate order: exact bucket-kv → bucket-kv-mode → bucket-mode → bucket → kv-mode → kv → mode →
  `-4k-fallback` → `-legacy.bin` → `.bin`.
- **Default-on adaptive** for q4native **and precision**: when `NINFER_CONTROLLER_RECIPE=1` is applied
  (262k Generation q4native/precision) and `NINFER_EXPERT_PROFILE` is not explicitly set, the recipe sets
  `NINFER_EXPERT_PROFILE_ADAPTIVE=1`. Explicit `NINFER_EXPERT_PROFILE=...` (fixed profile, e.g. the loop
  harness legacy path) or `NINFER_EXPERT_PROFILE_ADAPTIVE=0` opts out; explicit profile can still re-enable
  with `ADAPTIVE=1`. `NINFER_EXPERT_PROFILE_POLICY=off` restores old discovery. e2 has no static host seats
  (not applicable).
- **Collection / re-seat**: q4native counts route ids already host-visible in decode (no extra GPU→host
  readback/sync); precision's GGML host-leg `split_moe_ffn` resident `static_partition` branch does one
  **tiny D2H + stream sync per decode layer only when adaptive is enabled** and columns≤8. Counts feed a
  128×256 sample table; at an idle boundary (`min_samples` default 131072 total / 2048 per layer, cooldown
  60 s, hysteresis overlap<0.90 or gain≥0.005) the hot set is re-seated with stable seat indices (incremental
  uploads), retained caches dropped, graphs recaptured when applicable; static geometry mismatch after a
  WDDM shrink safely skips adaptive (dynamic fallback). `/control/state.recipe.hot_set` exposes
  policy/variant/bucket/kv_dtype/mode/profile/key/reason/fallback/adaptive/generation/switches/
  route_samples/last_switch_ms. Measured: q4native C1 1600 samples → generation 1→2, coverage
  0.9062→1.0000; precision C1 legacy-zero → 1600 samples coverage 0.8723→1.0000 (second window 4160
  samples → generation 3, switches 2; docs §243/§244). These adaptive switches were run with lowered
  throttle thresholds; default thresholds are as listed. **Limits**: adaptive counts only decode paths;
  no long full cross-bucket prompt run was recorded; WDDM shrink geometry fallback is dynamic; e2 not
  applicable; explicit fixed profiles/legacy behavior is unchanged by default.

### Variants and WDDM runtime governor

- **Three artifact variants have their own recipes**: q4native (fused resident experts + QSA streaming),
  precision (GGML host-leg), native e2 (per-expert streamed QSA). Precision/e2 no longer inherit the
  q4native 262k memory/QSA tuning; e2 recipe profile `qwen4-e2-262k-c1` only carries the two common env
  defaults. Recipe smokes for precision/e2 are covered by the variant gates above; q4native C1-C8 smokes are
  those listed above.
- **WDDM runtime governor covers all variants** (`ccb0c2ce3`: balanced per-bank expert-pool shrink).
  Under the recipe gate it is enabled by default; `NINFER_WDDM_GOVERNOR=0` opts out. Non-loop scenes keep
  the original pressure behavior: after sustained low free (`<700 MiB`), effective mode→stable,
  concurrency→1 when >1, retained context/prefix caches dropped, idle expert-pool shrink requested (per-bank
  balanced), whole-step decode graphs released and recaptured where supported; pool size itself remains
  one-way until restart. **Loop runtimes are also covered by default** (docs §227; the transient §226
  default-off was reverted): for loop-loaded scenes the governor keeps effective mode/concurrency and
  handles pressure as loop-specific cache invalidation/cold recompute (plus the later auto-fit/pool-relief
  work in §228/§229), rather than flipping T1 into the stable/shrunk-pool outcome. An explicit
  `NINFER_WDDM_GOVERNOR=1` is not needed; `=0` is the diagnostic opt-out. Startup auto-safe (free_gpu
  thresholds 22750/22500 MiB) still precedes the runtime governor. **Limits**: WDDM pressure behavior is
  empirical; pool shrink is one-way in-process; pressure transitions can drop retained prefixes (cold
  recompute) and shrink pool capacity; the loop C4 gate above was run with governor enabled and did not
  trigger.
- **WDDM all variants** was validated on q4native/precision/e2 (docs §235, §244); precision's adaptive
  static-seat geometry safety-skip is noted above.

### Loop support — runtime multi-T console, 27B and Flash-Next

- **Runtime multi-T console/auto** (§222, §224): `/control/loop` accepts `{"mode":"auto"|"off"|"t2".."t8"}`
  (and query form) plus legacy `{"passes":N}`/`{"bypass":...}`; `/control/state.loop` exposes `loaded,
  bypass, passes, active_passes, default_passes, max_passes, mode, available_passes`. **auto semantics**:
  requested controller mode `auto → default_passes` (startup default 2), `performance → capacity(max_passes)`,
  `stable → 1/off`; explicit `tN` is independent of controller mode; WDDM effective-stable overlay does not
  re-resolve auto T. A per-request `loop_passes: N` (1..capacity) is saved/restored around the request.
  Changing T re-folds LoRA weights at the request gate without restart and releases the baked whole-step
  decode graph (one-way; eager until restart). Startup capacity defaults to adapter `max_passes`
  (Flash-Next/27B 8, dual-coda 3); `NINFER_LOOP_MAX_PASSES=2..8` can lower it; runtime auto-fit capacity to
  free device budget (`cff9c8342`) filters `available_passes` and logs `[loop] auto capacity`. **T>8 is
  rejected** by the loader (T9 error); HTML header has a Loop select
  (`自动 / 关闭 / T=2..T=max`) driven by `available_passes` and restored from `mode`; JS test passes.
- **Qwen4-35B dual-coda**: T=2/T=3 supported and tested; **T>3 unavailable** (dual-coda adapter contains only
  pass_1/pass_2). C1 graph/eager T3 43/43, C2/C4/C8 T2 gates pass; external tier/LMCache T2 C1/C2 and T3 C1
  pass; full-262k-token loop long prompt **not measured** (long C2 test was 6084/6091-token prompt @262144,
  cached 6078). T2/T4? no: T4/T8 not available for Qwen4.
- **Qwen3.8-27B dense non-HC (v2 gated_workspace)**: T2/T4/T8 C1/C2/C4 gates pass by default (no env;
  cold=hit, T1/after stock `24daac` for C1); default loop keep-tail capture and dense-loop multi-lane
  device StateImage=1 fixes; 168 hooks; **C8 27B untested**; no golden for the loop outputs; multi-outcome
  accepted; T>8 rejected; 27B loop only on its dense non-HC path (not qwen4_exp/Flash-Next path).
- **Flash-Next (qwen4_exp hc4, v3 gated_workspace)**: T2/T4/T8 tested at **C1, max-context 8192**;
  T1-after = same-exe stock `0ac9…`; T4 is sequence-dependent multi-outcome (e.g. `4406…` with T1 warm
  vs `5baa…` with T1 cold; cold=hit in each sequence), T8 stable `ab1fe0…`; **no Flash-Next golden**
  (only hook/T1-stock/size/NaN/T1-after checks); T>8 rejected; 27B is a different adapter path
  (not supported by the Flash-Next v3 hooks).
- **External tier/LMCache**: `NINFER_TIER_PLE=1` is **default-on in the eligible recipe only** (outside
  the gate default off; explicit `NINFER_TIER_PLE=0` opts out). LoopState payload/sidecar v2 covers
  pass≥1 KV/StateImage/QSA tail/stream; T2 C1/C2 and T3 C1 external restore pass. WAL v2 does not carry
  sidecars (safe miss); T≥2 external restore outside the tested C1/C2/T3 cases remains untested/refused;
  only T=2/T=3 tested for loop; full-262k loop long prompt not measured. Streamed 262k QSA tier restore
  and PLE/QSA sidecar paths are fixed (§192/§198/§207).
- **Previous loop limits retained**: T2 multi-outcome accepted (greedy non-determinism; gate is cache/T2
  hit + T1 stock subset); local loop state sidecar 64 MB/pass/checkpoint; C8 loop needs matched keep-tail
  (controller sets KEEP_TAIL_CAPTURE=1 when loop runtime is requested; non-loop C8 keep_tail=0; explicit
  env wins); no real external T3 C2/C4/C8; concurrency mixed T2 multi-outcome noted.

### Flash-Next complete artifacts, Path A/B, and other new work

- **Flash-Next IQ3 complete artifact** (`components text+vision+mtp+dflash2`, 73.09 GiB, 4 files) is built
  and verified at `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_full.ninfer` (with its
  `expert-profile.bin` sibling). It keeps GGML IQ2/IQ3/IQ4 native experts. Complete converter
  (`--copy-components-from` / uses/resources carry-over) is in `54da45ea1`.
- **Native Path A full artifact** (q4native-style q4_g64_fp16 gate/up + q5_g64_fp16 down; 97.57 GiB, 5
  files) is complete/loadable/runnable with spec at
  `R:\model\qwen3_8_flash_next_iq3xxs_native_full\qwen3_8_flash_next_iq3xxs_native_full.ninfer`, but
  **performance is negative on this 4090 24 GB / 64 GB machine**: 4K prefill −61%, decode −74% vs IQ3
  full. Cause is host capacity: static seats disabled (20k slots for 36k complement experts; host grant
  ~29.7 GiB can't pin the complement), not the kernel. It is an experimental artifact only, not a
  replacement for the IQ3 full perf line (docs `qwen4exp-native-artifact-full.md` §236.5).
- **Path B fused int8-IQ prompt experts** (`NINFER_GGML_GROUPED_IQINT8=1`, Flash-Next only): **opt-in,
  default off**. Kernel event −36% median (−26% trimmed mean); end-to-end prefill only **+2–4%
  (noise-limited)**; PPL −0.51% (58.44483→58.14662) but **not bit-exact** vs default (greedy diverges at
  token 7; same tolerance class as int8-MMA, not default). Not adopted as default; requires hidden=2560/
  inter=640/gate-up∈{6..10}/down∈{3,4}; Qwen4-35B paths unchanged. (docs §241)
- **Other retained fixes**: DFlash2+streamed-QSA 262k crash fixed (opt-in), startup auto-safe thresholds,
  C1 chunk>4096 recipe cap, C8 chunk4096+EC15300, C8 loop controller keep-tail, DFlash2 console smoke.
- **Known untested/limits**: full-262k loop long prompt not measured; T3 C2/C4/C8 untested; >T8 rejected;
  no golden for 27B/Flash-Next loop; T2/T4 multi-outcome accepted; adaptive long cross-bucket runtime not
  long-run; precision adaptive uses a small per-decode-layer D2H+sync only when adaptive on; WDDM shrink
  one-way until restart; WAL sidecar not persisted; Path B not default; Path A perf negative; LMCache
  sidecar default is recipe-only; earlier 262k perf snapshot (§184/§187) is reference only (not re-measured
  on this exe); canonical bench decode is 145.29 on this build (recorded above).

## 2026-12-21 — final 262k release: loop T=2, streamed tier / LMCache sidecar, DFlash2 fix, WDDM auto-safe

Build: commit **`6fcc0b89f`** (worktree clean; final rebuild verified `ninja: no work to do`). Release folder:
**`R:\infer-a3b-release-20261221`** (new; the older `R:\infer-a3b-release-20261217` is kept unchanged;
the never-released `R:\infer-a3b-release-20261220-UNPUBLISHED-TEST` folder was not touched and is not
part of this delivery). The folder contains four programs (`ninfer.exe`, `ninfer-serve.exe`,
`ninfer-perplexity.exe`, `ninfer_bench.exe`), the runtime DLLs, `console/`, `docs/` (this file and
`canonical-benchmark.md`), the learned expert profile `profiles\q4_expert_profile.bin`, `manifest.json`
and `SHA256SUMS.txt`.

| program | SHA-256 |
|---|---|
| `ninfer.exe` | `2e545a14d0043c763cfbd0893e998cae6f3a81eb52559583e4b5fd7a78161ec5` |
| `ninfer-serve.exe` | `8322320149073c9c88ad164155dfe44bcd18fe4de507577a25d49d0925582a7f` |
| `ninfer-perplexity.exe` | `d45376a3ce0df6e2d440952fbafa290f31fc8a82b9015cb4b6881952bc83f390` |
| `ninfer_bench.exe` | `6ef4385734127435f080e87253ae7bf379e129d2aea4288d6fb6fdf2f7896b65` |

### Release-blocker fixes in this build

- **DFlash2 + streamed-QSA 262k crash fixed.** Root cause: the tier-event diagnostic argument in
  `qsa_mix` read `active_qsa_table_rows_host_[0]` on a verify rectangle, whose host metadata span is
  empty (`target_verify_batch` binds only device tensors). Guarded `tier_event_row` at all four
  `qsa_tier_event` sites. Console-mode q4native 262k C4 (`--vision --spec dflash2 --draft-tokens 12`)
  now starts (ready 11.1 s final build) and a 139-token short request answers `OK` (2 tokens, stop,
  2.10 s). DFlash2 remains opt-in.
- **WDDM free-memory auto-safe in the controller recipe.** With the gate enabled, the recipe reads
  `cudaMemGetInfo` at startup: `free_gpu < 22750 MiB` → chunk 2048 (allow_big=0); `< 22500 MiB` →
  conservative geometry EC14000 / slots32768 / state1 / chunk2048. `NINFER_RECIPE_AUTO_SAFE=0` turns
  it off; thresholds are env-overridable. `/control/state.recipe` reports the actually applied
  profile (`auto_safe`, `prefill_chunk`, loop flags; startup_env_defaults/restart_required use it).
  The console tuned preset gets the matching NVML free check. The 600 MiB warn guard remains; a
  startup probe cannot cover another process taking GPU memory later.
- **C1 chunk cap is a recipe rule.** `apply_controller_recipe_defaults` owns `prefill_chunk` (C1
  auto/performance 4096, stable 2048). Measured on this build: CLI `--prefill-chunk 8192` logs
  `prefill_chunk 8192 [argv:10]` but `[recipe] mode=auto C=1 ... chunk=4096`. C8 primary remains
  chunk4096 + EC15300 (log: `chunk=4096 EC=15300MiB ... keep_tail=0` for non-loop). The C1 >4096
  degradation is GPU FFN wait (`[ffn] route` 11.79→19.18→60.25 ms/layer at 4096/6144/8192; ensure flat
  0.5–0.8 ms; no WDDM signature), not a memory-pool problem; the recipe cap is the mitigation.

### Loop T=2 (local prefix reuse) — gates and limits

Loop pass>=1 KV and StateImage (GDN/hidden + QSA tail) now live in local checkpoints; a T2
same-depth hit restores source+dest extra state and representative extras are zeroed. Local T2
prefix reuse is enabled by default (the temporary fail-safe is removed, commit `db3a651ed`).
- **Full A gates (no NINFER_LOOP_UNSAFE_PREFIX_REUSE): C1 graph 43/43, C1 eager 43/43, C2 lanes2
  43/43, C4 lanes4 43/43, C8 lanes8 43/43.** T1 outcomes are stock subsets; T1-after-T2 is exact
  (`4a66`).
- **C8 loop needs keep-tail capture.** `6fcc0b89f`: when `NINFER_LOOP_ADAPTER` is non-empty and
  `NINFER_LOOP_EXPERIMENT` is set, the controller recipe selects `KEEP_TAIL_CAPTURE=1` for C8
  auto/performance (explicit env wins; non-loop C8 stays 0). Final-build check with
  `.temp/loop_parity/run_loop_parity.py --lanes 8 --t2-cache` (harness loop env + its existing
  leaf-host/slots8192 overrides, no explicit keep-tail env) gave **43/43**: startup state
  `loop_runtime_requested=true`, `loop_capture_override=true`,
  `startup_env_defaults.NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`, `restart_required=[]`; ready 13.59 s;
  T2 cache hits e.g. cached=[1250,1250], 1245/1224/1237/1267 all PASS. Non-loop C8 auto still logs
  `keep_tail=0`.
- **Limits (must be read with the above):** only T=2 was tested (T>2 untested); external LMCache /
  third-tier T>=2 restore is a safe miss (refused); T2 multi-outcome is accepted (greedy
  non-determinism; gate is cache/T2 hit + T1 subset, not hit==cold); local loop sidecar is
  **64 MB per pass per checkpoint** (≈448 MB at T8); the long T2 test used a 6084/6091-token prompt
  at max_context 262144 (cached 6078, C2), **not** a full 262k-token prompt; pass>=1 StateImage was
  the last fixed residual (§200); local checkpoint only (no external T2 roundtrip).
- `NINFER_LOOP_ADAPTER` + `NINFER_LOOP_EXPERIMENT=1` request loop runtime; the loop flag is
  startup-scoped (no live `/control/loop` change to keep-tail after startup). C8 loop keeps EC15300/
  slots49152/state8/chunk4096 memory placement.

### Tier / LMCache (`NINFER_TIER_PLE`, default off)

- `NINFER_TIER_PLE=1` enables the PLE + QSA sidecar state-object path: PLE history/tail, QSA
  per-state-slot tail, QSA page-major index planes, and streamed-QSA blocks. **Streamed 262k QSA
  tier restore is fixed** (C1/C2 262k DiskKvTier and real WSL LMCache 6555 roundtrip OK):
  C1/C2 262k LMCache: store cold `OK` (cached 0), fresh-process restore `OK` with **cached 6008**,
  repeat restore OK, C2 two-lane concurrent restore `['OK','OK']` both cached 6008, no-env off path
  cold `OK` (cached 0). C2 also fixed the capture/publish race by dropping the non-forkable
  SharedPrefix point and keeping the private InputReplay capture when the env is on (§198).
- Default remains **off**; no-env path unchanged (24-id/PPL gates). WAL v2 does not persist the
  sidecar: replay followed by restore is a safe miss. Real LMCache tier test = WSL server 6555
  (C1/C2 262k); T>=2 external restore remains safely refused.

### Controller-owned recipe gate (`NINFER_CONTROLLER_RECIPE=1`)

Unset/0 keeps old behaviour. With the gate set, eligible q4native 262k Generation scenes
(C 1/2/4/8) use the measured profile for the startup `--controller-mode` and lane count; `/control/mode`
switches auto/performance/stable at runtime for the live parts. Explicit operator `NINFER_*` env
always wins; only `NINFER_EXPERT_PROFILE=<profile bin>` is needed beyond the gate.

```
set NINFER_CONTROLLER_RECIPE=1
set NINFER_EXPERT_PROFILE=R:\infer-a3b-release-20261221\profiles\q4_expert_profile.bin
ninfer-serve.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  --host 127.0.0.1 --port 11438 --max-context 262144 --max-concurrency 4 ^
  --kv-dtype rk4v4 --controller-mode auto --spec none --draft-tokens 0
```

| mode | C | EC MiB | QSA slots | state images | chunk | ALLOW_BIG | KEEP_TAIL | live Q | host tier window |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| auto | 1/2 | 16000 | 65536 | C | 4096 | 1 | 1 | C1=1, C2=8 | 524288 |
| auto | 4 | 16000 | 49152 | 4 | 4096 | 1 | 1 | 8 | 524288 |
| auto | 8 | 15300 | 49152 | 8 | 4096 | 1 | 0 (loop 1) | 8 | 524288 |
| performance | 1/2/4 | same as auto | same | C | 4096 | 1 | 0 | C1=1, C≥2=8 | 524288 |
| performance | 8 | same as auto C8 | same | 8 | 4096 | 1 | 0 (loop 1) | 8 | 524288 |
| stable | 1/2/4/8 | 14000 | 32768 | 1 | 2048 | 0 | 1 | 1 | unset (stable qsa policy) |

`performance` has the same measured memory placement as auto (not an independent faster memory
recipe); it differs in scheduling (`decode_turns_per_prefill` 8 vs 3, mixed-batch-aggressive, freeze
off, KEEP_TAIL_CAPTURE=0). `stable` is a conservative memory profile, not a long-context benchmarked
throughput recipe. Live on POST `/control/mode`: controller/policy mode, freeze policy/after,
decode turns per prefill, prefill/decode order, live `prefill_lane_quantum` (auto/perf 8 for C≥2,
stable 1; explicit env pins it). Restart-required: EC, QSA_STREAM_SLOTS, STATE_IMAGE_DEVICE_SLOTS,
QSA_HOST_TIER_WINDOW, ALLOW_BIG/chunk, KEEP_TAIL_CAPTURE, HL_PIN_INCREMENTAL, placement/host flags,
QSA kernel switches, token-fast and loop flags; `restart_required` lists them (on C1 auto→perf:
`NINFER_PREFILL_KEEP_TAIL_CAPTURE`; stable: EC, STREAM_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG,
PREFILL_CHUNK(option)). `/control/state.recipe` reports profile, startup_env_defaults, live,
restart_required, `auto_safe`, `prefill_chunk`, `loop_runtime_requested`, `loop_capture_override`.

### Gates on this final build (2026-12-21, clean `NINFER_*` env unless stated)

- **24-id q4native** (`ninfer.exe`, fp8, max-context 1024, greedy): `760 1156 682 8194 1092 7701 310
  381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18` = **golden**.
- **PPL** (`ninfer-perplexity.exe`): `overall 1441 0.161607 1.175399` = **golden**.
- **Canonical short bench** (clean env, q4native,
  `ninfer_bench.exe --weights <q4native> -p 4096 -n 128 --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1`):
  run1 pp4096 **12368.81 ± 25.94**, tg128 **185.32 ± 0.33**; run2 (reported) pp4096 **12352.75 ± 5.26**,
  tg128 **184.80 ± 0.52** tok/s. (Reference 11,939.84 / 182.10; recorded as measured.)
- **Strict-recipe graph outcomes** (`k3_run.py --hash --cuda-graph`, §163 recipe + decode envs +
  `STATE_IMAGE_DEVICE_SLOTS=1`): C1 4k chars/64 new **1/1**, 64 tokens, prompt 1255, wall 0.98 s,
  sha **`4bc1b213…`** (one of the two known C1 outcomes); C8 4k/24 new 8 lanes **8/8**, wall 5.41 s,
  hashes `83349930 fa7111e2 95327eb9 8cc31ed0 396d2a2c 1f6d7d83 83349930 83349930` — all in the
  recorded §154/§161/§163 outcome pool.
- **Unit tests**: `ninfer_controller_recipe_test.exe` → `controller recipe: ok` (gate, profiles,
  env-default precedence, auto-safe startup profile, loop keep-tail helper/record);
  `ninfer_kv_checkpoint_test.exe` → `ALL OK`.
- **Recipe gate smokes** (gate + `NINFER_EXPERT_PROFILE` only, fresh server per C): C1 (three-mode
  roundtrip below) free_after **1116.0 MiB**; C2 auto free 935.2 MiB, 2/2 8 tokens, wall 1.225 s;
  C4 auto free 895.2 MiB, 4/4, wall 2.362 s; C8 auto free 1016.0 MiB, 8/8, wall 3.717 s. All
  `auto_safe=false`, `prefill_chunk=4096`, `loop_runtime_requested=false`, `restart_required=[]`;
  `[recipe] auto-safe: free_gpu_mib=23036.0 ... -> none` (thresholds not triggered). C2/C4/C8
  startup_env_defaults as in the table (C8 = EC15300/slots49152/state8/chunk4096/ALLOW_BIG=1/
  keep_tail=0 non-loop). C1 three-mode `auto→performance→stable→auto`: all POST 200, waves 1/1
  24 tokens hash **83349930**, live Q=1, turns 3→8→1→3, order mixed-batch→…→serial-decode-first→…,
  freeze 4→0→4→4; restart_required `[]` → `[NINFER_PREFILL_KEEP_TAIL_CAPTURE]` →
  `[EC, STREAM_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG, PREFILL_CHUNK (option)]` → `[]`.
- **C8 loop default keep-tail** (see loop section): 43/43, state loop flags and KEEP_TAIL=1.
- **DFlash2 console smoke**: ready 11.1 s, 139-token short request `OK` (stop, 2 tokens, 2.10 s).
- **Prior loop A gates** (§199/§200) on their builds: C1 A9/A20, C2 A10, C4 A11, C8 A19 all 43/43;
  final-build default C8 loop check above 43/43.

### 262k q4native performance snapshot (reference; §184/§187 env-injected, not re-run on this build)

| C | ninfer prefill tok/s | ninfer per-lane decode tok/s | wall s | free MiB |
|---:|---:|---|---:|---:|
| 1 | 7550 | 133.6–137.2 (max_new 64/128) | 35.24–35.88 | 1001.6–1026.7 |
| 2 | 7455 | 88.3 | 71.12 | 822.2 |
| 4 | 7170 | 38.75 mean (23.4–58.8) | 150.06 | 734.4 |
| 8 | 6625 | 31.4 mean (18.6–52.9), norm 31.9 | 324.4 | 844.2 |

C1 (state1/slots65536/EC16000/chunk4096) vs Strata 0.1.85 UD-Q4_K_XL no-spec (`--spec 2
--suffix-draft 0 --lookup-max-t 0`, C8 `--ple-io direct`, same prompts/seeds, 262k, max_new64,
greedy): Strata C1 prefill 6954.0 / decode 123.8; C2 6441.6–7772.5 (quiet 7721.5–7730.1) / per-lane
73.5 (quiet 78.4); C4 7495.5–7584.3 / 37.2 (quiet 48.2); C8 5813.9–6327.6 / 28.5 (quiet 29.4).
C8 per-lane decode is **31–32 tok/s in the current post-reboot environment without FAST**
(pre-reboot FAST runs 48–51). The 262k throughput numbers were measured on earlier intermediate
builds with env injection; only the 4k recipe smokes and clean-env gates above were re-run on this
final build.

### Known limitations / operational notes

- **Loop**: only T=2 tested; T>2 untested; external LMCache/third-tier T>=2 restore is a safe miss;
  T2 is multi-outcome (accepted, not bit-exact); local loop sidecar 64 MB/pass/checkpoint;
  T2 long test was ~6k-token prompt at 262144 max context, not a full 262k-token prompt; C8 loop
  relies on the startup controller keep-tail rule (explicit `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0`
  opts out at the cost of loop prefix reuse).
- **Tier/LMCache**: `NINFER_TIER_PLE` default off; with it on, C1/C2 262k real WSL 6555 roundtrip
  passes; WAL v2 does not carry the sidecar (safe miss); T>=2 external restore refused; no real
  external T2 roundtrip.
- **Memory**: WDDM slow windows can occur below ~500 MiB free (observed ~409 tok/s); 600 MiB is a
  warning not a guarantee; auto-safe uses startup free memory only (a later process can still take
  VRAM); prefer free >=600–700 MiB. C4/C8 recipe smokes measured 895.2/1016.0 MiB at free_gpu 23036.
- **C1 chunk>4096 degrades** (GPU FFN route/wait; recipe pins 4096; no kernel fix). **C8 chunk4096
  requires EC15300** (EC15700 + chunk4096 hits WDDM slow); non-loop C8 uses keep_tail=0.
- **DFlash2 is opt-in** and 262k C4 console path now works; not default. MTP path not covered by
  this release note.
- **Loop C8 non-loop short prompts** still use the strict keep_tail=0 merge-fold profile; with loop
  runtime requested the controller selects keep-tail=1 (startup-scoped).
- Strata comparisons are same-machine separate-run references (their own windows), not controlled
  A/B; C2/C4 quiet/slow ranges overlap ninfer's own variance.
- Older `R:\infer-a3b-release-20261217` is retained; the unpublished 2026-12-20 candidate is
  ignored. Model artifacts are unchanged; see manifest for paths/sizes/SHA256.

## 2026-12-17 — QSA 1M slow-window + merged-prefill fix release

Build: branch `qsa-host-tier-batch-pager`, commit `7b216e906` (on top of `9cbe3500f`).
Programs rebuilt 2026-12-17: `ninfer.exe`, `ninfer-serve.exe`, `ninfer_bench.exe`.
This release fixes the two defects found in the DFlash2 merged-prefill campaign and the
intermittent GPU slow window at the 1M-context streamed-QSA scene.

### Fixes

1. **Merged prefill QSA indexer OOB** (`b9275d049`, text.cpp): `TextContext::prefill_batch`
   computed `pass_visible` from each row's last *physical* rectangle column. A ragged tail row
   leaves its padding columns at position 0, so a mixed-progress merged pass (e.g. row A
   base=1024/live=1024 + row B base=3072/live=559) sized the streamed indexer for 2048 tokens
   while row B's queries sat at positions 3072..3630: score writes ran past the plan columns
   (`cudaErrorIllegalAddress` in `launch_indexer_streamed`). Now the last live column is read
   via `valid_columns`. Repro before fix: 8-lane 3.6k-token prompts, 2/8 then crash; after fix
   8/8 (also bit-identical feature hashes on same-shape short runs).
2. **GPU slow window at 1M** (`f56bb0fbe`, `7b216e906`): slow state was the streamed sparse GQA
   kernel doing the same work 10-100x slower with power ~102 W instead of ~290 W when device
   memory headroom was 0. Moved the QSA streamed coarse superblock index plane (~660 MiB at 1M)
   to mapped pinned host memory (`NINFER_QSA_INDEX_COARSE_HOST=1`) and, under vision at 1M,
   set Device StateImages to 1. The 1M auto profile now applies both by default.
   - no vision 1M default: free_after 457.9 MiB; 8-lane long-prompt tests 8/8 (3/3 runs,
     wall 4.84-4.89 s; a default non-forced run also 8/8 5.02 s)
   - vision 1M default: free_after 446.6 MiB; 8/8 (4/4 runs, wall 4.84-4.88 s, max gqa
     4.66-8.15 ms; a default non-forced run 8/8 5.31 s)
   - explicit env still wins; 262k and below keep the previous profile (Device StateImages 4).
3. Diagnostics (env-gated, off by default): `NINFER_DFLASH2_FEATURE_HASH_TOKENS`,
   `NINFER_DFLASH2_PACK_CONTEXT_PROBE`, `NINFER_QSA_FALLBACK_PROBE`.

### Gates (rebuilt CLIs, same as baseline)

- q4native 24-id (audit-doc first-400-char prompt, fp8, max_context 1024, greedy):
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
- q4native PPL: `overall 1441 0.161607 1.175399`
- Both gates run with streaming off (max_context 1024 / fp8), i.e. they confirm the ordinary
  numeric path is unchanged; the 1M streamed scene is covered by the 8-lane server tests above.

### Known limits

- The 1M fixes are tuned to the 8-lane streaming scene; a longer soak of the new default has
  not yet been recorded. The slow-window thresholds (free_after >= ~350 MiB) are empirical.
- Artifacts are unchanged; see manifest.json for paths/sizes/SHA256.
### Addendum 16:26 — console 262k/c4/vision default also covered

- The same slow-window class reappeared when the console launched this release at
  `--max-context 262144 --max-concurrency 4 --prefill-chunk 1024 --vision`: it fell back to the
  runtime default `n_slots = 32768` (680 MiB of slot storage at 262k) with 4 StateImages →
  `free_after` 0–137 MiB, prefill 409 tok/s, 102 W, hang lines (100k-token prompt: TTFT 1m22.8s,
  cancelled at 7m25s). This was **not** `max_concurrency >= 8`, so the 1M defaults did not apply.
- Fix: the `NINFER_QSA_STREAM_SLOTS` default cap (vision 4096 / non-vision 8192) now applies to
  `max_concurrency >= 4`, not only `>= 8`. Rebuilt binaries in this package (16:15–16:26).
  Measured on the exact console args: n_slots=4096, streamed_device 188.0 MiB, free_after
  532–614 MiB; 4-lane 3.6k-token waves 4/4 in 2.37–2.40 s (max gqa 4.69–5.41 ms); a
  95,594-token single prompt completed with TTFT 67.0 s / 1.43k tok/s.
- Re-run gates after rebuild: 24-id identical to the sequence above, PPL 1.175399 unchanged.
### Addendum 17:40 — Qwen4 template reasoning close (Strata qwen4_dialect parity)

- Strata upstream origin/main `4f07a6b18` (`terminal/serve/qwen4_dialect.py`) documents Qwen4-35B-A3B as a
  separate template: thinking ON ends the prompt with `<think>` (no newline), history turns are
  `<think>REASONING</think>CONTENT` with no newlines, and efforts are xhigh/high/low/off. Its signature is
  `Reasoning effort is set to` + `<function={function-name}>`; 27B/Qwen3.8 keep the canonical
  `\n</think>\n\n` framing.
- Bug: ninfer's XGrammar path used `exact_reasoning_framing = grammar != nullptr`, requiring the canonical
  close even for Qwen4. With tools (default `tool_constraints=Basic`) + thinking enabled, the model's
  `</think><tool_call>` never closed reasoning: `content=0`, `tool_calls=0`, reasoning contained repeated
  `<tool_call>` markup (session turn 37: 46k chars / 22,459 tokens until abort; turn 37 had zero tool/call
  events). `reasoning_effort=high` confirmed by model/selection and request/header seq 2220; no thinking
  budget was set (not a thinking-limit failure).
- Fix (Qwen4 only): detect the Qwen4 template via the upstream signatures, pass `kThinkClose` to the tool
  grammar and pass `exact_reasoning_framing=false` for Qwen4; all other models keep canonical. After rebuild:
  tools+high small test → reasoning 25 chars, **tool_calls streamed, finish_reason=tool_calls** (previously
  content 0/reasoning 483 repeating get_weather/tool_calls 0); tools+low same; no-tools+high still splits
  (content 51/reasoning 510). Gates: 24-id identical, PPL 1.175399 unchanged.
- Re-run of the 100k synthetic prompt hit the known prefill slow window again (409 tok/s/100W) and was

### Addendum 23:50 — the rebooted console starts without --vision

The StateImages=1 default now applies to every streamed >=262144 c>=4 profile (vision or not): the user's restarted console omitted --vision, so vision 4 images still applied and a 100,875-token request had TTFT 75s with 409 tok/s windows; broadening the default makes the current console pick SI1 (state_images=74891264). No-vision probes: SI4 50.5s vs SI1 49.1s, both fast. Gates unchanged.

### Addendum 23:20 — slow window fixed for vision 262k/c4: Device StateImages 1

After a reboot the slower vision scene still timed out (5/5 with 4 Device StateImages). A post-reboot A/B kept everything equal and only changed STATE_IMAGE_DEVICE_SLOTS:
- SI=1 (+/- coarse host): 35.5–38.8 s for the 95,594-token prompt, gqa max 68–94 ms.
- SI=4 (coarse host only): 60 s timeout, gqa max 193 ms; SI=4 default: 60 s timeout, gqa max 472 ms.
With identical selection counts and slot_misses per pass (previous round), only the image count changed the outcome. model_instance.cpp now defaults to NINFER_STATE_IMAGE_DEVICE_SLOTS=1 for vision with max_concurrency>=4 and max_context>=262144 (was only c>=8 at >262144). Built default repeats: 35.17 s / 35.55 s with state_images=74891264; 24-id and PPL gates unchanged.

  stopped; that is a separate open issue.
### Addendum 16:40 — c4..7 slots=8192 (4096 overflowed at long-context decode verify)

- The 16:26 build gave c4 vision `NINFER_QSA_STREAM_SLOTS=4096`: prefill became fast (95k prompt TTFT 55–67 s)
  but a long decode later failed with HTTP 500: `QSA demand resolver overflow even at a 64-query
  group` (text/layers/23 verify columns=13, 16:34:48, after ~2 min of generation). With 13 verify
  queries x up to 512 selected blocks the union can exceed 4096 slots.
- Corrected default: c4..7 streamed auto profile uses `NINFER_QSA_STREAM_SLOTS=8192` (c>=8 vision
  keeps 4096, c>=8 non-vision 8192). At 262k/c4/vision: n_slots=8192, streamed_device 273.4 MiB,
  free_after 544.4 MiB. Validation: 95,594-token prompt + 1024-token decode completed
  (TTFT 54.7–58.4 s, total 63.76 s), no resolver overflow; a 4-lane 3.6k wave was 4/4 in 2.4 s.
- Programs rebuilt 16:40 (ninfer-serve 16:37, other CLIs/bench 16:41). Gates re-run: 24-id identical,
  PPL 1.175399 unchanged.


Target: Windows x86_64, CUDA sm_89 (RTX 4090 24 GB). All numbers below are measured on that machine.

## Deliverables

| Component | Location | Notes |
|---|---|---|
| `ninfer.exe` | this folder | CLI generation / gates |
| `ninfer-serve.exe` | this folder | OpenAI + Anthropic API server, control plane |
| `ninfer_bench.exe` | this folder | warm-bench harness (prefill/decode) |
| precision artifact `qwen4_35b_a3b.ninfer` | manifest | K-quant experts, 23,965,591,040 B |
| q4native artifact `qwen4_35b_a3b_q4native.ninfer` | manifest | groupwise int8 experts, 21,029,565,952 B |
| loop adapter `Qwen4-35B-A3B-Loop.safetensors` | manifest | Strata v3 dual-coda Looped adapter |

The artifacts themselves are not copied into this folder on the same drive; `manifest.json` names them,
records their size and (when packaged with `-WithChecksums`) their SHA256.

## Verified behaviour

- No environment variables are needed for the default paths of either artifact.
- Precision 24-id gate: `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471`
- q4native 24-id gate: `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13`
- PPL: precision `14.093349`, q4native `14.046418`; q4native long-context `22.372624`.
- Loop: adapter loaded with `NINFER_LOOP_ADAPTER`; stock single pass by default. Runtime depth switch:
  `POST /control/loop {"passes":1|2}` (1 = stock bypass, 2 = the loaded depth; anything else is refused).
  T=1 is bit-identical to the stock model; T=2 is deterministic across runs.
- Concurrency (serve, c=8, no flags): q4native prefill aggregate ~14,733 tok/s, decode aggregate ~304 tok/s;
  precision prefill aggregate ~5.9k tok/s, decode aggregate ~67.6 tok/s.

## Throughput summary (warm bench / single request)

Warm-bench numbers move with the GPU clock window (documented ±5%); two windows are recorded so a
reader can tell the product from the window. "best recorded" is the 2026-12-13 window the ledger keeps
as the goal reference; "this window" is the 2026-12-14 release build verification.

| artifact | pp4096 tok/s (best / this window) | tg128 tok/s (best / this window) |
|---|---|---|
| precision | 6,929 / 6,635–6,647 | 84.1 / 81.6 |
| q4native | 12,169 / 11,498–11,650 | **184.0** / 177.6–178.4 |

The q4native per-request decode target (≥180 tok/s, no MTP, c=1) is met in the recorded goal window
(184.0) and sits 1.5–2% below it in the current window; the difference is the same ~4% window offset
that moves q4native prefill from 12.17k to 11.5k, not a code change (gates are bit-identical and the
release binaries were rebuilt from the same tree).

Per-request decode target (180 tok/s, no MTP, c=1) is met by q4native (183–184); the c=8 requirement is
met in the aggregate sense (starts, aggregate throughput, no obvious prefill/decode slowdown).

## Known deviations (accepted)

- **Precision-line 4K prefill target 9k is not met**: the measured ceiling under the K-quant + f16
  contract is 6.6–6.9k. The user accepted this after the evidence review (upstream CUDA K-quant prefill
  is AMD-only; the official 4090 community result for this model is 4.8k; the 9.4k/12k figure comes from
  the int8/A8 q4native line, whose numerics differ from the precision contract). See the ledger
  `docs/maintainer/qwen4-35b-strata-port-audit.md` §276–§280.
- Loop per-request depth override is engine-wide, not per request: the batched engine executes one layer
  stack per batch, so a mixed-depth batch is not representable. Use `POST /control/loop`.
- Coda `cd_omega` gating: the adapter API is complete (`loop_lora_add_gated_bf16`), but the loaded
  adapter's coda gate is the identity (cd_omega = 1.0), so no runtime flag plumbing is required for it.

## Gates and tooling

From the repo checkout:
- `tools\release\gate_ppl.ps1` — PPL gate harness (27B product); Qwen4 A3B gates are in the ledger.
- `tools\release\package_qwen4_a3b.ps1` — assembles this folder and writes `manifest.json`
  (`-WithChecksums` adds SHA256).

## Post-release verification (2026-12-14, controller / concurrency / loop / web console)

- Controller modes (`auto` / `performance` / `stable`) are wired for both product lines (qwen4exp 27B
  dense and qwen4-35b-a3b MoE): `POST /control/mode` applies, `GET /control/state` reports
  `mode_live=true` and an increasing sequence. For the dense 27B the freeze policy has no routed
  expert banks to act on, which the engine states in `detail`.
- Concurrency c=8: 35B-A3B served 16/16 requests (128 tokens each, aggregate 95 tok/s) and the
  packaged release served 16/16 (32 tokens, aggregate 69 tok/s); 27B served 16/16 (aggregate 222 tok/s).
  A loop-induced c=8 regression (unconditional KV-row rebind) was found and fixed before this build.
- Loop: available for qwen4-35b-a3b with `Qwen4-35B-A3B-Loop.safetensors`; not available for the 27B
  line (no matching adapter; the two local candidates are rejected by shape). Runtime on/off works in
  the packaged server: T=2 requests, switch to T=1, switch back, all 200.
  Start the engine with `NINFER_LOOP_ADAPTER`; switching to T>=2 additionally needs
  `NINFER_LOOP_EXPERIMENT=1` in this build.
- The repository web console (`tools/console/`) now has a Loop on/off button (state read from
  `/api/control/state`, writes forwarded to `/control/loop`); previously it only had controller mode
  and freeze. The `dashboard/` monitor remains read-only by design.
## Release folder (2026-12-14 correction)

The release folder on the R: drive is **`R:\infer-release`** (renamed from the earlier
`infer-a3b-release-*` name on the user instruction). It contains the three programs, their runtime
DLLs, `manifest.json` and `docs/`.

The manifest now lists every part of a multi-file v3 artifact: the precision artifact is
`qwen4_35b_a3b.ninfer` + `.part-0001` (37,972,334,616 B in total, SHA256 per part), and the q4native
artifact is likewise two parts (32,802,166,040 B in total). Copy both parts of an artifact together.

## Post-release verification: cache tiers (2026-12-14)

- PLE third-tier regression fixed: the KV tier no longer stores blocks for Qwen4Exp/PLE models and
  `tier_open` declines them instead of failing the request with `PLE cannot resume a restored
  context`. Measured: 200 on both the storing process and a freshly started process; the non-PLE 27B
  artifact still stores and reopens its tier block (request latency 1.45 s -> 0.63 s).
- LMCache with an unreachable endpoint leaves the cache off at startup (+~4.8 s) and does not change
  request latency; end-to-end LMCache still needs a live server to be accepted.
- KV host overflow (demote + Host->Device page-in) verified on Qwen4-35B-A3B; the SSD spill file
  writes, and the SSD tier directory works on the non-PLE artifact. An intermittent
  `cudaErrorIllegalAddress` was seen once on Qwen3.8-Flash-Next with bounded-window paging and has not
  reproduced in eight consecutive runs (recorded as a watch item in the audit ledger).

## Release contents: web console (2026-12-14)

The release folder now carries the web console in `console\` (`console.html`, `lcache_console.py`,
`console.cmd`, README). Start `ninfer-serve.exe` first, then `console\console.cmd http://127.0.0.1:<port>`
and open http://127.0.0.1:8099/ . The console proxies controller state/mode, KV freeze, loop toggles and
request monitoring to the packaged engine; it is served from the package, no repo checkout needed.

Corrected gates in this release: 24-id `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33`, PPL 1.177825 (precision), 1.175297 (q4native).

## DFlash2 true 16-row block (2026-12-14 round 7)

Draft windows above 7 now use a real 16-row block (anchor + 15 masks) instead of filler columns: rows
0..7 are the trained path (bit-identical), rows 8..15 run a second windowed-attention half with the
first half's keys in the ring. On a 2K prefill: k=12 70.2%/AL 8.53, k=15 58.0%/AL 8.53 (vs k=7
98.2%/AL 7.53); decode 81.5 / 71.3 vs 111.2 tok/s. `NINFER_DFLASH2_BLOCK16=1` forces the wide block.

## Console LMCache fix (2026-12-14)

The release console now ships `start_lmcache.cmd` and `l3_lmcache.sh` (they were missing from the
package, so the page's "启动 LMCache" button returned "script not found"). The WSL bridge's
status/stop process match is fixed, and `console.cmd` now defaults the engine's LMCache endpoint to
`tcp://127.0.0.1:6555` (WSL mirrored networking; override with NINFER_LMCACHE_ENDPOINT on NAT-mode
distros). Verified from the packaged console: start -> server_up in 8 s, /api/lmcache.json returns
metrics, stop -> stopped.

## Vision tensors + full reconversion (2026-12-14 round 10)

Both lines were rebuilt from the source GGUF with the corrected converter and now carry the vision
tower as real `vision/...` tensors (expanded from `mmproj-BF16.gguf`; Q6 patch / Q4 qkv / Q5 attention
output / Q4+Q5 MLP / Q8 merger, BF16 direct tensors); `--vision` runs the image tower (128x128 smoke
answer `White`).

- precision: `qwen4_35b_a3b.ninfer` 23,965,705,728 B sha256 `7a491ec9…248c` + `qwen4_35b_a3b.ninfer.part-0001`
  14,287,416,344 B sha256 `1013d57d…f807` (1,230 objects; 35.63 GiB; artifact id `d3866b87…cdf7`).
  Gates unchanged: 24-id `760 1156 369 30506 … 20 33`, PPL **1.177825**; MTP k=3/5/7 at n=128
  37.85%/18.07%/12.99%, DFlash2 1-token and 2K-prefill curves unchanged (k=7 AL 7.53, k=12/15 AL 8.53).
- q4native: `qwen4_35b_a3b_q4native.ninfer` 21,029,680,640 B sha256 `e6218a11…1f9d` + part
  12,956,095,000 B sha256 `9090f465…6583` (1,200 objects; 31.65 GiB); 24-id unchanged, PPL **1.175399**
  (old 1.175297; same 24-id, minor re-encode rounding).
- The old artifacts are archived under `R:\model\_archive\qwen4_35b_a3b_pre_vision_20261214\` and
  `..._q4native_pre_vision_20261214\`; the canonical precision continuation is now
  `qwen4_35b_a3b.ninfer.part-0001` (named after the entry as the converter writes it).

## q4native now carries MTP + DFlash2; console guards unsupported draft flags (2026-12-14 round 11)

- Cause of "missing component dflash2": the q4native artifact was text+vision only, while the
  console's saved launch form still sent `--spec dflash2 --draft-tokens 12 --lm-head-draft`.
- Console launcher now reads the artifact's components and drops draft/vision flags the artifact
  cannot serve, logging `# console: model has no 'dflash2' component ...` and returning a note; the
  engine's missing-component error lists the components the artifact does carry.
- q4native was rebuilt WITH MTP + DFlash2 + vision (same component set as precision): 1,230 objects,
  32.89 GiB; `qwen4_35b_a3b_q4native.ninfer` 21,029,692,928 B sha256 `a5e112b6…e684` +
  `.part-0001` 14,287,416,344 B sha256 `9ade6518…a79a`. Gates: 24-id unchanged, PPL 1.175399;
  MTP k=3 34.95%/AL 2.05; DFlash2 k=3 24.43%/AL 1.73; vision+DFlash2 smoke `White`.
- CUDA graph capture is disabled when speculative decoding is active (the MTP tail and pack-native
  DFlash2 synchronize inside a step; a fully resident q4native plan previously hit
  `cudaErrorStreamCaptureUnsupported`). No-spec q4native keeps its graph.
- Old q4native text+vision artifact archived under `R:\model\_archive\qwen4_35b_a3b_q4native_text_vision_20261214\`.

## stable 重定义 + 显式 auto 修复 + q4native 24GB 保护（2026-12-14 round 13）

- `--controller-mode stable` 从“关 KV 分层、KV 必须全 Device、装不下拒绝启动”改为 **host-backed**：KV host tiering 开、
  2 张物理 StateImage（其余走 Host 副本）、KV 优先下注（专家池拿剩余并走 host tier）、1:1 prefill/decode、并发只降不升、
  拨盘禁用、freeze 保持。实测 precision 262k/c=4 stable：startup 15.4 s、warmup 3.9 s、p27 4.3 s（`choice=B(kv-first)`,
  pool 10,716 MiB, KV 8,137 MiB, host tier 24,133 MiB）。
- 显式 `--controller-mode auto` 之前被 `generation_service` 的 `!= "auto"` 判定跳过，q4native c>1+context cache 时
  family defaults 的 `NINFER_CONTROLLER_MODE=performance` 会顶掉它；现默认值改为空串（未指定），显式 auto 会先锁定。
  实测日志 `[ctl] controller mode: auto (initial from the command line)`。
- q4native 长 prompt 超时定位：20.1 GiB 常驻权重 + 262k/c=4 runtime/state/workspace 在 24 GB 卡上 VRAM 超订，WDDM 换页
  （挂起时 GPU 3%/显存 6.5 GiB/51 W），长 prefill 的 4096 chunk（831 MiB workspace）触发 `materializing`/`[hang]
  phase=prefill step`。保护：q4native c>1 强制 prefill chunk 2048（`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 可覆盖）、auto
  物理 StateImage 上限 4；**262k/长 prompt 建议用 precision 线**（90k prompt 可完成：out64 57.6 s、out1024 71.4 s），
  q4native 用于短/中上下文（chunk 2048 下 p27 1.4 s；90k 预填约 7 min，客户端仍会超时）。
- 吸收上游 `9ac6919c6`：`chat_template_kwargs.reasoning_effort="off"` 在 serve 翻译层映射为 None。

## Full-vocabulary Q4 proposal head + `--proposal-head` CLI + eval config (2026-12-14 round 14)

Both delivery artifacts were reconverted with the upstream-parity **full-vocabulary Q4 proposal head**
(`text.proposal = {"domain":"full"}`, `proposal/head` [248,320, 2,048] `q4_g64_fp16` A16Only,
257.7 MiB, uses `mtp/final_hidden` + `dflash2/final_hidden`; built from the dequantised source output
head with a per-group 1D FP16 MSE scale search). It is optional at load time: `--proposal-head
optimized` (legacy `--lm-head-draft`) selects it; the default `--proposal-head full` leaves it
unloaded and reuses the target head.

| line | files | bytes | sha256 |
|---|---|---|---|
| precision | `qwen4_35b_a3b.ninfer` | 23,965,705,728 | `b5f863741f4a18866ce1aa5a13b85852137e8be813c54aeeb237a8b3f3979a15` |
| precision | `qwen4_35b_a3b.ninfer.part-0001` | 14,557,588,504 | `efbabb49d5d8406220fd4c8e2bd07e477f077bea512056d1f8f8dee4551c0f53` |
| q4native | `qwen4_35b_a3b_q4native.ninfer` | 21,029,692,928 | `818c9416249a2f51adbf6d129a92d7adaab8c9df273e4042ae3463b2149b71ef` |
| q4native | `qwen4_35b_a3b_q4native.ninfer.part-0001` | 14,557,588,504 | `f6420a9e8e28bed2404b4b89c602106c72045613d7dc67740bd6f408abf93301` |

- Artifact ids: precision `fcef89e4872d4717b24a0f51b4afdfe3` (1,231 objects / 1,224 tensors / 7
  resources / 1,568 bindings / 1,038 uses; 35.88 GiB); q4native `57d4c91c7402407e89e5965103d1eea1`
  (same counts; 33.14 GiB). Old artifacts archived at
  `R:\model\_archive\qwen4_35b_a3b_pre_proposal_20261214\` and `..._q4native_pre_proposal_20261214\`.
- No-spec gates unchanged: precision 24-id exact, PPL **1.177825**; q4native 24-id exact, PPL
  **1.175399**. Precision MTP-optimized 24-id exact; vision smoke `White` (1.6 s, prompt 102).
- MTP (`-p 128 -n 128 -r 1`): precision full head 37.85% / 18.07% / 12.99% at k=3/5/7; optimized
  Q4 head **39.66% / 22.22% / 16.02%** (AL ≈ 2.19 / 2.11 / 2.12; decode 57.2 / 36.0 / 27.8 tok/s).
  q4native full 34.95% / 22.87% / 16.50%; optimized 35.33% / 21.71% / 15.60% (k=3 +0.4 pp, k=5/7
  −1.2/−0.9 pp) → keep **full** on q4native unless only k=3 matters.
- DFlash2 pack-native reads the full output head; optimized changes nothing: acceptance identical
  (precision k=3 23.87%, k=12 8.19%; q4native k=3 24.43%, k=12 8.05%) → keep **full** for DFlash2
  (upstream's recommendation on the 24 GB class).
- Observation: q4native with MTP/DFlash2 is not bit-identical to no-spec at 24 greedy tokens
  (diverges at token 9 for both full and optimized; precision spec is exact). Likely the resident
  int8-expert verify batch kernels differ from token-decode arithmetic; no-spec gates are unaffected;
  can be revisited as a separate q4native spec-parity item.
- CLI: `--proposal-head full|optimized` is now canonical; `--lm-head-draft` is accepted as legacy
  boolean for optimized. `ninfer_bench` accepts both; console exposes a `--proposal-head` selector,
  drops optimized when no `--spec`, and drops both flags for artifacts without `text.proposal`.
- New: full-vocabulary Q4 head linear shape `{248,320, 2,048}` for q4_g64 (reuses the 131072x2048
  schedule; n is runtime in the kernel tiles) — fixes `q4 linear: unsupported shape` under MTP
  optimized on sm_89.
- New: `eval/configs/qwen4_35b_a3b.yaml` (upstream suite adapted to local flags: `--max-concurrency`
  capped at 8, precision line for 262k, fp8 KV, DFlash2 k=7 full, thinking budgets 131072/98304/49152,
  GPQA/AIME/IFBench/MMMU-Pro/ERQA/RealWorldQA/OpenAI-MRCR).
- Official converter: `tools/convert/proposal.py` full-domain path (`rows=None`, no ranking, no
  token_ids), `grouped_mse` method wired through `tools/convert/quantization/groupwise.py` and
  `methods.py`/`recipe.py`; `--proposal` is now idempotent; `tests/convert/test_proposal.py` gains a
  full-domain test. (The local Python environment has no torch, so the official-converter pytest
  could not run here; the GGUF campaign path was validated end-to-end by the artifact gates above.)

## Controller auto-line + fill-aware shared KV + page-in pricing (2026-12-14 round 15)

The manual advice "long prompt -> precision, short -> q4native" is now a controller policy, and the
two observed slowdowns were traced to different causes:

- **q4native at c=4/262k was not copying KV from host memory; it was paging VRAM through WDDM.**
  nvidia-smi showed 23,977 / 24,564 MiB used while Windows paged the resident expert/draft pack
  during prefill (`[df] chunk tokens=2048` took 6.5-130 s; `[kv-page-in] slack` showed
  `addressed_missing=0` on every step). A 20.1 GiB resident-expert artifact + 1.9 GiB runtime
  leaves no safe headroom on a 24 GB card for long context, and host-KV page-in cannot fix it:
  full-attention layers read the whole history every step, so the device pool must cover the live
  context. Precision streams experts (2.9 GiB weights) and leaves ~13 GiB for the KV arena.
- **The capacity bet was told a different page-in default than the program built.** The constructor
 's `kv_page_in_requested()` required `NINFER_KV_PAGE_IN` while `sequence.cpp`/`startup.cpp` had
  the leg on by default; auto therefore refused A (no resident-KV leg), never priced the transfers,
  and left the precision pool at 10,296 MiB. The tri-state is now identical at all sites
  (`model_instance.cpp`, `decoder_state.cpp`, `sequence.cpp`, `startup.cpp`): default on,
  `NINFER_KV_PAGE_IN=0` / `NINFER_KV_NO_PAGE_IN=1` opt out. Precision c=4/262k now prints the
  measured transfer bill and picks B (kv-first) with the pool at 15,128 MiB.

Controller policy introduced this round:

- **Auto-line (console):** a launch of a `*_q4native.ninfer` artifact with `max_context >= 20480`
  automatically routes to the sibling precision artifact (same dir or sibling `*_q4native` directory)
  and logs a note. Short contexts (<20480) keep q4native. Direct CLI launches are untouched.
- **Auto-spec:** for the long-context precision arm, the console drops `--spec/--draft-tokens/
  --proposal-head/--lm-head-draft` (verify batches multiply host expert fills). Measured at
  c=4/262k (auto shared KV, p27): no-spec 35 tok/s vs MTP k=3 ~18 tok/s vs DFlash2 k=12 ~10 tok/s.
  q4native short-context launches keep the user's chosen draft backend.
- **Fill-aware auto shared KV (`--kv-capacity auto`):** with c>1 and `max_context > 32k`, auto no
  longer reserves `c x max_context x 8/7`; the first lane keeps the full `max_context` and each
  additional lane gets a 32k-token agent budget, plus the 8/7 prefix reserve. c=4/262k auto is
  **411,968 tokens / 6,437 pages** (was 1,198,400 / 18,725), KV 3.74 GiB runtime instead of 8.37.
  `max_context <= 32k` is unchanged; explicit `--kv-capacity` up to `c x max_context` remains
  available. Requests whose aggregate live context exceeds the shared ceiling wait for pages
  (never dropped); one lane can always reach the full max_context. A warning now says shorter lanes
  share the arena instead of claiming all further requests queue.
- The capacity bet's transfer pricing is now actually exercised for precision (page-in leg
  default), so its choice is evidence-based (B/kv-first at c=4/262k) rather than a silent fallback.

Measured on the canonical precision artifact (auto shared KV, `--vision`, `rk4v4`, c=4, max_context
262144, **no-spec** via controller policy):

| workload | TTFT | total | throughput |
|---|---|---|---|
| single p27, 117 out | 0.57 s | 3.33 s | ~35 tok/s decode |
| single p5k, 16 out | 1.5 s | 1.83 s | ~3.3k tok/s prefill |
| single p90k, 64 out | 21.1 s | 23.0 s | prefill **4.28k tok/s**, decode **35.9 tok/s** |
| 4 x p20k concurrent, 64 out each | 16.6-19.7 s | 24.3-24.7 s | all four complete, aggregate ~37 tok/s decode |
| 4 x p90k concurrent, 16 out each | 79.7-83.1 s | 83.7-84.1 s | all four complete (360k live tokens; aggregate prefill ~4.5k tok/s) |

Before this round, precision c=4/262k + DFlash2 k=12 took TTFT 43-46 s and total 57.6-71.4 s for
64-107 outputs at p90k (~4-8 tok/s decode); q4native at the same setting stalled 130 s per 2048-token
chunk. The 4x90k row is the 360k-token boundary of the 24 GB card (four lanes decode ~4 tok/s each,
aggregate ~16 tok/s); single-lane p90k and four 20k agents run at ~35-37 tok/s aggregate.

Note: q4native launched directly with c=4/262k remains a resident-expert configuration that nearly
fills VRAM; use the console auto-line or the precision artifact for long context. `--kv-capacity`
explicit 1,048,576 restores four full-length lanes on precision at the cost of a smaller expert
pool (measured at explicit 524,288: 33 tok/s at p27 vs ~35-36 tok/s at auto 411,968).

## Qwen3.6-35B 对照检查（2026-12-15）：24GB 上为何不能照搬“并行不掉速”

- 上游 Qwen3.6-35B 的 C=4/262k MTP3 数据是 **RTX 5090 32 GiB 全权重常驻**：artifact 21.23 GiB、INT8 KV、
  实际 KV 734,336 tokens、free 1.06 GiB、aggregate decode 1,094.1 tok/s、avg batch 3.45、MTP acc 71.7%；
  长上下文 C=1 260k decode 213 tok/s。它不是 24GB 流式方案。
- 本机 4090 Qwen3.6-35B e2（per-expert 对象、native q4/q5）c4/262k auto no-spec 实测：pool 14,630MiB +
  host 4,292MiB，unslotted 2,440/10,240；p27 decode 55.2 tok/s；p5k prefill 204 tok/s / TTFT 20.1s；
  4×p20k wall 294.1s。**4090 上的 Qwen3.6 35B 也不快**；236 tok/s 需 19,456MiB 全驻留（8k）。
- Qwen4 q4native 缺 e2 每专家布局（fused 20.1GiB 常驻 → 262k/c4 WDDM）；precision 的 GGML host-leg
  当前在 4090 上更快（p90k 4.28k prefill / 35.9 decode；4×20k 24.7s）。
- 试做 Qwen4 e2（`repack_experts_v3.py` 扩展 + `split.cpp` Q5_G64 CPU 路径）：实验 artifact 31,831
  objects / 35,600,954,112 B；`NINFER_HOST_FREEZE=1` 可启动但 p27 64out 4.79s（~35 tok/s）、startup 60s，
  q5 CPU 通用 BF16 慢，且 native e2 默认未开 freeze/prefetch；未纳入发布/控制器，归档至
  `R:\model\_archive\qwen4_35b_a3b_e2_experimental_20261215\`。
- 详细：`docs/maintainer/qwen3-vs-qwen4-35b-262k-parallel-analysis.md`、台账 §309。

## Native e2 promoted for long context (2026-12-15 round 16)

- New canonical artifact `R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`, 35,600,954,112 B,
  SHA-256 `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c`, artifact id
  `c6818c6c3f2644e18020eac1176afa90`: q4native's 120 fused main-text expert banks split into
  30,720 per-expert native objects (31,831 objects total; MTP's 3 GGML q8 banks stay fused).
  q4native/precision artifacts and SHAs are unchanged.
- Gates: 24-id identical to precision (`760 1156 369 30506 … 16451 19 12 18`); PPL **1.175366** vs
  1.175399 (Δ −0.000033, q5 CPU-half arithmetic; not bit-identical PPL, 24-id exact).
- Engine fixes: `apply_family_decode_defaults` skips Qwen4 resident-expert defaults for per-expert
  objects (prints note); static placement/tier alias defaults only for `ggml_expert_banks`;
  `pivot_experts_for_decode` honors `NINFER_STATIC_PLACEMENT=0`. Native e2 no longer needs
  `NINFER_FAMILY_DEFAULTS=0` or `NINFER_HOST_FREEZE=1`. Recommended chunk 4096. Q5 split-expert
  CPU kernel from the previous prototype commit (70d5447c8) is what makes the host complement
  expressible for q4native's q5 down.
- Console auto-line: `max_context >= 20480` q4native/precision launches prefer the native e2 sibling
  (fallback precision), and drop speculative flags for the long-context streamed line. Short contexts
  still use q4native. Dummy-exe policy test verified all paths.
- c=4/262k auto/no-spec measurements (warm server, rk4v4, vision, chunk 4096): native e2 p27 117 out
  total **2.49 s** (~62 tok/s decode; precision 3.33 s/~35); p90k 64 out TTFT **17.9 s** / total
  **19.0 s** (precision 21.1/23.0); **4×p20k 64 out wall 19.9 s** (precision 24.7 s); **4×p90k 16 out
  wall 55.9 s** (precision 84.1 s; all four complete). p5k single prefill is the one loss: e2 3.36 s
  vs precision 1.83 s. MTP3 p27 2.56 s/117; DFlash2 k12 6.14 s/83 → keep no-spec for long streamed.
  Startup ~35–38 s, warmup 5.5–6 s.
- Release manifest now includes role `e2`; model card has the new artifact table; analysis doc and
  audit §310 updated. Use native e2 for long context; precision remains the fallback and p5k/short
  prefill winner.

## Real-text validation corrects native e2 policy (2026-12-15 round 17)

- 用 `eval/corpora/perplexity-1m/data/{wikitext,zhwiki}` 真实中英文长文（70/30 token；标定
  wikitext 4.079、zhwiki 1.438 chars/token；70% 深度插唯一标记）在 c=4/262k、auto KV、rk4v4、
  no-spec、chunk 4096 复测 native e2（warm server，请求体 thinking:false 但 server 仍按默认
  preserve-thinking，16/128 输出被 thinking 占满，本轮只比吞吐）：
  * 混合 QA（20,326/45,538/64,222/85,939 tokens）：e2 wall **355.6s**（TTFT 137/254/317/355s）；
    precision wall **79.4s**（TTFT 30/57/71/79s）。
  * 真实 4×~84k、128 out：e2 wall **509.7s**、TTFT **8m11–8m26**、prefill 629–664 tok/s、decode
    33.8–40.5 tok/s/lane；precision wall **124.2s**、TTFT **1m52–1m54**、prefill 2.75–2.95k tok/s、
    decode 12.8–13.0 tok/s/lane。e2 GPU 峰值 23,860/24,564 MiB，全部请求完成，70s idle 后 server
    存活、无 dial resize —— 稳定但性能不可用。
  * 根因：真实文本 4096-token chunk 每层路由几乎所有 256 专家；e2 host complement（10,800/30,720
    槽，35%）走 CPU split 半边，q5 down 为通用 BF16，throughput 长期 ~819 tok/s aggregate；
    之前 `"hello "` 重复只路由少数热专家留在 GPU pool，5k tok/s 是路由复用假象。precision 真实
    文本 host-leg prefill ~2.9k tok/s aggregate。
- **控制器已改回**：console 长上下文 auto-line 重新 `q4native -> precision`（不再自动选 e2）；
  e2 仍为显式可用产物并保留 auto-chunk 4096，release manifest role `e2` 保留。评估配置长上下文
  启动改回 precision；model card/分析文档/工程文档/台账 §311 更新。
- 结论：当前真实 c=4 长上下文用 precision（4×84k total ~2m4，稳定）；native e2 需先补 q5 CPU
  split 快路/CPU 线程或改 host-leg 后才能作为默认。详细见
  `docs/maintainer/qwen4-native-e2-real-long-context-validation.md`。

## KV prefix merge/reuse for Qwen4 (2026-12-15 round 18)

- Qwen4 PLE n-gram history is now checkpointed as a 144 KiB+8B per-lane sidecar (`PleSlotSnapshot`):
  captured in `publish_capture()` and `detach_checkpoint()`, restored in `start_binding()` into the
  destination lane. Local prefix reuse is enabled for PLE models; external tier/LMCache restore of
  PLE checkpoints remains refused (no sidecar in third-tier payload). Exactness checked: 84k
  q4native cold vs prime+reuse identical content for greedy 64 out with `enable_thinking:false`
  (sha256 prefix `ceffc3a49e55deb9`); q4native 24-id/PPL 1.175399 and precision/e2 gates unchanged.
- Measured q4native c=4/max_context 262k/kv-capacity 262144, chunk 4096 (`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`):
  shared 84k English prefix — prime 81,488 tok 11.7s (**7.01k prefill**), four suffix requests all hit
  `cached=81,482 (100.0%, checkpoint)`, wall **2.23s**, TTFT 108–163ms (one queue 1.4s), decode
  **107.7–133.4 tok/s/lane**, GPU peak 24,027/24,564 MiB. 20k prefix: prime 7.78k, 4 suffix wall
  1.27s, decode 111.8–137.3. Shared 84k mixed (30% zhwiki): prime 34.6s (2.33k), suffix cached
  80,565, wall 2.14s, decode 91.7–135.9, peak 24,032 MiB.
- Caveat: only ~0.5 GiB VRAM headroom leaves WDDM jitter (same English 84k prime also measured 34.3s
  /2.4k once), mixed Chinese cold prefill <6k, and per-lane decode 108–133 is short of a strict 120
  floor on some lanes. Aggregate decode is >400 tok/s; no 1h soak yet. This is a major KV-reuse step
  toward the target, not a claim that strict 6k/120–180 long-run targets are fully passed. Details:
  `docs/maintainer/qwen4-kv-prefix-merge-reuse.md`, audit §312. Console long-context auto-line stays
  precision; explicit q4native launch with the flags above exercises the reuse path.

## Independent-lane exact KV streaming design start (2026-12-15 round 19)

User clarified the target is four independent long documents, per-lane no-MTP decode 120–180 and
prefill ≥6k; shared-prefix KV reuse (round 18) does not help them. Added an opt-in diagnostic
`NINFER_QSA_SELECTION_DUMP=<dir>` (qsa_layer.cpp after indexer, before sparse_gqa) and measured a
6,818-token real wikitext prompt on q4native: each query selects 512 4-token blocks; the last
prefill chunk's 512 blocks touch **101/106 64-token pages (95.2%)**, and a decode step touches
**72/72 pages (100%)** — so 64-token-page streaming is infeasible (≈1.5 GiB/step/lane); exact
streaming must use 4-token blocks (Strata `kv_stream` page = 4 cells). At that granularity the
selected K/V is ≈11.1 MB/query/step across the 10 QSA layers, ≈44.6 MB/step for four lanes, which
is 2.2–2.8 ms at 16–20 GB/s PCIe and could fit the 120–180 tok/s budget with a GPU resolve kernel.
Design: `docs/maintainer/qwen4-kv-streaming-design.md`, audit §313. No 4-token host block pool /
resolve kernel is implemented yet; target not claimed.

## KV-stream resolve kernel slice (2026-12-15 round 4)

Added `src/ops/softmax_attention/qsa/kv_stream.{h,cu}`: `KvStreamDeviceMap` + single-thread CUDA
`kv_stream_resolve_serial` (residency map, CLOCK ref/hand, same-step protected slots, overflow
without mutation, miss_block/miss_slot/ctl) and `ninfer_qsa_kv_stream_resolve_test` which checks it
step-by-step against the CPU `KvStreamPlanner` on 5 steps; test passes
(`qsa_kv_stream_resolve_serial: ok`, exit 0). Serial correctness reference only: no host 4-token KV
pool, async upload, qsa_layer wiring, or independent-lane throughput test yet; goal active.

## KV-stream host-block upload slice (2026-12-15 round 5)

Added `kv_stream_upload_missed` (pinned/mapped UVA host 4-token blocks → device slot array) and
extended the resolve parity test with a 4-block upload content check; test passes
(`qsa_kv_stream_resolve_serial: ok (upload parity)`). Still a single-thread reference copy, not wired
into the engine; independent-lane target remains unmet and goal active.

## KV-stream parallel block upload slice (2026-12-15 round 6)

`kv_stream_upload_missed` now launches one 256-thread CTA per possible miss slot and copies 16B
aligned blocks with uint4 (byte fallback). Benchmark 2048 blocks × 21,760B = 44.6MB pinned UVA host
→ device slots: **3.615 ms (12.33 GB/s)** vs 6.083 ms/7.33 GB/s byte loop. Target per-step budget is
5.5–8.3 ms; upload alone is 3.6 ms, so performance kernel still needs overlap. Tests pass
(plan ok / resolve upload parity). Host 4-token pool + engine wiring still pending; goal active.

## KV-stream host block pool RAII (2026-12-15 round 7)

Added `KvStreamHostPool` (cudaHostAllocMapped + UVA device view, RAII move/ownership, block accessor)
in `src/ops/softmax_attention/qsa/kv_stream.{h,cu}`; upload benchmark now uses it and verifies the CPU
write view and device view share the allocation: 3.610 ms / 12.34 GB/s for 44.6 MB, parity test
passes. Not yet wired into PagedKVCache/qsa_prepare/qsa_layer; goal active.

## KV-stream device state RAII (2026-12-15 round 8)

Added `KvStreamDeviceState` (per-layer device page_table/slot maps/ctl/miss arrays + slot K/V buffer,
cold reset, RAII). Test adds cold-state assertions; resolve/upload parity + 44.6MB benchmark pass
(3.651 ms / 12.21 GB/s). Still not wired into QSA execution/PagedKVCache; goal active.

## KV-stream resolve hand optimization (2026-12-15 round 11)

Free-slot search in `KvStreamPlanner` and `kv_stream_resolve_serial` now starts at the rotating hand
instead of slot 0. At 2048 distinct blocks/n_slots=2048 the serial resolve drops from **80.297ms to
0.674ms**; upload benchmark 3.232ms (13.79GB/s); plan/resolve parity tests pass. Still not wired into
QSA/model; goal active.

## 2026-12-16 production build — streamed QSA controller defaults

This build ships the finished streamed QSA path. `NINFER_QSA_STREAMED` is now owned by the controller:

- auto enables streaming from 128k context, stable from 262k, performance from 64k; below the
  threshold the legacy paged QSA path stays active. `NINFER_QSA_STREAMED=0/1` remains an explicit
  override.
- The native per-expert `e2` artifact is a scene where streamed QSA stays OFF by default (its
  family profile skips the QSA defaults; the console-configured e2 launch now starts and listens).
  `NINFER_QSA_STREAMED=1` still overrides for experiments.
- When the controller enables streaming, the proven profile is automatic: host tier, Q8 index keys,
  coarse superblock hierarchy, host-leaf keys at >=4 lanes, 8192 stream slots + 4 state images at
  8 lanes. A max_context above 262k also raises the visible-token envelope to min(max_context,1m),
  so the 1m scene needs no extra environment flag.
- Default prefix reuse works; `--no-prefix-reuse` is no longer required.

Verified on RTX 4090 24 GB + q4native: controller default c8 1m 300 waves x8 = 2400/2400 requests
in 40.5 minutes (avg 8.09 s/wave, no errors); default 262k c8 30 waves 240/240; c1 decode 107.1
tok/s (1m, 16k prompt) / 101.5 tok/s (262k); DFlash2 k6 265.5 tok/s; MTP5 204.1–204.5 tok/s;
927,469-token prompt succeeds with the default 2048 prefill chunk. See
`docs/maintainer/qwen4-kv-streaming-design.md` §112–§127 for per-run evidence and limitations
(MTP5 has a small margin; hierarchy parity is measured as PPL/recall, not bit-identical selection).

### Console launcher correction (2026-12-16)

The console's old long-context auto-line redirected `_q4native.ninfer` to the sibling precision
artifact. With the streamed QSA release that is no longer the right route: precision's
22.8 GiB weights leave no commit headroom for its 13.3 GiB registered-mapped expert host tier
(console startup failed with "registered-mapped host tier (tier) cannot be pinned right now").
The console now keeps q4native for long contexts (and maps an already-persisted precision
selection back to the sibling q4native), where controller-enabled streamed QSA starts and listens
normally. `--vision` and `--spec/--draft-tokens` are kept as requested; native e2 stays legacy
paged QSA by default.

The validated c8/1m command used `--kv-capacity 8*1048576` and `--no-cuda-graph`; the console's
legacy form sends `--kv-capacity auto` and CUDA graph on. An automatic kv-capacity on
controller-owned streamed QSA is converted to explicit `max_concurrency * max_context` (so the
console gets the full 8,388,608-token KV capacity), and the long-context q4native console path
adds `--no-cuda-graph`. `--vision` and speculative flags are NOT dropped: single-lane
q4native 1m with `--vision --spec dflash2 --draft-tokens 12` starts and serves a 7538-token
request in 2.5 s. Limitation: pack-native DFlash2 is single-sequence only (`Batch > 1 is
refused`); with max_concurrency>1 a concurrent batch currently fails at decode
(`pack-native DFlash2 appends one sequence at a time`). Vision-only c8 is usable with
NINFER_QSA_STREAM_SLOTS=4096 and NINFER_STATE_IMAGE_DEVICE_SLOTS=2 (8-lane text wave 9.7 s).

## 2026-12-16 — pack-native DFlash2 multi-sequence + vision c8 profile

This build removes the DFlash2 multi-sequence limitation above while keeping `--vision` and
`--spec dflash2 --draft-tokens 12` enabled.

- `PackDrafter` now owns per-sequence state for up to 8 lanes: epoch/next_pos/started, per-sequence
  tag planes and K/V rings (allocated lazily per sequence; c1 still only allocates seq0).
- `append_context_impl` and `propose_dflash2_pack` accept batch>1: each row binds its engine lane's
  drafter sequence, appends its own context and proposes into its own frame slice.
- Masked-draft backends (DFlash/DFlash2) stay on the single-lane prefill path (merged prefill has no
  DFlash feature sink yet). The controller therefore limits the streamed `--vision` c8 scene to
  active concurrency 4 of the configured max 8; excess requests stay queued in pending via the
  normal admission gate (c remains the configured maximum).
- Streamed `--vision` c8 auto profile: 4096 stream slots, 4 device state images,
  `NINFER_CONTROLLER_ACTIVE_CONCURRENCY=4`, and `NINFER_VISION_MAX_MERGED_TOKENS=4096`
  (larger single-image plans are rejected by request planning). Explicit environment overrides win.

Verified on RTX 4090 24 GB + q4native:

- c8/1m, `--vision --spec dflash2 --draft-tokens 12`, default auto profile, 5 consecutive 8-request
  waves: **8/8 every wave**, walls **19.5 s / 18.1 s / 18.1 s / 18.2 s / 46.0 s**. Controller log:
  `engine active concurrency: 4 of 8 (memory-tight scene)`; no HTTP errors.
- c8/4k, same vision+DFlash2 flags: **8/8 in 1.7 s** (previous wave measurement).
- c1/4k, q4native `--spec dflash2_k6`: accepted **49/78 (62.8%)** both runs, decode **255.2 / 325.4
  tok/s** (baseline 265.5 tok/s, same GPU-clock variance; acceptance unchanged, no single-lane
  regression).

Limitations: DFlash2 prefill remains single-lane (no DFlash sink in merged prefill); the c8 vision
profile runs four active lanes at a time with the remaining four queued. Wave latency still follows
GPU clock windows (18–46 s observed in the release soak), and extreme Windows WDDM low-clock windows
can slow prefill to ~0.4k tok/s. See `docs/maintainer/qwen4-kv-streaming-design.md` §129–§138 for
the full evidence and rejected tuning experiments (SI3, smaller chunks, slots1024 illegal access).


### Addendum 08:45 — resolver overflow retry goes below 64 queries

The 2026-12-18 08:09 console failure (prefill columns=1947: QSA demand resolver overflow even at a 64-query group, HTTP 500 at 133,938-token context) is fixed in qsa_layer.cpp: the overflow retry now keeps halving down to a single query (throws only when len<=1) instead of throwing at len<=64. Validated with NINFER_QSA_STREAM_SLOTS=1024 and a 23,825-token prompt (11.2s, normal output-limit completion); 24-id and PPL unchanged. The separate slow window (multiple 409 tok/s / ~120W episodes during 07:29–08:09) was monitored but is not explained by this fix; the 08:09 failure happened in a fast cache-hit sequence, not in a slow window.
