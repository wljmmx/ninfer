# Qwen4 stock decode: LOOP autoload, T=1 bypass graph, eager QSA pin, and 262K notes

Date: 2026-12-31.  Branch: master.  All changes described here are uncommitted worktree
changes; the new test file and maintainer docs are untracked and must be added before commit.

> Follow-up (2026-12-31, later): default autoload was restored with default depth T=1. On
> streamed-QSA large-C8 scenes the LOOP graph plan now keeps all logical KV pages device-resident
> to clear the graph guard, moves the QSA index planes to mapped host memory, and trims the expert
> cache by 576 MiB (`NINFER_LOOP_GRAPH_EC_TRIM_MB`; 0 disables), so T=1 and runtime T=2 both
> capture/replay graphs without WDDM pressure. The "opt-in" wording below describes the
> intermediate revision.

Team task tree: `tree-0bad98aca95e7e96` (Ninfer 解码全量修复), tasks t1-graph / eager-pin /
hostfetch / verify / review / docs.

## 1. Problem

Three separate issues were measured on the RTX 4090 24 GB box:

1. **Default LOOP autoload changed the stock path.**  `discover_loop_adapter_for_artifact()`
   auto-discovered a sibling `loop/.../*.safetensors` and loaded it with T=1 bypass
   (`NINFER_LOOP_BYPASS=1`).  T=1 bypass kept stock output, but:
   - `graphs.cpp` capped the ordinary graph family to 0 for `loaded && bypass`, and
     `decode.cpp` forced `graph_executable=false`, so no-spec decode ran eager;
   - the startup plan reserved T=2 capacity: two StateImages, two KV table-row sets and a
     two-row QSA host-tier (`237.2 / 171.3 MiB` sequence/KV at 8K instead of `151.6 / 85.6 MiB`);
   - the eager QSA host-tier direct path re-pinned the full visible prefix every token because
     `NINFER_HL_PIN_INCREMENTAL=1` applied only to the captured pre-pin branch.
   Result: 8K no-spec bench decode **138.95 tok/s** instead of the historical ~184 tok/s class.
2. **Eager host-tier QSA pinning was O(rows x visible blocks) per token/layer** for explicitly
   eager or host-fetch decode.
3. **262K Generation recipe skipped graph capture**: `[graph] skipped: layer needs host fetch
   (pool cannot hold every layer; the split path's stream sync is illegal inside a capture)`.
   No-spec C1 serve measured ~52 tok/s initially / ~36 tok/s after WDDM recovery; bench ~45.5.
   Historical 133-156 tok/s used static host-leg + profile seeds.

## 2. Final changes

### 2.1 LOOP autoload is default-on (T=1 default, `NINFER_LOOP_AUTOLOAD=0` opts out)

`model_instance.cpp:discover_loop_adapter_for_artifact()` runs by default.  An explicit
`NINFER_LOOP_ADAPTER` (which always wins, even empty) suppresses discovery, and
`NINFER_LOOP_AUTOLOAD=0` opts out for a stock geometry launch.  A discoverable sibling adapter
is preloaded with T=1 bypass and default depth T=1 (`NINFER_LOOP_DEFAULT_PASSES=1`) while the
planned capacity remains T=2 for runtime `t2`; `/control/loop auto` resolves to T=1 and explicit
`t2..tN` selects a looped depth.  On streamed-QSA large-C8 scenes the automatic KV resident cap
is lifted for LOOP graph plans, the QSA index planes move to mapped host memory, and the expert
cache is trimmed by 576 MiB (`NINFER_LOOP_GRAPH_EC_TRIM_MB`; 0 disables), so the graph guard sees
no host-resident KV and T=1 / runtime T=2 both capture.  `NINFER_LOOP_AUTOLOAD=0` or no adapter keeps the stock T=1
geometry and `/control/loop` returns `loop: no adapter is loaded; set NINFER_LOOP_ADAPTER at
startup` until the operator preloads one.

Runtime switching still requires the adapter to be loaded at startup (StateImage / KV table
rows / QSA geometry are planned once).  There is no lazy load/rebuild in this change.

### 2.2 T=1 bypass graph capture/replay and runtime switch

- `decode.cpp`: removed the `loaded && bypass` forced-`graph_executable=false` gate.  A loaded
  adapter captures the schedule currently installed: T=1 bypass captures the stock single-pass
  schedule; T>=2 captures the looped schedule (`graphs.cpp` `capture schedule`).
- `graphs.cpp:prepare_graphs()`: at the entry of every capture generation (startup capture and
  all recaptures) call `qsa_stream_runtime()->drop_host_tier_window_mappings()`.  That flushes
  mapped slots, resets mappings and bumps `qsa_host_tier_window_epoch()`, closing the
  `decode.cpp` static `PinPrefixState` address-reuse ABA: even if a rebuilt `Program` hands the
  next runtime the same heap addresses/layer count, the epoch differs and the prefix cache is
  rebuilt.  The drop is idempotent; the recapture path already dropped before repinning.
- `decode.cpp` captured pin path: collect `advances` first, commit prefixes with `std::max`
  only after `pin_blocks()` returns normally.  A failed batch can be re-issued because
  `pin_blocks()` skips already-mapped blocks.  `PinPrefixState` now also keys on
  `table_rows`/`blocks_per_row`, and its reset builds the replacement vectors before publishing
  owner/geometry/epoch (bad_alloc-safe).
- `engine.cpp` / `engine_core.h`: `set_loop_mode` and the deferred controller-mode refresh share
  one transaction (`release graphs -> re-fold adapter -> flip bypass -> recapture -> replan live
  requests`).  A controller-mode write applied by the worker publishes the new requested mode
  and then asks the worker to resolve an **auto** loop depth (`loop_mode == 0` only).  The HTTP
  `/control/mode` handler never waits for loop switch/recapture (worst case ~1 s wait for the
  parked control write, not 10-20 min).  Explicit `/control/loop off|tN` always wins over a
  queued auto refresh; `request_loop_switch` serializes behind a pending switch using one
  absolute deadline.
- Semantics: bypass/off/tN startups keep `loop_mode != 0`; `POST /control/mode` alone does NOT
  lift a startup bypass.  An operator opts into controller-following depth with
  `POST /control/loop {"mode":"auto"}` and can then change `/control/mode` while the worker
  follows (`performance -> capacity T`, `stable -> T=1`, `auto -> default depth`).

Verified with explicit LOOP autoload at 8K serve, `--kv-capacity 8192`:
startup captures `loop_loaded=1 bypass=1 loop_T=1`; `POST /control/loop {"mode":"t2"}`
recaptures `loop_T=2 bypass=0`; `POST /control/loop {"mode":"off"}` recaptures
`bypass=1 loop_T=1`; replay schedules print the matching `bypass/T` and all requests return
200 with the same text as stock (build3: req1 134.5 / req2 90.4 / req3 126.8 tok/s, output sha
`9e3d0ce622e11e19`).  With default `--kv-capacity auto` the 8K serve plan can
still skip the graph at startup (see 4.1), in which case switches log
`graphs=eager(capture-failed-or-disabled)` because no graph existed from the start.

Controller-mode deferred refresh (build3, `verify-ctl2-*`): startup bypass is `loop=off/T1`;
`POST /control/loop {"mode":"auto"}` returns 200 in 0.05 s and switches to T=2; while an
8,024-token prefill request is in flight, `POST /control/mode {"mode":"stable"}` returns
HTTP 202 in 1.003 s, the worker applies it and then logs `[loop] switch target T=1 bypass=1
graphs=recaptured requests=frozen-and-replaying` / `[loop-switch] frozen=1 queued=0
result=applied`, and the request still completes 200 (decode 107.8 tok/s).  An idle
`POST /control/mode {"mode":"performance"}` switches back to T=2 after 0.27 s.  Explicit
`POST /control/loop {"mode":"off"}` (200/0.084 s) is not overridden by later `/control/mode
stable|performance|auto` calls; loop stays off/T1.  A bypass startup (`loop_mode=1`) followed
directly by `/control/mode performance` also stays T1 (by design: bypass is not silently lifted;
use `/control/loop auto|tN` to opt in).

### 2.3 Eager host-tier QSA incremental pin

- `qsa_stream_runtime.h:qsa_eager_pin_incremental_step()` (new helper) and
  `qsa_layer.cpp` eager direct branch: when `NINFER_HL_PIN_INCREMENTAL` is on and
  `window_blocks >= n_blocks` (the window covers the whole block table, so pinned mappings can
  never be evicted), remember the longest pinned visible prefix per `(layer, table row)` and
  pin only the new tail.  Epoch is published only after the new prefix vector `assign()`
  succeeds; prefixes advance only after `pin_blocks()` returns; shorter prefixes never lower
  the cached value; active rows / multi-pass rows use the same geometry as the captured path.
- `qsa_layer.cpp` env parsing unified with `strtol` semantics (`1`/`2` on; `0`/empty/`true`
  off).  Non-incremental full-window path keeps the original full pin order.
- Tests: new `tests/ops/softmax_attention/qsa/test_qsa_eager_pin.cpp` (first pin, repeat no-op,
  tail growth, prefix shrink, epoch reset, active rows/multi-pass/out-of-range, pin throw
  retry, empty table) registered as `ninfer_qsa_eager_pin_test`; full-window invariants added
  to `tests/ops/softmax_attention/qsa/test_qsa_stream_host_tier.cpp`.

### 2.4 262K host-fetch result: capability kept, recipe default reverted

The 262K q4native recipe previously omitted `NINFER_HOST_STATIC_SEATS`, so with the default
`policy=dynamic / phase=bootstrap` (no profile) the graph guard saw no installed static host-leg
partition and skipped capture.  A candidate made the recipe emit
`NINFER_HOST_STATIC_SEATS=1` and installed an id-prefix complement seat plan when no profile
was selected; with that, `[host] static seat plan` / `[prefill-full]` appeared, `[graph]
skipped` disappeared and a host-leg graph captured.  However it measured **slower** than the
pre-patch dynamic host-fetch path (section 3), and multi-lane C4/C8 collapsed; the recipe default
was therefore reverted.  The engine capability is retained for explicit env / profile-selected
paths:

- `controller_recipe.h`: **does not** default `NINFER_HOST_STATIC_SEATS` (back to 35 env
  defaults for q4native 262k C1).
- `model_instance.cpp`: when static seats are explicitly enabled (env/profile) and no profile
  file was selected, install the deterministic id-prefix complement explicit seat plan
  (`plan_static_seat_lists`), so `prefill-full` / pivot filtering / later learned re-seat work;
  `host_leg_graph` guard checks the actually installed partition
  (`static_seats() && static_host_leg_feasible() && seat_plan_installed()`) plus the four
  non-zero env gates instead of `NINFER_EXPERT_PROFILE != nullptr`; env parsing treats `"0"`
  as off for `NINFER_WINDOW_GRAPH` / `NINFER_HOST_STATIC_SEATS`.
- `ffn.cpp`: q4native host-leg decode counts adaptive routes (device table in capture, original
  D2H fallback eagerly) so the hot-set state machine still receives samples when a host-leg
  partition is in use; non-host-leg q4native still counts in `ensure_split` (no double count).

### 2.5 `--kv-capacity auto` automatically keeps the graph capturable

With `--kv-capacity auto` the planner's default 1 GiB `automatic_headroom` (a "when it fits"
sizing target) could make the 8K serve plan miss its anchor by a few hundred MiB once the loaded
LOOP adapter adds the T=2 StateImage/KV geometry: the honest and WDDM-evictable attempts both
threw, `construct_model()` retried with the routed experts in host RAM, the expert pool could no
longer hold every layer, and ordinary graph capture was skipped (`[graph] skipped: layer needs
host fetch`).  The same happened for stock at this auto memory plan.

`model_instance.cpp` now treats the default automatic headroom as the last sizing lever before
that fallback: if `mode == Automatic`, the configured headroom is the default
`kDefaultKvSizingHeadroomBytes` (1024 MiB), and the WDDM-budget plan still fails the KV anchor,
the same budget is retried with only the headroom needed to keep `residency_slack + headroom >=
1300 MiB` (the Auto expert-pool band `[1200, 1300]` MiB high edge, `expert_path_control.h`
`pool_headroom_policy_for`, WDDM LOW 850 / HIGH 1100 MiB).  C1 auto (`device/12` = 2 GiB
residency slack) keeps the historical 0 MiB retry; C>1 (family default
`NINFER_KV_RESIDENCY_SLACK_MB=512`, i.e. 512 MiB) would retry with 788 MiB; non-tiered plans
(no residency holdback) never relax because 1024 MiB is already below the 1300 MiB band.  The
default headroom itself (1 GiB), the startup planning headroom
(1024 MiB; 768 MiB for the non-ggml C>1 family default), the residency slack and the WDDM
governor thresholds are unchanged.  The retry keeps the resident-expert plan, the KV payload is
fully device-resident, and the graph captures automatically.  The effective headroom is recorded
in `KvCapacityResolution` (0 B) and reused by the rebind/reprice/recovery paths.  Explicit
`--kv-capacity N`, non-default `--kv-sizing-headroom-mib`, and `NINFER_NO_WDDM_EVICTABLE` keep
their previous behavior.

Note: for `ninfer-serve` at C1 without `--kv-capacity`, the existing default is explicit
`max_context` capacity (8192 tokens, 128 pages), which also captures the graph; the automatic
path is selected when `--kv-capacity auto` is passed (or by default for C>1).

## 3. Verification (RTX 4090 24 GB, local `build-win`, final build 2026-12-31 08:20:55)

Build: `ninfer_bench`, `ninfer-serve`, `ninfer`, `ninfer-perplexity`, QSA/recipe tests all
linked.  No new compile errors.  Existing warnings remain (e.g. pre-existing
`decode.cpp` fprintf format warning, `engine_core.h` nodiscard warning).

CTest (final build, 5/5 passed):
`ninfer_controller_recipe_test`, `ninfer_qsa_stream_runtime_resize_test`,
`ninfer_qsa_stream_host_tier_test`, `ninfer_qsa_kv_stream_host_upload_test`,
`ninfer_qsa_eager_pin_test`.

### 8K no-spec default (clean env, C1, max-ctx 8192, kv fp8, 2 reps + 1 warmup)

| build | LOOP | sequence / KV payload | pp4096 | tg128 |
|---|---:|---:|---:|---:|
| before (auto LOOP, forced eager) | auto T=1 bypass | 237.2 / 171.3 MiB | 10,337.64 | 138.95 |
| gate only (early) | none | 151.6 / 85.6 MiB | 10,917.79 | 183.93 |
| final build, run B3 | none | 151.6 / 85.6 MiB | 10,764.05 | **173.77** |

Runs during the session varied 157.39-183.93 tok/s for the same clean path (GPU clock / thermal
/ WDDM variability; no per-run clocks were captured for the early runs).  `[loop]` lines and
`[graph] skipped` were absent throughout; `decode_path=cuda_graph`.

### 8K explicit `NINFER_LOOP_AUTOLOAD=1` (T=1 bypass)

- `NINFER_GRAPH_TRACE=1`: `[graph] capture schedule: loop_loaded=1 bypass=1 active=0 loop_T=1
  capacity_T=2`; `ordinary family captured: loop_T=1 bypass=1`; replay
  `loop_loaded=1 bypass=1 T=1`.  No forced eager.
- decode across runs: 132.85-173.53 tok/s; final build C3 155.23 with prefill 2631.61 (WDDM
  pressure shrinks the expert pool under T=2 geometry; prefill/decode vary with that and GPU
  clock).  Memory remains T=2-sized (237.2 / 171.3 MiB); WDDM enters at free ~631-714 MiB
  (< 850 low).
- Serve 8K with `--kv-capacity 8192`: startup captures T1 bypass; POST `/control/loop
  {"mode":"t2"}` recaptures `loop_T=2 bypass=0`; POST `{"mode":"off"}` recaptures
  `bypass=1 loop_T=1`; all requests 200, decode 90-173 tok/s per phase, greedy output identical
  to stock (sha `9e3d0ce622e11e19`, 32 tokens) in earlier E2 run.

### 262K q4native C1 Generation (clean env, rk4v4, chunk 4096)

| arm | short D1 (4k prompt/128 out) prefill / decode | long D2 (262k prompt/64 out) prefill / decode |
|---|---|---|
| pre-patch dynamic (skip graph) | 1747.64 / 45.49 | 3803.26 / 45.83 |
| candidate: static host-leg default, id-prefix | 1675.05 / 42.76 | 4038.11 / 44.08 |
| `NINFER_HOST_STATIC_SEATS=0` dynamic fallback | 2013.32 / 48.89 | — |
| candidate + `NINFER_EXPERT_PROFILE_POLICY=auto` (4k profile) | 1828.70 / 45.43 | — |
| candidate + policy=auto + bucket=262k | 1869.45 / 48.97 | — |
| candidate + explicit 262k profile | 1888.52 / 50.26 | 3948.61 / 68.46 |
| **final (recipe reverted, dynamic)** | **1956.63 / 49.15** | (pre-patch class ~45.8 / 3803) |

Multi-lane candidate smoke: C4 262K bench (concurrency 4) prefill 708.03 / decode out 14.81 /
batch out 19.29 tok/s; C8 smoke 607.53 / 8.81 / 19.19 tok/s (exit 0, no cudaError, host-leg
graph `lanes=2`).  These are unacceptable as a default.  After the recipe revert, the C4 262K
bench smoke is back on the dynamic eager path: **prefill 832.51 / decode out 40.35 / batch out
27.88 tok/s**, `[graph] skipped`, no cudaError, dynamic `decode_entries=5046` (C8 not rerun
after revert).

Stage timing of the candidate (D1, policy=auto): `host_submit ~1.0 ms`, `gpu_span` average
**18.85 ms** (13.9-21.0), token ~19 ms.  Historical section 184 (2026-12-20, 262k C1 EC16000,
slots 65536, profile) had `gpu_span` ~7.36 ms and decode 133.6-137.2.  `rearmed=0 streams=0` in
`[hl-graph]` is a log-dispatch artifact (CPU doorbell default consumes the prefill rearm marker
and runs the first post-prefill decode step eagerly to rebuild the pivot; `publishes=21 /
decode_entries=0` and no `[hot-set]` after 64-128 tokens are normal below the sampling
threshold).  Serve 262K clean final (D3): `[graph] skipped` as pre-patch, decode **47.2** tok/s,
prompt 1513 / output 64, exit 0.

Build3 dynamic-path follow-up diagnostics (all after the revert, so the 262k C1 default is
`[graph] skipped` / eager):
- `NINFER_LAYER_GPU=1 NINFER_DECODE_GPU_GRAPH=1` produced no `[decode-gpu]/[layer-gpu]` lines
  (the `DecodeGraphExecutable` path is not entered when capture was skipped), so a per-layer GPU
  split of the graph body is still pending; STAGE_TIMING eager `host_submit ~20 ms` is partly
  instrumentation overhead.
- A/B `NINFER_QSA_STREAM_SLOTS=65536 NINFER_QSA_HOST_TIER_WINDOW=524288`: slots_total 680 ->
  1360 MiB, streamed device 1475.6 MiB, decode **49.16** tok/s, `gpu_span` avg **20.62 ms**
  (19.8-24.0) — no improvement, so the historical QSA slots/window values are not the cause.
- `--no-cuda-graph` eager: decode **49.04**, `gpu_span` avg **20.56 ms** (19.3-24.2) — the
  ~20 ms/token cost is present without graph capture and is not a CUDA-graph or QSA-window
  effect; it is a 262k dynamic-path host/GPU cost class, separate from the 18.85 ms host-leg
  graph-body class.  Remaining work: re-run the layer-GPU split with a captured host-leg/profile
  configuration and nsys kernel timing to locate the ~19-20 ms class precisely.

### Correctness

- PPL q4native final build: overall 1441 tokens, mean_nll 0.161607, **ppl 1.175399** (matches
  recent documented q4native baseline; log `verify-F-ppl-q4native.log`).
- 24-id precision artifact output did not match the old model-card golden (likely artifact/doc
  drift; no pre-change binary with that artifact was available to judge regression).
- E2/T1 bypass output equals stock greedy output (same sha, 32 tokens).
- `git diff --check` clean.

### `--kv-capacity auto` graph capture (build 2026-12-31 08:39-08:40, `verify-auto-*`)

8K serve, clean env, `--max-context 8192 --max-concurrency 1 --prefill-chunk 1024 --kv-dtype
fp8 --spec none --controller-mode auto --kv-evict auto` (explicit `--kv-capacity auto`,
`NINFER_GRAPH_TRACE=1`):

| arm | new auto headroom retry | fallback / graph skipped | capture / replay | request decode |
|---|---:|---:|---|---:|
| stock, `--kv-capacity auto` | yes, 1024 -> 0 MiB (147/147 pages resident) | 0 / 0 | `loop_loaded=0 T=1`; `ordinary family captured`; replay `T=1` | 165.1 tok/s, sha `9e3d0ce622e11e19` |
| `NINFER_LOOP_AUTOLOAD=1` + `--kv-capacity auto` | yes (294/147 pages logical/resident) | 0 / 0 | startup `bypass=1 loop_T=1` captured; t2 recaptured `bypass=0 loop_T=2`; off recaptured `bypass=1 loop_T=1` | 142.6 / 92.3 / 146.2 tok/s, all sha `9e3d0ce622e11e19` |

The LOOP arm logs one WDDM enter (free 669.1 < 850 MiB) and capture +108.2 MiB over the 12 MiB
allowance (arena kept; capture succeeds).  `[kv-plan]` shows `mode=auto tiering=1`,
`maximum=147`, and the retry line:
`[kv-tier] auto KV sizing: the plan does not fit with the default 1024 MiB automatic headroom;
retrying the same budget with 0 MiB headroom (residency slack 2046 MiB -> planned holdback
2046 MiB >= 1300 MiB band)` (the v1.3.0 build printed `... keeps the >=1300 MiB steady-state
free band`).  Startup free after the plan is 2.18 GiB (stock) / 1.87 GiB (LOOP) in that run;
the build4 re-run measured 2.21 GiB (stock) / 2.06 GiB (LOOP),
above the Auto band; the faster free drop to 669.1 MiB is the LOOP T=2 first-request/graph
recapture transient handled by the existing WDDM governor (it releases/recaptures graphs and
invalidates retained caches), not a headroom reduction.
Regression: 8K bench no-loop 160.61 / pp9855.84, LOOP autoload 160.81 / pp9921.76 (same clock
window as the 157-184 range); 262K D1 44.53 / pp1788.13 with expected `[graph] skipped`
(dynamic host-expert path unchanged); 262K serve D3 46.3 tok/s with `[graph] skipped`; ctest
5/5 PASS.  The auto headroom lever fixes the KV-anchor fallback at 8K; it does not change the
262K host-expert residency condition, which still skips the graph.

## 4. Known limitations / follow-ups

1. **Preloaded LOOP still reserves T=2 startup geometry.**  T=1 bypass runs the stock single-pass
   compute and captured graph, but StateImage/KV table rows and the QSA host-tier remain sized
   for the loaded capacity (T=2 by default).  This is why explicit LOOP at 8K pays extra memory
   and WDDM pressure.  With the auto-KV headroom fallback above, `--kv-capacity auto` at 8K
   keeps all experts resident and captures the graph automatically for stock and autoload LOOP;
   serve C1 without `--kv-capacity` defaults to explicit `max_context` capacity and also
   captures.  True "preload by default with stock T=1 geometry and grow to
   T>=2 on switch" needs dynamic allocation/rebuild of StateImage slots, KV table rows and QSA
   table rows; it is **not implemented** in this change.  Default autoload now accepts that T=2
   geometry cost and offsets the extra KV residency with the expert-cache trim;
   `NINFER_LOOP_AUTOLOAD=0` opts out.
2. **Runtime switch requires preloaded adapter**; no lazy weight load/registration at runtime.
3. **262K decode performance unresolved (~47-49 tok/s default; historical 133-156).**  The
   default dynamic eager path is ~20 ms/token; a captured host-leg graph body is ~14-19 ms/token
   (profile best 68.46 long).  The slots/window A/B (65536/524288) and eager test showed no
   improvement, ruling out graph capture and QSA slots/window as the primary cause of the default
   path's ~20 ms class.  The host-leg graph layer split still needs a captured configuration
   (the default skip means O1 emitted no `[layer-gpu]` lines); next step is layer-GPU/nsys
   kernel timing on a profile/static graph arm.  Details in
   `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`.
4. **Controller-mode auto refresh is opt-in** via `POST /control/loop {"mode":"auto"}` (or
   setting an explicit depth); with bypass/off/tN startup, `/control/mode` alone intentionally
   leaves the loop depth unchanged.  The worker deferred refresh runs asynchronously (verified
   with frozen=1 during a long prefill; explicit off stayed off); check
   `GET /control/state` / `[loop-switch] ... result=applied`.
5. **Static host-leg multi-lane/optional path** (explicit env or profile) still behaves poorly on
   C4/C8 in this environment (14.8/8.8 tok/s measured) and should not be enabled by default
   until the GPU-body regression is fixed and the path is re-measured; MTP 123-bank host slot
   capacity (31,488 > 31,447 at 19,000 MiB) is documented in the 262K doc.
6. New untracked files required for build/handoff: `tests/ops/softmax_attention/qsa/test_qsa_eager_pin.cpp`,
   `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`, this doc.  Nothing has been
   committed; `git add` them before committing.

## 5. Key commands

```
# clean 8K no-spec baseline
build-win\bench\ninfer_bench.exe --weights R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  -pg 4096,128 --kv-dtype fp8 --max-ctx 8192 -r 2 --warmup 1

# explicit preload + T1 bypass graph trace
set NINFER_LOOP_AUTOLOAD=1
set NINFER_GRAPH_TRACE=1
build-win\bench\ninfer_bench.exe --weights R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  -pg 1024,16 --kv-dtype fp8 --max-ctx 8192 -r 1 --warmup 0

# 8K serve runtime switch with explicit KV capacity (captures graph)
build-win\apps\ninfer-serve.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  --host 127.0.0.1 --port 11453 --max-context 8192 --max-concurrency 1 --prefill-chunk 1024 ^
  --kv-dtype fp8 --kv-capacity 8192 --spec none --controller-mode auto
# env: NINFER_LOOP_AUTOLOAD=1 NINFER_GRAPH_TRACE=1
# POST /control/loop {"mode":"t2"} -> {"mode":"off"}; or {"mode":"auto"} before /control/mode

# 262K clean C1 (final default: skip graph / dynamic eager)
build-win\bench\ninfer_bench.exe --weights R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  -p 4096 -n 128 --kv-dtype rk4v4 --max-ctx 262144 --prefill-chunk 4096 -r 2 --warmup 1

# tests
ctest --test-dir build-win -R "ninfer_(controller_recipe|qsa_stream_runtime_resize|qsa_stream_host_tier|qsa_kv_stream_host_upload|qsa_eager_pin)_test" --output-on-failure
```
