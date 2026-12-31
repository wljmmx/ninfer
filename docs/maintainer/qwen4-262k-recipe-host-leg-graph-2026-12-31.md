# q4native 262K Generation recipe: static host-leg investigation and final disposition
Date: 2026-12-31. Task: hostfetch / task-3. Tree: tree-0bad98aca95e7e96.

## Final disposition (read this first)

**The 262K Generation recipe default does NOT enable static host-leg.** A verifier GPU run of
the candidate fix (`NINFER_HOST_STATIC_SEATS=1` emitted by the q4native recipe plus the
model_instance/ffn capabilities below) showed that the static host-leg partition is a net
regression on the default scene even though it makes the ordinary decode graph capturable:

| 262k C1 bench (clean env) | prefill t/s | decode out t/s |
|---|---:|---:|
| default recipe, pre-patch (dynamic host-fetch eager, `[graph] skipped`) | **2013.32** | **48.89** |
| default recipe + `HOST_STATIC_SEATS=1` (candidate) | 1675.05 | 42.76 |
| default + `NINFER_EXPERT_PROFILE_POLICY=auto` (4k profile) | 1827.9 | 45.43 |
| default + policy auto / `NINFER_EXPERT_PROFILE_BUCKET=262k` | 1869 | 48.97 |
| default + explicit 262k profile | 1888.52 | 50.26 |
| 262k-prompt long bench, default recipe pre-patch | 3803.26 | 45.83 |
| 262k-prompt long bench, candidate `HOST_STATIC_SEATS=1` | 4038.11 | 44.08 |
| 262k-prompt long bench, candidate + explicit 262k profile | 3948.61 | 68.46 |
| C4 recipe bench (`concurrency 4`, 4096+64) with candidate | 708.03 | 14.81 (batch 19.29) |
| C8 recipe smoke with candidate | 607.53 | 8.81 (batch 19.19) |

Therefore, per lead decision: `src/core/controller_recipe.h` was reverted to **not emit
`NINFER_HOST_STATIC_SEATS`**; it keeps an explanatory comment with these numbers. The
`model_instance.cpp` and `ffn.cpp` capabilities are **retained** for an explicit env / a
profile-selected seat plan / the console fixed-profile path; they are inert for the default
recipe (no static seats -> no host-leg graph allowance -> the pre-patch dynamic eager path and
pre-patch numbers return).

Final source state:
* `src/core/controller_recipe.h` — no new env default (35 env defaults as before). A comment at
  the old insertion point records why `NINFER_HOST_STATIC_SEATS` must not be defaulted here and
  cites the 2026-12-31 measurements.
* `src/runtime/engine/model_instance.cpp` — kept: (a) default id-prefix seat plan when static
  seats are explicitly requested and no profile file is selected; (b) host-leg graph allowance
  based on the installed static partition instead of `NINFER_EXPERT_PROFILE`; (c) non-zero env
  semantics for `window_graph_host_leg`.
* `src/models/common/text_arch/execution/ffn.cpp` — kept: adaptive route counting for the
  q4native host-leg resident form.
* This document — investigation, measurements, rollback rationale, MTP digits, rearm/route-entry
  explanations, and the remaining 3x GPU regression plan.

## 1. Symptom (pre-patch master)

Clean-env `ninfer_bench` on the q4native artifact with the 262k Generation recipe applied:

```
R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer
--max-ctx 262144 --kv-dtype rk4v4  (C1, spec none, chunk 4096, EC15977 pool, state1)
```

Logs: `H:\dshworkfiles\.temp\decode-diagnose\fix1-ctx262-short.log`,
`fix1-ctx262-full.log`, `serve-fix1-262k.log`.

```
[recipe] gate=default variant=q4native ... context=262144 profile=q4native-262k-c1: 35 env defaults
[defaults] ... profile not found - dynamic placement
[host] static host-leg feasible: complement=9480 <= host_slots=31447 (total=30720 pool=21240)
[host] dynamic prefill-full reservoir: 30720 experts in 3.43 s (static seats still off)
[graph] skipped: layer needs host fetch (pool cannot hold every layer; the split path's stream sync is illegal inside a capture)
pp4096+tg128  4096 128  prefill 1747.64  decode out 45.49 tok/s
pp262016+tg64 262016 64 prefill 3803.26  decode out 45.83 tok/s
```

The same `[graph] skipped` line appeared in `ninfer-serve` for the same recipe. The bench report
`decode_path=cuda_graph` is only the requested path; the graph was never installed, decode was
eager. The parent's ~52 tok/s serve short-request number belongs to this same class.

## 2. Root cause chain

1. **Recipe defaults omit static host seats.** `controller_recipe_env_defaults()` (q4native)
   emitted `STATIC_PLACEMENT=1`, `SEAT_PRESERVE=1`, `HOST_FULL_PIN=1`, `HOST_LEG_GRAPH=1`,
   `HOST_LEG_GRAPH_BATCH=C`, `PREFILL_HOST_FULL=1`, `EXPERT_HOST_ARENA_MB=19000` ... but not
   `NINFER_HOST_STATIC_SEATS` and not `NINFER_EXPERT_PROFILE` (the latter is a data asset and is
   never fabricated by the recipe).
2. **The default hot-set state machine selects no profile at startup.** For q4native with no
   explicit `NINFER_EXPERT_PROFILE` / `NINFER_EXPERT_PROFILE_POLICY`, selection is
   `policy=dynamic, phase=bootstrap, profile=""` (docs section 250); the learned profile arrives
   only at an idle boundary after enough route samples.
3. **The graph guard therefore skips capture.** `every_layer` is false (pool 21,240 of 30,720
   experts). `host_leg_graph` required `HOST_LEG_GRAPH && STATIC_PLACEMENT && HOST_STATIC_SEATS
   && HOST_FULL_PIN && NINFER_EXPERT_PROFILE != nullptr`; `window_graph_host_leg` required
   `NINFER_WINDOW_GRAPH && NINFER_HOST_STATIC_SEATS`. All false -> `[graph] skipped: layer needs
   host fetch ...`, `graph_ok=false`, `options.use_cuda_graph=false`,
   `planner.set_use_cuda_graph(false)`, no whole-step family prepared.
4. **Bypassing the guard is not legal, runtime recapture cannot recover it.** Without a permanent
   partition `ExpertStream::host_leg_decode()` is false (needs `static_placement_`, published
   `arena_device_base()` via `HOST_FULL_PIN`, `static_host_leg_feasible()`, `static_seats()`), so
   `ffn.cpp` takes the split path whose route read-back calls `cudaStreamSynchronize` - illegal
   inside capture (`cudaErrorStreamCaptureUnsupported`). That is the six-gate rule in
   `loop-t2-spec-verify-handoff-2026-12-29.md` section 3.5/7.1. Raising residency to
   `every_layer` is impossible on 24 GB (30,720 expert slots vs 21,240 pool seats).
   The runtime state machine does arm static seats later after 131072 total / 2048 per-layer
   samples (60 s cooldown) and `EngineCore::apply_adaptive_hot_set_at_idle()` tries
   release -> repivot -> recapture, but `Program::release_decode_graphs_for_memory()` returns
   immediately and `recapture_decode_graphs_impl()` returns false when `impl_->use_cuda_graph` is
   false (`program.cpp:567,635`). A graph skipped at construction stays eager until restart.
5. **What the historical numbers actually ran.** `qwen4-kv-streaming-design.md` section 49
   (round 46, 2026-12-15): q4native C1, max_context 262144, kv-capacity 262144, slots 32768,
   rk4v4, streamed on, prompt 78,004, max-new 64, no-spec: prefill 7.89k, **decode 155.9 tok/s**
   (full log `.temp/qsa_stream/c1_262k_78k_nospec_summary.log`; index_total_mib=160, kv tiering=1).
   `qwen4-qsa-sparse-gqa-occupancy-redesign.md` sections 148/149 used a static host-leg recipe
   with profile + `STATIC_PLACEMENT/SEAT_PRESERVE/HOST_ARENA_MB=19000/HOST_FULL_PIN/
   HOST_LEG_GRAPH/PREFILL_HOST_FULL`, **max-concurrency 4**, and measured 146.1-158.3 tok/s at
   4000 chars/64 new and 132.7 tok/s at 40k prompt. Section 184 (2026-12-20, C1 262k full prompt
   261,553, EC16000, QSA slots 65536, profile, `HL_PIN_INCREMENTAL=1`) is the closest
   apples-to-apples baseline: prefill ~7500, **decode 133.6-137.2 tok/s**, round 7.26 ms,
   `gpu_span≈7.36 ms`, `host_submit 0.38-0.51 ms` (baseline without INCR 115.4 tok/s).
   None of these was the profile-less dynamic-bootstrap default; the current 42-50 and history's
   133-155 are different configurations and code generations.

## 3. Changes that were explored (final kept/reverted state)

### 3.1 `src/core/controller_recipe.h` — reverted (candidate emitted `HOST_STATIC_SEATS=1`)

Candidate: add `add("NINFER_HOST_STATIC_SEATS","1")` to the q4native env defaults (35 -> 36
defaults; explicit operator env still wins through `set_env_default`). It filled the only missing
ingredient of the recipe's host-leg block and made the default pass the host-leg allowance.
Measured result: D1 48.89/2013 -> 42.76/1675 (-13% decode, -17% prefill); D2 45.83 -> 44.08;
C4 14.81 out tok/s, C8 8.81 out tok/s. Lead reverted the emission; the final file only carries
this comment at the insertion point:

> Do NOT default NINFER_HOST_STATIC_SEATS. Forcing the permanent host-leg partition on the
> q4native 262K scene made the default recipe slower (2026-12-31 RTX 4090 measurements: C1 short
> prefill 1675 vs 2013 dynamic tok/s, decode 42.8 vs 48.9; C4/C8 14.8/8.8 tok/s), because
> prefill/first decode fall back into the mapped-host expert path. The engine keeps the static
> host-leg capability for an explicit env or a profile-selected seat plan.

Consequences: final default stays at 35 env defaults; the default graph decision is the
pre-patch one (`[graph] skipped: layer needs host fetch` with `NINFER_HOST_STATIC_SEATS` unset);
tests that check the q4native env defaults remain unchanged. An explicit
`NINFER_HOST_STATIC_SEATS=1` or a selected profile (`model_instance.cpp` then sets both
`NINFER_EXPERT_PROFILE` and `NINFER_HOST_STATIC_SEATS`) still reaches the static host-leg path.

### 3.2 `src/runtime/engine/model_instance.cpp` — default id-prefix seat plan (kept)

In `attach_expert_cache()`, the static-seat plan block previously installed a plan only when
`NINFER_EXPERT_PROFILE` named a readable file. A new `else` installs the deterministic id-prefix
complement as an explicit plan when static seats are on but no profile file was selected:

```
plan[b] = { resident, resident+1, ..., count-1 }   // per bank, pool keeps [0, resident)
residency->plan_static_seat_lists(plan);
```

This is the historical P4.1 partition, made explicit so that:
* `plan_static_seat_lists()` triggers the load-time `NINFER_PREFILL_HOST_FULL` fill of every
  expert (30,720 <= 31,447 slots at 19,000 MiB) and sets `prefill_full_resident_`;
* `pivot_install()` filters host-held experts by the installed plan complement, so a prefill-full
  all-expert mapping does not make it refuse ("tier holds 256 but pool has 177");
* the hot-set state machine (`plan_static_seat_lists_from_scores`, `heat_current_seats`) has a
  plan to preserve/replace at an idle boundary.

Log line: `[host] static seat plan: default id-prefix complement, 120 banks, 9480 experts seated
(no profile file; hot-set learning re-seats at idle)`. Only reached when someone explicitly sets
`NINFER_HOST_STATIC_SEATS` (or a profile path sets it); inert for the final default recipe.

### 3.3 `src/runtime/engine/model_instance.cpp` — graph allowance by installed partition (kept)

`host_leg_graph` no longer tests `NINFER_EXPERT_PROFILE`; it tests what was actually installed:

```
static_host_leg_partition = host_residency != nullptr && host_residency->static_seats() &&
                            host_residency->static_host_leg_feasible() &&
                            host_residency->seat_plan_installed();
host_leg_graph = HOST_LEG_GRAPH && STATIC_PLACEMENT && HOST_STATIC_SEATS && HOST_FULL_PIN &&
                 static_host_leg_partition;
```

Four env flags still need non-zero values; an explicit `"0"` opts out (`host_leg_env`). If the
host cannot hold the complement (pageable scene, undersized arena) the feasibility block already
disabled static seats, so the allowance is false and the old `[graph] skipped: layer needs host
fetch` guard applies. `window_graph_host_leg` now uses the same non-zero helper, so
`NINFER_WINDOW_GRAPH=0` / `NINFER_HOST_STATIC_SEATS=0` read as off instead of "present".
`graphs.cpp::prepare_graphs()` still re-validates `host_leg_decode(1)` on every routed stream and
prints `[graph] capture skipped: static host-leg partition unavailable (eager fallback)` when the
partition is not real; that guard is untouched.

### 3.4 `src/models/common/text_arch/execution/ffn.cpp` — q4native host-leg adaptive counting (kept)

`ExpertStream::ensure_split()` returns at the `host_leg_decode(tokens)` early branch before its
host-side route-count loop, so a q4native host-leg resident decode never fed the hot-set state
machine. The resident branch of `split_moe_ffn()` already counts for precision/q4x/
`static_partition`; the condition now also accepts `variant == "q4native" && host_leg_form`
(`host_leg_form = streaming && moe.stream->host_leg_decode(columns)`). Inside a capture the
counter uses `expert_route_adaptive_device_note()` (a device kernel recorded in the graph; table
prepared by `expert_route_adaptive_enable()`); eagerly it uses the existing one-copy fallback
outside capture. Non-host-leg q4native decode still counts in `ensure_split`, so requiring
`host_leg_form` cannot double count. This only matters on the explicit static/profile path; it
keeps bootstrap -> learning -> profiled re-seat alive there.

## 4. Verifier measurements and interpretation

Logs: `H:\dshworkfiles\.temp\decode-diagnose\verify-*.log` (built with the candidate patch),
`verify-D1a-stage-timing.log`, `verify-D1a-token-phase.log`, `verify-D1-hostseats0-fallback.log`,
`verify-C4-262k-bench.log`, `verify-C8-262k-smoke.log`, `verify-D3-serve-262k.log`.

* Graph capture works with the candidate: `[hl-graph] captured resident host-leg routed_swiglu:
  bank=0 columns=1 (ExpertSubset All, AddResidual, no host fetch)`, `[graph] ordinary family
  captured: loop_T=1 bypass=0 batches=1 profiles=8 topologies=1`, capture measured +93.8 MiB vs a
  12 MiB plan allowance (warn only); `[graph] skipped: layer needs host fetch` disappears.
* D1 clean env candidate: 42.76 out tok/s, prefill 1675.05. `NINFER_HOST_STATIC_SEATS=0`
  fallback D1: **48.89 / 2013.32** (`[graph] skipped` returns). Static host-leg is therefore
  12-13% slower on decode and 16-17% slower on prefill than the dynamic fallback it replaced.
* D2 long prompt: pre-patch 45.83 / 3803.26; candidate 44.08 / 4038.11; candidate + explicit
  262k profile 68.46 / 3948.61. Static host-leg helps prefill (+6%) only, loses decode (-4%) on
  the default; the profile seed is the only large D2 gain (+55%) but still far below history.
* Profile-seed gradient (short D1): id-prefix 42.76 < 4k profile 45.43 < policy bucket=262k
  48.97 < explicit 262k profile 50.26. Seat content matters (+6-18% short, +55% long) but even
  the best short run (50.26, ~19.9 ms/token) and best long run (68.46, ~14.6 ms/token) do not
  approach the historical 133-156 tok/s (6.4-7.5 ms/token). **id-prefix vs profile is therefore
  not the main 3x gap; it is a secondary 6-55% effect.**
* Pool geometry: candidate logs show `[experts] ... pool=15977MiB`, `[host] static seats: 9480
  ... 120 banks`, `[experts] host tier slots=31447 ... slot_bytes=720896`, per-bank
  `seats=177/177/177` (pool 21,240 = EC16000), host 79/bank (9,480). Section 149's 188/bank
  was the older default 19,000 MiB budget (EC17000-ish, pool 16,986 MiB); section 184 achieved
  135.5 tok/s with EC16000, so the 177 vs 188 difference is not the cause either.
* Stage timing (D1a POLICY=auto, `NINFER_STAGE_TIMING=1`): `host_submit≈1.0 ms` (0.9-1.0),
  `gpu_span` avg **18.85 ms** (range 13.9-21.0), `wait≈17.8 ms`, token ~20 ms. Host work is not
  the bottleneck; the GPU graph body is.
* C4/C8 with the candidate: C4 `prefill 708.03 / decode out 14.81 / batch out 19.29 tok/s`;
  C8 `607.53 / 8.81 / 19.19`; multi-lane capture logs show `lanes=2 rearmed=0 streams=0` for the
  warmup shape. These are unacceptable production numbers and were the strongest argument
  against rolling the default to static host-leg (and against C>1 inheriting it).

## 5. `rearmed=0 streams=0`, `publishes=21 / decode_entries=0`, missing `[hot-set]`

**`rearmed=0 streams=0` is a logging/dispatch artifact, not the 22 ms/token cost.**
* q4native does **not** set `NINFER_HOST_LEG_PREFILL` (only `ggml_expert_banks && Qwen4_35B`
  does), so during prefill `host_leg_wide = host_leg_decode(columns>1)` is false and
  `ffn.cpp` does call `o1_mark_prefill_rearm()` (the lead's hypothesis of a missing mark is not
  the case).
* `graph_doorbell_on` is now default-on (`NINFER_CPU_DOORBELL` / `_GRAPH` default non-zero).
  `decode.cpp` (~line 716) consumes the marker first and forces the **first post-prefill decode
  step to run eager**. That eager step's `ensure()` rebuilds the pivot, which is exactly the
  `[pivot] streams=40 pool=21240 host=9480 uploads=549 (411.8 MB) total=5.7 ms` line once per
  prefill in D1 (`uploads=5886 / 141 ms` in the 262k D2 run). `decode.cpp` (~line 1392) then sees
  the marker already consumed -> `rearmed=0`; and the message is printed only for the process's
  first graph launch (`static launches` counter), a startup prime before any prefill, so it
  always says 0 now. Steady-state graph steps perform no rearm and no ensure (host_submit ~1 ms).
* `publishes=21` = 7 pivots x 3 runs per stream (startup pivot, post-capture repivot, one per
  prefill phase). `decode_pubs=0` / `decode_entries=0` mean no `ensure_split` publication runs
  on steady-state decode steps (graph replay); both are normal. `[hot-set]` is absent because
  64-128 generated tokens are below the state-machine thresholds (C1: ~400 samples/token, need
  131,072 total / 2,048 per layer, ~328 tokens; a 64-token run never reaches it) - not a bug, and
  not a reason to force thresholds.

## 6. MTP 123-bank digit and prefill-full refusal

An MTP q4native artifact has 120 text banks + 3 draft banks = **123 banks = 31,488 experts**.
At the recipe's 19,000 MiB host arena the tier has **31,447 slots** (`slot_bytes=720,896`), so
`plan_static_seat_lists()` prints `[prefill-full] host arena holds 31447 slots, all banks need
31488: raise NINFER_EXPERT_HOST_ARENA_MB (nothing filled)` and skips the full reservoir fill.
The digit is real: 31,488 > 31,447 by 41 slots (~30-64 MiB; use >= ~19.1 GiB with headroom, or
the production MTP value 32,300 MiB). The seat plan and complement still fit (79 x 123 = 9,717
reserved seats, plan installed, complement preheat still runs; only prefill-full declines).
With the recipe no longer defaulting `HOST_STATIC_SEATS`, the default MTP path is unaffected;
explicit-profile MTP deployments already had this constraint and use 32,300 MiB.

## 7. Remaining 3x GPU regression: where to look next

The current decode gap vs history is inside the captured GPU body (`gpu_span` 18.85 ms vs section
184's 7.36 ms at the same 262k C1 EC16000 setting), not host fetch/rearm/seat content. The
historical comparisons are imperfect: section 148/149 ran max-concurrency 4 (one active lane),
section 49 was a 78k prompt on a 2026-12-15 build, section 184 was a 261,553-token prompt on
2026-12-20. Use them as class references, not exact gates.

Known config deltas vs section 184's C1 effective config:
* `NINFER_QSA_STREAM_SLOTS`: section 184 C1 used **65536**; the current recipe leaves it to KV/
  engine auto, which resolves to `min(n_blocks,32768)` = **32768** for C1/C2 (release notes
  follow-up 2, 2026-12-26).
* `NINFER_QSA_HOST_TIER_WINDOW`: section 184 used explicit **524288**; current recipe leaves it
  to `qsa_host_tier_policy`, log shows actual window **65536-65536 rows=1** with mode cap 131072.
* Code generation: many QSA/graph/controller commits after 2026-12-20 (graph-doorbell defaults-on,
  state-driven QSA active table rows/window profile, loop/MTP graph rewrites, pool dial, WDDM
  recovery, etc.). Current prefill is also 1675-2013 tok/s vs historical ~7500, which points at
  the QSA/prefill/decode graph path broadly.

Concrete experiments (one quiet GPU session, verifier):
1. `NINFER_LAYER_GPU=1 NINFER_DECODE_GPU_GRAPH=1 NINFER_GRAPH_TRACE=1` with a clean or profile
   arm: after 24 replays `ninfer_layer_gpu_report()` prints `[layer-gpu] total=...` and one
   `gpu=... ms` per layer (40 text layers) -> separates the 10 QSA layers from GDN/mixer and
   FFN, and gives the true graph-body sum.
2. A/B the section-184 C1 values: `NINFER_QSA_STREAM_SLOTS=65536
   NINFER_QSA_HOST_TIER_WINDOW=524288` on the current binary (both default recipe and explicit
   262k profile); if `gpu_span` drops toward ~7 ms and prefill toward ~7.5k, the Dec-26 QSA-auto
   switch is the root cause; if not, bisect the post-Dec-20 QSA/graph commits.
3. `--no-cuda-graph` with the same env: compare eager GPU span vs graph span (the graph body
   should not be slower than eager kernels; it was in the candidate run).
4. If still unexplained: nsys kernel summary on one short decode window (`kern_sum`), and
   `NINFER_QSA_OP_TIMING` / `NINFER_PREFILL_GPU` for prefill-side attribution.
5. Only after the GPU-body regression is fixed should static host-leg be reconsidered as a
   default; the profile seed results (short 50.26, long 68.46) suggest seat content alone
   cannot recover 133-156 tok/s.

## 8. Verification of the final state (after revert)

```
# default clean-env 262k C1 recipe: expect 35 env defaults, no static seats, [graph] skipped
# host-fetch line, D1 ~48.9 tok/s / pp ~2013 (pre-patch class), D2 ~45.8 / pp ~3803.
build-win\bench\ninfer_bench.exe --weights R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer ^
  --max-ctx 262144 --kv-dtype rk4v4 -p 4096 -n 128 -r 2 --warmup 1

# explicit static/profile opt-in still works: with NINFER_EXPERT_PROFILE=<262k profile>
# (console default path), model_instance sets NINFER_HOST_STATIC_SEATS, installs the profile
# seat plan (or the id-prefix plan when no profile file is readable), and the host-leg allowance
# passes (logs [host] static seat plan ... / [hl-graph] captured ...). Expected D1 ~50.3,
# D2 ~68.5, with the GPU-body regression still open.

# explicit static seats without a profile (capability check): NINFER_HOST_STATIC_SEATS=1
# -> [host] static seat plan: default id-prefix complement; graph captured; measured 42.8/44.1.
# opt-out: NINFER_HOST_STATIC_SEATS=0 -> pre-patch dynamic eager.
# non-262k canonical bench (max-ctx 8192): recipe not applied, unchanged (~177 tok/s class).
# unit: ninfer_controller_recipe_test (35 env defaults; no HOST_STATIC_SEATS assertion),
# 24-id/PPL gate.
```

## 9. Alternatives considered and why not chosen

* **Raise residency to `every_layer`**: impossible on 24 GB (30,720 vs 21,240 pool seats).
* **Remove the split path's sync / O1 graph**: O1 is env-gated and a different contract; the
  split path's eager sync is required; capturing it risks `cudaErrorStreamCaptureUnsupported`.
* **Dynamic recapture only**: `Program` refuses release/recapture when `use_cuda_graph` was
  false at construction (`program.cpp:567,635`), and it would not help the first short requests.
* **Auto profile selection for the recipe scene**: depends on artifact-local `profiles/*.bin`,
  reintroduces fixed-profile semantics replaced by the state machine, and measured only
  45-50 short / 68 long here anyway.
* **Environment-only workaround** (`NINFER_EXPERT_PROFILE=...`): works today (console default)
  and remains the supported explicit path, but it does not fix the default and does not recover
  the historical GPU speed.
* **Defaulting `NINFER_HOST_STATIC_SEATS=1`**: tried, measured, reverted (section 4); graph
  capture alone is not enough when the GPU body is ~2.5x slower and multi-lane decode collapses.
