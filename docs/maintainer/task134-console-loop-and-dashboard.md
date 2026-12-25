# task134 — LOOP runtime capability and console dashboard reorganization

Date: 2026-12-25. Source code commit: **`ce9230177`**; docs commit follows. In-place final7 update.

## LOOP is a base capability, no env gate

- `normalize_engine_options` auto-discovers a Looped adapter before controller-recipe defaults:
  explicit `NINFER_LOOP_ADAPTER` still wins; otherwise `<artifact_dir>/looped/*.safetensors` or
  `<artifact_dir.parent>/loop/<artifact-dir-prefix>/...` is selected by family prefix. For the
  abliterated q4native live model this selects `R:\model\loop\qwen4_35b_a3b\Qwen4-35B-A3B-Loop.safetensors`.
- Auto-loaded LOOP starts in **bypass=true (stock T=1)** so stock output stays identical; it injects
  `NINFER_LOOP_PASSES=2` / `NINFER_LOOP_MAX_PASSES=2` defaults (T3 requires an explicit operator
  MAX_PASSES=3). The `NINFER_LOOP_EXPERIMENT` runtime gate is removed everywhere; a loaded
  non-bypassed adapter runs the loop schedule.
- `/control/loop` already switches off/auto/t2 at runtime. The top-bar selector is now enabled when
  `loop.loaded` is true; no more "启动加 NINFER_LOOP_ADAPTER" prompt.
- `NINFER_LOOP_BYPASS=0` is explicit startup-on; other non-zero values bypass; `NINFER_LOOP_BYPASS=1`
  is the auto default.
- **Speculative DFlash2 correctness:** with `max_passes=2`, switching bypass→t2 previously kept the
  T1 captured Finish graph and silently replayed T1. `set_loop_mode` now releases decode graphs on
  any bypass/schedule change. DFlash2 verify lacks per-pass active bindings, so `decode_raw` routes
  to `decode_ordinary_batch` while loop is active (draft disabled); `startup` sets
  `ordinary_fallback` when a loop adapter is loaded so ordinary host state exists.
- **Live evidence (tuned 262k/C4, vision, DFlash2 k4, no loop env):** loaded=true, bypass=true,
  max_passes=2, available=[2]; graph capture +605.1 MiB; no WDDM enter/shrink, free ≈1.15 GiB >
  high; health ok, chat OK. With prefix-reuse off: T1 69-token hash `d3ef40d5…`, T2 81-token hash
  `2391bbcf…`, off back to `d3ef40d5…`; with default prefix reuse: T1/off `d3ef40d5…`, T2
  `237d217f…`; all HTTP 200, no illegal/oom. T2 runs ordinary/no-draft (~30 tok/s vs T1 ~200);
  switching to T2 releases decode graphs for the process, T1-off continues eager until restart.
- T1 baseline gates unchanged: q4native 24-id `760 1156 682 8194 … 33`, PPL `0.161607/1.175399`;
  abliterated auto==stock 24-id/PPL `0.162320/1.176236`. Memory cap of T2 avoids the earlier
  T3 x3 KV/state pressure (which had caused WDDM shrink 14800→13776 and graph→eager).

## Console UI (only console.html/tests changed)

1. **LOOP selector:** enabled from live engine state; options auto/off/t2; no env hint; fixes stale
   `<option>` cache across loaded→unloaded→loaded transitions.
2. **Less text in decode/prefill cards:** short metric subline; full definitions remain in the
   hover title/`rateBasisText`. H1 headings shortened to `30 s wall avg`.
3. **Model page performance chart:** decode and prefill are one `instPerfChart` SVG with **two
   independent Y axes** — left decode/decode5 tok/s, right prefill/prefill5 tok/s. Each axis max is
   computed from its own series, so a 100 tok/s decode line is not flattened by 2000 tok/s prefill.
   The auxiliary-metrics chart is shortened to 200px. Synthetic verification: left 0–100 tok/s,
   right 0–2000 tok/s, both lines clearly visible; no JS/console errors.
4. **Information architecture:** total-control page keeps global summary cards, GPU state, cluster
   throughput curve, instance matrix, alerts, LMCache runtime, launch engine and DSV41 sidecar.
   Model-specific detail moved to the **模型页**: Recipe/Hot-set/WDDM/Loop state and controls,
   latest completed request, decoding/prefill curves, cache/KV, controller decisions, requests,
   logs. The dedicated model page tab was renamed from 实例大屏 to 模型页.
5. Tests updated and pass: `console loop dropdown: ok`, `console recipe/hot_set state: ok`,
   `console startup env: ok`, DSV41 8 tests OK. Headless Chrome screenshots in
   `.temp/console_ui/` (`fleet.png`, `model-synthetic-axes.png`, `loop-enabled-header.png`,
   `live_final_home.png`).

## Release gate state

- Build rc0 from code HEAD (ninfer, ninfer-serve, ninfer-perplexity, ninfer_bench + five unit
  tests); unit tests all pass.
- Final exes/console copied into `R:\infer-a3b-release-20261224-final7`; manifest/SHA256SUMS
  updated for task134; live restarted from the release folder (console PID 73592, engine PID 80236).
- Live log: `[loop] auto-discovered adapter ... default capacity T=2`, `[spec-finish] batch_limit=1
  ... captured_batches=1`, `[graph] capture measured +605.1 MiB (allowance 640)`, no WDDM
  enter/errors; `/control/state.loop loaded=true bypass=true max_passes=2 available=[2]`.
