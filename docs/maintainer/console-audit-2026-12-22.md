# HTML console publish-gate audit — task63 (2026-12-22; task65 update 2026-12-23)

Status: **complete**, updated for task65 (media-span vision checkpoint reuse re-enabled; §6).
Base HEAD `dc27bbf12`; this audit changes only console HTML/tests/docs/copy.
Scope: every card / field / static text in `tools/console/console.html`, `tools/console/README.md`,
launch-form help, log hints and the status lines. Runtime behavior was not changed. The page still
reads everything from `/monitor/*`, `/control/state`, `/api/lmcache.json` and `/api/gpu.json`; fields
the engine does not publish stay `—` / `引擎未上报`, with no demo substitute.

## 1. Live audit environment

- Built serve snapshot: `build-win\apps\ninfer-serve.exe` SHA-256
  `4736af0bd91b2d1672d8d9a1c901e4b03e5bfaea533abc7f3626e1423377a10e` (same binary used by the
  task58/60/64 final validation; task62 C++ was already in this build).
- `bench_mutex` + `bench_guard` floor 8000 / start 16000; all runs `killed=false`.
  `guard_launch.json`: min_free 21593.9 MiB, 22.0 s. `guard_screenshot4.json`: 21495.6 MiB, 47.6 s.
- Console `:18099` → engine `:18098`. Launch through `/api/launch`: q4native
  `qwen4_35b_a3b_q4native.ninfer`, `max_context=8192`, `max_concurrency=1`, `prefill_chunk=1024`,
  `kv_dtype=fp8`, extra args **`--vision --spec mtp --draft-tokens 2 --no-thinking`**.
  Launch argv recorded in `launch_status_after.json` contains **no `--no-cuda-graph`**.
- Engine start 12.7 s; live values: `weights 2.69 GiB`, `CUDA sync spin`, governor enabled.
  `/monitor/info.configuration` reported `engine.cuda_graph=false`,
  `speculative.backend=mtp`, `speculative.draft_tokens=2`, `engine.vision=true`;
  log: `[graph] disabled: speculative decoding (mtp) runs the draft path eagerly`.
  So "CUDA Graph 关" is the engine's config value, not a console-added flag.
- Vision/MTP live run at task63 time (build `4736af0b`, task64 default still active): text → `OK`
  (0.44 s); image ×2 → `white` (case-insensitive **White**), walls 1.231 s / 0.131 s. Both image
  requests had `prompt_tokens=1216`, `reused_prompt_tokens=0`, `computed_prefill_tokens=1216`
  (cache0 under task64). **Task65 now re-enables same-media reuse — see §6.** Log included
  `[vision] host-resident weights: 280664992 bytes (267.7 MiB) in 333 objects; device upload deferred to first image request`,
  `[vision-reclaim] free=695.5 need=267.7 required=1223.7 -> shrink expert pool 17692.0 -> 16668.0 MiB`,
  `[vision-reclaim] free=1709.8 MiB ... -> upload allowed (pool 16672.0 MiB)`,
  `[vision] promoted host-resident weights to device: 280664992 bytes (267.7 MiB) in 333 objects; resident for reuse`.
  This is the task60 shrink path; the no-shrink message is the same site's `-> no shrink` branch
  (validated by task58/60 evidence when free already meets the guard). `[mtp] norm offset: none ...`
  present; no MTP failure. (MTP+vision validated twice before this audit in task58/60; current run
  used the same `4736af0b` binary.)
- Rendered evidence:
  `.temp/task63/console_fleet.png` and `.temp/task63/console_instance.png` (1600-wide headless Chrome,
  after awaiting the 30 s rate window); rendered DOMs `.temp/task63/console_fleet_live_dom.html` and
  `.temp/task63/console_instance_live_dom.html` (instance view switched by CDP `view('inst')`).
  Raw API captures: `engine_ready.json`, `engine_after.json`, `control_state_after.json`,
  `launch_status_after.json`, `screenshot_engine.json`, `audit_results.json`, `live_audit.out`,
  `launch_interesting_lines.txt`. The earlier task62 live rate capture is
  `.temp/release_final/console_rate_live_results.json`.

## 2. Findings and fixes (copy/UI only)

| # | stale finding | fix |
|---|---|---|
| 1 | Header `plan-strip` still said `当前阶段 第 3 层 · 调优 / 控制器判据接线`, old `当前项`, old `930 MiB` gate numbers `4801 2.052284/7.785666`. | Removed the obsolete plan strip (it was static demo-era project text, not live data). |
| 2 | Launch form summary said `后端没有运行时热集 API` (false since runtime hot-set API landed). | `Hot-set 启动 env / 策略（重启生效；运行期热集控件见上方卡片）`. |
| 3 | State card `CUDA Graph` / controller `CUDA Graph` were hard-coded "未发布" although `/monitor/info.configuration["engine.cuda_graph"]` exists and is published. Label was "图层". | Renamed to CUDA Graph; helper `engineCudaGraphFromInfo()` reads `engine.cuda_graph` (boolean → `开`/`关`, missing → `未发布`). Live: `关（engine.cuda_graph）` / `engine.cuda_graph=off`; launch argv has no `--no-cuda-graph`. |
| 4 | Fleet matrix column said `TTFT p99` but code displayed p50 from the bins. | Computes/display `binsQuantile(q, 0.99)` now; live showed 375 ms / 498 ms from 1 sample and p99 value. |
| 5 | Instance "生效策略" hard-coded `route · 环 S=8 · epoch 64`, `host_direct 开 · static_fast 备`, `SLO 准入 阈值模式 · 默认 0 不拒绝`; not in the current API and contradicted the page's own "未上报" policy. | These three rows now state `引擎未发布`. `并发 C / lanes` renamed `并发 C` (only C is in info); CUDA Graph from config (item 3). |
| 6 | Legacy demo notes claimed `S 固定 8（实测 16/32 槽 −1.7%/−5.7%）…`, `缺口全部来自表发布+字节上传 … 12 GiB 36.0% / 16 GiB 70.8%`, while the cards show `引擎未上报`. | Notes now say these legacy placement/coverage fields are not published by current `/monitor`; readings remain `引擎未上报`; no historical demo numbers presented as live. |
| 7 | README claimed the hot-set runtime API is unavailable for "Flash-Next / e2 family profiles … backend 400". `Engine::apply_hot_set_control` serves the generation engine; 400 is validation failure, and adaptive seats vary by artifact. | Replaced with accurate statement: `recipe.hot_set` reports whether adaptive hot-set applies; a valid write can legitimately be a no-op; 400/409 only for invalid/locked requests. |
| 8 | Launch help for `--draft-tokens` said "27B 稠密与 35B MoE 实测均 7 最优" (stale for q4native 262k/C4 DFlash2). | Describes default 7 **and** the tuned-preset exception: DFlash2 with old q4native 262k/C4 tuned preset gets default k12 only when the flag is absent; explicit 1..15 pass through. |
| 9 | Launch heading `lMsg` stayed `未启动` when page loaded against a running/externally-started engine (only `lState` updated). | `tickLaunch` now mirrors the running text (`运行中 pid N` / `运行中（外部启动）`) into `lMsg` when not launching. Live DOM: `lMsg = 运行中 pid 40396`. |
| 10 | JS footer reset text still wrote `带 = 采样 min–max` (would undo the task62 static footer). | Writes `带 = 1s min–max · 30s wall avg 主口径`; static footer matches. |
| 11 | Console auto-spec log told the user `q4native 128k+/native e2/precision` even though the code branch excludes q4native. | Message now says `non-q4native: precision / native e2 / Qwen4Exp` (no runtime/policy change). |
| 12 | Static header pill claimed `LMCache 0.9.9` without a source. | Pill no longer claims a version (tooltip: version not published by metrics); port/WSL contract kept. |
| 13 | Fleet matrix note `已停档不占显存…` implied cross-tier demo state; 覆盖/capt columns are actually unpublished. | Note now explains 覆盖/capt are engine-unpublished `—` and rows open the instance view. |
| 14 | Task63 added a task64-disabled vision-span note; **task65 changed the default to re-enable same-media checkpoint reuse** (after the QSA state-lifetime fix), so that copy is now stale. | Updated under TTFT/KV: `视觉前缀：media-span checkpoint 复用默认开启（task65）；同图第二次可命中（White cache96），不同图 cache0 不串图；NINFER_VISION_PREFIX_REUSE=0 回退旧拒绝。` README documents the same and the task65 evidence. |
| 15 | Launch log had no explanation of the new `[vision]` / `[vision-reclaim]` / `[graph] disabled: speculative ...` hints. | Added a one-line legend under the launch log: host-resident/promoted, task60 reclaim no-shrink/shrink/upload-allowed are protection not errors; speculative eager graph off is the engine's decision and the console never auto-adds `--no-cuda-graph`. |

The only "prefix hit" field is `reused_prompt_tokens / prompt_tokens` from `/monitor`; next to it
the current note states task65 default reuse. First image is cache0; a repeated same image after
text is expected to show cache96 (task65; different images remain cache0 and must not collide).

## 3. Verified item list (live DOM cross-check)

- **Header / tabs / mode**: auto/perf/stable labels follow `requested_mode`; Loop select uses
  `/control/loop`; `fleetState` was `引擎 1 · ready · :18098`; LMCache pill has no fabricated version.
- **Source bar / chart**: `srcDetail` says service-interval wall avg, 30 s primary, 15/5 s/cumulative
  on cards, last-completed uses active-work seconds; fleet chart default `decode 30 s wall avg`, and
  dropdown has separate `decode/prefill 30s` and `decode/prefill 5s` choices; band note says
  1 s min–max, not confidence. Chart window label includes the chosen metric.
- **Aggregate cards**: live DOM after the 30 s wait: `f-dec-sub = 15 s wall 0.0 · 5 s wall avg incl. idle 0.0 · 5 s band 1s min–max 0.0–0.0 · 累计均值 0.0 tok/s（27 s wall） …`;
  `f-pre-sub = … 累计 prefill 1,216 tok · chunk 4,096`. Big numbers are 30 s wall average;
  task62 rate live check showed actual numeric rolling values at 24.55 s
  (`rolling_30s decode 0.0407 / prefill 1.0999`, `cumulative` same), and the latest capture has full
  `rate` shape (`basis=service_interval_wall`, `idle_included=true`, 5 s band keys).
- **Last completed line**: live `最近完成 #1 · prefill active 76 tok/s · decode active 42.8 tok/s · prompt 28 → output 2 tok · TTFT 396 ms · total 0.42 s`; active formulas use
  `computed_prefill_tokens/prefill_seconds` and `max(completion_tokens-1,0)/decode_seconds` per task62; earlier `27/1188` run showed active prefill 607.2 / decode 123.3 with details. The line is
  separate from `service_interval_wall` and names the basis in its note.
- **VRAM / RAM / KV disk / upload**: live `f-vram 23.5 GiB`, `f-vram-sub 逻辑 KV 2 / 128 页（引擎自报）`;
  `f-ram 42.6 GiB`, `物理内存 64 GiB 总 · 可用 21.1 GiB（Win32）`; `f-disk 2.44 GiB`, LMCache L1
  `20.3%` (independent source); `f-up 0.00 GB/s`, `PCIe H2D（NVML）· 下发 0.01 GB/s`. NVML/NVML-absent
  and LMCache-disconnected placeholders were checked in code/tests; no demo values.
- **GPU cards**: power/clocks/temp/PCIe read NVML; `gpu-limit` unset when no limit; voltage note
  explicitly says no official API. Values in live DOM/screenshot.
- **Fleet matrix**: `TTFT p99` now uses p99; coverage/capt show `—`; trend is from 30 s decode series.
- **Controller card**: live showed requested auto → effective stable (WDDM/startup state), `c-bar`
  from mode bar text + control seq, `c-guard` from controller `detail`, `c-per` from `/monitor` info.
  Its labels are state-derived, no fabricated numbers.
- **Placement / coverage cards**: all fields absent from `/monitor` show `引擎未上报`; notes no longer
  cite old anchors. `f-static/f-nomiss/f-cap/f-fail` all live `引擎未上报`.
- **State card**: all labels map to `/control/state` (recipe, hot_set, loop, controller,
  wddm_governor, startup_env_defaults); live `recipe.enabled=false` → recipe-specific fields show
  `disabled …`/`—`; hot-set fields showed `phase 学习 · learning`, `policy=dynamic`, `variant=q4native`,
  9 profiles, `profiles discovered 9`, `env_locked=unlocked`; loop showed `未加载` / `—`; WDDM
  `enabled=1 · active=0`, free 1473.5 MiB, pool_shrinks 0; controller seq 0 · live=0 · startup.
- **Hot-set controls**: buttons/profile select sourced from `hs.profiles`, `env_locked` disables
  all; responses `{ok, accepted, queued, applied, detail, hot_set}`; unit test covers apply,
  200/202/400/409 paths; no runtime semantics changed.
- **LMCache card**: live LMCache was running; `lcStamp 实时 · 23:49:48 · 52 个样本`, `lcStateText
  运行中 · 6555/18080`, L1 used 2.44 GiB / 20.3%, chart etc. The note's old `531/538` is a historical
  measurement, not a live counter; no claim that LMCache publishes no data. `lcNote` says repeated
  failures form a gap.
- **Launch panel**: model root picker, port, ctx/concurrency/chunk, KV dtype, extra args, LMCache
  checkbox, start/stop; all live. `lMsg/lState` = `运行中 pid 33416`; argv echo fills the form from
  `/api/launch/status.json`; no auto `--no-cuda-graph` in argv. Hot-set startup summary fixed;
  draft-token hint fixed; deprecated legacy instance card is hidden (`display:none`).
- **Instance view**: `i-art = MoE · Qwen4ExpForCausalLM · fp8-e4m3-row256 · max-context 8,192`,
  `i-dec/i-pre` 30 s averages with 15/5/cumulative sub-line, `i-ttft` / p50-p99 from events.
  At task63 time (task64 default) `i-kvh = 0/1,216 token 复用 · 0%`; after task65 the same
  image repeat is cache96 (see §6). `i-last-req` same active-work line.
  `p-mode = 引擎 stable（启动初值）`, `p-conc = C=1（/monitor/info 启动配置）`,
  `p-freeze` from controller, `p-graph = 关（engine.cuda_graph）`, `d-graph = engine.cuda_graph=off`,
  `放置/路径/SLO = 引擎未发布`, `p-pf/p-sc = 引擎未上报`.
- **Requests / log**: live `reqCount = 0 活跃 · 1 最近事件 · submitted 1 / completed 1`, table
  shows the completed event row; log count 0; notes say only engine-published fields and
  gaps. No prompt/output text is displayed (footer and note both say so).
- **No-engine path**: `markDemoCards` clears all live IDs (including new last-request IDs) and
  labels `未接入`; the old synthetic generators are not called. Static old plan strip is gone.

## 4. Tests

All pass after the audit edits:

```
node tools\console\test_console_loop.mjs            -> console loop dropdown: ok
node tools\console\test_console_control_state.mjs   -> console recipe/hot_set state: ok
python tools\console\test_console_env.py             -> console startup env: ok
node .temp\task63\check_html_syntax.cjs              -> inline scripts syntax ok: 2
```

Added assertions in `test_console_control_state.mjs`: no stale hot-set-API text / old plan strip /
old footer; `engine.cuda_graph` from info; **task65** vision-span re-enabled copy and
`NINFER_VISION_PREFIX_REUSE=0` (and no task64-disabled note); draft-token k12 help.
`test_console_env.py` already covers near-tier thresholds (heavy free 22165 → EC14900; 23000 → near;
below 22000 → EC14000) and no-auto-`--no-cuda-graph`; those behaviors are unchanged.

## 5. Remaining limits (not fixed; truthful UI)

- 30 s/15 s windows need ~80 % of their 1 Hz span; primary series falls back to 15 s then 5 s during
  warm-up. 5 s band is only 1 s min–max, not a confidence interval. 30 s average includes idle.
- This audit launched q4native at `max_context=8192` C1 with vision+MTP; it did not rerun a 262k C4
  near-tier throughput run. Near geometry is verified by `test_console_env.py` + task51/58 evidence;
  the tuning preset remains opt-in (`NINFER_CONSOLE_TUNED=1`).
- Vision-span checkpoint reuse is re-enabled by default (task65): an identical image after an
  intervening text request can reuse cache96 and answer White; a different image is cache0
  (Red is the tested different-image answer) and must not collide. `NINFER_VISION_PREFIX_REUSE=0`
  restores the task64 conservative refusal (text-only prefixes remain reusable). First image stays
  cache0; the media-span digest is what separates different images.
- Old demo-only "静态率/无缺失步/capt/溢出环/预取" fields remain in the layout but are explicitly
  `引擎未上报`; the legacy hidden instance card and some historical notes (LMCache 531/538,
  etc.) are kept as historical context, not live counters.
- `p-graph` reports the engine's `engine.cuda_graph`; it does not independently prove graph capture
  eligibility (that is the engine's job).

## 6. Task65 update (2026-12-23) — media-span checkpoint reuse re-enabled

Task65 (`ae1f4ab81`) root-caused the task64 wrong-answer-after-intervening-text failure: local
streamed-QSA row blocks were snapshotted only when the loop adapter was loaded, so the
non-loop q4native T1 vision checkpoint had no `local_qsa_stream` sidecar and reused the lane's
volatile row after a text request overwrote it. `capture.cpp`/`pause.cpp` now snapshot local
QSA stream rows for every enabled streamed-QSA mode (passes=1 + loop passes) and restore resets
the replay map. **Default is now media-span reuse enabled**; the task64 refusal remains only as
the explicit opt-out `NINFER_VISION_PREFIX_REUSE=0` (text-only prefixes stay reusable).
`NINFER_VISION_PREFIX_REUSE` is an operator env inherited from the environment that starts the
console/engine; it is not in the console's validated startup-env widget whitelist.

### Task65/task66 live re-check (2026-12-23, current build)

- Serve snapshot `.temp\task66\serve\infer-serve.exe` SHA-256
  `ed4ed1b01a6d216b4ea3c5d2592bedf1d9eeef088fd2d8fc4c6ef482b9aa86e2` (build with HEAD
  `9fc7ef42f`, after task65 + P2 groundwork). q4native `max_context=8192` C1 fp8,
  `--vision --spec mtp --draft-tokens 2 --no-thinking`; `bench_mutex` + guard floor 8000
  (`min_free=21065.2 MiB`, `killed=false`, 21.8 s). `NINFER_PREFIX_MATCH_DEBUG=1` set in the
  console/engine environment only for the check (not a default).
- Sequence **image (white) → intervening text → same image → different red image**:
  - image1: content `white`, `usage.prompt_tokens_details.cached_tokens=0`, prompt 103, 1.253 s;
  - text: `OK`, cached_tokens=0, prompt 28, 0.526 s;
  - image2 same image: `white`, **cached_tokens=96**, prompt 103, 0.089 s (reuse; log:
    `[prefix-match] vision-span checkpoint reuse enabled frontier=96 prompt=103`, digest
    `e3746d49f57e1dc78558a4998bc38ab6`; item span `31+64`, 256 patches);
  - image3 different red image: trimmed content `Red` (`' red'` from tokenizer), **cached_tokens=0**,
    prompt 103, 0.848 s — no image collision.
  This matches the task65 proof (`.temp\task64\PLAN.md`: first White cache0, after text second
  White cache96; different Red cache0; 24-id/PPL exact). Evidence in `.temp\task66\audit_results.json`,
  `launch_interesting_lines.txt`, `guard_vision.json`, `vision_live.out`.
- Current copy updated: TTFT/KV note (`视觉前缀：media-span checkpoint 复用默认开启（task65）；同图第二次可命中（White cache96），不同图 cache0 不串图；NINFER_VISION_PREFIX_REUSE=0 回退旧拒绝。`),
  launch-log hint, README ("Vision-span checkpoint reuse is re-enabled by default (task65)" with
  the opt-out and the same/different-image evidence), audit fixes row 14, ledger §314,
  final4-console-hotfix addendum, and task57 status note. No "task64 disables" sentence remains in
  current UI/README copy. The task63 audit-time cache0 measurements remain recorded above as
  historical task64-default behavior.
- Tests: console tests + inline JS syntax pass; `test_console_control_state.mjs` now asserts the
  task65 note and `NINFER_VISION_PREFIX_REUSE=0`, and that the task64-disabled README sentence is gone.

### Refreshed screenshots

The task63 fleet/instance screenshots were regenerated against the task65 copy and current build
(`ed4ed1b…9aa86e2`), then copied to `.temp\task66\console_fleet.png`,
`.temp\task66\console_instance.png`, `.temp\task66\console_fleet_live_dom.html`,
`.temp\task66\console_instance_live_dom.html` (guard `min_free=21076.0`, killed=false, 47.6 s).
The instance DOM contains the task65 re-enabled note and `NINFER_VISION_PREFIX_REUSE=0`, and does
**not** contain the old `image-span checkpoint 复用当前` sentence.
