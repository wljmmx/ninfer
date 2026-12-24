# DSV41 task-110: optional standalone sidecar in the HTML console

Date: 2026-12-24 (Asia/Hong_Kong). Owner: `dsv41-service`.
Decision (lead/user): **keep DSV41 as a standalone sidecar; do not merge the
engine into `ninfer-serve`.**  Task-110 extends the existing HTML console
(`tools/console/`) to manage the optional DSV41 sidecar.  It is off until
explicitly started; when it is not started it does not probe, spawn or modify
the ninfer launcher, LMCache, GPU/engine collectors or their data paths.
No vendored engine, NInfer default or R artifact changed.

## What was added

- `tools/console/lmcache_console.py`: `Dsv41Sidecar` class and routes.
  The console validates every page value, checks the engine executable name,
  model/engram/GGUF files and paths, restricts the sidecar to
  `127.0.0.1`, and spawns an argv list without a shell (same security style
  as the existing launcher).
- `tools/console/console.html`: a new “DSV41 独立 sidecar” card (below the
  ninfer 启动引擎 card) with Python/app/exe/model/Engram path fields, port,
  max context, parallel, DSpark/vision checkboxes + GGUF path fields and a
  memory-guard checkbox.  It shows status/health/engine pid/log tail and has
  start/stop buttons.  Poll failures are swallowed so the optional card can
  never break the rest of the page.
- `tools/console/test_dsv41_sidecar.py`: 8 stdlib fake-service tests
  (guard-on plan/defaults, DSpark/vision opt-in/autodiscovery, validation,
  mutual exclusion, start/health/stop, disabled route, HTML safe defaults,
  and a real `memory_guard.py` wrapper start/stop when psutil is available).
  All 8 passed.
- Existing console checks: `python tools\console\test_console_env.py` passed;
  `node tools\console\test_console_loop.mjs` and
  `node tools\console\test_console_control_state.mjs` passed.
- `tools/console/README.md` has a new “Optional standalone DSV41 sidecar”
  section with routes, body, defaults, CLI flags and tests.

## Endpoints and config/defaults

| Route | Behaviour |
|---|---|
| `GET /api/dsv41/status.json` | `enabled`, `running`, `pid`, `port`, uptime, exit code, `health` (`http`/`ok`/payload), settings, defaults, log tail; when `--dsv41-disable`, `enabled:false` and no probe/spawn |
| `POST /api/dsv41/start` | body = `python, app_dir, exe, model, engram, port, max_context, parallel, dspark, dspark_path, vision, mmproj_path, guard`; validates and starts one sidecar |
| `POST /api/dsv41/stop` | sends Ctrl+Break to the console-created process group, waits, waits for health to fall, falls back to `taskkill /PID <pid> /T /F` on timeout |

- Defaults **port 18441**, **max_context 32768**, **parallel 1**,
  **DSpark off**, **vision off**, **memory guard on**, bind
  `127.0.0.1`.  A release/default operator with no sidecar settings gets
  exactly these values.
- `engram` may be blank: the server auto-discovers `*Engram*.gguf` beside the
  model.  DSpark/mmproj paths may be blank: auto-discovered beside the model
  only when their checkbox is on.  DSpark/vision remain off by default.
- Guard on: wraps the service with `tools/memory_guard.py` and the safe
  thresholds (`--min-avail-mb 6000 --min-commit-mb 8000 --min-vram-mb 128
  --max-tree-rss-mb 40000 --max-tree-commit-mb 65000 --start-min-avail-mb
  16000 --timeout-sec 0`).  Guard off is available as an explicit operator
  choice (not the default).
- **GPU exclusivity**: the page refuses to start DSV41 while the
  console-managed `ninfer-serve` is running, and `POST /api/launch` returns
  HTTP 409 while the DSV41 sidecar is running.  This applies only to a
  running console-managed sidecar; with `--dsv41-disable` the sidecar object
  is absent and existing behavior is unchanged.  External (non-console)
  processes are not detected beyond the existing launcher's `running` state.
- CLI defaults: `--dsv41-python` (default this console's interpreter),
  `--dsv41-app`, `--dsv41-exe`, `--dsv41-model`, `--dsv41-engram`,
  `--dsv41-dspark`, `--dsv41-mmproj`, `--dsv41-cuda-bin`, `--dsv41-port`
  (18441), `--dsv41-context` (32768), `--dsv41-parallel` (1), and
  `--dsv41-disable`.  Defaults auto-detect the app under
  `<repo>/apps/strata-dsv41-service`, engine under
  `<repo>/build-strata-dsv41/strata-dsv41.exe`, model
  `R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf`
  and CUDA v13.5 when present.
- Logs: `tools/console/dsv41-service.log` and `dsv41-guard.json` beside the
  console (the console.log/ninfer log paths are not reused).

## Real smoke (console HTTP API, real IQ1_S sidecar)

`.temp/task105/phase110_console_smoke.py` started the real console
(`--port <free> --engine none`) with the task-105 venv and drove it over
HTTP:

- `GET /api/dsv41/status.json` defaults: `max_context=32768`,
  `parallel=1`, `guard=True`, `dspark=False`, `vision=False`, port 18441;
  app/exe/model/python auto-detected; all checks true.
- `GET /` HTTP 200: page contains `d41Card` and the safe 32K default.
- `POST /api/dsv41/start` with only `{"port": <free>}`: HTTP 200; running
  pid **66812**, health 200, engine pid **67028**, settings 32K / parallel 1
  / guard on / DSpark off / vision off.
- While running, `POST /api/launch` returned HTTP 409 with
  `"DSV41 sidecar is running; stop it before starting ninfer-serve"`.
- `POST /api/dsv41/stop`: HTTP 200, `stopped:true`, `health_down:true`,
  1.14 s; next status `running:false`; no `strata-dsv41.exe` remained.
- Outer watchdog log: no kill; min available 42,316.3 MiB; commit avail
  43,024.4; peak RSS 5,652.9 MiB; peak commit 29,479.0 MiB.  The console
  process itself was terminated by the test after the sidecar stop.

## Release layout expectations for release-final

To make the console auto-discover DSV41 in a frozen release (without flags),
place the service app directory at `<release>/apps/strata-dsv41-service`
(where the console lives at `<release>/console`) and the engine at
`<release>/build-strata-dsv41/strata-dsv41.exe` (or `<release>/strata-dsv41.exe`).
If paths differ, the console still works with `--dsv41-app/--dsv41-exe` or
by entering the paths in the card.  The sidecar Python must have the service
requirements (`regex`, `jinja2`, `pillow`) and, for the default guard,
`psutil`; pass `--dsv41-python` if the console interpreter differs.
Release-final handles final manifests/hashes; the wheel path/hash and the
exact file/list are in the task-108 report and the handoff message.

## Residual gaps

- Not a Windows SCM service; this is a console-managed process (start/stop
  by page/API only).  Sidecar process lifetime ends with the console unless
  the operator starts it separately via Task Scheduler.
- The console detects GPU exclusivity only for the console-managed
  ninfer-serve (`launcher.status().running`); an externally started
  ninfer-serve is reflected through existing launcher status if it answers
  on the configured engine port, but arbitrary external GPU users are not
  intercepted.
- DSpark/vision sidecar combinations were only validated in earlier tasks
  for the service, not re-run through the console card; the card passes the
  same validated CLI flags.
- The page/API currently has no auth of its own (same local/LAN console
  policy as existing launch routes); bind defaults stay local unless the
  operator uses `--host`.
- No version bump (service stays 0.1.0).
