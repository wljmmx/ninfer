# final6 release report — 2026-12-24

Task-109 release-final. Runtime code **`53377caee51ffdebb7d67d01cbe712d856830d65`**
(task111 vision fix on task110 `d3cf5b621` / task108 `2661a229d`), rebuilt after task111.
Final6 docs/copy commit (this report + console README/HTML copy) is on top. Worktree clean at
delivery. Release directory: **`R:\infer-a3b-release-20261224-final6`**. Final5
`R:\infer-a3b-release-20261223-final5` was not modified (manifest SHA
`cc3fd4b2ba3ad5e03f8d4a2bc91b11f8738c6b78e6930b74346b3a72396461b2`).

## Release shape and checksums

- **71 files, 2,143,168,721 bytes**, **70 SHA256SUMS entries all verify**. 4 programs, 13 runtime
  DLLs, `console/` 7 files (6 + `test_dsv41_sidecar.py`), `docs/` 12 files (release notes,
  canonical benchmark, final-audit, 9 DSV41 docs), `apps/strata-dsv41-service/` (runtime source,
  tools, requirements, README, pyproject, upstream MIT license/provenance), root `LICENSE`,
  `packages/strata_dsv41_service-0.1.0-py3-none-any.whl`, `build-strata-dsv41/strata-dsv41.exe`,
  `profiles/q4_expert_profile.bin`, `manifest.json`, `SHA256SUMS.txt`.
- **Manifest SHA-256 `47223c823c66f3ff7cad19361df92a71fe0d8c3e188eb46f3c45d29f38d50249`**.
- **SHA256SUMS.txt SHA-256 `a9b7fee3f07604d79e5a4fa576069caa92b7ff4047486294f1653e6234d58786`**.
- Wheel `strata_dsv41_service-0.1.0-py3-none-any.whl`: 77,141 B,
  `fa5bddd59842cf1fecbf510dfd061212e65a036bb705b9360ba021c29d3c1470`.
- Engine `strata-dsv41.exe`: 29,425,152 B,
  `5ce38777924a3c6e14122e0fe62b4efcaa6b8d52dd9bc3ebe45f34dab187ba22`.

Final gate exes (also `.temp/release_final/final6_stage_exes` was the *pre-fix* stage only; do
not use it — the current build and package are authoritative):

| program | bytes | mtime +08 | SHA-256 |
|---|---:|---|---|
| `ninfer.exe` | 467,438,080 | 2026-12-24 18:19:14 | `33b49be422d0c65292e7e418b563a886ed3a896ae7afe4ea7a3578cab6728251` |
| `ninfer-serve.exe` | 469,214,720 | 18:19:20 | `85adafb26525f41b8750d0285aa881c384c7e2f567b8cea40895682547f987b0` |
| `ninfer-perplexity.exe` | 465,540,096 | 18:19:25 | `22fce070df75c8b35af11396e1d19438c630a1600e08e09e3f4a9c0c47dc8869` |
| `ninfer_bench.exe` | 466,795,520 | 18:19:29 | `86b0d642522c6052cb359412184bd932ec6980cb3406bc527a164e3b6d2ce6c3` |

The pre-fix first rebuild was stopped from release at lead direction after the task111 blocker.
Task111 was fixed at `53377caee`; all four were rebuilt from the fixed tree (97-step incremental;
log `.temp/release_final/build_final6_fixed.log`). `mtp-page-audit` reported its own rebuilt
serve `B9DB7934…DEAC`; this release's frozen rebuild is `85adafb2…7b0`, freshly linked from the
same fixed HEAD and gate-validated here.

## Task111 blocker and fix (what changed)

The first final6 rebuild showed a real regression vs final5: q4native 8192/C1 untuned
`--vision --spec mtp` image1 → HTTP503 `[vision-reclaim] insufficient free VRAM after reclaim:
free=439 need=267.7 min_free_after=700` (final5 had free 815); same at 4096 and with
`NINFER_UPLOAD_ARENA_LEASE=0`; tuned q4native 262k/C4 rk4v4 vision+MTP loaded but hung in
`binding` after the reclaim shrink. Lead stopped final6; exact evidence is retained in
`.temp/release_final/final6_blocker.md`, `final6_vision*_blocked/`, `.temp/task111/`.

Fix **53377caee** ("restore vision headroom and make pool reclaim safe"): resident-vision plans
preflight deferred upload + free floor and use the existing host-expert fallback when no pool
can be shrunk; shared-slot pool shrinks prune stale required keys, refresh per-bank capacity and
drop old residency before the static-seat replan; vision pool replans keep decode eager because
recapturing the replanned graph families faults. Logs now show the fallback
(`[fallback] resident weights leave no room ... vision upload headroom requires more free Device
memory ... retrying with the routed experts in host RAM`) or a safe shrink + `upload allowed`.
All repros were rerun after the fix, pass, and their evidence is under `.temp/release_final/`.

## Gates on the final task111-fixed exes

- **24-id / PPL exact** (bench_mutex+guard floor8000; min_free 14016.6 MiB, killed=false,
  93.6 s; `final6_variant_gates_fixed.out`): q4native `1441 0.161607 1.175399`; precision
  `1441 0.163670 1.177825`; e2 `1441 0.161579 1.175366`; token IDs same as final5 goldens.
- **Vision+MTP regression PASS** for all four: untuned 8192/C1 fp8 draft2 (guard min_free
  19674.6, 29.8 s); untuned 4096/C1 fp8 draft2 (20013.3, 22.0 s); untuned 8192 with
  `NINFER_UPLOAD_ARENA_LEASE=0` (19629.4, 22.3 s); tuned 262144/C4 rk4v4 draft3 with
  `NINFER_CONSOLE_TUNED=1` (13765.2, 20.8 s; mode2 `NINFER_MTP_RESIDENT_EXPERTS=2` and
  `[spec-graph] ... EXPERIMENTAL` logged; reclaim shrink 14800.5→14288, `upload allowed`,
  promoted; `graphs=eager` recapture disabled after static replan). Every sequence: image1
  `white` cached0 → text OK → same image2 `white` **cache96** → different `red` image
  ` red` **cache0** → text-after OK (cached21). All rc0, no guard kill.
- **CPU/unit/console:** `ninfer_controller_recipe_test` `controller recipe: ok`;
  `ninfer_kv_checkpoint_test` `ALL OK`; console loop/state/env OK; sidecar 8 tests OK; inline
  script syntax 3 OK; DSV41 service CPU suite 80 tests OK.
- **Tuned env audit:** `NINFER_UPLOAD_ARENA_LEASE=1` and `NINFER_MTP_RESIDENT_EXPERTS=2` in the
  tuned q4native global tuple (task98 design; mode2 inert without MTP draft banks); the nine
  `_Q4NATIVE_MTP_GRAPH_ENV` keys are added only for `--spec mtp`; untuned `{}`; explicit
  operator env wins. DFlash2 tuned with no `--draft-tokens` gets k12, explicit 1..15 untouched;
  no auto `--no-cuda-graph`. `README`/console log-note copy updated accordingly.

## Packaged final6 console / DSV41 sidecar verification

Run from `R:\infer-a3b-release-20261224-final6\console` with `--engine none` and the task105
venv as interpreter; the console resolved the release app/exe/model/Engram/CUDA paths itself.

- `GET /api/dsv41/status.json`: all safe defaults true (port 18441, 32768, parallel1, guard on,
  DSpark/vision off; app_dir `...\apps\strata-dsv41-service`, exe
  `...\build-strata-dsv41\strata-dsv41.exe`, IQ1_S model, python found). HTTP200 `/` includes
  `d41Card` and safe 32K field.
- `POST /api/dsv41/start {"port":52462}` → HTTP200; health 200, service PID44504, engine
  PID59016, 32K/parallel1/guard default; while running `/api/launch` returned the 409 refusal
  payload `DSV41 sidecar is running; stop it before starting ninfer-serve`; `POST
  /api/dsv41/stop` → HTTP200 `stopped:true`, `health_down:true`, 1.13 s; next status running
  false, no `strata-dsv41.exe` remained. Outer guard killed=false, min_free 41892.4 MiB,
  18.6 s. Summary `.temp/release_final/final6_sidecar_smoke/summary_console_smoke.json`.
- Error paths on the packaged console: `--dsv41-disable` status `enabled:false`; POST start →
  HTTP503; normal console `POST start {"app_dir":"C:\\__definitely_missing_dsv41_app__"}` →
  HTTP400 with `service directory is not a DSV41 app checkout`; no process spawned.
- Smoke-generated `console/dsv41-service.log` and Python `__pycache__` were removed from the
  release before final checksums; 70/70 entries verify and there are no unlisted files.

## DSV41 artifacts, dependencies, non-claims

- Standalone sidecar, **not merged into `ninfer-serve`**. Wheel + full runtime app source under
  `apps/strata-dsv41-service` + engine exe + `tools/memory_guard.py`, Task Scheduler
  install/uninstall scripts + README/requirements pyproject + DSV41 docs. Defaults 32K,
  parallel1, DSpark/vision off, guard on, loopback. `--dsv41-disable` removes the capability.
- Dependencies are **not bundled as dependency wheels**: `regex==2026.9.10`, `jinja2==3.1.6`,
  `pillow==13.0.0`; guard `psutil==7.2.2` (plus transitive deps). Install
  `requirements*.txt` in the interpreter or pass `--dsv41-python`; the wheel itself is
  `--no-deps` installable.
- Not code-signed; **not a Windows SCM service** — the installer is a Task Scheduler
  current-user logon launcher, and the HTML console sidecar start/stop is process-scoped.
- Task108 validation is bounded: 80 tests; 24/24 greedy text/token parity, strict 23/24,
  NFKC 24/24; bounded PPL 3.7363/top1 0.6739 over 371 positions; 120-request 91.84 s soak
  p50 0.63/p95 1.451/p99 2.216 s; 32/64/128K HTTP 28.05/47.38/89.74 s; near-1M chat 952,209
  tokens -> `4` in 1184.16 s (exact full 1,048,576 chat not run); real GPU Job kill dead by
  2 s; DSpark 39/51 drafts but slower; Anthropic user image `Red` 3.57 s. Gaps: no SCM/signed
  artifact, no multi-hour soak, DSpark no speed win, exact full-1M chat not tested, Anthropic
  signatures/tool_choice/tool_result images/multi-turn vision unqualified.
- Qwen4: tuned MTP graph is experimental and only opt-in tuned q4native 262k/C4 + `--spec mtp`;
  after vision pool replan decode stays eager until restart. Mode2 is tuned-tuple global by
  task98 design (inert without MTP banks), graph mtp-only by task102. P2 device-only verify
  remains groundwork only; no general/DFlash2 spec graph. final5 canonical numbers are not
  re-claimed for final6.

## Auxiliary observation (not a pass/fail gate)

A fresh final6 `ninfer_bench.exe` canonical clean run (q4native, `-p 4096 -n 128 --kv-dtype fp8
--max-ctx 8192 -r 3 --warmup 1`) gave run1 pp4096 **11033.93 ± 131.91** / tg128
**185.30 ± 0.67**, run2 **11088.78 ± 15.22** / **184.72 ± 0.99** (`.temp/release_final/
final6_bench_run1.log`, `run2.log`, guards). This is lower prefill than final5's 12337.52;
the cause was not attributed in task109 and it was not part of the lead-required gate list.
It is recorded here rather than hidden; do not quote final5's canonical prefill for final6.

## Evidence index

- Gates/logs: `.temp/release_final/final6_variant_gates_fixed.out`, `final6_vision*_fixed.out`,
  `final6_vision*_fixed`/`final6_vision` etc, `final6_guard*.json`, `final6_unit_*`, logs.
- Blocker retention: `.temp/release_final/final6_blocker.md`, `final6_vision*_blocked/`,
  `.temp/task111/`.
- Package build/finalize: `.temp/release_final/final6_package.log`,
  `.temp/release_final/finalize_release6.py`; manifest/SHA in the release directory.
- Sidecar/smoke: `.temp/release_final/final6_sidecar_smoke/`,
  `.temp/release_final/final6_console_error_smoke.json`; dsV41 docs in release `docs/`.
