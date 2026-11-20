# NInfer

> Selected checkpoints. Maximum single-GPU inference performance.

**English** · [简体中文](README.zh-CN.md)

NInfer is a from-scratch C++/CUDA inference engine for Qwen3.5 Dense and MoE architectures on a
single NVIDIA GeForce RTX 5090 (Blackwell, `sm_120a`) or RTX 4090 (Ada, `sm_89`); the RTX 2080 Ti
(Turing, `sm_75`) target is wired into the build system, runtime gate, and presets on the
`sm75-2080ti` branch, with the Turing kernel port in progress. It runs text, image, and video
prompts through a local CLI or OpenAI-/Anthropic-compatible HTTP APIs. The runtime is
deliberately specialized: one GPU, one resident model, and one to eight execution lanes fixed at
startup.

Seven official artifacts are available. The quick-start commands use Qwen3.8-27B NVFP4; on
RTX 4090 or RTX 2080 Ti load the groupwise-int artifact instead (`qwen3_8_27b.ninfer`),
because NVFP4 tensor core paths are Blackwell-only.

| Model | Weights | Artifact | Download and model card |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | `qwen3_6_27b.ninfer` | [Qwen3.6-27B](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | `qwen3_6_27b_nvfp4.ninfer` | [Qwen3.6-27B NVFP4](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | `qwen3_8_27b.ninfer` | [Qwen3.8-27B](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) |
| Qwen3.8-27B | `nvfp4` | `qwen3_8_27b_nvfp4.ninfer` | [Qwen3.8-27B NVFP4](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) |
| Qwen3.6-35B-A3B | `groupwise-int` | `qwen3_6_35b_a3b.ninfer` | [Qwen3.6-35B-A3B](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |
| Qwen3.8-Flash-Next | native `q4/q5/q8` | `qwen3_8_flash_next_v5_e2.ninfer` | [Qwen3.8-Flash-Next model card](model-cards/Qwen3.8-Flash-Next-NInfer/README.md) |
| Qwen4-35B-A3B | GGUF `q4_k/q5_k/q6_k/q8_0` | `qwen4_35b_a3b.ninfer` (+ `.part-0001`) | [Qwen4-35B-A3B model card](model-cards/Qwen4-35B-A3B-NInfer/README.md) |

Each v3 `.ninfer` artifact carries model configuration, encoded weights, logical bindings and
frontend resources. Runtime execution uses those facts with the implemented model and Op
capabilities. You can also [convert your own weights](docs/weight-conversion.md), reuse an official
recipe or choose another supported mixture of formats.

The current engine requires v3 artifacts. Existing official v2 downloads can be
[upgraded locally](docs/weight-conversion.md#upgrade-an-existing-v2-artifact) without downloading
the weights again.

## RTX 4090 release — 2026-12-31 (v1.3.0-rtx4090)

The Windows RTX 4090 release folder (`R:\infer-a3b-release-20261224-final7`) is updated in place
for the [v1.3.0-rtx4090 GitHub release](https://github.com/wljmmx/ninfer/releases/tag/v1.3.0-rtx4090)
(`manifest.json` and `SHA256SUMS.txt` are attached; the folder carries the matching binaries,
console and docs). It builds on the v1.1.0-rtx4090 final7 line summarized below.

### What is new

- **Decode / LOOP fixes (v1.3.0).** Sibling LOOP autoload is default-on (`NINFER_LOOP_AUTOLOAD=0`
  or explicit `NINFER_LOOP_ADAPTER` opts out). Auto-discovered adapters start in T=1 bypass and
  default to T=1 (`NINFER_LOOP_DEFAULT_PASSES=1`, capacity T=2), so `/control/loop auto` resolves
  to T=1 and an explicit `t2` switches at runtime. With LOOP loaded on streamed-QSA large C8
  scenes, the KV plan keeps all logical pages device-resident (clearing the graph guard), moves
  the QSA index planes to mapped host memory, and trims the expert cache by 576 MiB
  (`NINFER_LOOP_GRAPH_EC_TRIM_MB` overrides; 0 disables), so T=1 and runtime T=2 capture/replay
  graphs without WDDM pressure. T=1 bypass captures the stock single-pass graph,
  `/control/loop off|t2|off` release/refold/recaptures and replays frozen requests, and
  controller-mode auto refresh is deferred to the worker (no blocking HTTP control wait; explicit
  loop modes win). The eager host-tier QSA path pins only new prefix tails per
  `(layer, table row, window epoch)`.
- **`--kv-capacity auto` captures the graph automatically.** When the default 1024 MiB
  automatic KV sizing headroom prevents the KV anchor from fitting under the WDDM-evictable
  budget (for example 8K serve with a loaded LOOP adapter), the planner retries the same budget
  with 0 MiB headroom and keeps the resident-expert graph-capturable plan. Verified at 8K serve:
  stock auto 165.1 tok/s and autoload LOOP 142.6 / 92.3 / 146.2 tok/s at T1 bypass / T2 / T1
  with the same greedy output, all graph-captured; explicit capacity and non-default headroom
  are unchanged.
- **262K q4native Generation stays on the dynamic host-fetch path.** A candidate that defaulted
  static host-leg seats was measured slower (C1 42.8/1675 vs dynamic 48.9/2013 tok/s; C4/C8
  14.8/8.8) and reverted; the engine capability remains for explicit env/profile. Default clean
  C1 remains `[graph] skipped` / dynamic eager (short bench 44.5-49.2, 262K serve 46-47 tok/s);
  the remaining ~20 ms/token GPU-body gap to the historical ~7.3 ms is documented with next
  experiments in `docs/maintainer/qwen4-262k-recipe-host-leg-graph-2026-12-31.md`.
- **Also included since v1.2.1:** loop T>=2 speculative verification/runtime migration and MTP
  tier-0 vocabulary / adaptive draft window / eager warm tuning (manifest `task198`, `task199`;
  commits `29b0623de..54c1c42bd`).
- **Strata R1/R2 adaptive hot set in the default controller path.** A named
  `NINFER_EXPERT_PROFILE` is now the initial seat seed (`adaptive=true`, phase `profiled`), not a
  frozen placement. At idle round boundaries the controller maintains a decaying per-layer heat
  table and swaps seats by heat density: candidate/victim pairs require a 1.25× hysteresis
  margin and `min_heat=2`, recently promoted seats have a 2-round cooldown, and the per-round
  swap budget is smoothed by active lanes (configured default 192; C2–C3 cap 96, C4–C15 cap 64,
  C16+ cap 32). R2 follows the current dynamic StateImage lane count and the current resident
  seats. `coverage` in `/control/state` and the console is the same-source heat coverage of the
  current seats against the latest heat table (live-like q4native: baseline 63.2% → 100% after
  64 exchanges); it is not an independent online hit rate.
- **Prefill host staging, bounded and opt-in.** `NINFER_PREFILL_HOST_STAGE` copies routed
  host-alias experts into a bounded device scratch arena (default budget 384 MiB;
  `NINFER_PREFILL_HOST_STAGE_BUDGET_MIB`) while keeping a free-VRAM reserve of 978 MiB
  (`NINFER_PREFILL_HOST_STAGE_RESERVE_MIB`; WDDM LOW 850 + 128). When free VRAM is below arena +
  reserve it reports `budget-denied` instead of risking WDDM pressure; the 24 GB live-like host
  here stayed budget-denied (≈892–1,015 MiB free). Verify-width routes are counted for adaptive
  heat sampling so DFlash2 verify passes no longer starve the R2 table.
- **QSA / StateImage elasticity and resilience.** State-driven QSA active-table rows and QSA
  slots/window profiles are default-on for Auto/Performance (Stable off; explicit `=0` opt-out);
  runtime QSA resize, queued state-grow priority, active-safe StateImage shrink/grow and WDDM
  pressure recovery are wired through the idle executor. Recent fixes: stale residency reset on
  single-row tier/LMCache restore and window-only QSA resize, retained contexts dropped on
  geometry change, StateImage capture slots opened before recovery recapture, and the QSA-profile
  expert-cache headroom floor at 1400.
- **Console model page.** Chinese-first hierarchy with folded raw diagnostics: one top
  `Concurrency` window; a merged “运行资源与缓存” card (expert pool / KV / QSA); separate staging
  budget and usage rows; compact KPI row for hot-set coverage/swaps/lanes/round; live hot-set
  status; and Chinese translations for dynamic prefetch/ring decisions and release reasons.
- **Dynamic prefetch region: P0 soak → closed by measurement (P2).** On live-like
  Qwen4-35B-A3B q4native (262k context, C8, DFlash2 k12, mixed short/medium/long/xlong concurrent
  bursts) the P0 soak sent 288 default-arm requests, 224 forced no-swap requests and 45
  hysteresis requests; all HTTP 200, zero request errors, `cached_tokens=0`. In the default arms
  every R2 round was a swap, coverage moved 0.676→0.96 and the region stayed 0. In the forced
  no-swap arm the controller carved `0 → 31 → 0 → 1` slots/bank: the first 31-slot carve took
  23% of the 134-slot pool at cold 24.4%, the measured hit rate peaked at **0.70%** over 12.86M
  routed samples, coverage fell **0.7794 → 0.6954**, the matched region=31 cycle was slightly
  slower (26.27→26.88 s), and the release replan produced 34
  `[pivot] refused: installed partition lost` lines with eager fallback. Automatic trials
  (construction-time auto carve and the idle-round enable/resize controller) are therefore
  **off by default**: explicit `NINFER_PREFETCH_SLOTS=N` remains the supported carve and
  `NINFER_PREFETCH_DYNAMIC=1` is the experiment opt-in. The 5% cold-share threshold was not
  lowered, P1 was not pursued, and the low-hit release + backoff close remains unverified in the
  opt-in path. Evidence: [P0 soak report](docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md)
  and [console README](tools/console/README.md).
- **Prediction rings and grouped paths stay opt-in.** The 35B expert ring now uses its H2048
  routed geometry and A/B outputs match, but performance is not qualified; grouped-H2048 is not
  default (live q4native runs native `q4_q5_h2048_i512_e256_k8`; forced precision GGML grouped
  was 2.5–15.4% slower on short/medium); ring2 has no geometry on q4native and collapsed under
  VRAM pressure on precision; device-admit ring has no measured live win. The V8–V13 wiring
  audit records that the three-tier host path is active while SLRU and the S/D/C/P warm stripes
  are fused-only and inactive on live 35B.

### Validation and limits

- Clean-environment 24-id and PPL gates pass for q4native base (7 arms), precision and e2 after
  P2: base 24-id
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  and PPL `0.161607/1.175399`; precision PPL `0.163670/1.177825`; e2 PPL `0.161579/1.175366`.
  Console state/loop/env tests pass.
- Startup checks: default `[ctl] prefetch: region=0 … decision=auto-off
  reason="automatic prefetch trials disabled after P0 soak …"`; explicit
  `NINFER_PREFETCH_SLOTS=8` → `region=8 … decision=env-override`. Release manifest/task192 and
  113-item `SHA256SUMS.txt` are attached to the GitHub release; live restore smoke returned
  HTTP 200 and `/health` ok.
- **v1.2.1 fix:** four-stream/loop models no longer feed the `4*hidden` state-image
  continuation frame to `sample_from_hidden` as if it were the `hidden`-wide head sample. An
  exact-frontier prefix hit on such a frame (for example a repeated `max_tokens=1` prompt) could
  fail with `sample_from_hidden requires BF16 [hidden,1]` and leave the worker unavailable. The
  exact-frontier source is declined for four-stream frames so admission falls back to the next
  candidate or an ordinary prefill; single-stream zero-suffix reuse is unchanged.
- Honest residuals: the explicit `NINFER_PREFETCH_DYNAMIC=1` release replan can still refuse a
  pivot; under the soak's heavy swap cadence WDDM logged `decode graph recapture failed: bad
  allocation` (pre-existing, region was 0); the soak used fixed multi-turn fixtures and its
  sequential arms cannot resolve a 2% regression; SLRU, S/D warm zones, ring2, expert ring and
  grouped-H2048 remain opt-in or inactive on live 35B.

### Base release — v1.1.0-rtx4090 (2026-12-25, final7)

The Windows RTX 4090 line had been updated in place from source commit `a8624ce79`. These are
**controller/engine-owned base capabilities**: there is no environment-variable feature recipe,
and no model-specific opt-in list. Historical environment names remain only as explicit `=0`
experiment opt-outs.

- **Controller-owned memory.** The expert pool reports its real construction VMM ceiling to the
  parameter bus and takes WDDM pressure as an input: Auto/Performance grow on measured miss cost,
  Stable never grows, and pressure blocks or cancels growth. Static-host-seat shrink/grow/replan is
  the default for every model with that geometry, with lease-safe idle windows and deferred retry.
  A measured prefill host-alias excess can park a QSA stream-slot reduction, read the actually
  freed slot bytes, and only then allow the existing +512 MiB pool step.
- **Runtime QSA resize.** The QSA host-tier window and stream-slot count are no longer only
  construction-time allocations: a mapped pinned window can be rebuilt and the device state set
  swapped through the idle executor. A forced-pressure run moved 49,152→32,768 slots and
  window 131,072→65,536, freeing about 348 MiB, with baseline token hashes and acceptance
  unchanged. `qsa_host_tier_policy(mode)` owns the bounded window cap (Auto/Stable 131,072,
  large geometry 32,768; Performance 131,072), not a console constant.
- **Generic graph capabilities.** DFlash2 Finish (batch-1 capture), its six placement/doorbell/pool
  services, pool-node fusion and the merged MTP Round graph are engine defaults for every supported
  backend. The pool-admission kernel now evicts the lowest non-routed expert id to match eager
  placement; host-route fallback returned to the eager range (9,329→8,832) and C1 prefill gained
  2.9%. With no graph environment variables on q4native natural serving: C1 wall 1.938 vs eager
  2.111 s (−8.2%), C4 7.081 vs 7.796 s (−9.2%), token hashes/acceptance identical.
- **Validation and limits.** Clean-environment 24-id and PPL gates pass for q4native, precision and
  e2 (all rc0); build and unit gates pass. Full evidence of the base line:
  [task133 release report](docs/maintainer/task133-controller-base-capabilities-release.md) and
  [release notes](docs/maintainer/qwen4-a3b-release-notes.md).

## Recent changes (2026-12-26 → 2026-12-28)

The `v1.2.1-rtx4090` line adds, on top of `v1.1.0-rtx4090`:

- **Controller/hot-set:** Strata R1/R2 heat table and idle-boundary heat-density swaps; named
  profiles become initial seeds; R2 uses the current StateImage lanes and resident coverage;
  verify rows sampled for DFlash2 widths.
- **Prefill/memory:** routed host-alias staging into bounded device scratch (opt-in; 384 MiB
  arena default, 978 MiB free-VRAM reserve), route-union overflow device-seat loan, WDDM
  StateImage capture-slot handling, QSA stale-residency fixes.
- **QSA/state:** state-driven QSA active rows and slots/window defaults (Auto/Performance;
  Stable off; `=0` opt-out), runtime QSA/pool/state resize through the idle executor, queued
  state-growth priority, active-safe StateImage shrink/grow and WDDM recovery.
- **Console:** Chinese-first model page, single Concurrency window, merged resource/cache card,
  staging budget/usage split, compact KPI row, live hot-set status, folded diagnostics and
  localized dynamic reasons.
- **Prediction/rings:** dynamic prefetch region runtime resize (now default-off after P0),
  corrected 35B expert-ring H2048 geometry, grouped-H2048 and ring2 re-test findings, V8–V13
  wiring audit; explicit environment overrides remain opt-in.
- **Release artifacts:** `manifest.json` (`task192`), `SHA256SUMS.txt` and the updated console
  docs are in the local release folder and attached to the
  [v1.2.1-rtx4090 release](https://github.com/wljmmx/ninfer/releases/tag/v1.2.1-rtx4090).


## Quick start

NInfer runs on two single-GPU targets, with a third in progress on the `sm75-2080ti`
branch:

- **RTX 5090 (Blackwell, `sm_120a`)** — 64-bit Linux (validated) and the full format matrix,
  including NVFP4 weights and NVFP4 KV.
- **RTX 4090 (Ada, `sm_89`)** — 64-bit Linux or Windows with MSVC 2022 or newer. Every
  groupwise-int path runs natively, plus FP8 weights through the plain FP8 tensor core MMA and
  the full groupwise KV set: BF16 / INT8 / FP8 / K8V4 plus the rank-compressed family
  (rk8v4, rk4v4, rk4v4-e8, rk2v4-e8, rk4v2-e8). The measured per-layout table is in
  docs/zh-CN/kv-cache-and-eviction.md. NVFP4 weights and NVFP4 KV require Blackwell tensor
  cores and are rejected with an explicit error; load a groupwise-int artifact on RTX 4090.
- **RTX 2080 Ti (Turing, `sm_75`)** — in progress on the `sm75-2080ti` branch: the
  `rtx2080ti` build target, the `win-2080ti-release` preset, and the runtime capability
  gate are landed, but the Turing tensor-core kernel port is not complete (Turing has no
  BF16/FP8 tensor cores or `cp.async`). Selecting the target fails configure with an
  explicit guard until the port lands; the gap analysis and work items are in
  [docs/maintainer/sm75-port-plan.md](docs/maintainer/sm75-port-plan.md). When complete it
  will run the same paths as the RTX 4090 target, with the groupwise-int artifact as the
  primary 2080 Ti artifact (22 GB card).

The shipped targets need a CUDA toolkit of 12.8 or newer that supports the selected
architecture, CMake 3.28 or newer, a C++20 host compiler, Ninja, FFmpeg development
libraries (`libavformat`, `libavcodec`, `libavutil`, and `libswscale`), and `libcurl >= 7.85`.
CUDA 13.1 is the validated development toolkit for `sm_120a`; CUDA 13.x is validated for
`sm_89`. The build accepts `CMAKE_CUDA_ARCHITECTURES=89` or `120a` (default `89`); the
`rtx2080ti` preset additionally selects `75` while the port is in progress.

Build the product binaries:

```bash
git clone https://github.com/wljmmx/ninfer.git
cd ninfer

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

On Linux the FFmpeg and libcurl development packages resolve through `pkg-config`. On Windows
the recommended path is [vcpkg](https://vcpkg.io) in manifest mode with the `x64-windows`
triplet; `vcpkg.json` pins the dependency set:

```powershell
cmake -S . -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake `
  -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-win -j
```

Alternatively provide an external FFmpeg build explicitly (any shared FFmpeg with headers and
import libraries works):

```powershell
cmake ... -DFFMPEG_INCLUDE_DIRS=<ffmpeg>/include `
          -DFFMPEG_LIBRARY_DIRS=<ffmpeg>/lib `
          -DFFMPEG_LIBRARIES="avformat;avcodec;avutil;swscale"
```

Tests and benchmarks are excluded from the default build. `cmake --preset release` configures
the same product build; `cmake --preset dev` also enables tests and benchmarks and finds a
Python 3 interpreter. The `win-release` / `win-dev` presets select the RTX 4090 MSVC layout,
`win-2080ti-release` the RTX 2080 Ti layout, and `win-5090-release` the RTX 5090 layout.
The presets use `build/` (or `build-win/`, `build-win-2080ti/`, `build-win-5090/`) and
explicitly reset the build options.
Machine-specific compiler and Python paths belong in the ignored `CMakeUserPresets.json`.
See [build organization and configuration](docs/maintainer/build-system.md) for details.

There is no install target; run NInfer from its source build tree. The Windows RTX 4090 release
folder (`R:\infer-a3b-release-20261224-final7`) is the packaged runtime; GitHub releases attach
`manifest.json` and `SHA256SUMS.txt` for verification.
Python tools run independently of CMake; the standalone HBM probe has its own
[build command](tools/README.md#standalone-hbm-probe).

Download the artifact used by this example with the Hugging Face CLI:

```bash
hf download neroued/Qwen3.8-27B-nvfp4-NInfer \
  qwen3_8_27b_nvfp4.ninfer \
  --local-dir models
```

Start a long-running text/agent server with two execution lanes and prefix caching:

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --device-state-slots 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

Each request has a 240,000-token logical ceiling. A shared 240,000-token Device KV pool serves
resident requests and retained prefixes. Requests acquire KV pages as execution advances; under
pressure, the scheduler can pause a request and resume it later. The profile provides two extra
Device StateImages and the default shared pinned Host budget: 8 GiB plus eight model StateImages,
used for retained state, KV and pause snapshots.

Send an OpenAI-style request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "max_tokens": 64
  }'
```

Run a one-shot CLI request with a 32,768-token allocation:

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Explain prefill and decode, then give a concise conclusion." \
  --max-context 32768 \
  --max-new 8192 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Answer content is written to stdout. Human-readable startup/runtime diagnostics and the CLI-owned
reasoning, timing, throughput, memory, and speculative-decoding report are written to stderr;
reasoning and the result report remain unprefixed product output. On a terminal, weight
materialization uses one transient progress line followed by a compact Engine-ready summary.
Redirected stderr receives persistent readable progress without terminal control sequences. Use
`--log-level debug` for complete startup detail. Option and local input errors remain direct command
diagnostics. Use `--messages FILE` and `--vision` for structured image/video input; see the
[CLI guide](docs/cli.md) and [committed examples](examples/cli/).

## Resource-aware long-context reuse

A reusable checkpoint combines KV with the complete continuation state at an exact token frontier.
The engine retains completed conversation endpoints and stable input boundaries for multi-turn and
agent reuse. Inactive checkpoints share Device and pinned Host capacity; pressure reclaims retained
resources before pausing resident requests. Paused requests resume from a snapshot or rebuild their
state by replaying already committed tokens.

See [Resource scheduling and context cache](docs/maintainer/resource-scheduling-and-context-cache.md)
for the algorithm and [Serve TTFT benchmark](tools/bench/ttft/) for public-HTTP coverage of hot
reuse, Host resume, eviction, shared prefixes, scheduling boundaries, and multimodal load.

## Performance

Published measurements use an RTX 5090. The [performance index](docs/performance.md) links to
per-model run records and the [measurement rules](docs/performance/methodology.md). The tables
below are excerpts from those detailed results. Qwen3.8 uses FP8 E4M3 row-256 KV;
Qwen3.6 uses INT8 group-64 KV.

### Concurrent MTP3 decode

Saturated decode used CUDA Graphs, MTP3, and one 8,192-token generation per active
request. Throughput uses aggregate committed decode tokens from complete intervals whose actual
decode batch equaled the configured concurrency. Acceptance covers the complete request wave;
these rates are steady decode (tok/s).

| Model profile | C=1 tok/s / accept | C=2 tok/s / accept | C=4 tok/s / accept | C=8 tok/s / accept |
|---|---:|---:|---:|---:|
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `groupwise-int` | 185.8 / 68.2% | 247.0 / 69.0% | 309.5 / 68.4% | 535.0 / 68.3% |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `nvfp4` | 202.4 / 69.3% | 399.7 / 71.4% | 699.7 / 69.3% | 1,146.9 / 68.6% |
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#decode-saturation) `groupwise-int` | 642.5 / 68.6% | 907.2 / 66.3% | 1,213.5 / 69.6% | 1,380.7 / 68.0% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `groupwise-int` | 136.5 / 44.4% | 253.3 / 45.2% | 398.1 / 46.1% | 582.4 / 46.4% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `nvfp4` | 147.7 / 46.2% | 291.0 / 48.7% | 522.2 / 45.8% | 922.4 / 46.1% |

### Single-request serving

The serial serving corpus used CUDA Graphs, a 1,024-token prefill chunk, and five
fixed seeds after warm-up. The table keeps one short-prefill, one extreme-prefill, and one
structured-output MTP3 point for each published profile; the full context and scenario matrices are
linked from each model below.

| Model profile | 7,680-token prefill | 260,096-token prefill | Structured MTP3 decode |
|---|---:|---:|---:|
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#single-request-speculative-decode) `groupwise-int` | 17,705.4 tok/s | 5,247.0 tok/s | 779.6 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `groupwise-int` | 3,218.1 tok/s | 1,614.8 tok/s | 193.0 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `nvfp4` | 11,191.5 tok/s | 2,510.6 tok/s | 252.2 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `groupwise-int` | 3,331.9 tok/s | 2,139.4 tok/s | 214.7 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `nvfp4` | 12,819.1 tok/s | 4,016.4 tok/s | 231.7 tok/s |

### RTX 4090 (sm_89) baseline

Measured with the shipped release binaries (`R:\infer-a3b-release-20261224-final7\infer_bench.exe`) and the `R:\model`
artifacts on a single 24 GB RTX 4090, Windows 11, desktop sharing the card. Qwen3.8-27B runs
MTP7/MTP4; Qwen3.6-35B-A3B runs its DFlash draft model. The MoE rows pin the expert pool at
19,456 MiB (full residency): the auto-curved pool leaves experts on the CPU, and the measured
per-repetition spread reaches 3.3× there. The pin is not reachable for the DFlash rows — DFlash
reserves 431 MiB of KV against 177 MiB without it, so the same pin resolves to 18,685 MiB and 423
of 10,240 experts stay on the host tier; the paragraph under the table separates that effect from
the draft's own cost. The 35B column also carries no-speculation 8,192-token points so prefill and
decode can be compared with and without the draft pass.

| `ninfer_bench` case | Qwen3.8-27B | Qwen3.6-35B-A3B |
|---|---:|---:|
| `pp512` (INT8 KV, chunk 1024) | 2,531 tok/s prefill | 8,671 tok/s prefill |
| `pp2048` | 3,233 tok/s prefill | 11,499 tok/s prefill |
| `pp4096` | 3,215 tok/s prefill | 11,434 tok/s prefill |
| `pp32768+tg128` (spec 7, rk4v4-e8) | 2,643 / 232.1 tok/s (acc 100%, len 8.00) | not measured ¹ |
| `pp2048+tg128` (spec 7, INT8 KV) | 3,309 / 223.8 (acc 88.0%, len 7.11) | 2,225 / 522.8 (acc 88.0%, len 7.11) |
| `pp2048+tg128` (MTP7, INT8 KV) | 3,309 / 223.8 | 5,315 / 471.1 (acc 88.0%) |
| `pp2048+tg128` (spec 7, rk4v4-e8) | 3,112 / 188.5 (acc 82.6%, len 6.74) | 2,270 / 546.6 (acc 88.0%, len 7.11) |
| `pp8192+tg128` (no spec, INT8 KV) | — | 12,377 / 236.1 |
| `pp8192+tg128` (no spec, rk4v4-e8) | — | 12,141 / 234.6 |
| `pp32768+tg128` (no spec, rk4v4-e8) | — | 724.5 / 45.4 |
| `tg128` (spec 4, rk4v4-e8) | 65.1 decode (acc 23.0%, len 1.91) | 234.6 decode (acc 18.0%, len 1.72) |
| `tg128` (no spec, INT8 KV) | 45.7 decode | 248.7 decode |

¹ The 27B row is the long-context reference; the 35B 32k point is measured without speculation
(724.5 / 45.4), and its DFlash variant is deliberately unpublished because the draft pushes the
pool off full residency and the same command ranged 40–2,910 tok/s.

Two properties of the 35B column are worth stating plainly. **DFlash's own prefill pass is cheap, and
the 4.6× against the no-spec row is residency, not the draft.** The draft append — feature
projection, six context K/V projections, key RMSNorm, RoPE and the draft KV append — measures
1.14 ms and 0.99 ms per 1,024-token chunk against a target chunk of 88–94 ms, i.e. 1.2–1.4%; the
target-side feature copies add 0.2–0.4 ms. What costs the 4.6× is that DFlash reserves 528 MiB of
draft weights and 254 MiB of draft KV, and on a 24 GB card those 782 MiB are more than the 151 MiB
the no-spec plan had left above the 19,200 MiB all-resident expert set: 423 of 10,240 experts fall
to the host tier and every layer that routes to one takes the split path for that chunk. Measured
at the *same* pool (18,406 MiB, 423 unslotted), no speculation gives 1,731.6 tok/s and DFlash gives
1,849.0 — the draft is inside the noise, and the 2,225 tok/s row in the table is that same pool
regime. DFlash still pays back at decode (522–547 tok/s at 88% acceptance versus 236–249 without
speculation), and it is the decode side that justifies it. And MoE prefill scales with residency:
the same binary with the auto-curved pool measured 374–632 tok/s at 2k/4k because part of every
layer ran on the CPU half.

**MTP was measured on the 35B too, and the first answer was that it lost — to a slot-width bug, not
to its draft.** The MTP head adds a 41st expert bank whose expert is 3.25 MiB against 1.875 MiB for
the 40 main banks, and the pool used to charge every slot the widest bank's width: 33.2 GiB asked
against 18.8 GiB granted, 5,740 of 10,496 experts resident, 76 prefill / 64 decode tok/s. The pool
now prices each bank its own stride when the widths genuinely disagree (a quarter wider; the 40-bank
artifacts keep the flat layout, so their recorded perplexity bytes do not move), and the Device paths
that turn a slot id into an address take the bank's stride and bias instead of one global multiply.
Residency goes to 10,344 of 10,496 and the same command measures **5,315 prefill / 471 decode** at
88% acceptance — 70× prefill over the old layout, still behind DFlash's 522 decode because the draft
pays a smaller residency bill.

Full records, command lines, per-layout precision tables and the context-ceiling procedure:
[Qwen3.8-27B baseline](docs/performance/rtx-4090-sm89-baseline.md) ·
[Qwen3.6-35B-A3B baseline](docs/performance/rtx-4090-sm89-baseline-35b-a3b.md).

Decode is weight-bandwidth bound, so a KV layout moves it by under 7%; the layout choice is
really a capacity-versus-accuracy trade. Per-layout PPL, bytes per token and both ceiling
procedures live in the two baseline pages above.

## Evaluation

Capability scores were measured through NInfer's OpenAI-compatible serving route with thinking
enabled, MTP3, and EvalScope 1.9.0 (0-shot, rule scoring, one sample per problem):

| Model profile | AIME 2025 | AIME 2026 | GPQA-Diamond | ERQA | RealWorldQA |
|---|---:|---:|---:|---:|---:|
| [Qwen3.6-27B groupwise-int](model-cards/Qwen3.6-27B-NInfer/README.md) | 86.67% | 93.33% | 86.87% | — | — |
| [Qwen3.6-27B NVFP4](model-cards/Qwen3.6-27B-nvfp4-NInfer/README.md) | 93.33% | 93.33% | 84.34% | — | — |
| [Qwen3.6-35B-A3B groupwise-int](model-cards/Qwen3.6-35B-A3B-NInfer/README.md) | 90.00% | 90.00% | 85.35% | — | — |
| [Qwen3.8-27B groupwise-int](model-cards/Qwen3.8-27B-NInfer/README.md) | 96.67% | 96.67% | 87.37% | 66.25% | 82.22% |
| [Qwen3.8-27B NVFP4](model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) | 96.67% | 96.67% | 90.40% | 66.25% | 83.53% |

The Qwen3.6 rows used temperature 0.6 and presence penalty 1.0; the Qwen3.8 rows used temperature
1.0 and presence penalty 0.0. Multimodal evaluation used `--vision` and an 81,920-token context
limit. Text evaluation used 262,144 tokens except Qwen3.8-27B NVFP4, which used 252,928 tokens to
fit the RTX 5090 after weights. Each score is one sample per problem; model cards contain the
correct/total counts and evaluation notes.

## Startup notes

GPU residency is fixed at process startup. `--spec` selects speculative decoding residency, and
`--vision` independently selects Vision residency. Qwen3.6-35B-A3B DFlash can be combined with
Vision; it accelerates generated-text decode after multimodal prefill, not Vision encode itself.

## Docker

Build the runtime image on a host with the NVIDIA Container Toolkit:

```bash
docker build --tag ninfer:local .
```

Mount the downloaded model and run the same example server profile:

```bash
docker run --rm \
  --gpus '"device=0"' \
  --publish 8080:8080 \
  --volume "$PWD/models:/models:ro" \
  ninfer:local \
  ninfer-serve /models/qwen3_8_27b_nvfp4.ninfer \
  --host 0.0.0.0 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --device-state-slots 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

## Capabilities and limits

The official artifacts provide the following capabilities, with optional components enabled at startup:

- text generation with thinking and non-thinking prompt modes;
- image, multi-image, video, and mixed multimodal messages;
- chunked prefill, exact-batch CUDA Graph decode, and startup-bounded batched decode;
- MTP speculative decoding with draft windows from one to five;
- BF16, INT8, FP8, NVFP4, and K8V4 KV storage;
- offline causal-perplexity scoring;
- private and shared exact-prefix reuse with Device/Host State and KV retention;
- model-aware sampling defaults and explicit sampler overrides;
- OpenAI Responses Core, OpenAI Chat Completions, and Anthropic Messages, including streaming,
  tools, local response state, token counting, and usage accounting.

The 35B-A3B target additionally supports DFlash with draft windows from one to fifteen for Text and
image/video Vision prompts. Qwen3.8-27B artifacts with the DFlash2 companion weights support
`--spec dflash2 --draft-tokens 7` for the same Text/Vision Engine path, with draft counts 1..15
and either full or optimized proposal heads. Qwen4-35B-A3B q4native artifacts embed DFlash2 and
MTP in one logical artifact (two part files); `--spec dflash2 --draft-tokens 7` is recommended
(1..15 accepted; live-like RTX 4090 serving ran with 12 draft tokens), and the same
controller/hot-set/R2 path applies.

The product boundary remains intentionally small:

- one RTX 5090 or RTX 4090 and one resident model per Engine;
- one to eight resident execution lanes with bounded FIFO ingress;
- resource-pressure preemption with snapshot or token-replay recovery;
- no priority/QoS, weight offload, multi-GPU, or distributed serving;
- one shared startup-fixed KV pool across active requests and retained prefixes;
- model architectures and format/shape combinations use explicitly implemented native paths;
- parsed tool calls are returned to the client; NInfer does not execute tools;
- the in-tree C++ headers are not distributed as an installed SDK.

`--max-context` is each sequence's logical limit. `--kv-capacity` sizes the shared Main Text KV pool
used by active requests and retained prefixes; `auto` resolves the largest legal capacity at
startup from the memory remaining after weights while keeping 1 GiB of sizing headroom. Explicit
capacities remain fixed for the process lifetime.

## Documentation

- [Documentation index](docs/README.md)
- [CLI](docs/cli.md)
- [HTTP serving](docs/serving.md)
- [Performance](docs/performance.md)
- [RTX 4090 baseline — Qwen3.8-27B](docs/performance/rtx-4090-sm89-baseline.md)
- [RTX 4090 baseline — Qwen3.6-35B-A3B](docs/performance/rtx-4090-sm89-baseline-35b-a3b.md)
- [Perplexity evaluation](docs/perplexity.md)
- [Weight conversion and custom recipes](docs/weight-conversion.md)
- [Resource scheduling and context cache](docs/maintainer/resource-scheduling-and-context-cache.md)
- [Console and control workspace](tools/console/README.md)
- [P0 dynamic-prefetch soak report](docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md)
- [v1.2.1-rtx4090 release](https://github.com/wljmmx/ninfer/releases/tag/v1.2.1-rtx4090)
- [Serve TTFT benchmark](tools/bench/ttft/)
- [CLI examples](examples/cli/)
- [中文说明：KV 缓存与显存](docs/zh-CN/kv-cache-and-eviction.md)
- [中文说明：RTX 4090 发布说明](docs/zh-CN/release-notes-v1.0.0-rtx4090.md)
- [Contributing](CONTRIBUTING.md)

Run the relevant `--help` for the exact current option contract.

## Support

NInfer is a personal project that I develop out of interest. If you find it useful and would like
to support its continued development, you can [support the project on Ko-fi](https://ko-fi.com/neroued).

Support is entirely voluntary. It is not a purchase or investment and does not come with financial
returns, promised services or features, or a role in project decisions. The project's direction,
priorities, technical choices, and release schedule remain independently determined by the
maintainer.

## License

NInfer is licensed under the [Apache License 2.0](LICENSE).

The published artifacts are derived from
[Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B),
[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), and
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B),
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The Qwen3.6-27B NVFP4 artifact
also uses the fixed packed weights from
[rdtand/Qwen3.6-27B-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm](https://huggingface.co/rdtand/Qwen3.6-27B-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm).
The Qwen3.8-27B NVFP4 artifact also uses the fixed mixed FP8/NVFP4 weights from
[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4). The
Qwen4-35B-A3B artifact is converted from Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF conversion and
the RadixArk DFlash2 draft pack (`RadixArk/Qwen4-35B-A3B-Dflash2`). These source
repositories are distributed under Apache-2.0. Vendored dependencies retain their own license files
under `third_party/`.
