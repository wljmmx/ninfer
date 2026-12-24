# DSV41 service task-108: real-GPU Job kill, broader quality, soak/p99, long-context SLA, DSpark, Anthropic images and package validation

Date: 2026-12-24 (Asia/Hong_Kong). Owner: `dsv41-service`.
Status: task-108 scope completed; token released; no service/engine process left.
No file under `engines/strata-dsv41/` and no NInfer default/R artifact was
changed.  Service defaults stay `--max-context 32768`, `--parallel 1`,
`--dspark off`, `--vision off`; 1M is operator opt-in.

All GPU runs used `bench_mutex` and the outer multi-resource watchdog
(`context_watch.py`/`tools/memory_guard.py`, thresholds in task-107 report:
start available 16 GiB; host floors 6 GiB available / 8 GiB commit available;
VRAM free 64 MiB in runs; tree RSS 40 GiB; tree commit 65 GiB; poll 250 ms).
No run was killed; every guard log reported `killed=false`.

## Quality / corpus parity (bounded)

- **24-prompt greedy parity** (thinking off, temperature 0, same rendered
  prompt token IDs; service `/v1/chat/completions` vs a fresh direct upstream
  `--serve`): **24/24 exact text, 24/24 exact completion-token counts,
  24/24 finish `stop`**, all HTTP 200.  Reference load 11.37 s.
  Prompts: arithmetic, capitals, science, grammar/list facts, water/gold
  formulas, primes, etc.  **Strict expected-substring accuracy 23/24**;
  **24/24 after Unicode NFKC** — the only strict miss is `H₂O` (U+2082) vs
  ASCII `H2O`, same as task-107.
- **Bounded intrinsic score** via direct engine `--score` on six short
  self-authored English passages (371 scored positions total, BOS + text,
  EOS 1): **PPL 3.7363, top-1 0.6739** (weighted by positions).  Per
  passage: water_cycle 4.4426/0.5846; binary_search 2.5813/0.7188;
  apollo11 3.9043/0.7213; photosynthesis 2.8533/0.7460; tcp_ip
  5.6280/0.4915; grammar_example 3.9009/0.7797.  This is a tiny intrinsic
  regression metric, **not** a corpus benchmark or KLD reference comparison.
  It is not exposed by the HTTP service (direct engine only).
- Guard for the 24-prompt run: min avail 19,412.2 MiB; commit avail
  12,617.1 MiB; VRAM 186 MiB; peak RSS 27,296.7 MiB; peak tree commit
  59,867.8 MiB.  PPL run: min avail 18,638.8; commit avail 12,387.5; VRAM
  238; peak RSS 28,853.4; peak commit 59,970.3.
- Ablations/PPL-vs-reference and larger benchmarks remain out of scope.

## Stability / SLA

### 120-request varied sequential soak (`max_context=32768`, `parallel=1`)

- Cold first chat: 2.01 s.  120 varied short prompts (37–49 prompt tokens,
  `max_tokens=16`), all HTTP 200, wall **91.84 s**.
- Latency: **p50 0.63 s, p95 1.451 s, p99 2.216 s, max 3.97 s, mean 0.765 s**
  (min 0.45 s).  Finish: 119 `length`, 1 `stop`; completion tokens 7–16.
- Guard: min available RAM **15,876.9 MiB**; min commit available
  **12,562.5 MiB**; min VRAM **229 MiB**; peak tree RSS **29,141.1 MiB**;
  peak tree commit **59,959.0 MiB**; no fire.
- This is a 92 s single-process soak, not a multi-hour test; p99 is for this
  short-prompt distribution only.

### Long-context SLA (fresh service per length, full-state prompt)

Each case: fresh state, actual `/v1/completions` token-id prompt ending with
`The capital of France is`, `max_tokens=16`.

| context/config | prompt tokens | HTTP s | prefill ms | prefill tok/s | decode ms | decode tok/s | finish |
|---|---:|---:|---:|---:|---:|---:|---|
| 32768 | 32,700 | 28.05 | 25,160.2 | 1,299.7 | 2,878.9 | 5.21 | length |
| 65536 | 65,468 | 47.38 | 44,886.1 | 1,458.5 | 2,466.4 | 6.08 | length |
| 131072 | 130,992 | 89.74 | 87,039.9 | 1,505.0 | 2,660.3 | 5.64 | length |

All 200; guard min avail 30,174.7 MiB; commit avail 25,538.2 MiB; VRAM
221 MiB; peak RSS 16,957.5 MiB; peak commit 46,742.4 MiB.  These three
single samples are the long-context SLA; no repeated distribution is claimed.

### Near-1M chat path

A near-1M **chat** request through `/v1/chat/completions` with the official
chat template, thinking disabled, temperature 0, max_tokens 32:

- Constructed prompt: **952,209 tokens** (4,284,903 chars of filler plus a
  short question; 0.952M, 91% of the 1,048,576 configured context).  The
  builder targeted 1,047,500, but repeated-filler BPE compression gave
  952,209; the request is therefore **not an exact 1,048,576-token chat**.
  The task-106 exact 1,048,508-token HTTP result used `/v1/completions`, not
  chat.
- Result: HTTP 200, content `4`, finish `stop`, usage prompt 952,209 /
  completion 2, HTTP **1184.16 s**, engine prefill **1,183,018.9 ms /
  804.9 tok/s**, predicted 2 tokens in 537.2 ms.  Guard: min avail
  37,493.0 MiB; commit avail 36,463.4 MiB; VRAM 175 MiB; peak tree commit
  35,454.9 MiB; no fire.
- Exact full-1M chat with the generated prompt length and a longer answer
  remain untested (see residual gaps).

## Real-GPU Job Object hard-kill

Real service (`IQ1_S`, 32K, parallel1): service pid `60560`, engine pid
`50808`.  `taskkill /PID 60560 /F` (no `/T`): engine **alive immediately**,
**dead after 2 s**; no `strata-dsv41.exe` remains.  Guard: min avail 42,274.2
MiB, commit avail 43,081.8, VRAM 203, peak RSS 5,567.8, peak commit
29,409.4.  This closes the fake-engine-only gap from task-107.

## DSpark broader speed/acceptance

Single service arm each, same 64K config, 3 prompts, greedy thinking off
(`max_tokens` 64/64/48):

| arm | total predicted tokens | predicted ms | weighted tok/s | drafts accepted/offered |
|---|---:|---:|---:|---|
| no DSpark | 98 | 8,787.0 | **11.153** | — |
| DSpark | 85 | 8,258.5 | **10.292** | **39/51 = 76.5%** |

Per prompt baseline/DSpark tok/s: animals 9.53/8.99 (drafts 15/17), sky
11.14/10.62 (13/19), primes 12.42/9.63 (11/15).  DSpark accepted 76.5% of
drafts overall but was **slower** than the baseline in this 3-prompt sample;
task-107's single prompt was also slower (88.2% acceptance).  Treat as a
bounded acceptance/speed sample, not a performance win; do not enable DSpark
by default.  Guard: min avail 18,406.7 MiB; commit 12,542.2; VRAM 233; peak
RSS 28,952.7; peak commit 60,099.3.

## Anthropic image blocks (new) + Anthropic gaps

`strata_dsv41_service/anthropic_api.py` now accepts Anthropic **user message
`image` blocks** with `source.type=base64` (`media_type`+`data`) or
`source.type=url` when `--mmproj` is configured.  They are converted to the
same OpenAI `image_url`/DSI1/GENI path, DSI temp files are removed after DONE
and after `/v1/messages/count_tokens`.  Without `--mmproj` the old
`vision_not_supported` 400 remains.  `tool_result` images remain rejected.

- **Real GPU**: `IQ1_S` with mmproj, base64 PNG -> `/v1/messages` HTTP 200
  in 3.57 s, content `[{"type":"text","text":"Red"}]`, stop end_turn, usage
  input 27 / output 2; guard min avail 26,630.3 MiB, commit 20,404.8, VRAM
  211, peak RSS 20,910.7, peak commit 52,106.5.
- CPU test added (`test_anthropic_base64_image_to_geni_and_cleanup`):
  GENI path, response and count_tokens cleanup; **80 app tests OK**.
- Still gaps: Anthropic thinking signatures are empty placeholders (no real
  signature validation); `tool_choice any|tool` unsupported; images inside
  `tool_result`, multi-turn image history and vision-`detail` not qualified;
  Anthropic image URL fetch risks/timeouts use the same vision path as
  OpenAI (not separately GPU-tested).

## Packaging, startup and signing

- Final wheel rebuilt after the Anthropic image code:
  `strata_dsv41_service-0.1.0-py3-none-any.whl`, **77,141 B**, SHA-256
  **`FA5BDDD59842CF1FECBF510DFD061212E65A036BB705B9360BA021C29D3C1470`**,
  in `.temp/task108/` (not committed binary).  Wheel contains the updated
  `anthropic_api.py` and upstream notices; installed `--no-deps` and
  console `--version` returned `strata-dsv41-service 0.1.0`.
- `pyproject.toml` remains version 0.1.0; wheel includes 25 files.
- `tools/install_windows_task.ps1` / `uninstall_windows_task.ps1` added:
  current-user logon **Task Scheduler launcher** (not a Windows SCM
  service) running the service under `memory_guard.py` with guard timeout
  disabled and safe defaults.  Dry-run validated; **real registration,
  state=Ready, then unregistration** of a temporary task name passed.
- **Not done**: true Windows SCM service host; code signing (no code-signing
  certificate and no `signtool.exe` in this environment); publishing an
  index/signed manifest.  Timer trigger is current-user logon only; no
  service auto-start at boot.
- README documents build, sidecar startup and limits.

## Residual gaps after task-108

- **Exact 1,048,576-token chat** not run; 952,209-token chat passed; exact
  1,048,508-token `/v1/completions` from task-106 remains the full-1M result.
- PPL is 371 positions on six custom passages (no corpus/KLD baseline);
  accuracy is 24 prompts; no safety/factual benchmark.
- Soak is 92 s / 120 sequential short requests, not a multi-hour or
  sustained-concurrent soak; no p99 at long context, no multi-tenant fairness.
- Long-context SLA is one sample per 32K/64K/128K, not a distribution.
- DSpark: 3 prompts, one run each, 64K config; no speed win here; no DSpark
  at 1M, no DSpark+vision long-context combination; acceptance distribution
  not measured.
- No SCM service installer or signed artifact; Task Scheduler launcher is
  user-logon only; no certificate available.
- Anthropic gaps listed above; vision multi-turn not qualified; OpenAI and
  Anthropic no Responses API/logprobs/etc.
- Service defaults remain conservative: 32K, parallel 1, DSpark/vision off;
  any 1M, DSpark or vision operation is explicit opt-in with guard.

## Evidence

- `.temp/task105/task108_jobkill/` (summary + guard)
- `.temp/task105/task108_quality/` (24-prompt summary, guard, service/ref logs)
- `.temp/task105/task108_ppl/` (summary, `segments.ids.json`, `score.tsv.seg.json`, engine log, guard)
- `.temp/task105/task108_soak/` (120-request summary, guard)
- `.temp/task105/task108_long_sla/` (three summaries in one JSON, guard)
- `.temp/task105/task108_chat1m/` (summary, service log, guard)
- `.temp/task105/task108_dspark/` (3-prompt summary, guard)
- `.temp/task105/task108_anthropic_image/` (summary, guard)
- `.temp/task108/strata_dsv41_service-0.1.0-py3-none-any.whl` + `wheel_build.log`
- `.temp/task105_tests_task108.log` (80 app tests OK)
- Task-110 console sidecar evidence is in
  [dsv41-task110-console-sidecar.md](dsv41-task110-console-sidecar.md) and
  `.temp/task105/task110_console_smoke/`.

No `strata-dsv41.exe` or service/console process remained after the runs.
