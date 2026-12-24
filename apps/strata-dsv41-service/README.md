# Strata DSV41 standalone HTTP service

A standalone, OpenAI-compatible HTTP service for the vendored official
`strata-dsv41` engine.  It keeps the engine as an unmodified subprocess at its
documented stdin/stdout boundary and puts the production wrapper **outside**
`engines/strata-dsv41`:

- tokenizer: the official `strata_tokenizer.py` + `gguf_reader.py` copied
  byte-for-byte under `strata_dsv41_service/_upstream/` (MIT, see its
  `PROVENANCE.md`), loaded from the GGUF's `tokenizer.ggml.*` metadata;
- chat template: the model's GGUF `tokenizer.chat_template` (not a hard-coded
  fixture), rendered with Jinja2 using the same settings as Strata's server;
- process supervisor: spawn, READY wait, crash detection, bounded backoff
  restarts, `--parallel N` permits, rid routing, `STOP` on client disconnect,
  `QUIT` on graceful shutdown, and a Windows kill-on-close Job Object so a
  hard service death does not orphan the engine;
- HTTP surface: `/health`, `/metrics`, `/v1/models`, `/v1/models/{id}`,
  `/v1/completions`, `/v1/chat/completions`, Anthropic `/v1/messages` +
  `/v1/messages/count_tokens`, with JSON and SSE streaming, tool calling
  (DSML), thinking/reasoning split and stop strings.

**Status: phase 0/1/2 implementation and GPU smoke gates passed (2026-12-24).**
Validated over HTTP: IQ1_S/IQ2_XXS OpenAI chat/stream/tools, completions,
parallel 2/4, disconnect/restart/graceful shutdown, Anthropic
`/v1/messages` (+tools/thinking/stream/count_tokens), OpenAI vision
`image_url`, DSpark+vision joint, IQ2_XXS+DSpark, 8-client load on parallel 2,
a 29,999-token prompt, 1M-context configuration startup + short chat, and a
2-prompt greedy parity check against direct upstream `--serve`.  Task-106 then
measured the memory-safe context ladder through an **actual 1,048,508-token
HTTP prompt** at `--max-context 1048576` (16.2 min prefill, guard never fired);
see [the context/memory report](../../docs/maintainer/dsv41-context-and-memory-guard.md).
Task-107 quality/parity, SLA, in-flight crash, DSpark, packaging and
reliability evidence is in
[dsv41-task107-production-validation.md](../../docs/maintainer/dsv41-task107-production-validation.md).
Task-108 real-GPU Job kill, 24-prompt parity, bounded PPL, 120-request soak,
long-context SLA, DSpark, Anthropic images, near-1M chat and package evidence:
[dsv41-task108-production-validation.md](../../docs/maintainer/dsv41-task108-production-validation.md).
The optional console sidecar is documented in
[dsv41-task110-console-sidecar.md](../../docs/maintainer/dsv41-task110-console-sidecar.md).
**This is not full production readiness**: quality/parity is limited, no
1M-token prompt was run as a chat/quality evaluation, and packaging/SLA/soak
stress testing remains.  See
[phase-2 evidence](../../docs/maintainer/dsv41-phase2-service-validation.md),
[phase-1 evidence](../../docs/maintainer/dsv41-phase1-service-validation.md)
and [the plan](../../docs/maintainer/dsv41-production-service-plan.md).  The
service is separate from `ninfer-serve`; it does not change any NInfer default,
artifact, or Qwen route.

## Install / preflight

Python 3.10+; the stdlib HTTP server and tests need only stdlib.  The real
tokenizer/template need `regex` and `jinja2`:

```powershell
cd apps\strata-dsv41-service
python -m pip install -r requirements.txt

# CPU-only preflight: validates paths, loads the real tokenizer and template.
python -m strata_dsv41_service `
  --model R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf `
  --engram R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf `
  --exe H:\repo-current\build-strata-dsv41\strata-dsv41.exe `
  --check
```

`--check` reads only the small shard-1 GGUF metadata and never starts CUDA.
The engine executable defaults to `<repo>/build-strata-dsv41/strata-dsv41.exe`
(or `STRATA_DSV41_EXE`).  Build it with `tools/build-strata-dsv41.ps1` if it
does not exist.  If CUDA DLLs are not already on `PATH`, either start the
service from a shell where they are, or pass `--cuda-bin <CUDA>\bin`.

## Run

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;$env:PATH"

python -m strata_dsv41_service `
  --model R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf `
  --engram R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf `
  --exe H:\repo-current\build-strata-dsv41\strata-dsv41.exe `
  --max-context 32768 --parallel 1 --host 127.0.0.1 --port 8080
```

The HTTP listener starts immediately; `/health` is `503` while the model loads
(possibly minutes for IQ1_S/IQ2_XXS on a 24 GiB/64 GiB host because most
experts are streamed from disk).  Poll `/health` until `200` before sending
generation requests.  For IQ2_XXS use its own shard-1 GGUF and Engram path
(see `--check` with the IQ2_XXS set).  `--model` may be a directory; the
wrapper discovers the `*-00001-of-*.gguf` shard for the tokenizer.

DSpark and vision are explicit opt-ins in this wrapper:

```powershell
# DSpark (validated path in task99): pass the DSpark MXFP4 GGUF
--dspark R:\model\deepseek-v41-flash-1214\IQ1_S\dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
# or let the engine auto-discover its sidecar: --dspark auto
# Vision: OpenAI image_url or Anthropic user image blocks (base64/url) -> DSI1/GENI.
--mmproj R:\model\deepseek-v41-flash-1214\IQ1_S\mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
--vision-mode gpu --vision-resident
```

Default `--dspark off --vision off` is deliberate: DSpark, vision, DSpark+vision
and IQ2_XXS+DSpark have now passed smoke/load gates, but none is promoted to a
default.  Vision HTTP images need Pillow (listed in requirements.txt).
`--extra-engine-arg=...` appends advanced engine flags (for example
`--extra-engine-arg=--ssd-cache=16`); repeat the option for multiple tokens.

## Context limit and host memory guard

The model advertises 1,048,576 tokens and the service accepts that
`--max-context`; task-106 verified an actual 1,048,508-token `/v1/completions`
prompt plus 4 completion tokens at the 1M setting with no guard trigger.  The
prefill took **~16.2 minutes**; 512K took ~5.2 min, 256K ~3.0 min, 128K ~1.1 min,
64K ~35 s, and 32K ~20.6 s on this host.  Host RAM headroom stayed large
(lowest available physical ~35 GB; lowest commit available ~32.8 GB), but VRAM
headroom is tight at all lengths (169–328 MiB free), so do not co-run other GPU
workloads.  **The default stays `--max-context 32768`**, `--parallel 1`; use
larger contexts only for jobs that can wait.  Verified concurrency: 8
concurrent near-32K prompts at `--parallel 8` (48.7 GiB tree commit; host
headroom remained 27.6 GiB available / 23.9 GiB commit available).  The highest
tested is 8; 4 is the conservative recommended operating point and default
remains 1.  Task-107 found the earlier 50 GiB tree-commit cap too strict for
normal multi-request warming (host stayed healthy at ~60 GiB tree commit), so
the shipped guard default is 65 GiB tree commit with host/RSS/VRAM floors.

For any long-context or parallel >1 run use the external watchdog:

```powershell
pip install -r requirements-guard.txt
python tools/memory_guard.py --min-avail-mb 6000 --min-commit-mb 8000 `
  --min-vram-mb 128 --max-tree-rss-mb 40000 --max-tree-commit-mb 65000 `
  --start-min-avail-mb 16000 --timeout-sec 3600 --log guard.json -- `
  python -m strata_dsv41_service ...your args...
```

It kills the whole service/engine tree before available RAM, commit, VRAM or
tree RSS/commit floors are crossed.  Measurements used VRAM floor 64 MiB
(observed minimum 169 MiB); 128 MiB is a reasonable stricter production floor.
See [docs/maintainer/dsv41-context-and-memory-guard.md](../../docs/maintainer/dsv41-context-and-memory-guard.md)
for the full ladder, margins and caveats.

## Package and Windows startup

Build a versioned wheel (tested with setuptools in this repo's task-108
environment):

```powershell
python -m pip install build
python -m build --wheel --outdir dist .
# strata_dsv41_service-0.1.0-py3-none-any.whl, console script strata-dsv41-service
```

The wheel is **not signed** (no code-signing certificate was available in this
environment).  For unattended Windows startup, `tools/install_windows_task.ps1`
registers a **Task Scheduler launcher** for the current user at logon; it is
not a Windows SCM service.  It runs the service under
`tools/memory_guard.py` with the safe defaults (32K context, parallel 1),
guard timeout disabled (long-running daemon), and logs under
`%LOCALAPPDATA%\StrataDsv41Service` unless `-LogDir` is supplied:

```powershell
cd apps\strata-dsv41-service
pip install -r requirements.txt -r requirements-guard.txt
.\tools\install_windows_task.ps1 -Python C:\Python314\python.exe `
  -Model R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf `
  -Engram R:\model\deepseek-v41-flash-1214\IQ1_S\DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf `
  -Exe H:\repo-current\build-strata-dsv41\strata-dsv41.exe `
  -CudaBin "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin" -DryRun
# remove -DryRun to register; remove it later with:
.\tools\uninstall_windows_task.ps1 -TaskName StrataDsv41Service
```

The installer's dry-run, real registration and unregistration were exercised
with a temporary task name and then removed.  A true SCM service host and
code-signed distribution are not implemented in this phase.

Stop with Ctrl+C (SIGINT) or SIGTERM: the service stops accepting, sends
`QUIT`, waits up to `--stop-timeout` (+5 s) and kills the engine if it does not
exit.  With `--no-restart` a crash leaves `/health` 503 instead of respawning;
the default is bounded exponential-backoff restart (`--restart-backoff`,
`--restart-backoff-max`).  Generation requests waiting for a `--parallel` slot
are bounded by `--max-queued` (default 64) and `--queue-timeout` (default
300 s; 0 disables the wait timeout); overflow/timed-out waits return 503 with
Retry-After.  Client socket reads/writes time out after `--client-timeout`
(default 60 s), so a stalled partial request body cannot pin a worker forever.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` when READY; 503 `{"status":"unavailable"}` otherwise. Unauthenticated. Includes engine state/pid/queue/context. |
| `GET /metrics` | Prometheus text (`strata_dsv41_*`), authenticated when a key is set. |
| `GET /v1/models` | OpenAI list with one model, `max_model_len` = effective engine context. |
| `GET /v1/models/{id}` | The same model object, 404 `model_not_found` for another id. |
| `POST /v1/completions` | Legacy text completion: `prompt` string (or one token-id array), `max_tokens`, sampling, `stop`, JSON or SSE. |
| `POST /v1/chat/completions` | Chat messages, the model's chat template, thinking/reasoning, tools (DSML), JSON or SSE. |
| `POST /v1/messages` | Anthropic Messages: text, thinking blocks, tools/tool_use/tool_result history, JSON or Anthropic SSE (`message_start` ... `message_stop`), `request-id`. |
| `POST /v1/messages/count_tokens` | Anthropic prompt-token count (`{"input_tokens": N}`), no generation. |

Compatible request fields: `max_tokens` / `max_completion_tokens`, `temperature`
(0..2), `top_p`, `top_k`, `min_p`, `seed`, up to four `stop` strings (<=1024
chars), `stream`, `stream_options.include_usage`, `tools`, `tool_choice`
`auto|none`, `reasoning_effort`, `enable_thinking`, `preserve_thinking`, and
`chat_template_kwargs` (`reasoning_effort`, `enable_thinking`, `thinking`,
`thinking_mode`, `drop_thinking`).  When temperature/top_p are omitted the
official DeepSeek-V4.1 card defaults **1.0 / 1.0** are sent to the engine; a
request that sends only some sampling fields still gets those defaults.
`max_tokens` defaults to `--default-max-tokens` (1024) capped by the remaining
context.  An explicit prompt+completion request over the context returns 400
`context_length_exceeded` instead of being silently truncated.

SSE follows the local `ninfer-serve` conventions: `data: <json>\n\n` chunks,
an initial assistant-role chunk, separate `reasoning_content` / `content`
deltas, a finish-reason chunk, `data: [DONE]`, `x-request-id` on every OpenAI
response, `: keep-alive` comments after `--sse-keepalive` seconds without an
event, optional usage chunk when `stream_options.include_usage` is true.
Error responses use the OpenAI envelope.

Anthropic SSE uses named `event:` lines plus JSON `data:` payloads
(`message_start`, `content_block_start/delta/stop`, `message_delta`,
`message_stop`, `ping`/`error`) and Anthropic-shaped error bodies.  Thinking
blocks are returned with an empty `signature`; tool_choice is limited to
auto/none.  Anthropic user message image blocks (`source.type=base64` or
`url`) are converted through the same vision path when `--mmproj` is set;
images inside `tool_result` are still rejected.

Vision details: with `--mmproj`, OpenAI user-message `image_url` blocks and
Anthropic user-message `image` blocks are decoded by Pillow, EXIF-uprighted,
resized with the engine's patch-14/merge-3
geometry (<=1024 image tokens per picture), and submitted via `GENI` with a
per-request DSI1 temp file removed after DONE.  `data:` base64 and http(s)
image URLs are supported (16 MiB cap; download timeout 15 s).  Images in
non-user roles, image blocks inside `tool_result`, multi-turn image history
and vision-specific `detail` options are not qualified.

### Not implemented / known limitations

- OpenAI Responses API (501); Anthropic `tool_choice` `any|tool`;
  Anthropic thinking signatures are empty; no redacted thinking.
- `logprobs` / `top_logprobs`, `logit_bias`, `n>1`, batch prompts, `echo`,
  `suffix`, `response_format` other than text, `tool_choice=required|named`,
  `parallel_tool_calls=false`, penalties (non-zero), and logit/grammar
  constraints.  Each is rejected with 400 rather than ignored.
- `stop` strings are implemented in the wrapper by holding back possible
  suffixes; when a stop matches, the wrapper sends `STOP` to the engine.
- `/v1/completions` uses `prompt` tokenization with special tokens parsed, so
  template-style special markers work; chat uses the model's template.
- Quality/parity is not a benchmark: only 2 greedy prompt outputs matched
  direct `--serve`.  No PPL/accuracy/KLD or broad corpus.  The long-context
  tests used synthetic repeated text; task-106 passed an actual 1,048,508
  token `/v1/completions` prompt at 1M, but no 1M **chat/quality** evaluation
  and no chat request at exactly 1M; the host/packaging/SLA limits remain.

## Tests (no GPU)

```powershell
cd apps\strata-dsv41-service
python -m unittest discover -s tests -v
```

Tests use `tests/fake_engine.py` (a stdlib-only CPU double speaking the
`--serve` protocol) for supervisor/HTTP/SSE/tool/disconnect/crash coverage and
a byte tokenizer for deterministic text.  `test_real_assets.py` additionally
loads the real IQ1_S shard-1 tokenizer/template when `regex`, `jinja2` and the
GGUF are available (set `DSV41_TEST_GGUF` to another shard-1 path); otherwise
it skips.  No test invokes CUDA.

The implementation and evidence summary is
[docs/maintainer/dsv41-production-service-plan.md](../../docs/maintainer/dsv41-production-service-plan.md).
