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
  `QUIT` on graceful shutdown;
- HTTP surface: `/health`, `/metrics`, `/v1/models`, `/v1/models/{id}`,
  `/v1/completions`, `/v1/chat/completions` with JSON and SSE streaming,
  tool calling (DSML), thinking/reasoning split, stop strings.

**Status: phase 0 complete + phase-1 GPU smoke/load gates passed (2026-12-24)
for IQ1_S and IQ2_XXS, including OpenAI chat/stream/tools, completions,
parallel 2/4, disconnect, crash/restart, graceful shutdown, and DSpark/vision
flag loads.**  This is not full production readiness: long context, quality /
parity, Anthropic `/v1/messages`, vision HTTP images and release hardening
remain.  See [phase-1 evidence](../../docs/maintainer/dsv41-phase1-service-validation.md)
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
# Vision flags (HTTP image requests are NOT exposed in phase 0; see limitations)
--mmproj R:\model\deepseek-v41-flash-1214\IQ1_S\mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
--vision-mode gpu --vision-resident
```

Default `--dspark off --vision off` is deliberate: the safest baseline until
the phase-1 GPU matrix (DSpark, vision, DSpark+vision, IQ2_XXS+DSpark) is run.
`--extra-engine-arg=...` appends advanced engine flags (for example
`--extra-engine-arg=--ssd-cache=16`); repeat the option for multiple tokens.

Stop with Ctrl+C (SIGINT) or SIGTERM: the service stops accepting, sends
`QUIT`, waits up to `--stop-timeout` (+5 s) and kills the engine if it does not
exit.  With `--no-restart` a crash leaves `/health` 503 instead of respawning;
the default is bounded exponential-backoff restart (`--restart-backoff`,
`--restart-backoff-max`).

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` when READY; 503 `{"status":"unavailable"}` otherwise. Unauthenticated. Includes engine state/pid/queue/context. |
| `GET /metrics` | Prometheus text (`strata_dsv41_*`), authenticated when a key is set. |
| `GET /v1/models` | OpenAI list with one model, `max_model_len` = effective engine context. |
| `GET /v1/models/{id}` | The same model object, 404 `model_not_found` for another id. |
| `POST /v1/completions` | Legacy text completion: `prompt` string (or one token-id array), `max_tokens`, sampling, `stop`, JSON or SSE. |
| `POST /v1/chat/completions` | Chat messages, the model's chat template, thinking/reasoning, tools (DSML), JSON or SSE. |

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

### Explicitly not implemented in phase 0

- Anthropic `/v1/messages` and `/v1/messages/count_tokens` (501
  `not_implemented`); OpenAI Responses API (501).
- image content parts (400 `vision_not_supported`), even when `--mmproj` is
  supplied; vision flags are passed to the engine and validated CPU-side only.
- `logprobs` / `top_logprobs`, `logit_bias`, `n>1`, batch prompts, `echo`,
  `suffix`, `response_format` other than text, `tool_choice=required|named`,
  `parallel_tool_calls=false`, penalties (non-zero), and logit/grammar
  constraints.  Each is rejected with 400 rather than ignored.
- `stop` strings are implemented in the wrapper by holding back possible
  suffixes; when a stop matches, the wrapper sends `STOP` to the engine.
- `/v1/completions` uses `prompt` tokenization with special tokens parsed, so
  template-style special markers work; chat uses the model's template.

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
