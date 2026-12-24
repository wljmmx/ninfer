# DSV41 production service: architecture, inventory, and phase-0 implementation

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-105`, owner `dsv41-service`.
Status: **phase 0 implementation; phase-1 and phase-2 GPU smoke gates passed
2026-12-24** — see
[dsv41-phase1-service-validation.md](dsv41-phase1-service-validation.md) and
[dsv41-phase2-service-validation.md](dsv41-phase2-service-validation.md).
Anthropic `/v1/messages`, OpenAI vision `image_url`, DSpark+vision joint,
IQ2_XXS+DSpark, a 29,999-token prompt, 1M-config startup and a 2-prompt greedy
parity check are recorded there.  Task-106 then measured the memory-safe
context ladder through an actual 1,048,508-token HTTP prompt at 1M
(16.2 min prefill, guard never fired); see
[dsv41-context-and-memory-guard.md](dsv41-context-and-memory-guard.md).
Task-107 quality/parity, SLA, in-flight crash, DSpark and packaging evidence
is in
[dsv41-task107-production-validation.md](dsv41-task107-production-validation.md).
Task-108 real-GPU Job kill, broader 24-prompt parity/PPL, 120-request soak,
long-context SLA, DSpark, Anthropic images, 952K chat and package evidence is
in [dsv41-task108-production-validation.md](dsv41-task108-production-validation.md).
Task-110 optional standalone DSV41 sidecar in the HTML console is in
[dsv41-task110-console-sidecar.md](dsv41-task110-console-sidecar.md).
**No production-readiness claim:** quality/parity is limited, 1M chat/quality
was not measured, and release packaging/SLA/soak/stress testing remains.  No file under `engines/strata-dsv41/` was
changed.  No `ninfer` / `ninfer-serve` default, artifact or route was touched.

## Result first

A separate standalone service now exists at
[`apps/strata-dsv41-service/`](../../apps/strata-dsv41-service/):

- **Process boundary kept**: a Python supervisor spawns the unmodified
  `strata-dsv41.exe --serve --parallel N` and speaks its line protocol
  (`GEN`/`T`/`DONE`/`ERR`/`STOP`/`QUIT`), including the multi-conversation
  `rid=` form.  The engine owns weights, CUDA, KV state and conversation slots.
- **Real tokenizer / template, CPU only**: the official tokenizer reference
  files (`terminal/tools/strata_tokenizer.py`, `gguf_reader.py`) are copied
  byte-for-byte into the wrapper with provenance (MIT); the tokenizer is loaded
  from the GGUF's `tokenizer.ggml.*` metadata.  The **chat template is read from
  the model GGUF's `tokenizer.chat_template`** at startup, not from a frozen
  fixture.  This matters: the upstream `serve/fixtures/deepseek41` fixture is
  older than the IQ1_S GGUF template (three-line difference, including numeric
  `reasoning_effort` and the `joined_text` loop).  Using the GGUF's own
  template is the only faithful choice.
- **HTTP surface**: `GET /health`, `GET /metrics`, `GET /v1/models`,
  `GET /v1/models/{id}`, `POST /v1/completions`, `POST /v1/chat/completions`
  with JSON and SSE, thinking/reasoning split, DSML tool calls, stop strings,
  usage, llama.cpp-compatible `timings`, request ids, API-key auth, keepalive.
- **Operability**: bounded concurrency matching `--parallel`, a bounded request
  queue, client disconnect -> `STOP [rid]`, graceful `QUIT`, crash detection and
  bounded exponential-backoff restart, 503 health while loading/unavailable,
  Prometheus metrics, structured logs.
- **Evidence (CPU only)**: 58 tests pass in a venv with `regex`/`jinja2`,
  including real GGUF tokenizer/template round-trip and prompt rendering;
  the bare global Python reports `Ran 51 tests, OK (skipped=1)` where the
  real-asset class cannot import optional packages.  `--check` preflight succeeds against both
  real IQ1_S and IQ2_XXS shard 1 (vocab 129,280; EOS 1; pre `joyai-llm`;
  template 17,284 chars, sha256 `903df607…1a5f6f`).
- **Phase 1 (done)**: real service HTTP smoke/load gates passed; see
  [dsv41-phase1-service-validation.md](dsv41-phase1-service-validation.md).
  Remaining phase-2 work is listed below and in that document.

## 1. Inventory

### 1.1 Engine executable boundary (`--serve`)

Relevant sources in the vendored upstream subtree:

- [`ds4_main.cpp:9-23`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): contract comment.
- [`ds4_main.cpp:115-124`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): CLI (`--model`, `--engram`, `--dspark*`, `--mmproj`, `--max-context`, `--vision*`, `--parallel`, `--serve`, `--ids`).
- [`ds4_main.cpp:585-634`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): `parse_gen` fields: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `spec`, `dspark_conf`, `pin`, `shared`, `tail`, `marks`, `penalty_*`, `rid`.
- [`ds4_main.cpp:636-644`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): INFO lines then `READY <context> stop [multi=N]`.
- [`ds4_main.cpp:1435-1605`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): single-conversation T/DONE/ERR and stop/length/cancel finish.
- [`ds4_main.cpp:1685-1760`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): multi DONE format and rid tagging.
- [`ds4_main.cpp:1900-1970`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp): multi admission, `GEN` requires `rid=`, prompt errors may arrive as tagged `ERR` without a following `DONE`.

What the wrapper must therefore model:

1. **Token IDs only**. The engine has no tokenizer, no chat template and no HTTP.
2. **Single vs multi**: with `--parallel 1` the lines are untagged and `STOP`
   is bare; with `N>1` `READY ... multi=N`, `GEN ... rid=<id>` is required and
   `T`/`PP`/`ERR`/`DONE` carry the rid.  A tagged `ERR` is terminal for that
   request; some prompt errors do not emit a DONE.  The parser must ignore
   late DONE after an ERR (rids are monotonic and not reused).
3. **No stop strings**. The engine only stops on EOS or `max_new`; the wrapper
   must implement client stop strings itself (hold back possible stop suffixes,
   then `STOP` the engine early).
4. **No logprobs/logit bias**. The engine protocol cannot carry them; the
   wrapper rejects (`400 unsupported_parameter`) instead of pretending.
5. **`--parallel N` is a real concurrency contract**. Task99 validated C4 with
   `--parallel 4`; our wrapper mirrors concurrency 1:1 to engine slots and
   queues extra HTTP requests in the service rather than over-submitting.
6. **`GENI` + DSI1** exists for pictures (see
   [`ds4_main.cpp:1150-1265`](../../engines/strata-dsv41/engine/src/dsv41/ds4_main.cpp)); not exposed in phase 0.

### 1.2 Tokenizer and chat template

- Both model sets are official direct-GGUF sets; no `.ninfer` conversion is
  used by this service.
- IQ1_S shard 1 probes (CPU, header only):
  `tokenizer.ggml.model = gpt2`, `pre = joyai-llm`, vocab **129,280**,
  merges **127,741**, EOS **1**, BOS **0**, `tokenizer.chat_template`
  **17,284** chars (`sha256 903df607cc3b40f00e3385cda730c66a2b542489754b9a9d9add88bc7b1a5f6f`).
- IQ2_XXS shard 1: same tokenizer shape (129,280 vocab, 17,284-char template).
- Official tokenizer helpers are copied unchanged into
  [`_upstream/PROVENANCE.md`](../../apps/strata-dsv41-service/strata_dsv41_service/_upstream/PROVENANCE.md):
  `strata_tokenizer.py` (`d12a0a81…e563685`) and `gguf_reader.py`
  (`57af8778…95b2f`).  They are MIT, not part of the vendored engine subtree;
  `regex` is required for the DeepSeek pre-tokenizer pattern.
- **Template freshness finding**: the upstream
  `terminal/serve/fixtures/deepseek41/chat_template.jinja` differs from the
  GGUF's baked template.  Diff (GGUF adds/changes):
  - string-to-int normalization for numeric `reasoning_effort`;
  - `joined_text` and the user-turn join now use explicit loops rather than
    `| join("\n\n")` to avoid whitespace controls.
  The service therefore reads `tokenizer.chat_template` from the GGUF.  A
  `--chat-template` override exists for debugging only.
- Official language-level rendering behavior is as expected: thinking starts
  with `<think>`; answer/tool calls follow `</think>`; tool calls use
  `<｜DSML｜ calls>` / `<｜DSML｜ invoke name="...">` /
  `<｜DSML｜ parameter name="..." string="true|false">value</...>`.

### 1.3 Upstream `terminal/serve` (reference, not vendored)

Strata already has a full Python server (`terminal/serve/server.py`,
`server_parts/{http_api,openai_api,anthropic_api}.py`, `frontend.py`,
`dsml.py`, `ds_pictures.py`, etc.) that knows DSV41.  It is **not** vendored:

- `frontend.py` alone is ~263 KB and imports many family-specific dialect
  modules; `server.py` is much larger and pulls a console, replicas, MCP, web
  UI and other families.  Copying it would create a second huge maintained
  stack outside the engine subtree and duplicate far more than the minimal
  contract needed for this repository.
- We use it as the behavioral reference for argument semantics (DSV41 model
  card defaults 1.0/1.0, EOS 1, DSML syntax, DSpark/vision wiring) and for the
  small official tokenizer files.  Its version-0.2.40 commit is
  `715c2c3b1d19d4b81b1a930e20a3286d25765d11` — the same commit as the vendored
  engine's `UPSTREAM_COMMIT`.

### 1.4 Existing `ninfer-serve` contract mapped to this service

`src/serve/http_server.cpp` and `docs/serving.md` define the local contract.
Phase 0 mirrors the parts that are cheap and unambiguous:

| NInfer contract | DSV41 standalone service (phase 0) |
|---|---|
| `GET /health` 200 `{"status":"ok"}`, 503 `{"status":"unavailable"}`, unauthenticated | same status contract; adds engine snapshot/model/version fields |
| `GET /v1/models` with `max_model_len`, object `model` | same JSON shape (`owned_by: "strata-dsv41"`) |
| `POST /v1/chat/completions` JSON + SSE, initial role chunk, reasoning/content/tool deltas, finish chunk, `[DONE]` | implemented |
| `POST /v1/completions` | implemented (text and SSE; single prompt only) |
| `stream_options.include_usage` + empty-choices final usage chunk | implemented; final chunk also carries `timings` |
| `: keep-alive` after 5 s without a protocol event | implemented, configurable `--sse-keepalive` |
| `x-request-id` on every OpenAI response, including errors | implemented (plus SSE headers) |
| `llama.cpp`-compatible `timings` extension | implemented from DONE counters; same formulas as `docs/serving.md` |
| OpenAI error envelope `{error:{message,type,param,code}}` | implemented |
| `/metrics` Prometheus text | implemented under `strata_dsv41_*` names |
| API key (Bearer) | implemented via `--api-key` / `DSV41_SERVICE_API_KEY`; health stays open |
| `GET /monitor/*`, `/control/*`, `/v1/responses`, `/v1/messages`, logprobs/logit_bias, constraints, prompt-cache policy | **not implemented**: explicit 404/501/400, never routed to Qwen or silently ignored |

### 1.5 Validated engine facts carried in from task79/task99

- Native Windows CUDA build exists: `build-strata-dsv41/strata-dsv41.exe`
  (29,425,152 B) reports `strata-dsv41 0.1.90 build 715c2c3b1`.
- IQ1_S and IQ2_XXS direct-GGUF runs passed with DSpark and vision
  independently; DSpark+vision joint and IQ2_XXS+DSpark are untested.
- `--serve` C1/C4 was exercised only by the temporary task99 Python harness,
  not by a committed server.  Up to 4,100-token prompt at 32K context; no
  full 32K or 1M, no quality/KLD/PPL, no controlled speed matrix.
- All runs are SSD-streamed on the 24 GiB / 64 GiB host; do not treat these as
  resident or competitive-performance evidence.

## 2. Architecture decision

### Chosen: standalone process supervisor + stdlib HTTP service

```
HTTP clients / agents
   │  OpenAI JSON or SSE (127.0.0.1:8080 by default)
   ▼
apps/strata-dsv41-service (Python 3.10+)
   ├─ server.py   routes, validation, JSON/SSE, auth, metrics, disconnect
   ├─ chat.py     model GGUF chat_template (Jinja2) + OpenAI message/tool normalization
   ├─ output.py   token bytes -> UTF-8 -> think split -> stop hold-back -> DSML tool calls
   ├─ engine.py   supervisor, permits (--parallel), rid routing, STOP/QUIT, restart
   ├─ protocol.py READY/T/DONE/ERR parsing
   ├─ tokenizer.py + _upstream/{strata_tokenizer,gguf_reader}.py (official, MIT)
   └─ config.py  validated CLI, engine argv, --check preflight
          │  stdin: GEN/STOP/QUIT
          │  stdout: INFO/READY/T/PP/STAT/DONE/ERR
          ▼
   strata-dsv41.exe --serve --parallel N --model ... --engram ... --max-context N ...
   (unmodified engines/strata-dsv41 build; owns CUDA/weights/KV/slots)
```

Why this and not a C++ in-process bridge:

- Strata's own reference tokenizer/template/DSML is Python; keeping tokenizer
  and template in Python preserves exact behavior with the official code and
  avoids copying DWARF-sized internal headers into NInfer.
- The DSV41 engine's documented seam is the executable; linking classes would
  violate the "pristine upstream, localized wrapper" decision and couple
  NInfer builds to DSV41's C++20/CUDA stack.
- It preserves the existing `ninfer-serve` process; DSV41 is opt-in, separate,
  and cannot change Qwen defaults.  A future C++ launcher could re-use this
  process contract.

### Lifecycle / concurrency details

- **Startup**: validate config -> load GGUF tokenizer/template (CPU) -> bind
  HTTP -> spawn engine -> INFO until `READY`.  If READY is absent within
  `--startup-timeout` (default 1800 s) the process is killed and, unless
  `--no-restart`, retried with exponential backoff (1..30 s default).  HTTP
  starts before READY; `/health` is 503 and generation returns
  `503 model_not_ready` (Retry-After 5).
- **Admission**: `BoundedSemaphore(parallel)`; waiters are part of the queue.
  A waiter whose HTTP client disconnects is cancelled before any GEN is sent.
  `--parallel` is passed unchanged to the engine; above 1, rid is included in
  GEN and all output routing/cancel is per rid.
- **Normal completion**: one generation holds its permit until `DONE`/`ERR`.
  `DONE` gives generated/prompt/max timings, finish (`length|stop|cancel`),
  draft counters and reused prefix count; these populate `usage`/`timings`.
- **Client disconnect**: SSE checks the socket before each event and on each
  timeout, and writes are guarded.  On disconnect the handler sends
  `STOP [rid]`, drains the terminal event up to `--stop-timeout`, then releases
  its slot.  If no terminal arrives within the timeout, it kills the engine so
  the supervisor can restart it; this is a last resort, not a silent leak.
- **Crash**: stdout EOF fails all pending requests immediately; the supervisor
  records exit code and restarts with backoff (unless `--no-restart`).  A
  generation error after SSE headers emits an OpenAI-shaped JSON error event
  followed by `[DONE]`; before headers it is a JSON 500/503/400.
- **Shutdown**: stop accepting new HTTP, send `QUIT`, wait for exit, kill only
  if timeout, fail pending requests, join threads.  Startup shutdown sends
  terminate instead of waiting for a minutes-long model load.
- **Configuration defaults**: `--host 127.0.0.1`, no API key unless set,
  `--dspark off`, `--vision off` unless `--mmproj` is supplied, `--parallel 1`,
  `--max-context 32768`, default sampling temperature/top_p = 1.0/1.0 (the
  official DSV41 card), `max_tokens` default 1024 capped by context.

## 3. Phase-0 implementation

Package: [`apps/strata-dsv41-service/strata_dsv41_service/`](../../apps/strata-dsv41-service/strata_dsv41_service/).

- `config.py`: CLI/env, path validation, engine argv construction, default
  executable, shard-1 discovery for tokenizer, `--check`, `--print-engine-command`.
- `tokenizer.py`, `_upstream/`: official tokenizer metadata load; provenance
  and MIT license.
- `chat.py`: `ChatTemplate` (Jinja2 `ImmutableSandboxedEnvironment`, upstream
  `tojson` semantics), OpenAI message/tool normalization, history tool-call
  JSON-string -> dict conversion, thinking/effort kwargs and conflict guard.
- `output.py`: incremental UTF-8 decoding (byte-level, handles split chars),
  stop-string hold-back, thinking split, streaming DSML call extraction and
  `ToolCall` serialization.  Uses the model's template's literal DSML spelling;
  an independent compact implementation of the observable protocol.
- `protocol.py`: parses READY/T/DONE/ERR incl. multi fields; ignores PP/STAT.
- `engine.py`: supervisor, pending rid table, semaphore, STOP/QUIT, restart
  policy, pipe cleanup, snapshot for health/metrics.
- `server.py`: HTTP handler:
  - OpenAI errors; `x-request-id`; `Connection: close`; body cap 16 MiB;
    JSON-only, Content-Length required (chunked bodies rejected);
  - `/v1/chat/completions` validation: messages/roles/parts, tools/function
    schemas, tool_choice auto/none, sampling ranges, max tokens/context,
    explicit rejections for unsupported fields;
  - `/v1/completions`: string prompt or one token-id array, no batch;
  - SSE chat/completion chunks, usage, timings, keepalive, error event;
  - API-key auth (Bearer and x-api-key), health open; metrics;
  - metrics record endpoint/status/duration/prompt+completion tokens/finish,
    in-flight/queued, ready/restarts/state, SSE disconnects.
- `tests/fake_engine.py`: stdlib CPU fake of `--serve` (single/multi, rid,
  STOP/QUIT, delay, error/crash/restart and timing hooks).
- `tests/`: protocol/output unit tests; supervisor tests (single, multi,
  cancel-one-rid, cancel-then-next, restart recovery, startup failure/timeout,
  queued cancel); HTTP tests (health/models/metrics, auth, completions, chat,
  thinking, tools non-stream/stream, stop, usage/keepalive, validation errors,
  engine ERR, crash mid-stream + restart, client disconnect -> STOP + slot
  release + next request); real-asset test for IQ1_S tokenizer/template.
- `requirements.txt`: `regex==2026.9.10`, `jinja2==3.1.6` (same pins as
  Strata terminal); the rest is stdlib.
- `README.md`: install, `--check`, run examples, contract table, explicit
  limitations.

### Phase-0 explicit limitations

- **No Anthropic `/v1/messages`** (501 `not_implemented`).  The conversion and
  event protocol are designed for phase 2; phase 0 does not fake it.
- **No image HTTP path**.  `--mmproj` / `--vision-mode` / `--vision-resident`
  are passed to the engine and validated, but `image_url` content parts are
  rejected with `400 vision_not_supported`.  Enabling vision weights without a
  picture path can still be useful for a load/health check only.
- **No OpenAI Responses API, logprobs, logit_bias, n>1, batch prompts,
  response_format other than text, named/required tool_choice, parallel_tool_calls=false,
  grammar constraints, `/monitor` and `/control` endpoints.**
- **Not a Windows service / Job Object yet**: graceful paths are covered, but
  a hard kill of the parent can orphan the engine (phase 2 packaging item).
- **No quality/long-context/1M gates.**  `--max-context` is just passed through;
  the phase-1/2 gates below decide supported limits.
- **DSpark default is off in this wrapper** (the official model default is on).
  This is a conservative opt-in until the GPU matrix is run.
- **`ninfer-serve` is not modified and DSV41 is not a Qwen route.**  There is
  no combined process, no shared auth, no combined `/control`; operators run
  two services or put a gateway in front.

## 4. Phase-0 validation evidence (CPU only)

Environment: Python 3.14.5; task venv at `.temp/task105-venv` with
`regex==2026.9.10` and `jinja2==3.1.6`; real model files read only.

- Full suite (venv with optional deps):
  `python -m unittest discover -s tests` -> **Ran 58 tests, OK**;
  log `.temp/task105_tests_final.log`.
  Includes 7 tests loading the real IQ1_S shard-1 tokenizer and GGUF template:
  round-trip ASCII/Unicode/emoji, template rendering with thinking on/off,
  tools in prompt, history tool arguments, real token bytes through the
  decoder/DSML parser, and a real tokenizer+template HTTP chat request served
  by the fake engine.
- Same suite with global Python without `regex`/`jinja2`: **Ran 51 tests,
  OK (skipped=1)** (50 passed, the real-asset class skipped); log
  `.temp/task105_tests_stdlib.log`.  This shows the
  HTTP/supervisor core has no optional dependency; real assets skip.
- `python -m compileall -q strata_dsv41_service tests` exit 0.
- Real `--check` runs:
  - IQ1_S shard 1 + Engram -> exit 0; `.temp/task105_check_iq1s.json`.
  - IQ2_XXS shard 1 + Engram -> exit 0; `.temp/task105_check_iq2xxs.json`.
  - `--model <IQ1_S directory>` -> tokenizer shard auto-discovery -> exit 0;
    `.temp/task105_check_dir.json`.
  All show vocab 129,280, EOS 1, tokenizer pre `joyai-llm`, template 17,284
  chars from `gguf:tokenizer.chat_template`.
- Template freshness probe: `.temp/task105_tpl_diff.py`; official fixture vs
  GGUF diff has the three changes noted in section 1.2.
- Upstream file hashes: see `_upstream/PROVENANCE.md`.
- `git status --porcelain -- engines/strata-dsv41` was empty after the work;
  the vendored tree and UPSTREAM.sha256 are untouched.
- The service tests never call CUDA; `fake_engine.py` is stdlib Python.

What was **not** done: no real engine launch through this service, no real
model load, no GPU token, no latency/speed numbers, no quality result, no
32K/1M context, no DSpark/vision joint, no Windows service packaging.

## 5. Phase plan and GPU gates (needs explicit token / bench_mutex)

Use the existing `bench_mutex` + guard pattern and release the GPU token after
each block; no default/final5/R changes.  Every gate must record command line,
build hash, model set, seed, exact outputs and exit code.

### Phase 1 — minimal production proof (executed 2026-12-24; evidence in [dsv41-phase1-service-validation.md](dsv41-phase1-service-validation.md))

P1.0 **Load/health over HTTP**: start the wrapper with IQ1_S, no DSpark/vision,
`--max-context 32768`, `--parallel 1`; wait `/health` 200; GET `/v1/models`;
record load time, VRAM/RAM, process exit on Ctrl+C/`QUIT`; assert no hang/orphan.
Estimated GPU window: 1 load + short requests (~10–20 min wall incl. model
warmup; gate owner enforces memory).

P1.1 **OpenAI chat/completions correctness**:
- non-stream and SSE with `enable_thinking` on/off;
- compare our prompt IDs/tokens with the task99 direct/official-tokenizer
  reference for fixed messages; expected generated content/reasoning;
- stop strings, `max_tokens`, context overflow 400, usage/timings consistency;
- `/v1/completions` smoke.

P1.2 **Tools/reasoning**: fixed prompt with one function schema, `tool_choice=auto`;
expected DSML call name/arguments in non-stream and SSE (stream tool deltas);
validate no tool markup leaks into content; malformed JSON-param handling.
Use a deterministic low-temperature/greedy config where possible; record that
the model is not a tool-call oracle by itself.

P1.3 **Concurrency/cancel**:
- `--parallel 2` and 4: two/four simultaneous chat requests; verify per-rid
  streams and completion;
- disconnect during a long prefill (e.g. 4k+ prompt / large `max_new`) and
  during decode; verify STOP, slot release, next request works, no engine crash;
- kill the engine (or `STRATA_TEST_NAN_STOP_AT`/fatal hook) mid-stream;
  verify SSE error event, `/health` 503 then 200 after restart, no hung threads.

P1.4 **IQ2_XXS**: same smoke (chat non-stream + stream, `/v1/models`/health),
then context-limit rejection.  No quality claim.

P1.5 **DSpark / vision flags**:
- IQ1_S with `--dspark <path>` (DSpark on): confirm engine log loads DSpark,
  short chat, DSpark accepted counters visible via timings if applicable;
- IQ1_S with `--mmproj` loads vision; confirm health/README capability; image
  HTTP remains 400 until phase 2, so this is a load/flag gate only;
- (optional phase-1 stretch) DSpark+vision joint and IQ2_XXS+DSpark, clearly
  labelled exploratory.

P1.6 **Graceful shutdown** with an in-flight stream and with a queued request:
record exit status, no orphan `strata-dsv41.exe`, next start succeeds.
Windows hard-kill/orphan handling deferred to packaging.

P1 exit criteria: all above pass on the target 24 GiB/64 GiB host; `/health`,
`/v1/models`, chat/completions streaming and tools are usable by an OpenAI
client; README status updated from "phase 0" to the exact qualified scope.
Even then, do not call it production-ready until phase 2 quality/long-context.

### Phase 2 — feature + release hardening

- Anthropic `/v1/messages` + `/v1/messages/count_tokens` (text; streaming
  `message_start`, content blocks/deltas, `tool_use`, message_delta/stop,
  errors, `request-id`).  Reuse the chat pipeline and DSML parser; validate
  with a deterministic fixture plus mock tool results.
- Vision HTTP bridge: OpenAI image content -> DSI1 file via official
  `ds_pictures` algorithm (Pillow dependency, patch/merge constants, image
  token expansion) -> `GENI`; size cap, temp-file cleanup, image history,
  joint DSpark+vision test.  Only then advertise vision.
- Engine prompt-cache hints (`shared=`, `marks=`, `tail=`, `pin=`): design from
  official upstream and test with system-prompt/tool reuse; not silently
  guessed.  Prefix reuse currently is whatever the engine decides internally.
- Packaging: versioned wheel/zip, requirements lock, optional Windows Service
  or Job Object (kill engine when parent dies), startup log file rotation,
  service healthcheck; update root docs/release layout; do not make DSV41
  default for Qwen.
- Quality/parity/long-context gates (separate token reservations):
  - 32K natural prompt chat/tools at IQ1_S and IQ2_XXS;
  - 1M (or declared max) context feasibility, memory/SSD behavior; do not
    promise 1M from the 32K build;
  - fixed prompt/golden token comparison against official tokenizer/CLI and
    upstream serve reference; PPL/accuracy or tool-accuracy on an agreed
    corpus; DSpark+vision joint, IQ2_XXS+DSpark;
  - repeated latency p50/p95, load time, SSD read amplification; compare to
    official CLI and note SSD-streaming/host cache caveats.
- Packaging/licensing: include `_upstream/LICENSE-strata-MIT.txt` and notices;
  the engine subtree keeps its existing MIT notices.

**Execution note (2026-12-24):** the CPU-side items in this section are
implemented (Anthropic messages/count_tokens/tools/streaming, vision HTTP
`image_url` -> DSI1/`GENI`, queue limits, tests).  GPU smoke gates for
Anthropic, vision, DSpark+vision joint, IQ2_XXS+DSpark, 8-client load,
near-32K prompt, 1M-config startup and a 2-prompt greedy parity check passed;
details/non-claims in
[dsv41-phase2-service-validation.md](dsv41-phase2-service-validation.md).
Still open: quality metric on a corpus, 1M-token prompt feasibility, prompt
cache hint controls, packaging/Windows service/soak/SLA and broader image/
Anthropic conformance.

## 6. Risks / decisions for the lead

1. **GPU token required** for any real-service claim; phase 0 is deliberately
   CPU-only.  Next ask: P1.0–P1.3 IQ1_S window (startup + short chat/stream/
   tools + parallel/disconnect/crash tests), then P1.4 IQ2_XXS and P1.5
   optional components.
2. **DSpark default**: wrapper sends `--dspark off` unless asked, although the
   official model card/default enables it.  Lead/user should choose whether
   phase 1 should promote an opt-in tuned default after gates; until then
   explicit flags are safer.
3. **Vision**: flags are wired but image HTTP is not; do not advertise
   vision-capable service until phase 2.  If the user needs vision sooner,
   that is a separate follow-up with Pillow/DSI1 work.
4. **Anthropic**: deferred.  If required for the first production milestone,
   it should be promoted into phase 1 and budgeted.
5. **Memory/concurrency**: `--parallel 4` was validated by task99 C4, but the
   wrapper's default is 1; increasing it on IQ1_S/IQ2_XXS with host-tier setup
   needs its own gate.
6. **Windows process lifetime**: graceful paths are implemented and tested
   with a fake engine; hard parent death can orphan the CUDA engine until a
   Job Object/service wrapper is added.
7. **No combined `ninfer-serve` route**: by design.  If users need one port
   for both Qwen and DSV41, use a gateway or a separate listener; do not route
   DSV41 requests into the Qwen engine.
