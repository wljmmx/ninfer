# DSV41 standalone service: phase-1 GPU validation

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-105`, owner `dsv41-service`.
Status: **phase-1 service smoke/load gates passed on the local RTX 4090
(24 GiB) / 64 GiB host; GPU token released; no orphan engine processes.**
This is an integration/smoke qualification, not a quality, long-context or
throughput qualification.  No file under `engines/strata-dsv41/` was changed
and no NInfer/DSV41 default was changed.

Code under test: `4b0b87cc8` (`fix(dsv41): isolate engine from service console
signals`) on top of the phase-0 commits (`bf955a9bf`, `a270563e2`,
`6eb73e0bd`).  Engine: `build-strata-dsv41/strata-dsv41.exe`, 29,425,152 B,
SHA-256 `5CE38777924A3C6E14122E0FE62B4EFCAA6B8D52DD9BC3EBE45F34DAB187BA22`,
reports `0.1.90 build 715c2c3b1`.  Service Python env: `regex==2026.9.10`,
`jinja2==3.1.6` (same pins as phase 0).

All runs were under the shared GPU mutex
(`.temp/qsa_stream/bench_mutex.py`) with the memory guard
(`.temp/qsa_stream/bench_guard.py`) and no other GPU job was running.  The
runner sent real HTTP requests to the real service CLI process, which spawned
the real engine; no fake tokenizer/engine was used for these results.

## Guard records

| Suite | Guard floors (kill/start MiB) | rc | killed | min free MiB | elapsed s |
|---|---|---:|---|---:|---:|
| IQ1_S core + parallel 2 + parallel 4 | 8000 / 16000 | 0 | false | 18079.1 | 95.1 |
| IQ2_XXS core | 8000 / 16000 | 0 | false | 15859.8 | 26.5 |
| DSpark + vision flag loads | 5000 / 12000 | 0 | false | 25298.9 | 38.0 |

Guard JSON: `.temp/task105/phase1/guard_iq1s.json`,
`guard_iq2xxs.json`, `guard_flags.json`.  The flags run used a lower floor
because DSV41 intentionally keeps a ~32–33 GB RAM expert store on this 64 GiB
host (engine log: "RAM store ... 33.0 GB" with DSpark, "32.0 GB" with vision);
the baseline floor was chosen for the same reason.  No run came near its kill
floor.  After the runs `nvidia-smi` showed ~1.2 GiB used and `tasklist` found no
`strata-dsv41.exe` process.

## Harness

`.temp/task105/phase1_runner.py` (ignored evidence script) launches
`python -m strata_dsv41_service` as a real subprocess with:

```
--model <official shard 1> --engram <Engram IQ4_NL> --exe build-strata-dsv41/strata-dsv41.exe
--max-context 32768 --parallel {1,2,4} --host 127.0.0.1 --port <free>
--log-level DEBUG --verbose [--dspark <MXFP4>] [--mmproj <Q8_0>]
```

It polls `/health`, sends HTTP via `http.client`/raw sockets, records JSON to
`.temp/task105/phase1/`, and stops the service with Windows
`CTRL_BREAK_EVENT` of the service process group.  The service in turn sends
`QUIT` to the engine (the engine is spawned in its own console process group
since `4b0b87cc8`).  The runner records every engine pid and checks `tasklist`
after shutdown.

## Results: IQ1_S core (`parallel=1`, `max_context=32768`)

`startup_seconds=13.77`; `/health` sequence:
`503 {"status":"unavailable","engine":"starting"}` -> `200 {"status":"ok"}`.
`/v1/models` -> 200, `max_model_len=32768`; `/v1/models/{id}` -> 200;
unknown model -> 404.

| Test | HTTP | Observed result |
|---|---:|---|
| chat non-stream, thinking off | 200 | content `Hello!`, finish `stop`, no reasoning |
| chat non-stream, thinking on (`reasoning_effort=low`) | 200 | reasoning `We need answer briefly. 2+2=4. Need maybe just "4."`, content `4.`, finish `stop` |
| chat SSE, thinking off | 200 | content `1 2 3 4 5`, 11 choice chunks, `data: [DONE]` |
| chat SSE, thinking on | 200 | reasoning `We need answer 6. Brief.`, content `6`, `[DONE]` |
| tools non-stream | 200 | finish `tool_calls`, call `get_weather` arguments `{"city":"Paris"}` |
| tools SSE | 200 | finish `tool_calls`, same call delivered as a tool-call delta, `[DONE]` |
| `/v1/completions` non-stream | 200 | ` Paris. The Eiffel Tower is`, finish `length` |
| `/v1/completions` SSE | 200 | same text reassembled from chunks, `[DONE]` |
| context overflow (`max_tokens=40000`) | 400 | pre-engine `context_length_exceeded`, no engine request generated |

Non-stream and SSE tools were generated with the real model's DSML template
and the real tokenizer; the model emitted the DSML call itself.

### Disconnect, restart and graceful shutdown

- **Disconnect during decode**: a raw SSE POST was closed after 510 bytes.
  `strata_dsv41_sse_disconnects_total` went `0 -> 1`; the service log contains
  `sent STOP`; a following chat request returned 200 `OK`.  Slot was reusable.
- **Engine kill / supervisor restart**: `taskkill /F` on the engine pid gave
  `/health` 503; after **15.28 s** (restart backoff + model reload) `/health`
  returned 200 with a new pid, `engine.restarts=1`; the next chat returned 200
  `OK`.  Service log shows `engine exited ...` and the new `READY`.
- **Graceful shutdown with an in-flight stream**: a long SSE request was open
  (510 bytes received), then `CTRL_BREAK_EVENT` was delivered to the service
  process group.  The service logged `received signal 21`, `stopping HTTP
  server`, `stopping engine`, `shutdown complete`, exited **0 in 3.46 s**;
  `shutdown_inflight` confirms the stream existed.  After exit: both engine
  pids from this run were dead and `tasklist` listed no `strata-dsv41.exe`.
  The in-flight request was logged status 499 (cancelled by shutdown), as
  expected.

## Results: IQ1_S parallel 2 and 4

Each parallel level is a fresh service+engine process with `--parallel N`.

- **parallel=2** (`startup=8.24 s`): two simultaneous `/v1/chat/completions`
  requests -> both 200, finish `stop`, contents `OK 0` / `OK number 1`.
  Then a long streaming request (rid A) was opened and a short second request
  (rid B) was started; closing A's socket caused its disconnect metric to
  increase while B still completed 200 `KEEP`; a third request returned 200
  `OK 99`.  This validates per-rid `STOP` isolation and slot reuse in multi
  mode.  Graceful shutdown: exit 0 in 2.58 s, no orphan.
- **parallel=4** (`startup=7.67 s`): four simultaneous chat requests -> all
  200, finish `stop`, contents `OK 0`, `OK number 1`, `OK number 2`, `OK 3`.
  Shutdown exit 0 in 2.33 s, no orphan.

No long prefill/multi-request 32K concurrency was attempted here; the parallel
requests were short (8 token cap).  Do not extrapolate throughput.

## Results: IQ2_XXS (`parallel=1`, `max_context=32768`)

`startup=13.97 s`, health 503 -> 200, models `max_model_len=32768`.
`chat non-stream thinking off` -> 200 `Hello! How can I help you today?`;
`chat SSE thinking off` -> 200 content `1 2 3 4 5`, `[DONE]`;
`completions` -> 200 ` Paris.\n`; context overflow -> 400 `context_length_exceeded`.
Graceful shutdown exit 0 in 3.51 s; no orphan.

## Results: DSpark and vision flag loads (separate runs, no joint feature test)

- **DSpark**, `--dspark <...MXFP4.gguf>`: startup 14.33 s, health 503 -> 200.
  Engine log: `direct GGUF loaded 48526 tensors from 7 file(s) (engram=IQ4_NL,
  dspark=yes, vision=no)`, `DSpark experts (7.23 GB) kept on CPU/RAM ...`.
  Non-stream chat -> 200 `Hello!`; SSE -> 200 `1 2 3 4 5`; shutdown 0 in 3.09 s.
- **Vision**, `--mmproj <...Q8_0.gguf>`: startup 8.41 s, health 503 -> 200.
  Engine log: `direct GGUF loaded 47582 tensors from 7 file(s) (engram=IQ4_NL,
  dspark=no, vision=yes)`, `vision tower (32 blocks) on CUDA0 (BF16 TC): 319
  MiB ...`.  Non-stream chat -> 200 `Hello!`; SSE -> 200 `1 2 3 4 5`;
  shutdown 0 in 2.44 s.
- These are **load/flag gates only** for vision; no image request was sent
  through HTTP.  DSpark+vision joint, IQ2_XXS+DSpark, DSpark acceptance
  statistics and DSpark speed are not qualified here.

## Raw evidence

Per-run result JSON and full service logs (including engine stderr, which was
forwarded with `--verbose`): `.temp/task105/phase1/{iq1s_core,
iq1s_parallel2, iq1s_parallel4, iq2xxs_core, iq1s_dspark, iq1s_vision}.result.json`
and `.service.log`; combined `summary_iq1s.json`, `summary_iq2xxs.json`,
`summary_flags.json`; guard JSONs above.  The service log for core shows the
`received signal 21` graceful path and the debug `sent STOP` line.

## What remains / non-claims

- **Long-context**: only short prompts with `--max-context 32768` were used.
  No 32K-length prompt and no 1M context test; `1M` may not be supported by the
  current engine/model set and was not attempted.
- **Quality/parity**: no PPL, accuracy, KLD, tool-accuracy corpus, or
  token-for-token parity run against the Strata CLI/upstream reference.  The
  outputs above are smoke examples, not quality results.
- **DSpark+vision joint**, **IQ2_XXS+DSpark**, DSpark speed/acceptance and
  vision image HTTP path are unvalidated.
- **No Anthropic `/v1/messages`**, no image content parts, no Responses API,
  no logprobs/logit_bias (phase-0 explicit 501/400 paths unchanged).
- **No throughput/latency matrix**: outputs were capped at 8–160 tokens;
  startup times are cache-dependent single observations.
- **No Windows Service/Job Object packaging** yet; graceful shutdown and
  restart were tested, hard parent death was not.
- No vendored upstream engine file or NInfer Qwen default/route changed.

## Phase-2 next gates (token free)

1. Anthropic `/v1/messages` (text/tools/stream/error shapes) with mock and real
   engine parity; vision HTTP `image_url` -> DSI1/GENI (Pillow) with a real
   image probe, load/cleanup and image history; CPU tests first.
2. Error/timeout/load hardening: slow-client body timeouts, queue limits,
   max-concurrency under load, cancellation at prefill/decode, engine restart
   loops, graceful shutdown with queued requests.
3. Long-context and quality/parity token reservation: 32K prompt over HTTP;
   decide 1M feasibility from engine/model limits; fixed seeds/golden outputs
   against official CLI/upstream; a declared metric (e.g. PPL/accuracy or
   tool-accuracy) before calling it parity.
4. Joint components: DSpark+vision, IQ2_XXS+DSpark; record accepted drafts,
   memory, output IDs; no speed claim from one run.
