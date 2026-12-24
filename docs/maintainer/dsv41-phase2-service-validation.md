# DSV41 standalone service: phase-2 feature, long-context and parity validation

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-105`, owner `dsv41-service`.
Status: **phase-2 CPU implementation + GPU smoke gates passed; GPU token
released; no service/engine process remains.**  This is not a full quality,
1M-token, soak, SLA or release-packaging qualification.  No file under
`engines/strata-dsv41/` changed; no NInfer/DSV41 default or R artifact changed.

Code under test: `f810c51f8` (Anthropic messages, vision HTTP, queue limits),
on top of `7b3017f28` (phase-1 records), `4b0b87cc8` (engine console process
group), and the phase-0 commits.  Engine exe: 29,425,152 B, SHA-256
`5CE38777924A3C6E14122E0FE62B4EFCAA6B8D52DD9BC3EBE45F34DAB187BA22`.
Python env: `regex==2026.9.10`, `jinja2==3.1.6`, `pillow==13.0.0`.

All GPU runs were under `.temp/qsa_stream/bench_mutex.py` with
`.temp/qsa_stream/bench_guard.py`; no other GPU job was running.

## Guard records

| Run | Guard floors (kill/start MiB) | rc | killed | min free MiB | elapsed s |
|---|---|---:|---|---:|---:|
| phase2a: extras + joint + IQ2_XXS+DSpark + 8-load | 8000 / 16000 | 0 | false | 17019.2 | 113.6 |
| phase2b: extras rerun (fixed Anthropic system prompt) | 8000 / 16000 | 0 | false | 17576.8 | 39.0 |
| phase2c: DSpark+vision joint rerun | 8000 / 16000 | 0 | false | 15460.7 | 40.5 |
| near-32K prompt | 8000 / 16000 | 0 | false | 31700.6 | 39.5 |
| greedy parity vs direct `--serve` | 8000 / 16000 | 0 | false | 25188.0 | 28.5 |
| 1M-context config startup | 6000 / 16000 | 0 | false | 32566.5 | 12.5 |

Guard JSONs: `.temp/task105/phase2/guard_phase2a.json`,
`phase2b/guard_extras.json`, `phase2c/guard_joint.json`,
`phase2_long/guard_long32k.json`, `phase2_parity2/guard_parity.json`,
`phase2_1m/guard_1m.json`.  After all runs `nvidia-smi` showed ~1.0 GiB used
and `tasklist` found no `strata-dsv41.exe`.

## What changed in code (CPU)

- **Anthropic `/v1/messages`** (`anthropic_api.py` + `server.py`):
  - system + user/assistant messages, text blocks, thinking blocks,
    assistant `tool_use`, user `tool_result` with text content;
  - Anthropic `tools` (`input_schema`) -> template tools (`auto`/`none`
    only); tool_use output blocks; named/required choices rejected;
  - Anthropic `thinking` disabled/enabled mapping, stop_sequences,
    temperature/top_p/top_k, text and `event:`/`data:` SSE
    (`message_start`, `content_block_start/delta/stop`, `message_delta`,
    `message_stop`, `ping`, `error`);
  - Anthropic error envelope + `request-id`, and
    `POST /v1/messages/count_tokens` returning `{"input_tokens": N}`.
  - Thinking blocks carry an empty `signature` (not cryptographic); images
    and `any`/named `tool_choice` on this endpoint remain rejected.
- **OpenAI vision HTTP** (`vision.py` + `chat.py` + `engine.py` +
  `server.py`): with `--mmproj`, user content `image_url` (data: base64 or
  http(s), 16 MiB cap, 15 s fetch timeout) is decoded by Pillow (EXIF
  upright, transparency flattened), resized using the upstream patch-14 /
  merge-3 / <=1024-token geometry, and the template's
  `<｜deepseek_image｜>` placeholder is expanded to the tower's token span.
  The per-request DSI1 file is submitted through `GENI` (single and multi
  rid forms) and removed in a `finally` after DONE/ERR/cancel.  New
  `--vision-tmp-dir` (no whitespace) and `pillow==13.0.0` in requirements.
  Without `--mmproj`, image parts remain 400 `vision_not_supported`.
- **Bounded queues**: `--max-queued` (default 64) and `--queue-timeout`
  (default 300 s, 0 disables) make waiting requests fail with 503 instead of
  queueing forever; tested in `test_engine.py`.
- Services still reject (never silently ignore): OpenAI Responses,
  logprobs/logit_bias/n>1/batch/response_format other than text,
  `tool_choice=required|named`, `parallel_tool_calls=false`, non-zero
  penalties, grammar constraints.  Vision is still user-message only at
  HTTP; Anthropic image blocks are not supported.
- Tests: **75 tests OK** in the service venv with `regex`/`jinja2`/Pillow:
  new Anthropic tests (nonstream/stream text, thinking, tools, history,
  count_tokens, error shapes), vision tests (geometry, DSI1, GENI path,
  clean-up, invalid image, no-mmproj rejection), queue timeout, plus prior
  supervisor/HTTP/real-GGUF tests.  No test invokes CUDA.
  Log `.temp/task105_tests_phase2_final.log`.

## GPU results

### Anthropic over real engine (IQ1_S + mmproj; phase2b extras, startup 8.21 s)

All responses 200 except none; SSE terminated by `message_stop` (not
`[DONE]`); `request-id` present.

| Test | Observed |
|---|---|
| non-stream text, thinking disabled | `content=[{"type":"text","text":"Hello!"}]`, `stop_reason=end_turn` |
| non-stream thinking | thinking `We need answer briefly. 2+2=4. Need maybe just "4."`, text `4.`, stop `end_turn` |
| tools (system top-level) | text block + `tool_use get_weather input {"city":"Paris"}`, stop `tool_use` |
| SSE text | blocks `[text]`, text `1 2 3 4 5`, stop `end_turn`, 14 events |
| SSE thinking | blocks `[thinking,text]`, thinking `We need answer briefly. 3+3=6. Need maybe just "6".`, text `6`, stop `end_turn`, 26 events |
| count_tokens | 200 `{"input_tokens": 31}` |

(An initial phase2a extras run put a `system` role inside `messages` and got
the correct 400 `messages[0].role must be 'user' or 'assistant'`; the runner
was fixed to use top-level `system` and rerun as phase2b/phase2c.)

### OpenAI vision HTTP (IQ1_S + mmproj)

`POST /v1/chat/completions` with a task99 84x84 red/blue/white PNG as a
`data:image/png;base64,...` user image block plus the prompt "What is the
color of the upper half of this image? Answer:" and thinking disabled:

- 200; content **`Red`**; finish `stop`; usage prompt 27 / completion 2;
  request 2.54 s.  The engine log shows `vision=yes`, the 32-block 319 MiB
  tower, and the server log shows a `GENI` path with DSI1 cleanup (CPU tests
  assert the DSI1 header/size and that the temp dir is empty after the
  request).

### DSpark + vision joint (IQ1_S, both flags; phase2c, startup 9.26 s)

Engine log: `dspark=yes vision=yes`, `DSpark experts (7.23 GB) ...`, vision
tower; health 200; the same Anthropic text/thinking/tools/SSE suite passed
and the vision image request returned **`Red`** (200, finish stop, 27/2
usage).  Tools returned `tool_use get_weather {"city":"Paris"}`.  Graceful
shutdown exit 0 in 3.1 s; no orphan.

### IQ2_XXS + DSpark (phase2a, startup 14.97 s)

Engine log `dspark=yes` + DSpark experts; health 200; non-stream chat
`Hello! How can I help you today?` finish `stop`; SSE chat text
`1 2 3 4 5` finish `stop`; shutdown exit 0; no orphan.

### Concurrent load (IQ1_S, parallel=2, 8 clients; phase2a)

Eight simultaneous `/v1/chat/completions` requests (max_tokens 8, thinking
off, temperature 0) with two engine slots and bounded queue: all **8/8** HTTP
200, finish `stop`, contents `OK 0`, `OK number 1`, `OK number 2`, `OK 3`,
`OK number 4`, `OK number 5`, `OK number 6`, `OK 7`; wall 6.65 s; after load
in-flight 0, engine ready 1.  This is a smoke load, not a latency/SLA
benchmark.

### Near-32K context over HTTP (IQ1_S, `--max-context 32768`; phase2_long)

Built with the real GGUF template/tokenizer: a synthetic repeated
"The quick brown fox jumps over the lazy dog." filler + "What is 2+2?" gave
**29,999 prompt tokens** (134,958 user chars).  Service startup 12.73 s;
`POST /v1/chat/completions` (max_tokens 4, temperature 0, thinking off):
**HTTP 200 in 19.92 s**, content **`4`**, finish `stop`, usage prompt
29,999 / completion 2 / total 30,001; `timings.prompt_ms=19373.6`
(`prompt_per_second=1548.45`), completion 525.9 ms for 2 tokens.  A short
follow-up chat returned `OK` (200, 2.65 s) after the long request; shutdown
exit 0 in 2.65 s; no orphan.  This is a near-limit synthetic prompt, not a
natural-language quality/long-context benchmark; dynamic memory was not
profiled beyond the guard (min free 31,700.6 MiB).

### 1M context configuration probe (phase2_1m; **not a 1M-token prompt**)

Model GGUF declares `deepseek41.context_length=1048576`; starting the
service with `--max-context 1048576` reached health 200 in 7.43 s and the
engine INFO reported `context=1048576 kv=fp4 kv_resident=1048576`.  A short
chat under that configuration returned 200 `Hello!`; graceful shutdown exit
0 in 2.3 s; no orphan.  (Task-106 later measured an actual 1,048,508-token
HTTP `/v1/completions` prompt at 1M under a multi-resource watchdog; see
[dsv41-context-and-memory-guard.md](dsv41-context-and-memory-guard.md).)  **No 1M-token prompt/prefill/decode was attempted in this phase-2 run**,
and no claim is made about its memory, SSD, latency or correctness.  The
near-32K gate above is the only measured long-context prefill.

### Greedy token/text parity vs direct upstream `--serve`

Reference: same executable, same IQ1_S model/Engram, `--dspark off --vision
off --max-context 32768 --serve`, same prompt token IDs rendered by the
same GGUF template/tokenizer, greedy temperature 0, thinking off.  Service
used HTTP `/v1/chat/completions` with the same prompt/messages and
`temperature=0`, `enable_thinking=false`.

| Prompt | service prompt/comp | reference comp | service text | reference text | finish |
|---|---|---|---|---|---|
| `The capital of France is` | 9 / 3 | 3 | `Paris.` | `Paris.` | stop (DONE `stop`) |
| `List the first five prime numbers, separated by commas.` | 15 / 14 | 14 | `2, 3, 5, 7, 11` | `2, 3, 5, 7, 11` | stop (DONE `stop`) |

**2/2 exact text, token count and finish-reason match**; reference load
6.89 s.  This is a small greedy smoke parity check, **not** a quality metric:
no PPL, accuracy, KLD, broad corpus, sampling distribution or long-context
parity was measured.

## Residual gaps / non-claims

1. **Quality/parity is not full.**  Only two short greedy prompts matched
   direct `--serve`; no corpus-level accuracy/PPL/KLD, no logprobs, no
   stochastic-distribution check, no quality baseline for IQ2_XXS/DSpark/
   vision.  Do not call this model quality qualified.
2. **1M is config + short chat only.**  The declared 1M context is accepted
   at startup and works for a short request; no 1M-token prompt, prefill,
   memory/SSD/latency, or 1M-context correctness result.  32K was measured
   with a synthetic near-limit prompt (29,999 tokens) and a 2-completion-token
   answer, not natural-text quality.
3. **Production packaging/SLA not stress-tested.**  No Windows Service/Job
   Object for hard parent death, no package/wheel/versioned release, no
   sustained soak, latency p50/p95/SLA, slow-client body timeout stress,
   multi-hour memory drift, restart storm/backoff policy under repeated
   crashes, or multiple-service supervision.  Queue limits exist and are
   unit-tested; load was 8 clients on parallel 2 for 6.65 s.
4. **Anthropic limitations:** thinking signatures are empty placeholders;
   image blocks are rejected; `tool_choice` any/tool, redacted thinking and
   Anthropic's exact extended-thinking semantics are not implemented.
   Anthropic error/status mapping is a close adapter, not an exhaustive
   official SDK conformance suite.
5. **Vision limitations:** OpenAI user-message `image_url` only (base64 data
   or http(s)); Anthropic image blocks and multi-turn image history not
   qualified; remote URL fetching has SSRF/availability implications; DSpark
   acceptance/speed not measured; only one synthetic 84x84 image smoke was
   run.  Pillow is now a runtime requirement.
6. **DSpark/vision defaults remain off**, and no speed/throughput claim is
   made from these single-session runs; SSD-streaming/host cache still
   dominates.
7. **Service boundary:** standalone only; `ninfer-serve` unchanged and no
   combined port/route.  `--model`/DSpark/vision flags remain operator
   configuration; no default recipe/R changes.

## Evidence paths

- New code/tests commit `f810c51f8`; phase-1 record commit `7b3017f28`;
  phase-0 commits in the task history.
- `.temp/task105/phase2/summary_all.json` (phase2a joint/IQ2+DSpark/load),
  `phase2b/summary_extras.json` (fixed extras/Anthropic/vision),
  `phase2c/summary_joint.json` (DSpark+vision joint rerun),
  `phase2_long/summary_long32k.json`, `phase2_parity2/summary_parity.json`,
  `phase2_1m/summary_1m.json`; per-run `*.result.json` and `*.service.log`
  in the same directories; guard JSONs listed above.
- Phase-2 GPU commands: Python `.temp/task105/phase2_runner.py --suite all`
  (then `--suite joint`), `phase2_long.py`, `phase2_parity.py`,
  `phase2_1m.py`, each wrapped in `bench_mutex.py` + `bench_guard.py` with
  the floors in the table.

## Next (if productionization continues)

- Define and run a real quality metric on an agreed corpus (PPL/accuracy or
  tool-call accuracy) and a broader direct-serve parity set across quant
  variants, with fixed seeds; decide whether 1M prompt feasibility is worth a
  multi-minute/host-memory gate.
- Package as a versioned release with Windows service/Job Object, log
  rotation, healthcheck, config validation and a small deployment example;
  run a soak/SLA/latency matrix and slow-client/backpressure tests.
- Consider Anthropic image blocks via the existing vision pipeline, thinking
  signature semantics, and any remaining OpenAI Responses/logprobs surfaces
  only if a concrete client requires them.
