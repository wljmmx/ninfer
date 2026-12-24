# DSV41 safe context ladder, memory headroom and guard settings (task-106)

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-106`, owner `dsv41-service`.
Status: **memory-safe context ladder completed through 1M actual prompt;
watchdog never triggered; GPU token released; no service/engine process
remains.**  No vendored engine file, NInfer default or R artifact changed.

Environment: RTX 4090 24,564 MiB, 65,220 MiB RAM, Windows desktop, R: drive;
IQ1_S official set, `--dspark off --vision off`, `--parallel 1` unless noted,
`--max-context` as listed.  Engine exe hash
`5CE38777924A3C6E14122E0FE62B4EFCAA6B8D52DD9BC3EBE45F34DAB187BA22`
(0.1.90 build 715c2c3b1), service code from `8d747412a` plus this task's
memory-guard tool/doc.

## Method

- **Config ladder**: start the real service at each `--max-context`
  (32K, 64K, 128K, 256K, 512K, 1M), wait READY, `/health` + `/v1/models`,
  one short chat (`max_tokens=16`, thinking off), graceful shutdown.  This
  measures startup/load memory and confirms the context setting is accepted.
- **Actual-prompt ladder**: for each context N, start a fresh service with
  `--max-context N`, then POST one completion at `/v1/completions` with an
  explicit token-id prompt of `N - 4 - 64` tokens (`max_tokens=4`,
  `temperature=0`, thinking not applicable) and wait for DONE.  The prompt is
  a synthetic repeated "The quick brown fox..." token sequence followed by
  `Question: What is 2+2? Answer with one number.` built with the official
  GGUF tokenizer.  This is an actual near-limit prefill token sequence, not
  a chat template prompt; generated text is not a quality result.
- **Watchdog**: `tools/memory_guard.py` (committed with this task; same code
  as the `.temp/task105/context_watch.py` used in the runs) samples every
  250 ms: Windows available physical RAM, available commit (commit limit -
  committed), NVIDIA free VRAM/used, whole child tree RSS and process commit
  (psutil `pagefile`), and R: free space.  It kills the entire tree if any
  floor is crossed.  No run crossed a floor; `killed=False` in every guard
  JSON.
- **Guard thresholds used**: start available RAM >= 16,000 MiB; kill if
  available RAM < 6,000 MiB, commit available < 8,000 MiB, VRAM free < 64
  MiB, tree RSS > 40,000 MiB, or tree commit > 50,000 MiB; total step timeout
  300 s (config), 900–3,600 s (actual ladder), 1,200–1,800 s (concurrency).
- All runs under `.temp/qsa_stream/bench_mutex.py`; no other GPU job running.

## Config ladder (startup + short chat)

| `--max-context` | wall s | min avail MiB | min commit avail MiB | min VRAM free MiB | peak tree RSS MiB | peak tree commit MiB | short chat |
|---:|---:|---:|---:|---:|---:|---:|---|
| 32,768 | 18.4 | 32,844.0 | 28,673.5 | 271 | 14,917.6 | 43,281.3 | 200 `Hello!` |
| 65,536 | 13.3 | 31,737.9 | 27,384.3 | 274 | 15,743.1 | 45,157.9 | 200 `Hello!` |
| 131,072 | 13.0 | 31,300.6 | 26,787.4 | 272 | 16,127.8 | 45,782.7 | 200 `Hello!` |
| 262,144 | 12.7 | 32,778.4 | 29,293.1 | 320 | 14,971.6 | 43,288.2 | 200 `Hello!` |
| 524,288 | 13.4 | 31,151.8 | 26,764.7 | 284 | 16,267.2 | 45,775.2 | 200 `Hello!` |
| 1,048,576 | 13.0 | 31,830.8 | 28,060.2 | 328 | 15,383.9 | 45,172.4 | 200 `Hello!` |

All six configs reached health 200 and shut down 0; memory is dominated by
the model/RAM store, not by context capacity at startup.

## Actual near-limit prompt ladder

Target prompt = N − 68 tokens; `max_tokens=4`.

| `--max-context` | prompt tokens | completion / finish | HTTP s | prefill ms | prefill tok/s | min avail MiB | min commit avail MiB | min VRAM free MiB | peak tree RSS MiB | peak tree commit MiB | step wall s |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 32,700 | 1 / stop | 20.57 | 20,549.6 | 1,591.3 | 39,686.1 | 40,351.2 | 186 | 8,065.9 | 32,890.2 | 31.4 |
| 65,536 | 65,468 | 1 / stop | 35.08 | 35,058.4 | 1,867.4 | 38,411.3 | 37,936.7 | 202 | 9,295.6 | 35,403.4 | 45.9 |
| 131,072 | 131,004 | 1 / stop | 68.72 | 68,660.2 | 1,908.0 | 37,400.6 | 37,193.8 | 187 | 9,701.8 | 36,029.2 | 79.5 |
| 262,144 | 262,076 | 1 / stop | 181.72 | 181,616.5 | 1,443.0 | 37,496.5 | 36,613.9 | 251 | 10,011.7 | 36,052.6 | 192.7 |
| 524,288 | 524,220 | 1 / stop | 313.78 | 313,644.8 | 1,671.4 | 37,104.3 | 35,963.0 | **169** | 10,216.3 | 35,412.4 | 324.7 |
| 1,048,576 | **1,048,508** | 4 / length | **964.1** | 962,912.1 | 1,088.9 | 35,072.8 | 32,842.7 | 185 | 12,464.5 | 39,215.3 | 975.3 |

All actual requests were HTTP 200; no guard fired.  32K–512K returned empty
text with finish `stop` (immediate EOS on this raw completion prompt); 1M
returned `\n\n# Answer:\n` with `finish_reason=length` because `max_tokens=4`
was exhausted.  These are memory/prefill results, not quality results.  The
1M prefill took ~16 minutes; memory was safe, latency is the practical limit.

## Concurrency at near-32K prompts (parallel=2/4/8)

Each request used a 32,700-token `/v1/completions` prompt (`max_tokens=4`);
service `--max-context 32768 --parallel N`; all requests launched together.

| parallel | HTTP results | batch s | min avail MiB | min commit avail MiB | min VRAM free MiB | peak tree RSS MiB | peak tree commit MiB | guard |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 4 | 4/4 × 200 | 94.57 | 31,479.9 | 29,074.3 | 209 | 15,000.1 | 44,209.2 | pass |
| 8 | 8/8 × 200 | 246.96 | 27,609.4 | 23,930.3 | 269 | 18,123.3 | 48,670.2 | pass |

(Phase-1/2 also validated parallel 2/4 short chats, 8 queued clients on
parallel 2, and parallel=4 short conversations; this table adds near-limit
32K prompts to 4 and 8 conversations.)

## Findings and recommendations

### Safe max context

- **Memory-safe maximum verified on this host: 1,048,576 tokens** (the model's
  declared `deepseek41.context_length`), with an actual HTTP prompt of
  **1,048,508 tokens** and `max_tokens=4` completing.  This is an actual prompt
  through the service's OpenAI endpoint, not just a startup config; prefill
  completed and the response reached DONE (`finish=length` at 4 tokens).
- User-visible chat budget is smaller than the engine window by the rendered
  template and the completion reserve.  Measured template overhead for a
  single "hi" user turn (IQ1_S GGUF template, thinking off / default thinking
  on): **4 / 30 tokens**; a short tool-schema example added ~260 tokens.
  Therefore with the service's default `max_tokens=1024` and thinking on,
  budget roughly `max_context − template − 1024` (about **1,047,522** at
  1M for a minimal chat; subtract more for real system/tools/history).
  An exact 1M-token **chat** request was not run; the measured 1M actual
  prompt was `/v1/completions` token ids.  Treat the 1M chat budget as
  conservative arithmetic, not a separately measured chat result.
- **Recommended default: keep `--max-context 32768`** (service default).  It
  is the right interactive default on this host: a near-limit 32K prompt
  prefills in ~20 s and the guard has broad host headroom.  Use 64K–128K for
  longer interactive work (~35–69 s prefill), 256K–512K for batch jobs
  (~3–5 min), and 1M only when a ~15–16 min prefill is acceptable.  Memory is
  not the reason to avoid 1M; latency is.
- No context length reduced host headroom in the guard data: the lowest
  available RAM was 35,072.8 MiB (1M actual), the lowest commit available was
  32,842.7 MiB (1M actual), and the lowest free VRAM was 169 MiB (512K
  actual).  Peak tree commit was 39,215.3 MiB at 1M actual; peak tree RSS
  12,464.5 MiB.
- **VRAM is the tightest resource at every tested context**: only 169–328 MiB
  of nvidia-smi free memory remained during load/requests; context growth did
  not increase it.  Do not run other GPU workloads beside this service; the
  guard VRAM floor is the relevant safety limit (see below).

### Safe concurrency

- **Verified up to 8 concurrent near-32K conversations at `--parallel 8`**
  (8/8 HTTP 200, batch 246.96 s); memory stayed within guard, peak tree
  commit was **48,670.2 MiB**, and available RAM was still 27.6 GiB.
  Task-107 later showed that the 50,000 MiB tree-commit cap is not an
  exhaustion proxy (normal multi-request workloads reach ~60 GiB tree commit
  while host available RAM/commit remain above 17/12 GiB).  **The highest
  concurrency tested is 8; 4 is the conservative recommended operating point,
  default remains `--parallel 1`**.  Do not set parallel above 8 on this
  host without a new gate; higher concurrency/very long contexts were not
  tested.
- For short prompts, 8 queued clients on `--parallel 2` was already validated
  in phase 2 (all 200).  Queue limits: `--max-queued 64`,
  `--queue-timeout 300 s` (service defaults).

### Guard / default settings to ship

- Service defaults unchanged: `--max-context 32768`, `--parallel 1`,
  `--dspark off`, `--vision off`, `--max-queued 64`,
  `--queue-timeout 300 s`.  Long-context operators opt in explicitly.
- External watchdog: use `apps/strata-dsv41-service/tools/memory_guard.py`
  around the service CLI (or your service manager).  Recommended for this
  host: start floor 16,000 MiB available; kill floors **available RAM 6,000
  MiB, commit available 8,000 MiB, VRAM free 64–128 MiB**; tree RSS
  40,000 MiB, tree commit 65,000 MiB (task-107 revision; 50,000 proved too
  strict for normal multi-request warming); poll 250 ms.  The measurement runs used
  the 64 MiB VRAM floor and all passed; observed minimum was 169 MiB, so
  128 MiB is a reasonable stricter production floor.  Keep a guard for
  contexts above 128K and for any parallel >1.  Host available-RAM / commit
  floors are the primary exhaustion guards; see
  [dsv41-task107-production-validation.md](dsv41-task107-production-validation.md)
  for the task-107 threshold finding.
- DSpark adds ~7.23 GiB host RAM (and vision adds ~319 MiB VRAM when loaded);
  this ladder was run with both off.  Re-run the guard gates before using
  1M context or concurrency 4–8 together with DSpark/vision.

## Evidence

Scripts (ignored): `.temp/task105/context_watch.py` (copy shipped as
`apps/strata-dsv41-service/tools/memory_guard.py`), `context_step.py`,
`context_run.py`, `context_parallel.py`.
Results: `.temp/task105/context_ladder/summary_config.json`,
`summary_actual.json`, per-context `ctx_*_config.watch.json`,
`ctx_*_actual.watch.json`, `ctx_*_actual.result.json`;
concurrency `ctx_parallel4_32768.*` and `ctx_parallel8_32768.*`; guard logs
`parallel4_32k.watch.json`, `parallel8_32k.watch.json`.
All watch JSONs report `killed=false`, rc 0; no strata-dsv41 process remains.
No default/R/vendor changes were made.

## Non-claims / task-107 follow-ups

- This is memory/prefill, not quality: the raw completion prompts returned
  EOS immediately at 32K–512K and a 4-token partial answer at 1M; no quality
  or chat parity at 1M was measured.
- 1M chat (vs `/v1/completions` token-id prompt), 1M DSpark/vision, >8
  concurrency, >8 concurrent full-context prompts, and long soak were not
  tested.  No Windows Service/Job Object/packaged release yet.
- Still open for task-107: corpus quality/parity, SLA/latency distributions,
  sustained load/soak, slow-client/backpressure, crash/restart with long
  in-flight requests, metrics coverage, packaging, and Anthropic/vision
  conformance gaps.
