# DSV41 service task-107: quality/parity, SLA, crash, DSpark and packaging validation

Date: 2026-12-24 (Asia/Hong_Kong). Task: `task-107`, owner `dsv41-service`.
Status: **task-107 validation completed; token released; no service/engine
process remains.**  This closes the requested production-hardening evidence
for this session, with the explicit non-claims below.  No file under
`engines/strata-dsv41/` and no NInfer default/R artifact was changed.

Environment: RTX 4090 24,564 MiB, 65,220 MiB RAM, Windows desktop, IQ1_S
official set; service `max-context 32768`, `parallel 1`, `dspark/vision off`
unless stated.  All GPU runs used the shared `bench_mutex` and the
multi-resource watchdog (`tools/memory_guard.py`; same code as the task-106
`.temp/task105/context_watch.py`).  Guard thresholds used for these runs:
start available >= 16,000 MiB; kill available RAM < 6,000 MiB, commit
available < 8,000 MiB, VRAM free < 64 MiB, tree RSS > 40,000 MiB, tree commit
> 65,000 MiB; poll 250 ms.

## Code and packaging changes in this task

- **Windows Job Object** (`strata_dsv41_service/winjob.py`, wired in
  `engine.py`): the engine is assigned to a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
  job when spawned, so a hard service crash/death also terminates the engine
  (the service already sent `QUIT` gracefully).  `tests/test_winjob.py`
  verifies closing the last job handle kills a sleeping child.  An
  end-to-end fake-engine smoke also passed: hard-killing the wrapper process
  (pid 16068, `taskkill /F`, no `/T`) left the engine pid 67848 dead within
  2 s (`.temp/task105/job_service_smoke.py`).
- **Client timeout** `--client-timeout` (default 60 s) used for the HTTP
  socket read/write timeout; a stalled partial body cannot hold a worker
  forever.
- **Reliability tests**: oversized body -> 413 and service recovery; slow
  partial body -> socket timeout/close and next request OK; queue-timeout ->
  HTTP 503 then recovery; all CPU/fake-engine.
- **Packaging**: `pyproject.toml` (setuptools) with console script
  `strata-dsv41-service`; wheel built as
  `strata_dsv41_service-0.1.0-py3-none-any.whl` (75,726 B, SHA-256
  `D49964DFFB1A9BB1D0F6C2064A9AF1A5525DC79D73F26ACE903F985D177A1D10`),
  installed `--no-deps` in a throwaway venv and entry-point version verified;
  wheel contains the tokenizer/engine notice files.  Wheel copy is evidence
  under `.temp/task107/` (binary not committed).
- **Guard defaults revised** after the task-107 memory observation below:
  `tools/memory_guard.py` now defaults to VRAM floor 128 MiB, tree RSS
  40,000 MiB, tree commit 65,000 MiB (plus host floors 6/8 GiB and start
  16 GiB).  README/task-106 report carry the revision.
- Service unit tests: **79 tests OK** in the service venv (new winjob,
  slow-client, oversized-body and HTTP queue-backpressure tests included).
  No CUDA is needed for this suite.

## Quality / parity

Nine short greedy prompts (thinking disabled, `temperature=0`, same messages
and prompt token IDs built with the official GGUF template/tokenizer) were
run through the service HTTP `/v1/chat/completions` and through a fresh
direct upstream `strata-dsv41.exe --serve` process, then compared.

- **Parity: 9/9 exact text, 9/9 exact completion-token counts, 9/9 finish
  `stop`**; all service HTTP 200.
- **Strict expected-substring accuracy smoke: 8/9**.  The miss is
  `"What is the chemical symbol for water?"`: service and reference both
  output `H₂O` (U+2082), which is chemically correct but does not contain the
  ASCII expected string `H2O`.  Treat the smoke as 9/9 semantically only if
  Unicode normalization is applied; it is not a benchmark.
- Prompts covered capital facts, 7×8, 100−37, sqrt(81), days/week, largest
  planet, primes and the water formula.  Prompt/completion token counts
  matched the direct reference per prompt; reference load was 7.54 s.
- This is still **not full quality qualification**: no PPL/KLD/accuracy
  benchmark on a real corpus, no sampled-decoding distribution comparison,
  no safety/factual evaluation.  It is a 9-prompt greedy parity + smoke.

## SLA / soak

One service, `max_context=32768`, `parallel=1`, all requests HTTP 200.

- **Cold first** chat ("Reply with the single word OK."): 1.96 s, 11 prompt
  tokens, 2 completion tokens, finish stop, `predicted_per_second=7.21`
  (engine timing; includes startup/cache effects).
- **24 varied short prompts** (unique 18-word filler per request; 38–48
  prompt tokens, `max_tokens=16` -> all finish `length`): wall 32.1 s;
  latency **p50 1.07 s, p95 2.055 s, min 0.70 s, max 4.06 s, mean 1.34 s**.
  Early requests were 4.06/2.03/2.06/1.91/1.69 s; warm later requests were
  0.70–0.92 s.
- **24 repeated identical short prompts** (same text, prefix-cache hit):
  wall 2.81 s; p50 0.08 s, p95 0.134 s, max 1.0 s.  This is a prefix-reuse
  case, not a general SLA number.
- Memory during the varied run: min available RAM 17,370.2 MiB; min commit
  available 12,517.2 MiB; min VRAM free 230 MiB; peak tree RSS 27,893.5 MiB;
  peak tree commit 60,114.2 MiB.  Guard did not fire.
- Not measured: multi-hour soak, long-context SLA, multi-tenant fairness,
  p99, sustained GPU load, disk-cache-cold distribution.  Single-host,
  single-session samples only.

## Crash/restart with in-flight request

- A long streaming chat was opened and 510 SSE bytes were received; engine
  pid `60804` was killed with `taskkill /F` while the request was active.
- The API stream ended with an **error JSON event and `[DONE]`** (tail 140 B
  contained both); no silent hang.
- `/health` showed 503 during the outage; the supervisor recovered in
  **9.29 s** with new engine pid `68460`, `restarts=1`; the next chat returned
  200 `OK` finish stop.  No orphan process remained.
- (Earlier phase-1/2 tests already covered graceful `QUIT`/Ctrl+Break and
  normal restart; this adds the in-flight-engine-kill case.)

## DSpark speed/acceptance and long-context+DSpark

Single-session, one prompt ("Write a list of ten common animals, one per
line.", thinking off, temperature 0, max_tokens 64):

| arm | content tokens | engine predicted ms | predicted tok/s | draft accepted/offered |
|---|---:|---:|---:|---|
| no DSpark | 26 | 2,407.6 | **10.38** | — |
| DSpark | 25 | 2,667.1 | **9.00** | **15/17 (88.2%)** |

The two outputs listed the same kinds of animals in a different order (both
valid); one prompt is not a benchmark.  DSpark accepted 15 of 17 drafts on
this sample but was slower than the baseline in this single cold prompt.
Task-99's different prompt/earlier session measured DSpark faster; do not
generalise either single sample.

**Long-context+DSpark**: `--dspark` on, `--max-context 65536`, actual
`/v1/completions` prompt **65,464 tokens** (max_tokens 8): HTTP 200 in
**60.0 s**, prefill **59,978.1 ms / 1,091.5 tok/s**, completion 1, finish
`stop` (immediate EOS on the raw completion prompt), no drafts on that
turn.  Engine logs confirm `dspark=yes` and `DSpark experts (7.23 GB)`.
Guard: min avail 22,258.0 MiB, min commit avail 13,279.8 MiB, min VRAM 235
MiB, peak RSS 25,148.5 MiB, peak tree commit 58,780.7 MiB; no fire.

Not measured: DSpark multi-run acceptance/speed distribution, DSpark with
thinking/tools/long chat, DSpark+vision at 64K, or DSpark at 1M.

## Guard calibration finding (important revision)

Two task-107 quality runs were stopped by the previously recommended
**tree-commit cap**, not by host exhaustion:

- at tree commit 50,880 MiB with available RAM 28,113 MiB, commit available
  20,979 MiB, VRAM free 231 MiB;
- at tree commit 59,040 MiB with available RAM 23,337 MiB, commit available
  13,495 MiB, VRAM free 221 MiB.

Tree commit grows as the engine's RAM expert store warms under several
various prompts (to ~60 GiB), while host available RAM and commit remain
healthy.  Therefore **tree commit/RSS caps are secondary safety bounds, not
an exhaustion proxy; host available-RAM/commit and VRAM floors are the
primary guards**.  After raising the tree-commit cap to 65,000 MiB (and
keeping RSS 40,000 MiB, host 6/8 GiB, VRAM 64/128 floors), the quality/SLA
runs completed at peaks ~60.1 GiB tree commit with min host available
17.4 GiB and min commit available 12.5 GiB.  README, task-106 report and
`memory_guard.py` defaults were revised accordingly.  Task-106's concurrency
result (8×32K passed) stands; its "50 GiB commit cap" wording is superseded
by the task-107 finding — the highest tested concurrency is 8, with 4 as the
conservative recommended operating point and default 1.

## Residual gaps / non-claims

- **Quality**: 9-prompt greedy parity and a 8/9 strict (9/9 semantic) tiny
  accuracy smoke only; no corpus PPL/KLD/accuracy/benchmark.  Not "model
  quality qualified".
- **SLA/soak**: 24 varied and 24 identical warm requests in one process;
  no multi-hour soak, sustained concurrent SLA, p99, cold-disk distribution
  or multi-tenant test.  Long-context latency is only the prefill ladder in
  task-106 and the 64K+DSpark one-shot above.
- **Crash/restart**: one in-flight engine-kill case; no repeated kill storm,
  disk/model-load failure injection.  The Job Object kill-on-close smoke
  passed with a fake engine (hard-killed wrapper -> engine died); the same
  hard-kill path was not repeated with the real GPU engine.
- **DSpark**: single 64-token prompt sample, no speed claim; one 64K prompt
  gate; no 1M+DSpark; acceptance/speed distribution not measured.
- **Packaging**: source wheel built/installed in a throwaway venv; no
  Windows Service (SCM) installer, signed artifact, published index,
  checksum manifest or automated service registration; Job Object only
  covers engine lifetime.  Version remains 0.1.0.
- **API gaps** remain: Anthropic thinking signatures placeholder, no
  Anthropic image blocks, no `tool_choice any|tool`, vision multi-turn not
  qualified, no OpenAI Responses/logprobs/logit_bias/grammar.  Defaults stay
  32K context, parallel 1, DSpark/vision off; 1M is an operator opt-in.

## Evidence

`apps/strata-dsv41-service/tools/memory_guard.py` + `requirements-guard.txt`;
`pyproject.toml`; `strata_dsv41_service/winjob.py`; new tests.
Ignored outputs: `.temp/task105/task107_quality/summary_quality.json` +
`guard_quality3.json` (and guard calibration kills `guard_quality.json`,
`guard_quality2.json`); `.temp/task105/task107_sla/summary_sla.json` +
`guard_sla.json`; `.temp/task105/task107_soak/summary_soak_crash.json` +
`guard_soak_crash.json`; `.temp/task105/task107_dspark/summary_dspark.json` +
`guard_dspark.json`; wheel in `.temp/task107/` (build log
`.temp/task107_package_build.log`).  No GPU job or `strata-dsv41.exe` process
left after the runs.
