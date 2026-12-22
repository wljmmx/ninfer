# Throughput sampling and field semantics (task 62)

Status: backend/API implemented and built (task62 `e8cadc5e7`); console.html wired by release-final
(ledger §312; top cards primary 30 s wall avg, 15/5 s/cumulative, 5 s band = 1 s min–max,
last-completed active-work line; 30 s and 5 s chart series separately labelled).
This document is the field-semantics reference for the console chart/HTML audit (task 63).

## Two different quantities

1. **Service interval wall average** — what `throughput | ...` and the console aggregate
   `decode`/`prefill` cards historically showed. It is a token delta divided by the *wall time of
   the reporting interval*, including idle, queue wait, prefill time during which no decode tokens
   commit, and work for other concurrent requests. It is not the speed of one request's active
   model work.
2. **Request active-work speed** — what the per-request `req#... done` line reports. For one
   request it divides by that request's active prefill/decode seconds only:
   `prefill = computed_prefill_tokens / prefill_seconds` and
   `decode = max(completion_tokens - 1, 0) / decode_seconds` (the first output token is produced by
   prefill and is excluded from decode).

A short prompt can therefore show ~170 tok/s in a 5 s service interval while its request-done line
says ~665 tok/s: the denominators differ. Neither number is wrong; they must not be compared as
the same quantity.

## Engine throughput line

`HttpServer::run_stats_reporter()` polls `service_->runtime_stats()` at
`logging.stats_interval_ms` (default 5000 ms) and forms `ThroughputReport` from the deltas of:

- `computed_prefill_tokens`: initial prompt tokens evaluated by prefill units/chunks. Reused
  checkpoint-prefix tokens and replay recomputation are excluded (replayed tokens are a separate
  counter). It is incremented when a prefill unit/chunk commits, so a 4096-token chunk produces a
  one-window burst: `4096 / 5 = 819 tok/s`; two chunks in the same window = 1638; three = 2458.
  These jumps are sampling/commit granularity, not per-token speed changing.
- `committed_decode_tokens`: tokens committed by decode rounds; the first token from prefill is
  excluded. `decode_rounds` counts batch executions; `decode_row_rounds` sums their batch sizes.
  Decode interval rates vary with batch width, prefill interleaving, pauses/replays and idle time
  in the denominator.

The human line keeps the legacy numeric prefix and appends an explicit basis suffix (task 62):

```
throughput | 5.0s | prefill 819.2 tok/s (4,096 tok) | decode ... | ... | basis interval-wall (idle included)
```

`render_throughput` suppresses idle intervals; the pretty log does not print the irregular shutdown
tail. JSONL `throughput` records include the final partial interval with `final_interval: true`.

### JSONL `throughput` record fields (existing raw fields retained)

- `interval_seconds`: actual wall time between snapshots (not a fixed claim of 5 s).
- `tokens.computed_prefill`, `tokens.committed_decode`: raw deltas.
- `throughput_tokens_per_second.prefill`, `.decode`: above deltas divided by `interval_seconds`.
- `rate_basis: "service_interval_wall"`, `idle_included: true`: task-62 basis labels.
- `final_interval`: true only on the shutdown partial record.
- `decode_batch.{rounds,row_rounds,average_size}`, `scheduler`, `host_work`, etc. are unchanged raw
  evidence.

## Console API (`/api/...engine...` payload `rate`)

The console `EngineCollector` polls `/monitor/snapshot` at 1 Hz and diffs the cumulative counters
from `engine.runtime`. All fields in `rate` are service-interval **wall** averages:

- `basis: "service_interval_wall"`, `idle_included: true`.
- Legacy 5 s window (kept): top-level `decode_tps`, `prefill_tps`, `window_seconds`, and `band`
  (`decode`/`prefill` = min/max of the per-second rates inside the window; this is a range, not a
  confidence interval). Values are suppressed until the sample span covers at least 80 % of 5 s.
- `rolling_15s`, `rolling_30s`: nested `{decode_tps, prefill_tps, window_seconds}` using the same
  time-window rule from the same existing 1 Hz samples (`window_seconds` is the actual covered
  span). Added in task 62; no extra polling or per-token work.
- `cumulative`: nested `{decode_tps, prefill_tps, window_seconds}` since the collector's first
  good sample (or last counter rollback/engine restart), i.e. total wall average since console
  attach. `window_seconds` is elapsed wall time; it resets when the engine counter rolls back.
- `decode_tps_1s`, `prefill_tps_1s`, `ttft_ms_1s` and `last_interval` remain per-1 Hz-step raw
  evidence.

Empty/error payloads now use the same shape (`empty_rate_payload()`).

## Request-completed event details

`ServiceObservations::done` already owns the settlement metrics and now publishes existing fields
(no new timers):

```
request_completed / request_cancelled:
  prompt_tokens, completion_tokens,
  prefill_seconds, decode_seconds, ttft_seconds, total_seconds, computed_prefill_tokens
```

The console request-done summary must compute:

- prefill active speed = `computed_prefill_tokens / prefill_seconds` (0/null when denominator is 0)
- decode active speed = `max(completion_tokens - 1, 0) / decode_seconds` (0/null when denominator is 0)

Use `first_token.ttft_seconds` for the per-request TTFT (already published); `total_seconds` is
the request's total wall. Do not sum per-request active speeds as service throughput.

## Console.html (owned by release-final; not modified by task 62 backend)

- Label top-level aggregate cards “5 s wall avg incl. idle”; use 15 s/30 s rolling as the primary
  number and cumulative as secondary; chart labels must distinguish 5 s vs 30 s wall averages.
- Add a last-completed-request line using the event fields above, with active prefill/decode tok/s
  and prompt/output/TTFT/total.
- Keep per-second band labeled “1s min–max”, not a confidence band.

## Evidence examples (q4native, 2026-12-22 task-60 runs)

- `t60_c4_vision_220.err`: 5 s service line `prefill 29.9 tok/s (150 tok) | decode 51.4 tok/s
  (258 tok)`, while nearby request-done lines say prefill 197–246 tok/s, decode ~69 tok/s.
- 4096-token chunks in a 5 s window produce 819/1638/2458 tok/s interval readings; 15–30 s
  rolling/cumulative or the request-done active values are the honest comparison figures.
