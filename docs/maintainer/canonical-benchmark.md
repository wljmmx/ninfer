# Canonical no-env benchmark protocol (precision + q4native)

This file is the reference for the numbers quoted for the two delivery artifacts. It exists because
the three entry points measure different spans and the RTX 4090 on this box boosts in windows, so a
number without its command and its clock state is not comparable.

## 1. Binaries

Always rebuild the entry point you measure; a stale binary has produced two false regressions in this
campaign already.

```
cd <repo>
call <vcvars64.bat>
cmake --build build-win --target ninfer ninfer-perplexity ninfer-serve ninfer_bench -j 4
```

Expected outputs: `build-win/apps/ninfer.exe`, `build-win/apps/ninfer-perplexity.exe`,
`build-win/apps/ninfer-serve.exe`, `build-win/bench/ninfer_bench.exe`.

## 2. Artifacts

- precision / delivery (K-quant experts): `R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer`
- q4native (groupwise-int8 experts): `R:\model\qwen4_35b_a3b\_wtest\qwen4_35b_a3b_q4native.ninfer`

## 3. Semantics of each reported number

| entry point | number | what it measures |
|---|---|---|
| `ninfer_bench` `pp4096` | prefill tok/s | (prompt tokens) / (prefill GPU time), after one warmup iteration |
| `ninfer_bench` `tg128` | decode tok/s | 128 generated tokens at short context; excludes prefill |
| `ninfer` `summary prefill speed` | prefill tok/s | whole prompt / prefill wall time, includes embed + first-token setup |
| `ninfer` `summary decode speed` | decode tok/s | generated tokens / decode wall time **at the prompt's context length** |
| `ninfer-serve` `[df] chunk tokens=N gpu=X ms` | per-chunk prefill | GPU time only for one chunk; excludes scheduling and the first token |

So for the same 4K prompt the same run reads: serve chunk sum > CLI prefill > bench pp4096 (serve
excludes the first token/embed, bench excludes warmup effects differently). And CLI/serve decode at a
4K context is lower than bench tg128 because attention cost grows with context.

## 4. Canonical commands (flags only, no environment variables)

Performance runs below deliberately set **no** `NINFER_*` environment variable. The K-quant artifact
auto-enables its host-leg prefill recipe from the artifact's expert encoding.

```
# precision, bench
build-win\bench\ninfer_bench.exe --weights <precision> -p 4096 -n 128 ^
  --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1

# q4native, bench
build-win\bench\ninfer_bench.exe --weights <q4native> -p 4096 -n 128 ^
  --kv-dtype fp8 --max-ctx 8192 -r 3 --warmup 1

# CLI, 4K prompt file (4022 tokens)
build-win\apps\ninfer.exe <artifact> --prompt (Get-Content .temp\p48\prompt_4k.txt -Raw) ^
  --max-new 64 --greedy --kv-dtype fp8 --max-context 8192

# serve, 4K prompt (fits the same flags)
build-win\apps\ninfer-serve.exe <artifact> --max-context 8192 --kv-dtype fp8 ^
  --port 18260 --host 127.0.0.1 --greedy --default-max-tokens 64 ^
  --log-level warning --no-prefix-reuse
# then one chat/completions POST with the 4K prompt and max_tokens=64
```

## 5. Gates (bit-exact, no env)

```
# 24-token ids (the 400-char audit-doc prompt)
build-win\apps\ninfer.exe <artifact> --prompt "<400-char prefix>" --max-new 24 --greedy ^
  --kv-dtype fp8 --max-context 1024 --print-token-ids

# perplexity
build-win\apps\ninfer-perplexity.exe <artifact> --text .temp\p48\ppl_text.txt ^
  --context 512 --stride 256 --kv-dtype fp8 --log-level warning
```

| artifact | 24-token ids | PPL |
|---|---|---|
| precision | `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471` | `overall 1441 2.645703 14.093349` |
| q4native | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13` | `overall 1441 2.642367 14.046418` |

Re-verified 2026-12-13 (round 15) on the rebuilt binaries.

## 5b. 128K capability smoke (no env)

Both artifacts still carry the 128K context target: with `--max-context 131072` the engine plans a
2217 MiB device KV (2048 pages) and keeps the expert pool at 21007 MiB (precision,
unslotted 5233/30720); both artifacts answer a prompt at that setting (2026-12-13 round 19). Decode
there is slower by design (attention grows with context): precision 54.7 tok/s, q4native 171.3 tok/s
on a short prompt.

## 6. Clock-window protocol (required)

The card boosts in windows: the same command measured 8-12% apart across sessions and occasionally
collapsed (prefill 5.6k -> 169 tok/s) when the clock stayed low. Therefore:

1. Run the measurement **twice back-to-back** and report the second run (the first warms the clock).
2. Before accepting a number, check `nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv` — a
   healthy window reads >2500 MHz under load.
3. Do not use nsys for absolute tokens/s (it perturbs the QSA leg by 10-35x); use it only for kernel
   attribution.
4. A/B comparisons must live in the same window (same process sequence); the warm `ninfer_bench`
   tg128 is the most stable judge (variance <1%).

## 7. Observed no-env numbers

Measured 2026-12-13 on the rebuilt binaries, one session (window includes a degraded segment; the
ranges below combine repeats):

| artifact | bench pp4096 | bench tg128 | CLI prefill (4K) | CLI decode (4K ctx) | serve prefill (chunk) |
|---|---|---|---|---|---|
| precision | 6,929（默认 chunk 4096；chunk 2048 为 5,185） | 84.1 | 5.30k | 69.6 | ~6.0k |
| q4native | **12,169**（默认 chunk 4096；chunk 2048 为 11,413） | **184.0** | 9.77k | 148.0 | not measured |

The q4native line meets its recorded targets with the family default chunk (`>=12.1k` prefill, `>=180` decode) in a healthy window; the pipeline also keeps its long-context gate (`22.372624`) because the chunk default is scoped to the generation purpose (CausalScoring keeps the framework chunk, whose 4096 setting moved the long-context PPL by 0.0006).
The precision line does not meet 9k/180: the measured ceiling under the current K-quant + f16 path is
~7.1k prefill / ~97 decode (audit sections 190-215), and closing that gap requires porting the
upstream decode_mv / fused prefill kernel families rather than a configuration change.
