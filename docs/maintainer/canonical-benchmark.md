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
- q4native (groupwise-int8 experts): `R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`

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

## 2026-12-14 状态快照（goal 推进轮）

所有数字均为本机 RTX 4090（24GB）、无环境变量（除注明 loop 实验）下的实测值；warm bench 为
`ninfer_bench`（GPU 时钟窗口会带来 ±5-10% 波动），CLI/serve 数值仅作对照。

### 1. 交付工件与门禁

| artifact | 24-id | PPL(512/256) | 长上下文 PPL | 备注 |
|---|---|---|---|---|
| precision `qwen4_35b_a3b.ninfer` | `760 1156 369 9859 883 264 328 15 13 18 13 15 1 2243 314 2414 2512 328 16 15 17 19 1 471` | `14.093349` | — | K-quant 专家 + host-leg prefill |
| q4native `qwen4_35b_a3b_q4native.ninfer` | `760 1156 369 9859 883 264 328 15 17 18 20 17 23 1 5604 303 279 2193 314 328 15 13 22 13` | `14.046418` | `22.372624` (4K corpus) | groupwise int8 专家，全驻留 |

### 2. 单请求吞吐（bench）

| artifact | pp4096 t/s | tg128 t/s | 4K-ctx CLI decode |
|---|---|---|---|
| precision | 6.68–6.91k | 83–84 | 69.6 |
| q4native | 12.0–12.2k | 183–184 | 148.0 |

### 3. 并发（bench 无 env / serve）

| 场景 | 结果 |
|---|---|
| q4native bench c=8 | prefill 11.5k、decode 聚合 575–637 t/s |
| q4native serve c=8（无 flag） | prefill 聚合 14.7k、decode 聚合 304 t/s（resident 保住） |
| precision serve c=8 | prefill 聚合 5.9k、decode 聚合 67.6 t/s |

### 4. Loop（真实 Qwen4 dual-coda adapter，T=2）

| 路径 | 结果 |
|---|---|
| T=1 bypass | 24-id 与 stock 逐位一致 |
| T=2 生成 | 确定性、可长期运行；4K prompt：prefill ~6.0 s、decode 32–39 t/s（T=2 ≈1.5× T=1 时间） |
| 运行期开关 | `POST /control/loop {"passes":1|2}` 热切换（1=bypass、2=启用，其它 400） |
| 数值参考 | 本地无 loop-capable Strata 二进制；自洽验证（确定性/与 stock 分叉）通过 |

### 5. 未达标项（2026-12-14 用户决策：接受）

- precision 4K prefill **9k 目标未达**（当前 6.68–6.91k）：grouped prefill 的 K-quant dequant+wmma
  内核 smem 87 KiB/CTA → 1 CTA/SM、wmma 利用率 ~8%、权重带宽 ~57 GB/s；调参已穷尽
  （kMchunk=32 smem 超限、kRtMaxPass=4 -12%、512 线程资源超限），需内核重写（2 CTA/SM 设计）或
  专家权重表示变更（后者属数值契约变更，需批准）。

### 6. 决策记录（2026-12-14）

用户明确接受精度线 4K prefill **6.6–6.9k**（原 9k 目标不再作为发布门禁）。依据：K-quant + f16 契约下
本机已达上限（台账 §276）；9.4k/12k 来自 int8/A8 的 q4native 线（数值契约不同）；上游 CUDA 的
K-quant prefill 内核为 AMD-only，官方 4090 社区成绩 4.8k。发布按"q4native 12.1k / precision 6.7k"
两条线分别记录（见 `qwen4-a3b-release-notes.md`）。
### 7. 2026-12-14 发布窗口复测（release build）

| artifact | pp4096 | tg128 |
|---|---|---|
| precision | 6,635–6,647 | 81.6 |
| q4native | 11,498–11,650 | 177.6–178.4 |

与 2026-12-13 目标窗口（precision 6,929 / 84.1；q4native 12,169 / 184.0）相比整体低 ~4%：同一批
二进制、门禁逐位不变，属于文档记录过的时钟窗口差异（§201 口径）。发布以两个窗口并列记录。

## Proposal head (2026-12-14 round 14)

Both delivery artifacts carry the full-vocabulary Q4 proposal head (`text.proposal={"domain":"full"}`,
`proposal/head` [248320, 2048] `q4_g64_fp16` A16Only, 257.7 MiB). `--proposal-head full` (default)
reuses the target output head and leaves it unloaded; `--proposal-head optimized` (legacy
`--lm-head-draft`) selects it. MTP acceptance with `-p 128 -n 128 -r 1`: precision full 37.85 /
18.07 / 12.99% vs optimized 39.66 / 22.22 / 16.02% at k=3/5/7; q4native full 34.95 / 22.87 / 16.50%
vs optimized 35.33 / 21.71 / 15.60% (keep full on q4native). DFlash2 pack-native reads the full
output head and is unchanged by `--proposal-head optimized` (identical acceptance); keep full for
DFlash2. No-spec gates are unchanged (precision PPL 1.177825 / q4native 1.175399; 24-id exact).

## Controller auto policy (2026-12-14 round 15)

Long-context (`max_context >= 20480`) q4native console launches are auto-routed to the sibling
precision artifact, and long-context precision runs drop speculative flags (no-spec). `--kv-capacity
auto` is fill-aware for c>1: first lane max_context + 32k per additional lane + 8/7 reserve; c=4/262k
= 411,968 tokens / 6,437 pages (was 1,198,400 / 18,725), precision pool 15,128 MiB (was 10,296).
page-in tri-state now defaults on at every site, so the capacity bet prices transfers and picks
B (kv-first). Precision c=4/262k no-spec: p90k 64 out TTFT 21.1 s / total 23.0 s (prefill 4.28k tok/s,
decode 35.9 tok/s); 4×20k concurrent 24.7 s; 4×90k concurrent 84.1 s. q4native c=4/262k direct was
WDDM-overcommitted (23,977/24,564 MiB; addressed_missing=0) — not a host-KV copy bottleneck.

