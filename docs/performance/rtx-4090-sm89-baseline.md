# RTX 4090 (sm_89) performance baseline — Qwen3.8-27B

Build: **wljmmx/ninfer `ba33b85a`** — the shipped release binaries (`R:\infer`,
`v1.0.0-rtx4090`; `ninfer_bench.exe`), CUDA 13.5 (V13.5.37), driver 621.14, Windows 11, single 24 GB
RTX 4090 with the desktop sharing the card.
Artifact: `qwen3_8_27b_v3.ninfer` (20,437,521,664 bytes, container v3); engine-reported weights 15.92 GiB.

CUDA 13.5 gate status: gates must be re-run on CUDA 13.5 (V13.5.37) / driver 621.14; the values on
this page are 13.4-era records. 门禁需在 13.5 上重跑，当前值为 13.4 时期记录。

Method follows the [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) standard
product benchmark matrix (`ninfer_bench`) and its `--wddm-evictable-budget` context-ceiling procedure.
This page is the reference point for later optimisation (KV tiering, sparsification, scheduling).

---

## 1. Standard product benchmark matrix (`ninfer_bench`)

`-r 5 --warmup 1 --prefill-chunk 1024`, greedy, corpus `bench/fixtures/bench_corpus.ids`:

```powershell
ninfer_bench --weights qwen3_8_27b_v3.ninfer --corpus bench/fixtures/bench_corpus.ids `
  -r 5 --warmup 1 --prefill-chunk 1024 -p 512,2048,4096 --kv-dtype int8
ninfer_bench ... -pg 32768,128 --kv-dtype rk4v4-e8 --spec mtp --draft-tokens 7 --lm-head-draft --max-ctx 40960
ninfer_bench ... -pg 2048,128  --kv-dtype int8      --spec mtp --draft-tokens 7 --lm-head-draft
ninfer_bench ... -pg 2048,128  --kv-dtype rk4v4-e8  --spec mtp --draft-tokens 7 --lm-head-draft
ninfer_bench ... -n 128        --kv-dtype rk4v4-e8  --spec mtp --draft-tokens 4 --lm-head-draft
ninfer_bench ... -n 128        --kv-dtype int8
```

| Test | `ninfer_bench` case | This build |
|---|---|---:|
| Prefill `pp512` (chunk 1024, INT8 KV) | `pp512` | **prefill 2,531 tok/s** |
| Prefill `pp2048` (chunk 1024, INT8 KV) | `pp2048` | **prefill 3,233 tok/s** |
| Prefill `pp4096` (chunk 1024, INT8 KV) | `pp4096` | **prefill 3,215 tok/s** |
| `pp32768+tg128` MTP7, rk4v4-e8 | `pp32768+tg128` | **prefill 2,643 / decode 232.1 tok/s** (acc 100.0%, len 8.00) |
| `pp2048+tg128` MTP7, INT8 KV | `pp2048+tg128` | **prefill 3,309 / decode 223.8 tok/s** (acc 88.0%, len 7.11) |
| `pp2048+tg128` MTP7, rk4v4-e8 | `pp2048+tg128` | **prefill 3,112 / decode 188.5 tok/s** (acc 82.6%, len 6.74) |
| `tg128` MTP4, rk4v4-e8 (cold corpus) | `tg128` | **decode 65.1 tok/s** (acc 23.0%, len 1.91) |
| `tg128` MTP0, INT8 KV, CUDA Graph | `tg128` | **decode 45.7 tok/s** |

Decoder acceptance is engine-reported (`speculative.acceptance_rate` / `acceptance_length`).
MTP7 ran at 100% acceptance with a licensed length of 8.00 on the deep-context case.

### 1b. DFlash2 draft: prefill cost and decode gain

This artifact (`qwen3_8_27b_v3.ninfer`) ships the DFlash2 companion weights and no DFlash; the
35B-A3B artifact ships DFlash and no DFlash2. Same machine, same corpus, `-r 3 --warmup 1`,
`--prefill-chunk 1024`, `--draft-tokens 7 --lm-head-draft`:

| Case | prefill tok/s | decode tok/s | acceptance | rounds / fallbacks |
|---|---:|---:|---:|---:|
| `pp2048` — no speculation | **3,248.5 ± 6.6** | — | — | — |
| `pp2048` — `--spec dflash2` | **3,205.3 ± 8.0** (−1.3%) | — | — | — |
| `pp2048+tg128` — no speculation, INT8 KV | 3,249.4 ± 7.6 | **45.1 ± 0.1** | — | — |
| `pp2048+tg128` — DFlash2, INT8 KV | 3,212.6 ± 0.5 | **258.0 ± 0.3** (5.72×) | 88.0% (len 7.11) | 54 / 0 |
| `pp2048+tg128` — DFlash2, rk4v4-e8 | 3,187.2 ± 42.7 | **255.5 ± 0.1** (5.66×) | 88.0% (len 7.11) | 54 / 0 |

DFlash2's prefill tax is **1.3%** (74 tok/s of 3,248) against a **5.7×** decode gain, and it is two
orders of magnitude smaller than the 4.6× the 35B page used to attribute to its draft: that model
carries an MoE expert pool, and on a 24 GB card the draft's 782 MiB of weights and KV is what
pushes the pool off its all-resident point
([35B page §1b](rtx-4090-sm89-baseline-35b-a3b.md#1b-where-a-dflash-prefill-chunk-actually-goes)).
The dense 27B has no pool to lose, which is why the same draft costs 1.3% here.

`NINFER_DFLASH_TIMING=1` on this artifact splits that 1.3% for a 1,024-token chunk: feature
projection `[5120→5120]` with K = 5 × 5120 **1.87 ms / 1.84 ms**, `context_kv_materialize` (all six
draft layers' context K/V plus key RMSNorm and RoPE in one fused launch) **1.71 ms / 1.65 ms**, and
the norm step 0.01 ms — **3.60 / 3.51 ms per chunk**, against a chunk of ~320 ms. The target-side
feature copies (5 taps) are 0.02 ms, because DFlash2 reuses the same `cudaMemcpy2DAsync` capture and
the buffers are pitch-compatible at this chunk size.

This table was re-measured with the release binaries. The previous pass (build `96b18187`,
2026-10-08) reported 2,386 / 2,664 / 2,626 prefill, 221.9 and 206.8 decode on the MTP7 rows and
87.0 / 48.7 on the cold rows; it predates the 2026-11-04 score-plane route unification and must
not be read as a controlled A/B against the numbers above. The cold-corpus MTP4 acceptance is
23.0% on this build versus 38.5% then — report the acceptance with any decode number, because a
draft-policy difference moves decode tok/s more than the kernels do.

### 1c. Why no-speculation decode sits at 48 tok/s

Every no-speculation configuration of this model on this card measures 47.5–48.1 tok/s
(§2 table; re-measured 2026-12-07 at 47.6–48.2 on the native and GGUF artifacts over 300 generated
tokens). The phase split says that is the card, not the engine: `[stage]` reports
`host_submit=0.1 ms`, `gpu_span=20.8–20.9 ms`, `wait=20.8–20.9 ms`, so **99.5% of each token is GPU
time with no host gap**, and `nvidia-smi` shows 99% memory-controller utilisation during decode.

The bandwidth account: 15.59 GiB of text weights (≈15.74 GB) per token ÷ 20.9 ms = **753–766 GB/s =
74.7–76.0% of the 1,008 GB/s peak** at 4.7 bits/weight. A useful decode kernel reaches ≈85% of
peak, i.e. **51–54 tok/s is the realistic ceiling here**; 60 tok/s would need 944–978 GB/s
(93.7–97% of peak) and 80 tok/s 125%, unreachable at this weight format.

The 60–80 tok/s figures are RTX 5090 numbers: the 5090 page measures 84.1/76.8/69.7/59.2 tok/s at
15.920/18.976 GiB ([Qwen3.8-27B serving performance](qwen3.8-27b.md#no-speculation-context-profile)),
which is 1,437 GB/s at 15.92 GiB — 80% of the 5090's 1,792 GB/s, the same efficiency region this card
reaches at 75%. Decode is weight-bandwidth bound, so at equal exactness a higher number needs fewer
weight bytes, not a different kernel schedule.

`qwen3_8_27b_v3_gguf_q56.ninfer` is slower for an unrelated reason: 39 of its 64 MLP `gate|up`
parents were widened from q4 to q5/q6, and the q5/q6 SwiGLU path has **no decode GEMV** — only the
folded MMA shapes (`c8/c48/c128`), while q4 has the paired-rows GEMV
(`q4_linear_swiglu_plan.cpp:82`, `q4_linear_swiglu_gemv.cu:177`). At q5/q6 widths decode runs the
prefill-shaped MMA, hence 29.1 tok/s at +12% bytes. Adding a q5/q6 decode GEMV is a realistic 2–3 day
kernel add (templates: `q5_rowsplit_gemm_simt.cu:110`, `q5_small_t_mma.cu:150`, `q6_a16_simt.cu`)
but it would lift q56 only to ≈45–47 tok/s — below the q4 gate — so it is not scheduled; the gate
keeps the native artifact (`qwen3_8_27b_v3_gguf.ninfer`, 47.9 tok/s).

Speculation is the supported way past 48 tok/s, at the cost of exact replay:
`--spec dflash2 --draft-tokens 3` on `qwen3_8_27b_v3_gguf_dflash2.ninfer` measures **101.3 / 102.2 /
102.2 tok/s** (three runs, greedy, 300 tokens), and `--draft-tokens 7` with INT8 KV reaches 258 tok/s
(§1b). It is **not greedy-bit-exact**: the id sequence matches plain greedy through token 160 of 300
and then diverges (136/300 ids differ; both texts stay coherent), because DFlash2 is an approximate
proposal head ([§Single-request speculative
decode](qwen3.8-27b.md#single-request-speculative-decode)). Report a speculative number with its
acceptance rate and never as an exact-replay result.

---

## 2. Capacity · speed · precision by KV layout

| KV layout | PPL (ctx 4096) | vs int8 | KV bytes/token | KV payload @8192 | Ceiling (strict) | Ceiling (WDDM) | decode tok/s @8192 | prefill tok/s @8192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` | 7.057816 | +0.01% | 63.5 KiB | 508 MiB | 38944 | 222028 | 47.5 | 2530 |
| `int8` | 7.057083 | — | 33.0 KiB | 264 MiB | 85568 | 135338 | 46.3 | 2510 |
| `fp8` | 7.066428 | +0.13% | 32.2 KiB | 258 MiB | 120288 | 261328 | 47.8 | 2540 |
| `k8v4` | 7.063178 | +0.09% | 25.1 KiB | 201 MiB | 108384 | 259016 | 47.8 | 2490 |
| `rk8v4` | 7.083492 | +0.37% | 25.0 KiB | 200 MiB | 103424 | 261328 | 48.0 | 2510 |
| `rk4v4` | 7.111376 | +0.77% | 17.0 KiB | 136 MiB | 142112 | 261328 | 48.0 | 2500 |
| `rk4v4-e8` | 7.292094 | +3.33% | 17.0 KiB | 136 MiB | 168896 | 261328 | 48.1 | 2490 |
| `rk2v4-e8` | 7.702104 | +9.14% | 13.0 KiB | 104 MiB | 189728 | 261328 | 47.9 | 2480 |

The PPL column and both speed columns were re-measured with the release binaries (`ba33b85a`) on
the same corpus and config as before. The absolute level moved ~0.8% against the `96b18187` page
because that build predates the 2026-11-04 score-plane route unification; the rank-compressed
layouts moved further (`rk4v4-e8`: +1.01% → +3.33%). Bytes per token are geometry (unchanged)
and the ceiling columns were measured on `96b18187` — both are retained, and a ceiling must
always be re-measured with the build in hand because the strict value depends on the desktop's
VRAM at that moment.

Sources:

- **Precision** — perplexity, `context 4096 / stride 1024`, 11,654 scored tokens (the corpus the
  `7.441868` byte gate uses, scored at half the gate's stride).
- **KV bytes/token** — measured from the engine's runtime reservation delta between 8192 and 16384, and matching
  the plane layout in `src/core/paged_kv_storage.h`.
- **Speed** — `ninfer-serve` in isolation (`--no-prefix-reuse --device-state-slots 0 --host-context-mib 0`,
  `--max-concurrency 1`, greedy, no speculation), 8192 context. Decode is weight-bandwidth bound, so KV layout
  moves it by less than 7%; the real difference between layouts is capacity.

---

## 3. Context ceilings

### 3.1 Two procedures, two different quantities

| Column | Procedure | Meaning |
|---|---|---|
| **strict** | binary search on `--max-context` / `--kv-capacity`, no eviction budget | engine budgets against the free device memory CUDA reports: safe, no over-commit |
| **WDDM** | same search, plus `--wddm-evictable-budget` | engine may budget against total VRAM minus a DWM floor, so WDDM can evict background apps and the pool may over-commit |

### 3.2 Measured ceilings

| KV layout | Ceiling (strict) | Ceiling (WDDM) | ninfer-4090 (no speculation) |
|---|---:|---:|---:|
| `bf16` | 38944 | 222028 | — |
| `int8` | 85568 | 135338 | 223,000 |
| `fp8` | 120288 | 261328 | — |
| `k8v4` | 108384 | 259016 | — |
| `rk8v4` | 103424 | 261328 | 294,000 |
| `rk4v4` | 142112 | 261328 | 433,000 |
| `rk4v4-e8` | 168896 | 261328 | 433,000 |
| `rk2v4-e8` | 189728 | 261328 | 567,000 |

### 3.3 Two findings worth recording

1. **The WDDM ceiling is not monotonic in KV size, so it must not be used to rank layouts.**
   Measured here `bf16` = 222,028 (64 KiB/token) while `int8` = 135,338 (33 KiB/token), and `fp8` = 261,328
   at essentially `int8`'s bytes per token. Under an over-committing budget the binding constraint is the
   eviction/over-commit path, not the KV footprint. Rank layouts with the **strict** column, or with the
   budget-normalised form in §3.4.
2. **Five layouts saturate at the same 261,328 tokens** — the model's position capacity (262,144, see the
   [Qwen3.5 model reference](../maintainer/qwen3_5-model.md)). `fp8`, `rk8v4`, `rk4v4`, `rk4v4-e8` and
   `rk2v4-e8` all stop there, so beyond that point the limit is the architecture's position capacity rather
   than memory. Any ceiling above 262,144 needs the position/RoPE path extended before it describes usable text.

### 3.4 Budget-normalised ceiling (comparable across layouts)

`max_context(B) = (B − fixed overhead) / measured bytes per token`, using each layout's measured overhead
(268–300 MiB). This removes the desktop-VRAM fluctuation that makes the raw strict column non-comparable
between runs.

| KV layout | bytes/token | 2.5 GiB | 3.0 GiB | 3.5 GiB |
|---|---:|---:|---:|---:|
| `bf16` | 63.5 KiB | 36,499 | 44,756 | 53,012 |
| `int8` | 33.0 KiB | 70,953 | 86,840 | 102,728 |
| `fp8` | 32.2 KiB | 68,869 | 85,151 | 101,433 |
| `k8v4` | 25.1 KiB | 88,364 | 109,252 | 130,140 |
| `rk8v4` | 25.0 KiB | 93,778 | 114,749 | 135,721 |
| `rk4v4` | 17.0 KiB | 137,825 | 168,666 | 199,506 |
| `rk4v4-e8` | 17.0 KiB | 138,056 | 168,896 | 199,736 |
| `rk2v4-e8` | 13.0 KiB | 180,079 | 220,409 | 260,739 |

---

## 4. Method and reproduction

- Isolation: `--no-prefix-reuse --device-state-slots 0 --host-context-mib 0 --max-concurrency 1 --greedy --prefill-chunk 1024`.
- Machine: single RTX 4090 24 GB, Windows 11, desktop sharing the card. The strict ceiling depends on how much
  VRAM the desktop holds at that moment; the WDDM ceiling depends on the eviction floor. Always report the
  granted budget with a ceiling — the engine prints it as `capacity | KV ... | runtime ... | free ...`.
- Ceilings binary-searched to ±1024 (strict) and ±2048 (WDDM) tokens.
- Raw records: `ninfer_bench` JSON reports (`-o json --output-file ...`) plus one engine startup log per probe.
- `ninfer_bench` needs the FFmpeg/curl runtime DLLs beside the executable, as the apps do.

## 5. How to use this as a baseline

1. **Capacity** — compare like with like: strict against strict, WDDM against WDDM. Never mix the two.
2. **Speed** — compare `decode_output_tok_s` and `prefill_tok_s` at the same context and the same speculation
   configuration. Decode is weight-bandwidth bound, so a KV-layout change alone should not move it much.
3. **Precision** — compare PPL at the same `context`/`stride`, and also report the `vs int8` delta.
4. **KV tiering / sparsification** — report the same columns plus `kv_payload_bytes` and TTFT, so capacity gain
   and latency cost stay separable.
