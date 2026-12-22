# T4 (task-26) — W8A8 dense prefill feasibility: initial CPU/read-only findings + plan

Owner: ffn-prefill. Date: 2026-12-22 (Asia/HK). Scope: CPU/read-only only, no build, no GPU run.
Repo: H:/TeleAgentWorks/ninfer-4090-port/ninfer (HEAD 94a7b0813 at start). Task-21/R4 = NO-GO, not touched.

## VERDICT — lead decision 2026-12-22: **NO-GO, close task-26 (low value)**

- Dense Q8/Q5 = **58.6% of GEMM FLOPs but only ~12–13% of chunk time** (≈41 ms of 325–345 ms)
  and **~7.6–14.1% of whole-prompt prefill** (precision ~1.1–4.7%).
- Realistic ceiling only **~3–4%** of prefill (best case ~−4% at 4K / ~−7% at 32K); precision
  negligible.
- A 1.3 GiB INT8 weight cache **does not fit**: existing free_after ~1.4 GB (q4native),
  0.0 (precision); would need new g32-scaled int8 MMA **plus** a lossy numeric contract.
- **No nsys / kernel / GPU work was run.** No default/env/source change. Revisit only if dense
  timing evidence changes and higher-priority wins are exhausted.

Inputs: artifact metadata dumps (read-only, `python -m tools.artifact.inspect --json --objects`):
`.temp/strata_t4/q4native_objects.json`, `precision_objects.json`; docs §157/§179/§182 and
`qwen4-variant-stability-matrix-2026-12-21.md`; source `src/ops/w4a8/w4a8_gemm.cu`,
`src/ops/linear/linear.cpp`, `src/ops/linear/q8/q8_a16_mma.cuh`, `q8_dispatch.cpp`.
Scripts: `.temp/strata_t4/flop_share.py`, `analyze_nsys.py`.

## 0. TL;DR

- **Dense Q8/Q5 GEMM FLOPs = 2.852 GFLOP/token** (q8 2.307 + q5 0.503) = **58.6% of all
  GEMM FLOPs** (routed MoE 2.013 + router 0.042; total 4.907). Same for q4native and precision
  (dense weights are identical: q8_g32_fp16 + q5_g64_fp16).
- **But by wall time the dense share is much smaller: ~12% of a 2048-token deep chunk
  (≈41 ms / 325–345 ms, §157 event timing), ~8% at 4K, ~14% at 32K** (q4native). Dense kernels
  already run ~150 TFLOPS (proj 0.693 ms/layer = 149 TF), while routed MoE is ~45 TF. At 2×
  int8 peak the absolute upper bound is **−6% prefill** (realistic 2–4%). **precision's dense
  share is ~1% (4K) / ~5% (32K)** (its K-quant MoE dominates 6.72s / 12.65s TTFT).
- **24 GiB headroom is the hard blocker for a Strata-style 1.3 GiB INT8 weight cache**:
  q4native recipe (state1/chunk4096/EC16000/slots65536) free_after = **1430.9 MiB (4K) /
  1392.2 (32K) / 1425.8 (262k)** with MIN_FREE_AFTER=600; precision free_after = **0.0 MiB**
  (wddm_active, free ~222 MiB). A 1.3–1.4 GiB cache can't be added without shrinking the expert
  pool; Strata's own `free_vram > entry + 3 GiB` rule is not met by either.
  → If attempted, **must use the existing Q8_G32 int8 codes directly** (no cache; they are
  already signed int8 + one fp16 scale per 32 K) with a new g32-scaled int8 MMA path; Q5
  (ssm_out) is only 0.17 GB of dense weights and can be inline-decoded or stay A16.
- Existing `src/ops/w4a8` is **27B-only hard geometry** (n==5120; k∈{6144,17408},
  swiglu 34816×5120, attn/GDN input pairs, tokens%128==0) — cannot serve 35B dense Q8/Q5 without
  new shapes/kernels. W8A8 is lossy: in-house evidence (INT8 gate_up §178) → PPL +0.04% but
  24-id/4k64 diverge ⇒ **needs lead-approved new numeric contract** before any default.
- Recommendation: **low priority / small ceiling**. If a prototype is approved, gate it on a
  microbench first (GDN proj 0.693 ms/layer at T=2048 must drop ≥1.5×) and use direct q8 codes;
  no cache. Otherwise close T4 as "not worth it".

## 1. Dense Q8/Q5 GEMM inventory (from artifact object records)

q4native & precision dense weights are the same (formats/dims; q4native dense bytes 1.433 GB):

| shape (N,K) | fmt | layers | GFLOP/token | bytes | note |
|---|---|---:|---:|---:|---|
| 12288×2048 | q8_g32_fp16 | 30 | 1.510 | 0.80 GB | GDN attn_qkv_gate (in-proj) |
| 2048×4096 | q5_g64_fp16 | 30 | 0.503 | 0.17 GB | GDN ssm_out |
| 9216×2048 | q8_g32_fp16 | 10 | 0.377 | 0.20 GB | QSA attn_qkv |
| 2048×4096 | q8_g32_fp16 | 10 | 0.168 | 0.09 GB | QSA attn_output |
| 512×2048 ×2 + 2048×512 | q8_g32_fp16 | 40 | 0.251 | 0.12 GB | shared expert gate/up/down |

- **dense Q8/Q5 total: 2.852 GFLOP/token, 1.433 GB weights, 1.405 GB bare int8.**
  q8-only = 2.307 GFLOP/token, 1.21 GB; q5-only = 0.503 GFLOP/token, 0.17 GB.
- Routed MoE (q4native): gate/up q4_g64 131072×2048 ×40 → 0.671 each; down q5_g64 524288×512 →
  0.671; total 2.013 GFLOP/token. Router bf16 0.042. (precision MoE = ggml q4_k/q5_k/q6_k, same
  FLOPs.)
- **dense/(dense+MoE+router) FLOPs = 2.852/4.907 = 58.1% (58.6% of dense+MoE).**
- Not in scope / not counted: lm_head q5_g64 248320×2048 (last token only; 1.02 GFLOP/token if it
  were dense over T), MTP attn_qkv, vision q4/q5.

Cross-check: `fp8-coverage.md` static table agrees (35B: attn in 0.38 / out 0.17 / gdn in 1.51 /
gdn out 0.50 / shared 0.25 / router 0.04 / routed 2.01 GFLOP/token).

## 2. Share of prefill wall time — estimate (CPU arithmetic on measured event timings)

Measured chunk costs from §157 (2048-column deep chunk, q4native C1 recipe, before later wins):
- total ≈ 325–345 ms/chunk (with `--prefill-chunk 1024` promoted to 2048 at that time)
- GDN GPU (30 layers): **proj 0.693 ms/layer → 20.8 ms**; **out 0.232 ms/layer → 7.0 ms**;
  (conv/rec/norm/control 9.5 ms — not dense GEMM)
- FFN shared experts: **5.8 ms** (inside the 99 ms FFN kernels; gate_up 58.8 / down 31.2 / reduce 3.2)
- QSA-layer dense (10 layers: attn_qkv 0.377 + attn_output 0.168 GFLOP/token): not separately timed
  in that snippet; FLOP/150 TF ⇒ **≈7.4 ms** (est.)
- **dense Q8/Q5 ≈ 41 ms of 325–345 ms ≈ 12–13 %** (2048 tokens).

Cross whole-prompt (stability matrix, chunk 4096 recipe, current): q4native 4K TTFT 1.011 s
(4034 tok) → 11.5 TFLOP dense at 150 TF = 77 ms ⇒ **~7.6%**; 32K TTFT 4.188 s (31034 tok) → 88.5
TFLOP → 590 ms ⇒ **~14.1%**. precision 4K TTFT 6.720 s → 77 ms ⇒ **~1.1%**; 32K 12.646 s → 590 ms
⇒ **~4.7%**. (All ±30%: 150 TF is borrowed from the GDN proj 0.693 ms/layer measurement; the 4K
number also contains cold-start/other fixed costs.)

⇒ **Upper bound (2× int8 TC on all dense Q8/Q5, zero other overhead): −6% to −7% chunk time**
(4K ~−4%, 32K ~−7%, precision ~−0.5%/−2.5%). Realistic 1.4–1.7× → **−3 to −4% q4native chunk**.
This is a much smaller opportunity than the porting-plan "dense 占约一半、理论 +25–30%" guess — that
was FLOP share, not time share (dense is much better optimized than MoE: ~150 vs ~45 TF means
dense = 58% FLOPs but only ~12% of the time). Do not promise 25–30%.

## 3. Existing `src/ops/w4a8` — what it is and what it can/can't do for 35B

`src/ops/w4a8/w4a8_gemm.cu` (1324 lines, single file; no other w4a8 files):
- `w4a8_enabled()` **default ON** (env `NINFER_W4A8=0/off/false/no` = rollback).
- `w4a8_supported(weight,tokens)`: `tokens>0 && tokens%128==0 && weight.n==5120 &&
  padded_shape[1]==k && (k==17408 || k==6144)` → **27B only** (n=5120). Also
  `w4a8_swiglu_supported` (n=34816,k=5120 → 27B gate/up), `w4a8_attn_input_supported`
  (splits 6144+1024; k=5120), `w4a8_gdn_input_supported` (q4/q5 pair, k=5120).
- Per call: `launch_a8_quant` (per-token, per-64-group symmetric `int8`, float scale) → optional
  `dequant_q5_i8`/`dequant_q4_i8_folded` of weights into a **workspace scratch** (not a persistent
  cache; e.g. `w_off = kN*kK` bytes each call) → `w4a8_gemm_residual_narrow_kernel`
  (int8 `mma.sync.m16n8k32` with per-64-group weight scale × per-token activation scale fold) or
  `w4a8_q5_gemm_residual_kernel` (inline q5 decode). `NINFER_W4A8_Q5INLINE`,
  `NINFER_W4A8_WIDE` alternative kernels.
- Dispatch sites: `execution/text.cpp:2896,3316` (project_add / attention out),
  `qwen3_8_flash/execution/qsa_layer.cpp:1068`, `ffn.cpp:5703` (down); all call
  `ops::w4a8_supported(...)` (returns false on 35B) before `q8/q5` A16 paths.
- **Implication**: no 35B dense support exists today; adding 35B means new shape/kernel work and
  a new gate (there is no "just enable" switch). The int8-A8 kernel pattern is directly reusable:
  per-token per-64 A8 quant + int8 mma + per-group scale fold.
- Q8_G32_FP16 dense weights are **signed int8 codes + fp16 scale per 32 K** (`q8_a16_mma.cuh:5-6`,
  `q8_geometry.h` `kGroupsPerRow=K/32`) → can be consumed by int8 mma **without any new cache**;
  scale granularity is 32 (not 64) → needs a g32 fold or fold twice per 64. Q5_G64 (ssm_out only)
  is 5-bit (like w4a8's q5) → inline decode path exists as a pattern, or leave A16.

## 4. 24 GiB headroom (measured, stability matrix recipe states)

q4native recipe (state1, chunk4096, EC16000, slots65536, NINFER_MIN_FREE_AFTER_MIB=600):
- `[qsa-stream] streamed_device_mib=1475.6 free_after_mib=` **1430.9 (4K) / 1392.2 (32K) /
  1425.8 (262k)**
- WDDM `wddm_free_mib` state0→state1: 1278→1304 (32K), 1312→1304 (262k); wddm_active false.
- precision: `free_after_mib=0.0` (all three), wddm_free 234 (state0)/222 (state1), wddm_active
  true with 1 pool shrink.
- So a Strata-like 1.3 GiB INT8 dense cache does not fit: q4native would eat its whole 1.4 GiB
  free (and violate MIN_FREE 600), precision has 0. Strata's own admission wants
  `free_vram > entry + 3 GiB` per matrix — impossible here. Must use existing q8 codes (0 extra)
  or shrink expert pool by ~1 GiB (roughly −4% of the 15977 MiB pool). (Activation A8 buffers at
  T=4096, K=2048 = 8 MiB + scales 0.5 MiB — negligible vs scratch.)

## 5. Numeric contract (lossy; needs lead approval)

- Current strict golden (q4native, no env): 24-id `760 1156 682 8194 1092 7701 310 381 449 23513
  4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`; PPL `overall 1441 0.161607
  1.175399`; 4k64 greedy `4bc1b213…` (pool allowed outcomes also `839c71ae…`).
- precision: 24-id `760 1156 369 30506 … 20 33`; PPL overall `1441 0.163670 1.177825`.
- In-house lossy precedent (§178): int8 gate_up (single int8 plane, per-64 quant) → PPL 1.175880
  (+0.04%) but 24-id `760 1156 369 30506 …` and 4k64 `43cbfa95…` ⇒ **strict gates fail**.
- W8A8 dense (activation int8 + weight int8) is lossy in the same way and will almost certainly
  change 24-id / PPL / 4k64. It cannot be enabled under the strict contract: needs a lead-defined
  tolerance (e.g. PPL Δ ≤ X%, deterministic repeated outputs, 4k64 outcome pool update) and
  explicit approval; final state must be controller auto / no env (per task).

## 6. Proposed plan (if lead wants to go beyond this report)

Phase 0 (done): this report (CPU only).
Phase 1 (needs GRANT): **measure the real dense time at 4K/32K** — one 4K + one 32K q4native
  prefill run with `nsys` (or the old `NINFER_GDN_GPU_TIMING`/stage timers if still present) to
  replace the §157-derived estimates. ~2 runs.
Phase 2 (needs GRANT + write scope): **microbench only** — new `w8a8` q8-g32 int8 kernel for the
  2 big shapes (12288×2048×T, 9216×2048×T; T=2048/4096) vs current q8_a16. Kill criterion: not
  ≥1.5× faster than the current GDN proj 0.693 ms/layer at T=2048 ⇒ stop, close T4.
Phase 3 (only if phase 2 passes): wire env-gated (`NINFER_W8A8_DENSE=1`, default off) for the q8
  dense projections; PPL/24-id/4k64 loss measurement → lead contract decision; then 4K/32K A/B;
  C8 regression check; then controller auto/no-env only if approved.
Dependencies: prefill-kernel3 / prefill262 for 4K/32K dense timing numbers (asked), lead GRANT for
GPU, write-scope for src/ops (w4a8 or new w8a8) + dispatch call sites (text.cpp/ffn.cpp/qsa_layer).
Estimated effort: Phase 1-2 ~0.5–1 day; Phase 3 medium.

## 7. Files

- `.temp/strata_t4/q4native_objects.json`, `precision_objects.json` (inspect dumps)
- `.temp/strata_t4/flop_share.py` (FLOP/byte table), `.temp/strata_t4/analyze_nsys.py` (old trace, not used for q4native)
- `.temp/strata_t4/T4_INITIAL_REPORT.md` (this file)
