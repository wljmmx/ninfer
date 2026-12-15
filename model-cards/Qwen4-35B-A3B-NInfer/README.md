---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - ninfer
  - qwen4
  - qwen4-exp
  - sparse-attention
  - qsa
  - multimodal
  - moe
  - gguf
  - cuda
  - rtx-4090
---

# Qwen4-35B-A3B-NInfer

`Qwen4ExpForCausalLM` converted to the NInfer v3 container with the GGUF quantisation payload left
verbatim (no re-quantisation): routed experts stay `ggml_q4_k` gate/up and `ggml_q5_k`/`ggml_q6_k`
down, the head and shared weights are `ggml_q8_0`/`q5_g64_fp16`. Forty text layers: 30
`linear_attention` (GDN) and 10 `indexed_attention` (QSA). Text, vision, MTP and the DFlash2 draft
are one logical artifact split over two part files; there is no separate draft artifact to load.

## Artifact

| | |
|---|---|
| files | `qwen4_35b_a3b.ninfer` (23,965,705,728 B) + `qwen4_35b_a3b.ninfer.part-0001` (14,557,588,504 B) |
| bytes | 38,523,294,232 (35.88 GiB) across the two parts |
| sha256 | part 0000 `b5f863741f4a18866ce1aa5a13b85852137e8be813c54aeeb237a8b3f3979a15` |
| | part 0001 `efbabb49d5d8406220fd4c8e2bd07e477f077bea512056d1f8f8dee4551c0f53` |
| container | v3, artifact id `fcef89e4872d4717b24a0f51b4afdfe3` |
| architecture | `Qwen4ExpForCausalLM` (`model_type: qwen4_exp_text`) |
| name | `Qwen4-35B-A3B` |
| components | text (incl. optional full-vocabulary Q4 proposal head), vision, mtp, dflash2 |

Both parts must sit in the same directory; the loader resolves the sibling `.part-*` files from the
main filename. Verify a downloaded pair with:

```bash
sha256sum --check SHA256SUMS
```

## Geometry

| | |
|---|---|
| text layers | 40 (30 linear_attention + 10 indexed_attention) |
| hidden / vocab | 2,048 / 248,320 |
| attention | 16 query heads, 2 KV heads, head_dim 256 |
| hyper-connections | 4 streams, rank 256 |
| experts | 256 per layer, top-8, intermediate 512, shared intermediate 512 |
| indexer | budget 2,048 keys, 4 heads x 128, compression ratio 4 |
| PLE | 2,048-wide per-layer embedding, n-gram 3 |
| context | 1,048,576 positions |
| draft | DFlash2, 5 layers, block 8, taps 19/23/27/31/35, 7 draft tokens recommended (1-15) |
| vision | `qwen4_vision`, depth 27, hidden 1,152, image 768, patch 16 |

Inventory: 2 files / 1,231 objects / 1,224 tensors / 7 resources / 1,568 bindings / 1,038 uses.
Formats: bf16 719, fp32 60, `ggml_iq4_nl` 2, `ggml_q4_k` 48, `ggml_q5_k` 48, `ggml_q6_k` 24,
`ggml_q8_0` 9, `q6_g64_fp16` 1, `q4_g64_fp16` 55, `q5_g64_fp16` 85, `q8_g32_fp16` 173; layouts
`contiguous_le_v1` 779, `ggml_block_v1` 131, `row_split_k128_v1` 314.

## Conversion source

Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF conversion of `Qwen/Qwen4-35B-A3B`
(`Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`, plus `mmproj-BF16.gguf` and the
`mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar), and the RadixArk DFlash2 draft pack
(`RadixArk/Qwen4-35B-A3B-Dflash2`). Apache-2.0 throughout.

The conversion used `tools/qwen4exp/convert_gguf_to_ninfer.py` with the GGUF blocks carried
unchanged; the DFlash2 pack is embedded from `dflash2-q4_0.pack`, the MTP sidecar keeps its raw
sidecar norms (raw convention for Qwen4-35B), and the vision tower is expanded from
`mmproj-BF16.gguf` into `vision/...` tensors (Q6 patch, Q4 qkv, Q5 attention output, Q4/Q5 MLP,
Q8 merger, BF16 direct tensors) so `--vision` runs the tower instead of degrading to text. The text
component also carries the optional full-vocabulary Q4 proposal head (`text.proposal = {"domain":
"full"}`, `proposal/head` [248,320, 2,048] `q4_g64_fp16` A16Only, 257.7 MiB, uses
`mtp/final_hidden` + `dflash2/final_hidden`): it is built from the dequantised source output head
with a per-group 1D FP16 MSE scale search, and selected with `--proposal-head optimized` (legacy
`--lm-head-draft`); the default `--proposal-head full` leaves it unloaded and reuses the target
output head. `source.revision` in the manifest is `null`: the local downloads did not record
repository revisions, and a guessed one would be worse than an empty one.

## Running it

From a packaged release folder (Windows x86_64, CUDA sm_89, RTX 4090 24 GB):

```
ninfer.exe qwen4_35b_a3b.ninfer --prompt "The capital of France is" --max-new 24 ^
  --greedy --kv-dtype fp8 --max-context 8192 --print-token-ids
```

Serve:

```
ninfer-serve.exe qwen4_35b_a3b.ninfer --host 127.0.0.1 --port 11438 ^
  --max-context 8192 --max-concurrency 8 --prefill-chunk 4096
```

The optional 56-hook Looped adapter (`Qwen4-35B-A3B-Loop.safetensors`) is loaded with
`NINFER_LOOP_ADAPTER`; the depth is switched at runtime through `POST /control/loop`
(`{"passes":1|2}`; 1 = stock single pass). T=1 output is bit-identical to the base model.

The sibling `qwen4_35b_a3b_q4native.ninfer` (groupwise int8 experts) is a separate artifact, not a
variant of this file.

## Gates and measurements

Recorded on the sm_89 port at `0bd237d95` (RTX 4090 24 GB, Windows 11, CUDA 13.x):

| check | value |
|---|---|
| 24-id greedy | `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 18 20 33` |
| PPL, context 512 / stride 256 | `1.177825` |
| 4K-context first ids | `760 1156 12134 914` |
| bench prefill `pp4096` | 6,929 tok/s (goal window) / 6,635-6,647 (release window) |
| bench decode `tg128` | 84.1 tok/s (goal window) / 81.6 (release window) |

## KV dtypes

Every `--kv-dtype` enumerator is usable on this artifact (verified 2026-12-14, no environment
variables, 24 GB sm_89 card). Bit-exact against bf16 in an 8-token probe: **bf16, int8, fp8, k8v4,
rk2v4-e8**. The 4-bit-V family (**nvfp4, rk8v4, rk4v4, rk4v4-e8, rk4v2-e8**) is lossy by design and
leaves the bf16 trajectory from token 4; it stays coherent and is judged by perplexity, not by an id
gate. No dtype errors and no silent bf16 fallback: the KV payload bytes match the requested storage
in every run, and `NINFER_QSA_SPARSE_GQA_QUANT_KV=0` is the only thing that pins a run to bf16 (it
logs the substitution). `--kv-dtype fp8` remains the recorded gate baseline.

## Cache tiers (KV paging, Host overflow, SSD, LMCache)

- **KV Host overflow / device-to-host paging** works on the sm_89 runtime: a tiered KV arena demotes
  pages to the Host KV tier and fetches addressed pages back (`[kv-page-in] refetched=...`). Without a
  bounded eviction window the step reads its whole history; with one, the window is lossy and should be
  sized from the quality target rather than the smallest value that runs.
- **PLE cache limit (by design):** this model keeps its PLE n-gram history outside the KV state image,
  so prefix/checkpoint resume and third-tier KV restore are declined and every request prefills cold.
  The third tier also skips storing blocks for this model (so a shared tier directory is not poisoned
  with unreadable entries).
- **SSD spill** (`NINFER_KV_SPILL_MB`/`NINFER_KV_SPILL_DIR`) and the **SSD tier directory**
  (`NINFER_KV_TIER_DIR`) are wired; the tier path is verified on the non-PLE 27B artifact. On this
  artifact the tier store is skipped by the PLE rule above.
- **LMCache** (`NINFER_LMCACHE_RESTORE=1` + endpoint) attaches at startup and drops back to "cache
  off" when the endpoint is unreachable; restore is gated off for PLE models for the same reason.

## Draft heads (MTP / DFlash2)

Both draft components are present in the file and run from it directly. Measured 2026-12-14 on the
sm_89 runtime (`ninfer_bench`, greedy); MTP with `-p 128 -n 64 -r 1`, DFlash2 below with both the
1-token seed and a 2K prefill:

MTP at `-p 128 -n 128 -r 1`, full output head vs the optimized full-vocabulary Q4 proposal head
(`--proposal-head optimized` / legacy `--lm-head-draft`):

| MTP head | draft window | acceptance | acceptance length (1 + acc*k) | decode out tok/s |
|---|---|---|---|---|
| full | 3 | 37.85% | 2.12 | 53.28 |
| full | 5 | 18.07% | 1.90 | 32.94 |
| full | 7 | 12.99% | 1.90 | 25.24 |
| **optimized Q4** | 3 | **39.66%** | 2.19 | 57.16 |
| **optimized Q4** | 5 | **22.22%** | 2.11 | 36.02 |
| **optimized Q4** | 7 | **16.02%** | 2.12 | 27.76 |

The optimized head improves the precision line's MTP acceptance (k=3 37.85→39.66%, k=5 18.07→
22.22%, k=7 12.99→16.02%) and matches the upstream Qwen4 MTP reference of 40.3% within protocol
differences. The earlier table (k=3 39.53%/k=5 24.11%/k=7 17.44%, AL 2.17, `-n 64`, full head) used
the shorter n=64 protocol; it is kept here only as the historical corrected-conversion record.
The MTP numbers are after the corrected q|gate row order (llama.cpp's `attn_q` carries q and the
output gate as one head-interleaved parent; global halves gave PPL 14.09). 24-id with MTP optimized
is bit-identical to the no-spec gate above.

DFlash2 runs from the artifact's own DF2P v1 pack (no derived file), with the upstream drafter kernels
ported. The block is no longer limited to the trained eight rows: a true 16-row block (anchor + 15
masks) runs draft windows up to 15, with the trained rows 0..7 bit-identical. One-token-seed numbers:
k=3 23.87% (AL 1.71), k=5 19.62%, k=7 14.65%; without context the extra rows are out-of-distribution,
so k=12/15 stay at AL 1.92 there. On a real 2K prefill the wide block pays off: k=7 AL 7.53 (98.2%),
k=12 **AL 8.53** (70.2%), k=15 **AL 8.53** (58.0%, all 15 positions accept), versus MTP k=7 AL 3.46
on the same protocol. The pack-native drafter reads the full output head, so `--proposal-head
optimized` does not change DFlash2 acceptance (measured k=3 23.87% and k=12 8.19% identical to
full); DFlash2 therefore keeps the default `--proposal-head full`, matching upstream's recommendation
for DFlash2 on the 24 GB card class. No-spec gates on this artifact: PPL 1.177825 and the 24-id
above; MTP-optimized 24-id is also exact.

Vision now runs from expanded tower tensors: `--vision` boots with the image tower enabled (no
`[vision] ... disabled` warning); a 128x128 test image request returned `White` in 1.2 s (media
prepared 107 ms, prompt 102 tokens). The same tower tensors are present in the q4native line.

The MTP numbers are after the model-version norm fix and the q|gate row fix (the file stores the sidecar's raw norm
weights; the runtime now applies them without the unit offset for the Qwen4 version). Both draft heads
run from the shipped file: MTP from its sidecar component and DFlash2 from the artifact's own DF2P v1
pack (the derived-artifact route in `tools/convert/repack_dflash2_component.py` is kept only as a
fallback). The no-spec path is bit-exact: 24-id above and PPL 1.177825.

## Notes on this port

- Built and gated on RTX 4090 (sm_89) / Windows 11 / CUDA 13.x; the artifact is
  architecture-neutral (the runtime is not).
- The routed experts are larger than the 24 GB card when the full 1 M context is addressed; the
  runtime streams experts through the host tier and pages KV to host/SSD as configured. The
  packaged release documents the verified KV-tier behaviour.
- The 4K prefill ceiling under the K-quant + f16 contract is 6.6-6.9 k tok/s on this card (the 9 k
  target was reviewed and accepted as not reachable without changing the numeric contract).

## Controller memory policy (2026-12-14 round 15)

The controller now makes the line/spec decision that used to be operator advice:

- **auto-line (console):** `*_q4native.ninfer` with `max_context >= 20480` is launched as the
  sibling **precision** artifact (note logged); shorter contexts keep q4native. The precision line is
  never redirected away. Direct CLI launches are unchanged.
- **auto-spec:** long-context precision launches drop `--spec/--draft-tokens/--proposal-head/
  --lm-head-draft` and run no-spec: with streamed experts a DFlash2/MTP verify batch multiplies
  host expert fills (c=4/262k p27: no-spec ~35 tok/s, MTP k=3 ~18, DFlash2 k=12 ~10). q4native short
  launches keep the selected draft backend.
- **`--kv-capacity auto` is fill-aware for c>1:** the first lane keeps the full `max_context`, each
  additional lane gets 32k tokens, plus the 8/7 prefix reserve. c=4/262k → **411,968 tokens /
  6,437 pages** (3.74 GiB runtime) and the precision expert pool rises from 10,296 to **15,128 MiB**.
  `max_context <= 32k` is unchanged; explicit `--kv-capacity` up to c×max_context still works
  (e.g. 1,048,576 for four full 262k lanes, at a smaller expert pool). Requests whose aggregate
  live context exceeds the ceiling wait for pages; they are not dropped.
- **page-in tri-state fixed:** all sites now default the demand page-in leg on (`NINFER_KV_PAGE_IN=0`
  or `NINFER_KV_NO_PAGE_IN=1` opts out), so the capacity bet prices both transfers; precision
  c=4/262k now prints its measured bill and chooses B (kv-first) with the pool above.

Measured on this artifact (auto shared KV, c=4, max_context=262144, `rk4v4`, `--vision`, no-spec):

| workload | TTFT | total | throughput |
|---|---|---|---|
| p27 → 117 out | 0.57 s | 3.33 s | ~35 tok/s decode |
| p5k → 16 out | 1.5 s | 1.83 s | ~3.3k tok/s prefill |
| p90k → 64 out | **21.1 s** | **23.0 s** | prefill **4.28k tok/s**, decode **35.9 tok/s** |
| 4 × p20k concurrent, 64 out each | 16.6-19.7 s | 24.3-24.7 s | all complete, aggregate decode ~37 tok/s |
| 4 × p90k concurrent, 16 out each | 79.7-83.1 s | 83.7-84.1 s | all complete (360k live tokens; aggregate prefill ~4.5k tok/s) |

The earlier long-context path was not slow because a host KV copy was slow: q4native at c=4/262k
used **23,977 / 24,564 MiB of VRAM** and WDDM-paged the resident experts/draft pack (`[kv-page-in]
slack` reported `addressed_missing=0`; warmup 2048-token chunks took 6.5-130 s). Precision plus
DFlash2 at the same setting spent TTFT 43-46 s and total 57.6-71.4 s for 64-107 outputs at p90k
(~4-8 tok/s decode). Four 90k lanes are the 360k-token edge of the 24 GB card (each lane ~4 tok/s);
single p90k and four 20k agents run at ~35-37 tok/s aggregate. `q4native` launched directly at
c=4/262k still has no safe VRAM headroom: use the console auto-line or the precision artifact with
no-spec for long context. See release notes round 15 and ledger §308.

## Native e2 artifact (2026-12-15 round 16) — promoted for long context

`R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer` is the Qwen3.6-style e2 repack of q4native:
the 120 fused main-text expert banks are split into **30,720 per-expert objects** (each keeps the
artifact's native `q4_g64_fp16` gate/up and `q5_g64_fp16` down encoding bit-for-bit); MTP's 3 GGML q8
expert banks stay fused and are not split. The loader's per-expert `ExpertStream` then pages the
host complement instead of pinning 20.1 GiB resident — the native e2 route chosen to replace the
resident q4native path at long context.

| | |
|---|---|
| file | `qwen4_35b_a3b_e2.ninfer` |
| bytes | 35,600,954,112 (33.16 GiB) |
| sha256 | `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c` |
| artifact id | `c6818c6c3f2644e18020eac1176afa90` |
| inventory | 31,831 objects / 31,824 tensors / 7 resources / 32,168 bindings / 31,638 uses; payload 35,586,814,488 B |
| formats | bf16 719, fp32 60, `ggml_iq4_nl` 2, `ggml_q8_0` 9, `q4_g64_fp16` 20,535, `q5_g64_fp16` 10,325, `q6_g64_fp16` 1, `q8_g32_fp16` 173; layouts contiguous 779, ggml_block 11, row_split 31,034 |
| components | text (incl. full proposal head), vision, mtp, dflash2 |

Gates on this e2 file: **24-id identical to precision** (greedy, fp8 KV, max-context 1024):
`760 1156 369 30506 1092 7701 310 381 449 23513 5020 593 3274 4108 883 2548 286 2414 3376 48 16451 19 12 18`;
PPL **1.175366** vs precision/q4native **1.175399** (Δ −0.000033, ~0.003%, from the q5 CPU half's
generic arithmetic on host-resident experts; 24-id is exact). A Q5_G64 split-expert CPU kernel was
added (`src/ops/moe/routed_swiglu/cpu/split.cpp`) because q4native's down matrix is q5 and the
Qwen4 split CPU half previously accepted only q4/q6.

The Qwen4 family defaults (resident-expert concurrency chunk 2048, static-placement pivot, mapped
tier alias) are **skipped for per-expert objects** (`apply_family_decode_defaults` prints
`per-expert native experts (e2); resident-expert family defaults skipped`). Static placement and
tier alias defaults are now scoped to `ggml_expert_banks`; `NINFER_STATIC_PLACEMENT=0` is honored by
the pivot. No `NINFER_HOST_FREEZE` is needed on the promoted path.

Native e2 vs precision (c=4, max_context 262,144, auto shared KV 411,968 tokens, rk4v4, vision,
no-spec, chunk 4096; warm server, canonical artifacts):

| workload | native e2 | precision |
|---|---|---|
| p27 → 117 out | total 2.49 s (TTFT 0.60 s, ~62 tok/s decode) | total 3.33 s (~35 tok/s) |
| p5k → 16 out | total 3.36 s (TTFT 2.9 s) | total 1.83 s (TTFT 1.5 s) — precision wins short/medium prefill |
| p90k → 64 out | **TTFT 17.9 s, total 19.0 s** | TTFT 21.1 s, total 23.0 s |
| 4 × p20k concurrent, 64 out each | **wall 19.9 s**, TTFT 17.1–18.7 s | wall 24.7 s, TTFT 16.6–19.7 s |
| 4 × p90k concurrent, 16 out each | **wall 55.9 s** (TTFT 53.7–55.6 s), all four complete | wall 84.1 s |

Native e2 startup is ~35–38 s, warmup ~5.5–6 s (chunk 4096). MTP k=3 at p27 gave 2.56 s/117 out
(≈no-spec); DFlash2 k=12 gave 6.14 s/83 out — so long-context auto-spec still drops speculative
flags. Console auto-line for `max_context >= 20480` now prefers the native e2 sibling of q4native /
precision (falls back to precision when absent); `max_context < 20480` stays q4native. The earlier
"Route precision for long context" text in the section above describes the pre-e2 interim policy;
e2 supersedes it for long context when present.

### Real-text validation (2026-12-15): native e2 NOT the default for long context

The synthetic `"hello " * N` measurements above were re-tested with real wikitext+zhwiki long prompts
(70% English / 30% Chinese tokens, calibrated 4.079 and 1.438 chars/token, unique marker at 70% depth)
at c=4 / max_context 262k / auto KV / no-spec / chunk 4096:

- real mixed QA (20,326 / 45,538 / 64,222 / 85,939 tokens): e2 wall **355.6 s**, TTFT
  137 / 254 / 317 / 355 s; precision wall **79.4 s**, TTFT 30 / 57 / 71 / 79 s.
- real 4×~84k, 128 out: e2 wall **509.7 s**, TTFT 8m11–8m26, prefill 629–664 tok/s, decode
  33.8–40.5 tok/s/lane; precision wall **124.2 s**, TTFT 1m52–1m54, prefill 2.75–2.95k tok/s,
  decode 12.8–13.0 tok/s/lane. e2 peak GPU 23,860/24,564 MiB; requests complete and server survives
  70 s idle, but TTFT 8.5 minutes is not usable.
- Cause: real routing sends almost every expert per 4096-token chunk; e2's host complement
  (10,800/30,720 experts, ~35%) runs the CPU split half, and the q5 down generic BF16 path limits
  aggregate prefill to ~819 tok/s even at c=4. `"hello "` only touched a few hot experts and kept
  them in the GPU pool — synthetic numbers were routing-reuse artefacts. Precision's GGML host-leg
  reaches ~2.9k tok/s aggregate on the same real data.

**Decision: controller auto-line reverted to precision for max_context >= 20480**; native e2 stays an
explicit artifact (`--model .../_e2.ninfer` still works, chunk 4096 auto-selected when chosen) and is
not the automatic long-context choice until the CPU split path is optimized. Full data:
`docs/maintainer/qwen4-native-e2-real-long-context-validation.md`. 24-id/PPL gates unchanged
(e2 24-id = precision; PPL 1.175366 vs 1.175399).

## KV prefix merge/reuse (2026-12-15 round 18)

Qwen4 PLE n-gram history (144 KiB + hash tail per lane) is now carried as a checkpoint sidecar, so
local prefix checkpoints can be resumed exactly for Qwen4 (previously every request prefilled cold).
Checkpoints captured at prompt boundaries and at request detach (continuation) both carry the
snapshot; the destination lane imports it in `start_binding`. External tier/LMCache PLE restore is
still refused because that payload has no sidecar. `enable_thinking:false` (not `thinking:false`) is
the OpenAI request field used for deterministic output comparison.

Shared-prefix q4native c=4 / max_context 262k / `--kv-capacity 262144`, chunk 4096 with
`NINFER_ALLOW_BIG_PREFILL_CHUNK=1`, no spec: 84k English prefix prime **7.01k prefill** (11.7s);
four suffix requests all hit `cached=81,482 (100.0%, checkpoint)`, wall **2.23s**, TTFT 108–163ms,
decode **107.7–133.4 tok/s/lane**, GPU peak 24,027/24,564 MiB. 20k prefix prime 7.78k, 4 suffix
wall 1.27s. Real mixed 84k (30% zhwiki) prime 34.6s / 2.33k prefill, suffix cached 80,565, wall
2.14s, decode 91.7–135.9. Cold/reuse content is bit-equal in the 84k test; gates unchanged
(q4native 24-id / PPL 1.175399). Headroom is ~0.5 GiB (WDDM jitter; repeat English prime 34.3s) and
Chinese cold prefill is below 6k — strict stable 6k/120–180 targets are not yet fully passed; see
`docs/maintainer/qwen4-kv-prefix-merge-reuse.md` and audit §312.

