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
| files | `qwen4_35b_a3b.ninfer` (23,965,591,040 B) + `qwen4_35b_a3b.ninfer.part-0001` (14,006,743,576 B) |
| bytes | 37,972,334,616 (35.37 GiB) across the two parts |
| sha256 | part 0000 `e97b75914d01f95ddedb305be8c9184ac9a8d3b15ca6f06152a1109e99358468` |
| | part 0001 `eeb80bc60587c48eb9a3ada6fdde6ca64b544b37245405d0fc5d8b16c3025e31` |
| container | v3, artifact id `8db58103bb1d4e36b66de0d46ff0bf81` |
| architecture | `Qwen4ExpForCausalLM` (`model_type: qwen4_exp_text`) |
| name | `Qwen4-35B-A3B` |
| components | text, vision, mtp, dflash2 |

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

Inventory: 2 files / 897 objects / 890 tensors / 7 resources / 1,126 bindings. Formats: bf16 497,
fp32 60, `ggml_iq4_nl` 2, `ggml_q4_k` 48, `ggml_q5_k` 48, `ggml_q6_k` 24, `ggml_q8_0` 9,
`q5_g64_fp16` 31, `q8_g32_fp16` 171; layouts `contiguous_le_v1` 557, `ggml_block_v1` 131,
`row_split_k128_v1` 202.

## Conversion source

Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF conversion of `Qwen/Qwen4-35B-A3B`
(`Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`, plus `mmproj-BF16.gguf` and the
`mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar), and the RadixArk DFlash2 draft pack
(`RadixArk/Qwen4-35B-A3B-Dflash2`). Apache-2.0 throughout.

The conversion used `tools/qwen4exp/convert_gguf_to_ninfer.py` with the GGUF blocks carried
unchanged; the DFlash2 pack was carried with `tools/artifact/carry.py`. `source.revision` in the
manifest is `null`: the local downloads did not record repository revisions, and a guessed one would
be worse than an empty one.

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

Both draft components are present in the file, but on this port their measured acceptance is still
far below the upstream reference. Recorded 2026-12-14 on the sm_89 runtime (`ninfer_bench`,
`-p 128 -n 64 -r 1`, greedy):

| backend | draft window | acceptance | acceptance length | per-position |
|---|---|---|---|---|
| MTP | 3 | **39.53%** | 2.17 | [21,10,3] |
| MTP | 5 | **24.11%** | 2.17 | [21,10,3,0,0] |
| MTP | 7 | **17.44%** | 2.17 | [21,10,3,0,0,0,0] |

The MTP numbers are the corrected conversion (2026-12-14): llama.cpp's `attn_q` carries q and the
output gate as one head-interleaved parent, and the original artifact had been converted with global
halves (PPL 14.09). After fixing the row order (PPL 1.18, 24-id above) MTP k=3 reaches 39.5%,
matching the upstream Qwen4 MTP reference of 40.3%.

DFlash2 now runs from the artifact's own DF2P v1 pack (no derived file), with the upstream drafter
kernels ported. Draft windows are no longer clamped: k=12/15 run with the pack's seven real drafts
and deterministic filler columns (AL stays at the k=7 value; columns 7+ cannot accept, the block is
trained for eight rows). One-token-seed numbers: k=3 23.87% (AL 1.71), k=5 19.62%, k=7 14.65%. With a
real 2K prefill the drafter is much stronger: k=3 AL 3.88 (96.9% acceptance), k=5 AL 5.33, k=7 AL
7.53 (98.2%), versus MTP k=7 AL 3.46 on the same protocol; the 1-token-seed AL matches external
Qwen4-35B-A3B-DFlash2 reports (≈2.0-2.98). No-spec gates on this artifact: PPL 1.177825 and the
24-id above.

The MTP numbers are after the model-version norm fix and the q|gate row fix (the file stores the sidecar's raw norm
weights; the runtime now applies them without the unit offset for the Qwen4 version). The DFlash2
numbers need a derived artifact: the shipped file carries the upstream DF2P v1 pack as a raw
resource, and the engine's parameter-based drafter reads ninfer tensors
(`tools/convert/repack_dflash2_component.py` builds the derived file; the original is untouched).

Acceptance is still below the upstream reference (MTP ~40%, DFlash2 AL ~4.66), and the no-spec
path remains bit-exact (`--spec none`: 24-id gate and PPL 14.093349). The remaining gap is localized
to the Qwen4 draft-block forward / draft context, not the speculative round machinery: the same
runtime measures 31.63% MTP acceptance on the Qwen3.8-27B artifact.

## Notes on this port

- Built and gated on RTX 4090 (sm_89) / Windows 11 / CUDA 13.x; the artifact is
  architecture-neutral (the runtime is not).
- The routed experts are larger than the 24 GB card when the full 1 M context is addressed; the
  runtime streams experts through the host tier and pages KV to host/SSD as configured. The
  packaged release documents the verified KV-tier behaviour.
- The 4K prefill ceiling under the K-quant + f16 contract is 6.6-6.9 k tok/s on this card (the 9 k
  target was reviewed and accepted as not reachable without changing the numeric contract).