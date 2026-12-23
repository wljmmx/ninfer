# DeepSeek-V4.1-Flash-1214: availability, quant choice, and NInfer port path

Date: 2026-12-23 (Asia/Hong_Kong); download completion checked 2026-12-24 07:22 HKT. Task: `task-74`, owner `deepseek-v41-port`.
Status: **research + official GGUF downloads complete**; no GPU run, no model conversion, and no default change. Per the lead's 2026-12-24 direction, no fork conversion is performed: Strata reads the official GGUF directly.

## Result first

- Latest Strata source is in place at `H:\TeleAgentWorks\.temp\strata-official`:
  commit `715c2c3b1d19d4b87b1a930e20a3286d25765d11` (Strata **0.2.40**, engine 0.1.91).
  Windows git fetch failed on TLS; a WSL Linux `git fetch` worked. The official checkout was
  fast-forwarded (`--ff-only`); the three pre-existing untracked log/benchmark paths were left alone.
- Strata **does** currently support DeepSeek-V4.1-Flash-1214. `docs/DEEPSEEK41.md` still says
  "Strata no longer runs DeepSeek V4.1-Flash" and is stale/contradicted by the current README,
  catalog, engine source and release notes. Do not use that stale page as availability evidence.
- No usable local 1214 weights were present. `E:\Unsloth_model\hub\models--deepseek-ai--DeepSeek-V4.1-Flash-1214`
  and `...models--unsloth--DeepSeek-V4.1-Flash-1214` contain only `chat_template.jinja` and a ref;
  their `blobs` directories and the xet cache contain no weights. A filename scan over the likely
  roots plus D:, G:, X: and Z: (patterns `deepseek|dsv41|1214|dspark|engram`) found only unrelated
  code/templates/game files. R: held only Qwen artifacts before the new download directory.
- Chosen model set: **official ISTA-DASLab GSQ-RCO IQ2_XXS** plus the shared Engram, DSpark-3 and
  vision companions (240.68 GiB total), downloaded and independently SHA-256 verified in
  `R:\model\deepseek-v41-flash-1214\`.
  IQ1_S is also downloaded and verified in `...\IQ1_S\` (208.11 GiB): it is the smallest build but
  is only loadable after a **Q1_0 kernel port** (see below); `q1-0-port` owns that work.
- A complete reference implementation exists in the public `iamwavecut/ninfer-all` fork
  (`aa433d3c4a23ddfbb15c5a85f247ef6a00f50c54`, Apache-2.0). It is a prototype/reference, **not**
  our branch and not the official NInfer tree. Its official-ISTA-IQ2 metadata validates, but it
  has not been executed here and no prebuilt fork binary has been used.
- Our `H:\repo-current` branch (`qsa-host-tier-batch-pager`) has no DeepSeek-V4.1 family. A drop-in
  port is not realistic: its runtime/model interfaces differ substantially from the fork. The
  minimal route is a new model family + engine core, not a reuse of the Qwen4 executor.

## 1. Latest Strata source and version

Checked out and verified 2026-12-23 at about 15:05 HKT:

| Item | Evidence |
|---|---|
| Official checkout | `H:\TeleAgentWorks\.temp\strata-official` |
| Commit | `715c2c3b1d19d4b87b1a930e20a3286d25765d11` (tag `v0.2.40`) |
| Version / engine | `AGENTS.md:3` — 0.2.40, engine 0.1.91 |
| Remote | `https://github.com/Niko1221/Strata` |
| Previous local commit | `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (2026-12-19, 0.2.35-era) |
| Pull method | WSL git 2.53.0 fetch + Windows git `merge --ff-only FETCH_HEAD` |

Transport evidence: Windows `git fetch` (HTTP/1.1 and default) and Windows `curl` failed with
`SEC_E_DECRYPT_FAILURE` / early EOF; `curl` from Windows also timed out reaching github.com.
WSL `curl`/`git` worked. The successful command was a WSL `git fetch origin main`; the merge was
`git merge --ff-only FETCH_HEAD` and left only the pre-existing untracked files.

Release-note evidence (GitHub API; saved under `H:\TeleAgentWorks\.temp\task74\release-v0.2.39.json`,
`release-v0.2.40.json`):

- [v0.2.39](https://github.com/Niko1221/Strata/releases/tag/v0.2.39), published 2026-12-23 01:05Z:
  "full, out-of-the-box support for **DeepSeek-V4.1-Flash-1214**" across NVIDIA, AMD, Intel Arc and
  Apple Silicon, including 12/16 GB GPU support to 256K context, DSpark-3 drafting and Vision.
- [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40), published 2026-12-23 02:47Z:
  hotfix for the public five-shard catalog; names GSQ-RCO-IQ1_S (1.50 bpw, 96.7 GiB default),
  IQ1_M (1.75 bpw, 112.7 GiB), IQ2_XXS (2.00 bpw, 129.3 GiB) and the companion filenames used here.

### The stale DeepSeek page

- `[docs/DEEPSEEK41.md:1-5](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/docs/DEEPSEEK41.md#L1-L5)`
  still says Strata no longer runs the model and that 0.2.13 was last.
- `[README.md:31-41](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/README.md#L31-L41)`
  currently lists DeepSeek-V4.1-Flash-1214, its three GSQ-RCO builds, companions, and 12 GiB+
  support.
- `terminal/data/dsv41-sources.json` is `"released": true`; the family module has live metadata,
  download names, fit rules and engine flags; and the engine contains a full `engine/src/dsv41/`
  implementation. The page is a documentation defect, not a current capability statement.

Local CPU verification:

- `python terminal/tests/terminal/test_dsv41_family.py` — **10 tests, OK** (catalog sizes/shard names,
  Engram/DSpark/vision sidecars, fit rules, CLI path).
- `python terminal/serve/test_dsv41_1214.py` — **8 tests, OK** when run with `H:\Anaconda3\python.exe`
  (which has `jinja2`) and `PYTHONPATH=...\terminal\tools` for `strata_tokenizer`. The system
  Python 3.14 lacks `jinja2`, so the same file fails to import there; that was an environment gap.
- `H:\Anaconda3\envs\openWebUI\python.exe` imports the fork's `tools.convert.deepseek_v41`
  successfully with torch 2.7.1+cpu and safetensors; it is a candidate converter interpreter.
  System Python lacks torch. No conversion has been run.
- `dsv41_fit.recommend(24, 64)` returns `GSQ-RCO-IQ1_S`; the family constants are 40 layers,
  384 routed experts, 6 active, Engram layers `(1, 14)`, default context 131072, max 1048576.

Evidence anchors from the official checkout:

- `[terminal/strata_control/dsv41_family.py:19-40](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_family.py#L19-L40)`
  — family `deepseek41`, architecture `deepseek41`, shape `dsv41`, component `strata-dsv41`, official
  repository, five-shard catalog.
- `[dsv41_family.py:80-170](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_family.py#L80-L170)`
  — backbone/expert sizes and exact companion byte sizes.
- `[dsv41_family.py:231-242](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_family.py#L231-L242)`
  — layers/experts/Engram/context constants.
- `[terminal/strata_control/dsv41_fit.py:19-31](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_fit.py#L19-L31)`,
  `[66-172](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/terminal/strata_control/dsv41_fit.py#L66-L172)`
  — 11.5 GiB minimum VRAM, 64 GiB minimum RAM constant, tight-card limits, quant choice and
  GPU/RAM/SSD placement.
- `[engine/src/dsv41/ds4_direct_gguf.cpp:41-49](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_direct_gguf.cpp#L41-L49)`
  — GGUF type table including `Q1_0`, `IQ1_S/M`, `IQ2_*`.
- `[engine/src/dsv41/ds4_iq.cu:58-59](https://github.com/Niko1221/Strata/blob/715c2c3b1d19d4b87b1a930e20a3286d25765d11/engine/src/dsv41/ds4_iq.cu#L58-L59)`
  — Q1_0 layout and byte size.

## 2. What DeepSeek-V4.1-Flash-1214 actually is

The official ISTA-DASLab model card calls it a **763.2B-parameter** sparse MoE: 551.9B backbone
parameters and 196.6B Engram-table parameters. It is not a 1.5B model. The "1.5" in IQ1_S is the
average **1.50 bits per weight** of a non-uniform quantization.

Architecture (from the fork's [docs/deepseek-v41.md:25-44 and 265-296](https://github.com/iamwavecut/ninfer-all/blob/aa433d3c4a23ddfbb15c5a85f247ef6a00f50c54/docs/deepseek-v41.md#L25-L44),
cross-checked against the official shard-1 header and allocation files):

- 40 blocks, hidden size 5120, four-stream hyper-connections with 20 Sinkhorn iterations.
- Latent attention: 64 heads of width 512 over one shared key/value latent; low-rank query
  (rank 1280), grouped low-rank output (8 groups of rank 1024), learned sink logits, interleaved
  RoPE on the last 64 values.
- Every block has a 128-token window plus compressed latents: blocks 2–19 compress two tokens to
  one, blocks 20–39 one per token; a 32-head/128-dim indexer keeps the best 512 latents per
  query, with block-20 candidate selection over groups of eight latents. Context limit 1,048,576.
- MoE: 384 routed experts, top-6, plus one shared expert; sqrt-softplus scores, SwiGLU width 2304,
  gate clamp 10 and up clamp ±10. Vocabulary 129,280.
- Engram rows are read in blocks 1 and 14: 2- to 4-gram hashes index a separate 196.6B-parameter
  table. The official table is IQ4_NL, 110,595,290,720 bytes (103.00 GiB), read sparsely one row
  per token; it is not a VRAM-resident component.
- The release also ships a DSpark-3 MoE drafter and a vision tower. Strata's DSpark file is the
  8.5 GB `MXFP4` GGUF; vision is `mmproj-...-Q8_0.gguf` (0.48 GiB). The table and these companion
  files are shared by all three backbone builds.

Header sample (`...IQ2_XXS-00001-of-00005.gguf`, parsed by the fork's GGUF reader):
`deepseek41.block_count=40`, `embedding_length=5120`, `expert_count=384`,
`expert_used_count=6`, `attention.head_count=64`, `attention.indexer.head_count=32`,
`context_length=1048576`, `split.count=5`, 1042 tensor entries in the split, and **zero tensor
data in shard 1** (metadata-only shard).

## 3. The official artifacts and quantization levels

Repository: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` on ModelScope and Hugging Face.
Official model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`. The official README states the weights
are non-uniform RCO allocations, not a single ggml type across the model.

### Backbone builds

| Build | Average bpw (measured) | Backbone bytes | Backbone GiB | Routed-expert GGML types (tensor count) |
|---|---:|---:|---:|---|
| GSQ-RCO-IQ1_S | 1.50 (1.5004) | 103,840,430,821 | 96.71 | 52 Q1_0, 54 IQ1_S, 4 IQ1_M, 2 IQ2_XXS, 8 IQ2_XS |
| GSQ-RCO-IQ1_M | 1.75 | 121,039,698,661 | 112.73 | 90 IQ1_S, 6 IQ1_M, 19 IQ2_XXS, 1 IQ2_XS, 4 IQ2_S |
| GSQ-RCO-IQ2_XXS | 2.00 (2.0042) | 138,805,689,031 | 129.27 | 63 IQ1_M, 33 IQ2_XXS, 24 IQ2_XS |

Counts are from the official per-tensor RCO allocation files (1043 tensors including the Engram
file). Dense tensors are mostly Q5_K/Q8_0/BF16; norms/other small tensors are F32. All three
builds are five-shard GGUF; shard 1 is metadata-only and shards 2–5 hold the 551.9B backbone
weights. The 196.6B Engram table is IQ4_NL (4.50 bpw) in every build.

### Shared companions

| File | Bytes | GiB | Role |
|---|---:|---:|---|
| `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` | 110,595,290,720 | 103.00 | Engram rows; required |
| `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | 8,506,280,032 | 7.92 | DSpark-3 drafter |
| `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | 518,043,616 | 0.48 | vision projector |

### Full-set footprint and choice for this machine

| Set | Backbone + Engram + DSpark + vision | GiB |
|---|---:|---:|
| IQ1_S | 223,460,045,189 B | 208.11 |
| IQ2_XXS | 258,425,303,399 B | 240.68 |

R: is a 2 TB NVMe volume (`ZHITAI TiPlus9100`, R: free was 818.18 GiB at the start). Both sets
together are 448.79 GiB, leaving about 369 GiB if both finish. The raw manifests are
`H:\TeleAgentWorks\.temp\task74\download-manifest.json` (IQ1_S) and
`download-manifest-iq2xxs.json`; every file has an official ModelScope SHA-256 in the manifest.

### IQ1_S vs IQ2_XXS

What the official ModelScope/ISTA card says:

- 1.50 bpw IQ1_S: AIME25 99.58, GPQA-Diamond 89.90, LiveCodeBench v6 88.95, task average 92.81,
  98.9% recovery from the FP8/FP4 base. IQ2_XXS: 99.58 / 91.08 / 89.90, average 93.52, 99.7%.
  IQ1_M is 94.00 average (100.2% recovery) but is not the smallest. The evaluation used the BF16
  Engram tables, not the IQ4_NL table; the IQ4_NL table was not re-benchmarked.
- No 1214 IQ1_S perplexity or top-1 agreement is published by the ISTA card or the NInfer fork.
  The fork's 1214 IQ2_XXS (a different AtomicChat artifact) reports wiki16k perplexity 1.848,
  and Atomic Chat's llama.cpp measurement of KL 0.214 / 85.2% top-1 on text and 0.140 / 90.3% on
  code. Those are not measurements of the official ISTA IQ2_XXS artifact.

What matters on this host (RTX 4090 24 GiB, 64 GiB RAM):

- NInfer's host-resident path is not viable for either build. The fork's documentation pins
  106.7 GiB of experts for the 1017 IQ1_M host case and calls for a 128 GB host; the 1214 IQ2_XXS
  expert payload is 124.21 GiB. With 64 GiB, the only fit is disk residency/page cache, with a
  bounded device expert cache. Strata's own 24 GB / 64 GB / 32K / DSpark-on fit (default GPU vision
  on this 24 GB card) gives:

  | Build | GPU hot experts | RAM expert overflow | SSD overflow |
  |---|---:|---:|---:|
  | IQ1_S | 7.9 GiB | 58.0 GiB | 26.0 GiB |
  | IQ2_XXS | 7.9 GiB | 58.0 GiB | 58.3 GiB |

  Choosing CPU vision (`--vision-mode cpu`) moves 0.5 GiB from VRAM to RAM: 8.4 / 57.5 GiB GPU/RAM
  hot-expert placement, with the same 26.0/58.3 GiB SSD overflow. Strata's `recommend(24, 64)` picks
  IQ1_S for this box. Both builds must stream the 103 GiB
  Engram table from NVMe; KV cache at 32K is small (the fork quotes about 40 MiB of latent caches).

- Raw expert size arithmetic (not an engine slot count): IQ1_S's 91.87 GiB expert payload over
  15,360 routed experts is about 6.13 MiB/expert; IQ2_XXS's 124.21 GiB is about 8.28 MiB/expert.
  At the default 7.9 GiB hot-expert budget that is roughly 1,320 vs 980 expert instances of 15,360
  (8.6% vs 6.4%), before alignment/overhead and before any drafter consumes cache. No 1214 route
  trace exists here, so **actual hit rates are unknown**. On a big-memory RTX 4090 the fork's
  older 1017 IQ1_M measurement was 33.8 tok/s with host experts versus 9.5 tok/s with disk experts
  (page cache warm) — directional evidence that disk residency is the bottleneck, not a 1214
  prediction for a 64 GB machine. Disk experts on 24 GB were also much slower with a drafter;
  the NInfer disk config omits DSpark.

- **Loader difference is decisive for NInfer.** Strata's engine implements GGUF Q1_0
  (`ds4_iq.cu:58-59`, `ds4_iq.cuh:24`, dispatch in `ds4_gguf.cu`/`ds4_q10_cpu.*`). The public
  NInfer fork does not: `src/core/qtype.h:61-65` has only `GGUF_PTQ1_0 = 34` (PrismML ternary,
  128 values/28 bytes), not GGUF Q1_0 type 41; `src/ops/linear/gguf/ggml_bridge.cu:1693-1733`
  omits Q1_0 from the MoE whitelist, and `src/models/deepseek_v41/executor.cpp:3716-3727` gates
  routed matrices on that whitelist. PTQ1_0 kernels are unrelated. Q1_0 is 52 tensors in IQ1_S
  (the first blocks' `ffn_down/gate/up_exps.weight`), so IQ1_S is not loadable in the fork without
  new kernels. IQ2_XXS uses only IQ1_M/IQ2_XXS/IQ2_XS, all in that whitelist. `q1-0-port` also
  found that the fork's vendored `third_party/ggml-quants` already contains Q1_0 primitives
  (`block_q1_0`, `vec_dot_q1_0_q8_1`, `dequantize_q1_0` and MMQ load tiles), so the work is
  largely bridge/type-registration/converter wiring rather than new arithmetic. The converter
  still rejects the type (GGUF_FORMATS_BY_TYPE), and no 4090 speed for Q1_0 is measured.

**Recommendation:** use **official ISTA-DASLab IQ2_XXS** for the first functional port. It is the
smallest official set that the NInfer fork's type support can load, and it also works in Strata.
IQ1_S is downloaded because it is the smallest and highest-value speed target once `q1-0-port`
adds Q1_0 support; it should not be used as the first NInfer baseline. Do not describe the 1.5
choice as "1.5B".

## 4. Downloads: mirror evidence and state

Network tests (2026-12-23, WSL/Direct when stated):

- Windows `curl` to ModelScope hit HTTP 206 then `schannel SEC_E_DECRYPT_FAILURE`; hf-mirror had the
  same failure. This is the same transport class that broke git.
- With WSL and **all proxy environment variables unset**, ModelScope single-stream ranged a
  32 MiB test at 12.3 MB/s; a 16-connection Python range test moved 128 MiB in 3.3 s
  (**38.7 MiB/s**). The proxy path (HTTP proxy or even SOCKS at the same time) was far slower and
  suffered TLS record failures. `HUGGINGFACE` direct timed out; hf-mirror direct was about
  3.5 MB/s. Therefore: **ModelScope direct, no proxy, 16-way ranges**.
- The user's environment has `HF_ENDPOINT=https://hf-mirror.com` and proxy env vars; the download
  script explicitly uses `requests.Session.trust_env=False` and sets/unsets the proxy on the WSL
  command. Do not run it with the default WSL proxy environment.

Completed download state (checked 2026-12-24 07:22 HKT):

- IQ2_XXS: `R:\model\deepseek-v41-flash-1214\` — all 9 manifest files (README, five shards,
  Engram, DSpark and vision) present and independently SHA-256 verified; model payload 240.68 GiB.
- IQ1_S: `R:\model\deepseek-v41-flash-1214\IQ1_S\` — all 9 files present and independently
  SHA-256 verified; payload 208.11 GiB.
- The interruption left IQ2 shard 4 as a `.part` of 38,847,967,808 / 38,856,356,416 bytes (one
  8 MiB chunk short) and left root shard 5 and the companions absent; IQ1_S was complete. The
  resumed 16-way direct/no-proxy range download completed shard 4 and shard 5 at 07:22 HKT;
  shard 5 averaged about 101 MiB/s in this final pass. No `.part` files remain.
- Independent verification (`H:\TeleAgentWorks\.temp\task74\verify_model_files.py`) recomputed
  SHA-256 from the actual bytes, not from prior markers: IQ1_S 9/9 files, 208.11 GiB, 108.3 s;
  IQ2_XXS 9/9 files, 240.68 GiB, 105.9 s. Final **R: free = 461.68 GiB**.
- The three shared companions (Engram, DSpark, vision) in the IQ2 root are now hard links to
  the same inodes as the verified files under `IQ1_S` (same hashes, no duplicate bytes).
  The official `config.json` (3311 B), `tokenizer.json` (6,367,257 B) and `tokenizer_config.json`
  (801 B) from `deepseek-ai/DeepSeek-V4.1-Flash-1214` remain in `...\hf\`.

No fork conversion: the lead's 2026-12-24 direction is to use official Strata, which reads these
GGUF files directly. The earlier explored `.ninfer` fork conversion and its 240.66 GiB output
estimate are therefore **not performed and not needed for the Strata baseline**; no
`R:\model\deepseek-v41-flash-1214\infer\` directory exists. Both GGUF sets, companions and
the pre-existing R: releases are kept.

## 5. Is it loadable in our current NInfer?

No, not as the tree stands. Evidence:

- `H:\repo-current\AGENTS.md:9-10` says the engine implements `Qwen3_5ForCausalLM` and
  `Qwen3_5MoeForCausalLM`; `[src/models/CMakeLists.txt:19-26](H:/repo-current/src/models/CMakeLists.txt#L19-L26)`
  includes only the common text arch and `qwen3_8_flash` family sources; `src/models` contains
  only `common`, `qwen3_8_flash`, `qwen4_35b`.
- `[src/models/registry.cpp:29-45](H:/repo-current/src/models/registry.cpp#L29-L45)` resolves only
  Qwen3_5 / Qwen3_5Moe / Qwen4Exp/Qwen4-35B architecture strings; there is no `deepseek41`.
- No `src/models/deepseek_v41` or DSV41 runtime core, Engram, DSpark or DSV41 vision path exists.
  The repo's `src/models/common/text_arch` is the Qwen4/Qwen3.8 execution architecture, not a
  generic model graph.

The public fork is a **different tree**, not an upstream branch we can merge blindly:
`Neroued/ninfer` master does not contain `src/models/deepseek_v41`; `iamwavecut/ninfer-all` is
4,183 commits ahead and 713 behind official master per GitHub compare (merge base
`f76e19c0fbd026c86f46005acf2c80c54084bade`). Sizes of the runtime APIs differ sharply
(`engine_core.h` is 321 KB locally vs 217 KB in the fork; the fork has many more model families
and engine-core files). This is why the blueprint is a new family/core, not a cherry-pick.

### Concrete minimal path to a first token

1. **Official Strata baseline first** (lead-directed; no fork conversion): official Strata's
   DSV41 engine reads the five-shard GGUF directly. With a GPU token, launch the official
   `strata-dsv41` (or `strata launch`) against the IQ2_XXS shard 1 in
   `R:\model\deepseek-v41-flash-1214\`, with the Engram companion at 32K context. Capture startup
   logs, a 1-token/hello response, a short chat and a 32K-context request. This is the first real
   execution check; none has been run yet. If a fork/NInfer baseline is separately approved
   later, build the reviewed Apache-2.0 source and use its converter rather than a prebuilt binary.
2. **In-tree port**: add a separate DSV41 family and engine core to `H:\repo-current`:
   `models/deepseek_v41/{config,model,engram,executor,kernels,vision,...}`, its runtime core,
   artifact recipe/convert path (`deepseek_v41_gguf`), DeepSeek frontend/DSML protocol, and
   registry/CLI/serve dispatch. The fork's `src/models/deepseek_v41`, `src/runtime/engine/deepseek_v41_core.*`,
   `tools/convert/deepseek_v41.py` and `docs/deepseek-v41.md` are the concrete reference; adapt the
   engine-core interface rather than assuming it compiles. This is a product/architecture change
   requiring explicit scope per repo `AGENTS.md`.
3. **Only then** fold in optimizations (DSpark drafting, spans, expert cache) and compare quality
   against the Strata/1017 references. Do not quote fork or Strata tok/s as our performance until
   measured on this host.

The fork's own metadata compatibility check against our downloaded official IQ2_XXS shard 1
(using its GGUF parser and converter `validate()` under the llama.cpp upstream layout) returned
**VALIDATE OK** for the official HF config. That is a static metadata result only; tensor
conversion and model execution are still unverified. For IQ1_S, the same check is not the
blocker — the missing Q1_0 kernels are.

Reusable/portable boundaries:

- Fork's DSV41 implementation is self-contained in `src/models/deepseek_v41` and
  `src/runtime/engine/deepseek_v41_core.*`; no direct reuse of our Qwen4 QSA/GDN/DFlash2 kernels
  follows from their existence. The generic infra (artifact reader, memory buffers, launcher,
  frontend/serve contracts) is reusable only after interface adaptation.
- DSpark-3 is a separate DSV41 drafter, not our Qwen DFlash2/MTP path; Engram is a new 103 GiB
  sparse table subsystem; vision uses a DeepSeek `deepseek4v` projector.
- Official five-shard support is real; the fork's converter explicitly has `GGUFShards` for split
  GGUF (`tools/convert/deepseek_v41.py:148-176`) and the local NInfer loader must gain that for
  DSV41.

## 6. Verification status and next evidence

Done (CPU-only):

- Strata official checkout fast-forwarded to `715c2c3b...`; family tests pass.
- Official catalog sizes, RCO histograms, config/tokenizer downloaded and hashed.
- Official IQ2_XXS shard 1 header parsed; fork converter static `validate()` OK.
- Both official sets complete; all 9 files per set independently SHA-256 verified; shared
  companions hard-linked (same verified inode); R: free 461.68 GiB; no `.part` files.
- No GPU calls, no build, no model conversion, no runtime defaults touched. Lead-directed: no
  fork conversion; Strata reads the official GGUF.

Next (requires a GPU token / separate decision):

1. With a GPU token, run the official Strata DSV41 baseline on the official IQ2_XXS GGUF at 32K
   and capture startup, a 1-token/hello response, a short chat and a 32K-context request. Only
   then fill in measured tok/s, memory and hit rates. No runtime has been executed yet.
2. The in-tree NInfer port remains a new DSV41 family + engine core; see section 5. No fork
   baseline conversion is part of the current direction.
3. `q1-0-port` adds Q1_0 → IQ1_S can be tried; otherwise IQ1_S stays a Strata-only / later option.
4. Remaining open issues: stale `docs/DEEPSEEK41.md`; actual GPU runtime unverified; NInfer
   integration not started; any future `.ninfer` conversion deliberately deferred.

## References

- Strata source: [Niko1221/Strata @ 715c2c3](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11)
- Strata releases: [v0.2.39](https://github.com/Niko1221/Strata/releases/tag/v0.2.39), [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40)
- Official quant card: [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
- Official model card: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- Reference fork: [iamwavecut/ninfer-all @ aa433d3c](https://github.com/iamwavecut/ninfer-all/tree/aa433d3c4a23ddfbb15c5a85f247ef6a00f50c54), `docs/deepseek-v41.md`, Apache-2.0 `LICENSE`
- Local evidence: `H:\TeleAgentWorks\.temp\task74\` (`download*.json`, `*.rco-allocation.txt`, `release-v0.2.*.json`, `modelscope-files.json`); local fork snapshot `H:\TeleAgentWorks\.temp\task74\infer-all`; local Strata official checkout `H:\TeleAgentWorks\.temp\strata-official`.

## Appendix: ModelScope SHA-256 for the downloaded files

Shard names are `DeepSeek-V4.1-Flash-1214-GSQ-RCO-<ID>-0000k-of-00005.gguf` (model repo prefix)
and the companions are listed above. SHA-256 values are from the ModelScope file API on
2026-12-23 and are checked by the downloader. The manifests under `.temp/task74/` are authoritative
for exact names.

| File / shard | Bytes | SHA-256 |
|---|---:|---|
| Engram-IQ4_NL | 110,595,290,720 | `ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a` |
| DSpark-MXFP4 | 8,506,280,032 | `f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd` |
| mmproj-Q8_0 | 518,043,616 | `56150486a6f469ffc780d11fe75a2f6b506e632889c1b46176823ba7bcf3091d` |
| IQ1_S 00001 | 5,779,749 | `ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2` |
| IQ1_S 00002 | 20,674,880,256 | `57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e` |
| IQ1_S 00003 | 19,119,145,088 | `5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe` |
| IQ1_S 00004 | 39,443,632,000 | `888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564` |
| IQ1_S 00005 | 24,596,993,728 | `d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8` |
| IQ2_XXS 00001 | 5,779,751 | `821a0a6fed78fd0e20cddb78a2fca1b48279dc68041f0d7d15b6b25dad69cbbf` |
| IQ2_XXS 00002 | 39,822,993,184 | `735a420392c1d334efeeb51d6e419aae7ddd8ed72489c8d2f9f35293933db723` |
| IQ2_XXS 00003 | 39,185,697,280 | `d1e2283185acfb61d0829f524f5397dbbdbdffaadd0491705c7b8415847099d7` |
| IQ2_XXS 00004 | 38,856,356,416 | `440ee858b909d66a2e1cb09a39dbda60901ad2a25ce2d919e777ff4249988735` |
| IQ2_XXS 00005 | 20,934,862,400 | `d94ab5ae0c9d0ec6807d1c47b485c1afd6af512b7202835c7ac459b63b4f4f5d` |
