# task-129 preflight — Strata v0.2.42 (engine 0.1.94) × Qwen4-35B-A3B abliterated UD-Q4_K_M, 262144 / C4 / vision

Preflight state 2026-12-25 ~08:20. (GPU runs done after lead GO at 08:18; see REPORT.md for actual results.)
Work dir: `H:\dshworkfiles\strata-0242\`. Do not change service/default/release.

## 1. Source and build

* Snapshot: `H:\repo-current\.temp\strata-0242` (no `.git`; files dated 2026-12-24 23:10).
  `docs/data/release.json`: product 0.2.42, control 0.1.94, engine 0.1.94 (`tag v0.2.42`,
  published 2026-12-24); `engine/CMakeLists.txt` project VERSION **0.1.94**.
  Lead-provided commit **64056e7d70b1a39ab2a69bb5bb33896e881a7bfd** (cannot be checked in the
  snapshot: no git metadata; build-id written as `64056e7d+cuda13`).
* Build command `build_q4lite_0242.cmd`: VS 2026 BuildTools vcvars + CUDA 13.5.37:
  `cmake -G Ninja -S <snapshot>\engine -B build-cuda13-q4lite -DCMAKE_BUILD_TYPE=Release
   -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON
   -DSTRATA_PORTABLE=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89-real;89-virtual
   -DCMAKE_CUDA_COMPILER=<CUDA>\bin\nvcc.exe -DCUDAToolkit_ROOT=<CUDA>`
  then `cmake --build ... -j 8 --target strata`.
  Result: `build-cuda13-q4lite\strata.exe` 101,600,768 B, `--version` **strata 0.1.94**,
  `--geometry` **q4_lite** (build 07:55:01→08:02:22 ≈ 7.3 min, 173 targets).
  Packaged `out-engine-q4lite\0.1.94-windows-x86_64-cuda-cuda13\` (cublas DLLs; manifest sha256
  baf2baab2a4b18a9b5e891463094d1a14cb1ee5521725fd2a3a4481893170287, build_id `64056e7d+cuda13`).
* **Vision reader**: `strata-vision.exe` is NOT part of the CUDA package (package_engine note: "no
  picture reader in this CUDA package"). Built from `terminal/tools/vision` exactly as
  docs/QWEN4_35B.md §10:
  `cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF`
  + `cmake --build build-vision --target strata-vision -j 8`
  → `build-vision\bin\strata-vision.exe` 363,520 B (log `build_vision.log`).
  Qwen4 pictures in Strata: the reader runs on the **CPU, resident in RAM** (no VRAM; doc §10),
  `mmproj-BF16.gguf` 0.9 GB. The server's "vision" section names exe/mmproj/model/gpu:false/threads:28;
  the server adds a bare `--vision` to the engine (we saw this: engine_args dry-run keeps `--vision`
  and adds `--batch 4`).
  `strata.exe --info` is unknown to this main program (server probe returns None → falls back to
  the build/name check); with model_name qwen4-35b-a3b-ud-q4-k-m the `--vision` was kept in the
  dry-run `server.engine_args` output. `--info` is only in the q4lite standalone/q4 code, not main.

## 2. Model input (same model = abliterated UD-Q4_K_M GGUF, hashes verified)

* `R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\hfmirror\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf`
  **23,664,328,800 B**, sha256 **93808e18f16e4b34ed3a40d016f1eaa4464e520ccc4b247cba1d842d71137f4a** ✓
  (matches task117 SC117 source; `UD-Q4_K_M\...00001(1).gguf` is a second copy of the same size).
* `...\UD-Q4_K_M\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf` 11,520,258,240 B sha **419b9385…b4b4** ✓ (same PLE as base quants).
* `...\mmproj-BF16.gguf` 902,822,144 B sha **db3ccef7…a70e** ✓.
* GGUF header (our summary): 911 source tensors, block_count 41 (40 trunk + mtp), n_expert 256,
  n_embd 2048, n_ff 512, expert_used 8; routed experts **20.70 GB** by type: Q5_K 9.41 + Q4_K 7.25 +
  Q4_K 24 layers / IQ4_XS 8 layers / Q6_K 8 layers; dense_other 1.88 GB; embd/head 0.98 GB;
  MTP blk.40 0.04 GB; PLE table in shard 2 (11.52 GB, IQ4_NL). Total shard1 23.65 GB.
* Prepared under `H:\dshworkfiles\strata-0242\model\abliterated\` with v0.2.42 tools (venv python):
  - `trunk40.gguf` **23,070,448,768 B** — exactly the v0.2.42 `qwen4_fit` `trunk_view` pin for
    UD-Q4_K_M (23_070_448_768). 1021 tensors, 40 trunk, 320 splits, MTP left out.
  - `pack-UD-Q4_K_M` (dense.bin 809,652,736 B; native_experts v3: 10240 blobs; type pairs
    (12 Q4_K,13 Q5_K)×24, (23 IQ4_XS,13 Q5_K)×8, (13 Q5_K,14 Q6_K)×8; total **20,149,436,416 B**;
    tokenizer/).
  - `expert-profile-40x256.bin` uniform (81,944 B), tokenizer from the pack.
  - PLE = shard 2; mmproj = the R: file.
* No MTP sidecar in these arms (no --mtp); **no-spec** = `--spec 2 --suffix-draft 0 --lookup-max-t 0`
  (same convention as the v0.2.40 round; native pack refuses --spec 0).

## 3. "main vs q4-lite / v3 Compact" — the exact route

* The source has **no `strata-q4-lite` target** any more and `Q4LITE_PACKAGE_BACKENDS=()`.
  All Qwen4 cases on CUDA run the **main `strata` program built for the `q4_lite` geometry**
  (`-DSTRATA_GEOMETRY=q4_lite` → `--geometry` q4_lite), which is the engine we built above.
* The `.strata` tiers (v3 **Compact** 15,262,613,504 B sha 8719b8a8…cbf7; v3 **Balanced**
  24,869,666,816 B) are *different weight files* from Hugging Face `strata-engine/Qwen4-35B-A3B-Strata`,
  not our abliterated GGUF. They are not applicable to "same model".
  Old fit notes: Compact needs ~12.9 GiB VRAM (trunk 2.6 + experts 8.2 + reserve), Balanced ~22 GB,
  Ultra ~29 GB. A v3 Compact on 24 GB could be fully resident, but it is not our abliterated model.
* Our abliterated UD-Q4_K_M is **not in the catalog** (catalog has Unsloth UD-Q4_K_M only;
  SC117's abliterated entries are GSQ IQ3_XXS/IQ2_S). The exact recipe for our file is therefore the
  manual GGUF route used above: split_gguf → iq_pack --compat-bf16 → uniform profile →
  main `strata` with `--pack … --native trunk40.gguf --native-dense-gguf trunk40.gguf
  --ple-gguf <shard2> --expert-profile … --expert-cache auto --prefill 4096 --vram-reserve-mib 512
  --max-context 262144 --kv int8 --kv-resident 32768 --spec 2 --suffix-draft 0 --lookup-max-t 0
  --prompt-cache 0 --conversation-cache-mib 0 --vision`; C4 adds server `"parallel":4` (→ `--batch 4`)
  and env `STRATA_BATCH_DECODE_SHARE=0` for a steady batch window.

## 4. Will all experts fit 24 GB at 262144 / C4 / vision? (docs + source + plan → answer: NO)

* v0.2.42 `qwen4_fit.py:303-307` (same as 0.2.40): "All 10240 expert slots fit video memory only
  on a 32 GB card; slots held by card size: 16 GB ~5800, 12 GB ~3800, 10 GB ~2700, 8 GB ~1500-2000".
  `GGUF_EXPERT_SLOTS_BY_VRAM = ((32,10240),(16,5800),(12,3800),(10,2700),(8,1500))`.
  UD-Q4_K_M's `vram_min_gib` 21.0 is the "holds the trunk" floor, not "all experts".
* This model: experts 20,149,436,416 B = **18.77 GiB**; dense ~1.88 GB + embd/head ~0.98 GB; the
  24 GB card has 24,564 MiB. With C4 + `--kv-resident 32768` the 4 slot sessions alone take ~2.8 GiB
  VRAM (v0.2.40 Q4_K_XL measurement); plus reserve 512 MiB, KV window / prompt borrow / workspaces
  → expert cache can only be ~14 GiB. On v0.2.40 Q4_K_XL (experts 21.39 GB) C4 gave 7,314 slots
  (14.23 GiB). Scaling by the smaller blob size (avg 1.97 MB vs 2.09 MB) predicts **~7.5–8.2k slots
  (≈74–80 %)** for Q4_K_M at C4 → **~2.0–2.7k experts on the CPU pool**, NOT full residency.
  (C1, no slot sessions: expect ~9k+ slots; still likely short of 10,240. To confirm by run.)
* **vision does not change VRAM**: Qwen4 GGUF pictures use the CPU `strata-vision` (resident in RAM,
  ~0.9 GB mmproj + reader RSS ~0.9 GB); the engine's `--vision` is a bare switch, no reserve flag in
  main generate.cpp (the `--vision-reserve-mib` flag exists only in the old standalone q4_lite code).
  So vision is a RAM cost, not a VRAM saving/extra.
* If the question is instead "v3 Compact = fully resident at 24GB": yes by design (12.9 GiB), but
  it is a different (base, non-abliterated) model file — not comparable to the abliterated model.

## 5. Planned GPU runs (waiting for lead go)

* `v242_abl_c4_262k_vision` — **primary**: C4 (parallel 4, 875,000-char prompt → 261,554 tokens), ctx 262144, vision ON, no-spec, max_new 64, greedy, C4 + decode_share 0.
  prompt → 261,554 tokens), ctx 262144, vision ON, no-spec, max_new 64, greedy, C4 + decode_share 0.
* `v242_abl_c1_262k_vision` — C1 reference.
* `v242_abl_c4_262k_novision` — vision off control (same flags) to isolate vision cost (expected ≈0
  VRAM difference; RAM difference only).
* Run via `qsa_stream\bench_mutex.py` + `run_case.py` (HERE = this work dir) on a free port (18090),
  per-arm fresh server (load ~2 min; model smaller than Q4_K_XL).
* Capture: expert cache slots / GiB, "N of 10240 experts are not on it", VRAM free, slot sessions,
  KV streaming line, decode hit rate, batch window rows/ms, TTFT/wall, vision ready.
* Compare against our q4native abliterated service numbers when available (task117/119 only live
  samples: 76k/90k prompt prefill 6,680–6,906 tok/s, C4 262k k4 vision; no canonical C4 262k table yet).

