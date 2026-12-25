# task-129 — Strata v0.2.42 (engine 0.1.94) × Qwen4-35B-A3B abliterated UD-Q4_K_M — 262144 / C4 / vision

Date 2026-12-25 (runs 08:18–08:35 local). Work dir `H:\dshworkfiles\strata-0242\`.
Setup / build / model facts: `PREFLIGHT.md` (same dir). No service, default or release file changed.

## 0. TL;DR

* **NOT fully resident at 24 GB with our parameters (262144 context, C4, vision on).**
  C4 vision: `expert cache 7690 slots, 14.09 GiB of VRAM` → **7690 / 10240 = 75.1 %**; 2,550 experts
  (~5.0 GB by average blob 1.97 MB) are not on the card (CPU pool). VRAM free after load **761 MiB**.
  C1 vision: **9255 / 10240 (90.4 %)**; log says `985 of 10240 experts are not on it (1.9 GB …)`.
  This was predicted from the docs/source (estimate 7.5–8.2k slots at C4; actual 7690/7760 ✓).
* **Speed, C4 + vision (primary arm, 262k context, no-spec, greedy, max_new 64):**
  prefill **7757.2 tok/s** mean per lane (7,678.6–7,801.1); TTFT **34.56–173.54 s**;
  steady batch window **237.8 tok/s aggregate / 62.7 per lane** (66 windows, avg 3.79 rows,
  15.94 ms/window; last lane's request-level decode 65.2); wall **175.92 s**;
  prompt tokens / wall 5950.0.
* C1 + vision: prefill 7704.3, TTFT 34.07, decode 129.9, wall 34.548 s.
* C4 no-vision control: prefill 7537.7, 61.9 / 231.0, wall 182.452 → **vision on/off differs
  within ±3 % (noise); vision is CPU/RAM only** (reader loaded in 0.8 s, 28 threads; health
  `images: true`; `vision={enabled:true, available:true}`). Slots slightly differed 7690 vs 7760.
* The official v0.2.42 rule is unchanged: “All 10240 expert slots fit video memory only on a
  **32 GB** card” (`terminal/strata_control/qwen4_fit.py:304-307`; 16 GB ≈5800). UD-Q4_K_M
  (`vram_min_gib` 21.0) fits its *trunk* on 24 GB, not all experts.
* `v3 Compact` (15.26 GB file, ~12.9 GiB VRAM) can be fully resident, but it is a **different weight
  file** (base Qwen4-35B-A3B, not abliterated); the standalone `strata-q4-lite` is retired — all
  Qwen4 CUDA runs use the main `strata` built with `-DSTRATA_GEOMETRY=q4_lite`. Our abliterated
  UD-Q4_K_M goes the GGUF main route (same recipe as UD-Q4_K_XL).

## 1. Arms actually run (all under bench_mutex; no other GPU job; fresh server per arm)

Exe: `out-engine-q4lite\0.1.94-windows-x86_64-cuda-cuda13\strata.exe` (0.1.94, q4_lite;
build-id 64056e7d+cuda13). Vision: `build-vision\bin\strata-vision.exe` (CPU own tower, 0.2.25 line).
Model: abliterated UD-Q4_K_M → `model\abliterated\trunk40.gguf` (23,070,448,768 B),
`pack-UD-Q4_K_M`, uniform profile, PLE = abliterated shard2
(`R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\UD-Q4_K_M\…00002…gguf`), mmproj-BF16 (sha db3ccef7…).
Flags: `--pack … --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf <shard2>
--expert-profile … --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --max-context 262144
--kv int8 --kv-resident 32768 --spec 2 --suffix-draft 0 --lookup-max-t 0 --prompt-cache 0
--conversation-cache-mib 0 [--vision]`; C4 = server `"parallel":4` → `--batch 4` and
`STRATA_BATCH_DECODE_SHARE=0`. Prompt seed 1..C, 875,000 chars → 261,554 / 261,778 / 261,947 /
261,441 tokens. 4 requests all ok=True (64 generated each, drafts 0/0). Server ready 152.7 s (C4
vision) / 140.9 s (C1 vision) / 135.9 s (C4 no vision), not counted.

| arm | C | vision | prefill tok/s per lane (min–max, mean) | TTFT s | steady decode /lane | agg | window summary | wall s | prompt tok/wall |
|---|---:|---|---|---|---:|---:|---|---:|---:|
| `v242_abl_c4_262k_vision` | 4 | ON | 7678.6–7801.1 (7757.2) | 34.564–173.542 | 62.7 | 237.8 | 66 win, 3.79 rows, 15.94 ms | **175.92** | 5950.0 |
| `v242_abl_c1_262k_vision` | 1 | ON | 7704.3 | 34.07 | 129.9 | 129.9 | – (request `predicted_per_second`) | 34.548 | 7570.7 |
| `v242_abl_c4_262k_novision` | 4 | off | 7506.4–7555.5 (7537.7) | 35.208–178.338 | 61.9 | 231.0 | 67 win, 3.73 rows, 16.15 ms | 182.452 | 5737.0 |

C4 vision per lane (seed order): lane3 total 175.836 TTFT 34.564 pp 7678.6; lane1 175.882 /
103.685 / 7767.6; lane0 175.902 / 138.621 / 7781.6; lane2 175.914 / 173.542 / 7801.1 (its
request-level decode 65.2).
C4 no-vision: lane1 35.208 / 7555.5; lane0 106.154 / 7506.4; lane2 142.315 / 7540.2; lane3
178.338 / 7548.8 (decode 63.7).

Vision proof: `/health` → `"images": true`, `engine 0.1.94`, `context {native:262144,
max_positions:262144}`, `concurrency {serving:4, requested:4}`; case `vision={enabled:true,
available:true}`; engine log `strata-vision: own tower (qwen3vl_merger, 27 layers, width 1152)
loaded in 0.8 s, on the CPU, 28 threads`. (No picture was sent — vision was enabled, not exercised
with an image.)

## 2. Expert placement and memory (actual, from engine logs)

| arm | expert cache slots / 10240 | cache GiB | not on card | VRAM free after load MiB | GPU max MiB | slot sessions | KV resident / pinned |
|---|---:|---:|---:|---:|---:|---|---|
| C4 vision | **7690 (75.1 %)** | 14.09 | 2550 (~5.0 GB) | **761** | 23517 | 2.80 GiB | 32768 cells/layer; 2.58 GiB pinned RAM |
| C1 vision | **9255 (90.4 %)** | 16.96 | 985 (1.9 GB, logged) | **703** | 23474 | – | same |
| C4 no vision | **7760 (75.8 %)** | 14.22 | 2480 (~4.9 GB) | **787** | 23801 | 2.80 GiB | same |

Quote evidence (C4 vision log):
* `strata generate: --batch 4: the slot sessions take 2.80 GiB of VRAM on CUDA0 that the expert
  cache would otherwise hold`
* `strata generate: expert cache 7690 slots, 14.09 GiB of VRAM; policy is`
* `strata serve: 761 MiB of VRAM free with everything loaded`
* `strata generate: KV streaming: 32768 of 262144 cells per QSA layer in VRAM, the K/V in 2.58 GiB
  of pinned RAM`
* batch: `66 windows, avg 3.79 rows, 15.94 ms/window = run 14.84 (CUDA0 GPU-reach wait 10.59 +
  CPU experts 3.23) + commit 1.05 + emit 0.05 + adapt wait 0.00; … per layer-window: CPU experts
  2.36, VRAM hits 27.90, PCIe 0.07; routed entries per window: VRAM 1116.1 (91.0%), PCIe 2.8
  (0.2%), CPU 107.8 (8.8%); adaptive tier: 16 rounds, 959 experts swapped in`
* decode expert cache hit rate: `95.4% (19544 hits / 20480 lookups)` C1; C4 vision 74.8→80.3 % during
  admission, last printed 77.5 % (248/320); C4 no-vision ends 88.1 % (282/320).
* C1: `prefill: CPU share rule: the card's link reads 24.0 GB/s and 985 of 10240 experts are not
  on it (1.9 GB, a stream floor of 81 ms), 16 pool workers: chunks up to 3072 tokens take the share…`
  (C4 has no such line; not-on-card is 10240 − slots = 2550.)
* PLE: `strata: PLE table lock failed (SetProcessWorkingSetSizeEx(11498 MiB) failed (error 1314)):
  touching its pages instead` → `PLE table loaded (not locked) (--ple-io ram chosen by the
  residency policy) in 4.8 s`; table 10.7 GiB in RAM. (In the v0.2.40 runs the lock succeeded;
  this is an environment/privilege difference, one more caveat; PLE was still chosen RAM.)
* C4 no vision quotes: `expert cache 7760 slots, 14.22 GiB`; `67 windows, avg 3.73 rows, 16.15
  ms/window … routed entries per window: VRAM 1114.7 (92.2%), PCIe 1.6 (0.1%), CPU 92.1 (7.6%);
  adaptive tier: 16 rounds, 921 experts swapped in`; `787 MiB of VRAM free`.
* `mmap_fallback False` all arms. VRAM total 24564 MiB; nvidia-smi max 23.5–23.8 GiB used.

So at 24 GB / 262144 / C4 / vision the expert cache holds ~14.1 GiB of the 18.77 GiB routed
experts; ~1/4 of expert slots (2,550) are missing. Even at C1 vision 985 (1.9 GB) are off the card.
**The 4 slot sessions (2.80 GiB) + 512 MiB reserve + KV window/prompt borrow/workspaces** are what
leaves only ~14 GiB for experts at C4.

## 3. “Fully resident on 24 GB?” — source answer (unchanged in v0.2.42)

* `qwen4_fit.py:303-307` (v0.2.42): “All 10240 expert slots fit video memory only on a **32 GB**
  card; slots held by card size: 16 GB ~5800, 12 GB ~3800, 10 GB ~2700, 8 GB ~1500-2000”;
  `GGUF_EXPERT_SLOTS_BY_VRAM = ((32.0,10240),(16.0,5800),(12.0,3800),(10.0,2700),(8.0,1500))`.
* UD-Q4_K_M catalog entry: `vram_min_gib 21.0`, `extra_gb 26.0`, `trunk_view 23_070_448_768`,
  `top1 None`, `kl None`. vram_min is the “holds the trunk” floor, not “all experts in VRAM”.
  Our measured expert total 20,149,436,416 B = 18.77 GiB; 8785-slot Q4_K_XL C1 baseline used
  17.09 GiB. To get 10,240 slots of 1.97 MB need ~19.3 GiB just for experts → not possible alongside
  dense/embd (~2.7 GiB), 4 slot sessions 2.80 GiB, 512 MiB reserve and workspaces on 24 GiB.
* **Vision does not consume VRAM**: the Qwen4 GGUF reader is the CPU `strata-vision` (resident in
  RAM; 0.9 GB mmproj; doc says ~916 MB RSS); the main `--vision` is a bare switch (no
  `--vision-reserve-mib` in main generate.cpp — that flag exists only in the old standalone
  q4_lite code). With/without vision the cache slots / prefill / decode differ only ≈±1–3 %
  (arm-to-arm noise; vision-on was not slower here).
* **v3 Compact** (`.strata`, 15,262,613,504 B, sha 8719b8a8…cbf7; fit comment: Compact ~12.9 GiB
  VRAM “trunk 2.6 + experts 8.2 + reserve”, Balanced ~22 GB, Ultra ~29 GB) would be fully resident
  on a 24 GB card, but it is **not the abliterated model** (it is the base Qwen4-35B-A3B Strata
  weight file). There is no abliterated `.strata` tier. Also there is no `strata-q4-lite` target
  any more (Q4LITE_PACKAGE_BACKENDS=()); main `strata` with `-DSTRATA_GEOMETRY=q4_lite` IS the
  q4_lite-shape engine. Our route: GGUF (split → iq_pack → uniform profile → main strata).

## 4. Evidence: estimate vs actual

| quantity | pre-run estimate (preflight) | actual |
|---|---|---|
| C4 (vision) slots | 7.5–8.2k of 10240 | **7690** (vision), 7760 (no vision) |
| C1 slots | ~9k+ | **9255** |
| not-on-card | ~2–2.7k at C4 | **2550** at C4 vision (985 at C1) |
| expert GiB at C4 | ~14 GiB | **14.09** |
| vision VRAM | 0 (CPU reader) | 0 observed (761 vs 787 MiB free, noise) |

## 5. Comparison

### 5.1 v0.2.40 (base UD-Q4_K_XL, same flags, no vision) → v0.2.42 (abliterated UD-Q4_K_M)

| arm/metric | v0.2.40 Q4_K_XL | v0.2.42 Q4_K_M | delta |
|---|---:|---:|---:|
| C1 prefill | 7253.9 | 7704.3 (vision) | +6.2 % |
| C1 decode / TTFT / wall | 125.5 / 36.162 / 36.663 | 129.9 / 34.07 / 34.548 | decode +3.5 %, wall −5.8 % |
| C1 slots | 8785 (17.09 GiB) | 9255 (16.96 GiB) | 985 vs 1455 off-card |
| C4 prefill (mean) | 8042.9 | 7537.7 (no vision) / 7757.2 (vision) | −6.3 % / −3.6 % |
| C4 steady decode /lane | 58.8 | 61.9 / 62.7 | +5.3 % / +6.6 % |
| C4 agg | 220.6 | 231.0 / 237.8 | +4.7 % / +7.8 % |
| C4 wall | 170.157 | 182.452 / 175.92 | +7.2 % / +3.4 % |
| C4 slots / GiB | 7314 / 14.23 | 7760 (14.22) / 7690 (14.09) | +446 / +376 slots |
| C4 prompt tok/wall | 6151.5 | 5737.0 / 5950.0 | −6.7 % / −3.3 % |

These are **not a controlled engine A/B**: different model file (Q4_K_M abliterated vs base
Q4_K_XL), new snapshot (0.1.94 vs 0.1.92), plus the PLE-lock difference. v0.2.42 prefill at C4 is
a bit lower, decode a bit higher; C1 is better. The big picture (≈75 % resident at C4) is unchanged.

### 5.2 vs our ninfer q4native (base matrix 2026-12-20, 262k same text; not abliterated)

| metric | ninfer q4native (base, build 8c585e16c) | Strata v0.2.42 abliterated | read |
|---|---:|---:|---|
| C1 prefill tok/s | 7460 | 7704.3 | Strata +3.3 % |
| C1 decode tok/s | 113.6 (64-norm 115.4) | 129.9 | Strata +14.4 % |
| C1 wall s | 35.74 | 34.548 | Strata −3.3 % |
| C1 prompt tok/wall | 7318 | 7570.7 | Strata +3.5 % |
| C4 prefill mean tok/s | 6655 (6570–6800) | 7757.2 | Strata +16.6 % |
| C4 decode | per-request active: 24.4–71.5 (mean 47.3), Σ 189.2 | steady window 62.7 / agg 237.8 | different metrics; not directly comparable |
| C4 TTFT s | 149.0–159.9 | 34.564–173.542 | Strata admits serially (first early, last late) |
| C4 wall s | 160.92 | 175.92 | ninfer −8.5 % |
| C4 prompt tok/wall | 6505 | 5950.0 | ninfer +9.3 % |

Caveats: the q4native matrix is the *base* (non-abliterated) model; the abliterated q4native tuned
service has no canonical 262k/C4 benchmark (only live 76k/90k-prompt vision samples: prefill
6,679.7 / 6,905.8 tok/s, C4 k4 vision, single samples). q4native also uses DFlash2 drafting (k4)
in the live service and different quantization (q4_g64_fp16), while Strata here is **no-spec**
(draft 0/0); treat the decode comparison as indicative only. Still: Strata C1 is at/above q4native
base on all metrics, C4 prefill is well above, but C4 end-to-end wall stays ~9 % behind ninfer
(serial admissions).

## 6. Caveats / non-claims

* One repetition per arm; arms ran in order C4 vision → C1 vision → C4 no-vision. Vision-on vs
  vision-off deltas (+2.9 % prefill / +2.9 % decode / −3.6 % wall) are within run-to-run noise and
  not a claimed vision speed effect; the slot difference (7690 vs 7760) likewise.
* no MTP / DFlash2; no-spec. Vision was enabled and loaded but no picture request was sent.
* PLE table lock failed in all three v0.2.42 runs (`error 1314`, SetProcessWorkingSetSizeEx) →
  `PLE table loaded (not locked)` while v0.2.40 runs had it locked; 10.7 GiB still `--ple-io ram`.
  This is an environment/privilege difference to keep in mind; PLE RAM read worked.
* Source snapshot has no git metadata; version from docs/data/release.json + `--version`.
* Did not touch service/default/release.

## 7. Files

`H:\dshworkfiles\strata-0242\`: `PREFLIGHT.md`, `REPORT.md`, `build_q4lite_0242.cmd` (+log),
`build_vision_0242.cmd` (+`build_vision.log`), `make_config.py`, `configs\v242_abl_*`, `run_case.py`,
`strata_wave.py`, `analyze.py`, `capture_placement.py`, `results\v242_abl_*.json` (+case),
`results\SUMMARY_v0242.json`, `logs\serve_v242_abl_*.log` / `server_*.out` / `gpu_*.csv`,
`model\abliterated\` (trunk40, pack, profile), `out-engine-q4lite\0.1.94-windows-x86_64-cuda-cuda13\`,
`build-vision\bin\strata-vision.exe`.
