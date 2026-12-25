# task131 — Strata prefill comparison, expert-pool A/B, and opt-in graph improvements

Date: 2026-12-25. Base `07f46fd14`; RTX 4090 24 GB (sm_89), CUDA 13.5. Team audit reports and raw
arms are under `.temp/task131/` and `.temp/task130/arms/`. All builds/GPU runs used the single
exclusive gate `.temp/task131/resource_gate.py` (see `TEAM_PROTOCOL.md`); live engine was stopped
only for the GPU window and restored from the unchanged final7 release on PID 80104 (`/health` ok).

## 1. Strata 7.7k vs NInfer 2k: separate the measurement/length terms from the code terms

Source-verified in `H:\repo-current\.temp\strata-0242` (v0.2.42 / engine 0.1.94):

- The Qwen4 main path is `engine/src/prefill/prefill.cpp` + `prefill/gemm.cu` + `prefill/moe_fused*.cu`.
  `hy4flash_gguf/prefill_moe.cu` / `pgemm/prompt_gemm.cu` are the **Hy4-Flash** family, not Qwen4
  (`program/generate.cpp:4430-4456`). Do not cite those as Qwen4 evidence.
- Strata's reported C4 prefill **7757.0 tok/s** is `Σprompt_n / Σprompt_ms`, not four simultaneous
  lanes. `Σprompt_ms / wall = 134.94 s / 175.92 s = 0.767`; tokens/wall is **5950.0 tok/s**. The
  prompts are admitted/processed serially. `prompt_ms` is the whole prompt wall including every
  chunk and the first chunk (`program/generate.cpp:27656,32342,36277-36280`).
- NInfer's task130 C4 4K value **589.07 tok/s/lane** is four lanes sharing one 7.0567 s merged
  pass; aggregate is `16384 / 7.0567 = 2321.8 tok/s`. Its old 8046.8 was the merged-prefill
  accounting bug fixed in task130.
- Length is the other major term. Warm C1 4K in this geometry measures ~1.98–2.10k tok/s for the
  first/only chunk; NInfer's long prompt average rises with amortization. Task116's old EC14900
  curve is 4K 1980, 32K 3433, 114K 3480; earlier live task119 (EC17000, chunk2048, DFlash2 k4)
  measured 76,104 tokens 11.393 s = 6679.7 tok/s and 90,104 tokens 13.048 s = 6905.8. Subtracting
  the measured first 4K chunk leaves ~7.7–7.8k steady, close to Strata's long-prompt 7.7k.
- The two runs are not identical: Strata used abliterated UD-Q4_K_M in-place K-quant GGUF,
  **no spec**, 261k-token prompts, K-quant fused kernels; task130 used base q4native
  (q4_g64/q5_g64 re-encoding), DFlash2 k4, 4K prompts, EC14900/chunk4096. Task119 used
  abliterated q4native with EC17000/chunk2048. There is no Strata 4K measurement, so a pure
  “NInfer code is 3.5x slower” conclusion is not supported.

### Real code-path differences found in Strata source

- Prompt experts: Strata defaults to **fused int8 prompt kernels** and streams non-resident
  experts through a ring whose next batch's copies overlap compute (`prefill.cpp:7546-7687`);
  the C4 vision log records `prompt experts on the fused int8 kernels`, 32/40 layers fused and
  8 int8, with 7690/10240 slots resident.
- Dense GEMM: Strata uses W8A8 INT8 tensor-core cuBLAS (`prefill/gemm.cu:2538-2583`; log
  `prefill gemm: W8A8 INT8 Tensor Core path active`) with FP16/BF16 fallbacks.
- NInfer q4native takes the **dynamic split prefill** path (`RoutedMoeParameters` + `ExpertStream`,
  `ffn.cpp:3148-...`; `host_leg_prefill_family` is only ggml K-quant Qwen4-35B, not q4_g64).
  Each layer does route-id D2H + sync + `ensure()`/upload + masked compute. The q4native default
  grouped gate/up kernel is BF16 W4A16 (`grouped_swiglu.cu:128-133`); int8 MMA is opt-in
  (`NINFER_MOE_INT8_MMA`) and earlier measurements show it is slower and changes PPL/greedy.
- NInfer's ggml dense path already defaults to dequant-BF16 + cuBLAS; forcing
  `NINFER_LINEAR_CUBLAS` made no difference (2021 vs 2020 tok/s in task130). The q4native dense
  weights are a different native rowwise format not covered by the W4A8 5120-shape path.

## 2. Controlled A/B that confirms the biggest current lever: expert-pool size

All arms use the same binary/env except the listed variable; live stopped, resource gate held.

| arm | prefill tok/s | decode tok/s | total s |
|---|---:|---:|---:|
| C1 4K warm, EC14900 (task130 p2) | 1980.1 | 122.67 | 2.711 |
| C1 4K warm, **EC17000** | **2624.31** | **130.55** | **2.136** |
| C1 114,688 prompt, EC14900 | 3400.25 | 108.36 | 34.48 |
| C1 114,688 prompt, **EC17000** | **4809.84** | **118.65** | **24.52** |
| C4 4K bench, EC14900 state4 slots49152 | 589.07/lane | 82.65 | 10.29 |
| C4 4K bench, **EC15700 + QSA slots32768** | **667.79/lane** | **86.54** | **9.15** |

C4 live-like natural server (state1, QSA49152, 4 concurrent ~4K requests, max_new64):
EC14900 wall 8.88 s / free 2553 MiB / governor 0; EC15700 wall 8.35 s / free 1852 MiB / governor 0.
Pure EC17000 at C4 (state4) overcommits (`wddm-guard`, 179 tok/s, governor entered), so **do not
raise EC blindly**. EC17000 also failed MTP (379 tok/s, WDDM). The safe knob is a memory trade:
reduce QSA slots (32768) to fund EC15700, or use state1 with EC15700 only after a full 262k
sustained memory gate. This was not made the default in this task; prior notes record EC15500
and state4 hitting the governor. It is the first recipe to gate for the next release.

## 3. Opt-in graph improvements implemented (both default OFF)

### DFlash2: `NINFER_POOL_NODE_FUSE=1`

`.temp/task131/graph-device/proposed-pool-node-fuse.patch` was applied to HEAD 07f46fd14.
- `admit_launch`: three runs still run three seat kernels in order, but expand is now the existing
  batched `moe_expand_expert_placements_batch` (3 launches → 1); the three doorbell waits on the
  same layer done word become one (3 → 1). Off leaves the original path unchanged.
- Node count on C1 graph: **1817 → 1657** (−160 nodes/round; `NINFER_DECODE_NODES=1`).
- Warmed C1 k4 repeats (same binary, graph off/fuse): decode 121.30→122.12 and
  120.29→122.57 tok/s (+0.7%, +1.9%); prefill unchanged within noise; acceptance identical
  (147/174, 45 rounds).
- Natural server C1 k4 graph+fuse vs matched eager: decode **85.6 vs 80.6** (+6.2%),
  wall **4.499 vs 4.864 s** (−7.5%), TTFT 1.477 vs 1.655 s; both hash **96475b5d9c09b7ef** and
  accepted **142/451**, rc0, governor 0. C4 natural graph+fuse also finished 8.02 vs eager 8.88 s,
  but C4 warmed bench still favors eager (graph 77.43 decode / 9.71 total vs eager 86.23 / 8.94).
  Therefore Finish graph remains opt-in; the node fusion is a win *inside* that path.

### MTP: `NINFER_MTP_GRAPH_ROUND=1`

`.temp/task131/mtp-graph/proposed-mtp-round.patch` was applied. With the env set (default off),
graphs.cpp captures `SpeculativePhase::Round` (verify+accept+alignment/AR draft) and decode.cpp
launches it once; off keeps the existing VerifyAccept + sync + eager Draft split. The switch is
refused automatically if `NINFER_MTP_QSA` or the draft-probe/SKIP_DRAFT envs are set.
- C1 k3 warmed bench: split graph 94.39 decode → **Round 98.14** → **Round + node fuse 98.70**;
  eager remains higher in the bench (105.2).
- Natural server C1 k3 Round+fuse vs matched eager: decode **91.5 vs 89.5** (+2.2%), wall
  **4.098 vs 4.170 s** (−1.7%), accepted 148/319 and hash **64c3ffa335f705ec** identical, rc0.
  C2/C4 Round coverage was not rerun here; keep it opt-in.

## 4. Correctness and live state

- All three variant 24-id/PPL gates after the final patches: exact golden values and rc0
  (q4native `0.161607/1.175399`, precision `0.163670/1.177825`, e2 `0.161579/1.175366`).
- `resource_gate.py` serialized every build/GPU command; resource.log shows no overlap. No
  production default/live launch args were changed.
- Live restored from final7: engine PID **80104**, `/health` ok; tuned preset EC14900, graph envs
  absent, `[pack-graph] captured seq=0 rows=8`, no `pf-mirror` lines. Release binaries were not
  replaced; build-win apps contain the two opt-in patches.
