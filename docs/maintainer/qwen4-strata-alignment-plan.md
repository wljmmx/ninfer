# Qwen4 q4native Strata 4f07a6b18 alignment plan (2026-12-19)

## Status — 2026-12-21 19:05 FINAL2 RELEASE (`R:\infer-a3b-release-20261221-final2`)

- **Released (final2)**: `R:\infer-a3b-release-20261221-final2` from clean HEAD **`2d5e62586`**
  (`ninja: no work to do`). 4 programs + DLLs + `console/` + `docs/` + `profiles\q4_expert_profile.bin`
  + `manifest.json` + `SHA256SUMS.txt`. Prior `20261221` / `20261217` / `UNPUBLISHED-TEST` untouched.
- **Key gates on this build**: 24-id/PPL golden for q4native (0.161607/1.175399), precision
  (0.163670/1.177825) and e2 (0.161579/1.175366); units `controller recipe: ok` / `kv_checkpoint ALL OK`;
  canonical bench run2 pp4096 12378.37±5.43 / tg128 **145.29±4.19** (run1 12309.31/131.55; decode lower
  than old 184.80 — recorded actual); strict 4k C1 `839c71ae`, C8 8/8 pool; recipe smokes C1 three-mode /
  C2 / C4 / C8 all pass with `NINFER_TIER_PLE=1`, non-loop governor enabled=true active=false, auto_safe
  false chunk4096 restart=[] (free_after 1134.9 / 922.3 / 887.3 / 1001.3); adaptive default probe hot_set
  policy=auto adaptive=true bucket=4k profile `...q4native\profiles\expert-profile-4k-rk4v4.bin`;
  C4 loop 43/43 (governor enabled=true active=false); console JS `console loop dropdown: ok`; dflash
  console smoke ready 11.1 s, 139-prompt OK 2 tokens 2.10 s.
- **Features**: task-11 adaptive hot-set default q4native+precision (§240/242/243/244); per-variant recipes
  and WDDM governor all variants with per-bank shrink (§230/231/235/227); runtime multi-T console/auto
  (§222/224); Qwen4 T2/T3, 27B T2/T4/T8 C1-C4, Flash-Next T2/T4/T8 C1; external tier/LMCache T2 C1/C2 +
  T3 C1; Flash-Next IQ3 full artifact, Path A native full negative (host capacity), Path B IQ int8 opt-in
  +2–4% only.
- **Limits**: T>8 rejected; no golden for 27B/FlashNext; 27B C8 untested; Qwen4 dual-coda T>3 unavailable;
  T2/T4 multi-outcome accepted; full-262k loop long not measured; WDDM pool shrink one-way until restart
  and loop-runtime governor is enabled by default (§227; the transient §226 default-off was reverted);
  LMCache sidecar default recipe-only; Path B default off; adaptive long cross-bucket not long-run;
  canonical bench decode drop recorded above.
## Status — 2026-12-21 02:10 FINAL RELEASE (`R:\infer-a3b-release-20261221`)

- **Released**: `R:\infer-a3b-release-20261221` from commit **`6fcc0b89f`** (clean tree; final rebuild
  `ninja: no work to do`). Folder = 4 programs (`ninfer.exe`, `ninfer-serve.exe`, `ninfer-perplexity.exe`,
  `ninfer_bench.exe`) + runtime DLLs + `console/` + `docs/` + `profiles\q4_expert_profile.bin` +
  `manifest.json` + `SHA256SUMS.txt`. `R:\infer-a3b-release-20261217` retained; the unpublished
  2026-12-20 candidate (`...-UNPUBLISHED-TEST`) is not a release and was not touched.
- **Gates (final build, clean env)**: 24-id golden
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
  PPL `overall 1441 0.161607 1.175399`; canonical short bench run2 pp4096 **12352.75 ± 5.26**, tg128
  **184.80 ± 0.52** (run1 12368.81 / 185.32; reference 11,939.84 / 182.10). Strict-recipe graph:
  C1 4k64 `4bc1b213` (pool), C8 4k24 8/8 all hashes in §154/§161/§163 pool. Unit `controller recipe: ok`,
  `kv_checkpoint ALL OK`.
- **Recipe gate** (gate + `NINFER_EXPERT_PROFILE` only): auto C1 free 1116.0 (three-mode), C2 935.2 (2/2),
  C4 895.2 (4/4), C8 1016.0 MiB (8/8), `auto_safe=false`, `prefill_chunk=4096`, loop flags false,
  `restart_required=[]`; free_gpu 23036 → auto-safe none. C1 auto→perf→stable→auto POST 200 all,
  hash 83349930, restart lists unchanged. C1 `--prefill-chunk 8192` still logs recipe chunk=4096.
- **Loop T=2** (local prefix reuse default; docs §196–201): full A gates C1 graph/eager, C2 lanes2,
  C4 lanes4, C8 lanes8 = 43/43. Final-build C8 loop default (harness, controller auto, no explicit
  keep-tail env) = **43/43**: `loop_runtime_requested=true`, `loop_capture_override=true`,
  `KEEP_TAIL_CAPTURE=1`, `restart_required=[]`, ready 13.59 s; non-loop C8 auto logs `keep_tail=0`.
  Limits: only T=2 tested; T>2 untested; external LMCache/tier T>=2 safe miss; T2 multi-outcome
  accepted; local loop sidecar 64 MB/pass/ckpt; long T2 test = 6084/6091-token prompt at 262144 max
  context (cached 6078), not a full 262k-token prompt.
- **Tier/LMCache** (NINFER_TIER_PLE default off): with `=1`, streamed 262k QSA tier restore +
  C1/C2 262k real WSL 6555 roundtrip OK (cached 6008, C2 two-lane concurrent OK; §192/§193/§198).
  WAL v2 no sidecar (safe miss); T>=2 external restore refused.
- **Blockers**: DFlash2+streamed-QSA crash fixed (§195; final console smoke ready 11.1 s, 139-token
  prompt OK 2 tokens 2.10 s); WDDM recipe/console auto-safe (§195); C1 chunk>4096 recipe cap; C8
  chunk4096+EC15300. 262k performance snapshot unchanged (§184/§187 env-injected reference): C1 7550 /
  133.6–137.2, C2 7455 / 88.3, C4 7170 / wall 150.06, C8 6625 / wall 324.4 / free 844.2 / 31–32.
- **Known limits**: as in the 2026-12-21 release notes. Not done: gate-level long 262k throughput
  re-measure, stable long-sequence benchmark, T>2 loop, full-262k T2 prompt.

This is the active implementation plan for the 24 GB RTX 4090 Qwen4-35B-A3B q4native work.
Strata reference checkout: `H:/TeleAgentWorks/.temp/strata-official` at `4f07a6b18`
(2026-12-16, 0.2.33, 2781 commits after the previous 0.1.71 snapshot). The detailed audit is in
the maintainer session and `docs/maintainer/qwen4-qsa-sparse-gqa-occupancy-redesign.md` §59-144.

## Scope update 2026-12-19 23:56 (user)

- KV context target: **262k**, stretch **1M** context.
- Evaluation concurrency: **C=8** (`--max-concurrency 8`), not only single lane.
- Report per-lane and aggregate decode / prefill throughput, KV memory reservation and correctness.
- Targets remain prefill >=7k tok/s and decode 150-180 tok/s **in the C=8 scenario**.
- Current host-leg full-token graph is captured for batch 1 only (`ordinary_batch_limit=1`);
  C=8 currently falls back to eager and must be measured / addressed (multi-lane graph or a
  throughput-oriented fallback). KV capacity for 8 x 262k (and 1M) must be re-checked against the
  24 GB budget before claiming production readiness.

Milestone 23:56:
- seat-preserve / static placement / FULL_PIN / host_leg graph: 4k-char + 64 new decode 146-158 tok/s,
  40k-char prompt decode 132.7, prefill 5.60k.
- The earlier 101.5 arm did NOT use host_leg (no FULL_PIN mapped alias); it was the split
  planned_tier fixed-set path.

## Baselines (do not regress)

- canonical short-context benchmark: prefill 11,939.84, decode 182.10 tok/s.
- best long-context prefill: 12k prompt 6.6k (1.8s), 95k prompt 2.7-2.9k (33-36s).
  Recipe: profile seat fix (18f4df635), `NINFER_CPU_SPLIT_FAST=1`, `NINFER_EXPERT_PROFILE=...`,
  `NINFER_EXPERT_HOST_ARENA_MB=19000`, `NINFER_PREFILL_HOST_FULL=1`,
  `NINFER_PREFILL_FAST_SET=1`, `NINFER_HOST_FULL_PIN=1`, `NINFER_PREFILL_HOST_ALIAS=1`,
  `NINFER_QSA_INDEX_LEAF_HOST=0`.
- best decode: static learned profile + CPU_SPLIT_FAST ≈58 tok/s.
- graph-doorbell prototype: token-exact after bd8abf131 but 54.7 vs 61.5 baseline, no gain.
- release NOT updated on 2026-12-20: packaging was stopped/unpublished per user instruction
  (`R:\infer-a3b-release-20261220-UNPUBLISHED-TEST`, not a release); `R:\infer-a3b-release-20261217`
  remains the last release.

## Root cause of the gap (Strata source facts)

- Strata now represents a Q4S expert as **one blob** (`q4s_header.hpp:13-32`) and pins the full
  header+body in one mapped pinned tier (`expert_source.cpp:7835-7894`).
- Strata's tier is **built at load** (budget = MemAvailable - max(3GiB, RAM/10),
  `generate.cpp:11682-11782`), profile-prioritized. CPU and GPU read the same bytes.
- Strata profile is an initial ranking; default adaptive runs at **window boundaries**
  (`generate.cpp:1290,1319,18035-18118`; gain1.5/swaps96), not per-layer host admission.
- Strata decode dispatch publishes a GPU plan first (VRAM hit + PCIe sources/targets), lets the
  GPU work, then starts CPU rows (`expert_source.cpp:5650-5869`).
- Strata graph modes: all-resident zero-doorbell (`verify.cpp:1692-1727,4307-4340`), partial
  device plan/hits (`1739-1753`), and host doorbell with independent flags for plan / PCIe DMA /
  CPU rows plus shared-expert fork (`4372-4458`, `4192-4195`).
- Strata 4090 default kernel stack is in `nv_defaults.cpp:140-174` (includes PREFILL CPU share
  NT=32, MAX=6144); 83de's QSA INT8 p2/p2t optimizations are opt-in and cannot be dropped in
  for our rk4v4 kernel.

## What our implementation still does differently

1. Per-token, graph-external `refresh_split_placement` + host scans 40x3x256 masks
   (`ffn.cpp:3147-3220`, `decode.cpp:780-821`, `expert_stream.cpp:3838-4060`). Strata all-resident
   has no such work.
2. Captured body still runs admission/seat/free-list/upload/mirror per layer
   (`ffn.cpp:1714-1962`, `2280-2346`); Strata changes residency only at window boundaries, never
   inside the graph.
3. Three banks (gate/up/down) have separate slots/masks; a half-resident expert falls back to
   CPU, wasting the other banks' slots (`ffn.cpp:3692-3695`).
4. Pinned host tier is not the default GPU path (`expert_stream.cpp:6874-6880`); doorbell does
   synchronous host->ensure inside the service thread (`ffn.cpp:2500-2506`).
5. Doorbell wait blocks the shared expert: signal -> wait -> merge -> shared
   (`ffn.cpp:3218-3219`, `3888-3930`); no shared fork, no wait+copy fusion, no hit-in-combine.
6. Service thread per-layer copies `Job`, rebuilds masks with vector<bool>, allocates scratch
   (`ffn.cpp:2256,2485-2497,2519`).
7. Static seat partition + per-layer `moe_pool_admit` fight each other; Strata uses calibrated
   ranking plus window-level adaptive.
8. Prefill chooses host-full vs GPU, not Strata's per-expert/token CPU share (NT32/6144).

## Implementation order (each step: env-gated, default unchanged, correctness first, measure,
## commit, append a section to qwen4-qsa-sparse-gqa-occupancy-redesign.md)

### P0-0 Diagnostics (this turn)
- Run baseline with all prototype envs off; measure `[stage]`, coverage, `refresh_split_placement`,
  all-resident coverage and host_submit. Save logs and record numbers.

### P0-1 Zero-doorbell all-resident captured body
- If the decode resident set covers all routed experts for the window (static learned profile
  decode path), capture a body with **no host placement refresh, no signal/wait, no mapped
  merge**, just `routed_swiglu(MaskOnes, AddResidual, residual)` like the existing missing==0
  branch. Keep the graph-doorbell prototype behind its env.
- Acceptance: 64-token greedy identical; decode >= baseline (target >100 if ring overhead gone);
  graph captured with no per-layer wait.

### P0-2 Whole-expert / single-slot residency
- Make gate/up/down seat decisions one transaction per (layer,expert), keys `(layer,expert)`.
- Minimum: no half-resident expert; common variable-size allocator or same-transaction upload.
- Acceptance: same VRAM covers more routed experts; no fallback due to partial bank.

### P0-3 Pinned host tier default + PCIe lane
- Build tier at load from calibrated profile (budget rule above); GPU may read mapped tier or
  DMA staging; CPU reads the same bytes. Auto pcie share (0.5-1.0 sweep), not forced 1.
- Acceptance: >90% tier-resident misses usable by GPU; CPU only remainder; A/B decode gain.

### P1-1 Multi-stage concurrency
- Fork shared expert to another stream after publishing doorbell; PLE gather overlap; fuse
  wait+copy and hit add into combine; independent PCIe flag.

### P1-2 Service zero-alloc / prefetch / pool parallelism
- Preallocated immutable per-(layer,slot) jobs, generation-based seen stamps, persistent small
  decode scratch; asynchronous source prefetch; expert×token jobs for whole CPU pool.

### P1-3 Profile/adaptive
- Use calibrated STRP profile; window-boundary adaptive (gain1.5/swaps96, decay); static seat
  partition only as A/B.

### P1-4 Prefill CPU share
- Per-expert/token share (NT32/MAX6144) with init-time pinned staging and measured CPU vs GPU
  costs; A/B TTFT. Keep host-full path available.

### P2 QSA/KV
- Verify host-tier window covers long context; evaluate INT8 p2/p2t or rewrite split2/cp.async/
  coalesced QKPV for rk4v4. Do not directly apply INT8 kernels.

### Final
- Gates done 2026-12-20 (24-id/PPL, controller auto/performance/stable/loop unchanged, VRAM
  safety checks), but **release is blocked** by user instruction until newly identified unresolved
  limitations are fixed; only the unpublished candidate folder exists (see the status block at
  the top).

## Immediate measurement recipe (baseline, prototype envs OFF)

```
python .temp/qsa_stream/run_wave.py --name p0base --lanes 1 --chars 40000 --max-new 64 \
  --max-context 262144 --max-concurrency 4 --prefill-chunk 1024 --timeout 180 \
  --ready-timeout 120 --no-wddm-budget --arg=--spec --arg=none --arg=--draft-tokens --arg=0 \
  --env NINFER_CPU_SPLIT_FAST=1 \
  --env NINFER_EXPERT_PROFILE=H:/TeleAgentWorks/ninfer-4090-port/ninfer/.temp/qsa_stream/q4_expert_profile.bin
```

Optional timing envs: `NINFER_STAGE_TIMING=1 NINFER_SPLIT_TIMING=1 NINFER_FFN_SPLIT=1`
(and for graph work `NINFER_O1_DEBUG=1`). All `*_DOORBELL_GRAPH`, `POOL_ADMIT`, `POOL_SEAT`,
`POOL_UPLOAD` must be OFF for the real baseline.
