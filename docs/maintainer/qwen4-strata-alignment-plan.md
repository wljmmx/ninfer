# Qwen4 q4native Strata 4f07a6b18 alignment plan (2026-12-19)

## Status — 2026-12-20 23:45 candidate built/gated, RELEASE BLOCKED (unpublished test)

- **Release BLOCKED / unpublished candidate only**: user instructed that no release may be
  generated until newly identified unresolved limitations are fixed. A candidate folder from
  commit `ffb7b45e4` was generated before that instruction and was renamed to
  `R:\infer-a3b-release-20261220-UNPUBLISHED-TEST` with `UNPUBLISHED-TEST.txt`; it has **no
  `SHA256SUMS.txt`** and its manifest is not finalized. Do not distribute or treat it as a
  release. The previous `R:\infer-a3b-release-20261217` is untouched and remains the last release.
  The candidate contains `ninfer.exe` / `ninfer-serve.exe` / `ninfer_bench.exe` + runtime DLLs,
  `console/`, `docs/`, `profiles\q4_expert_profile.bin`, `manifest.json`. Gate-only binary
  `build-win\apps\ninfer-perplexity.exe` is from the same build/commit.
- **Gates (clean env)**: 24-id golden
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`;
  PPL `overall 1441 0.161607 1.175399`; canonical short bench (run2)
  pp4096 **12120.58 ± 74.80**, tg128 **181.93 ± 0.63** (run1 12173.41 / 181.85; reference
  11,939.84 / 182.10). Strict-recipe 4k gates: C1 4k64 `839c71ae` (pool), C8 4k24 8/8 with
  hashes all in the §154/§161/§163 outcome pool. Unit `controller recipe: ok`, `kv_checkpoint ALL OK`.
- **Recipe gate** (`NINFER_CONTROLLER_RECIPE=1` + `NINFER_EXPERT_PROFILE` only): auto C1/C2/C4/C8
  4k smokes 1/1, 2/2, 4/4, 8/8 (`finish=length`); `/control/state.recipe` showed
  `q4native-262k-c1/c2/c4/c8`, the expected `startup_env_defaults` (C8 = EC15300/slots49152/state8/
  chunk4096/ALLOW_BIG/keep_tail=0), live Q 1/8/8/8 and `restart_required=[]` at startup.
  C1 three-mode round-trip auto→performance→stable→auto: all POST 200, hashes all `83349930`;
  restart_required `[]` → `[KEEP_TAIL_CAPTURE]` → `[EC, STREAM_SLOTS, HOST_TIER_WINDOW, ALLOW_BIG,
  PREFILL_CHUNK(option)]` → `[]`; live Q 1, turns 3→8→1→3. Free after: 921.8 / 741.6 / 697.9 /
  816.8 MiB (C1/C2/C4/C8 auto).
- **262k performance snapshot** (reference, §184/§187 env-injected; not re-run under the gate on
  final HEAD): C1 prefill 7550, decode 133.6–137.2 vs Strata no-spec 123.8; C2 7455 / decode-lane
  88.3; C4 7170 / wall 150.06 / free 734.4; C8 6625 / wall 324.4 / free 844.2 / decode-lane
  31–32 (post-reboot no-FAST; pre-reboot FAST 48–51). Real Strata no-spec reference (C1/C2/C4/C8)
  and full tables are in the 2026-12-20 release notes.
- **Release-blocker work (2026-12-21 00:25, §195)**: (A) DFlash2+streamed-QSA 262k verify crash
  root-caused (`qsa_tier_event` read an empty `active_qsa_table_rows_host_` span in `qsa_mix`) and
  fixed with a `tier_event_row` guard; console-mode vision+dflash2 262k C4 starts (15.1 s ready)
  and answers `OK` on a 139-token prompt (2.2 s). (B) recipe startup auto-safe: free_gpu <22750 MiB
  → chunk2048; <22500 → EC14000/slots32768/state1/chunk2048; `NINFER_RECIPE_AUTO_SAFE=0` disables,
  thresholds env-overridable; console tuned preset gets the NVML free check; `/control/state.recipe`
  adds `auto_safe` + `prefill_chunk`. Fresh auto: C4 free 922.0, C8 1042.8 MiB at free_gpu 23036
  (thresholds not triggered); forced-branch runs validate both downgrade actions. (C) controller
  recipe owns C1 chunk=4096 (CLI `--prefill-chunk 8192` logged chunk=4096); C8 chunk4096+EC15300
  confirmed; no code fix for >4096 route/GPU-wait growth (not WDDM).
- **Known limits / remaining**: C8 loop T2 unsupported; streamed 262k QSA tier restore unsupported
  (`NINFER_TIER_PLE` default off, non-streamed C2/32768 restore OK, LMCache `CachedCheckpoint` PLE
  fields missing); WDDM free <500 slow (guard 600 warn; recipe/console auto-safe free check added);
  C1 chunk>4096 degrades; C8 chunk4096 requires EC15300. Not done: gate-level long 262k throughput
  re-measure, stable long-sequence benchmark, C4 performance independent 262k A/B, C8 loop T2.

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
