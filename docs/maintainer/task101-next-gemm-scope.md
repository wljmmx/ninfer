# task-101 — scoping note for a new exact DFlash kernel (CPU-only, 2026-12-24)

Status: **C1 CPU spike complete: not profitable; task101 parked.** No rewrite
started, no build/GPU in this pass. Token is elsewhere.

## Baseline and global ceilings (k12 C1 eager, pack graph, window-off)

- Current draft median: **1.381 ms/round** (block 0.647, head 0.470, context
  ~0.14, select/other ~0.11).
- Final k12 run: 4.197 s wall, TTFT 1.37 s, 168 accepted / 1002 proposed =
  83.5 rounds for 256 tokens; decode phase ~2.827 s → **~33.9 ms/round**.
- Therefore **draft is ~4.1% of a round**, so *zeroing the whole draft* is only
  ~4.1% end-to-end. Individual components have much smaller hard ceilings:

| component | per-round | ceiling of zeroing it | realistic new-kernel upside |
|---|---:|---:|---|
| whole draft | 1.381 ms | ~4.1% | — |
| block() | 0.647 ms | ~1.9% | 10–20% block cut → 0.2–0.4% overall |
| steady block Q4 GEMM (`gemm4_rows_kernel<2,2,2>`) | ~0.18 ms (28 launches × 11 rounds in trace) | ~0.53% | 20–50% cut → 0.1–0.26% overall |
| head (remaining after tile24) | 0.470 ms | ~1.4% | bandwidth-limited; 10–20% cut → 0.15–0.3% |
| context/KV | ~0.14 ms | ~0.42% | KV fuse / sync removal ≤0.4% |

These are **round-level** ceilings; any speedup only matters through the 4.1%
draft share. This is why another large draft-only kernel rewrite has poor ROI
without changing acceptance or target-verify work.

## Important attribution correction from the previous trace

The earlier nsys trace (`max-new 32`, 4,034-token prompt, 11 draft rounds)
showed `gemm_tc_kernel<true>` = 69.6% of `strata::kernels` time, but that is
**prompt-context construction**, not `block()`. `df2_gemm(..., prefer_tc=true)`
is only called from `record_context` (pack_drafter.cu lines 465/472);
`run_block16`/`run_block8` pass `prefer_tc=false`. The 3,504 `gemm_tc` instances
are ~701 context chunks, matching the 4,034-token prompt build, not 11 decode
rounds. `kv_ring_bf16_kernel` (2,920 instances = 4 layers × ~730 chunks),
`rms_quant_kernel` and `rope_table_inv_kernel` counts are likewise prompt-heavy.
Do **not** approve a `gemm_tc` rewrite for steady `block()` on that number.

What survives for steady block: `gemm4_rows_kernel<2,2,2>` has 310 instances =
**28 launches × 11 rounds** (4 layers × 7 Q4 GEMMs), so steady block GEMM is
~0.18 ms/round (trace overhead caveat). `gemm_tc` belongs to the ~0.14 ms
context subphase and its ceiling is ~0.4% overall.

## Candidate scoping (ordered by value/risk; none approved here)

### C1 — fixed-width Q4 kernel CPU spike — **closed, not profitable**

Inspected `gemm4_rows_kernel<WARPS=2,R=2,UNR=2>` (the auto variant 17 used for
every steady block GEMM) line by line. The main loop **always computes all 8
columns** (`for c=0..7`, fully unrolled); `WARPS`, `R` and `UNR` are already
compile-time template parameters; `ncols` appears only in the epilogue helper
`df2_reduce_store_cols` (`if (c >= ncols) break;`). The mainloop has no
predicate, loop trip count or work item depending on ncols to remove.

Therefore a fixed-ncols(8) specialization would remove only a few epilogue
branch instructions, not any GEMM work. Expected gain is effectively **zero**
(far below the already tiny 0–0.1% end-to-end bound); it is not clean or
profitable enough to justify a template duplicate, build and GPU A/B. A
fixed-K(2048) template would likewise only replace `steps=nb/16` runtime
arithmetic and add instances per input width; the loop is already
`#pragma unroll 2` over 4 steps, so the best case is still well under 0.1%
overall and requires a larger dispatch change. **C1 closed without a source
change.** C2–C5 remain parked rewrites, not approved.

### C2 — new steady block Q4 GEMM design (medium rewrite, park)

Pipelining/prefetching, 32-row tiles to reuse activations, or LDS staging for
`gemm4_rows_kernel`. The upstream `gemm4_lds_pf` variants are gated to the
non-TC Q4 route and do not automatically replace ours; porting them would
require a new route and exactness proof. Ceiling ~0.53% overall for zeroing
this piece; a realistic 20–50% cut is 0.1–0.26%. Not justified as a large
rewrite against the ~4.1% draft ceiling. Needs a new steady-state profile
(decode-only/NVTX) first.

### C3 — block non-GEMM/kernel fusion (medium–high rewrite, park)

Remaining block time (~0.47 ms after the ~0.18 ms Q4 GEMM) is in attention
(~0.07 ms from trace) and many small norm/quant/conv/selector kernels spread
over 4 layers. Fusing `rms_quant`/`conv_quant`/`rope` or attention+GEMM could
target that, but ceilings: zeroing the whole remainder still only ~1.4%
overall, and a 20% cut ~0.3%. Big cross-layer fusion has high risk and needs
approval. Start with a decode-only timeline before any code.

### C4 — context/KV path (low–medium; lower value)

KV fuse / remove redundant D2H sync: context total ~0.14 ms (~0.4% ceiling).
The upstream all-layer KV fuse is not in the vendored kernel file and would be
a port, not a knob. Park behind C1/C2; only do if cheap and exact.

### C5 — further head tuning (medium; small ceiling)

Head is still 0.470 ms (1.4% ceiling), bandwidth-heavy after tile24 (~710 GB/s
at 0.47 ms for 334 MB). `kBlockK`/warp-specialization or fixed-width instances
might give 10–20% (~0.15–0.3% end-to-end), but the easy tile win is already
taken. A medium effort for small upside.

## Recommendation

**Do not start a large `gemm_tc_kernel`/GEMM rewrite without a new approval.**
The CPU audit also corrects the target: steady block Q4 GEMM is
`gemm4_rows_kernel<2,2,2>` (~0.18 ms), while `gemm_tc` is prompt-context
construction (~0.14 ms context budget). **C1 is now closed after CPU
inspection**: its mainloop already computes the full fixed 8 columns and is
fully unrolled, so fixed-width specialization has effectively zero upside.
With C1 closed, **task101 is parked/closed with no active draft-optimization
item**; larger rewrites (C2–C5) need a separate approved scope. If the lead
wants meaningful decode gains, a different non-draft-only scope is needed. No
bit-plane work remains.
