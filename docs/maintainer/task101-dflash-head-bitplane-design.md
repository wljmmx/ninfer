# task-101 — DFlash draft-head q5_g64 bit-plane PoC: CPU design

Status: **design only**, no source change, no build/GPU. Follows the measured
k12 draft subphase split (`task101-dflash-backlog.md`): head median 0.585 ms
(39.2% of draft), block 0.641 ms (42.9%), context 0.141 ms (9.4%).

## Current head is already a dedicated Q5 path, so byte savings alone are not a plan

`ops::linear_topk` recognizes exactly this profile: `HeadProfile::Q5Full`,
Q5_G64_FP16, 248,320 rows × 2,048 inputs. At 12 columns it plans
`(rows, tile, block_k) = (64, 16, 128)` and runs
`q5_m64_linear_topk_kernel`: 64 rows per producer CTA, 128-wide K stages,
BF16 MMA after `Q5MmaDecodeAtom`, then a stable top-16 merge. The contract
requires the exact top-16 ids and FP32 scores, descending, ties by lower global
token id. Therefore:

- an approximate head that only preserves the argmax is insufficient; this is a
  **top-16-with-scores** problem;
- a replacement must preserve the existing BF16-MMA arithmetic order (or pass
  the exact k12/draft hash/acceptance gates); an independent FP32 dot may reorder
  close top-16 positions.

Measured head: 0.585 ms median (0.660 ms mean with outliers) for the 12-column
k12 round. The Q5 head object is 333,742,080 B
(248,320 × 2,048 × 5-bit+G64 layout). At 0.585 ms that is about 570 GB/s
effective weight traffic, so this is already a bandwidth-heavy path. There is
no measured kernel-side headroom claim beyond that.

## Exact lower/upper-bound construction for Q5_G64

Storage (`Q5RowSplitStorage`): low 4 bits per weight, a separate high-bit plane,
and one FP16 scale per 64 weights. Interpret the five-bit unsigned code `u` as
signed two's complement:

```
q = (u ^ 16) - 16          q in [-16, 15]
w = q * scale[g]           g = index of the 64-value group
```

Split each q into a 4-bit signed high part `h = floor(q / 2)` (bits 4..1) and a
one-bit remainder `r = q - 2h` in {0,1}:

```
w = 2 * scale[g] * h + scale[g] * r
approx contribution:  2 * scale[g] * h * x
residual contribution: scale[g] * r * x
```

`h` fits q4_g64 and its scales are twice the Q5 scale. Store a packed hi4 table
plus a residual L2 norm per (row, group):

```
rho[g] = |scale[g]| * sqrt(sum_{i in g} r_i^2)
|residual_g| <= rho[g] * ||x_g||_2          (Cauchy-Schwarz)
upper(row) = approx(row) + sum_g rho[g] * ||x_g||_2
lower(row) = approx(row) - sum_g rho[g] * ||x_g||_2
```

Then `lower <= exact <= upper` in real arithmetic. This is the same
interval-pruning shape as Strata's `vhead_bitplane` (which is for Q8_0/Q6_K/etc
and **argmax only**), but the Q5_G64 layout, top-16 threshold, and score/order
preservation would all be new code. The existing general vhead is not a
drop-in.

## Costs and why the expected payoff is weak

For the full 248,320 × 2,048 Q5 head:

- hi4 table + doubled scales is the q4_g64-sized object: **270,172,160 B**
  (same layout size as the artifact's q4 `proposal.head`).
- Per-row, per-64-group rho at FP16: 248,320 × 32 × 2 =
  **15,892,480 B**.
- Stage-1 read would therefore be ~286.06 MB against the current ~333.74 MB Q5
  bytes: **~47.7 MB (14.3%) less** before stage-2 and extra metadata reads.
- The hi4 table is an additional **~286 MB resident** (the original Q5 table
  must stay for exact stage-2 scoring). Near-tier has only a few GiB free, and
  262k memory pressure is tighter; this is a real cost.
- At the current ~570 GB/s, a 14.3% stage-1 traffic cut is at most about
  0.084 ms of the 0.585 ms head, before stage-2, top-16 threshold maintenance,
  extra launches and candidate misses. That is a small fraction of the 1.49 ms
  draft and much smaller as a fraction of a whole k12 round (verify ~31 ms).

More importantly, pruning is much weaker for top-16 than for argmax. Strata's
vhead is allowed to keep only candidates near the maximum. To guarantee all 16
IDs (and exact order), the threshold is the 16th-best lower bound. The interval
must be met for every one of the 16 retained positions; we do not know the
candidate count for this head. A large candidate set makes stage-2 Q5 reads
erase the stage-1 saving. This is the decisive unknown and cannot be settled
from the artifact metadata alone.

## Do not substitute the existing q4 `proposal.head`

The artifact contains a full-vocab q4_g64 `proposal.head` (270,172,160 B,
248,320 × 2,048). It is an independently quantized Q4 head, **not** a stored hi4
plane of the Q5 head; using it as the draft head would change top-16 scores and
acceptance. It can be used as a non-exact speed reference, never as the exact
replacement or as a proof of the bit-plane bound.

## Recommended CPU PoC before any GPU port

1. **Capture one real k12 round's head inputs and exact Q5 top-16.** The Q5
   head is the final-normed block rows through `text.output.weight`; the exact
   reference is the current `linear_topk` (A16) output. Prefer a probe that
   saves BF16 `[2048, 12]` plus ids/scores, not a new kernel.
2. **CPU replay in Python/C++:** parse the Q5 row-split head, build hi4 +
   doubled-scale + per-group rho, compute for T=12:
   - candidate count per token surviving `upper >= 16th_lower`;
   - whether all exact top-16 IDs survive; exact tie/low-id behavior;
   - stage-1 bytes, stage-2 rows, and the worst candidate set.
   Do not require an exact FP32 match from this replay yet; it is a pruning
   feasibility test. Any candidate loss or tie-order failure rejects the design.
3. Only if candidate counts are small (goal: stage-2 rows ≪ the ~48 MB saved by
   stage-1) and the 286 MB extra fits the memory budget, port a stage-1
   kernel with the same BF16-MMA/Q5 arithmetic and original stage-2 rescore.
   Gates: exact k12 hash/acceptance, 24-id/PPL, and no extra default memory.
4. If the PoC shows large candidate sets (likely for top-16), **stop**: do not
   fund the GPU bit-plane head. The next draft-only target is the block's
   GEMM/conv work (~0.64 ms; attention split only moved ~0.01 ms), or tuning
   `q5_m64_linear_topk_kernel` itself, which has no new resident table and
   keeps the existing exact arithmetic. Context/KV fusion remains lower value
   (~0.15 ms measured).

## CPU readiness

This document is the design gate. No bit-plane code was added, no build or GPU
was run, and default behavior is untouched. A CPU replay needs a real head
input/T=12 dump from the next GPU slot; otherwise candidate-count claims would
be synthetic and must not justify a port.
