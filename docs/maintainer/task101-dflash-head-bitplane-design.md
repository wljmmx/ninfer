# task-101 — DFlash draft-head q5_g64 bit-plane PoC: CPU design

Status: **CPU replay measured — bit-plane top-16 NO-GO**. No production kernel
or default change. Follows the measured k12 draft subphase split
(`task101-dflash-backlog.md`): head median 0.585 ms (39.2% of draft), block
0.641 ms (42.9%), context 0.141 ms (9.4%).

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

This was the pre-slot design gate. After the slot, only the env-gated head-dump
probe was built/run; no bit-plane kernel was added and default behavior is
untouched. The replay below used the real head input/T=12 dump.

## Measured replay (2026-12-24) — reject

GPU slot obtained. An env-only probe (`NINFER_DFLASH2_HEAD_DUMP=<prefix>`,
default off) saved one real k12 pack-head input and the exact A16 Q5 top-16:

- `.temp/task101/head12.head.bin` — BF16 `[2048,12]`, hidden-fastest/column-outer
- `.temp/task101/head12.ids.bin` / `.scores.bin` — top-16 × 12,
  candidate-fastest/column-outer

The CPU replay decoded the artifact's q5_g64 head with the `row_split_k128_v1`
planes (codes 254,279,680 B; high plane at 254,279,680 B / 63,569,920 B;
scales at 317,849,600 B / 15,892,480 B), reconstructed `h=floor(q/2)` and
`r=q-2h`, and computed exact Q5 scores plus the hi4/rho interval for all 248,320
rows × 12 tokens. Sanity check: **CPU exact top-16 ids matched the GPU exact
top-16 in all 12 columns**; all GPU top-16 ids were inside the bound candidates.

Result with upper bound `approx + sum_g rho[g] * ||x_g||_2`, threshold = exact
16th score per token:

| pruning target | candidate rows per token (12 tokens) | mean | max |
|---|---|---:|---:|
| argmax (top-1) | 35, 313, 652, 1267, 669, 1658, 5630, 5528, 9536, 4725, 3655, 16987 | 4,221 | 16,987 |
| **top-16 (required)** | 61,698, 35,266, 38,498, 89,877, 122,923, 132,375, 93,842, 64,185, 64,871, 60,873, 57,902, 75,241 | **74,796** | **132,375** |

Top-16 survivors are 14–53% of the whole vocabulary per token. The union over
all 12 columns is **162,217 rows (65.3%)**. Re-reading even that shared union
from the Q5 head in stage 2 is 162,217 × 1,344 B = **218.0 MB**, on top of the
~286 MB stage-1 read — more weight traffic than the current single **333.7 MB**
head, before stage-2 compute. Per-token stage 2 would be 897,551 rows =
**1,206.3 MB**, far worse. The extra ~286 MB resident hi4+rho table is also not
available for free at near-tier.

**Verdict:** the top-16 threshold destroys hi4 pruning efficiency; this is not
a viable exact head replacement. Do not implement the GPU bit-plane stage or
the extra resident table. The env-only head-dump probe was kept (default off,
no timing/hash effect); the 24-id/PPL default gates passed after it.

Next draft-only target: block GEMM/conv (~0.64 ms; attention split already
measured only ~0.01 ms) or direct tuning of the existing
`q5_m64_linear_topk_kernel` (no new memory, same arithmetic). Context/KV fusion
remains low value (~0.14 ms). No further bit-plane work.
