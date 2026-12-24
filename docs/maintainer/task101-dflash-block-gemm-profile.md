# task-101 — DFlash block GEMM/conv profile and low-risk tuning (2026-12-24)

Follow-up to the measured draft block (~0.64 ms/round). **No new source change
or default**: the existing GEMM tuning envs did not yield an exact win.

## Nsight kernel attribution

Short k12 C1 eager run (`max-new 32`), pack graph on, traced with
`nsys profile --trace=cuda --cuda-graph-trace=node`; profile overhead inflates
all absolute times, so use relative shares only. Summing all
`strata::kernels` entries gives ~32.7 ms:

| kernel | total in trace | instances | share of Strata kernels |
|---|---:|---:|---:|
| `gemm_tc_kernel<true>` (Q4 int8 TC) | 22.75 ms | 3,504 | **69.6%** |
| `kv_ring_bf16_kernel` | 3.37 ms | 2,920 | 10.3% |
| `gemm4_rows_kernel<2,2,2>` | 1.96 ms | 310 | 6.0% |
| `rms_quant_kernel` | 1.96 ms | 589 | 6.0% |
| attention part + merge | 0.76 ms | 100 | 2.3% |
| `conv_rms_quant` + `conv_quant` | 0.25 ms | 100 | **0.8%** |

**Conclusion from profile:** the hot exact draft kernel is the many small
`gemm_tc_kernel<true>` launches (the int8 Q4 TC GEMM for the small-ncols
prefer-TC path), not convolution and not attention. Conv work is ~0.8% of
Strata kernel time; the 65-chunk attention attempt's tiny effect now has a
matching kernel-share explanation.

## Low-risk env sweep (same binary, k12 C1 eager, graph block, subphase timers)

All arms except `STRATA_DF2_GEMM_TC=1` kept hash `aeaae1a5e66a10e6` and accepted
168/1002. Block median control = 0.647 ms (head 0.471 ms):

| arm | hash exact | block median | wall s | decode | note |
|---|---|---:|---:|---:|---|
| control | yes | 0.647 | 4.207 | 91.2 | auto tables |
| `STRATA_DF2_GEMM_TC=1` | **no** (`34ae9f45811313a4`, 162) | 0.728 | 4.483 | 84.6 | reject — arithmetic/profile change |
| `STRATA_DF2_GEMM4=1` (legacy q4) | yes | 0.678 | 4.227 | 90.4 | slower |
| `STRATA_DF2_GEMM=0` (legacy q8) | yes | 0.647 | 4.176 | 92.1 | no block gain (wall noise) |
| `STRATA_DF2_GEMM4=31` | yes | 0.673 | 4.187 | 91.9 | slower |
| `STRATA_DF2_GEMM4=24` | yes | 0.648 | 4.334 | 90.3 | no gain |
| `STRATA_DF2_GEMM=24` | yes | 0.646 | 4.180 | 91.8 | no block gain |
| `STRATA_DF2_GEMM=26` | yes | 0.646 | 4.358 | 88.6 | no block gain |

The env-selectable Q4 variants cannot override the hot `prefer_tc` branch;
`gemm_tc_kernel` itself is byte-identical in the latest queried upstream source,
so there is no low-risk port sitting behind this profile. The newer upstream
`gemm4_lds_pf` variants are gated to the non-TC Q4 route and would not replace
the hot path without a larger arithmetic/route change.

## Verdict

- Conv: not a target (0.8% kernel share).
- Attention: not a target (2.3%; 65-chunk already rejected).
- Hot block target is `gemm_tc_kernel<true>` ~70% of Strata kernel time, but
  current code equals upstream; increasing TC use via the env changed the hash
  and was slower. No exact low-risk candidate found in this slot.
- Keep the current auto GEMM tables/defaults. A future block advance needs a
  genuinely new hot `gemm_tc` kernel design (larger work, not this low-risk
  sweep); do not spend another slot on these env knobs.

Evidence: `.temp/task101/nsys_block.nsys-rep`,
`nsys_block_kern_cuda_gpu_kern_sum.csv`, `run_gemm_arms.py`, `gemm_arms.log`.

## Correction after CPU call-site audit (2026-12-24)

The kernel-share table above mixes **prompt-context construction** with the
steady decode block. The trace came from a run with a 4,034-token prompt and
only 32 generated tokens (11 draft rounds). Call-site audit shows
`df2_gemm(..., prefer_tc=true)` exists only in `record_context` (the prompt /
accepted-token context builder: lines 465 and 472 of `pack_drafter.cu`);
`run_block16` and `run_block8` pass `prefer_tc=false` for every GEMM. Therefore
the 3,504 `gemm_tc_kernel<true>` instances are overwhelmingly the one-time
**prompt context build**, not steady `block()` work. The `kv_ring_bf16_kernel`,
`rms_quant_kernel`, `rope_table_inv_kernel` and `quant_rows_kernel` counts are
also dominated by the same prompt-context chunks. Do not use those prompt-heavy
shares as block tuning targets.

Steady block evidence that *is* usable from the same trace: the Q4 auto-path
kernel `gemm4_rows_kernel<2,2,2>` has 310 instances = **28 launches × 11
draft rounds**, exactly the per-round Q4 GEMM count of `run_block` (4 layers × 7
GEMMs). Its 1.96 ms trace total is therefore ~0.18 ms/round (≈27% of the
0.647 ms block, with trace overhead caveat). The remaining block time is in
the attention parts plus the small norm/quant/conv/selector kernels spread over
the round; a decode-only profile (or NVTX range) is still needed to attribute
that portion exactly. The low-risk env sweep result is unaffected: none of the
exact knobs beat the auto table.
