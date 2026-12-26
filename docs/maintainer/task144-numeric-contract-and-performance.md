# task144 — branch specialization, accepted numeric contract, retained performance fixes

Date: 2026-12-26. Follows task143. This is the final wrap-up of the hash-drift / P0 determinism
investigation under the user's clarified rule: **different widths/batches choosing different
optimized kernels is intentional design, not a bug**. We do not flatten branches to make token
hashes bit-identical at the cost of performance.

## Final root-cause statement

The remaining spec-on drift was located by controlled A/B to **merged-rectangle prefill vs
single-lane prefill**:

- C2 DFlash k12: only the round whose prefill used merged `batch=2,width=1024/512` differed;
  all single-lane `width=2508/4096` rounds matched C1.
- Merge pinned ON reproduces the merged-round hash; merge pinned OFF makes all rounds equal C1,
  token_equal/acceptance_equal.
- First difference is already at `[feat-tok] pos=0` (target tap feature); batch=2 verify hashes
  match batch=1, so decode T/draft/proposal/acceptance is not the source.
- C4 is the same mixed-prefill-decomposition effect.
- Numeric distance: verify top1-top2 margin median 1.25; 12.4% <=0.25, 24.2% <=0.5,
  min 0.0625 (1 BF16 ulp). No NaN/illegal/crash; PPL exact.
- Performance benefit of merged prefill: same prompt 1.243s vs single-lane 1.568s (−20.7%),
  mean TTFT 1.263 vs 1.527s (−17.3%); another prompt set about −9%. Do not disable merge.

**Accepted numeric contract:** different prefill decompositions (and other width-specialized
branches) may differ in low bits and flip a greedy near-tie; this is allowed. A cross-round
token-hash gate must pin the prefill decomposition (merge on/off or compare only rounds with the
same `[pack-probe]` decomposition). PPL/24id/correctness gates apply.

## Retained changes (performance-positive or true arithmetic fixes)

1. **GDN C**: per-column FP32 conv epilogue for batched snapshot; no per-row fallback.
   - C4 aggregate decode 190.9 vs baseline 186.7 tok/s (+2.2%), C2 improved; C1 U path reverted.
2. **GDN record A**: Q8 record rectangles all use `compose_record` (BF16 generic conv record).
   - Benchmark: C1 compose +25.7% decode / total −19.5% vs old fused (identical acceptance);
     C4 single-rep with identical acceptance compose total24.84 vs26.15s; keep.
3. **QSA D=64 fixed splits=32** decode window: Q52 k12 C4 verify 221.18→184.32us (−16.7%),
   Q13 C1 verify 70.56→61.44us (−12.9%); Q1/Q4 decode unchanged; mid-width Q6/12/24
   +6–26us/call accepted as trade; workspace capacity delta does not raise engine arena
   (q4native C4 stage 972,809,217 B same; no WDDM).
4. **Attention input T=49..64** canonical tiled: T52 47.82→42.70us/call (−10.7%),
   T64 53.01→49.61us (−6.4%); T65..128 reverted to original Mma because T104 was +19.5%.
5. **Q5 linear_add residual FP32 add-then-round** across all reachable epilogues; 26 T-boundary
   bitwise oracle, canonical 0x415e vs old 0x415d; microbench within noise. (This is a true
   rounding fix, not a branch flattening; q4native HC uses plain ops::linear.)
6. **Prefill fit-gate** (task143) stays: 67.5% merged tokens, repeat prefix 903/910 (99.2%)
   82.7ms, TTFT near baseline.

## Reverted (performance loss / not justified)

- **GDN U** (T=1 GEMV→SplitK) reverted: C1 −3.7%, 24id changed; branches kept.
- **Attention T=65..128** reverted: T104 +19.5%.
- **MoE router T=33..64** reverted; **T=1 restored to Vector** (faster by ~0.55us, 24id old
  baseline restored). T=2..32 TokenTile / T>=33 Mma original specialization restored.
- **HC mix T=1..32 unification** reverted: C1 graph median 72.90→61.70 tok/s (−15%), T1
  kernel +2.85/+2.05us; C4 graph +0.2% (noise). Original Gemv(T1)/Simt(T2..4)/Split8x16...
  routes restored; T-bitwise tests removed (oracle tests + link stub kept).
- **routed_swiglu FFN plan** never changed; token/grouped/adaptive, shared-column 0/64 T
  specialization kept.
- **Q5 linear_add route/K-order** not unified (T=13 Split2 vs 26/52 Sliced vs39 Pairwise);
  route-specific kernels remain.
- **GDN patch B** (fixed TokenCapacity 32 for T33..96) not kept; no proven benefit.

## Final verification

- **24id restored old baseline**:
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
- **PPL** exact: `overall 1441 0.161607 1.175399`
- 24id/PPL on final combined build (after reverts).
- Correctness evidence: no arithmetic errors beyond branch numeric contract; GDN U removed;
  router T1 restored.
- Performance gate guidance: use production default CUDA graph; C1 HC regression was the main
  reason for reverting HC unification. C4 graph path showed no consistent HC regression but C1
  clearly did (−15%).
- Build: final combined `ninfer-serve` built after all reverts; host op tests passed for
  GDN/HC/attn/router/QSA at their retained states (record A unchanged, HC reverted tests pass).

## Residual / accepted

- merged prefill vs single-lane prefill numeric difference (low-bit near-tie) is accepted;
  hash gate must pin prefill decomposition.
- Other width-specialized branches (attention T>=65, GDN, Q5 routes, routed_swiglu, etc.) are
  intentionally different kernels; do not compare token hash across different routes.
- 24id/PPL remain exact under the retained canonical paths.
