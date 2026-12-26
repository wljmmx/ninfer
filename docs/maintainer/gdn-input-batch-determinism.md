# GDN input-projection batch determinism — C2/C4 hash drift audit (2026-12-26)

Source base: `H:\repo-current` HEAD `217f4a9b9`. Changes stay **uncommitted** in the shared
tree so the lead can merge all P0s and run the clean-tree gate. Live engine was stopped by the
lead; no live restart was done.

## Status

- **C** (conv-epilogue unification only): C1 stable, C4 5/5 stable on one nonce, C2 still drifts.
- **U** (C + Q8 T=1 uses the same SplitK projection kernel): **C2 5/5 stable** in the isolated
  probe tree; C4 still drifts, and the first differences are **outside the layer-0 GDN mixer**
  (layer-0 `hidden_in`/`post_hc_input` already differ, or `residual_out` differs with every
  layer-0 mixer probe equal). Those residuals are handed back to the other P0 owners.
- **U is a C2-fixed candidate, not a declared canonical baseline.** The 24-id sequence changes
  under U (PPL is unchanged); the lead will decide the gate baseline.

## Root cause

For ordinary width=1 decode, `gdn_mix` calls `gdn_projection_snapshot` (text.cpp ~3696). The
Q8 GDN input projection selected a different kernel by token count:

- T=1 (batch=1): `q8_gdn_input_decode_launch` → `Q8A16GemvSchedule`, with the conv fused into the
  projection epilogue and consuming the **FP32 projection accumulators**.
- T=2..8 (batch>1): wrapper forced `compose_batched_snapshot` → `Q8SplitKMmaDirect` projection
  materialised to BF16, then the generic `gdn_projected_conv_kernel` read the BF16 projection.

One row therefore changed numbers when the number of rows sharing its decode step changed.
First divergence measured on C2 diag, layer 0, pos=2511:

- `gdn_g/gdn_beta/gdn_z/gdn_qc/gdn_vc/gdn_rec_state_read` equal between T=1 and T=2;
- **`gdn_kc` differs** (T=1 `9e1f18ab9c`, T=2 `5cc87b9cad`); this propagates to the recurrent
  state write (and the next step's read/output). This is deterministic batch-shape dependence,
  not a race/atomic: repeated rounds with the same T are bit-identical.
- The conv epilogue unification (C) made qc/vc identical across T, but GEMV and SplitKMma have
  different FP32 accumulation order, so kc still differed by a near-tie amount.
- The q4/q5 paired path had the same fused-vs-materialised split (`ProjectionEpilogueFused`
  at batch=1 vs `compose_batched_snapshot` at batch>1).

## Implemented changes (ours; all uncommitted)

1. `src/ops/gdn_input_proj/q8/q8_gdn_input_gemm_splitk.cu`, `q8_gdn_input_kernels.h`
   - `Q8GdnBatchedDecodeConvEpilogue` + `launch_active_cols_batched_snapshot` +
     `q8_gdn_input_splitk_batched_snapshot_launch`: width-1 multi-row decode runs the
     SplitKMma projection and feeds the **FP32 accumulators** into the conv epilogue, selecting
     each column's own state slot / conv history. No BF16 materialise.
   - `kFirstExactCols=1`, allow `ActiveCols=1`; plain T=1 dispatch extends to SplitKMma.
2. `src/ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_independent.cu`, `q4_q5_gdn_input_kernels.h`
   - `Q4GdnBatchedDecodeConvEpilogue`, `Q5GdnBatchedDecodeConvEpilogue` and
     `q4_q5_gdn_input_conv_batched_snapshot_launch` for width-1 rows T=2..8 (T=4 keeps PDL).
     **Not GPU-validated** (no q4/q5 paired artifact was exercised).
3. `src/ops/wrapper/gdn_input_proj.cpp`
   - Q8 snapshot: width==1 && batch>1 → new Q8 batched launcher.
   - paired snapshot: width==1 && batch>1 → new q4/q5 batched launcher.
4. `src/ops/gdn_input_proj/q8/q8_gdn_input_plan.cpp` (U only)
   - plain Q8 projection T=1 route → `SplitKMmaDirect` (was `DecodeR8Direct`).
   - Q8 snapshot conv plan cols==1 → `SplitKMmaFused` (was `DecodeFused`), i.e. T=1 uses the
     same SplitK projection kernel as T>1.
   - This changed C1 24-id (PPL unchanged) — recorded below.

No per-row T1 fallback was left in the tree. Recurrence, conv-state layout, slot assignment and
CUDA-graph paths were not changed.

## Tests / GPU evidence

All GPU runs used `.temp\task131\resource_gate.py`; live stayed stopped.

| run | result |
|---|---|
| C build `gdnC1` R0 C1 5 rounds | token_equal=True (stable) |
| C build `gdnC1` R4 C4 5 rounds | token_equal=True (drift fixed on that nonce) |
| C build `gdnC1` R6 C2 5 rounds | token_equal=False (drift remained) |
| C build `gdnC2probe` C2 diag | first diff layer0 `gdn_kc` at pos2511 (T=1 vs T=2), see above |
| U isolated probe-tree `gdnC2probeU` C2 diag 5 rounds | **token_equal=True, drift=False** (both slots) |
| U isolated probe-tree `gdnU2probe` R4 C4 5 rounds | token_equal=False (drift) |
| U isolated probe-tree `gdnC4probeU` C4 diag | prompts 1/3: layer0 `hidden_in`/`post_hc_input` already differ; prompts 0/2: layer0 `residual_out` differs with all mixer probes equal → not GDN |
| U shared-tree build `gdnU1` R0/R4/R6 | C1 stable; C2/C4 drift (shared tree also has other agents' uncommitted edits) |

Evidence: `.temp/task131/gdn-determinism/probe_runs/` (`gdnC1`, `gdnC2probe`, `gdnC2probeU`,
`gdnU1`, `gdnU2probe`, `gdnC4probeU`), `.temp/task131/gdn-determinism/c2diag.log`,
`build_probe_U.log`, `build_unify1.log`. Probe tree: `.temp/task131/gdn-determinism/probe-tree`
(private copy of the layer-probe worktree + our changes; harness worktree untouched).

### 24-id / PPL (qwen4_35b_a3b_q4native, clean env)

- Old / C path (T=1 GEMV):
  `760 1156 682 8194 1092 7701 310 381 449 23513 4108 593 3274 3874 883 2548 286 2414 3376 48 16451 19 12 18`
  PPL `overall 1441 0.161607 1.175399` (exact old baseline).
- U path (T=1 SplitKMma ActiveCols=1):
  `760 1156 369 30506 1092 7701 310 381 449 23513 5020 883 2548 286 2414 2512 328 48 16451 19 12 21 20 33`
  PPL `overall 1441 0.161607 1.175399` (unchanged).
  Reason: FP32 GEMV vs SplitK projection accumulation order; greedy 24-id sensitive, PPL unchanged.
  Old 24-id is the GEMV numeric path; U 24-id is a new canonical candidate pending lead decision.

## Benchmark (q4native, clean: max-ctx8192, prefill-chunk1024, rk4v4, eager, -pg 512,32,
state_slots=conc, controller_active=conc, expert_cache=14500; 1 rep + 1 warmup)

| variant | C1 tok/s row / agg / prefill / total s | C2 | C4 | C8 |
|---|---|---|---|---|
| release baseline | 48.91 / 48.9 / 165.1 / 3.77 | 57.86 / 115.7 / 123.6 / 4.70 | 46.68 / 186.7 / 163.8 / 6.98 | 40.35 / 322.8 / 120.6 / 13.27 |
| C build (pre-U) | 47.11 / 47.1 / 143.4 / 4.26 | 63.41 / 126.8 / 115.5 / 4.94 | 47.73 / 190.9 / 122.2 / 9.10 | 38.48 / 307.9 / 113.2 / 14.14 |

Decode throughput: C4 aggregate +2.2%, C1 −3.7%, C2 +9.6%, C8 −4.6%; prefill/total single-rep
numbers are noisy (C4 prefill/total outlier). U benchmark was not run separately.

## Residual / handoff

- C4 residual after U is in GDN-external T-dependent paths (HC/FFN/MoE/router and possibly
  other P0s); hand back to router/linearadd/attn-input/qsa-split owners.
- q4/q5 batched epilogue code is present but not GPU-validated; NVFP4/separate paths and
  non-HC `ops::linear_add` out-proj were not unified (deferred by lead).
- Old C build exes saved at `.temp/task131/gdn-determinism/exes/C/`; our patch:
  `.temp/task131/gdn-determinism/optionU_ours.patch` (U) and `optionC_ours.patch` (C only).
- Do not commit U yet; clean-tree gate after all P0 merges is required.

## Spec-on DFlash k12 addendum (merged tree, 2026-12-26 later turn)

After all P0s were merged, spec-off R0/R4/R6 passed, but spec-on DFlash k12 C2/C4 still
drifted. DFlash target verify binds `GdnStateAction::RecordForReplay`, so it uses the GDN
**record** path (`gdn_projection_record`), not the snapshot path:

- batch==1 used the fused Q8 split-K record epilogue consuming FP32 projection accumulators;
- batch>1 used `compose_record` (BF16 materialize + generic `gdn_projected_conv_kernel`).

**Patch A (kept, uncommitted):** `src/ops/wrapper/gdn_input_proj.cpp` Q8 record branch now
routes every record rectangle (all batch sizes) through `compose_record`, giving one BF16
conv-record contract for C1/C2/C4. Rebuilt merged-tree `ninfer-serve` (build_rec3, rc=0).
Observed after patch A alone (`gdnrec1`): Q0 spec12 pass, **Q2 spec12 token_equal=True**,
Q4 spec12 still drift.

**Patch B (tried, reverted):** fixed TokenCapacity=32 runtime sliced-K for plain Q8
T=33..96 to match the T<=32 exact SplitK K-warp reduction. On a new nonce (`gdnrec2`) Q2
also showed a round-0 drift, Q4 still drifted; no demonstrated gain, so B was reverted and
the build rebuilt (build_rec3). Current shared tree keeps only patch A from this turn.

The spec-on first-diff stage was not captured: the existing mixer/layer probes filter
`columns>8` and `decode_row_probe` is only populated by `ordinary_batch_body`, so width>1
verify needs a width-aware probe. After merge of the other P0 fixes (attn T52, linearadd/
router T33..64, QSA) lead will rerun Q0/Q2/Q4; if C4 still drifts, add that probe.

### 12:24 regression isolation (turn 3)

The 12:24 merged rebuild (patch A + attn T<=128 + router T<=64) regressed spec-off R0 hash
(`def0951d5f` → `6628b63d2f`) and R4/R6 drift. Patch A alone was reverted in
`src/ops/wrapper/gdn_input_proj.cpp` (Q8 record branch restored to original batch==1 fused /
batch>1 compose) and `ninfer-serve` rebuilt (`build_revertA` rc=0). Result (`gdn_revertA`):

- R0 C1 pass, **hash restored to `def0951d5f`**;
- R4 C4 still token_equal=False / drift=True;
- R6 C2 still token_equal=False / drift=True;
- Q0 spec12 pass (`369ccec6cb`), Q2 spec12 still drift.

So reverting patch A did not restore the spec-off R4/R6 gate; patch A is not the sole
regression source. The remaining suspects are the concurrently merged attn T<=128 and
router T<=64 changes (isolate those next). At the end of this turn patch A is reverted in the
shared tree and build-win `ninfer-serve.exe` reflects the reverted code.

### Merged-tree first-diff probe (turn 4)

With attn T49..64/65..128 and router T33..64 also reverted (current tree: attn T1..48, router
T1..32, linear_add, QSA D64, GDN C+U; record patch A reverted), new-nonce R4/R6 still drift.
The merged tree was temporarily instrumented with the layer/mixer probes (then restored and
`ninfer-serve` rebuilt; probes removed). Probe suite `gdnMerged4b`:

- **C2**: both prompts have zero variation across rounds in every layer-0 mixer stage
  (`pre_layer/post_hc_input/gdn_g/beta/z/qc/kc/vc/rec_state_read/write/o/on/mixer_product`).
  `layer_rows` first difference is layer-1 `hidden_in` for prompt0 (layer-0 `residual_out` all
  equal) and layer-6 `hidden_in` for prompt1 (layers 0..5 all equal).
- **C4**: prompts 0/1/3 have zero layer-0 mixer variation. Prompt2 first differs at
  `post_hc_input` and `gdn_g` at pos2513 while `pre_layer` is equal — the HC input mix already
  changed the GDN input; qc/kc/vc follow. `layer_rows` first diffs: prompt0 layer1 hidden_in,
  prompt1 layer6 hidden_in, prompt2 layer0 hidden_in, prompt3 layer28 hidden_in.

Conclusion: the current residual is **not GDN** (GDN mixer hashes are equal for the drifting
rows); it is a T-dependent non-GDN inter-layer path (HC input mix/PLE/FFN-MoE), handed to the
corresponding owners. Q8 plain SplitK ActiveCols/TokenCapacity is not the source here, so no
GDN capacity change is kept. Evidence: `.temp/task131/gdn-determinism/probe_runs/gdnMerged4b/`
and `diag_merged4b.log`.
