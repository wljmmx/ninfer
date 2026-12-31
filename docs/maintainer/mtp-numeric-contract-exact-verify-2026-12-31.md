# MTP numeric contract: opt-in `NINFER_MTP_EXACT_VERIFY=1` and GDN input unification (task-59)

Date: 2026-12-31. Baseline HEAD `1630c2efb` (working tree had concurrent Tree-16 edits in
`draft.cpp` and other files not touched here). Scope: task-59. No GPU and no project build were run
in this task; all numeric-call evidence is from source at that HEAD, and the lead runs the
commands in §7. **Default behaviour is unchanged** (every new branch is behind
`NINFER_MTP_EXACT_VERIFY=1`, and the existing `NINFER_VERIFY_DECODE_ARITH=1` arm keeps working).

Files changed (uncommitted, all inside the task-59 write scope):

| file | change |
|---|---|
| `src/models/common/text_arch/execution/gdn.cpp` | opt-in GDN input contract unification for the single-parent Q8 projection: `gdn_projection_snapshot` (decode) and `gdn_projection_record` (verify ReplayRecord) both run the composed contract with the T=1 projection per column; workspace capacity adds the materialised plane for the snapshot route |
| `src/ops/linear/linear.cpp` | the per-column T=1 arm is now also enabled by `NINFER_MTP_EXACT_VERIFY=1`, and its width bound is T<=16 (covers k7 T=8, adaptive low T=4 and DFlash k12 C1 T=13) |
| `tests/tools/mtp_spec_parity_diff.py` | new `gdn-diff` (NINFER_GDN_DUMP planes) and `verify-diff` (NINFER_VERIFY_DUMP stage files, runtime hidden size) subcommands; `ids-diff`/`dump-diff` unchanged |
| this document | root-cause status, what was attempted/rejected, exact remaining T-dependent kernels and the lead's GPU commands |

## 1. What task-54 found, and what task-59 changes

Task-54 (`docs/maintainer/mtp-greedy-vs-spec-none-divergence-2026-12-31.md`) established that the
q4native abliterated MTP greedy sequence equals the target **verify** arithmetic sequence and first
differs from `--spec none` at generated index 25 (1-based token 26) on the round-4 prompt; the 24-id
gate (indices 0..23) passes because it ends before the first difference. The divergence is a
T-dependent numeric-contract difference in target verify (T=8 wide / T=4 low) vs single-row decode
(T=1), not draft/accept bookkeeping.

GDN input projection was the first item the task asked to unify:

- decode: `gdn_projection_snapshot` -> Q8 wrapper plan `DecodeFused` at `width==1, batch==1`
  (`src/ops/gdn_input_proj/q8/q8_gdn_input_plan.cpp:89-92`):
  `q8_gdn_input_decode_conv_snapshot_launch` runs the T=1 `DecodeR8Direct` GEMV over 12288 rows and
  feeds the **FP32 projection accumulators** into `GdnConvEpilogue` (`q8_gdn_input_decode.cu:13-84`,
  `gdn_conv.cuh:50-124`). The conv multiplies `p` in FP32 and the publish arm stores
  `bf16(p)` into the history slot.
- verify (`GdnStateAction::RecordForReplay`, `target_verification.cpp:35`): `gdn_projection_record`
  -> `compose_record` (`src/ops/wrapper/gdn_input_proj.cpp:711-723`): the Q8 `gdn_input_proj`
  selects `SplitKMmaDirect` for cols 2..96 (`q8_gdn_input_plan.cpp:21-25,32-33`), materialises the
  projection to **BF16** (`conv_record` plane + `z`), and `gdn_projected_conv_kernel` computes the
  conv from that BF16 plane (`gdn_projected_conv.cu:43-73`).

Both the projection kernel (GEMV vs SplitK MMA accumulation order) and the conv input contract
(FP32 accumulator vs BF16 plane) differ, so they cannot agree bitwise even for the same column.
The record route was deliberately put on the composed contract in `b17fc2c41` because a batch==1
fused split-K record epilogue made the same row change numbers with batch size; the comment at
`gdn_input_proj.cpp:711-715` records that history. The earlier `C`/`U` experiments in
`docs/maintainer/gdn-input-batch-determinism.md:17-37,115-155` already showed that changing only
the conv epilogue leaves `kc` different (GEMV vs SplitK accumulation order).

### 1.1 Chosen implementation (in scope, opt-in, default OFF)

`NINFER_MTP_EXACT_VERIFY=1` makes **both** sides use one contract: the composed BF16 contract with
the same T=1 projection kernel per physical column.

- `gdn_projection_snapshot` (exact path): loop `col = 0..width*batch-1`; for each column call
  `gdn_projection(hidden_col, parameters, projected_col, z_col, scratch, stream)` — the plain
  single-parent Q8 op on a `{2048,1}` input, which selects `DecodeR8Direct` and writes the BF16
  projection into a workspace plane `{8192, columns}` and `z`; then one
  `ops::detail::gdn_projected_conv_snapshot_launch(projected_layer, ...)` over `{8192,width,batch}`
  to convolve the BF16 plane and publish the destination history.
- `gdn_projection_record` (exact path): loop columns the same way, writing the BF16 plane directly
  into the caller's `conv_record` (`{8192,width,batch}`) and `z`, then one
  `ops::detail::gdn_projected_conv_record_launch(conv_record, ...)` (publish-less record form,
  `gdn_projected_conv.cu:161-168`).
- Both paths are guarded by `exact_q8_projection` + `exact_snapshot_domain` / `exact_record_domain`
  (single row-split `Q8_G32_FP16` parent, n=12288, k=2048, key width 2048, value width 4096, conv
  kernel dim 4; BF16 contiguous 16-byte-aligned operands with the wrapper's shapes; selectors
  `[batch]` I32). Any other artifact/shape falls back to the default route and the wrapper's own
  validation. `gdn_snapshot_workspace_bytes` adds `channels*width*batch*2 + 256` bytes for the
  plane only when the exact route is enabled (the record route writes the caller's plane and needs
  no extra scratch). Column order is `batch*width + token`, the layout `compose_record` and
  `RecordColumnPublish` use (`gdn_conv.cuh:35-39`), so `batch>1` rectangles are handled too.
- `src/ops/linear/linear.cpp`: the task-54 per-column T=1 arm for dense `ops::linear` calls now
  also triggers on `NINFER_MTP_EXACT_VERIFY=1` and accepts T<=16 instead of T<=8.

Why this gives GDN parity under the switch (batch=1, same hidden and source state):

1. The projection plane is produced by the same T=1 `DecodeR8Direct` GEMV for each column in both
   arms, so `bf16(p)` is identical for every `(row, column)`.
2. The conv consumes the same BF16 plane in both arms through the same
   `gdn_projected_conv_kernel<8192,2048,2048,4096,0>` template (the `StaticWidth==4` fast path is
   only compiled for `Channels==10240`), with the same `fmaf(w0,s0)..fmaf(w3,p)` order and the same
   `valid_columns` / slot stride; only the `Publish` policy differs (`SnapshotHistoryPublish` vs
   `NoHistoryPublish`), and it never affects q/k/v.
3. The snapshot's published history stores `bf16(s1), bf16(s2), bf16(p)` where `p` is the BF16
   plane value; those are exactly the last taps in the record plane, and the replay fold publishes
   the destination history from that plane, so the state after the committed tokens is the same on
   both sides.
4. `gated_delta_net_replay_record` and `gated_delta_net_batch_update` share
   `run_recurrent_sequence` / `OutputEffects::publish_output`
   (`src/ops/linear_attention/gated_delta_net/recurrent.cuh:179-210,680-704,734-772`), so with
   identical q/k/v/g/beta and starting state the recurrence output per column is identical.

Caveats, stated plainly:

- The switch **changes decode's GDN numerics** relative to the default: the default DecodeFused
  conv multiplies the FP32 accumulator (`w3*p_fp32`), the exact route multiplies the BF16-rounded
  plane value (`w3*bf16(p)`). History/z values are unchanged; q/k/v can move in the last bits. The
  historical `C` experiment (same conv contract on T=1 and T>1) reported `qc/vc` equal and `kc`
  moving only with the projection kernel, so the decode-side change may be small, but the lead must
  treat exact-mode `--spec none` as its own baseline: **enable the env on both runs being
  compared** and re-record the exact-mode 24-id sequence (`PPL` is expected unchanged, as in the
  earlier C/U notes; not measured here).
- It costs `width*batch` GDN input-projection launches per GDN layer per verify round (and one
  extra launch vs the fused route on decode). This is a verification/diagnostic mode, never a
  default.

### 1.2 Re-enabling the old fused record epilogue was inspected and rejected

`q8_gdn_input_splitk_conv_record_launch` already exists (`q8_gdn_input_gemm_splitk.cu:319-330`,
header `q8_gdn_input_kernels.h:33-38`) and accepts cols 2..16. Re-enabling it for `batch==1` in the
Q8 record wrapper (the pre-`b17fc2c41` selection) would restore the FP32-accumulator conv contract
for verify at T=2..16, but:

- it still uses `SplitKMmaDirect` (SplitK MMA) for the projection while decode at T=1 uses
  `DecodeR8Direct` (GEMV); the task-54/`C` evidence says the projection accumulation order keeps
  kc/qc different, so it would not make verify equal decode even for one column;
- it reintroduces a batch-size dependence (fused for batch==1, composed for batch>1) that
  `b17fc2c41` deliberately removed after the DFlash C1/C2/C4 drift audit
  (`gdn-input-batch-determinism.md:115-155`), and it would change default MTP numerics;
- the edit lives in `src/ops/wrapper/gdn_input_proj.cpp`, which is outside the task-59 write scope.

A production-quality unification that leaves decode's default untouched would be a **new T=1
decode-GEMV fused record epilogue** in `src/ops/gdn_input_proj/q8` (same `DecodeR8Direct`
projection, FP32 accumulators into `GdnConvEpilogue<RecordColumnPublish>`), selected for
`RecordForReplay` widths 2..16 with a `batch==1` fused path only if C2/C4/C8 batch invariance is
re-checked; or per-column `DecodeFused` snapshot with a record publish arm. Both require ops-scope
changes and a GPU determinism gate; they are recommended as the next task if exact verification is
wanted without changing decode.

## 2. Baseline evidence (default path, existing round-4 logs)

`python tests\tools\mtp_spec_parity_diff.py ids-diff .temp\round4-gpu\ids2_none.log .temp\round4-gpu\ids2_mtp.log`:

| item | value |
|---|---|
| generated ids | 96 both |
| common prefix | 25 ids (indices 0..24) |
| first differing index | **25 (1-based token 26)**: none `1`, mtp `7786` |
| within the 24-token gate window (indices 0..23) | **all 24 equal** |
| window none[19:49] | `1558 3421 13 328 82428 4779 1 1532 4222 18675 310 41275 4779 17120 318 4650 7905 35919 579 41275 4779 5904 1881 13540 321 21966 681 466 777 8524` |
| window mtp [19:49] | `1558 3421 13 328 82428 4779 7786 1 1892 4222 21345 310 41275 4779 17120 318 4650 7905 35919 41275 4779 11 466 5904 21966 10968 6126 4779 681 466` |

So: **first 24 tokens all identical; first difference index 25 (token 26), outside the 24-token
window.** (The task tree's description said "24 token 后分叉 / 约第 29 token"; the full ids line puts
the first mismatch at index 25.) For reference, the round-4 MTP log runs the Ada default
`NINFER_MTP_SPEC_COST=1` adaptive window (wide=7/low=3, i.e. verify T=8 or T=4;
`src/runtime/engine/model_instance.cpp:7174-7183`), while `--spec none` runs T=1.

After `NINFER_MTP_EXACT_VERIFY=1` the 24-token/first-diff result is **not measured in this task**
(no GPU); §7 gives the two runs and the diff command. Because §3 lists T-dependent kernels that
this task's write scope cannot touch, the expected outcome is a non-zero remaining difference
unless those kernels happen to agree on this prompt/weights; the value of the run is the new first
index and the `verify-diff`/`gdn-diff` attribution.

## 3. Remaining T-dependent causes (outside the task-59 write scope)

The exact switch covers GDN input projection (both arms) and dense `ops::linear` calls. The
following still select different arithmetic between T=1 decode and T=4/8 verify; file:line from
HEAD `1630c2efb`:

1. **Attention input projection, single-parent Q8** — `src/ops/attn_input_proj/q8/q8_attn_input_plan.cpp:32-33`:
   cols==1 -> `DecodeR8Direct`, cols 2..96 -> `SplitKMmaDirect` (the same pattern as GDN input);
   dispatch at `src/ops/wrapper/attn_input_proj.cpp:261-274`; called for single-parent artifacts at
   `src/models/common/text_arch/execution/attention.cpp:65-68`. If the abliterated artifact uses
   four separate parents, the 4-weight overload (`attn_input_proj.cpp:276-300`) calls `ops::linear`
   for T>1 and is covered by the exact arm's per-column T=1 dispatch (T=1 itself uses
   `linear_group`, documented bit-identical to the four calls). For the single-parent form the
   projection arithmetic stays T-dependent — this is the largest remaining projection item.
2. **Dense FFN gate/up `ops::linear_swiglu`** — `src/ops/wrapper/linear_swiglu.cpp:162-170` has its
   own q4/q5/q6/q8 plans; e.g. `src/ops/linear_swiglu/q5/q5_linear_swiglu_plan.cpp:72` picks
   `GemvPair` at cols==1 and column-range routes above; `ffn.cpp:6315`. `ops::linear_swiglu` does
   not go through `dispatch_linear`, so the exact arm does not cover it.
3. **Residual projections `ops::linear_add`** — attention output (`text.cpp:3670-3672`), GDN output
   (`text.cpp:4152-4157`) and dense FFN down (`ffn.cpp:6331-6334`) use `ops::linear_add`, whose
   plans are token-dependent too (e.g. `src/ops/linear_add/bf16/bf16_linear_add_plan.cpp:18-20`
   T==1 Decode vs SmallT; q8/q5/q4 linear_add have their own plans). Outside `ops::linear`.
4. **MoE router** — `src/ops/moe/topk_softmax_swiglu_moe/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp:13-17`
   selects `RouterAlgorithm::Vector` at T==1, `TokenTile` for T=2..46 (and `Mma` for grouped
   T>=47). `src/ops/moe/kernels/cuda/routing/route.cu:287-315` launches `router_vector` (dot_eight
   chunks per thread + warp/partial reduce) vs `router_token_tile` (4 K partitions per row, 4
   warps), different accumulation order; FP32 scores can differ in the last bits, moving the
   top-k order/coefficients near ties and thus every expert contribution. The routed-expert token
   kernels themselves appear arithmetic-invariant for T=1 vs T=4/8: `token_swiglu.cu:72-81` maps
   Single vs Token traversal onto the same `(token,path,row)` dot and the same
   `sum over p in 0..Contributions-1` down reduction (template `Rows` only groups independent
   output rows; comments 12-16 state Fast/Paths variants are bit-identical); `Adaptive` is only
   used for grouped T>=47. Shared-expert projections go through `ops::linear` (`ffn.cpp:4687-4706`)
   and are covered by the exact arm.
5. **HC mix (gated residual)** — the default unfused `hc_mix_into` calls `ops::hc_mix`
   (`src/models/qwen3_8_flash/execution/hc.cpp:129-130`), whose Down schedule is chosen by
   `columns = tokens` (`src/ops/gated_residual/mix/plan.cpp:20-36,69-101,113-130`): T=1 ->
   `Down::Gemv` + `Up::Folded16x16`, T=2..4 -> `Down::Simt`, T=5..32 -> `Down::Split8x16` on sm_89
   (the route table alias remaps into `launch.cu:60-114`). Different accumulation order in the
   low-rank down projection -> the HC block input can already differ at T=4/8 vs T=1; the opt-in
   fused/wide pairs (`hc.cpp:29-39,97-116,142-149`) are not what causes this. (Correction to the
   task-54 note: the default HC path is not merely "T-dependent tiles in an opt-in op" — its
   default `ops::hc_mix` route is T-dependent for this model too.) `hc_combine_norm` at tokens<=32
   uses the same `norm_rows<Pairs256>` schedule for every T (`gated_residual/launch.cu:19-43,64-83`).
6. **QSA** — the main sparse-GQA merge arity is canonical (`32` splits) for all query counts <=64,
   which covers T=1, T=4 and T=8 at batch 1 (`src/ops/softmax_attention/qsa/sparse_gqa_plan.h:57-92`),
   so the attention merge order is T-invariant by design. The indexer score kernel template is
   chosen by width (`qsa/indexer_launch.cu:44-59`: QueryTile 4/8/16/32) and the partition/finish
   grids vary with width; per-query K-tile accumulation looks independent of QueryTile, but this is
   not bitwise-verified on GPU here, so QSA indexer selection remains a candidate to check with
   `verify-diff`/`gdn-diff` at QSA layers.
7. **Other attention schedules** — dense causal-cache plans pick instances on `width == 1`
   (`src/ops/softmax_attention/dense/causal_cache/bf16/plan.cpp:39`, and the fp8/int8/k8v4 plans),
   context attention uses a different partition at tokens<=8 (`dense/context/launch.cu:61-63`),
   sliding-window launch distinguishes tokens<=4 / <=8 (`sliding_window/launch.cu:74-76`). Whether
   this artifact's non-QSA layers use these ops was not audited exhaustively; they are not in this
   task's write scope.
8. **Not a concern (same plan for T<=16/127)**: GDN control `g/beta` uses `ops::gdn_control_proj`
   from text.cpp (`text.cpp:3746`), whose hidden-2048 projection plan is `mma(64,16)` for columns
   1..127 (`src/ops/gdn_control/plan.cpp:29-31`), i.e. the same kernel for T=1/4/8; the fused-norm
   variant (`n64_k2048.cu:30-38`, columns<=6/8/12) is used only by the `norm=true` entry, not by
   the HC path.

## 4. Recommendation

- Keep the default unchanged. `NINFER_MTP_EXACT_VERIFY=1` is the opt-in control: use it on both
  `--spec none` and `--spec mtp`, then run `ids-diff`, `dump-diff` and `gdn-diff` (§7).
- To make exact verification converge in further tasks, apply the same per-column T=1 dispatch
  pattern (opt-in, default OFF) in this order: (a) `src/ops/attn_input_proj` single-parent Q8
  wrapper (whole-rectangle -> per-column, like our GDN change); (b) `ops::linear_add` and
  `ops::linear_swiglu` dispatch wrappers; (c) MoE router: force the Vector kernel for all tokens
  (or derive router scores per column) under the switch; (d) HC `mix::plan` route: force the
  T=1 `Down::Gemv`/`Up::Folded16x16` plan for all columns (bit-exact by construction, slower) or
  add a per-column fallback. Each is a small wrapper/plan-level change in its own file set.
- If a production exact mode is wanted later, implement the T=1 decode-GEMV fused record epilogue
  in `ops/gdn_input_proj/q8` so decode keeps DecodeFused and verify matches it (see §1.2).
- Even if all of the above are aligned, any T-dependent softmax/attention op on non-QSA layers
  (item 7) must be checked by the lead's stage dumps at those layers before claiming full
  bit-identity; the 24-token gate and PPL should be re-recorded under the exact mode.

## 5. Local validation done (no GPU, no C++ build)

- `python -m py_compile tests\tools\mtp_spec_parity_diff.py` passes; `ids-diff` on the existing
  round-4 logs reports 25-id common prefix / first diff index 25; `gdn-diff` validated on a
  synthetic `gdn-l3-kc-16x1-bf16.bin` vs `gdn-l3-kc-16x8-bf16.bin` pair (reports one differing
  byte, row 3, exit 1; identical planes exit 0); `verify-diff` validated on a synthetic
  `p2-0-w1-hc-input.bin` vs `p2-0-w8-hc-input.bin` pair (reports one differing byte at offset 3)
  and on an identical `p1-0-w32-stem-embedding.bin` pair; `dump-diff` synthetic test from task-54
  still applies (but see the hidden-size caveat in §7(c)).
- `git diff --check` on the changed files: clean. Both edited translation units pass an MSVC
  syntax/semantic-only compile with the exact flags from `build-win/compile_commands.json`
  (`cl.exe ... /Zs` from a `vcvars64` environment: `gdn.cpp` EXIT=0, `linear.cpp` EXIT=0). No
  object was emitted, nothing was linked, and no project build or GPU run was performed; the lead's
  build is still the first full compile/link and GPU validation.

## 6. Env/default integration list

| env | default | effect | scope |
|---|---|---|---|
| `NINFER_MTP_EXACT_VERIFY=1` | unset (OFF) | GDN input: both snapshot and record use the composed BF16 contract with per-column T=1 `gdn_input_proj`; `ops::linear` dense arm runs per column for T=2..16 | `execution/gdn.cpp`, `src/ops/linear/linear.cpp` |
| `NINFER_VERIFY_DECODE_ARITH=1` | unset (OFF) | unchanged task-54 arm; also extended to T<=16 | `src/ops/linear/linear.cpp` |

Other envs used read-only by the commands: `NINFER_VERIFY_DUMP`, `NINFER_GDN_DUMP`,
`NINFER_GDN_DUMP_LAYERS`, `NINFER_MTP_SPEC_COST`, `NINFER_SPEC_TRACE`, `NINFER_MTP_COLUMN_PROBE`,
`NINFER_NAN_PROBE`, `NINFER_EXPERT_PROFILE`, `NINFER_PREFILL_HOST_STAGE`, plus
`NINFER_RESIDUAL_DUMP`/`_ONLY`/`_LAYERS` for 2560-wide artifacts (caveat below).

## 7. Lead GPU commands (PowerShell; build first; nothing here was run)

Set-up (same model/artifact/run script as round 4):

```powershell
$r = 'H:\TeleAgentWorks\ninfer-4090-port\ninfer'
$exe = "$r\build-win\apps\ninfer.exe"
$art = 'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer'
$env:NINFER_EXPERT_PROFILE = 'R:\.temp\qsa_stream\q4_expert_profile.bin'
$env:NINFER_PREFILL_HOST_STAGE = '1'
$prompt = 'Explain in three short sentences why a unified memory budget matters for a local language model server.'
$out = "$r\.temp\task59-gpu"; New-Item -ItemType Directory -Force -Path $out | Out-Null
```

(a) Default regression check (unchanged behaviour; same as round 4, e.g. one run each):

```powershell
foreach ($arm in @('none','mtp')) {
  $spec = if ($arm -eq 'mtp') { @('--spec','mtp','--draft-tokens','7') } else { @('--spec','none') }
  & $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --print-token-ids @spec *> "$out\default_$arm.log"
}
python "$r\tests\tools\mtp_spec_parity_diff.py" ids-diff "$out\default_none.log" "$out\default_mtp.log"
# expect common prefix 25, first diff index 25 (token 26), none[25]=1 mtp[25]=7786
```

(b) Exact mode on **both** arms (adaptive window as default; the verify width may be 8 or 4):

```powershell
$env:NINFER_MTP_EXACT_VERIFY = '1'
foreach ($arm in @('none','mtp')) {
  $spec = if ($arm -eq 'mtp') { @('--spec','mtp','--draft-tokens','7') } else { @('--spec','none') }
  & $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --print-token-ids @spec *> "$out\exact_$arm.log"
}
Remove-Item Env:NINFER_MTP_EXACT_VERIFY
python "$r\tests\tools\mtp_spec_parity_diff.py" ids-diff "$out\exact_none.log" "$out\exact_mtp.log"
# record: common prefix / first diff index (0-based) / whether indices 0..23 are all equal
# Expected: GDN input and ops::linear dense projections now match per column; any remaining diff
#        is from §3 items 1-7 (attn input Q8, linear_swiglu/linear_add, MoE router, HC mix, QSA).
# Also record exact_none's own 24 ids (exact mode changes decode GDN conv rounding, §1.1).
```

(c) Stage bisection with `NINFER_VERIFY_DUMP` (works for the hidden-2048 artifact; the dumps
synchronise, so `--no-cuda-graph`; fixed verify width T=8 with `NINFER_MTP_SPEC_COST=0`). Each
verify/decode pass opens with `verify_dump("stem-embedding", ...)` which increments the `pN` pass
number and resets the `step` counter (`verify_probe.h:103-110`, `hc.cpp:53-58`), so the first pass
after the prompt prefill is `p2` when the prompt fits one prefill chunk. Labels: `stem-embedding`
(hc.cpp:57), `hc-normalized` and `hc-input` from `hc_mix_into` (hc.cpp:86-89,126-131),
`layer-normed` from `hc_combine` (hc.cpp:228), `moe-entry` and `shared-coeff` (ffn.cpp:3220,4714,
the latter two always recorded under layer 0 and overwritten per call inside a pass).

```powershell
foreach ($arm in @('none','mtp')) {
  $env:NINFER_VERIFY_DUMP = "$out\vfy_$arm"; New-Item -ItemType Directory -Force -Path $env:NINFER_VERIFY_DUMP | Out-Null
  $env:NINFER_MTP_SPEC_COST = '0'
  $spec = if ($arm -eq 'mtp') { @('--spec','mtp','--draft-tokens','7') } else { @('--spec','none') }
  & $exe $art --prompt $prompt --max-new 16 --greedy --kv-dtype rk4v4 --max-context 8192 --no-cuda-graph --print-token-ids @spec *> "$out\vfy_$arm.log"
  Remove-Item Env:NINFER_VERIFY_DUMP, Env:NINFER_MTP_SPEC_COST
}
Get-ChildItem "$out\vfy_none" -Filter 'p2-*' | Select-Object -First 12 Name
Get-ChildItem "$out\vfy_mtp"  -Filter 'p2-*' | Select-Object -First 12 Name
python "$r\tests\tools\mtp_spec_parity_diff.py" verify-diff "$out\vfy_none" "$out\vfy_mtp" --pass 2
```

The decoding side writes `w1` files, the verify side `w8`; `verify-diff` compares the decode
column with column 0 of the verify pass per `(pass, step, label)`. Interpretation for layer 0:
`stem-embedding` equal and `hc-normalized` equal but `hc-input` differs at step 0 => the HC mix
down/up differs (§3 item 5); `hc-input` equal but `layer-normed` differs at step 1 => the mixer
product (attention/GDN) differs; later steps cover the post-attention HC mix and the FFN/MoE
residual path. Run the same with `$env:NINFER_MTP_EXACT_VERIFY='1'` on both arms to see what the
GDN + dense-linear unification moved.

**`NINFER_RESIDUAL_DUMP` caveat for this artifact.** `text.cpp:4704-4717,4790-4843` hardcodes the
10240/2560 row counts (the 2560-wide Qwen3.8-Flash geometry) and `residual_dump` silently drops a
plane whose `ne[0]` does not match (`text.cpp:3430`). The abliterated Qwen4-35B artifact is hidden
2048 (`[loop] geometry layers=40 embd=2048 hc=4` in the round-4 logs), so only the 4-row
`mixer-inject` stages are written; `pre-mixer-combine`/`mixer-product`/`ffn-*`/`moe-*` are absent
and `dump-diff` on its own finds nothing to compare there. `NINFER_VERIFY_DUMP` and
`NINFER_GDN_DUMP` use the runtime dimensions and are the working probes for this artifact.
`dump-diff` remains valid for 2560-wide artifacts (or after someone in scope patches the hardcoded
rows in text.cpp, which task-59 forbids).

(d) GDN-plane check on layer 0 (to confirm the GDN parity claim directly; eager, same fixed T=8):

```powershell
foreach ($arm in @('none','mtp')) {
  $env:NINFER_GDN_DUMP = "$out\gdn_$arm"; New-Item -ItemType Directory -Force -Path $env:NINFER_GDN_DUMP | Out-Null
  $env:NINFER_GDN_DUMP_LAYERS = '0'
  $env:NINFER_MTP_SPEC_COST = '0'
  $spec = if ($arm -eq 'mtp') { @('--spec','mtp','--draft-tokens','7') } else { @('--spec','none') }
  & $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --no-cuda-graph --print-token-ids @spec *> "$out\gdn_$arm.log"
  Remove-Item Env:NINFER_GDN_DUMP, Env:NINFER_GDN_DUMP_LAYERS, Env:NINFER_MTP_SPEC_COST
}
python "$r\tests\tools\mtp_spec_parity_diff.py" gdn-diff "$out\gdn_none" "$out\gdn_mtp" --layers 0
```

- Default mode: `qc/kc/vc` differ (expected: DecodeFused FP32 epilogue vs composed BF16 record).
- `NINFER_MTP_EXACT_VERIFY=1` on both runs with identical `h` column 0 (check `h` plane first):
  `qc/kc/vc/z/g/beta/o/on` column 0 should be byte-identical (the exact GDN contract); if `h`
  differs, the divergence is upstream (HC mix etc.) and GDN parity can only be judged once the
  input hidden agrees.

(e) Optional existing probes: `NINFER_MTP_COLUMN_PROBE=tag` (first-round per-column top-1 and
top1-top2 gap, eager), `NINFER_SPEC_TRACE=1` (round-in/out tokens), `NINFER_NAN_PROBE=1` (every
linear's qtype/n/k/T, shows the per-column T=1 calls under exact mode).

Notes: (i) `--no-cuda-graph` is required for any dump (the dumps call `cudaStreamSynchronize`);
(ii) `NINFER_MTP_SPEC_COST=0` disables the Ada adaptive window so verify runs T=8 (wide=7), making
the `mtp` dump width 8 in both (c) and (d); (iii) `NINFER_RESIDUAL_DUMP_LAYERS` accepts compact
layer indices (also `-1` for all); (iv) if `build-win\apps\ninfer.exe` fails to launch because
other agents' concurrent tree edits broke the build, rebuild on a tree containing only the
task-59 changes or report the build log.
