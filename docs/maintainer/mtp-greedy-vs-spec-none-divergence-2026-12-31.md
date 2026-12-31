# MTP greedy vs `--spec none`: first divergence at generated token 26 (task-54)

Date: 2026-12-31. Baseline HEAD `542d10ced`. Scope: root-cause analysis of the q4native MTP
greedy output differing from `--spec none` after a shared prefix; no default behaviour changed,
no GPU run in this task (lead commands in §7). Companion helper:
`tests/tools/mtp_spec_parity_diff.py` (`ids-diff`, `dump-diff`).

## 1. Observed sequences (from the existing round-4 GPU logs)

Exact reproduction (`H:\TeleAgentWorks\infer-4090-port\ninfer\.temp\run-round4-gpu.ps1:38-47`,
output in `.temp\round4-gpu/ids2_none.log` and `ids2_mtp.log`):

```
build-win\apps\ninfer.exe R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer ^
  --prompt "Explain in three short sentences why a unified memory budget matters for a local language model server." ^
  --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --print-token-ids [--spec none | --spec mtp --draft-tokens 7]
```

`tests/tools/mtp_spec_parity_diff.py ids-diff .temp/round4-gpu/ids2_none.log .temp/round4-gpu/ids2_mtp.log`:

| item | value |
|---|---|
| generated ids | 96 both |
| common prefix | 25 ids (indices 0..24, i.e. 25 tokens `760 1156 6587 264 … 82428 4779`) |
| **first differing index** | **25 (1-based token 26)**: none `1`, mtp `7786` |
| window none[19..48] | `1558 3421 13 328 82428 4779 1 1532 4222 18675 310 41275 4779 17120 318 4650 7905 35919 579 41275 4779 5904 1881 13540 321 21966 681 466 777 8524` |
| window mtp[19..48] | `1558 3421 13 328 82428 4779 7786 1 1892 4222 21345 310 41275 4779 17120 318 4650 7905 35919 41275 4779 11 466 5904 21966 10968 6126 4779 681 466` |

(`docs/maintainer/three-tier-memory-design-2026-12-31.md` §13.5 described the split as "约第 29
个 token"; the complete id lines in `ids2_*.log` put the first mismatch at index 25. After the
first mismatch the trajectories partly re-align, e.g. both emit `4222`, `310 41275 4779 17120…`,
so the two outputs are different tokens chosen around the same near-tie, then cascade.)

Configuration in the MTP log: `[draft] Ada sm_89 (>=64 SM) MTP: NINFER_MTP_SPEC_COST=1 default`
(`src/runtime/engine/model_instance.cpp:7174-7183`) and `[draft] cost-aware adaptive MTP window
wide=7 low=3` (`ids2_mtp.log`). The MTP run therefore verifies **8-column** (wide k7) or **4-column**
(low k3) target rectangles; `--spec none` decodes one **1-column** row per step.

## 2. Root cause: verify and single-row decode are not the same arithmetic contract

Both paths run the same layer code, but not the same kernels. `ordinary_decode_batch` binds
`active_sequence_width_ = 1` and calls `run_layers(x, Phase::Verify, tap)`
(`src/models/common/text_arch/execution/text.cpp:2275-2499`, width at 2343, call at 2426).
`target_verify_batch_impl` binds `active_sequence_width_ = width` (8 or 4) and calls the same
`run_layers(x, Phase::Verify, tap)` on `columns = width * batch` columns
(`text.cpp:2502-2728, 2599, 2601, 2691`). Every op downstream sees `tokens = 1` vs `tokens = 8/4`
(or `columns = 8/16/32` for multi-lane verify) and many of the quantized kernels switch schedule on
that number, changing FP32 accumulation/reduction order and BF16 rounding. The model is the
abliterated `Qwen4-35B-A3B` q4native artifact (`layers=40 embd=2048 hc=4`, `qsa_interval=4`,
format census `q4_g64_fp16 135 / q5_g64_fp16 125 / q8_g32_fp16 173 / q6_g64_fp16 1`, output head
`q6_g64_fp16 [248320, 2048]`).

Concrete, code-level T-dependent numeric paths in the target forward:

1. **Q6 output head — definitely different kernels.** `src/ops/linear/q6/shapes/n248320_k2048.cpp:5-8`:
   `tokens <= 1` → `launch_q6_a16_gemv_r4_w2_g16` (GEMV); `tokens <= 16` →
   `launch_q6_a16_sliced_r32_t16_w4_s2` (sliced-K MMA + partial reduction). The final BF16 logits
   for the anchor/verify columns are therefore produced with different accumulation orders in
   spec-none vs MTP (T=8; T=4 also sliced here). Logits are stored BF16 (`text.cpp:2601/2714/2728`),
   so a near-tie top-1/top-2 pair is decided by those ULP-level differences.
   The BF16 precision head has the same structure (`bf16/shapes/n248320_k2560.cu:35-38`: GEMV for
   T<=1, sliced-K MMA for T<=8), i.e. T-invariance is not guaranteed by construction there either;
   the historical "precision spec exact at 24 ids" observation is empirical, not a contract.
2. **Q8_G32_FP16 dense projections.** For the hidden-2048 shapes, e.g.
   `src/ops/linear/q8/shapes/n512_k2048.cpp:12-19` (shared-expert gate/up) and
   `n1024_k2048.cpp:6-7`: `tokens <= 4` → `launch_q8_a16_simt_r8_t4`; `tokens <= 80` (T=8) →
   `launch_q8_a16_sliced_r16_t16_w8_s2`. `n12288_k2048.cpp:6-7` and `n9216_k2048.cpp:6-8` stay on
   `simt_r8_t4` up to T=13/16 but the MMA routes above differ. Different kernels → different
   per-column dot-product accumulation for the same hidden vector.
3. **GDN input projection has two different numeric contracts: decode fused vs verify record
   composed.** In ordinary decode (`Phase::Verify`, `GdnStateAction::UpdateInPlace`, width=1)
   `gdn_mix` calls `gdn_projection_snapshot` (`text.cpp:3910-3916`); the Q8 snapshot wrapper selects
   `DecodeFused` for `width==1, batch==1` (`src/ops/gdn_input_proj/q8/q8_gdn_input_plan.cpp:89-92`,
   `src/ops/wrapper/gdn_input_proj.cpp:558-563`) and feeds **FP32 projection accumulators** into the
   fused conv epilogue. In MTP verify `target_verification` binds `GdnStateAction::RecordForReplay`
   (`text.cpp:3865-3874` → `gdn_projection_record`, bound by `target_verification.cpp:35`), and the Q8 record wrapper deliberately sends
   every record rectangle through `compose_record` — **BF16-materialise the projection, then a
   generic conv record kernel** (`src/ops/wrapper/gdn_input_proj.cpp:711-723`; comment at 711-715:
   "A batch==1 fused split-K record epilogue consumes FP32 projection accumulators, while batch>1
   goes through compose_record (BF16 materialize + generic conv record) … Keep every record
   rectangle on the composed BF16 contract"). So for every GDN layer the verify path's
   q/k/v/z projection and conv input are numerically different from spec-none **even before any
   width effect**. This is the same class of difference measured earlier in
   `docs/maintainer/gdn-input-batch-determinism.md:27-37,117-128` (`gdn_kc` hash differing T=1 vs
   T=2 because GEMV/FP32 epilogue vs materialised BF16), which is why precision/Flash-Next had
   "verify 与 decode 不是同一数值路径" notes (`v9-qwen4exp-register.md:408-411`).
4. **MoE / FFN.** Routed q4_g64 gate/up + q5_g64 down for this model use the `h2048_i512_e256_k8`
   policy (`src/ops/moe/routed_swiglu/cuda/dispatch.cpp:17-27`): both T=1 and T=8 stay on the
   token path (`kGroupedFirst = 47`, dispatch.cpp:7-12), but the plan differs by token count:
   `paths_per_block = tokens==1 ? (shared?9:8) : (shared?3:4)`, `output_rows = tokens<=2 ? 1 :
   tokens<=17 ? 2 : 4`, `single_token = tokens==1` (`.../q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp:10-33`),
   and `token_swiglu` selects `Traversal::Single` vs `Traversal::Token` plus `Rows` 1 vs 2
   (`token_swiglu.cu:390-440,551-594`). Fast/Paths variants are documented bit-identical, and the
   per-route dot loop (`token_gate_up` 53-135, `token_down` 261-341) has the same shape for both
   traversal modes; however the router logits and top-k/softmax route selection run on dense
   projections whose kernel also changes with T, so routing coefficients (or a near-tie expert
   route) can differ. The shared expert's Q8 gate/up is the `n512_k2048` kernel above.
5. **QSA layers (every 4th) — merge arity deliberately aligned; indexer is width-dispatched.**
   The sparse-GQA plan pins the online-softmax split count to the canonical arity for any pass
   with `tokens*batch <= 64` (T=1 at B=1, verify rectangles up to k12 C4), explicitly "so two split
   counts cannot produce the same bits for one query" (`src/ops/softmax_attention/qsa/sparse_gqa_plan.h:57-92`).
   The indexer launch still dispatches different tile kernels for `width <= 4`, `<= 8`, `<= 16`
   (`.../qsa/indexer_launch.cu:47-53`), so indexer scores (and therefore selected blocks on a
   near-tie) can in principle differ between T=1 and T=8; but attention support/merge is the one
   part already built to be T-invariant for these widths.
6. **GDN recurrence kernel itself is shared.** Decode `gated_delta_net_batch_update`, verify
   `gated_delta_net_replay_record` and accept-fold all call `run_recurrent_sequence`
   (`src/ops/linear_attention/gated_delta_net/recurrent.cuh:680-704`) with the same
   `OutputEffects::publish_output` readout (179-187; RecordEffects delegates to it, 205-210) and
   `NormalizeInputs=true`, so given identical q/k/v/g/beta and starting state the recurrence output
   per column is the same arithmetic; the GDN divergence enters through the projection/conv inputs
   (item 3) and through the hidden state from earlier layers.
7. **HC (gated residual).** The default path is the unfused `hc_mix` / `hc_combine_norm`
   (`src/models/qwen3_8_flash/execution/hc.cpp:117-130,151-222`); the T=1-only `hc_fused_pair`
   (`hc.cpp:97-116`) needs opt-in `NINFER_HC_FUSED`, and the wide BF16-TC pair starts at T>=9 and
   needs opt-in `NINFER_HC_BF16TC` (`hc.cpp:29-38,68-96,138-149`). Neither opt-in is in the
   default run. However the default unfused `hc_mix` itself is T-dependent:
   `src/ops/gated_residual/mix/plan.cpp:20-36,69-101` routes `Down` by `columns = tokens` (T=1
   `Gemv`, T=2..4 `Simt`, T=5..32 `Split8x16` on sm_89) — see task-59
   (`docs/maintainer/mtp-numeric-contract-exact-verify-2026-12-31.md` §3 item 5). `hc_combine_norm`
   uses the same `Pairs256` schedule for tokens<=32.

**What is NOT the cause.** The MTP draft head, proposal head, acceptance bookkeeping and KV/state
commit are not why token 26 differs. For greedy sampling the verifier takes the target argmax per
verify column under the request mask (`text.cpp:2729-2741,2785-2790`), acceptance only licenses
draft tokens equal to that target token, and the bonus is the next target token
   (`program/speculative/target_verification.cpp:81-140` → `speculative_accept_sparse_drafts` at 134). The
emitted MTP tokens are exactly the greedy sequence of the **verify arithmetic**. A different
target kernel schedule (items 1-4) is sufficient to flip a near-tie, which then changes the context
for all later tokens (the re-alignment around `4222`/`41275 4779` is just both trajectories
agreeing again on the following strong tokens). The draft head's own T-dependent kernels only
change acceptance rate, not the committed tokens. The old artifact already showed the same
phenomenon earlier (`docs/maintainer/qwen4-a3b-release-notes.md:2333-2336`: q4native
MTP/DFlash2 not bit-identical at 24 greedy tokens, divergence at token 9, full and optimized
proposal heads alike; precision spec exact; suspected quantized-expert verify batch arithmetic),
and `docs/maintainer/qwen4-35b-strata-port-audit.md:10770-10773` records the same for MTP/DFlash2.
`docs/maintainer/strata-v0.2.45-port-p0-p1.md:51` also notes different MTP draft widths already
change the greedy trajectory; here the default Ada `NINFER_MTP_SPEC_COST=1` adaptive window
(wide=7/low=3) means rounds may run at T=8 or T=4, both of which differ from T=1, and even the two
verify widths can pick different kernels for `n512_k2048` (T=4 → `simt_r8_t4`, T=8 →
`sliced_r16_t16_w8_s2`).

## 3. Why the 24-id gate passed

- The canonical 24-id gate compares the first **24 generated ids** (indices 0..23). Here the two
  arms agree on indices 0..24 (25 ids); the first mismatch is index 25 (token 26). So the gate is
  simply shorter than the shared prefix of this prompt. The same was already true for the old
  q4native artifact where divergence was at token 9 for that prompt (the 24-id gate only passed
  because its prompt/golden pair did not hit a flip inside 24 ids; the release note explicitly
  flagged q4native spec as non-bit-identical).
- The 24-id gate is a **no-spec** numerical gate for the canonical golden sequences
  (`docs/maintainer/canonical-benchmark.md`; q4native 24-id `760 1156 …`), not an MTP-vs-none
  bit-exactness gate. MTP output is verified by acceptance/PPL and by the verify's own target
  argmax; the spec parity claim on q4native never held beyond the first few greedy tokens.

## 4. Impact

- **Affected**: q4native artifact (`q6/q8/q4/q5` quantized target weights) with MTP or DFlash2
  speculative verification; any greedy generation long enough to hit a top-1/top-2 near-tie
  (observed token 9 on the old artifact prompt, token 26 here). Multi-lane verify (`columns =
  width*batch`, e.g. 16/32 for C2/C4) selects even wider T schedules and shows the same class of
  drift (batch summary in `.temp/gpu-gates/batch_summary.log`: `hash=none NO` for every MTP arm;
  MTP arms' hashes also vary with draft width/adaptivity).
- **Not affected / not a correctness bug**: the emitted tokens are the target verifier's greedy
  argmax for the arithmetic it ran; repeated runs with the same fixed config are deterministic
  (verify with §7 A); no state/KV, rollback, accept bookkeeping or NaN issue is implied; PPL and
  sampled distributions are essentially unchanged; the 24-id no-spec golden and PPL gates pass.
- **Expectation to update**: do not require `--spec mtp`/`--spec dflash2` greedy output to be
  bit-identical to `--spec none` on q4native artifacts; compare within a prefix or per-arm
  goldens, and rely on verify-target semantics + acceptance/PPL for correctness. Precision
  (BF16/G32 non-q4native) behavior has been exact for the tested 24 ids, but the same T-dependent
  schedules exist for its BF16 head (`n248320_k2560.cu:35-38`), so do not claim a bit-exact
  contract there either without a gate.

## 5. Low-risk alignment options (assessment)

| option | what it would take | cost/risk | verdict |
|---|---|---|---|
| A. Align GDN record contract with decode's fused FP32 epilogue | Give the Q8 (and q4/q5 if used) GDN record path a fused SplitKMma record epilogue for `width>1` that keeps FP32 accumulators (the width-1 fused record path existed and was reverted for cross-batch determinism; see `gdn-input-batch-determinism.md:115-155`). Touches ops/gdn_input_proj kernels, acceptance changes, new parity gates. | Medium-high kernel work; changes MTP/DFlash2 numeric outputs vs today; decode baseline unchanged. | Largest single candidate (every GDN layer's inputs differ by contract today), but not a one-line/low-risk change and needs GPU parity. |
| B. Unify dense linear/head schedules for T=1..8 (one schedule per qtype/shape, or per-column T=1 dispatch for verify) | e.g. force Q6 head `[248320,2048]` and Q8 shapes to the same kernel for all T in 1..8, or run T=1 kernels per verify column. | Per-column GEMV on verify re-reads every weight ×T (severe slowdown) and needs changes in Q6/Q8/Q4/Q5 shape dispatchers; using the T=8 schedule for T=1 changes the no-spec 24-id baseline and decode latency. | Not low-risk/perf-neutral. |
| C. Change spec-none decode to the verify arithmetic (pad T=1 to T=8) | Decode would use the T<=8 schedules; new canonical goldens required. | Changes the canonical no-spec numeric contract (24-id/PPL baselines) and decode speed for every user, not just MTP. | Not acceptable as default. |
| D. Margin-gated exact greedy fallback | Detect near-ties from verify logits, recompute only those positions with a T=1 reference (ordinary decode) and truncate acceptance there. Needs single-row state/KV/record recomputation at accept time, extra D2H/logit-margin op, tuneable threshold; still heuristic unless the logit error is bounded. | High integration risk across text/verify/state; graph capture implications; no guaranteed exactness bound. | Not low-risk; park. |
| E. Keep default, document and gate accordingly | No default code change. An opt-in `NINFER_VERIFY_DECODE_ARITH=1` diagnostic arm (added in `src/ops/linear/linear.cpp`, default OFF) runs narrow (T<=8) Q4/Q5/Q6/Q8/BF16 dense `ops::linear` calls column-by-column through the T=1 dispatch for A/B experiments; it does not cover GDN record/compose or MoE kernels. | Zero default risk; the arm is slow (T launches, weights re-read per column) and diagnostic only. | Recommended for this round. |

An opt-in "exact mode" that truly guarantees `--spec mtp` greedy == `--spec none` would have to
compute every committed token with the T=1 arithmetic, which is equivalent to no-spec decoding plus
wasted draft work; a partial arm is only a diagnostic. No default change is recommended.

## 6. Precise GPU bisection plan for the lead (not run in this task)

The repository already has `NINFER_RESIDUAL_DUMP=<dir>` (BF16/FP32 planes per layer and stage,
`text.cpp:3397-3437`; dumped stages at `4636-4649,4722-4744,4762-4775`) and
`NINFER_RESIDUAL_DUMP_ONLY=1` (exits after the first pass reaches layer 3, `text.cpp:4651-4655`).
The dump synchronises the stream, so it cannot run inside a CUDA graph: use `--no-cuda-graph`.
The first verify-shaped pass of spec-none is its first decode token (width 1); the first
verify-shaped pass of MTP is its first round at the same anchor/position (width 8 when a fixed
verify frame is used; set `NINFER_MTP_SPEC_COST=0` to keep k7 at T=8 rather than the adaptive
T=4/8 mix). Compare the MTP rectangle's column 0 with the single decode column using
`tests/tools/mtp_spec_parity_diff.py dump-diff`; the first differing stage names the responsible
component (e.g. `mixer-product`/`post-mixer-normed` with equal `pre-mixer-combine` ⇒ the
attention/GDN mixer; `ffn-product-arg` differs while `ffn-input-arg` equals ⇒ FFN/MoE; everything
equal through layer 2/3 ⇒ later layers or the output head).

```powershell
$r = 'H:\TeleAgentWorks\ninfer-4090-port\ninfer'
$exe = "$r\build-win\apps\ninfer.exe"
$art = 'R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer'
$prompt = 'Explain in three short sentences why a unified memory budget matters for a local language model server.'
New-Item -ItemType Directory -Force -Path "$r\.temp\parity" | Out-Null

# A. ids diff (two runs each arm; same command as run-round4-gpu.ps1)
foreach ($arm in @('none','mtp')) { foreach ($run in 1,2) {
  $spec = if ($arm -eq 'mtp') { @('--spec','mtp','--draft-tokens','7') } else { @('--spec','none') }
  & $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --print-token-ids @spec *> "$r\.temp\parity\ids_${arm}_${run}.log"
}}
python "$r\tests\tools\mtp_spec_parity_diff.py" ids-diff "$r\.temp\parity\ids_none_1.log" "$r\.temp\parity\ids_mtp_1.log"

# B. eager first-pass residual planes: spec none (T=1) vs mtp fixed wide k7 (T=8)
Remove-Item Env:NINFER_MTP_SPEC_COST -ErrorAction SilentlyContinue
$env:NINFER_RESIDUAL_DUMP = "$r\.temp\parity\dump_none"; $env:NINFER_RESIDUAL_DUMP_ONLY = '1'
& $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --no-cuda-graph --spec none --print-token-ids *> "$r\.temp\parity\d_none.log"
$env:NINFER_RESIDUAL_DUMP = "$r\.temp\parity\dump_mtp"; $env:NINFER_RESIDUAL_DUMP_ONLY = '1'; $env:NINFER_MTP_SPEC_COST = '0'
& $exe $art --prompt $prompt --max-new 96 --greedy --kv-dtype rk4v4 --max-context 8192 --no-cuda-graph --spec mtp --draft-tokens 7 --print-token-ids *> "$r\.temp\parity\d_mtp.log"
Remove-Item Env:NINFER_RESIDUAL_DUMP, Env:NINFER_RESIDUAL_DUMP_ONLY, Env:NINFER_MTP_SPEC_COST -ErrorAction SilentlyContinue
python "$r\tests\tools\mtp_spec_parity_diff.py" dump-diff "$r\.temp\parity\dump_none" "$r\.temp\parity\dump_mtp" --layers 0,1,2,3
```

Check in `d_none.log`/`d_mtp.log` that the first `[res-dump]` pass really is the first decode step
at the same anchor (the MTP warm-up must not run a different frontier first); if in doubt add
`NINFER_SPEC_TRACE=1` (round-in/round-out lines, `decode.cpp`/`mtp.cpp`) to confirm the frontier.

**Correction (task-59):** the residual-dump call sites in `text.cpp:4704-4717,4790-4843` hardcode
the 10240/2560 row counts of the hidden-2560 geometry, and `residual_dump` drops a plane whose
`ne[0]` does not match (`text.cpp:3430`). The abliterated Qwen4-35B artifact is hidden 2048
(`[loop] geometry layers=40 embd=2048 hc=4` in the round-4 logs), so on this artifact only the
4-row `mixer-inject` stages are written and the `dump-diff` stage comparison above has nothing to
compare. Use instead `NINFER_VERIFY_DUMP` (`stem-embedding`, `hc-normalized`, `hc-input`,
`layer-normed`, `moe-entry`, `shared-coeff`) and `NINFER_GDN_DUMP` (`h/g/beta/qc/kc/vc/z/o/on`),
both sized from the runtime geometry; the task-59 doc §7 gives the exact commands and the
`verify-diff` / `gdn-diff` helper subcommands. `dump-diff` remains valid for hidden-2560
artifacts.

Optional dense-linear experiment (code added, default OFF, not built/run here):
`NINFER_VERIFY_DECODE_ARITH=1` in `src/ops/linear/linear.cpp` (`dispatch_linear`) slices a
(task-59 widened it to `T>1, T<=16`; `NINFER_MTP_EXACT_VERIFY=1` also enables it — see
`docs/maintainer/mtp-numeric-contract-exact-verify-2026-12-31.md`) dense Q4/Q5/Q6/Q8/BF16
`ops::linear` call into T single-column `T=1` dispatches with
the same weight. With it, QKV/attention projections and the Q6 output head use the single-row
decode kernels per column; if MTP greedy then matches `--spec none`, the dense-linear schedules
are the whole story, if it still diverges the remaining contributors are outside `ops::linear`
(most notably the GDN input-projection record/compose contract, MoE routed/shared kernels and the
QSA indexer). It does not cover `gdn_projection_record`/`compose_record`, `routed_swiglu`,
`topk_softmax_route` or the QSA prepare/indexer ops, and it is slow (one launch per column, weight
re-read per column), so it is a diagnostic arm only, never a default. It also cannot by itself
make the verify width 4 low frame or multi-lane `columns=width*batch` match; experiment at fixed
wide k7 single lane (`NINFER_MTP_SPEC_COST=0`) for a clean comparison.

Other existing read-only probes: `NINFER_MTP_COLUMN_PROBE=tag` prints first-round target top-1 and
top1-top2 gap per verify column (`program/speculative/mtp.cpp`, eager only); `NINFER_NAN_PROBE=1`
prints `[linear] qtype=… n=… k=… T=…` for every linear call if you want to list which T each
shape actually sees. A cheap follow-up experiment, if the head is suspected to dominate, is an
opt-in diagnostic arm in `src/ops/linear/linear.cpp` (env `NINFER_VERIFY_DECODE_ARITH=1`) that
dispatches each column through the T=1 kernel for `ops::linear` (dense projections + head only;
GDN input-proj record/compose and MoE kernels are not routed through `ops::linear` and would stay
different); it is not added in this task because it is untested on GPU and does not by itself
cover the GDN-record contract difference.

## 7. Verification done in this task (no GPU / no build)

- Parsed the existing complete id lines in `.temp/round4-gpu/ids2_none.log` / `ids2_mtp.log` with
  the new helper: 25-id common prefix, first mismatch index 25 (none `1` vs mtp `7786`).
- Validated `tests/tools/mtp_spec_parity_diff.py dump-diff` on synthetic BF16 planes (column-0
  extraction, first differing layer/stage, max BF16 delta).
- All findings above are from source at HEAD `542d10ced`; the only `.cpp` changed by this task is
  the opt-in `NINFER_VERIFY_DECODE_ARITH` diagnostic arm in `src/ops/linear/linear.cpp`
  (`dispatch_linear`, default OFF, compiled/verified by lead).
- Recommendation to lead: keep the default unchanged, record q4native MTP/DFlash2 greedy as
  **not bit-identical to `--spec none`** in the verification contract, keep the 24-id/PPL no-spec
  gates as they are, and treat "align the GDN record projection contract" as the first candidate
  for a future dedicated exact-parity project (option A), with B/C/D rejected as default changes.
