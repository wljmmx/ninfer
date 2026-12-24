# task-100 QSA own-KV draft attention — wiring design and blockers

Status: **CPU design/plumbing only. Not GPU-gate-ready.** No MTP attention path reads the new
QSA state yet. This document records the exact call sites and the accepted-prefix lifecycle
found during the CPU pass so the next implementation does not guess at them.

## What exists

- `DecoderStateSpec::mtp_qsa` separate optional cache, planned by `plan_cache` with
  `allow_streamed_qsa=false`; the default-OFF `NINFER_MTP_QSA=1` startup gate allocates it.
- `QsaOwnKvLaneState` bookkeeping (`append_rows`, `commit_window`, `invalidate`,
  `reset_to`) and one `ProgramImpl::mtp_qsa_lanes` cursor per MTP QSA state slot.
- `PagedKVCache::copy_qsa_tail_slot_to/from(slot)` verified by
  `ninfer_qwen4_35b_mtp_qsa_gpu_test` on an MTP cache (slot allocation/copy only).
- MTP indexer weight plumbing: `MtpParameters::indexer` is now populated from the indexed
  MTP `block.mixer` (the same `IndexerParameters` shape as a text QSA layer). Nothing projects
  through it yet.
- `VerifyAccept` now copies `MtpDecodeEgress` to the Host before returning, so the existing
  `device.synchronize()` in `decode_mtp_batch` exposes `licensed_counts`/`accepted_drafts`
  before the eager Draft body. GPU-validated with the captured mode-2 MTP graph + the new
  `NINFER_MTP_QSA=1` allocation: C4 `t100_qsa_egress_graph_c4` wall 15.29 s, free_after
  1297.4 MiB, governor 0, all four golden hashes and 256/256/165/147 tokens, graph family
  captured, no fallback.
- `workspace::mtp_index_projection(...)` and `MtpIndexProjectionRoots` allocate the MTP
  index-query/index-key BF16 matrices on demand (returns empty without an indexer). The MTP
  attention tails do not call it yet.
- `QsaPrepareParameters::norm_unit_offset` (default true) carries the folded vs raw norm
  convention through the QSA prepare kernel; `mtp_qsa_prepare_parameters()` exposes the MTP
  raw convention but is not called by an MTP prepare site yet.
- `mtp_forward_decode_batch` now publishes MTP QSA pass metadata while calling the MTP core:
  `base` copies `cache_positions[0,b]`, record offsets are zero, `active_qsa_columns_` is the
  MTP live-column vector, and source/destination tail slots are the MTP table rows. This only
  binds values; the QSA attention/prepare branch still has to consume them.
- `mtp_forward_batch`, `mtp_forward_ar_step`, and `mtp_prefill_chunk` now publish the same
  single-lane metadata through `begin_mtp_qsa_single_pass`: all T columns live, base=positions[0],
  record offsets zero; source/destination slots are `io_.backend_kv_table_row`. CPU compile + state
  test pass. Again this is binding only; the MTP QSA branch must consume it.
- `TextContext::mtp_qsa_index_projection(input, tokens)` now performs the real two
  `mtp_->indexer` projections (query/key) through `ops::linear` and the existing
  `workspace::mtp_index_projection` allocation. Both MTP attention tails call it after the
  main projection, and `mtp_prefill_chunk`'s `kv_bulk` calls it on the same block input.
  This is gated by the experimental MTP QSA cache being present; outputs are not consumed by
  `qsa_prepare` yet.

GPU canary (task-100): tuned mode-2 eager C1 with `NINFER_MTP_QSA=1` and the projection calls
active: wall 6.49 s, free_after 2028.8 MiB, governor 0, exact `f3b6713c`, 256 tokens, 158/290.
So the real indexer matrices project without shape/launch errors through prefill and decode;
this is still an unused-output canary, not an attention/exactness gate.

MTP QSA scratch is now priced in the workspace plan **only when `NINFER_MTP_QSA` is set and the
MTP layer has indexer weights**: `mtp_qsa_scratch` adds `qsa_roots`, `mtp_index_projection`,
the two indexer linear workspaces, and the `qsa_indexer` + `qsa_sparse_gqa` capacities at the
same width/batch and visible envelope used by target QSA. It is included in `mtp_full_core`,
`mtp_decode_core` (per batch width alignment/AR), and the MTP prefill-chunk planner (which also
prices a full-width MTP attention projection for the future index/QSA prepare path). Default
(no env) plans are unchanged.

GPU canary after planning change: tuned mode-2 eager C1 + `NINFER_MTP_QSA=1` wall 6.44 s,
free_after 2028.0 MiB, governor 0, exact `f3b6713c`, 256 tokens. QSA attention is still not
invoked; this only proves the enlarged plan starts and runs.

### MTP QSA attention helper implemented (not called yet)

`TextContext::mtp_qsa_attention(...)` now constructs the full QSA chain for an MTP rectangle:

- `workspace::qsa_roots` + `project` of `mtp_->indexer->query/key` into
  `QsaProjectionView` (main q/k/v plus index q/k; q and index-q outputs alias the projection
  inputs as the Op admits);
- `QsaBatchView` from positions, the bound live columns and MTP table rows; `qsa_rope` reshaped
  to `[width,axes,batch,1]`; `QsaRawRecordWriteView` from qsa roots plus offsets;
- `ops::qsa_prepare` with `mtp_qsa_prepare_parameters()` (raw norm convention) and the MTP
  own cache views (`batch_layer_view(0)`, `qsa_index_layer(0)`, shared block tables);
- `ops::qsa_indexer` and `ops::qsa_sparse_gqa` with the envelope derived from MTP cache
  capacity and the causal envelope / `active_qsa_visible_tokens_`;
- `ops::qsa_tail_extract` from before→after per-lane tails using the same table rows.

It returns the already-gated attention `[query_width, width*batch]`. The following wiring adds
the tails/prefill branches and speculative AR snapshot/restore; this remains a candidate for
the next GPU canary.

### Wired into MTP tails/prefill and speculative tail rollback

- `mtp_hc_tail` and `mtp_forward_tail` now take the QSA branch when the MTP QSA cache exists:
  they pass their projected q/gate/k/v rectangles to `mtp_qsa_attention` and use its gated
  output directly (no extra sigmoid; dense cached attention is skipped in that arm).
- `mtp_prefill_chunk` QSA arm projects the full MTP rectangle with `mtp_projection`, runs
  `mtp_qsa_attention` for every chunk, copies the gated attention outside the bulk scope
  before it is reused, and the final chunk consumes its last column instead of the dense
  cached attention. Non-final chunks still update the MTP QSA caches/tail for the next chunk.
- The Draft phase snapshots each lane's MTP QSA tail **after the accepted-prefix alignment
  call and before the AR loop**, then restores those bytes after the speculative AR chain
  (`MtpBatchContext.qsa_tail_snapshots`, `copy_qsa_tail_slot_to/from`). This is the device half
  of the accepted-prefix rollback contract; the Host `mtp_qsa_lanes` cursors are allocated but
  are not advanced by this hook yet.
- `pass_visible` semantics: prefill `chunk_envelope.max_visible_keys` is
  `base_i + t0 + len` (last live position, host-known), and decode envelopes use
  `max_frontier + k + step + 2`; the helper uses that as the pass bound, clamped by cache
  capacity. This is an upper bound for decode, exact for prefill chunks.

The first GPU canary has now been run with the helper enabled (default off; only
`NINFER_MTP_QSA=1` selects it).

### GPU canary results (task-100)

On HEAD `a30f6ff8e` + wiring commit `ffbfee3f1`, tuned q4native mode-2 recipe, default
`NINFER_MTP_QSA` unset unless noted:

- **C1 QSA** (`NINFER_MTP_QSA=1`): wall 6.49 s, free_after 2017.8 MiB, governor 0, ready,
  all requests okay. Output hash `84186c405974691d`; acceptance 157/292 (53.8%). A second C1
  run reproduced the same hash and acceptance (`t100_content_on`).
- **C4 QSA eager**: wall 18.85 s, free_after 1298.8 MiB, governor 0; hashes
  `84186c40`, `625f5671`, `eef94182`, `71c41de2`; completion tokens 256/256/143/142;
  acceptance 83/180, 152/308, 157/292, 78/192.
- **C4 QSA + captured MTP graph**: wall 14.93 s, free_after 1292.8 MiB, governor 0; the same
  four output hashes, tokens and acceptance multiset as QSA eager; graph family captured, no
  fallback.
- **24-id/PPL gates** on the current build pass for both the plain and mode-2 gates:
  IDs match, NLL/PPL `0.161607 / 1.175399`.

**Exactness caveat:** the QSA draft arm does not reproduce the dense MTP output hashes
(dense C1 `f3b6713c`, acceptance 158/290). This is expected from a sparse-draft semantic change
but is not yet validated against a q4lite/upstream QSA oracle. A target-only `--spec none`
run also differs from dense MTP and from QSA (`a8bbefed`, 879 bytes), consistent with verify
rounding/batching changing greedy output; token equality to dense is therefore not a valid
oracle here. QSA eager and graph agree with each other and repeats are deterministic. Do not
claim parity with upstream QSA until the oracle gate is run. Default remains OFF.

### Oracle / differential gate attempt (blocked on sparse-GQA oracle failures)

The first oracle work split into small-context real-model differential and the existing QSA
operator oracle suites:

- **Small context differential PASS.** A 354-token prompt (<2048; upstream says the selection
  must then cover every token) run with MTP dense and with `NINFER_MTP_QSA=1` produced the
  same content hash `6933310570e8ed4f`, same 128 completion tokens and same acceptance
  81/135 (both `wall` ~2.8/3.1 s, governor 0). This validates the all-select
  prepare/index/sparse path through the real MTP wiring.
- **Indexer oracle PASS.** `ninfer_qsa_indexer_test` (independent top-512 block selection
  criterion, including histories 2047–2053 and 262144) exits 0.
- **Sparse-GQA oracle FAIL.** `ninfer_qsa_sparse_gqa_test` exits 1 for both
  `--kv-cache bf16` (5 mismatching cases) and `--kv-cache rk4v4` (7 mismatching cases),
  including `T=33 B=8 L=8192`, `T=256/257 L=8192 cap=512`, `T=256/257 L=8192 cap=17`, and
  rk4v4 `T=339..341 L=8192 cap=17` / `T=1024 L=8192 cap=512`. Example:
  `T=256 B=1 L=8192 cap=512 actual=0.141602 vs reference=-0.0177857` at index 892765.
  The test source/fixture and `src/ops/softmax_attention/qsa/sparse_gqa.cpp` are untouched by
  task-100; the failures need triage (stale oracle vs kernel). Until that passes, long-context
  sparse attention correctness is **not** validated and default must stay OFF.

Evidence: `.temp/task72/t100_qsa_oracle_gate_summary.json`,
`.temp/task72/qsa_oracle_sparse_bf16.log`, `.temp/task72/qsa_oracle_sparse_rk4v4.log`,
`.temp/task72/qsa_oracle_indexer.log`.

### task-103: sparse-GQA oracle failure resolved (real launch-argument bug)

The sparse oracle failures were a **real kernel launch bug**, not a stale oracle. For
`queries >= 256` the plan returns the direct Mma descriptor with the generic `key_rows = 32`,
but dispatch selects the small-chain `N=16, one-warp` kernel (or a single-slice `N=16` form).
The device computes `work().tiles = ceil(n / key_rows)` from `a.key_rows`; keeping 32 there
made `end = tiles * 16 = ceil(n/32)*16`, which truncated or dropped selected tokens whenever
the support exceeded 16 tokens (`cap > 4` plus the 0–3 token tail). Small `cap=3` cases stayed
inside one 16-token tile and passed. `NINFER_QSA_GEOM=4` (32-key/two-warp) also passed,
confirming the isolation.

The fix binds `a.key_rows` to the instantiated kernel width in
`sparse_gqa_launch.cu`: `mma_kernel_key_rows(queries)` (16 for small-chain/single-slice,
32 otherwise), with asserts at every `N=16`/`N=32` launch branch; the single-KV kernel sets
16 explicitly. The host split bound also uses the same real kernel width rather than
`plan.key_rows`. No plan sizing field is used for device tile bounds.

Regression coverage added for `T=256/257, L=8192, cap=5/17` in BF16 and in the shared
quantized runner (so every quantized format inherits it).

- `ninfer_qsa_sparse_gqa_test --kv-cache bf16`: **PASS** (full suite, exit 0).
- `ninfer_qsa_sparse_gqa_test --kv-cache rk4v4`: **PASS** (full suite, exit 0).
- Post-fix real MTP QSA C1: hash `2e77c9aea365a769`, 256 tokens, acceptance 149/316, wall
  5.27 s, free 2085.9 MiB, governor 0.
- Post-fix MTP QSA C4 eager: hashes `2e77c9ae`, `c4d052a6`, `bee93244`, `659e920d`, all 256
  tokens, wall 26.53 s, free 1312.0 MiB, governor 0. C4 + captured graph: same four hashes,
  all 256 tokens, wall 17.71 s, free 1301.9 MiB, governor 0, family captured, no fallback.
- 24-id/PPL gates still pass for both plain and mode-2 gates (`0.161607 / 1.175399`).

The pre-task-103 long-context QSA canary hashes (C1 `84186c40`, C4 `84186c40/625f5671/...`)
were produced while this truncation bug was active and are **superseded**. The earlier
small-context (354-token) differential used the FullPrefix kernel, not the small-chain kernel,
and remains valid. Default stays OFF pending the lead's parity/default decision.

### task-104 follow-up: oracle coverage, selection trace, QSA/dense decision data

- **Full `ninfer_qsa_sparse_gqa_test` now passes all ten formats**: bf16, rk4v4, fp8, int8,
  nvfp4, k8v4, rk8v4, rk4v4-e8, rk2v4-e8, rk4v2-e8 (all exit 0, `QSA Sparse GQA: PASS`).
  The prior indexer oracle (histories 2047–2053, 262144) still passes.
- **Real MTP long-context selection trace** (`NINFER_MTP_QSA_SELECT_TRACE=1`, added in
  `mtp_qsa_attention`): for every traced long prompt pass, `block_counts` equals the q4lite
  rule `min(512, (position+1)/4)` for every query — `T=4096 last_pos=4095 count=512`,
  `T=486 last_pos=4581 count=512`, `T=4027 last_pos=4026 count=512`, all mismatches 0.
  Together with the indexer top-512 oracle and the sparse-GQA attention oracle this covers
  long-context selection/attention semantics; it is not an end-to-end upstream logits dump.
- **Post-fix QSA vs dense decision data (same fixture/build)**:
  - C1 dense mean wall 4.21 s vs QSA 5.14 s (**+22%**); acceptance 46.4% vs 47.2%.
  - C4 eager dense mean 25.76 s vs QSA 26.71 s (**+3.7%**); C4 + graph dense mean 17.70 s
    vs QSA 17.70 s (**parity**).
  - C4 accepted/total: dense 631/1159 (54.4%), QSA 635/1147 (55.4%): only marginal quality
    gain, within the noise of this fixture. QSA free_after is ~60–130 MiB lower at C4
    (run-to-run); no governor entries.
  - Final hashes differ on C1 and two of four C4 lanes; this is verify-batching rounding, not
    an exactness oracle. The q4lite semantic oracle coverage above is the correctness gate.

**Recommendation:** keep QSA **OFF** by default. The semantic oracle now passes, but QSA shows
no meaningful acceptance-quality gain and is slower at C1 (+22%) and C4 eager (+3.7%), with
graph C4 only at parity and slightly less free memory. Treat it as an experimental opt-in
(`NINFER_MTP_QSA=1`) until a concrete workload benefits.

## Main blocker: the MTP cache is still a dense-only path

The MTP draft block has its own cache and dense attention. All of these paths need a QSA-aware
arm, not just a new state allocation:

| site | current code | needed for QSA |
|---|---|---|
| `mtp_prefill_chunk` `kv_bulk` | projects K/V with `mtp_kv_projection`, applies `rmsnorm` + `text_rope`, calls `ops::kv_cache_append` on `mtp_kv_.layer_view(0)` | project/normalize/rotate index q/k with `mtp_->indexer`, call `qsa_prepare` to write both caches and the raw index tail |
| `mtp_prefill_chunk` final chunk | `causal_softmax_attention_cached` over final dense query | `qsa_indexer` then `qsa_sparse_gqa` on the MTP own cache (or a controlled all-blocks path while staging) |
| `mtp_hc_tail` batch/single attention | dense `causal_softmax_attention` on `batch_mtp_kv_->batch_layer_view(0)` | same QSA prepare/index/sparse-GQA sequence using batch/QSA views |
| `mtp_forward_tail` batch/single attention | dense `causal_softmax_attention` on `batch_mtp_kv_->batch_layer_view(0)` | same QSA sequence for non-HC MTP |
| `mtp_forward_batch` / `mtp_forward_ar_step` / `mtp_forward_decode_batch` | all route through the two tail functions above | one gated QSA branch in those tails; do not duplicate in each caller |

Also verify `qsa_kv_storage_admitted(plan.kv_storage)` before attempting the switch. The QSA
storage table admits BF16 plus the quantized int8/fp8/nvfp4/rk variants (rk4v4 is the tuned
recipe's family), so MTP's existing storage may already be usable; still check the runtime
predicate and the hardware-qualified arm rather than assuming it.

### Index norm gamma convention — option A implemented (unit/CPU checks; GPU gate pending)

`ops::QsaPrepareParameters` documents and its kernel hardcodes `gain = 1 + FP32(weight)` for all
four norms (`norm_rope.cuh` `norm_rotate`). The Qwen4 MTP sidecar sets
`MtpWeights::norm_unit_offset = false` (raw checkpoint gammas; the main MTP tails apply them
directly with unit-norm=false). The text QSA prepare path therefore cannot be fed the MTP
indexer norms unchanged without either:

* adding a unit-offset=false option to `QsaPrepareParameters`/the prepare kernel (touches the
  QSA kernel family and needs its own GPU exactness gate), or
* materialising folded `1 + raw` BF16 indexer norm copies for the MTP layer at load/startup.

**Decision: option A.** `QsaPrepareParameters::norm_unit_offset` defaults to `true` (existing
callers unchanged). `PrepareArguments` carries the same bit through both the paged and streamed
prepare launchers; `qsa_norm_gain()` (`norm_gain.h`) selects `1 + weight` or raw `weight` and is
used by `norm_rotate`, `prepare_head`, and `vector_head`. The CPU norm checks pass for both
conventions. `TextContext::mtp_qsa_prepare_parameters()` builds the MTP parameter set from
`mtp_->query_norm/key_norm/indexer norms` with `mtp_->norm_unit_offset` (false on Qwen4), ready
for the MTP `qsa_prepare` call sites. No folded weight copies were added.

`tests/ops/softmax_attention/qsa/test_prepare.cpp` now has a `norm_convention` arm that runs
the QSA prepare Op with both conventions against the updated oracle (oracle uses raw weight
when false). This op test target has a pre-existing `ninfer_layer_gpu_report` link gap unless a
temporary test-local no-op definition is supplied.

GPU result (task-100): with a temporary test-local `ninfer_layer_gpu_report` no-op (not
committed, reverted after the run), `ninfer_qsa_prepare_test.exe` completed the full suite,
including both `norm_convention unit=1` and `unit=0` arms, with `QSA Prepare: PASS` exit 0.
This clears option A for the kernel side. The MTP prepare call site still has to pass
`mtp_qsa_prepare_parameters()` (raw convention) into `qsa_prepare`.

## Slot mapping and persistence

- `startup.cpp` sets `mtp_qsa.state_slots = loop_kv_rows` (max concurrency times loop passes).
  The natural MTP lane key is the per-lane **backend table row**
  `mtp_kv_table_rows[row]` in `decode_mtp_batch`, which is also what the MTP batch view uses.
  `ProgramImpl::mtp_qsa_lanes[slot]` uses that same index; do not use `state_source_slots`,
  which belongs to the text StateImage space.
- First prototype should restrict to the non-loop / no preemption / no state-image fork path,
  or implement MTP QSA tail migration beside the existing text `qsa_tail` sidecars. Text QSA
  tail checkpoint/export code (`program_impl`, `checkpoint_state_export`, `checkpoint_import`)
  is keyed to `decoder->text_kv` only. A lane slot whose tail is not carried across a move must
  be invalidated/rebuilt, not left with stale bytes.
- On a fresh prefill, hydrating the Host cursor with `reset_to(sequence.mtp_kv_valid)` is not
  enough: the device raw tail/first-RoPE must have been populated by the QSA prefill prepare.
  On resume/replay, either copy the saved slot tail or rebuild from the accepted prefix before
  setting cursor visibility.

## Proposal/accept lifecycle (critical detail)

`decode_mtp_batch` runs `VerifyAccept` (captured, maybe graph) and then eager `Draft` bodies
separately. The host cannot see accepted counts while the verify phase is running.

1. **Expose egress after VerifyAccept (implemented; GPU-validated in the captured graph).**
   `mtp_decode_batch_body` now copies egress before returning from the VerifyAccept branch
   (the Round graph already copied it) so after the existing `device.synchronize()` the host
   can have `licensed_counts`, `accepted_drafts`, and next extents. The Host-side use of those
   counts in decode_mtp_batch is not wired yet.
2. **Alignment writes exactly the accepted prefix.** After target accept, the draft alignment
   call passes `licensed_counts` as its valid-column vector, so it writes accepted rows only.
   Update each lane cursor by that accepted count (from old frontier to new accepted frontier)
   and mark the Host state as the accepted prefix.
3. **Snapshot after alignment, before the AR chain.** The AR loop writes the next round's
   proposed tokens into the MTP own cache; these rows must not stay visible if the next target
   rejects them. In the eager Draft body, after `mtp_forward_decode_batch(alignment_ids, ...)`
   and before the autoregressive loop, snapshot each lane's device tail
   (`copy_qsa_tail_slot_to(slot, saved_bytes, stream)`) and take a `QsaOwnKvLaneState`
   snapshot. This must remain outside any CUDA graph; the Draft phase is eager by construction.
4. **Restore after Draft.** The AR writes are speculative. After the Draft phase and the
   existing device wait, copy the saved tail back with `copy_qsa_tail_slot_from` and return the
   Host cursor to the accepted frontier (e.g. `reset_to(old_visible + licensed_count)`).
   Merely reducing a count is not sufficient: the QSA tail may contain a group completed from
   rejected AR tokens. This is exactly the invariant tested by
   `tools/qsa_reference/qsa_own_kv_reference.py` (`LaneSnapshot`/`QsaOwnKvLaneState`).
5. If the Draft call is skipped (diagnostic `NINFER_MTP_SKIP_DRAFT`) or the round is aborted,
   do not leave a snapshot claiming a newer window; invalidate/rollback on the exception path.

The counts above are the proposed first-correct hook order. Before coding the AR step count,
instrument how many rows each `mtp_forward_decode_batch` call actually publishes
(`ar_valid_columns` can be partially valid) or, for the first correctness arm, restore the
saved tail and use `reset_to(accepted)` rather than a guessed `commit_window` window size.

## QSA attention dataflow to add inside MTP

1. In the chosen MTP forward tails, allocate index-query/index-key projections from the same
   post-input-norm draft activation used by the main Q/K projection (`ah` / `block_input`),
   using `mtp_->indexer->query/key` and `query_norm/key_norm` with MTP's raw/gamma convention.
2. Apply the indexer RMSNorm and index-dim RoPE (128-wide heads, group size 4 from
   `qsa_geometry`), then `qsa_prepare` into the MTP own main+index cache and raw tail.
3. `qsa_indexer` over the MTP QSA batch view selects complete 4-token groups (budget 2048
   tokens = 512 groups) with unfinished-tail handling verified by the CPU reference and the
   existing `ninfer_qsa_indexer_test`.
4. `qsa_sparse_gqa` over the MTP main cache/selected blocks produces attention, then the
   existing sigmoid gate and output projection continue unchanged.
5. Keep a separate env (for example a successor to `NINFER_MTP_QSA`, default OFF) for the
   attention arm so state-only allocation can still be measured independently.

The prefill path must use the same QSA prepare/index/sparse sequence for all prompt tokens.
Switching only decode would silently drop the prompt from the sparse selection. The MTP
prefill `kv_bulk` and final-chunk cached attention are therefore both in scope.

Remaining planning hazards found while wiring metadata:

- `workspace_plan.mtp_round` / MTP prefill now price the QSA roots/indexer/sparse-GQA scratch
  through `mtp_qsa_scratch` when `NINFER_MTP_QSA` is set (see below); dense-only plans keep
  their old size.
- The QSA envelope needs a real `active_qsa_visible_tokens_` for prefill chunks; using the
  model capacity in every chunk can make the indexer score all 262k columns. The pass should
  set it from the chunk's last live position (host-known at the prefill call), while decode
  can keep the capacity envelope as the text QSA path does.
- `qsa_tail_extract` must run after the sparse GQA (and with the accepted prefix for verify),
  before the next pass reads the raw tail. The first prepare canary without tail_extract is
  useful only for checking projection/selection, not for chained correctness.

## Validation gates

1. **State-only canary (current gate):** `NINFER_MTP_QSA=1` allocates index/tail state; C1/C4
   exact hashes and free/WDDM unchanged except the ~75 MiB allocation already measured.
2. **Prepare canary:** with attention still dense, run prefill+decode and compare a sample of
   prepared index keys/tail slots and block counts at 2048/2052/262k boundaries against the CPU
   reference. No generated-token assertion yet.
3. **Dense-control arm:** a QSA path that selects all visible blocks should match the upstream
   q4lite dense semantics; check C1/C2/C4 exactness where mathematically equivalent, then
   24-id/PPL.
4. **Sparse arm:** compare selected block ids/counts and acceptance against an upstream/q4lite
   oracle first (current dense hashes are not the oracle because sparse selection changes draft
   semantics), then 24-id/PPL, C1/C2/C4 target-output stability and speed. Keep exactness and
   free/WDDM guards; do not enable by default until these pass.
5. State replay/checkpoint and graph capture must not be enabled with this path until MTP QSA
   tail persistence and capture-length invariance have their own tests.

This CPU pass does not claim any of gates 2–5. The code changes here are only state/indexer
parameter plumbing; dense attention and the QSA ops are untouched.
