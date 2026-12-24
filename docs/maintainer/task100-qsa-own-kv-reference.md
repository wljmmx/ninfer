# task-100 P1 — QSA own-KV draft attention: CPU selection reference

Status: **CPU-only reference prototype; not wired into MTP and not built/GPU-tested.**
This is the first P1 preparation from the task-100 backlog. The production MTP loader still
declares the draft mixer dense (`src/models/common/text_arch/load/mtp.cpp:77-78`); the MTP
forward path still uses `batch_mtp_kv` + generic `causal_softmax_attention`.

## Reference scope

`tools/qsa_reference/qsa_own_kv_reference.py` is a standalone, stdlib-only reference for the
selection layer where QSA differs from dense attention. Its constants come from the current
q4native artifact metadata (`indexer_compress_ratio=4`, `indexer_budget=2048`), and the q4lite
Qwen4 contract:

- complete groups are 4 tokens; group scores are supplied after the indexer score producer;
- the highest `2048 / 4 = 512` complete groups survive (plus no partial budget);
- the unfinished tail group's raw tokens are always appended;
- visible width is `min(n_kv, 2048 + n_kv % 4)` (q4lite `steps_kernel`);
- a speculative window accepts only an initial prefix; rejected rows are removed before the
  next selection, so a previously unfinished group can become complete later.

`prepared_indexer_group_scores(q_heads, group_keys)` covers the last score stage: four query
indexer heads sharing one key per group, `sum_h relu(dot(q_h, k_group))`. It is checked on a
hand-computed vector. The helper expects the q/k values after QSA prepare (normalization/RoPE);
it does not reproduce projection, 4-token pooling, RMSNorm gamma or RoPE yet.

Run the self-test:

```
python tools/qsa_reference/qsa_own_kv_reference.py
```

Result: `qsa own-KV reference: width, boundary, tail, topk, score-stage, lane-snapshot and rollback checks passed`.
The checks include every `n_kv` from 0 through 2051 selecting all tokens (dense equivalence),
the exact 2052 boundary dropping the lowest complete group, the 2054 case keeping an unfinished
tail while dropping a complete group, top-512 selection at 262144/262147, and a two-step
speculative window rollback crossing the group boundary. The score-stage helper has its own
hand-computed four-head ReLU-sum vector test.

### CUDA selection-test attempt (this pass)

Building the existing `ninfer_qsa_indexer_test` first hit a pre-existing test-link issue:
`ninfer_core.lib(decode_graph.cpp.obj)` references `ninfer_layer_gpu_report`, defined only in
the model runtime's `text.cpp`, while the QSA op test links only `ninfer_ops` (+ core). After a
temporary local no-op definition in the test translation unit (not committed; source reverted
after the run), the test built and ran under the bench mutex:

```
QSA Indexer: PASS
```

The existing test validates exact mathematical Top512 selection over histories including
2047–2053 and 262144 (plus batched/graph/layout cases); that supplies the baseline CUDA
selection verification for this stage. A future MTP-specific test should additionally assert
the width/tail formulas and accepted-prefix mask from this Python reference.

## Per-lane own-QSA state: reference implementation and production design

The Python reference now includes `LaneSnapshot` and `QsaOwnKvLaneState`. It stores completed
group payloads and the raw unfinished tail, snapshots `(complete_groups, raw_tail)`, and commits
a speculative window by **rolling back to the snapshot and re-appending only the accepted
prefix**. Its self-test crosses the group boundary: a 2046-token lane with a two-token raw tail
plus four speculative values accepting two becomes exactly the state a fresh append of the
accepted prefix produces (2048 visible, group 511 completed). A second 2-of-4 window leaves the
right two-token tail at 2050, with the group completed only from accepted values. This detects
the classic bug of merely changing a length counter after a group was formed from rejected
tokens.

Production design (not implemented yet):

1. **Separate MTP QSA state.** Do not borrow the text cache's QSA planes: `PagedKVCache`
   currently documents QSA as absent on the MTP cache, and the text cache's state-slot space is
   owned by linear-attention state images. Add an optional MTP QSA cache spec
   (`indexed_layers=1`) to the decoder-state planner and pass it through the existing
   `plan_cache` machinery for the MTP `PagedKVCache`. Index planes use the MTP cache's page space
   and its existing per-lane block tables, so there is still one logical page table per lane.
2. **Per-lane tail slots.** Allocate the existing `QsaStateSlot` shape (raw keys `[128,3]` +
   first-RoPE coordinates `[3]`) for each active MTP lane/state slot; choose and document a
   dedicated lane slot space (the text state-image slot count is not automatically valid for
   MTP). The uncompressed tail and complete-group cache are separate from the existing MTP
   BF16/SQ KV pages.
3. **Snapshot at proposal start.** Save the visible MTP position and the per-lane raw index
   tail/first-RoPE. On target acceptance, restore the snapshot and run the indexer prepare for
   the accepted token prefix; do not assume a counter decrement restores a partially completed
   group. Complete blocks written speculatively past the accepted length are ignored and must be
   overwritten (or invalidated) before a subsequent query; the CPU reference's fresh-append
   equality is the test oracle.
4. **Wiring.** Feed the QSA-prepared MTP hidden state through the existing target-QSA indexer /
   sparse-GQA ops using the MTP own state, without touching the text cache's QSA stream or its
   host-tier authority in the first prototype. Keep this env-gated and default OFF.
5. **Persistence/capture:** MTP QSA tail state must either be included in state-image/checkpoint
   pack/unpack or the prototype must explicitly invalidate/rebuild it on restore. Do not enable
   checkpoints with an uncaptured tail. Graph capture likewise needs to prove the MTP QSA state
   length is device-visible before enabling it.

## What is intentionally not claimed

- Selection starts at **precomputed complete-group scores**; the score-stage helper starts at
  prepared q/k. Neither reproduces the full indexer producer (projection, 4-token mean, RMSNorm
  gamma, RoPE), cache layout, quantization, or GQA attention/gate output. Those need a separate
  numeric oracle before any GPU kernel comparison.
- Equal-score tie order in the Python sort (lower group id first) is a deterministic reference
  convention, not a claim about CUDA radix top-k ties. Kernel test vectors should use unique
  scores or fixed explicit ties measured against the target indexer.
- The Python lane-snapshot state models group payloads and the raw tail only; it does not model
  the production KV bytes, indexer prepare, slot mapping, or checkpoint/capture. The C++ state
  above is still design-only.
- No speedup is claimed. This only fixes the selection/width/rollback contract to test the
  future implementation against.

## Next implementation gates

1. **Complete score producer reference:** the four-head ReLU stage is tested; add the remaining
   projection, 4-token mean, RMSNorm gamma and RoPE reference/golden vectors and compare against
   target-QSA data layout.
2. **Per-lane own-QSA state:** implement the C++ allocation/design above for the MTP layer only, with explicit
   snapshot/restore of raw tails and accepted-prefix commit. Reuse `src/ops/softmax_attention/qsa`
   primitives/kernels rather than adding q4lite's engine.
3. **CUDA selection test:** compare selected group IDs, tail IDs, mask and width against this
   reference for synthetic unique-score vectors at small/2048/2052/262k sizes.
4. **Dense integration first, if layout permits:** dedicated QSA decode attention over the MTP
   own KV without sparse indexer selection; check exactness vs current dense arm, 24-id/PPL,
   then C1/C2/C4 speed. Only after that enable sparse selection and validate against an
   upstream/q4lite oracle + acceptance at long context (not merely against the current dense
   hash, since sparse selection is a semantic change).

The Python prototype made no MTP source/default/R changes; the C++ planner/bookkeeping below is
now added, but startup/attention wiring, defaults and R: remain unchanged.

## C++ planner and per-lane bookkeeping implemented (CPU-only)

- `DecoderStateSpec` now has an optional `mtp_qsa` separate from the text `qsa` spec.
  `plan_decoder_state` passes it to the existing `plan_cache` path for the MTP
  `PagedKVCache`; text and MTP qsa specs have independent `indexed_layers`, index planes,
  tail slots and `state_slots`. `mtp_qsa` without enabled MTP is rejected.
- The first MTP QSA cache explicitly disables `qsa_streamed_enabled` (`allow_streamed_qsa =
  false` at the MTP plan_cache call), so it gets device-paged index planes even at
  QSA-stream-default contexts. Text-cache streaming is unchanged.
- New `src/models/common/text_arch/state/qsa_own_kv_state.h` implements
  `QsaOwnKvLaneSnapshot` and `QsaOwnKvLaneState`: `append_rows()` (prefix/proposal
  visibility), `commit_window(snapshot, window_rows, accepted)` (accepted-prefix rollback
  contract), complete-group/tail counts from visible tokens, and `invalidate()`. Epochs
  allow only the single `append_rows()` immediately after a snapshot to commit; a stale
  snapshot or a snapshot from before `invalidate()` is rejected. Blocks beyond the accepted
  length are not visible and must be overwritten by the next prepare; no per-block validity
  flag is kept in this first bookkeeping layer.
- CPU test `tests/models/qwen4_35b/test_mtp_qsa_state.cpp`
  (`ninfer_qwen4_35b_mtp_qsa_state_test`) passes: separate text/MTP QSA plan and page
  geometry, `mtp_qsa` without MTP rejection, page-major (non-streamed) MTP index plane at
  131072 context, and lane snapshot/rollback/invalidate cases including zero-accepted
  rollback, boundary completion (2046+4 accept 2 => 2048 complete groups, zero tail),
  stale snapshot rejection and invalidate epoch guard.

Still **not** GPU-gate-ready: `startup.cpp` does not yet fill `mtp_qsa` behind an env gate,
the device tail snapshot/restore and MTP attention wiring are not implemented, and no GPU
allocation/integration test has run. The next work is the startup gate + per-lane state
instance owned by the MTP draft path, then the QSA prepare/indexer/sparse-GQA wiring.

## Startup gate, per-lane cursors and GPU tail-copy test (task-100 next GPU slot)

- `startup.cpp` now has an explicit **default-OFF** gate: `NINFER_MTP_QSA=1` (nonzero) with
  MTP enabled and QSA geometry allocates `DecoderStateSpec::mtp_qsa` for the single draft
  layer. Geometry is taken from `qsa_geometry(config)`, the index plane uses
  `loop_kv_mtp_pages`, and `state_slots = loop_kv_rows` (one per MTP lane/table row). The
  startup log is `[mtp-qsa] experimental own-QSA state: one indexed layer, N index pages,
  S lane tail slot(s) (device paginated)`.
- `ProgramImpl` owns `std::vector<QsaOwnKvLaneState> mtp_qsa_lanes`, constructed with one
  cursor per MTP QSA state slot when that experimental cache is present (log:
  `[mtp-qsa] allocated S per-lane visibility cursor(s)`). Cursors are not yet advanced by
  `decode_mtp_batch`; that wiring is the next step.
- New GPU test `tests/models/qwen4_35b/test_mtp_qsa_gpu.cpp`
  (`ninfer_qwen4_35b_mtp_qsa_gpu_test`) allocates the MTP `PagedKVCache` from the
  `mtp_qsa` plan, then round-trips the per-lane raw-tail bytes (`qsa_tail_slot_bytes`,
  `copy_qsa_tail_slot_from/to`): both slots, independent slots, a saved-slot overwrite then
  restore, and out-of-range slot rejection. Result: **MTP QSA GPU: PASS** (requires CUDA;
  returns 77 without a device).
- GPU startup smoke under the tuned q4native mode-2 eager recipe with `NINFER_MTP_QSA=1`:
  C1 **6.42 s**, free_after 1982.3 MiB, exact `f3b6713c`, 256 tok, 158/290, governor 0;
  C4 **19.63 s**, free_after 1313.4 MiB, all four golden hashes and 256/256/165/147 tokens,
  same acceptance multiset, governor 0. Logs show 4 lane tail slots, 4 per-lane visibility
  cursors and the final 18729-page index allocation. Relative to the previous tuned C4
  measurement (free_after 1388.6 MiB) the extra allocation costs about 75 MiB. Output is
  unchanged because **attention does not read this state yet**.

Still not done: driving the per-lane cursors and device tail snapshot at MTP proposal/accept,
preparing MTP index q/k into the new cache, using `qsa_indexer` / `qsa_sparse_gqa` in the
draft forward, and dense-integration exactness/24-id/PPL/speed gates. The gate is
allocation-only and must stay default OFF until that wiring passes.

The concrete call-site map, slot mapping, proposal/accept snapshot order and blocking decisions
are in `docs/maintainer/task100-qsa-own-kv-wiring-design.md` (CPU design; not GPU-gate-ready).
