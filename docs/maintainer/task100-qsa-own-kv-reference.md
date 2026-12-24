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

Result: `qsa own-KV reference: width, boundary, tail, topk, score-stage and rollback checks passed`.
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

## What is intentionally not claimed

- Selection starts at **precomputed complete-group scores**; the score-stage helper starts at
  prepared q/k. Neither reproduces the full indexer producer (projection, 4-token mean, RMSNorm
  gamma, RoPE), cache layout, quantization, or GQA attention/gate output. Those need a separate
  numeric oracle before any GPU kernel comparison.
- Equal-score tie order in the Python sort (lower group id first) is a deterministic reference
  convention, not a claim about CUDA radix top-k ties. Kernel test vectors should use unique
  scores or fixed explicit ties measured against the target indexer.
- The cursor only models visible length. A real MTP QSA state must snapshot and restore both
  KV and the indexer's raw-key/compressed-key tail; accepted tokens can share slots with rejected
  speculative tokens, so count replacement alone is insufficient.
- No speedup is claimed. This only fixes the selection/width/rollback contract to test the
  future implementation against.

## Next implementation gates

1. **Score producer reference:** add a small CPU reference (or golden vectors) for the MTP
   indexer's norm/RoPE/pooling/ReLU score formula and compare against target-QSA data layout;
   at `n_kv <= 2048` the selected set must be every visible token.
2. **Per-lane own-QSA state:** allocate KV + indexer state for the MTP layer only, with explicit
   snapshot/restore of raw tails and accepted-prefix commit. Reuse `src/ops/softmax_attention/qsa`
   primitives/kernels rather than adding q4lite's engine.
3. **CUDA selection test:** compare selected group IDs, tail IDs, mask and width against this
   reference for synthetic unique-score vectors at small/2048/2052/262k sizes.
4. **Dense integration first, if layout permits:** dedicated QSA decode attention over the MTP
   own KV without sparse indexer selection; check exactness vs current dense arm, 24-id/PPL,
   then C1/C2/C4 speed. Only after that enable sparse selection and validate against an
   upstream/q4lite oracle + acceptance at long context (not merely against the current dense
   hash, since sparse selection is a semantic change).

No MTP source, default, release or R: changes were made by this prototype.
