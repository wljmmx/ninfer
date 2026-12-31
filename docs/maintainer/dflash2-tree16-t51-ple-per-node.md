# DFlash2 Tree-16 task-51: PLE per-node (ancestor n-gram/history + commit_path)

Date: 2026-12-31. Task `task-51` (wrap-up round 5). Baseline: ninfer HEAD `542d10ced` (clean tree).
Prior state: `docs/maintainer/dflash2-tree16-t41-wiring-status.md` §2 item 5 listed PLE per-node as
missing: a tree-aware n-gram lookup/history (ancestor path, not column order), a host hash-tail
advance that follows the accepted path, and a `commit_path` API for `PleTextStage` /
`PleLayerRuntime`; the tree accept branch deliberately threw when a PLE window was deferred.

This round lands the PLE half. Default OFF: the tree PLE path runs only inside a Tree-16 verify
round that the existing readiness gate (`NINFER_DF2_TREE16_CAL`, greedy, no grammar, width fit,
dense BF16 KV, GDN/PLE/QSA per-node supported by their owners) marks active. Chain decode,
prefill, merged prefill, chain verify and captured rounds are bitwise unchanged.

## 1. Semantics: one tree node = one PLE context

A tree verify rectangle's columns are nodes, not a token sequence. Column `u` has a parent
`parent[u] < u` for live nodes (`u > 0`), `-1` for the anchor (column 0) and `-1` for inert tail
columns `u >= live_nodes[b]` (`live_nodes` = the round's `valid_columns`, i.e. the row's live node
count T). Two PLE state reads used to follow column order and now follow the ancestor chain:

### 1.1 Tree-aware n-gram hash (host, `ple/tree.h`, `PlePrepareService` precomputed hashes)

For a live node `u` at depth `d` on its ancestor path (root depth 0 = column 0):

| depth of `u` | two-token hash tail |
|---|---|
| 0 (anchor) | `base_tails[b]` = the slot's persistent tail, or `{eos, eos}` for a fresh slot |
| 1 | `{base_tails[b][1], ids[parent]}` |
| >= 2 | `{ids[grandparent], ids[parent]}` |

`ple_tree16_hash_rows(ids, parents, live_nodes, base_tails, eos, controls, output)` computes the
16 global rows of every live column by calling `ple_hash` on that single token with the ancestor
tail (the `eos` masking rule of `ple_hash` still applies). Inert tail columns are written as
sixteen zero rows; their embedding is zeroed at seal and never read. Siblings never see each
other's token ids.

`PleInputRow::hashes` (new, optional) carries precomputed hash rows to
`PlePrepareService`: all rows of one `prepare()` call must supply it or none; the worker requests
the supplied rows directly instead of calling `ple_hash`, and `append()` refuses a
precomputed-hash window. Chain windows leave `hashes` empty and take the original
`ple_hash(ids, raw_tail)` path unchanged.

### 1.2 Tree-aware nine-column convolution (device, `df2_tree16_ple_conv_add_norm`)

For live node `u` at depth `d` the four-tap convolution reads

```
N[c, k] = history[c, k + 9, slots[b]]   for k < 0   (persistent nine-column pool, oldest first)
        = records[c, chain[k], b]       for 0 <= k <= d  (ancestor at depth k on this row's path)
v[c]    = sum_{tap=0..3} kernel[c, tap] * N[c, d - 9 + 3 * tap]      (taps 9, 6, 3, 0)
Y       = BF16_rn(residual + gated + SiLU(v));  normalized = Norm(Y, 1 + norm)
```

`chain[k]` is the column of the depth-k ancestor of `u` (root-first). The norm consumes the exact
BF16 `Y` words; `updated` may alias `residual`; `history`/`records` are read-only. A column that
is not live (or an invalid parent chain) writes exact BF16 `+0` to both outputs. No intermediate
node writes either persistent state: only the accepted path is committed (section 1.3).

The gate (`ple_gate`) and the projection/linear are already per column independent and are reused
unchanged; only the convolution source and the hash tail are tree-aware.

### 1.3 Accepted-path commit (`df2_tree16_ple_commit_path` + host tail)

After `df2_tree16_accept_greedy` produces device `path` (I32 `[columns, batch]`, `path[0] = 0`)
and `licensed_counts` (I32 `[batch]` = `a + 1`), `PleTextStage::commit_path`:

1. reads `path` and `counts` back to the Host once and validates each row's count against its
   live node count and each path column against the live window (eager round);
2. for every PLE layer calls `df2_tree16_ple_commit_path`: slot `j` (0 oldest .. 8 newest) of the
   destination history becomes `history[c, k + 9, slot]` for `k = counts - 9 + j < 0`, else
   `records[c, path[k], b]` for `k >= 0` (the existing device op; in-place alias safe, loads all
   nine values before writing);
3. advances each slot's two-token Host hash tail with `ple_tree16_commit_tail`: `{ids[path[count-2]],
   ids[path[count-1]]}` for `count >= 2`, `{previous_tail[1], ids[path[0]]}` for `count == 1`, and
   unchanged for `count == 0` - the same rule `advance_tail` uses for a chain verify prefix, with
   the tokens taken at the path columns rather than the prefix columns;
4. retires the window (`end()`).

Rejected nodes never enter the persistent history or tail. A chain-shaped tree
(`parent[u] = u - 1`, `live = columns`) makes every step coincide with the chain path
(`ple_hash` over the linear ids, `N[u - 9 + 3*tap]` from history/records), which is what the host
test pins.

## 2. API and changed files

| File | Change |
|---|---|
| `src/models/common/text_arch/ple/tree.h` (new) | Pure-Host helpers: `ple_tree16_chain`, `ple_tree16_conv_taps` / `ple_tree16_conv_source`, `ple_tree16_history_after`, `ple_tree16_hash_rows`, `ple_tree16_commit_tail`. No CUDA type named. |
| `src/models/common/ple.h` | `PleTreeWindow { parents, columns }`; trailing `const PleTreeWindow* tree = nullptr` on `PleStepWindow` (existing designated initializers stay valid); `Stage::commit_path(const Tensor& path, const Tensor& counts, CudaExecutionView)`. |
| `src/models/common/text_arch/ple/prepare.h/.cpp` | `PleInputRow::hashes` (optional, all-or-none per prepare); `Window::supplied_hashes` / `hashes`; tick requests supplied hashes directly; `append` refuses a hash-supplied window. Chain path unchanged. |
| `src/models/common/text_arch/execution/ple_layer.h/.cpp` | `PleLayerRuntime::apply_tree(...)` and `commit_path(path, counts, slots, execution)`; `PleTextStage::begin` accepts `window.tree` (validates `[batch*tokens]` parents, computes tree hash rows, uploads the parent array), `apply` dispatches to `apply_tree` when the open window is a tree, `commit_path(path, counts, execution)` commits every layer + advances Host tails + ends the window; `commit`/`advance_tail` refuse a tree window; `end()` clears tree state. |
| `src/models/common/text_arch/program/storage/ple_state.h/.cpp` | Additive `PleProgramState::commit_verify_path(path, counts, execution)`: calls `stage().commit_path(...)`, closes the deferred window, returns false when no deferred window was waiting. |
| `src/ops/dflash2/tree16_ple.h/.cu` (new) | `strata::kernels::df2_tree16_ple_conv_add_norm(...)`: tree-aware conv+norm kernel (one CTA per node/stream/row, correctness-first eager route). `src/ops/dflash2/sources.cmake` registers the TU. Existing `df2_tree16_ple_commit_path` is reused unchanged. |
| `tests/ops/ple/test_tree16_ple.cpp` (new), `tests/ops/ple/tests.cmake` | Host-only test `ninfer_tree16_ple_test` (see section 4). |
| `src/models/common/text_arch/execution/text.cpp`, `target_verification.cpp`, `draft.cpp`, `tree16_verify.h`, `tree16_state.h` | Owned by dflash-tree (task-53); this round they wired the interfaces below (not edited by task-51). |

## 3. Tree verify / accept wiring (merged by dflash-tree, task-53)

- `Tree16AttentionBinding` gains `const std::int32_t* parents_host`: host copy of each lane's
  `Tree16VerifyFrameView.parent` (`[batch][columns]`, row-major, `parent[u] < u`, `-1` at the
  anchor and tail). `draft.cpp` fills it from the per-lane frames (`tree_parents_host`).
- `text.cpp::target_verify_batch_impl` opens the verify PLE window with
  `.tree = &PleTreeWindow{parents_host span, width}` when the tree binding is active
  (`tree_ple = tree16_attention_ != nullptr && parents_host != nullptr && batch/columns match`);
  `valid_columns` is the row's live node count T as staged by `draft.cpp`. The window stays
  deferred (`ple_window.opened(width, true)`), so `run_layers` skips `commit`.
- `target_verification.cpp` tree accept branch replaces the old `throw` with
  `execution.ple->commit_verify_path(path, frame.licensed_counts, execution.device.execution_view())`
  (the zero-arg `commit_verify` prefix commit remains only for `tree_rows.empty()` chain verify).
- `draft.cpp` sets `facts.ple_tree_supported = true`; `tree16_verify_gate` takes
  `ple_tree_supported` (plus `gdn_tree_supported` / `indexed_tree_supported` from the other
  per-node owners) and only returns `PleUnsupported` when the model has PLE and the PLE tree path
  is not claimed.
- `PleProgramState` still owns the window bookkeeping (`window_opened(..., deferred=true)` /
  `window_closed()`); `commit_verify_path` is the deferred-window closer for tree accept.

## 4. Host reference / tests / compile checks

`tests/ops/ple/test_tree16_ple.cpp` (host-only, registered as `ninfer_tree16_ple_test`):

- chain tree hash rows == `ple_hash(ids[row], base_tail, eos, controls)` word for word (2 rows);
- branching tree: each node's hash equals `ple_hash` with its ancestor tail; a sibling branch's
  column-order tail produces a different row set (sibling isolation);
- inert tail columns hash to zero rows;
- chain tree convolution sources equal the existing window rule for every column and every
  `N[d-9 .. d]`; the nine-column snapshot equals `tree16_ple_history_sources` for the chain path;
  out-of-range N indices are refused;
- branch tree taps at depths 4 and 5 read their own branch's depth-1/depth-2 ancestor column, never
  the sibling branch's; non-live columns have no sources;
- single-path vs chain: on a chain tree every node's convolution is bit-identical to the chain
  formula; on a branching tree every node equals the chain formula evaluated over
  `[persistent history, records along that node's ancestor path]` (bitwise `memcmp`);
- accepted-path hash tail: chain path equals `advance_tail` (counts 1/2/3/4/0); branch path uses
  path columns; out-of-window path column throws;
- invalid trees (parent >= node, non-root `-1`, anchor with parent, self-parent, live count past
  the window, null chain output) are refused.

Validation actually run this round (no GPU, no commit, no deployment):

- `g++ 16.2.0 -std=c++23 -O2 -Wall -Wextra -I src -I include -I third_party -I <CUDA include>`
  compiling `tests/ops/ple/test_tree16_ple.cpp` + `src/models/common/text_arch/ple/hash.cpp`:
  test passes (`test_tree16_ple: all checks passed`).
- `build-win` (vcvars64 + CMake): `ninfer_tree16_ple_test` built and
  `ctest --test-dir build-win -R ninfer_tree16_ple_test` -> Passed. `ninfer_ple` objects
  (`ple_layer.cpp`, `prepare.cpp`, `hash.cpp`), `ple_state.cpp`, and the new
  `tree16_ple.cu.obj` compile; `ninfer_model_runtime` (includes the merged `text.cpp`,
  `target_verification.cpp`, `draft.cpp`) builds and links.

## 5. Limits / remaining work

- No GPU run in this round. Suggested GPU gate (lead): a PLE pack (Qwen4Exp) with
  `NINFER_DF2_TREE16_CAL=1` should show, on a single-path tree, the same accepted 24-id sequence
  and PPL as the chain verify path; a branching tree must not change the chain baseline when the
  tree gate is off. Verify PLE history/tail after an accepted tree round by continuing the same
  request (the nine-column conv and n-gram hash must carry over) and by comparing a tree round's
  accepted path output with the same tokens replayed one by one through chain decode.
- Tree accept is eager-only: `commit_path` reads `path`/`counts` back to the Host for the hash
  tail, so a captured tree round must stay on the chain verifier (task-53 keeps that rule).
- `df2_tree16_ple_conv_add_norm` is a correctness-first per-(node, stream, row) route for the eager
  tree verify width `<= 16`, `batch <= 8`; it is not a performance-tuned kernel.
- `PlePrepareService::append` is unavailable for precomputed-hash (tree) windows; tree windows are
  always sealed whole.
- `ple_tree_supported` is declared by the gate owner (task-53); the PLE tree path is only entered
  when the full readiness gate (including GDN/QSA per-node support and the VRAM headroom budget)
  says active. Without that gate the chain path is untouched.
