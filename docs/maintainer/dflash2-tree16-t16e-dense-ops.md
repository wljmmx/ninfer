# DFlash2 Tree-16 T16-D/E: dense masked attention, tree accept, and path commits (wrap-up round)

Date: 2026-12-31. Task `task-19` rev 3 (T16-D..F wiring round). Baseline: ninfer HEAD `224ccabdd`
(previous round delivered `tree16_state.h`, `df2_tree16_accept_greedy`, per-node `parent` in the
verify frame and the 16-column budget). Earlier docs: `dflash2-tree16-t16c-verify-frame.md`,
`dflash2-tree16-t16d-state-budget.md`.

## Summary

This round lands the **dense tree-verification building blocks** and the **accept-side plumbing**.
The verifier is still **not switched on end to end** and the default stays **OFF**
(`NINFER_DF2_TREE16_CAL`): chain/T1/T2 are bitwise unchanged, `draft.cpp` is untouched, and
`TargetVerifyFrameView::tree_rows` stays empty on every current call path (a chain-verified
rectangle must never be accepted with the tree walk). The explicit remaining gaps are listed in
section 5.

## 1. What landed

### 1.1 Policy gate: dense-only, BF16 dense KV only (`execution/tree16_verify.h`)

`Tree16VerifyGate` gains two explicit chain fallbacks:

- `IndexedAttention` — the tree verifier has no tree-aware QSA/indexed prepare or sparse GQA, so a
  model/layer set with indexed attention stays on the chain verifier (dense-only path). This is the
  permitted QSA fallback for the wrap-up round; the 35B q4_lite pack (30 GDN + 10 QSA) therefore
  remains chain-only for now.
- `KvStorageUnsupported` — the masked dense verifier is written for the BF16 paged-KV profile
  (K BF16, V FP16) only; every other dense KV storage stays on the chain verifier.

`tree16_verify_gate(env_on, all_rows_greedy, any_grammar_masked, plan_fits,
indexed_attention_present = false, dense_kv_bf16_supported = true)` keeps the original four-argument
call sites valid. Order: env -> greedy -> grammar -> width -> indexed -> KV storage -> Ready
(`tree16_verify.h:140-153`). Host gate tests extended in `test_tree16_verify_frame.cpp`.

### 1.2 Dense device ops (`src/ops/dflash2/dflash2_tree16.cu`, declarations `dflash2.hpp:189-236`)

All ops are VRAM-only and batch-major in the verify rectangle's column layout (`u + columns * b`
for `[columns, batch]` tensors; `d + D * (head + Hheads * (u + columns * b))` for
`[D, heads, columns, batch]`).

- **`df2_tree16_attention_masked_bf16`** (kernel `:724`, wrapper `:1051`): reference masked dense
  tree attention over the BF16 paged cache. `q` is BF16 `[D, Hq, columns, batch]`, `k_scratch` /
  `v_scratch` are `[D, Hkv, columns, batch]` (BF16 / FP16), `cache_positions` and `visible` are
  `[columns, batch]`, `valid_nodes` is `[batch]` (T), `k_pages`/`v_pages` are the cache planes
  `[D, 64, Hkv, physical_pages]`, `block_tables` is the batch view `[logical_pages, table_rows]`
  (row = `kv_table_rows[b]`, null = row 0). Query column u attends persistent positions `[0,
  cache_positions[0, b])` plus scratch columns c whose bit is set in `visible[u, b]` (strict
  ancestors | self); absent pages (negative table entries) are masked out; tail columns (u >= T or
  visible == 0) write exact BF16 zero. One block per (column, row, query head), 256 threads
  (8 warps, one key per warp per tile); online softmax in FP32; V read as FP16. Requires
  `D % 32 == 0`, `D/32 <= 16`. **O(base) per query** — a correctness-first reference route, not the
  tiled production attention; expect it to be slow at long contexts.
- **`df2_tree16_stage_kv_bf16`** (`:664`, `:1010`): copies the verify columns' K (BF16) and converts
  V to the cache profile's `FP16_RNE(BF16)` into the layer's column-addressed VRAM scratch. No
  persistent cache byte is read or written.
- **`df2_tree16_commit_kv_bf16`** (`:680`, `:1028`): accepted-path KV commit into the BF16 paged
  cache. For each row and accepted step k in `[0, counts[b])`, copies column `path[b, k]` from
  scratch into the persistent cache at position `base_positions[b] + k` (contiguous, page = pos >> 6,
  entry = pos & 63; absent pages skipped). `base_positions` is device I32 `[batch]` (row-contiguous;
  gather column 0 of the `[columns, batch]` frame first).
- **`df2_tree16_gather_hidden_bf16`** (`:600`, `:974`): accepted-path continuation hidden:
  `out[d, b] = hidden[d, path[b, accepted[b]], b]` (`hidden` `[rows, columns, batch]`, `out`
  `[rows, batch]`, `path` `[columns, batch]`, `accepted` `[batch]`). The chain verifier uses
  `speculative_select_accepted_hidden` with selector `a` (the bonus column index); under a tree the
  bonus column is `path[a]`, not rectangle column `a`.
- **`df2_tree16_ple_commit_path`** (`:627`, `:992`): PLE nine-column history commit along the
  accepted path. `history`/`history_out` are the same BF16 pool view `[channels, 9, slots]` (may
  alias; all nine values are loaded before any write), `records` is the verify window's BF16
  `[channels, columns, batch]`, `path` is `[columns, batch]`, `counts` is `[batch]` = licensed_count
  (a + 1), `slots` is `[batch]`. Mirrors `ops::ple_state_extract`, selecting records at the path
  columns instead of a prefix.

### 1.3 Host references (`execution/tree16_state.h:349-420`)

- `tree16_selected_hidden_column(accept)` -> `path[accepted]` (or -1).
- `Tree16DenseKeyPlan` / `tree16_dense_key_plan(frame, query)`: persistent key count
  (`cache_positions[0]`), scratch mask `visible[u] & [0,T)`, inert tail.
- `Tree16PleHistorySource` / `tree16_ple_history_sources(path, licensed_count, columns, out[9])`:
  per history slot, either the pre-verify history slot `k + 9` or the record at tree column
  `path[k]` (k = licensed_count - 9 + j).

Host tests in `test_tree16_state.cpp` now also pin: dense key plans (base, band, self key, sibling
exclusion, tail inert), the accepted-hidden selector (`path[a]` vs column a, root mismatch -> 0,
invalid -> -1) and PLE history source mapping (count 3 keeps six before-history columns, counts 9/10
use path[0..8]/path[1..9], invalid inputs).

### 1.4 Accept-side wiring (`program/execution_context.h`, `program/speculative/target_verification.cpp`)

- `TargetVerifyFrameView` gains `std::span<const Tree16AcceptRow> tree_rows` (`execution_context.h:205`;
  `Tree16AcceptRow { ids, parent }` device I32 `[width]` per row). Empty = chain rectangle.
- `target_accept` (`target_verification.cpp:58-116`): when `tree_rows` is non-empty (and only then)
  it calls `strata::kernels::df2_tree16_accept_greedy` per row with `active_T = columns = width`
  (tail parent -1 makes the walk stop at the live nodes without a device readback), writes
  `accepted_drafts`, `licensed_counts`, `licensed_tokens`, then gathers the continuation hidden
  with `df2_tree16_gather_hidden_bf16`, then scatters as before. The chain sparse/greedy branches
  and their `speculative_select_accepted_hidden` are unchanged.
- PLE under a tree accept: `commit_verify(licensed_counts)` is prefix-shaped and would corrupt the
  nine-column history, so the tree branch throws a `logic_error` when a PLE window is deferred. The
  raw path-commit op exists (section 1.2) but the `PleTextStage` path-commit API is not wired yet.
- **Dormant on purpose**: `draft.cpp` does not populate `tree_rows`, because `target_verify_forward`
  still runs the chain verifier. Setting `tree_rows` before the tree attention/GDN/PLE forward
  exists would pair a chain-verified rectangle with a tree accept and corrupt the output.

## 2. Why the verifier is not enabled yet (remaining gaps)

1. **Attention wiring (`execution/text.cpp::attn_mix`)**: the dense verify arm still calls
   `ops::causal_softmax_attention` (position-causal, appends at `positions[j,b]`). To use the new
   masked route the verify pass must, under a tree binding:
   - stage K/V per layer into the tree KV scratch (`df2_tree16_stage_kv_bf16`, per-layer offset from
     `plan_tree16_state`), skip the chain op's persistent append for verify columns, and call
     `df2_tree16_attention_masked_bf16` with the frame's `cache_positions`/`visible`/`valid_nodes`
     and the layer's paged BF16 cache view;
   - after accept, commit the accepted columns with `df2_tree16_commit_kv_bf16` using the device
     `path`/`licensed_count` arrays and per-row base positions.
   This needs a tree-frame binding in `TextContext` (new `active_tree_*` pointers set from
   `target_verify_batch_impl`) and a scratch allocation carrying `tree16_state` bytes in the
   workspace/TierBudgetPlan. Neither exists yet.
2. **GDN per-node (`text.cpp::gdn_mix`)**: the verify branch still runs the chain recurrence
   (`gated_delta_net_replay_record` / `gated_delta_net_batch`) and the chain conv/projection forms.
   The per-node DFS contract exists (`tree16_build_dfs_schedule` + 4 state copies in the budget),
   but no kernel drives working/saved conv+recurrent state per schedule step; the accepted path
   fold commit is also unwired. This is the main blocker for every current pack (all have GDN).
3. **PLE per-node**: `PleStepWindow` / `ngram_embedding_lookup` derive history from column order,
   not ancestor paths; a tree-aware lookup (ids in path order / per-node histories) and the host
   n-gram tail advance along `path` are missing. The history commit op is ready.
4. **Program/forward**: `TargetVerifyFrameView` has no tree fields for `target_verify_forward`
   (ids/cache positions/rope/visible/valid_columns for the tree frame are still the chain
   rectangle); `program/round_buffers` / `decode.cpp` / `graphs.cpp` host staging is chain-shaped.
   `draft.cpp` must build per-row `Tree16AcceptRow` (from `PackDrafter::tree16_verify_frame(lane)`
   and the row's lane) only when the forward actually runs the tree verifier.
5. **Scratch allocation**: `tree16_state.h` computes the exact bytes (C8 x 16 columns = 70.66 MiB;
   KV/GDN/PLE split) and the gate/tier request, but nothing allocates that scratch from the
   workspace/TierBudgetPlan yet. Until then the new ops have no caller-provided buffers.
6. **QSA tree-aware**: deliberately not attempted in this round (`IndexedAttention` gate keeps
   indexed layers on chain). Dense-only scope.

## 3. Three-tier invariants (kept by construction)

- The new ops touch only caller-supplied VRAM scratch, the BF16 paged KV cache (commit only, after
  accept) and the PLE history pool (commit only, after accept). No host RAM or SSD allocation, no
  spill, no QSA host-tier backing.
- `df2_tree16_stage_kv_bf16` writes scratch only; `df2_tree16_commit_kv_bf16` is the only op that
  writes persistent KV and it writes only the accepted path columns at contiguous positions
  `base..base+a`. Rejected nodes leave no trace.
- `df2_tree16_ple_commit_path` writes only the row's nine-column history, from before-history and
  accepted path records.
- The VRAM budget is unchanged from the previous round: C1 9,262,080 B / C4 37,048,320 B / C8
  74,096,640 B (70.66 MiB) for 16 columns, granted as fixed workspace from the headroom above the
  [1200, 1300] MiB band, never by lowering the band (see `dflash2-tree16-t16d-state-budget.md`).
- Default OFF: with `NINFER_DF2_TREE16_CAL` unset, `draft.cpp` behaves as before and the new ops
  have no callers in the hot path; chain/T1/T2 are bitwise unchanged. `task-29`'s `text.cpp` /
  `hc.cpp` edits were not touched this round.

## 4. Validation (no GPU, no project build, no commit)

- `g++ 16.2.0 -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`:
  `test_tree16_state.cpp` -> `tree16_state_test: OK (1078386 checks: budget + geometry +
  exhaustive/random DFS schedule + greedy accept vs walk + tier gate + dense helpers)`;
  `test_tree16_verify_frame.cpp` OK (incl. new gate cases); `test_tree16_plan.cpp` OK;
  `src/ops/dflash2/tree16_host_test.cpp` OK.
- MSVC 14.52 `cl /std:c++17 /EHsc /O2 /W4`: `test_tree16_state.cpp` compiles and passes (existing
  `getenv` C4996 warnings only).
- `nvcc 13.5.37 -std=c++20 -arch=sm_89 -Xcompiler /w -c src/ops/dflash2/dflash2_tree16.cu` -> exit 0
  (432,137-byte object; new kernels compile).
- MSVC single-TU compile of `src/models/common/text_arch/program/speculative/target_verification.cpp`
  with the project flags (`-std:c++latest`, CUDA 13.5 includes, output in temp) -> exit 0
  (95,613-byte object).
- `git diff --check` exit 0; new/changed files checked for trailing whitespace and final newline.
- **Not run**: full ninja build; GPU execution of the new kernels (attention/stage/commit/gather/PLE
  commit) against a host oracle; live `NINFER_DF2_TREE16_CAL` probe; E2E parity/perf. The masked
  attention kernel in particular has only been compile-checked.

## 5. Files changed

- `src/models/common/text_arch/execution/tree16_verify.h` (gate: `IndexedAttention`,
  `KvStorageUnsupported`; two extra defaulted parameters).
- `src/models/common/text_arch/execution/tree16_state.h` (host helpers for gather selector, dense
  key plan, PLE path history sources).
- `src/ops/dflash2/dflash2_tree16.cu` (five new kernel+wrapper pairs).
- `src/ops/dflash2/strata/kernels/dflash2.hpp` (declarations and contracts).
- `src/models/common/text_arch/program/execution_context.h` (`Tree16AcceptRow`, `tree_rows`).
- `src/models/common/text_arch/program/speculative/target_verification.cpp` (tree accept branch).
- `tests/ops/dflash2/test_tree16_state.cpp`, `tests/ops/dflash2/test_tree16_verify_frame.cpp`.
- `docs/maintainer/dflash2-tree16-t16e-dense-ops.md` (this file).

Untouched this round: `execution/text.cpp`, `execution/hc.cpp`, `execution/draft.cpp`,
`src/ops/softmax_attention/**`, `gated_delta_net/**`, `program/decode.cpp`, `program/graphs.cpp`,
`program/round_buffers.*`, `model_instance.cpp`, `controller_recipe.h`. No commit.
