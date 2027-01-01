# Tree-16 verify rectangle trim — GDN replay records / tree16_gdn (Round 14, task-88)

Date: 2026-01-01. Worktree: `H:\TeleAgentWorks\perf-regress` (HEAD `d51a2539f`, clean at start).
Scope: only `execution/tree16_gdn.{h,cpp}`, `ops/linear_attention/gated_delta_net/replay.cpp`, tests
and this document. **No** changes to `text.cpp`, `draft.cpp`, `decode.cpp`, `qsa_*`, kernels
(`recurrent.cu` / `recurrent.cuh` / `launch.h`), `core/gdn_replay_records.*`, or any default.
No commit, no GPU run, no MSVC build (lead builds and runs the A/B).

## 1. What the trim changes upstream (context)

With the opt-in `NINFER_DF2_TREE16_TRIM` (default off, CAL+EV, `batch == 1`) the verify rectangle is
narrower than the draft width: `W = T < k+1`. The upper layer calls
`tree16_gdn_plan_row(..., width = W)` and `tree16_gdn_verify(..., tree.columns = W)`, while the
launch-time `GdnReplayRecordSpec.width` stays `k+1` (`plan.draft_window + 1`). Before this round
`tree16_gdn_verify` required `spec.width == tree.columns`, and the capture call received the
full-width record layer whose tensors have `ne[width] == k+1`.

## 2. Changes

### 2.1 `src/models/common/text_arch/execution/tree16_gdn.h` (pure-host inline helpers)

- `tree16_gdn_record_trim_allowed(spec_width, columns, batch)`:
  `columns in [2,16]`, `batch in [1,8]`, `spec_width >= columns`, and
  **`spec_width == columns || batch == 1`**. A narrower verify rectangle is accepted only for
  `batch == 1`; a rectangle wider than the record plane is always rejected.
- `tree16_gdn_trim_record_layer(layer, columns)`:
  - `layer.conv.ne[1] == columns` → the layer is returned unchanged (default `W = k+1` path is the
    identity);
  - otherwise `GdnReplayRecordLayer` shapes are trimmed on the width axis with `Tensor::slice`:
    `conv [C,width,rows]` dim 1 → `[C,columns,rows]`; `key/value [128,H,width,rows]` and
    `gate [2,Hv,width,rows]` dim 2 → `[...,columns,rows]`. Slice start is 0, so the base pointer is
    unchanged and every `nb` stays the same (only the width extent shrinks).
- `tree16_gdn_commit_extent_allowed(spec_width, licensed_count)`:
  `0 <= licensed_count <= spec_width` (the fold reads records with the launch-time `spec.width`
  row stride; a trimmed accepted path has `licensed_count <= W <= spec.width`).
- Header comment: trim bullet describing the `batch == 1` rule and the unchanged `spec.width`.

### 2.2 `src/models/common/text_arch/execution/tree16_gdn.cpp`

- `tree16_gdn_verify` validation:
  `spec.record_capacity >= tree.batch && tree16_gdn_record_trim_allowed(spec.width, tree.columns, tree.batch)`
  replaces `spec.width == tree.columns && spec.record_capacity >= tree.batch`. Error text notes
  that a narrower verify width requires `batch == 1`.
- Capture:
  ```cpp
  const GdnReplayRecordLayer full_records = tree.records->layer(tree.record_layer, batch);
  const GdnReplayRecordLayer layer_records =
      tree16_gdn_trim_record_layer(full_records, columns);
  ops::gated_delta_net_tree_capture_records(qkv, key_out, value_out, g, beta, layer_records,
                                            columns, batch, live, execution.stream);
  ```
  The trimmed layer reports `ne[width] == columns` and `ne[rows] == batch`, so the capture
  wrapper's shape validation passes as-is.
- `tree16_gdn_commit_path`: uses `tree16_gdn_commit_extent_allowed(records.spec.width, licensed_count)`
  (same bound as before: `licensed_count <= spec.width`; `W <= spec.width` is admitted).

### 2.3 `src/ops/linear_attention/gated_delta_net/replay.cpp` (validation only, no kernel change)

`gated_delta_net_tree_capture_records`: added a guard for `batch > 1` — the record planes must be
dense for the launch-time row stride:

```
conv.nb[2]  == conv_channels * width * 2
key.nb[3]   == key_dim * qk_heads * width * 2
value.nb[3] == value_dim * value_heads * width * 2
gate.nb[3]  == 2 * value_heads * width * 4
```

If not, throw `": a narrowed record plane requires batch == 1"`. Full-width batch > 1 planes satisfy
these equalities (unchanged behaviour); batch == 1 is exempt (the row stride is never used).
This is the only ops-layer edit; `recurrent.cu`, `recurrent.cuh`, `launch.h` and
`gated_delta_net_replay_fold_path` logic are untouched.

## 3. Layout / addressing argument

### 3.1 Record plane layout (perf-regress)

`GdnReplayRecords::layer(layer, rows)` returns views over the full-width (`spec.width = k+1`),
`record_capacity`-strided planes:

| plane | shape | byte strides `nb` | per-column stride |
|---|---|---|---|
| `conv` | `[C, spec.width, rows]` BF16 | `2`, `2C`, `2C*spec.width` | `nb[1] = 2C` |
| `key` | `[128, Hq, spec.width, rows]` BF16 | `2`, `256`, `256Hq`, `256Hq*spec.width` | `nb[2]` |
| `value` | `[128, Hv, spec.width, rows]` BF16 | `2`, `256`, `256Hv`, `256Hv*spec.width` | `nb[2]` |
| `gate` | `[2, Hv, spec.width, rows]` FP32 | `4`, `8`, `8Hv`, `8Hv*spec.width` | `nb[2]` |

`gate`'s `ne[0] = 2` is the `{g, beta}` pair contiguous inside each `(column, head)` entry (this is
what `FoldAccess::load_gate` reads as `uint2` at `column*Hv + h`, and what
`tree_record_columns_kernel` writes at `(record_col*Hv + h)*2 + {0,1}`).

### 3.2 Trimmed views (`batch == 1`)

For `batch == 1`, record row 0 starts at the plane base (`record_outer = layer*record_capacity + 0`).
Column `col` of row 0 sits at `base + col * col_stride`; trimming the width extent to
`[0, W)` with `Tensor::slice(dim, 0, W)` leaves the base pointer and all strides unchanged and only
shortens `ne[width]`. Hence for every `col < W < spec.width` the address in the trimmed view equals
the address in the full-width plane.

`tree_record_columns_kernel` (recurrent.cu) is addressed densely and does **not** use tensor
strides: with grid `rows * width` blocks, `flat = blockIdx.x`, `row = flat / width`,
`col = flat % width`, it writes

- `conv_record[flat*C + i] = qkv[flat*C + i]`
- `key_record[flat*(128*Hq) + i] = key[flat*(128*Hq) + i]`
- `value_record[flat*(128*Hv) + i] = value[flat*(128*Hv) + i]`
- `gate_record[(flat*Hv + h)*2 + 0/1] = g/beta[flat*Hv + h]`

With `rows == 1`, `width == W`: `row = 0`, `col = flat ∈ [0, W)`; the written addresses are
`base + col * col_stride` — exactly the first W columns of the full-width planes. The `width/batch`
validation in the wrapper (`records.conv.ne[1] == width`, `records.key.ne[2] == width`,
`records.gate.ne[2] == width`, `ne[rows] == batch`) passes on the trimmed views
(`ne[rows] == 1`). No kernel change is required for the `batch == 1` trim.

For `batch > 1`, the dense kernel would compute row `r` at `r * width` instead of
`r * spec.width`; `tree16_gdn_record_trim_allowed` rejects `spec.width != columns && batch != 1`,
and the wrapper's new dense-row-stride guard rejects any non-dense plane with `batch > 1` even if a
caller bypasses `tree16_gdn_verify`.

Note: `Tensor::is_contiguous()` treats `ne == 1` dimensions as contiguous, so the batch-1 trimmed
views report contiguous while their `nb[rows]` still spans `spec.width`. That is harmless because
the capture kernel never reads the strides; the host test pins both the unchanged row stride and
the contiguity semantics so a future stride-based kernel change cannot silently break the trim.

### 3.3 Accepted-path fold (`gated_delta_net_replay_fold_path`, unchanged)

`launch_replay_fold_fixed` passes `records.spec.width` (k+1) as `FoldAccess::width` and
`records.spec.record_capacity` as the row stride. For row b (0 under trim) the record column is

```
record_outer * width + column_of(coord, token)
  = (layer * record_capacity + b) * spec.width + path[token]
```

`column_of` is `path[token]` in `PathMode`, with `path[token] ∈ [0, W)` from the accept contract and
`commit_columns <= W <= spec.width`. Those are exactly the addresses the trimmed capture wrote at
`base + path[token] * col_stride`. `publish_final_conv_history` gathers the last three conv record
columns through the same `column_of`/`record_at` helper (`commit == 1/2` fall back to the persistent
source history and `record_at(0)` / `record_at(1)`, all with path columns). `validate_path_fold_rows`
bounds `commit_columns` by `records.spec.width` (natural fit for `W <= spec.width`);
`tree16_gdn_commit_path` bounds `licensed_count` by `records.spec.width` via
`tree16_gdn_commit_extent_allowed`. **No fold-kernel or fold-validation change was needed.**

## 4. Tests

Extended `tests/ops/test_tree16_gdn.cpp` with `test_record_trim()` (host-only):

- rule table: `(16,16,1/4/8)` accepted; `(16,9,1)`, `(16,2,1)`, `(16,15,1)`, `(8,4,1)` accepted
  (trim, batch 1); `(16,9,2)`, `(16,9,8)`, `(16,15,2)`, `(8,4,2)` rejected (trim requires
  batch 1); `(9,16,1)` rejected (rectangle wider than plane); width < 2, > 16, batch 0/9 rejected;
- synthetic host-backed `GdnReplayRecordLayer` (C=12, key/value heads 4/2 and 4/4, width 16,
  rows 1) in the production shapes: `W == width` is the identity; `W ∈ {2,9,15}` yields
  `conv.ne = [C,W,1]`, `key/value.ne = [.., W, 1]`, `gate.ne = [2,Hv,W,1]`, **all `nb` unchanged**
  (row stride still `spec.width`), base pointers unchanged, `is_contiguous()` still true because
  the unit row dimension is ignored, column strides equal the full-width ones, and every column
  base `col < W` has the same address in the trimmed and full-width views;
- commit extent helper: `licensed_count` 0/9/16 accepted for `spec.width = 16`, 17/-1 rejected.

Runs (g++ 16.2.0 MinGW, host only; no MSVC build, no GPU):

| test | command (sources) | result |
|---|---|---|
| `tests/ops/test_tree16_gdn.cpp` | `g++ -std=c++20 -O1 -I src -I include -I third_party -isystem <CUDA>/include tests/ops/test_tree16_gdn.cpp src/core/{tensor,dtype,memory}.cpp` | exit 0, `tree16 gdn: ok` |
| `tests/ops/dflash2/test_tree16_state.cpp` | same flags + `src/core/{tensor,dtype,memory}.cpp` | exit 0, `tree16_state_test: OK (1078454 checks ...)` |
| `tests/ops/dflash2/test_tree16_verify_frame.cpp` | same flags + `src/core/{tensor,dtype,memory}.cpp` | exit 0, `tree16_verify_frame_test: OK (...)` |
| `tests/test_gdn_replay_records.cpp` | g++ + `src/core/{gdn_replay_records,linear_attention_state,layout,tensor,dtype,memory}.cpp` + a temp host stub for CUDA runtime symbols the metadata-only test never calls | exit 0 |
| syntax check of edited TUs | `g++ -std=c++20 -fsyntax-only` `src/models/common/text_arch/execution/tree16_gdn.cpp`, `src/ops/linear_attention/gated_delta_net/replay.cpp` | exit 0 |

`tests/test_gdn_replay_records.cpp` also got a two-line portability tweak (`#if defined(_MSC_VER)
|| defined(__MINGW32__)` for the `_aligned_malloc` branch) so the g++ host run works; the MSVC
branch is unchanged. `tests/ops/test_gdn_replay_fold.cpp` is a GPU test and was not run here.

`git diff --check` clean.

## 5. Files changed

- `src/models/common/text_arch/execution/tree16_gdn.h`
- `src/models/common/text_arch/execution/tree16_gdn.cpp`
- `src/ops/linear_attention/gated_delta_net/replay.cpp`
- `tests/ops/test_tree16_gdn.cpp`
- `tests/test_gdn_replay_records.cpp`
- `docs/maintainer/tree16-verify-trim-gdn-round14.md` (this file)

Not changed: `text.cpp`, `draft.cpp`, `decode.cpp`, `qsa_*`, `core/gdn_replay_records.*`,
`recurrent.cu`, `recurrent.cuh`, `launch.h`, `tools/gates/*`, any default.

## 6. Limitations / risks

- **Only `batch == 1`**: `spec.width > tree.columns` is rejected for `batch > 1` (verify and the
  capture wrapper). Default verify width `W = k+1` is unchanged for all batches; the helper returns
  the untrimmed layer identity, so the default path is bit-identical to before.
- **Dense-kernel dependency**: the trim relies on `tree_record_columns_kernel` addressing the record
  planes through the base pointer and `width` (no strides) and on `batch == 1` making their row/base
  addresses equal to the full-width first columns. A future stride-based rewrite of the kernel must
  revisit this (or physically repack the trimmed planes).
- **Fold unchanged**: the fold still uses `records.spec.width` as the row stride and reads
  `path[k] < W`; it is the caller's (text.cpp/draft.cpp trim wiring) responsibility to pass an
  accepted path with all columns in `[0, W)` and `licensed_count <= W`. `tree16_gdn_commit_path`
  itself only checks `licensed_count <= records.spec.width`.
- Stale columns `[W, k+1)` of the affected layer/row are never written by the trimmed capture and
  never read by the fold (path columns are `< W`).
- No GPU/model A/B was run: lead should run `NINFER_DF2_TREE16_TRIM=1` (CAL+EV, batch 1) vs trim off
  at `W = k+1`, checking greedy 24-id / PPL, rejected-node state invariance, accepted-path commit
  equality vs T=1 chain, and multi-lane rounds staying full-width (`batch > 1` must not enter the
  trimmed path).
