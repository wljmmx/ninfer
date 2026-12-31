# DFlash2 Tree-16 task-50: GDN per-node verify + accepted-path commit

Date: 2026-12-31. Task `task-50` (closeout round 5). Baseline: ninfer HEAD `542d10ced` (clean tree).
Prior Tree-16 docs: `dflash2-tree16-t46-scratch-forward.md` (KV scratch/forward/commit wiring),
`dflash2-tree16-t41-wiring-status.md`, `dflash2-tree16-t16d-state-budget.md`.

## Summary

GDN per-node tree verification and accepted-path commit now exist as an independent module
(`execution/tree16_gdn.h/.cpp` + internal ops in `ops/linear_attention/gated_delta_net/`), with a
host reference test. **Default OFF**: `text.cpp` / `draft.cpp` / the readiness gate were not edited
(owned by dflash-tree); nothing calls the new module until dflash-tree applies the wiring patch in
§5. The chain path (`gdn_replay_fold`, `gated_delta_net_batch*`, `gdn_projection_snapshot/record`) is
unchanged; the existing prefix fold kernel gained a compile-time path-gather mode (`PathMode=false`
is the previous code).

Design in one paragraph: during a tree verify round `gdn_mix` (patch §5) projects the whole
rectangle once with `gdn_projection`, then runs the lane's host DFS schedule per row over the
layer-local GDN scratch (`kTree16StateCopies` copies of `[conv C×3 BF16 | recurrent 128×128×Hv FP32]`,
2,146,304 B/copy for the 35B; copy 0 working, DFS saved slot s = copy s+1). Each DFS step restores a
saved copy when requested, runs a single-token conv (`ops::causal_conv1d_silu_split` on that node's
projection column, in-place state update) and a single-token recurrence (`ops::gated_delta_net`
distinct-state form with `T=1`, normalize_qk), writes the node's query/key/value/recurrence columns
at `row*columns + node`, and saves the working copy when requested. The persistent StateImage slot
is read only. Per-column ReplaySSM records (`qkv` pre-conv projection, post-conv `key`/`value`,
`{g,beta}`) are written into the already-allocated spec-verify `GdnReplayRecords` planes for this
layer. After the greedy tree accept, `tree16_gdn_commit_path` replays the accepted path's record
columns `path[0..licensed_count)` **in path order** through every GDN layer from the persistent
source slot into the persistent destination slot (`gated_delta_net_replay_fold_path`). Rejected
nodes leave no trace; with `path[k] == k` the fold is bit-identical to the chain
`GdnReplayFoldPlan`.

## 1. Numeric contract

- Sequential T=1 recurrence: `gated_delta_net` dispatches `T < chunked::kMinTokens (16)` to
  `launch_recurrent_inout` → `recurrent_bf16_direct_kernel` → `run_recurrent_sequence(width=1)`.
  The chain rows at width < 16 run `recurrent_batch_update_kernel` → the *same*
  `run_recurrent_sequence` (`recurrent.cuh:722`), and the conv split op is per-column causal with
  the same 4-tap order. Per-node verify is therefore **bit-identical to the chain row for live
  widths 1..15** (single-path consistency), and also matches repeated T=1 decode.
- A row with 16 live nodes runs the chain **chunked** route (`kMinTokens=16`) while the tree path
  stays sequential per node. That comparison is allowed to differ in accumulation order (the tree
  path is sequential T=1, i.e. closer to decode); model gates (PPL/ids) cover it. All other GDN
  geometries/paths (T=2..8 chain, prefill) are untouched.
- Fold records use the existing `GdnReplayFold` math (`FoldEffects`): key records are normalized
  inside the fold (`run_recurrent_sequence<true, ...>`), conv history is the trailing 3
  `qkv` record columns of the path (mixed with the base history for licensed_count 1/2).

## 2. What landed (files)

- `src/ops/linear_attention/gated_delta_net/recurrent.cuh`
  - `FoldAccess<Geometry, RowSet, PathMode>`: record-column index via `column_of(coord, token)`
    (`PathMode=false`: `token`; `PathMode=true`: `row(coord).path[token]`); `publish_final_conv_history`
    gathers the last three record columns through the same helper (`record_at(token)`).
  - `recurrent_fold_kernel<Geometry, RowSet, PathMode>`.
- `src/ops/linear_attention/gated_delta_net/recurrent.cu`
  - `launch_replay_fold_fixed<Geometry, RowSet, PathMode>`; existing prefix launcher unchanged
    (`<Geometry, GdnReplayFoldKernelRows, false>`, `paths=nullptr`).
  - `launch_replay_fold_path` (rules: 1 batch row set, `active_passes=1`, registered geometries
    (48,16,48,10240), (30,16,32,8192), (36,16,48,10240), (36,8,24,5120)).
  - `tree_record_columns_kernel` + `launch_tree_record_columns`: one block per (row, tree column),
    copies conv/key/value/gate record columns for `col < live[row]` (tail columns untouched).
- `src/ops/linear_attention/gated_delta_net/launch.h`
  - `GdnReplayPathFoldKernelRow/Rows` (row[8]: source slot, destination slot, commit_columns,
    reserved, `const std::int32_t* path`), `GdnTreeRecordColumnsArgs` (pointers + geometry + `live[8]`),
    declarations of both new launchers. `#include <cuda_bf16.h>` added for the bf16 pointer fields.
- `src/ops/linear_attention/gated_delta_net/replay.cpp`
  - `gated_delta_net_replay_fold_path(records, states, span<GdnReplayPathFoldRow>, stream)`:
    reuses `validate_fold_records/states`, `require_records_disjoint_from_states`; adds
    `validate_path_fold_rows` (batch ≤ 8, slots in range, commit_columns ≤ width, path non-null when
    commit > 0, distinct destinations / no destination overwrites another row's source; all-zero
    commit returns without device work).
  - `gated_delta_net_tree_capture_records(...)`: tensor/record shape validation + launcher.
- `src/ops/linear_attention/gated_delta_net/tree16_gdn.h` (new internal header): declares
  `GdnReplayPathFoldRow`, `gated_delta_net_replay_fold_path`, `gated_delta_net_tree_capture_records`.
- `src/models/common/text_arch/execution/tree16_gdn.h` (new):
  - `Tree16GdnGeometry` + inline `tree16_gdn_geometry(GdnConfig)` (head dim 128, conv kernel 4,
    heads in {(8,24),(16,32),(16,48)}; conv bytes / recurrent bytes / layer_state_bytes;
    16-byte alignment; `matches_state_plan(Tree16StatePlan)` checks `lanes*copies*layer_state_bytes
    == plan.gdn_scratch_bytes`);
  - copy/lane offsets (`copy * layer_state_bytes`, `copies * layer_state_bytes`);
  - `Tree16GdnRowPlan` + inline `tree16_gdn_plan_row(parent, live_nodes, columns, out)` wrapping
    `tree16_build_dfs_schedule` (validates parent/live/columns, visits each live node exactly once,
    slots < peak);
  - `Tree16GdnRow`, `Tree16GdnVerifyBinding`, `Tree16GdnCommitRow`;
  - `tree16_gdn_verify(...)` and `tree16_gdn_commit_path(...)`.
- `src/models/common/text_arch/execution/tree16_gdn.cpp` (new): device verify/commit implementations
  (workspace-scoped `qkv` [C,T] from the caller arena, projection via `gdn_projection`, per-row
  D2D working/saved copy, per-node conv + recurrence, record capture via the ops wrapper; commit
  validates rows and calls `ops::gated_delta_net_replay_fold_path` on `state.all_layers_view()`).
- `tests/ops/test_tree16_gdn.cpp` (new, host-only) + registration
  `ninfer_tree16_gdn_host_test` in `tests/ops/tests.cmake` (`ninfer_model_runtime ninfer_ops`).
- This document.

**Not touched**: `text.cpp`, `text.h`, `draft.cpp`, `execution_context.h`, `target_verification.cpp`,
`tree16_verify.h` (gate still returns `GdnStateUnsupported`), `tree16_state.h`,
`pack_drafter.*`, `controller_recipe.h`, `model_instance.cpp`. No build/GPU run, no commit.

## 3. Host validation performed

- `g++ 16.2.0 -std=c++20 -O1 -I src -I include -I third_party tests/ops/test_tree16_gdn.cpp` →
  **exit 0, `tree16 gdn: ok`** (header-only; no CUDA device). Checks:
  - geometry: 16/32 → C=8192, conv 49,152 B, recurrent 2,097,152 B, layer 2,146,304 B ==
    `kTree16Qwen435BGdnLayerStateBytes`; 16/48 → C=10240, conv 61,440 B, layer 3,207,168 B;
    8/24 → C=5120, layer 1,551,360 B; unregistered head maps/dims/conv width invalid; the
    `plan_tree16_state` GDN region equals `lanes * copies * layer_state_bytes` and
    `matches_state_plan` is true;
  - scalar toy reference of the op semantics (causal conv width-4/state-3 + SiLU + scalar gated
    delta recurrence): for chain-16, balanced-15, star-16 and deterministic random trees (live
    2/3/4/7/8/9/12/15/16, columns 16), the DFS plan visits each live node once, the
    working/saved-copy schedule reproduces the chain state on **every root-to-node path**, the
    single-path chain tree has no restores, and the accepted-path fold (`conv_record` tail + key/
    value/gate replay along `path[0..a]`) equals the chain state and the DFS node state at the
    accepted leaf for every leaf;
  - invalid parent arrays / live counts / widths rejected.
- MSVC 14.52 single-TU (`cl /TP /std:c++latest` with the `ninfer_model_runtime` flags, outputs in
  `%TEMP%`): `execution/tree16_gdn.cpp` exit 0; `tests/ops/test_tree16_gdn.cpp` exit 0;
  `ops/linear_attention/gated_delta_net/replay.cpp` exit 0.
- `nvcc 13.5` (`-std=c++20 --generate-code=arch=compute_89,code=[compute_89,sm_89] -rdc=true`):
  `ops/linear_attention/gated_delta_net/recurrent.cu` (with the new path-mode fold kernel and record
  capture kernel) exit 0.
- `git diff --check` clean. Not run: project build, GPU execution, model gates.

## 4. Memory / three-tier budget

- Verify scratch: unchanged from `tree16_state.h` — GDN is layer-local, `gdn_layers_budgeted = 1`,
  `lanes * state_copies * 2,146,304 B` (C8 × 16: 68,681,728 B; copy layout above). VRAM only, no
  host/SSD backing; persistent StateImage slots are read-only.
- Commit: reuses the **existing** persistent `GdnReplayRecords` buffer planned in
  `startup.cpp` (speculative backend only: `layers = linear_attention_layers`,
  `record_capacity = max_concurrency`, `width = draft_window + 1`; all GDN layers). No new
  allocation: tree verify is eager-only under DFlash2 spec, where these records already exist for
  the chain verify. If `replay_records_` is null (no speculative backend) or its width differs from
  the tree rectangle width, the tree GDN branch must decline (gate/fallback rather than allocate).
- Fold: one launch across all GDN layers (same grid as the chain fold, `active_passes = 1`),
  no workspace, no host readback.

## 5. Wiring patch for dflash-tree / lead (text.cpp + draft.cpp + gate)

`text.cpp`/`text.h`/`draft.cpp`/`tree16_verify.h` are outside this task's write scope. The changes:

### 5.1 draft.cpp: stage host parents + per-lane GDN scratch pointer

1. At selection/frame staging (the per-lane loop around `select_tree16` /
   `build_tree16_verify_frame`, draft.cpp ~L1400–1460), after a successful `select_tree16`, also
   capture the lane's host plan parent array. `read_tree16_plan` already exists for the probe; use it
   (it synchronizes the stream; tree verify is eager-only):
   ```cpp
   ninfer::dflash2::Tree16HostPlan host_plan;
   std::string plan_err;
   if (!drafter->read_tree16_plan(host_plan, stream, plan_err)) { ... decline tree ... }
   // host_parent[lane][0..15], host_live[lane] = host_plan.nodes (>=1)
   ```
   (If the selector plan is guaranteed identical across lanes, one host copy suffices; the API
   takes per-row parents, so a per-lane copy is safest.)
2. In the Tree-16 staging block (~L1997–2065), extend the geometry and scratch for GDN:
   - `tree_geometry.gdn_layer_state_bytes = qwen4.layer_state_bytes` (from
     `tree16_gdn_geometry(tree_text.gdn)`), `tree_geometry.gdn_layers_budgeted = 1`,
     `tree_geometry.ple_* = 0` (PLE still chain/blocked).
   - Facts: `has_linear_attention_layers = false` **only** when the GDN wiring below is active
     (i.e. `tree16_gdn_supported = tree_text.gdn && geometry.valid &&
     replay_records != nullptr && replay_records->spec.width == width && !capturing`); otherwise
     keep `true` so the gate returns `GdnStateUnsupported` (no behaviour change).
   - `PackDrafter::Tree16ScratchView` currently exposes only `kv_offset`; draft.cpp has
     `tree_plan.gdn_offset_bytes` in scope: per lane, the GDN scratch base is
     `static_cast<char*>(tree_scratch.base) + lane * tree_scratch.lane_bytes +
     tree_plan.gdn_offset_bytes` (optionally add `gdn_offset` to `Tree16ScratchView`).
   - Stage the per-row `Tree16GdnRowPlan` (from `tree16_gdn_plan_row(host_parent[row],
     host_live[row], width, plan)`) and the per-lane GDN scratch pointer into a
     `std::vector<Tree16GdnRow>` / `std::vector<Tree16GdnRowPlan>` owned by the round frame
     (`TargetVerifyFrameView` extension, e.g. `tree_gdn_rows`, `tree_gdn_binding`).
3. `ensure_tree16_scratch` must allocate with the GDN-enabled geometry
   (`tree_plan.total_scratch_bytes` includes the GDN region); the dense-only path (no GDN) keeps
   the current geometry.

### 5.2 text.h: tree GDN binding member + setter

```cpp
// execution/text.h (TextContext, next to set_tree16_attention)
void set_tree16_gdn(const Tree16GdnVerifyBinding* binding) noexcept { tree16_gdn_ = binding; }
const Tree16GdnVerifyBinding* tree16_gdn_ = nullptr;
```
(`execution/tree16_gdn.h` include in text.h.) `target_verify_forward` sets it per row batch from the
frame, exactly like the attention binding, and clears it afterwards.

### 5.3 text.cpp `gdn_mix` Verify branch

Add, at the start of the `if (ph == Phase::Verify)` block (~L3779) — before the existing projection/
conv/recurrent branches — a tree branch:

```cpp
if (ph == Phase::Verify && tree16_gdn_ != nullptr) {
    const auto& tree = *tree16_gdn_;
    // g/beta are already computed above (column-independent).
    Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
    Tensor q_flat = qc;                              // [key_width, T]
    Tensor k_flat = kc;
    Tensor v_flat = vc;
    Tensor o_flat = o.view({dimension(config_.gdn->value_width()), T});
    // `o` is created at ~L3955 today; hoist its creation above the branch (or pass the workspace
    // tensor directly) so the tree call can fill it. `projection` (qc/kc/vc/z) is created at L3774.
    tree16_gdn_verify(h, p, *config_.gdn, g, beta,
                      state_.layer_view(static_cast<std::uint32_t>(gidx)).conv,
                      state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent,
                      state_.conv_slot_stride_bytes(), state_.recurrent_slot_stride_bytes(),
                      tree, work_, ctx_.execution_view(), q_flat, k_flat, v_flat, z_flat, o_flat);
    // q_recurrent/k_recurrent/vv/o views below are built from qc/kc/vc/o; skip both chain verify
    // branches (conv section and the `if (ph == Phase::Verify)` recurrent section) with this
    // `else`/early guard, and continue at the silu/sigmoid-gated RMSNorm + output projection.
}
```
Note `tree.record_layer = gidx` (compact GDN layer index), `tree.records = replay_records_`
(must be non-null; `replay_records_` is the `GdnReplayRecords*` already stored on `TextContext` by
`set_gdn_state_action(RecordForReplay, ...)` during `target_verify_forward`). The `h` passed is the
layer's normalized mixer input (`h = normalized != nullptr ? *normalized : control.hidden`), i.e.
the same tensor the chain projection uses. Skip `gdn_skip_proj/rec` diagnostics under the tree
branch. `verify_column_probe("gdn-out", ...)` can stay (uses `o`).

### 5.4 Accept: GDN path commit after `target_accept`

After `df2_tree16_accept_greedy` produced `path`/`licensed_count` per row (draft.cpp post-accept
block ~L2120–2200, after the KV commit), call once per GDN layer (or all layers in one call — the
fold op covers all layers itself):

```cpp
std::vector<Tree16GdnCommitRow> gdn_rows(batch);
for (row) {
    gdn_rows[row] = {.source_slot = /* frame row's source linear state slot */,
                     .destination_slot = /* accepted destination slot */,
                     .path = /* device I32 [columns] accepted path for this row (out_path) */,
                     .licensed_count = licensed_count[row]};
}
tree16_gdn_commit_path(state_images->linear(), *replay_records_, gdn_rows.data(), batch, stream);
```
The path device pointer must be the accepted path array (`path[0] = 0` anchor, `path[k]` tree
column); `licensed_count = accepted + 1`. Destination slots follow the existing chain accept slot
rules (distinct across active rows; a row may commit in place; no destination may overwrite another
active row's source — the op rejects overlap).

### 5.5 Policy gate

`tree16_verify.h`: in `tree16_verify_gate`, when the caller passes
`has_linear_attention_layers = false` (meaning "per-node GDN is available for this round"), the
gate skips `GdnStateUnsupported`. dflash-tree should add an explicit `gdn_per_node_supported` fact
to `Tree16VerifyModelFacts` (default false) and pass `has_linear_attention_layers &&
!gdn_per_node_supported`; the current default remains `GdnStateUnsupported`, so nothing changes
until the wiring above is merged. QSA (`IndexedAttention`) and PLE (`PleUnsupported`) gates stay as
they are — Flash-Next/Qwen4-35B still need those for the tree path.

## 6. Suggested GPU validation (lead)

1. Unit/host: `ninfer_tree16_gdn_host_test` (this round), existing `ninfer_tree16_state_test`,
   `ninfer_tree16_verify_frame_test`, `ninfer_gated_delta_net_test`,
   `ninfer_gated_delta_net_replay_record_test`, `ninfer_gdn_replay_fold_test`.
2. Op-level GPU parity (after wiring or as a small `tests/ops` addition): a single-path tree
   (parent[u] = u-1, live W = 2..15) through `tree16_gdn_verify` must be bit-identical to the chain
   `gated_delta_net_batch` row (queries/keys/values/out and final state) and the path fold with
   `path[k] == k` bit-identical to `GdnReplayFoldPlan` on the same records. Width 16: compare with a
   tolerance (chunked chain route) and record.
3. Model: with `NINFER_DF2_TREE16_CAL=1` + DFlash2 pack-native (eager, greedy, no grammar, BF16
   dense KV, no QSA/PLE gates), MTP/DFlash2 verify rounds: greedy 24-id / short PPL vs chain;
   rejected nodes leave the persistent StateImage unchanged (compare state hash before/after a
   round with a rejected sibling); after accept, destination slot equals a T=1 chain decode of the
   accepted tokens; `NINFER_GDN_DUMP` / state hashes for the accepted path.
4. `NINFER_ALLOC_DEBUG=1`: confirm the GDN region is inside `tree_plan.total_scratch_bytes` and no
   short allocation; GPU tests can print `gdn_offset_bytes`.

## 7. Risks / notes

- Width-16 chunked-vs-sequential drift (see §1) is the only expected numeric difference on
  single-path parity; gate with PPL/ids.
- `read_tree16_plan` syncs the stream; tree verify is eager-only today (`facts.env_on =
  tree16_enabled() && !capturing`), so the host parent copy is acceptable; a captured tree round
  would need a device-side DFS schedule (not implemented).
- The records buffer is shared with the chain verify; a tree round must write all live columns for
  every GDN layer before the fold. Tail columns are left stale and never read by the path fold.
- `tree16_gdn_verify` requires `records.spec.width == tree.columns`; `record_capacity >= batch`.
  Declining when `replay_records_ == nullptr` or width mismatch keeps the chain fallback intact.
- Flash-Next v7 (36 GDN layers, 16 qk / 48 value heads, C=10240) and Qwen4-35B (30, 16/32, 8192)
  are both registered fold/conv geometries; the host test pins their state sizes.
- No GPU, no project build, no commit this round.
