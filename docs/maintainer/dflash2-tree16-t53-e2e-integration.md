# DFlash2 Tree-16 task-53: GDN + PLE per-node integration, gate capability flags, E2E status

Date: 2026-12-31. Task `task-53` (fifth wrap-up round, integration). Baseline: ninfer HEAD
`542d10ced`. Parallel deliveries: GDN per-node (`task-50`, ada-gdn: `execution/tree16_gdn.{h,cpp}`,
`ops/linear_attention/gated_delta_net/tree16_gdn.h`), PLE per-node (`task-51`, longchat:
`PleTreeWindow`/`Stage::commit_path`, `PleTextStage::commit_path`, `PleProgramState::commit_verify_path`,
`ops/dflash2/tree16_ple.{h,cu}`, `execution/ple/tree.h`), QSA tree-aware (`task-52`, qsa-prompt:
host planner/reference only, no device kernels).

## Summary

GDN and PLE per-node tree paths are now integrated into `gdn_mix` and the verify/accept flow, and
the model-capability gate can now pass real packs whose per-node kernels are wired. Default stays
**OFF** (`NINFER_DF2_TREE16_CAL`); with the gate inactive (env off, non-greedy, grammar, captured
round, or unsupported model) every new branch is skipped and chain/T1/T2 are unchanged.

Status by model class:

- **35B (QSA/indexed + GDN + PLE)**: QSA tree-aware device path is NOT available this round
  (qsa-prompt delivered only a host planner/reference and a guarded reject in `qsa_mix`). The gate
  keeps `indexed_attention_present -> IndexedAttention` chain fallback; `indexed_tree_supported`
  stays false in draft.cpp. QSA models remain chain.
- **GDN + dense BF16 attention (+ PLE) packs**: GDN per-node (`gdn_tree_supported = geometry valid`)
  and PLE per-node (`ple_tree_supported = true`) are wired, so a greedy, non-captured round with
  `NINFER_DF2_TREE16_CAL=1`, valid plan and BF16 dense layers can become `active` and run the tree
  verifier (dense masked attention + GDN DFS + PLE tree window) and the accepted-path commits.
- **Captured rounds**: `facts.env_on = tree16_enabled() && !capturing`; captured rounds stay chain
  (tree accept, PLE `commit_verify_path`, GDN commit and the draft staging all read back device
  data to the host). `target_accept`'s tree branch remains eager-only.

## 1. Integration changes (owned files)

### 1.1 Capability gate (`execution/tree16_verify.h`, `execution/tree16_state.h`)

- `tree16_verify_gate` gains `indexed_tree_supported`, `gdn_tree_supported`, `ple_tree_supported`
  (default false). A model with indexed attention / GDN / PLE is refused only when the corresponding
  per-node kernel is not wired:
  - `indexed_attention_present && !indexed_tree_supported` -> `IndexedAttention`
  - `has_linear_attention_layers && !gdn_tree_supported` -> `GdnStateUnsupported`
  - `has_ple && !ple_tree_supported` -> `PleUnsupported`
- `Tree16VerifyModelFacts` / `tree16_round_readiness` carry the same three flags.

### 1.2 PLE tree path (longchat's interface, integrated in text.cpp/target_verification.cpp/draft.cpp)

- `Tree16AttentionBinding` gains `parents_host` (host copy of the per-row tree parent arrays,
  row-major `[batch][columns]`, `parent[u] < u`, -1 anchor/tail). `TargetVerifyFrameView` gains
  `tree_parents_host`.
- `target_verify_batch_impl` (text.cpp): when the binding carries PLE parents, the verify PLE window
  is opened with `PleStepWindow::tree = &PleTreeWindow{parents, width}` (valid_columns are the live
  T staged by draft.cpp; ids are the staged tree frame ids row-major `b*width+u`). `PleTextStage`
  then uses its tree-aware ancestor n-gram hash and `df2_tree16_ple_conv_add_norm`; the persistent
  history/tail is untouched during verify.
- `target_accept` tree branch: after accept/gather (and before the chain-only prefix commit),
  `execution.ple->commit_verify_path(path, frame.licensed_counts, execution.device.execution_view())`
  commits the nine-column history along the accepted path, advances the hash tail and retires the
  tree window. The previous explicit `logic_error` for deferred PLE is removed. Verified against
  longchat: their build-win `ninfer_model_runtime` rebuild with these files succeeded and
  `ninfer_tree16_ple_test` passed in ctest.

### 1.3 GDN per-node path (ada-gdn's interface, integrated in text.cpp/draft.cpp)

- `gdn_mix` `Phase::Verify` with tree binding (`gdn_scratch`, `live_nodes_host`, `parents_host`,
  batch/columns match): the chain conv and recurrence branches are skipped; in the recurrence
  section `tree16_gdn_verify(h, p, *config_.gdn, g, beta, conv_layer, rec_layer,
  conv_slot_stride_bytes, recurrent_slot_stride_bytes, binding, work_, ctx_.execution_view(), qc, kc,
  vc, z_flat, o_flat)` runs the full-rectangle projection plus per-node DFS conv/recurrent from the
  lane's GDN scratch (working + saved copies; persistent StateImage read-only) and writes the
  ReplaySSM records for the accepted-path fold. Chain path untouched.
- `draft.cpp` geometry now includes the GDN region: `gdn_layer_state_bytes =
  tree16_gdn_geometry(config.gdn).layer_state_bytes`, `gdn_layers_budgeted = 1` (layer-local, one
  layer's copies reused by all GDN layers). For the 35B GDN geometry: 2,146,304 B per copy, 4 copies
  at 16 columns => 8,585,216 B/lane, 68,681,728 B for C8 (part of the 70.66 MiB total plan).
  `tree_gdn_scratch[row]` = lane base + `plan.gdn_offset_bytes`; `tree_gdn_state_copies =
  plan.state_copies`.
- `draft.cpp` post-accept: after the accepted-path KV commit, `tree16_gdn_commit_path(
  state.execution.linear_attention, *replay_records, rows, batch, stream)` folds each row's
  accepted path records (`path[0..licensed_count)`) through every GDN layer from source slot to
  destination StateImage slot; host licensed counts are read back (eager). Rejected nodes leave no
  trace.
- Build registration: `common/text_arch/execution/tree16_gdn.cpp` added to
  `src/models/common/text_arch/execution_sources.cmake`.

### 1.4 draft.cpp model facts / staging

- `facts.gdn_tree_supported = tree16_gdn_geometry(config.gdn).valid`; `facts.ple_tree_supported =
  true`; `indexed_tree_supported` stays false.
- KV storage check: dense-only packs still verify every layer's paged cache is BF16 in draft.cpp;
  GDN/PLE packs skip that host enumeration (per-layer layout not exposed) and rely on the existing
  runtime check in `attn_mix` (tree branch throws if a dense layer's cache storage is not BF16).
- Host mirrors staged for the tree binding: `tree_live_host` (live T per row from `valid_nodes`),
  `tree_parents_host` (D2H of frame.parent), state source/destination slots
  (`state.host_ingress.state_*_slots`), `tree_gdn_scratch`, `tree_gdn_state_copies`.

## 2. Remaining gaps / risks

1. **QSA tree-aware**: not available (host planner only). `IndexedAttention` keeps every QSA pack
   (including 35B) on the chain verifier. A later round needs tree-masked QSA staging prepare,
   indexer selection remap and explicit-cell sparse GQA device ops (see
   `qsa-tree16-verify-2026-12-31.md` §3).
2. **TierBudgetPlan headroom (task-48, wddm-pin)**: `Program::tree16_scratch_headroom_bytes()`
   publishes the startup grant (0 = not granted; model_instance solves a C8 x 16 dense-only
   74,096,640 B candidate only with NINFER_DF2_TREE16_CAL on and keeps it only if the band stays
   >= 1200 MiB with reserve/KV/EC untouched; otherwise `tree16_scratch_blocked_chain`). draft.cpp
   now consumes the grant through `state.execution.tree16_scratch_headroom_bytes` (new last field
   of `execution::ExecutionCore`, default 0; 0 -> `tree16_state_gate` BudgetBlocked -> chain).
   Completed by wddm-pin (lead-authorized minimal diff): `program_impl.h` holds
   `tree16_scratch_headroom_bytes` (line 712), the Program constructor copies the pending grant
   into `impl_` (`program.cpp:225`), and both `ExecutionCore` aggregate construction sites append
   it: `program/graphs.cpp:750` (`prepare_graphs` `execution_core`) and `program/decode.cpp:2930`
   (`decode_dflash_batch` `DFlashBatchContext`). `draft.cpp:1981` consumes
   `state.execution.tree16_scratch_headroom_bytes`; a 0 grant yields BudgetBlocked -> chain
   verifier. wddm-pin reports MSVC `/Zs` exit 0 for program.cpp/graphs.cpp/decode.cpp/draft.cpp and
   `git diff --check` exit 0.
   RAM/SSD requests stay 0; tree scratch is allocated VRAM-only at `plan.total_scratch_bytes`.
3. **Dense KV check for GDN/PLE packs**: host gate assumes BF16 dense layers; `attn_mix` enforces it
   at runtime (throws on non-BF16). A config-level layer enumeration would let the gate refuse
   earlier instead of failing a round.
4. **Captured rounds**: stay chain by construction; no captured tree support.
5. **GPU validation**: none run here. The tree path is default OFF and, for QSA packs, still gated;
   GDN/PLE per-node numeric parity was host-tested by ada-gdn/longchat (their reports/tests). GDN
   tree verify uses the T=1 sequential recurrence vs the chain chunked route at width 16 (allowed to
   differ in accumulation order per `tree16_gdn.h`); single-path parity is the reference gate.
6. **PLE history scratch**: PLE history stays in the existing PleTextStage pool (not the PackDrafter
   state scratch); the plan's PLE region stays 0 bytes in this geometry. It is VRAM-only, no host/SSD
   authority for tree intermediates.

## 3. Validation (no GPU, no full project build, no commit)

- g++ 16.2.0 `-std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`: `test_tree16_state` OK
  (1,078,399 checks); `test_tree16_verify_frame` OK (new capability gate cases).
- MSVC 14.52 `cl /std:c++latest` with project flags (CUDA 13.5 includes, output in temp):
  `program/speculative/target_verification.cpp` exit 0; `execution/draft.cpp` exit 0;
  `execution/tree16_gdn.cpp` exit 0; `execution/text.cpp` exit 0.
- longchat reported: `ninfer_model_runtime` rebuild succeeded with the current text.cpp/
  target_verification.cpp edits and `ninfer_tree16_ple_test` passed.
- Recompiled `target_verification.cpp` and `draft.cpp` after adding the ExecutionCore grant field ->
  exit 0. `git diff --check` exit 0.
- Not run: full ninja build after this integration, GPU tree verify on a GDN+PLE pack, live probe;
  GDN host test not rerun here (MinGW g++ cannot include MSVC-targeted CUDA headers; MSVC TU
  compile of `tree16_gdn.cpp` passed).

## 4. Files changed by this integration

- `src/models/common/text_arch/execution/text.cpp` (gdn_mix tree branch; PLE tree window).
- `src/models/common/text_arch/execution/text.h` (binding setter/member; includes).
- `src/models/common/text_arch/execution/draft.cpp` (GDN geometry/plan, capability flags, host
  mirrors, GDN scratch pointers, post-accept GDN commit).
- `src/models/common/text_arch/execution/tree16_verify.h` (`Tree16AttentionBinding` parents/GDN
  fields; gate capability parameters).
- `src/models/common/text_arch/execution/tree16_state.h` (`Tree16VerifyModelFacts` capability
  flags).
- `src/models/common/text_arch/program/execution_context.h` (`tree_parents_host`, live T, state
  slots, GDN scratch fields).
- `src/models/common/text_arch/program/speculative/target_verification.cpp` (binding fields; PLE
  `commit_verify_path`).
- `src/models/common/text_arch/execution_sources.cmake` (`tree16_gdn.cpp`).
- `tests/ops/dflash2/test_tree16_state.cpp`, `tests/ops/dflash2/test_tree16_verify_frame.cpp`.
- `docs/maintainer/dflash2-tree16-t53-e2e-integration.md` (this file).

Other agents' files (`execution/tree16_gdn.*`, `execution/ple*/**`, `ops/dflash2/tree16_ple.*`,
`qsa_tree16.h`, `qsa_layer.cpp`, `model_instance.*`, `tier_budget.h`, etc.) were not edited by this
integration; no commit.
