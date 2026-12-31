# DFlash2 Tree-16 task-46: KV scratch lifecycle, tree forward binding, masked attention and commit path

Date: 2026-12-31. Task `task-46` (fourth wrap-up round). Baseline: ninfer HEAD `9e3f209e4` (clean
tree). Prior status: `dflash2-tree16-t41-wiring-status.md`, `dflash2-tree16-t16e-dense-ops.md`,
`dflash2-tree16-t16d-state-budget.md`, `dflash2-tree16-t16c-verify-frame.md`.

## Summary

The dense-only tree verify path is now **wired from draft.cpp through target_verification/TextContext
into attn_mix and the post-accept KV commit**, but remains **dormant and default OFF**:
`draft.cpp` evaluates `tree16_round_readiness(...)` for every Finish pass, and every current pack
returns a chain fallback (`GdnStateUnsupported` for all packs; the 35B also `IndexedAttention` /
`PleUnsupported`). When the gate is not active the chain rectangle and all existing code paths are
unchanged (the new branches are skipped; no allocation, no copy, no kernel launch).

Tree verify is eager-only: `facts.env_on = tree16_enabled() && !capturing`, so captured rounds stay
on the chain verifier (no host readbacks inside a capture).

## 1. What landed

### 1.1 Per-lane VRAM scratch lifecycle (`ops/dflash2/pack_drafter.{h,cu}`)

- `PackDrafter::ensure_tree16_scratch(lanes, columns, kv_layers, lane_bytes, kv_offset,
  kv_layer_bytes, stream, err)` lazily allocates one cudaMalloc'd VRAM block of
  `lanes * lane_bytes` (the exact `plan_tree16_state(...).total_scratch_bytes`), or reuses an
  existing block large enough. No host/SSD backing; freed in the drafter destructor. Rejects
  geometry/region mismatch. Nothing is allocated unless called.
- `PackDrafter::tree16_scratch()` returns `Tree16ScratchView { base, lane_bytes, kv_offset,
  kv_layer_bytes, lanes, columns, kv_layers }`. Per-lane base = `base + lane * lane_bytes`;
  per-layer KV block = `kv_offset + layer * kv_layer_bytes` (K BF16 then V FP16, see 1.4).
- `columns`/`kv_layers` are validated (columns <= 16, lanes <= kMaxSequences).

### 1.2 Tree forward binding types

- `execution/tree16_verify.h`: `Tree16AttentionRow { cache_positions, visible, valid_nodes, kv_k,
  kv_v }` and `Tree16AttentionBinding { rows, batch, columns, kv_layer_stride_bytes }` (pointer view
  only; device I32 [columns] / U32 [columns] / I32 [1] and per-lane layer-0 KV scratch).
- `program/execution_context.h`: `Tree16VerifyRow { ids, cache_positions, rope_positions, visible,
  valid_nodes, kv_k, kv_v, columns, live_nodes }`; `TargetVerifyFrameView` gains
  `std::span<const Tree16VerifyRow> tree_forward` and `std::size_t tree_kv_layer_stride_bytes`
  (empty `tree_forward` = chain verify rectangle). `Tree16AcceptRow`/`tree_rows` from the previous
  round are unchanged.
- `execution/text.h`: `TextContext::set_tree16_attention(const Tree16AttentionBinding*)` and the
  bound member. `target_verification.cpp::target_verify_forward` builds the per-row binding from
  `frame.tree_forward`, sets it before calling `target_verify_batch`, and clears it afterwards.

### 1.3 Masked dense attention wiring (`execution/text.cpp::attn_mix`)

When `ph == Phase::Verify` and a binding is set, the batch verify arm branches before the chain
`causal_softmax_attention` call:

- validates binding shape (`batch`, `columns == width`, `width * batch == T`) and that the layer's
  paged cache storage is `KvCacheStorage::BFloat16`;
- for each row: slices the row's `qn`/`kn`/`v`/`a` columns, computes the layer KV scratch pointers
  (`tr.kv_k + fidx * kv_layer_stride_bytes`, same for V), calls
  `df2_tree16_stage_kv_bf16` (K BF16, V FP16_RNE) and `df2_tree16_attention_masked_bf16` with the
  row's frame `cache_positions`/`visible`/`valid_nodes`, the layer's BF16 paged cache planes, block
  table, and the row's `kv_table_rows` entry;
- skips the chain `causal_softmax_attention` path, so verify nodes never append to the persistent
  KV cache. QSA (`mtp_qsa_attention`), GDN (`gdn_mix`) and PLE remain on their chain paths; the
  model gates keep them from reaching a tree round.

### 1.4 draft.cpp Finish: readiness, frame staging, allocation, commit

- Readiness facts (`Tree16VerifyModelFacts`): env on and not capturing; every row greedy
  (`temperature <= 0`, no presence/frequency penalty); any grammar mask
  (`sampling.mask.words != nullptr`); `indexed_attention_layers != 0`; `linear_attention_layers !=
  0`; `ple != nullptr`; all dense layers' paged caches are BF16 (checked per layer when the other
  gates allow); `plan_fits` from the config geometry and per-row lane frames
  (`PackDrafter::tree16_verify_frame(lane).columns == width` and non-null ids).
- Geometry/budget for the dense-only path: `kv_block_bytes = head_dim * kv_heads * 4` (K BF16 + V
  FP16 per token/layer), `kv_block_tokens = 1`, `kv_layers_budgeted = num_hidden_layers`,
  `gdn_layers_budgeted = 0`, `ple_layers_budgeted = 0`, `lanes = kMaxSequences(8)`, `columns =
  width`. `tree_plan = plan_tree16_state(geometry)`; `tree16_round_readiness(facts, tree_plan,
  tree_plan.total_scratch_bytes)` is the active gate. The draft-time plan has no measured VRAM
  headroom, so the budget half uses the exact request; the TierBudgetPlan headroom grant remains a
  startup-plan responsibility (section 3). The allocation is VRAM-only and bounded by the exact
  plan (the full 35B 16-column plan is unchanged at 70.66 MiB; the dense-only geometry allocates only
  its KV region and stays below that cap).
- When active: allocates the PackDrafter scratch, stages the per-row frame into the round's verify
  rectangle (`verify_ids`, `target_positions`, `target_rope` via device-to-device copies of
  `columns` ints; `valid_columns[row]` = host live-node count read back from `valid_nodes`), fills
  `tree_forward` (ids/cache_positions/rope/visible/valid_nodes, KV K/V scratch per lane) and
  `tree_rows` (ids/parent) for the existing accept branch.
- After `target_accept` (which already runs `df2_tree16_accept_greedy`,
  `df2_tree16_gather_hidden_bf16` and scatter when `tree_rows` is non-empty): recomputes the greedy
  path (idempotent) into a `[width, batch]` buffer and, for each row and each dense layer, calls
  `df2_tree16_commit_kv_bf16` with the lane's layer scratch, the layer's BF16 paged cache planes,
  the row's block-table row, `path[row]`, `licensed_counts[row]`, and the row's `cache_positions`
  device pointer (index 0 = base). Only the accepted path columns are written into persistent KV,
  at contiguous positions `base..base+a`. Rejected nodes leave no trace. GDN/PLE commit paths are
  not applicable under the current gates (GDN/PLE models stay chain; PLE under a tree accept still
  throws from the previous round).

## 2. What still keeps the tree verifier inactive / remaining interfaces

1. **GDN per-node** (`GdnStateUnsupported`): every pack has linear-attention layers; `gdn_mix`
   verify still runs the chain recurrence/conv. Needed: host DFS schedule from
   `tree16_build_dfs_schedule` (host parent array), working + 3 saved copies of conv and recurrent
   state (4 x 2,146,304 B per lane layer-local; 8,585,216 B/lane in the 35B budget), per-node
   single-token conv (`causal_conv1d_silu_split`) and recurrence (`gated_delta_net` with explicit
   state views), plus accepted-path fold commit into the persistent StateImage slot.
2. **PLE per-node** (`PleUnsupported`): tree-aware ancestor n-gram lookup/history and path commit
   API on `PleTextStage`/`PleLayerRuntime` (raw op `df2_tree16_ple_commit_path` exists); host tail
   advance along `path`.
3. **QSA tree-aware** (`IndexedAttention`): intentionally not attempted; indexed layers stay chain.
4. **TierBudgetPlan headroom grant**: the readiness budget check inside draft.cpp uses the exact
   request as headroom. The startup plan must add `tree16_tier_request(plan).vram_workspace_bytes`
   to `VramTierFacts::workspace_bytes` (fixed, before KV/EC), require the solved free reserve to
   stay at/above the [1200, 1300] MiB band, and pass the granted headroom into
   `tree16_round_readiness`; if it does not fit, tree verify stays chain (never lower the band,
   never spill to host/SSD). RAM/SSD requests remain 0.
5. **Capture**: tree verify is eager-only (`!capturing`); a captured tree round needs fixed
   host-side T/positions staging (device-side valid_nodes and host mirror) before it can be
   supported.
6. **Scratch reuse/lifetime**: the scratch is allocated once per drafter (cudaMalloc) and reused
   across rounds; the `tree16_state` GDN/PLE regions are budgeted as 0 in the dense-only geometry
   and will be enabled with those per-node kernels.

## 3. Validation (no GPU, no project build, no commit)

- `g++ 16.2.0 -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`:
  `test_tree16_state` OK (1,078,398 checks); `test_tree16_verify_frame` OK.
- `nvcc 13.5.37 -std=c++20 -arch=sm_89 -Xcompiler /w -c src/ops/dflash2/pack_drafter.cu` -> exit 0
  (pre-existing unused-constant warnings only).
- MSVC 14.52 `cl /std:c++latest` with the project flags (CUDA 13.5 includes, output in temp):
  `program/speculative/target_verification.cpp` exit 0 (137,612 B object), `execution/draft.cpp`
  exit 0 (1,056,072 B object), `execution/text.cpp` exit 0 (1,734,059 B object).
- `git diff --check` exit 0. Not run: full ninja build, GPU execution (the tree branch is never
  active on current packs because of the GDN/QSA/PLE gates), live probe, E2E.

## 4. Files changed

- `src/ops/dflash2/pack_drafter.h`, `src/ops/dflash2/pack_drafter.cu` (VRAM scratch API).
- `src/models/common/text_arch/execution/tree16_verify.h` (attention binding structs).
- `src/models/common/text_arch/execution/text.h`, `execution/text.cpp` (binding member, attn_mix
  masked dense branch).
- `src/models/common/text_arch/execution/draft.cpp` (readiness, frame staging, scratch allocation,
  post-accept KV commit).
- `src/models/common/text_arch/program/execution_context.h` (`Tree16VerifyRow`, `tree_forward`).
- `src/models/common/text_arch/program/speculative/target_verification.cpp` (forward binding).
- `docs/maintainer/dflash2-tree16-t46-scratch-forward.md` (this file).

`qsa_layer.cpp` and other agents' longchat/tier/qsa files were not touched. L39 / hc_tap_publish /
task-36 changes in `text.cpp`/`hc.cpp` are intact (only the attn_mix verify branch was added).
No commit.
