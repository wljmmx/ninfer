# DFlash2 Tree-16 T16-D: per-node state staging, greedy accept, and the 16-column VRAM budget

Date: 2026-12-31. Task `task-19` rev 3 (T16-D..F; this pass: T16-D state contract + budget, T16-E
greedy accept op + per-node `parent` in the verify frame, T16-F FullCap/gate notes). Baseline:
ninfer HEAD `27f7ba00d` (includes T16-C from task-6). Reference: Strata v0.2.47 `b2f155e9c` /
`d539b6847`; three-tier design: `docs/maintainer/three-tier-memory-design-2026-12-31.md` sections
2, 3.1, 3.4, 4.2 and 7. Earlier: `dflash2-tree16-t16c-verify-frame.md`,
`dflash2-tree16-v0247-port.md`.

## Summary

1. **Host state contract** (`src/models/common/text_arch/execution/tree16_state.h`, new):
   `plan_tree16_state` computes the exact VRAM scratch for per-node KV columns, GDN DFS state
   copies and PLE history copies (host/SSD authority always 0); `tree16_build_dfs_schedule` decodes
   `pack_tree16_dfs_ops` into restore/save steps (peak stack <= 3); `tree16_greedy_accept` wraps
   `walk_tree16_greedy` with commit positions; `tree16_tier_request` / `tree16_state_gate` are the
   `TierBudgetPlan` / policy contract.
2. **Device**: `df2_tree16_accept_greedy` added in `ops/dflash2/dflash2_tree16.cu` (one thread,
   mirrors `walk_tree16_greedy`; writes path/emitted/accepted/licensed_count/licensed_tokens; tail
   columns have `parent = -1`, so callers may pass `active_T = columns` without a host readback of
   T). `df2_tree16_build_verify_frame` now also writes `out_parent` (plan parent for live nodes, -1
   for the anchor and inert tail).
3. **PackDrafter** exposes `Tree16VerifyFrameView::parent` from a per-lane `vf_parent_` buffer
   (8 x 16 I32); the frame builder passes it through.
4. **Tests**: new `tests/ops/dflash2/test_tree16_state.cpp` (registered in
   `tests/ops/dflash2/tests.cmake`); all existing Tree-16 host gates still pass.
5. **Not changed**: `execution/text.cpp`, `hc.cpp`, `draft.cpp`, `target_verification.cpp`,
   `program/**`. Default stays OFF (`NINFER_DF2_TREE16_CAL`); chain/T1/T2 bitwise unchanged.

## 1. Three-tier protocol for tree verify state

Per `three-tier-memory-design-2026-12-31.md` section 2 (one authority per object; budget first;
hard band invariants) and section 7 Tree-16 row:

| Object | Persistent authority (READ-ONLY during verify) | Tree intermediate write location | Commit after greedy accept |
|---|---|---|---|
| KV / QSA streamed blocks | Persistent KV pages / QSA stream slots (host-tier backing + VRAM streams, design 3.1) | Column-addressed **VRAM scratch**: `columns` columns = whole 4-token rk4v4 blocks per attention layer, indexed by tree column u, never by position | Copy accepted columns `path[0..a]` into the persistent KV/QSA slots at contiguous positions `base..base+a` |
| GDN state (conv BF16 + recurrent FP32 per layer) | Persistent StateImage slot | **VRAM only**, layer-local: working copy + 3 saved DFS slots = 4 copies | Path fold: re-run the `a+1` accepted tokens (<= 16) through each GDN layer from the persistent base state into the persistent destination slot |
| PLE 9-column history | Persistent per-slot history | **VRAM only**, layer-local: working + 3 saved copies (4) | History is token-derived: rebuild the 9-column history from the committed tail + `emitted[0..a]` and commit only the accepted path records |
| Host RAM / SSD | Existing durable/backing stores, untouched | **Never** (no pinned arena, no KVSpillFile, no QSA host-tier backing for tree columns) | No tree intermediate ever leaves VRAM |

Consequences pinned by the header and the host test:

- During verify the persistent KV/GDN/PLE state is read-only input; intermediate nodes only write
  VRAM scratch. Rejected nodes are discarded without a trace in the authority layers.
- Commit positions are contiguous (`base + depth[path[k]] == base + k`), but the committed **token
  identity** is the path, not rectangle columns `0..a`. The existing prefix-shaped
  `licensed_counts` / `commit_verify` contracts are therefore not sufficient for PLE/KV; they need
  the path columns and `emitted` tokens.
- GDN and PLE scratch are layer-local (budget 1 layer): after a layer finishes only its per-node
  hidden output survives, which is why GDN commits by re-folding the accepted path instead of
  keeping per-node state for all 30 layers (that would cost ~257 MB per lane).
- KV is the only tree intermediate kept across layers until accept: the conservative budget keeps
  all 10 indexed attention layers' 16 columns live (87,040 B/lane, tiny). The layer-local KV
  variant (`kv_layer_local_reuse = true`) is valid only with a path-fold commit that re-derives
  the accepted KV.

## 2. Exact 16-column VRAM budget (Qwen4-35B-A3B)

Geometry used (hidden 2048, 40 text layers = 30 GDN + 10 QSA/indexed, GDN 16 key heads x 128 and
32 value heads x 128, `linear_conv_kernel_dim` 4 -> 3 state columns, PLE 128-word rows x 16 heads
x 4 streams, 9 history columns, `ple_layer_ids = [1]`). Sources:
`docs/maintainer/qwen4-35b-q4lite-port-plan.md:15` (hidden 2048 / 40 layers / PLE 128 / GDN
16-32), `src/core/linear_attention_state.cpp` layout, `src/ops/softmax_attention/qsa/stream_layout.h`
(rk4v4 = 2,176 B per 4-token block per layer), `src/models/common/text_arch/execution/ple_layer.cpp`
(channels * 9 * BF16 per slot).

Per-unit sizes (constants in `tree16_state.h:58-90`, asserted by the test):

| Unit | Derivation | Bytes |
|---|---|---|
| GDN conv state / layer | 8,192 channels x 3 columns x 2 B (BF16) | 49,152 |
| GDN recurrent state / layer | 128 x 128 x 32 x 4 B (FP32) | 2,097,152 |
| GDN state / layer | conv + recurrent | **2,146,304** |
| QSA rk4v4 KV block | per layer, 4 tokens (2 KV heads x 128 B codes x K/V + 8 B scales) | 2,176 |
| QSA KV column / layer | block / 4 tokens (conservative integer share for full blocks) | **544** |
| PLE history / copy | 8,192 channels x 9 columns x 2 B (BF16) | **147,456** |

Cross-checks: 30 GDN layers = 64,389,120 B vs the recorded StateImage 64,405,504 B per slot
(`controller-modes-qwen4exp-vs-qwen4-35b-2026-12-14.md:91`), the 16,384 B difference being the
continuation hidden (2,048 x BF16 = 4,096 B) and alignment. Tree DFS copies:
`tree16_dfs_stack_bound(16) = 3` saved slots + 1 working = **4 copies** (3 slots are first needed
at 15 nodes, 2 at 7 nodes; 16 nodes need 3).

**16-column table** (columns = 16, all regions 256-byte aligned, layout [KV | GDN | PLE]):

| Lanes | KV (10 layers) | GDN (4 copies) | PLE (4 copies) | Total scratch | MiB |
|---|---:|---:|---:|---:|---:|
| C1 | 87,040 | 8,585,216 | 589,824 | **9,262,080** | 8.83 |
| C4 | 348,160 | 34,340,864 | 2,359,296 | **37,048,320** | 35.33 |
| C8 | 696,320 | 68,681,728 | 4,718,592 | **74,096,640** | **70.66** |

- C8 = 70.664 MiB = 5.436% of the 1300 MiB band (5.889% of 1200 MiB). It numerically fits inside
  the band, but it must be granted as fixed workspace **from the headroom above the band**, not by
  lowering the band (section 3).
- Region offsets: KV at 0, GDN at 87,040 x lanes, PLE at KV + GDN; `total_scratch_bytes` is the
  exact request (`tree16_tier_request(plan).vram_workspace_bytes`); `host_authority_bytes` and
  `ssd_authority_bytes` are always 0.
- Variants:
  - Layer-local KV reuse (`tree16_qwen4_35b_state_geometry(lanes, 16, true)`): C8 KV = 69,632 B,
    total = **73,469,952 B (70.07 MiB)**. Requires a path-fold KV re-derivation at commit.
  - Dense BF16 KV (2 KV heads x 256 x (K+V) x 2 B = 2,048 B/token/layer): C8 KV = 2,621,440 B,
    total = **76,021,760 B (72.5 MiB)**.
  - Narrower widths need fewer copies and fewer blocks: C1 x 2 columns = 1 copy, 1 block/layer
    (KV 21,760) -> total 2,315,520 B; C1 x 6 columns = 2 copies; C1 x 14 columns = 3 copies.
- Not in the table: frame metadata (already allocated in PackDrafter at T16-C): 5 arrays of
  `kMaxSequences(8) x 16 x I32` (ids, pos, rope, vis, parent) = 512 B each + `vf_valid_` 32 B =
  **2,592 B** per engine (parent adds 512 B). Activation tensors (hidden/logits for the 16
  columns) remain those of the existing verify rectangle. The 70.66 MiB is the complete new
  per-node state scratch.

## 3. TierBudgetPlan integration requirements

`src/runtime/engine/tier_budget.h` already reserves workspace as a **fixed** VRAM item:
`VramTierFacts::workspace_bytes` is documented as "max prefill chunk / HC wide / tree verify
scratch" (`:93`) and `solve_vram_tier` puts it in `fixed_bytes` before the KV/EC solve
(`:176-181`, `:217-285`). The design (section 4.2 step 1 and 3.4) requires Tree-16 verify frame,
HC wide scratch and QSA tree staging to be listed explicitly in the plan. Integration contract:

1. **Default OFF = zero.** With `NINFER_DF2_TREE16_CAL` unset (or policy not Ready), add 0 to
   `VramTierFacts::workspace_bytes`; no new field or allocation is emitted and chain/T1/T2 are
   byte-identical.
2. **Plan-time request.** When Tree-16 is enabled for the planned configuration (lanes <= 8,
   columns = `tree_cap` <= 16, FullCap), build the geometry from the model's startup facts
   (`tree16_qwen4_35b_state_geometry(planned_lanes, columns)` for the 35B pack; other packs pass
   their own layer/head/PLE geometry), call `plan = plan_tree16_state(geometry)`, and add
   `tree16_tier_request(plan).vram_workspace_bytes` to `VramTierFacts::workspace_bytes`
   (alongside prefill chunk, HC wide, graphs). It is fixed: never part of the KV/EC request.
3. **Grant only from headroom above the band.** Before committing the tree plan (or by a
   probe-solve without the tree scratch), require
   `headroom = capacity - fixed_without_tree - kv_device - ec_bytes - band_low` to satisfy
   `tree16_scratch_fits(plan, headroom)` (or `tree16_state_gate(Ready, plan, headroom) == Ready`).
   After the solve, verify the band was not lowered for the tree scratch:
   `!vram.reserve_lowered && vram.reserve_bytes >= kTierVramBandLowBytes` (1200 MiB; target
   1300 MiB). If fixed grew by the tree scratch and the solver had to lower the reserve (or the
   plan fell below the band), the tree plan is not grantable: remove the tree scratch, re-solve,
   and either run the chain path or reduce the planned lane/column plan to one that fits (e.g. C1
   8.83 MiB). Never silently shrink the band or steal from KV/EC floors to make tree verify fit.
4. **Runtime per-batch gate.** The one-time reservation covers the largest planned width/lane set.
   For each batch, build `runtime_plan = plan_tree16_state(geometry(active_rows, tree_cap))` and
   require `tree16_state_gate(tree16_verify_gate(...), runtime_plan, granted_tree_workspace_bytes)
   == Ready`; otherwise that batch (or lane) stays on the chain verifier (no 500). For reference
   with 16 MiB of granted tree headroom: C1 (8.83 MiB) is Ready, C8 (70.66 MiB) is BudgetBlocked.
5. **RAM / SSD requests are zero.** `Tree16TierRequest::host_ram_bytes = 0` and `ssd_bytes = 0`;
   `RamTierFacts` / `SsdTierFacts` need no new entry. Tree intermediates have no host-tier or
   SSD authority, and no fallback is permitted to make room (no pinned window, no KVSpillFile, no
   QSA host tier backing for temporary columns). Existing host-tier KV/QSA authority is untouched.
6. **Telemetry.** When the tree path is granted, log one structured line with lanes, columns,
   stack, copies, KV/GDN/PLE/total bytes, gate (`Ready` / `PolicyBlocked` / `BudgetBlocked` /
   `InvalidPlan`) and `tier=vram-only`; with the env off, emit nothing.

What not to do: do not charge tree scratch to KV/EC (it is fixed), do not let it lower the
[1200, 1300] MiB reserve or WDDM LOW 850 MiB, do not add host/SSD spill for tree state, and do not
enable by default before the attention/state/accept gates pass.

## 4. Landed device / host contracts

- `src/models/common/text_arch/execution/tree16_state.h` (new, 417 lines):
  - constants `kTree16MaxDfsStack = 3`, `kTree16StateCopies = 4`, `kTree16ScratchAlign = 256`
    (`:42-44`), 35B geometry constants (`:58-90`);
  - `tree16_dfs_stack_bound(columns)` (`:96`): 0 for <=2, 1 for 3-6, 2 for 7-14, 3 for 15-16;
  - `Tree16StateGeometry` (`:110`), `Tree16StatePlan` (`:122`), `plan_tree16_state` (`:167`),
    `tree16_qwen4_35b_state_geometry` (`:246`);
  - `Tree16DfsStep` (`:268`), `tree16_build_dfs_schedule` (`:274`): validates parent/root, decodes
    `ops[k]` (bits 0..4 node, bits 5..8 `rslot+1`, bits 9..12 `sslot+1`), returns the packer's
    peak stack, rejects malformed trees. The decode buffer is `strata::spec::TreePlan16::kMaxT`
    (32) because `pack_tree16_dfs_ops` zero-fills its full 32-slot array, not just T.
  - `Tree16GreedyAccept` (`:312`), `tree16_greedy_accept` (`:321`): validates T <= 16, root/parent/
    depth consistency; calls `walk_tree16_greedy(plan, active_T, target_tokens, path, emitted)`;
    fills `commit_positions[k] = base_position + depth[path[k]]` (== base + k).
  - `Tree16TierRequest` (`:350`), `tree16_tier_request` (`:361`), `tree16_scratch_fits` (`:378`),
    `Tree16StateGate` (`:383`), `tree16_state_gate` (`:390`), `tree16_state_gate_reason` (`:401`).
- `src/ops/dflash2/dflash2_tree16.cu`:
  - `df2_tree16_build_verify_frame_kernel` (`:499`) and `df2_tree16_build_verify_frame` (`:616`)
    take `int32_t* out_parent` (after `out_visible`, before `out_valid_nodes`); kernel writes
    `parent[u]` for live nodes and -1 for the anchor and tail;
  - `df2_tree16_accept_greedy_kernel` (`:544`) and `df2_tree16_accept_greedy` (`:642`): validates
    `1 <= active_T <= 16`, `active_T <= columns <= 16`, null pointers; walks children in ascending
    column order (first token match), emits `path[0..a]`, `emitted[0..a]`, accepted = a,
    licensed_count = a + 1, licensed_tokens[c] = emitted[c] for c <= a else 0; on invalid args
    writes accepted = -1, licensed_count = 0.
- `src/ops/dflash2/strata/kernels/dflash2.hpp`: updated frame declaration (`:161`) and
  `df2_tree16_accept_greedy` declaration (`:178`).
- `src/ops/dflash2/pack_drafter.h`: `Tree16VerifyFrameView` (`:99`) gains `parent` (`:106`).
  `pack_drafter.cu`: `vf_parent_` (`:290`), freed (`:572`), allocated `kMaxSequences * 16` I32
  (`:854`), passed by the builder (`:1392-1395`), exposed by `tree16_verify_frame` (`:1417`).
- `tests/ops/dflash2/test_tree16_state.cpp` (new, 615 lines): 35B budget constants and C1/C4/C8
  totals, offsets/alignment, layer-local and dense variants, narrow widths, zero host/SSD bytes;
  DFS schedule exhaustive over every increasing tree for T=1..8 (all 5,914 trees) plus 20,000
  random trees up to T=16 (chains, stars, heaps, uniform), replaying symbolic states to prove each
  node starts from its parent's post-state, visits every node once, and uses <= 3 saved slots;
  balanced-tree slot bounds (3 -> 1, 7 -> 2, 15 -> 3); greedy accept cases (branching path 0-2-5,
  rejected-sibling garbage ignored, root mismatch, sibling tie order, chain degeneration,
  active_T cap/16, commit positions) and 10,000 random parity checks against
  `walk_tree16_greedy`; policy/budget gate cases. Total 1,078,309 checks.
- `tests/ops/dflash2/tests.cmake`: registers `ninfer_tree16_state_test` (`ninfer_ops`).

## 5. Exact wiring list for the lead (text.cpp / attention / program)

`execution/text.cpp` and `hc.cpp` must not be edited by task-19 this round (task-29 prefill-opt
is editing them). The following is the merge list. Line numbers are at HEAD `27f7ba00d`.

### 5.1 Dense attention arm (non-indexed layers)

- `TextContext::attn_mix` (`execution/text.cpp:3462`); verify calls
  `ops::causal_softmax_attention` at `:3564` and `:3573`.
- Public contract `include/ninfer/ops/softmax_attention.h:114-151`: positions are contiguous
  device I32 [W,B], query column j attends `J=[0, positions[j,b]]`, and the op appends K/V at
  `positions[j,b]` into the persistent paged cache. Position-causal visibility lets equal-depth
  siblings read each other and makes two siblings overwrite the same cache slot.
- Needed: a masked variant (e.g. `causal_softmax_attention_masked`) consuming the tree frame:
  `ids`, `cache_positions` / `rope_positions`, the per-column `visible[u]` band, `valid_nodes`,
  and a column-addressed VRAM KV scratch region. Column u attends persistent keys with position
  `< base` plus scratch columns c where bit c is set in `visible[u]`; the tail columns repeat the
  last position, have band 0 and must produce exact zero; K/V of column u are written to scratch
  slot u (never to the persistent cache at `positions[u]`). The base position reads
  `frame.cache_positions[0]`; host code must not branch on T for graph capture (see 5.4).

### 5.2 QSA indexed arm

- `TextContext::mtp_qsa_attention` (`execution/text.cpp`): `ops::qsa_prepare` at `:1654`,
  `ops::qsa_sparse_gqa` at `:1714`. QSA streamed 4-token blocks have host-tier backing and VRAM
  slots (design 3.1).
- Needed: tree-aware prepare encoding the 16 columns into 4 temporary 4-token blocks per indexed
  layer in the VRAM KV scratch (column -> (block u/4, lane u%4)), and sparse GQA consuming the
  `visible[u]` band and non-monotone cache positions. The temporary blocks must not go to the
  persistent QSA slots or the host-tier backing during verify. `src/ops/softmax_attention/qsa/**`
  is outside task-19's write scope (task-28 owner); this is the largest remaining piece.

### 5.3 GDN verify and PLE

- GDN: `TextContext::gdn_mix` (`execution/text.cpp:3622`); verify calls
  `ops::gated_delta_net_replay_record` (`:3938`) and `ops::gated_delta_net_batch` (`:3949`) as a
  per-row chain over columns. Needed: a tree verify op (new, outside task-19 scope) taking the
  DFS schedule from `tree16_build_dfs_schedule` (or the device `ops` words from
  `pack_tree16_dfs_ops`; decode `node = op & 31`, `restore = ((op>>5)&15)-1`,
  `save = ((op>>9)&15)-1`), reading persistent state per layer read-only, running the working
  copy + 3 saved copies at `plan.gdn_offset_bytes` (4 copies/lane) and writing per-node hidden
  into the normal verify hidden tensors. After accept (`tree16_greedy_accept` / device
  `df2_tree16_accept_greedy`), fold `emitted[0..a]` (the accepted tokens) through each GDN layer
  from the persistent base state into the persistent destination slot (a+1 <= 16 tokens; reuses
  the layer-local working copy; no extra budget).
- PLE: `TextContext::target_verify_batch_impl` (`execution/text.cpp:2501`; PLE window
  `ple_->stage().begin` around `:2684`), `TextContext::ple_commit_verify` (`:2878`), and
  `target_accept` (`target_verification.cpp:88-93`, `commit_verify(frame.licensed_counts, ...)`).
  Needed: per-node ancestor histories (node u's 9-column history is the committed tail plus the
  root-to-u token path; use the same DFS restore/save schedule over the 4 history copies at
  `plan.ple_offset_bytes` = 589,824 B/lane for 35B) and per-node PLE computation; after accept,
  rebuild the accepted path's history from the tail + `emitted[0..a]` and commit only those path
  records. The current `licensed_counts` prefix commit (columns 0..a) is not the accepted path.
- `tree_penalty_rows` (`ops/dflash2/dflash2_tree16.h:232`) is the analogous ancestor-only
  contract for repeat/frequency penalty rows if sampling history is added later.

### 5.4 Frame, verify call and accept wiring (program layer)

- `TargetVerifyFrameView` (`program/execution_context.h:145`), `target_verify_forward` (`:197`),
  `target_accept` (`:199`), `DFlashDecodeIngress` / `DFlashDecodeState`
  (`program/round_buffers.h:127`, `:342`), `program/decode.cpp:2840-2865`, and
  `program/graphs.cpp:596-615` fill chain-shaped host metadata; `program/**` is outside task-19's
  write scope.
- `draft.cpp` (T16-C) already builds the per-lane frame after `select_tree16` (`:1429-1446`) and
  slices `target_rope_positions` per row (`draft.cpp:1526-1530`); `PackDrafter::tree16_verify_frame(row)`
  now returns ids, cache positions, rope positions, visible band, parent and device valid_nodes.
  The chain verify block at `draft.cpp:1904-1962` still feeds `verify_ids` / `target_positions`
  to `target_verify_forward` and `target_accept`; switching it is the lead's merge.
- Tree accept device call:
  `kernels::df2_tree16_accept_greedy(frame.ids, frame.parent, target_tokens, active_T = columns,
  columns, out_path, out_emitted, out_accepted, out_licensed_count, out_licensed_tokens, stream)`.
  Callers need target tokens for every column (greedy argmax of the target logits, at least
  [columns]); invalid args set accepted = -1 / licensed_count = 0 (treat as chain fallback or
  error). `out_licensed_tokens[c]` is the emitted token for c <= a and 0 afterwards.
- Accepted hidden gather: existing `ops::speculative_select_accepted_hidden`
  (`speculative_round.h:206-216`) is prefix-shaped; a tree version gathers the per-column hidden
  at `path[0..a]`, scatters into the continuation hidden store, then commits KV columns
  `path[0..a]` to persistent positions `base..base+a`, GDN path fold, PLE rebuild + commit.
- Gate: enter the tree verifier only when
  `tree16_verify_gate(env_on, all_rows_greedy, any_grammar_masked, plan_fits) == Ready` and
  `tree16_state_gate(policy, plan, headroom_above_band) == Ready`. Non-greedy rows, grammar-masked
  rows, too-wide plans, env off and budget-blocked batches stay on the chain verifier.

## 6. Remaining gaps / risks

- **Not wired to the hot path**: masked dense attention, tree-aware QSA prepare/GQA,
  column-addressed KV staging, GDN per-node replay, PLE per-node history, program-layer frame
  fields and accept path. The frame is built (T16-C) and now carries `parent`; the verify path
  still runs the chain. `target_verification.cpp` unchanged (no `PackDrafter` handle there).
- **Default OFF**: only the experimental plan/frame acquisition runs with
  `NINFER_DF2_TREE16_CAL=1`; nothing consumes the frame. With the env unset, none of the new
  code runs and chain/T1/T2 are bitwise unchanged.
- **FullCap only**: width is `min(16, T, room)`; no `choose_cal_tree16_T` / EV selector. The
  selector still runs with `p_in_top = 1.0` because the pack `linear_topk` head produces only
  top-16 scores (no `log_z_tail` producer); see T16-C doc section 5.
- **Non-greedy / grammar** stay on the chain verifier (`Tree16VerifyGate::NonGreedy` /
  `GrammarMasked`); no depth-keyed sampling history in `include/ninfer/ops/sampling.h`.
- **Host T mirror**: the frame's live node count is device I32 (`valid_nodes`); captured graph
  host staging needs a host mirror of T (readback once vs fixed `T = columns` with inert tail).
  The accept op is safe with `active_T = columns` because tail `parent = -1`; attention/GDN/PLE
  kernels should consume `valid_nodes` on device.
- **GDN path-fold cost**: commit re-runs `a+1 <= 16` accepted tokens per GDN layer; this is the
  price of the 4-copy layer-local budget (all-layer per-node staging would be ~257 MB/lane).
  KV layer-local reuse similarly requires re-deriving accepted KV; the default keeps 10 layers'
  KV columns (only 87,040 B/lane) and commits by column copy.
- **Budget provenance**: the 35B geometry (30 GDN + 10 QSA layers, GDN 16 key / 32 value heads,
  head dim 128, conv dim 4, PLE 128-word rows / 16 heads / 4 streams / 9 history) comes from the
  q4_lite port plan and the pack schema; the startup plan should feed the actual artifact's
  geometry into `Tree16StateGeometry` for other packs and re-derive the exact numbers rather than
  hardcoding the 35B constants.
- **Host/device parity**: `df2_tree16_accept_greedy` and the updated `df2_tree16_build_verify_frame`
  are compiled but not run on GPU here; the host reference of accept is tested against
  `walk_tree16_greedy`, and the frame builder's host reference was tested at T16-C.
- **A20 (chunk-4 0328 per-row non-finite `uint8_t nf_rows_`)**: still deferred, no consumer in
  ninfer (see T16-C doc section 6).

## 7. GPU validation / measurement suggestions (lead)

No GPU or project build was run in this task. Suggested validation once the lead builds:

1. **Build**: full ninja build (the new host test registers as `ninfer_tree16_state_test`), then
   `ctest -R tree16` to run all four Tree-16 host gates.
2. **Env off**: run a short greedy decode with `NINFER_DF2_TREE16_CAL` unset; confirm no `[tree16]`
   log line appears, no new allocation, and chain output is bit-identical to the baseline.
3. **Env on, probe**: `NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_PROBE=1`; capture the `[tree16]`
   allocator/tier line with `lanes`, `columns`, `stack`, `copies`, `kv/gdn/ple/total` bytes and the
   gate result. Expected incremental fixed VRAM at 16 columns: C1 8.83 MiB, C4 35.33 MiB, C8
   70.66 MiB (C8 = 5.44% of 1300 MiB); with narrower `tree_cap` the copies/blocks shrink per the
   table in section 2. Confirm `VramTierFacts::workspace_bytes` in the `[tier-plan]`/`[kv-plan]`
   output includes the same number and that free VRAM after graph capture stays >= 1200 MiB
   (`!reserve_lowered`, `reserve_bytes >= 1200 MiB`). If the extra fixed reservation lowers the
   band, the tree plan must fall back (smaller lanes/columns or chain), not the band.
4. **Allocation shape**: confirm scratch is allocated once (startup/plan) and reused across
   rounds; no per-round `cudaMalloc`/free, no host pinned arena, no new SSD file, no QSA host-tier
   backing writes for temporary columns. A quick `[tier]` delta between env off/on should equal the
   fixed request; RAM/SSD tier deltas must be 0.
5. **Device parity**: on a GPU, compare `df2_tree16_build_verify_frame` outputs against the host
   reference (`build_tree16_verify_frame`) for rows 7/14 and base/rope bases (including the tail
   with parent -1), and `df2_tree16_accept_greedy` against `tree16_greedy_accept` /
   `walk_tree16_greedy` on branching trees (root match/mismatch, sibling tie, active_T cap).
6. **After attention/GDN/PLE kernels land**: run a greedy prompt with tree verify enabled; accept
   the result only if (a) persistent KV/GDN/PLE state is hash-identical before and after verify
   (before commit), (b) only the accepted path's positions/tokens are committed (contiguous
   `base..base+a`; rejected siblings absent), (c) chain/T1/T2 outputs are bit-identical with the
   env off, and (d) free-VRAM telemetry stays in the band. Measure verify overhead against chain;
   C8 70.66 MiB is small relative to the band, so budget should rarely be the gate except under
   WDDM pressure.

## 8. Validation

No project build, no GPU/live run, no commit. Performed:

- `g++ 16.2.0 -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2
  tests/ops/dflash2/test_tree16_state.cpp` -> compile exit 0; run ->
  `tree16_state_test: OK (1078309 checks: budget + geometry + exhaustive/random DFS schedule +
  greedy accept vs walk + tier gate)`.
- MSVC 14.52 (`cl /std:c++17 /EHsc /O2 /W4`): new test compiles and passes; only the existing
  `getenv` C4996 warnings from `dflash2_tree16.h`. (MSVC's stack check caught the decode buffer
  size bug fixed in `tree16_build_dfs_schedule`: the packer's 32-slot zero-fill needed a 32-int
  buffer.)
- Existing host gates rebuilt and rerun: `test_tree16_plan.cpp` OK; `test_tree16_verify_frame.cpp`
  OK; `src/ops/dflash2/tree16_host_test.cpp` OK.
- `nvcc 13.5.37 -std=c++20 -arch=sm_89 -Xcompiler /w -c`:
  `dflash2_tree16.cu` exit 0 (261,842 B object); `pack_drafter.cu` exit 0 (600,766 B object;
  pre-existing unused-constant warnings only).
- `git diff --check` on tracked changes -> exit 0; new files checked for trailing whitespace and
  final newline.
- Not run (lead): full ninja build; GPU parity of `df2_tree16_build_verify_frame` /
  `df2_tree16_accept_greedy` against the host references; live probe; E2E parity/perf.

## 9. Files changed

- `src/models/common/text_arch/execution/tree16_state.h` (new, 417 lines).
- `tests/ops/dflash2/test_tree16_state.cpp` (new, 615 lines).
- `tests/ops/dflash2/tests.cmake` (register `ninfer_tree16_state_test`).
- `src/ops/dflash2/dflash2_tree16.cu` (frame `out_parent` + `df2_tree16_accept_greedy`).
- `src/ops/dflash2/strata/kernels/dflash2.hpp` (declarations + docs).
- `src/ops/dflash2/pack_drafter.h`, `src/ops/dflash2/pack_drafter.cu` (`parent` in frame view and
  per-lane buffer).
- `docs/maintainer/dflash2-tree16-t16d-state-budget.md` (new, this file).

Not touched this round: `src/models/common/text_arch/execution/draft.cpp`,
`execution/text.cpp`, `hc.cpp`, `program/speculative/target_verification.cpp`, `program/**`,
`src/ops/softmax_attention/qsa/**`, `gated_residual/**`, `model_instance.cpp`,
`controller_recipe.h`, build-win/release/live. Other tasks' concurrent working-tree changes were
left untouched. No commit.
