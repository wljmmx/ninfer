# DFlash2 Tree-16 T16-C: verify frame + attention visibility band

Date: 2026-12-31. Task `task-19` (T16-C..F; this pass: T16-C frame/mask data path + host gate,
T16-D..F gap report). Baseline: ninfer HEAD `a91bb9083` (includes T16-B from task-6).
Reference: Strata v0.2.47 `b2f155e9c` / `d539b6847`; earlier assessment:
`docs/maintainer/dflash2-tree16-v0247-port.md`.

## Summary

T16-C is implemented up to the boundary this task's write scope allows:

1. **Host verify-frame contract** (`execution/tree16_verify.h`, new): `Tree16VerifyFrame` with ids,
   `cache_positions = base + depth`, `rope_positions = rope_base + depth`, the per-column
   **visibility band** `visible[u] = strict ancestors of u | u`, inert-tail rules, a dense-mask
   helper, a host reference of the selector-slot form, and the greedy-only/FullCap
   `Tree16VerifyGate`.
2. **Device frame builder** (`ops/dflash2/dflash2_tree16.cu`, declaration in
   `ops/dflash2/strata/kernels/dflash2.hpp`): `df2_tree16_build_verify_frame` materialises the same
   frame for one row from the GPU selector's plan slots (`df2_select_tree16_calibrated` outputs).
3. **Per-lane frame storage in PackDrafter** (`ops/dflash2/pack_drafter.{h,cu}`): one frame per
   engine lane (`kMaxSequences`), built right after `select_tree16()` in
   `execution/draft.cpp` under the default-off `NINFER_DF2_TREE16_CAL` switch, retrievable with
   `PackDrafter::tree16_verify_frame(sequence)`.
4. **Host gate** (`tests/ops/dflash2/test_tree16_verify_frame.cpp`): chain degeneration, branching
   mask (equal-depth siblings share a position yet are invisible to each other, while a
   position-causal rule would leak them), non-monotone positions, 60 random selector plans
   (band == independent ancestor closure, transitivity, parity with
   `execution/speculative_tree.h::visibility_bits`), tail/clamp, selector-slot reference, policy
   gate.

**Not wired into the live verify call.** The frame is built but not read by the hot path: the
dense and indexed target-attention ops in ninfer derive visibility from positions alone and the KV
append is position-indexed, so consuming the band needs kernel/API changes outside task-19's write
scope (details below). The verified proposals therefore remain the chain drafts; with
`NINFER_DF2_TREE16_CAL` unset (default) none of the new code runs and chain/T1/T2 decoding is
bit-identical.

## 1. Frame contract (what a tree verify consumes)

`execution/tree16_verify.h`:

| Field | Meaning |
|---|---|
| `columns` | verify width the row asks for (1..16; the `[width]` slot, normally k+1). |
| `T` | live node count = the row's `valid_columns`; columns `[0, T)` are live. |
| `ids[u]` | token verified at node u, in best-first selector order (0 = anchor). |
| `cache_positions[u]` | `base_position + depth[u]`, **not monotone** in u: best-first admits a grandchild before a shallower sibling. |
| `rope_positions[u]` | `rope_base + depth[u]`; base is the row's `target_rope_positions[0]` (frontier + `rope_delta`). |
| `visible[u]` | bit c set iff column c is a strict ancestor of u or u itself (`anc_mask[u] | 1<<u`, masked to `T` bits). Committed context before `base_position` is outside the band and visible to every node. |
| tail `u >= T` | `ids = anchor`, positions repeat the last live position, `visible = 0` (inert; matches the causal op's tail contract: no cache mutation, exact-zero output). |

The band is authoritative. Two same-depth siblings have equal cache position, so a position-causal
rule (`key_pos <= query_pos`) would expose them to each other; the host gate demonstrates both
directions of this leak on a crafted tree (`test_branching_mask`). On a linear-chain plan the band
degenerates to the causal prefix `visible[u] = (1<<(u+1))-1`, equal to the existing chain mask, and
the frame matches `SpeculativeTree::visibility_bits` for the same parent array.

Builders:

- `build_tree16_verify_frame(plan, max_columns, base_position, base_rope_position)` — from a
  `strata::spec::TreePlan16`.
- `build_tree16_verify_frame_from_selector_slots(rows, slots, tok, parent, depth, anc_mask, reach,
  ...)` — host reference of the device builder (normalizes the selector's fixed slots with the
  sentinel predicate first; `tree16_plan_from_selector_slots` in `dflash2_tree16.h:426`).
- Device: `df2_tree16_build_verify_frame(...)` (`dflash2_tree16.cu:572`, kernel at `:499`), same
  admitted-node predicate (`parent[u] < u && depth[u] in [1, rows] && reach[u] > 0`, prefix-valid),
  scalar bases read from device I32 [1] pointers so it stays graph-capture-safe.

`PackDrafter::build_tree16_verify_frame(base_position, base_rope_position, max_columns, stream,
err)` (`pack_drafter.cu:1372`) is called from `propose_dflash2_pack_one` after a successful
`select_tree16` (`draft.cpp:1429-1446`) with the row's execution frontier and RoPE base; the frame is
stored per engine lane (`kMaxSequences` frames) and exposed by `tree16_verify_frame(sequence)`
(`pack_drafter.cu:1402`). `propose_dflash2_pack` now slices `target_rope_positions` to the row
(`draft.cpp:1526-1530`) so column 0 is the row's RoPE base. k is capped at 14 selector rows
(`kTree16MaxRows`), so real_columns = 15 stays on the chain path as in T16-B.

Policy gate (T16-E policy half, host-testable): `tree16_verify_gate(env_on, all_rows_greedy,
any_grammar_masked, plan_fits)` returns `EnvOff` / `NonGreedy` / `GrammarMasked` / `TooWide` /
`Ready`. Tree verify is **greedy-only**; non-greedy rows **explicitly exit** (stay on the chain
verifier) because ninfer's sampler has no depth-keyed exp-race/token-keyed Gumbel mode. Grammar-
masked rows also exit: per-node grammar state is not implemented. FullCap only (no EV width
palette). `Ready` is necessary, not sufficient: the attention/state path below is still missing, so
current callers keep the chain verifier even when the env is on.

## 2. Why the band is not yet consumed (T16-C remaining capability)

The frame is produced on device but the target verify still runs the chain rectangle
(`draft.cpp:1869-1967` builds `TargetVerifyFrameView` from `verify_ids`/`target_positions`; calls
`target_verify_forward` → `target_accept`). Remaining pieces, with evidence:

1. **Dense attention arm has no mask parameter.** `TextContext::attn_mix`
   (`execution/text.cpp:3457`, verify batch call at `:3559`) calls `ops::causal_softmax_attention`.
   Its public contract (`include/ninfer/ops/softmax_attention.h:111-158`) is position-causal:
   "for live column j<Vb with absolute position p=positions[j,b], query head h attends cache rows
   [0,p] … live positions are sequential". There is no per-(query,key) mask and sequential positions
   are required. Consuming `visible[u]` needs a masked variant of the dense causal-cache attention
   (`src/ops/softmax_attention/dense/causal_cache/**`) plus its API — `src/ops/softmax_attention/**`
   and `include/ninfer/ops/**` are outside task-19's write scope.
2. **QSA indexed arm is position/block based.** `TextContext::mtp_qsa_attention`
   (`execution/text.cpp:1585-1725`) calls `ops::qsa_prepare` and `ops::qsa_sparse_gqa` with
   `QsaBatchView{positions, valid, source_slots}`; QSA block selection/visibility assumes a causal
   position prefix. Tree-aware selection/attention would touch `src/ops/softmax_attention/qsa/**`,
   explicitly excluded from task-19.
3. **Verify frame/round buffers have no tree fields.** `TargetVerifyFrameView`
   (`program/execution_context.h:145-192`), `DFlashDecodeIngress`/`DFlashDecodeState`
   (`program/round_buffers.h:127-157,342-385`), `program/decode.cpp:2840-2865` and
   `program/graphs.cpp:596-615` build chain-shaped host metadata (`host_cache_positions` =
   frontier + min(column, extent), `host_valid_columns`, `target_rope_positions`). The tree frame
   lives only in PackDrafter per-lane buffers; Finish has no tensors for it and no host-side T
   mirror (T is on device via `valid_nodes`, so captured host staging would need a readback or a
   fixed-T convention). `program/**` is outside the write scope.

The device builder and per-lane storage are therefore ready for the next pass: a masked attention
op + tree frame tensors in the round state, then call `tree16_verify_frame(lane)` in Finish instead
of the chain ids/positions.

## 3. T16-D gaps (per-node state)

1. **KV is position-indexed.** `causal_softmax_attention` appends each column's K/V at
   `positions[j,b]` into the paged cache (`include/ninfer/ops/softmax_attention.h:121-145`); two
   same-depth siblings write the same slot and the last column wins. The repository already states
   this blocker (`execution/speculative_tree.h:28-41`). A tree verify needs column-addressed KV
   staging for the T columns and commit of only the accepted path's positions (or a
   column→slot overlay), in the attention/KV-append ops.
2. **GDN verify is a per-row chain.** `TextContext::gdn_mix` verify path
   (`execution/text.cpp:3729-3961`) uses `active_sequence_width_` columns as one sequence per row
   (`gated_delta_net_replay_record` / `gated_delta_net_batch`) with per-row state slots; siblings
   cannot fork from an ancestor's state. Needs per-node state: DFS save/restore with
   `pack_tree16_dfs_ops` (`ops/dflash2/dflash2_tree16.h:297`, peak stack <= 3 for T<=16) or a state
   snapshot per node, and a committed path fold (`licensed_counts` is currently a prefix length,
   `target_verification.cpp`/`speculative_round` accept contract).
3. **PLE is one lane per rectangle row with prefix commit.** `target_verify_batch_impl` stages one
   `PleStepWindow` per row (`execution/text.cpp:2627-2681`, host staging in `program/decode.cpp` /
   `graphs.cpp`), and `target_accept`/`commit_verify` advance by `licensed_counts` prefix columns.
   Tree nodes need per-node ancestor n-gram histories (a node's history is anchor + its ancestor
   path, not prior columns) and commit only along the accepted path; the history helper
   `tree_penalty_rows` (`dflash2_tree16.h:232`) is the analogous penalty contract.

## 4. T16-E gaps (accept / sampling)

- **Accept is prefix-shaped.** `speculative_accept_greedy_drafts` and
  `speculative_accept_sparse_drafts` (`include/ninfer/ops/speculative_round.h:102-184`) accept the
  longest available draft prefix; `speculative_prepare_verify_inputs` writes chain positions
  (`src/ops/kernel/speculative_round.cuh:100`). A tree needs a new prepare op (ids/positions/band
  from the tree frame) and a tree accept op that matches the target token against the children of
  the current node and emits the accepted path + correction (`walk_tree16_greedy`,
  `dflash2_tree16.h:263`), with per-node candidates/proposal_q `[16, T, batch]` instead of per
  column. `target_verification.cpp` is in scope and is the natural wrapper, but the kernels/round
  state are in `src/ops/kernel/speculative_round.cuh` and `program/**`.
- **Greedy-only.** Non-greedy needs depth-keyed exp-race sampling and per-node ancestor penalty
  history; ninfer's `ops::sample` has per-row `SamplingConfig`/token-count arrays and a
  `(seed, logical_position, purpose)` draw (`include/ninfer/ops/sampling.h:33-43,79-85`), no
  per-row history and no token-keyed Gumbel mode. The policy gate returns `NonGreedy` (explicit
  chain fallback) until that exists. Grammar masks likewise exit (`GrammarMasked`).

## 5. T16-F gaps (width / EV / defaults)

- **FullCap only.** `choose_cal_tree16_T` / `Rtx30SpecSelector` have no ninfer equivalent (only the
  `draft_conf` prefix truncation, `draft.cpp:1495-1497`). Width is `tree_cap = min(16, T, room)`
  i.e. the frame's `columns = k+1`.
- **`log_z_tail` producer missing.** The selector kernel accepts `log_z_tail` (mass scaling by
  `P(top-16)`) but the pack's default `linear_topk` head returns only top-16 scores
  (`draft.cpp:1347-1348`); the selector therefore runs with `p_in_top = 1.0`. The `df2_topk`
  reference arm has full logits and could produce a tail logsumexp; needed before trusting the
  calibrated probabilities.
- **Default stays OFF.** `NINFER_DF2_TREE16_CAL` (alias `STRATA_DF2_TREE16_CAL`) gates plan +
  frame acquisition; verify is still chain regardless. A future default-ON (Strata `d539b6847`:
  q4_lite, sm_86/sm_89, >=20 GiB, non-`defaults026`, never sm_120) must be emitted from
  `controller_recipe.h`/`model_instance.cpp` by the lead after the masked-attention/state/accept
  gates pass. Those files are outside task-19's scope and were not touched.

## 6. chunk-4 0328 A20 (per-row non-finite guard) — not ported

Strata `f9d15a26f` replaces the 32-bit `nf_mask_` with `uint8_t nf_rows_[kVerifyMaxT]` inside
`Verifier` and feeds it from a device flag plane (`h_nf_`) and `STRATA_NAN_INJECT`. ninfer's
`target_verification.cpp` is only the verify/accept wrapper: there is no `nf_mask_`, no device
non-finite flag plane, no `nonfinite_in()` consumer in serve, and no logits scan. Adding
`uint8_t nf_rows_[16]` there alone would be dead state without a scan and a serve decision; the
logits live in `TextContext::target_verify_batch_impl` (`execution/text.cpp:2707-2722`), where a
guard would need a readback/sync and a policy for what to do with a flagged row. Deferred until a
consumer exists (e.g., tree-node logit diagnostics); noted here as the accurate gap rather than
adding an unwired field.

## 7. Files changed

- `src/models/common/text_arch/execution/tree16_verify.h` (new): frame contract, host builder,
  selector-slot reference, visibility helpers, dense mask, `Tree16VerifyGate`.
- `src/ops/dflash2/dflash2_tree16.cu`: `df2_tree16_build_verify_frame_kernel` (`:499`) and
  `df2_tree16_build_verify_frame` (`:572`).
- `src/ops/dflash2/strata/kernels/dflash2.hpp`: declaration (`:160`).
- `src/ops/dflash2/pack_drafter.h`: `Tree16VerifyFrameView` (`:96`), `build_tree16_verify_frame`
  (`:207`), `tree16_verify_frame` (`:212`).
- `src/ops/dflash2/pack_drafter.cu`: per-lane frame buffers (`:286`, alloc `:848`), builder
  (`:1372`), accessor (`:1402`).
- `src/models/common/text_arch/execution/draft.cpp`: T16-C frame build after `select_tree16`
  (`:1428-1445`), per-row `target_rope_positions` slice (`:1525-1529`).
- `tests/ops/dflash2/test_tree16_verify_frame.cpp` (new).
- `docs/maintainer/dflash2-tree16-t16c-verify-frame.md` (new, this file).
- Not touched: `controller_recipe.h`, `model_instance.cpp`, `src/ops/softmax_attention/qsa/**`,
  `src/ops/gated_residual/**`, `program/**`, build-win/release/live. `target_verification.cpp`
  unchanged (A20 deferred; verify/accept wrapper still chain-only). Other tasks' concurrent edits
  in the working tree (`qsa`, `qwen3_8_flash`, `host_arena_budget`, `model_instance`) are untouched.

## 8. Validation

Performed (no project build, no GPU, no live server):

- `g++ 16.2.0 -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2
  tests/ops/dflash2/test_tree16_verify_frame.cpp` → compile exit 0; run →
  `tree16_verify_frame_test: OK (chain + branching mask + non-monotone positions + random bands +
  SpeculativeTree parity + tail/clamp + slots ref + gate)`.
- Existing host gates recompiled and rerun: `test_tree16_plan.cpp` OK; `tree16_host_test.cpp` OK.
- MSVC 14.52 (`cl /std:c++17 /EHsc /O2 /W4`): `test_tree16_verify_frame.cpp` compiles and passes
  (only the existing `getenv` C4996 warnings).
- `nvcc 13.5.37 -std=c++20 -arch=sm_89 -c` (project CUDA standard):
  `dflash2_tree16.cu` exit 0; `pack_drafter.cu` exit 0 (pre-existing unused-constant warnings only).
- Single-TU MSVC compile of `draft.cpp` with the project flags from
  `build-win/compile_commands.json` (`-std:c++latest`, same include set, output in temp) → exit 0.
- `git diff --check` on tracked changes → exit 0; new files scanned for trailing whitespace.

Not run (lead): full ninja build, GPU device parity of `df2_tree16_build_verify_frame` against the
host builder (BF16/Q4 selector plan, rows 7/14, base/rope bases, tail), live probe with
`NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_PROBE=1`, E2E parity/perf.

## 9. Next steps for the lead / next task

1. Add tree frame tensors (ids/positions/rope/visible/valid_columns) to `DFlashDecodeState` +
   round buffers or keep them in PackDrafter and pass a `Tree16VerifyFrameView` through a new
   `target_verify_forward_tree` overload; decide the host-side T mirror for captured graphs
   (readback vs. fixed `T = columns`).
2. Implement the masked attention op(s): dense `causal_softmax_attention` variant consuming
   `visible[u]` + column-addressed KV staging, and the QSA indexed equivalent (qsa is excluded for
   this task). This is the largest remaining piece.
3. T16-D: GDN per-node replay/snapshot using `pack_tree16_dfs_ops`; PLE per-node ancestor history
   and accepted-path commit.
4. T16-E: tree prepare + greedy accept ops (`walk_tree16_greedy`); keep non-greedy explicitly on
   the chain verifier (`tree16_verify_gate`).
5. T16-F: FullCap first; then `log_z_tail` producer, EV width selector, and only then a default-ON
   recipe knob (sm_86/sm_89 >= 20 GiB q4_lite pack, not sm_120).
