# DFlash2 Tree-16 task-41: dense-only gate completion and round-readiness contract

Date: 2026-12-31. Task `task-41` (wrap-up round 3). Baseline: ninfer HEAD `a9ba90b59` (clean tree;
previous rounds landed the dense-only gate, five tree device ops, greedy accept and host tests in
`24470494a`). Prior docs: `dflash2-tree16-t16c-verify-frame.md`,
`dflash2-tree16-t16d-state-budget.md`, `dflash2-tree16-t16e-dense-ops.md`.

## Summary

This round does **not** switch the tree verifier on end to end. It completes the model-capability
gate (GDN and PLE are explicit chain fallbacks) and adds a single host readiness/dispatch contract
that composes the policy gate with the VRAM state/budget gate. Both are host-only, tested, and
default OFF; no runtime path changed and chain/T1/T2 remain bitwise unchanged.

The honest status is that **no current pack is tree-verifiable**: every pack carries GDN
(`linear_attention_layers > 0`), the 35B also has QSA/indexed attention and PLE, so
`tree16_verify_gate` returns a non-Ready value for every model in the repository. `draft.cpp` still
leaves `TargetVerifyFrameView::tree_rows` empty; setting it before the tree forward exists would
pair a chain-verified rectangle with the tree walk and corrupt the output.

## 1. What landed

### 1.1 Gate: GDN and PLE explicit chain fallbacks (`execution/tree16_verify.h`)

`Tree16VerifyGate` gains:

- `GdnStateUnsupported` — no per-node GDN state replay/commit exists yet; the chain recurrence and
  conv only implement one row-chain per rectangle.
- `PleUnsupported` — no per-node PLE history/lookup; `PleStepWindow` hashes/records by column order,
  not by ancestor path.

`tree16_verify_gate(env_on, all_rows_greedy, any_grammar_masked, plan_fits,
indexed_attention_present = false, dense_kv_bf16_supported = true,
has_linear_attention_layers = false, has_ple = false)`. Order: env -> greedy -> grammar -> width ->
indexed -> KV storage -> GDN -> PLE -> Ready. The original four-argument callers remain valid; the
new parameters default to the permissive value. `tree16_verify_gate_reason` covers both new values.

### 1.2 Round-readiness contract (`execution/tree16_state.h`)

- `Tree16VerifyModelFacts`: `env_on`, `all_rows_greedy`, `any_grammar_masked`, `plan_fits`,
  `indexed_attention_present`, `dense_kv_bf16_supported`, `has_linear_attention_layers`, `has_ple`.
- `Tree16RoundReadiness { active, policy, state, reason }`.
- `tree16_round_readiness(facts, plan, headroom_above_band_bytes)`: runs `tree16_verify_gate`, then
  `tree16_state_gate(policy, plan, headroom)`. `active` is true only when both are Ready. `reason`
  is the first non-Ready gate's explanation (`GdnStateUnsupported` / `IndexedAttention` /
  `PleUnsupported` / `BudgetBlocked` / `PolicyBlocked` / ...). The intended caller is draft.cpp /
  the engine once per round: build `tree_rows`, bind the tree frame and reserve the state scratch
  only when `active` is true.

Host tests: `test_tree16_verify_frame.cpp` covers the two new gate values and precedence;
`test_tree16_state.cpp` adds `test_readiness` (dense-only greedy round ready within headroom,
default OFF, GDN/PLE/QSA/non-greedy/grammar exits, budget-blocked vs exact headroom, invalid plan).
Total state-test checks: 1,078,398.

## 2. Exact remaining wiring (why end-to-end is still out of reach in this round)

1. **Forward-side frame + binding (`draft.cpp`, `target_verification.cpp`, `text.h/.cpp`).**
   `TargetVerifyFrameView` only has `tree_rows` for the accept side. `target_verify_forward` needs
   per-row tree frame fields (`ids`, `cache_positions`, `rope_positions`, `visible`, `valid_nodes`,
   columns/T) so `target_verify_batch_impl` can bind them into `TextContext` (new scoped tree
   pointers) and the verify rectangle tensors (`verify_ids`, `verify_positions`,
   `target_rope_positions`, `valid_columns`) must be filled from the per-lane
   `PackDrafter::tree16_verify_frame(lane)` instead of `speculative_prepare_verify_inputs`.
   `draft.cpp` Finish must set `tree_rows` (one per row, lane from
   `state.host_ingress.active_lanes`) only when `tree16_round_readiness(...).active` is true.
2. **Masked dense attention wiring (`text.cpp::attn_mix`).** The verify arm still calls
   `ops::causal_softmax_attention` (position-causal, appends at `positions[j,b]`). Under a tree
   binding it must: stage K/V per row/layer into the column-addressed tree KV scratch
   (`df2_tree16_stage_kv_bf16`), skip the chain append, and call
   `df2_tree16_attention_masked_bf16` per row with the frame pointers, the layer's BF16 paged cache
   view and `kv_table_rows`. QSA is explicitly left on the chain (`IndexedAttention`).
3. **Tree KV scratch lifetime.** KV columns must survive from verify (forward) until accept (the
   commit happens after `target_accept`). `target_verify_batch_impl` calls `work_.reset()` at both
   ends, so `execution.work` cannot hold them. Options: (a) per-lane persistent scratch owned by
   `PackDrafter` (allocated only when tree is enabled, sized by
   `plan_tree16_state(...).total_scratch_bytes` or its KV region), (b) a new tensor in the round
   buffers. GDN/PLE scratch is layer-local and could be transient, but their kernels do not exist.
   `tree16_state.h` gives the exact bytes (C8 x 16 columns = 70.66 MiB total, KV region 696,320 B
   for the 35B rk4v4 geometry; dense BF16 variant as in the budget doc), RAM/SSD = 0, granted from
   the headroom above the [1200, 1300] MiB band, never by lowering the band.
4. **GDN per-node (`text.cpp::gdn_mix`) — the main blocker for every current pack.** The verify
   branch runs `gated_delta_net_replay_record` / `gated_delta_net_batch` and the chain
   conv/projection forms. Needed: a host schedule from `tree16_build_dfs_schedule` (host parent
   array, e.g. read back from `read_tree16_plan` before the pass), working + 3 saved copies of the
   conv and recurrent state (4 x 2,146,304 B per lane, layer-local; 8,585,216 B/lane), per-node
   single-token conv (`causal_conv1d_silu_split` on one column from the parent working state) and
   recurrence (`gated_delta_net` with explicit distinct `state_in`/`state_out` views), then the
   accepted-path fold (re-run `emitted[0..a]` through every GDN layer from the persistent base
   state into the persistent destination slot) at accept. None of this exists.
5. **PLE per-node + path commit (`execution/ple_layer.*`, `text.cpp`).** A tree-aware n-gram
   lookup/history (ancestor path, not column order) is missing; the host n-gram tail advance must
   follow `path`. The device history-commit op `df2_tree16_ple_commit_path` exists, but
   `PleTextStage`/`PleLayerRuntime` need a `commit_path(path, counts, slots)` API; the current tree
   accept branch deliberately throws when a PLE window is deferred.
6. **Accept commits.** `target_accept` already calls `df2_tree16_accept_greedy` and
   `df2_tree16_gather_hidden_bf16` when `tree_rows` is non-empty, then scatters the continuation
   hidden. Still missing: KV commit call (`df2_tree16_commit_kv_bf16`; needs the paged cache views,
   which `target_verification.cpp` does not have — call it from `draft.cpp` after `target_accept`
   using `state.text_cache`, or extend the frame), GDN fold commit and PLE path commit. Rejected
   nodes must leave no trace (the commit writes only path columns at `base..base+a`).
7. **Budget/allocation wiring.** `tree16_round_readiness` computes the decision but nothing
   allocates the scratch from the TierBudgetPlan/workspace yet; `plan_tree16_state` and
   `tree16_tier_request` (previous round) provide the exact VRAM-only request, host/SSD 0.

## 3. Validation

- `g++ 16.2.0 -std=c++17 -O2 -Wall -Wextra -I src -I src/ops/dflash2`:
  `test_tree16_state` OK (1,078,398 checks: budget + geometry + DFS schedule + greedy accept +
  tier gate + dense helpers + readiness); `test_tree16_verify_frame` OK (incl. GDN/PLE gate cases).
- MSVC 14.52 `cl /std:c++17 /EHsc /O2 /W4`: `test_tree16_state` compiles and passes (existing
  `getenv` C4996 warnings only).
- `git diff --check` exit 0. No GPU, no project build, no commit.

## 4. Files changed

- `src/models/common/text_arch/execution/tree16_verify.h` (GDN/PLE gate values + parameters).
- `src/models/common/text_arch/execution/tree16_state.h` (`Tree16VerifyModelFacts`,
  `Tree16RoundReadiness`, `tree16_round_readiness`).
- `tests/ops/dflash2/test_tree16_state.cpp` (readiness tests).
- `tests/ops/dflash2/test_tree16_verify_frame.cpp` (new gate cases).
- `docs/maintainer/dflash2-tree16-t41-wiring-status.md` (this file).

No other files were touched. `text.cpp`, `hc.cpp`, `draft.cpp`, `qsa_layer.cpp`, `program/**` and
the previously landed ops are unchanged this round; task-29/task-36 edits are intact.
