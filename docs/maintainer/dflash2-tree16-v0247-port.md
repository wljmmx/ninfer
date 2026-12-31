# DFlash2 Tree-16 (Strata v0.2.47): assessment and port plan

Date: 2026-12-31. Task: `task-4` (evaluate and, as far as safely possible, port Strata v0.2.47 DFlash2
Tree-16 speculative verification).

References:

- Strata checkout `H:\TeleAgentWorks\.temp\strata-official`, tag `v0.2.47` = `03bfd7fa6`.
- `b2f155e9c` "dflash2(q4_lite): calibrated Tree-16 selector and GPU exp-race tree verification
  (#12062)" (9 files, 1530 insertions, 58 deletions).
- `d539b6847` "cuda/defaults(q4_lite): ... 0-env default-ON Tree-16 on >=20GB sm_86/sm_89" (of which
  only the `nv_defaults.cpp` / `nv_defaults_test.cpp` hunks concern Tree-16).
- ninfer checkout `H:\TeleAgentWorks\ninfer-4090-port\ninfer`, base `3c2fbba66`.

## Summary

**What landed in this pass (complete, self-contained, not wired into the engine):**

1. `src/ops/dflash2/dflash2_tree16.h` - host-side port of Strata's Tree-16 reference: calibrated
   best-first selector, `TreePlan16`, ancestor-path penalty rows, greedy tree walk, heavy-child-last
   DFS state-replay op packer, and the server/CLI width policy. Header-only, no device types.
2. `src/ops/dflash2/dflash2_tree16.cu` + declaration in
   `src/ops/dflash2/strata/kernels/dflash2.hpp` + `sources.cmake` entry - the GPU calibrated
   probability-lattice builder and exact best-first selector (`df2_select_tree16_calibrated`). It
   lives in its own translation unit so the vendored `dflash2_kernels.cu` (Strata engine 0.1.79)
   stays verbatim.
3. `src/ops/dflash2/tree16_host_test.cpp` - standalone host test (not in CMake) that compiles with
   g++ and passes: selector invariants, exact optimality against an independent full-tree knapsack
   DP, linear degeneration, `row_alpha`, penalty rows, tree walk, 10,000 random DFS op packs, the
   width policy matrix, and softmax/env edge cases.

**What did not land: the tree verification itself.** ninfer's speculative verify is a chain/rectangle
(`speculative_prepare_verify_inputs` writes positions `base + min(j, extent)`), and its accept,
sampler, graph, and buffer layers all encode that rectangle. A Tree-16 verify needs per-node KV and
recurrent-state addressing, an ancestor-visibility attention mask, per-node sampling history /
depth-keyed RNG, and a tree-shaped accept op. Those changes live in files this task must not touch
(and in shared verify code that does not exist yet). Making them speculatively would have been an
unreviewable half-port. The accurate split and exit gates are below.

Nothing in the engine calls the new code yet, so single-token, MTP and stock DFlash2 chain behavior
are unchanged by construction. No default was flipped. `target_verification.cpp` was not modified: it
is the thin wrapper over `target_verify_batch`/`speculative_accept_*`, and there is no tree-shaped
frame for it to pass yet.

## 1. What Strata b2f155e9c does, in one paragraph

Strata's DFlash2 drafter already had a Tree-16 selector (`df2_select_tree16`) that builds a rooted
tree of up to 16 nodes from the selector's per-row top-16 candidates. `b2f155e9c` adds a *calibrated*
variant:

- a new two-kernel GPU selector (`df2_select_tree16_calibrated`): a multi-CTA probability lattice
  (`df2_build_prob_lattice_kernel`) followed by an exact best-first expansion
  (`df2_select_tree16_from_lattice_kernel`). Transition scores are
  `unary + beta * <pred[prev], hp[row]> * succ[tok]` with `beta0` for row 0 and `beta_deep` for
  deeper rows, softmaxed at `1/tau`, optionally scaled by the top-16 tail mass `P(top-16)` from
  `log_z_tail`;
- host reference `select_tree16_calibrated_host`, ancestor-path `tree_penalty_rows`, width-policy
  helpers, and a matching unit test;
- `verify.cpp`: per-node sampled verification with depth-keyed RNG counters (`pos0 + depth[u]`) and
  per-node ancestor penalty histories; greedy rounds still take the tree argmax path;
- `generate.cpp` (CLI + serve): enable the calibrated selector, gate non-greedy requests through
  `gumbel` sampling, pick the verified width `T` by an expected-value selector (`choose_cal_tree16_T`
  over buckets `{2,3,4,6,8,12,16}`), and select width policy by `--draft-conf` mode.

`d539b6847` then emits `STRATA_DF2_TREE16_CAL=1` by default in `nv_default_env` for `STRATA_Q4_LITE`
builds on Ampere/Ada cards with >= 20 GiB when the non-`defaults026` profile is active; sm_120 and
smaller-VRAM cards stay on linear DFlash2. That commit also contains unrelated sm120 changes.

## 2. What was implemented (this pass)

### 2.1 `src/ops/dflash2/dflash2_tree16.h`

Port of the Tree-16 subset of Strata v0.2.47 `engine/include/strata/spec/ubtree.hpp`, in
`namespace strata::spec` and text-identical where it matters:

| Symbol | Origin | Purpose |
|---|---|---|
| `Df2Tree16CalParams` | b2f155e9c | `tau=1.5, beta0=0.5, beta_deep=0.5, gamma=1.0` |
| `df2_tree16_cal_env_truthy` / `df2_tree16_cal_enabled` | b2f155e9c | env parsing; reads `NINFER_DF2_TREE16_CAL` first, then upstream `STRATA_DF2_TREE16_CAL` as alias; default off |
| `cpu_df2_softmax_row16` | b2f155e9c | temperature softmax over a row's 16 candidates, invalid tok / non-finite score filtered |
| `TreePlan16` | pre-existing upstream, required by the selector | `T, tok[], parent[], depth[], anc_mask[], reach[], draft_p[]`, `is_linear_prefix` |
| `select_tree16_calibrated_host` | b2f155e9c | exact best-first reference over a precomputed score lattice, optional `row_alpha` |
| `tree_penalty_rows` | b2f155e9c | per-node ancestor-path penalty history, zero sibling leakage |
| `walk_tree16_greedy` | pre-existing upstream, required by verify ordering | follows verified target tokens down the tree; returns accepted path + emitted tokens |
| `pack_tree16_dfs_ops` | pre-existing upstream, needed for recurrent-state replay | heavy-child-last DFS schedule, peak stack <= 3 for T <= 16 |
| `Tree16WidthPolicy`, `select_tree16_width_policy`, `cal_tree16_server_ev_enabled` | b2f155e9c | server/CLI width policy table |

Contract details worth keeping when the engine starts calling it:

- A node at depth `d >= 1` carries a token from candidate row `d - 1`; its children come from row
  `d` with transition probabilities keyed by the node's candidate index in row `d - 1`. Depth 0 is
  the anchor.
- Expansion is single best-first: at each step the frontier edge with the largest
  `reach[u] * gamma * p(child | row, predecessor)` is taken. Ties: lower node index, then lower
  token id, then lower candidate index.
- `T` is anchor + selected nodes (<= `max_nodes`, clamped to [2, 16]); `rows` is clamped to [1, 14].
- `reach[u]` is the product of conditional probabilities along the path and is non-increasing in
  expansion order. That is what makes any prefix `{0..t-1}` a prefix-optimal subtree.
- Best-first order is not breadth-first: a depth-2 node can be admitted before another depth-1
  candidate. Any verifier that assumes non-decreasing depth by column (see 3.2/3.3) is wrong for
  this plan.

### 2.2 GPU selector (`dflash2_tree16.cu`, declaration in `strata/kernels/dflash2.hpp`, `sources.cmake`)

`strata::kernels::df2_select_tree16_calibrated(...)` is the upstream signature (with default
`cb_q4 = false`, `log_z_tail = nullptr`). It reimplements the two upstream kernels adapted to
ninfer's vendored tree:

- `df2_build_prob_lattice_kernel<Q4>`: one CTA per row, 512 threads; BF16 and ggml Q4_0 codebooks;
  exact `beta0` / `beta_deep`; optional `log_z_tail` mass scaling; output lattice row 0 at
  `[0..15]`, row `r >= 1` at `[(r*16 + p)*16 + c]`.
- `df2_select_tree16_from_lattice_kernel`: single-CTA 512-thread best-first selector, tie-breaks
  matching the host reference. Invalid slots carry `depth = rows`, `reach = 0`, `parent = 0`,
  `tok = anchor`; callers must count valid nodes by `reach > 0` (upstream `Dflash2Drafter::last_tree16`
  publishes the whole `kWindowMaxT` and gates with `depth`/`reach` in practice).
- Validation matches upstream: `rank == 256`, `rows in [1, 14]`, non-null lattice. The lattice
  scratch is `rows * 256` floats (14 KiB for rows=14).

Why its own `.cu`: the vendored `dflash2_kernels.cu` is explicitly "engine 0.1.79 verbatim"
(`sources.cmake` header comment) and does not contain even the pre-b2f155e9c helpers
(`df2_select_tree16`, `df2_t16_*`). Keeping the port in `dflash2_tree16.cu` avoids editing the
vendored file and keeps the new symbols in the same `strata::kernels` namespace. `sources.cmake`
compiles it into `ninfer_ops`; no symbol is referenced yet, so there is no codegen/runtime effect.

Known limitations of the ported selector (upstream behavior, not bugs):

- `rows <= 14` is a hard contract. ninfer's pack drafter allows `k = 1..15` draft columns
  (`kBlockRowsMax - 1`, `pack_drafter.h:64`, `round_buffers.h:21-22`). A tree-mode call must clamp to
  14 candidate rows; a 15-row chain is not expressible as a Tree-16 selector input.
- No `log_z_tail` producer exists in ninfer today. Without it the kernel uses `p_in_top = 1.0`
  (the top-16 mass is treated as the whole vocabulary). The reference `df2_topk` path has full
  logits and could produce `log_z_tail = logsumexp(tail)`; the default fast path
  (`ops::linear_topk` at `draft.cpp:1347-1348`, then `drafter->select` at `draft.cpp:1353-1359`)
returns only top-16 scores, so it cannot. This is a
  calibration-fidelity gap to resolve before trusting the reported gains.
- No test was compiled into the build; the `.cu` was syntax-checked standalone (see section 7).

## 3. Why the full Tree-16 verification is not a one-pass port

The selector is the easy part. ninfer's verify stack is built around a *rectangular chain* of
`width x batch` columns, and a tree breaks four independent invariants of that stack.

### 3.1 Drafter is chain-only and vendored at Strata 0.1.79

- `PackDrafter::select` (`pack_drafter.cu:1167-1216`) runs `kernels::df2_select` and copies the
  walked token ids into `drafts`. `df2_select` (`dflash2_kernels.cu:2382-2406`) is the left-to-right
  argmax walk (`select_kernel` / `select_pair_kernel` → `select_walk_kernel`,
  `dflash2_kernels.cu:1789-1916`); the per-column proposal `proposal_q` is a one-hot at each pick
  (`proposal_q_kernel`, `pack_drafter.cu:1206-1209`).
- It cannot emit a `TreePlan16`, and the vendored code has none of Strata's `tree16_mode_`,
  `last_tree16`, `df2_select_tree16` or `record_block` tree branching. `b2f155e9c` is a delta on
  top of that missing base, not a standalone patch.

### 3.2 Verify inputs and attention are chain/rectangle-shaped

- `speculative_prepare_verify_inputs_kernel` (`src/ops/kernel/speculative_round.cuh:84-101`) writes
  `verify_ids[j,row] = j==0 ? anchor : drafts[j-1,row]` and
  `positions[off] = base_positions[row] + min(j, extent)`. There is no tree variant.
- The verify rectangle is `[width, batch]` with one `valid_columns[batch]`, one `kv_table_rows[batch]`
  and per-row state slots (`TargetVerifyFrameView`, `execution_context.h:145-192`). Every column of a
  row shares that row's KV table row and position progression.
- Attention geometry for the verify derives `base_pos = positions[0]` and
  `window = positions[last] + 1` and uses a causal triangle over columns (the engine's own
  `speculative_tree.h:95-100` documents this). A tree needs per-column position `base + depth[u]`
  (not monotone in best-first order) and a visibility row `anc_mask[u] | (1u << u)` over the T
  columns; two siblings at the same depth must not read each other. `TargetVerifyFrameView.row_masks`
  are *sampling grammar* masks, not attention masks.
- QSA host-metadata mirrors are `[width * batch]` arrays in flat column order
  (`draft.cpp:1804-1815`, `execution_context.h:179-185`), and the captured verify body consumes
  `draft_window + 1` columns (`graphs.cpp:1052-1069`). Both assume one linear progression per row.
- `speculative_tree.h` already states the blocker in this repo's own words: a sibling at the same
  depth collides in the position-indexed KV append, so "until then the chain is the only shape this
  cache can verify" (`speculative_tree.h:26-41`). Its only consumer is a unit test
  (`tests/models/qwen3_5/test_speculative_tree.cpp`); the production tree path was never wired.

### 3.3 KV / recurrent state / PLE per node

- ninfer's KV append is position-addressed: two siblings at the same depth write the same slot
  (see `speculative_tree.h:30-36` for the exact kernel citation). A tree verify must stage K/V per
  column (column-addressed window) and commit only the accepted path's positions, or roll back the
  rejected sibling. Strata's verifier has its own tree-addressed staging and `run_tree16` /
  `commit_tree16` entry points (`verify.cpp`); ninfer's verifier has no equivalent.
- Linear attention (GDN) is recorded/replayed per verify row (`GdnReplayRecords`,
  `TargetVerifyFrameView.replay_records`, `target_verify_forward`). A tree needs per-node state:
  Strata uses a heavy-child-last DFS with a small state stack (the ported `pack_tree16_dfs_ops`,
  peak <= 3 for T <= 16) so siblings do not share a mutated state. ninfer's replay records are
  indexed by the rectangle row and the commit expects per-row `licensed_counts`; both need a tree
  analogue.
- PLE has one lane per verify row and commits the accepted prefix (`licensed_counts`) into the
  nine-column history (`target_verification.cpp`, `ple_window`/`commit_verify`). A tree needs a lane
  per node whose n-gram history is the ancestor path; the prefix-prefix assumption is wrong for
  branch nodes.

### 3.4 Sampler and accept

- ninfer's sampler (`include/ninfer/ops/sampling.h:33-43, 79-85`) is a per-row configuration with a
  full-vocabulary `token_counts` pointer for frequency/presence penalties, a per-row `seed`, and a
  counter-based draw keyed by `(seed, logical_position, purpose)`. There is no per-row history
  array, no Gumbel/exponential-race mode, and no token-keyed draw.
- Strata's non-greedy tree verifier relies on *depth-keyed exp-race* sampling: each node gets
  `counter = pos0 + depth[u]` and its own ancestor history (`tree_penalty_rows`), and `gumbel` makes
  the sampled token at a node depend only on that node's logits and the RNG at its depth, so the
  accepted path reproduces sequential T=1 sampling. ninfer's top-k-sort-then-one-uniform-draw
  sampler does not have that property: siblings sharing a depth would consume draws from the same
  RNG key in different candidate orders. Greedy tree verification is unaffected (per-node argmax +
  `walk_tree16_greedy`), which is why a greedy-first integration is the sane first milestone.
- Accept is prefix-shaped: `speculative_accept_greedy_drafts` and `speculative_accept_sparse_drafts`
  accept "the longest available draft prefix" per row (`include/ninfer/ops/speculative_round.h:102-138,
  152-184`), with per-column candidate/proposal tensors `[16, columns, batch]` and `licensed_counts`.
  Tree accept needs child matching against the target token at each visited node, a per-node
  candidate/proposal layout, and stochastic branch logic using `draft_p`. This is a new op, not a
  tweak.

### 3.5 Width / EV control and defaults

- Strata's calibrated width `choose_cal_tree16_T` uses `Rtx30SpecSelector` (expected-value rates over
  `{2,3,4,6,8,12,16}` with hysteresis, `generate.cpp`) and the unified `Tree16WidthPolicy`. ninfer has
  no DFlash2 expected-value width selector; the pack path only truncates by `draft_conf`
  (`speculative_draft_conf_extent`, `draft.cpp:1418-1421`), which is a probability threshold on the
  chain, not an EV over tree sizes. Initial tree integration can use `FullCap` (= min(tree cap, T));
  calibrated EV is a separate task.
- Defaults: Strata's `STRATA_DF2_TREE16_CAL` default-ON is emitted inside `#ifdef STRATA_Q4_LITE` for
  Ampere/Ada (`nv_defaults.cpp`, `main_vram_bytes >= 20 GiB`, non-`defaults026`) and deliberately not
  for sm_120. ninfer has no `STRATA_Q4_LITE` build define and its defaults live in
  `src/core/controller_recipe.h` + recipe profiles. The env is therefore **opt-in only** here.

## 4. Prior measurements in this repo (why to re-test, not to assume)

`docs/maintainer/dflash.md:274-330` records a 2026-11-16 closure of the branched-verify line on the
v5_e2 DFlash2 artifact: chain 2.241 tokens/round at 8.00 nodes / 9.23 tok/s vs +1 branch 2.690 at
14.83 nodes / 7.61 tok/s (0.824x); the break-even conditions were `P(top-2 | top-1 missed) >= 0.203`
(measured 0.141) or per-node cost <= 0.0117 s (measured 0.0162 s). `dflash.md:721-780` prices
threshold trees and rejects them (ceiling 38.25% acceptance; best gated shape 0.85x
tokens-per-unit-work).

That closure does not contradict Strata's new numbers, and it does not prove they transfer:

- Strata's commit cites +20.6% on RTX 3090 (sm_86) and +17.3% on RTX 4090 (sm_89) with "lossless
  parity", using the calibrated selector (`tau`, per-row `beta`, tail-mass alpha), the GPU exp-race
  tree verifier, and the EV width palette. ninfer's pricing used an uncalibrated ancestor-conditioned
  lattice and a simulated acceptance upper bound on a different runtime/artifact.
- The ninfer artifact's candidate recall ceiling (`P(top-16 contains target argmax) = 0.537`) is a
  property of the draft head, not of the shape; a selector that ranks candidates better or a
  calibrated transition model can move the tree's hit rate without moving that ceiling. The numbers
  must be re-measured on ninfer's box/artifact (4090, q4_lite pack) before any default.
- ninfer's cost side is different: per-node cost was 0.0162 s because each verify column pulls its
  own MoE experts. A 16-node tree's route union grows with nodes; the GPU exp-race verify's cost and
  the expert-union cost are the two quantities the EV palette was designed around.

The q4_lite port plan (`docs/maintainer/qwen4-35b-q4lite-port-plan.md:45`) already listed "tree
verify" as a Qwen4 DFlash2 work item (Q4-60..66); this document makes the remaining split concrete.

## 5. Port plan (split into reviewable changes)

Each step must keep the chain path bit-identical when the tree switch is off. Suggested order and
exit gates:

### T16-A (done, this task): selector + host ordering contract

- Files: `src/ops/dflash2/dflash2_tree16.h`, `src/ops/dflash2/dflash2_tree16.cu`,
  `src/ops/dflash2/strata/kernels/dflash2.hpp`, `src/ops/dflash2/sources.cmake`,
  `src/ops/dflash2/tree16_host_test.cpp`.
- Exit gate (met here): host test green; `nvcc -std=c++17 -arch=sm_89 -c` clean.
- Still to do on the GPU side: a device parity test (port of Strata
  `engine/tests/cuda/tree_verify_parity.cpp`, the `[calibrated df2_select_tree16_calibrated parity]`
  block): BF16 and Q4_0 codebooks, rows 7 and 14, with/without `log_z_tail`, comparing tok / parent /
  depth / anc and reach (<=1e-5) against `select_tree16_calibrated_host`. This requires a GPU run and
  was not executed in this task.

### T16-B: drafter emits a tree (owner: dflash2 / draft integration)

- `PackDrafter` (in `src/ops/dflash2/`, addable without touching `draft.cpp` yet): add device scratch
  `tree_lattice_` (`14 * 256` floats) and host-visible outputs for 16 nodes (tok/parent/depth/anc/
  reach), plus a `select_tree16(...)` entry point alongside `select(...)`, gated by
  `df2_tree16_cal_enabled()` and only when `real_columns <= 14`.
- Reuse the existing layout conversion: `select()` already turns the column-major top-k outputs into
  row-major `unary_rows_`/`unary_tok_rows_` (`pack_drafter.cu:1185-1193`); row-major callers pass the
  rows through. Feed `i.hsel_`, the unary/tok rows, the `candidate_selector.{predecessor,successor}_codebook`
  blobs (Q4_0 or BF16 as today, `pack_drafter.cu:1194-1200`), `anchor_tok`, `rows = k`,
  `max_nodes = min(16, window)`, default `Df2Tree16CalParams`, and the new lattice/output buffers.
- Produce the `log_z_tail` vector from whichever head produced the top-16: the reference
  `df2_topk` path has full logits; the `linear_topk` path does not, so either compute a tail
  logsumexp in `linear_topk` or accept `p_in_top = 1` explicitly (document the difference).
- `draft.cpp` (outside this task's scope) then chooses `select_tree16` vs `select` under the env and
  publishes the plan to the round frame. Until T16-C/D exist, the plan cannot be verified, so this
  step should stay off by default.

### T16-C: tree-shaped verify frame and attention (owner: verify/graphs)

- New op family beside `speculative_prepare_verify_inputs`:
  `speculative_prepare_tree_verify_inputs` producing per-column `ids = [anchor, tree.tok[1..T-1]]`,
  `positions = base + depth[u]`, `rope_positions` from depth, and a per-column ancestor visibility
  band `anc_mask[u] | (1u << u)` over T <= 16 columns. `valid_columns` becomes a per-row node count;
  `kv_table_rows`/state slots stay per request row.
- Attention: the verify envelope must carry the visibility band (or a per-column `visible[16]` row
  set) instead of a causal triangle, including the QSA top-k/host-metadata path (the tree changes
  which earlier columns a row may read, and `pos0 + depth` differs per node). This touches
  attention ops and `execution/text.cpp`'s `target_verify_batch_impl`, not just wrappers.
- Buffers: `round_buffers.h` (width currently `kDFlashDecodeMaximumDrafts + 1 = 16`), workspace
  capacity, `TargetVerifyFrameView` host mirrors, and graph capture variants. A tree of T nodes
  needs `T` rows; per row Q/K/V and hidden/logits buffers are the same width-16 family, but the
  metadata layout is column-ordered by node, not `[depth, position]`.

### T16-D: per-node state (owner: verify/GDN/PLE)

- KV: column-addressed staging for the verify window, committed along the accepted path only. A
  position-indexed append cannot hold two same-depth siblings (explicit blocker in
  `speculative_tree.h:26-41`).
- GDN: drive the per-node replay with `pack_tree16_dfs_ops` (save/restore stack <= 3) or an
  equivalent state snapshot per branch; `licensed_counts` becomes the accepted path length.
- PLE: one lane per node, n-gram rows from the ancestor path; commit the accepted path's window.

### T16-E: sampling + accept

- Greedy first: per-node target token (argmax over public vocab with the existing grammar mask per
  node), then `walk_tree16_greedy` to get accepted path + emitted tokens; a greedy tree accept op
  emitting `licensed_tokens` along the path. Greedy avoids the sampler-parity problem entirely.
- Non-greedy later: add an exponential-race/Gumbel sampler mode to `ops::sample` keyed by depth
  (logical position) and token, with per-node ancestor histories (`tree_penalty_rows`) instead of a
  shared `token_counts` array; or restrict calibrated tree to greedy (Strata's CLI is greedy by
  default and only flips `gumbel` for non-greedy requests). Per-node penalty counts need an overlay
  (T x token_domain is too large to materialize naively, or apply ancestor-token deltas at sample
  time).

### T16-F: width control and defaults

- Start with `FullCap`: width = min(tree cap, T); keep the existing `draft_conf` truncation policy
  off in tree mode or map it per policy. Port `choose_cal_tree16_T` only after an EV controller
  equivalent to `Rtx30SpecSelector` exists; the policy table itself is already in
  `dflash2_tree16.h`.
- Defaults: emit `NINFER_DF2_TREE16_CAL=1` only for the q4_lite DFlash2 pack path on sm_86/sm_89 with
  >= 20 GiB (and never on sm_120), mirroring `nv_defaults.cpp` of `d539b6847`, *after* T16-A..E pass
  E2E parity and speed gates. The switch must be a startup recipe entry (`controller_recipe.h`,
  lead-owned), not an inline default in the drafter.

## 6. Integration points owned by the lead / other tasks (not modified here)

| File / area | Why it must change | Task ownership |
|---|---|---|
| `src/models/common/text_arch/program/speculative/target_verification.cpp` | currently only forwards the rectangle; tree work would route tree frames here once T16-C exists. Deliberately unchanged now. | this task, only after T16-C |
| `src/ops/kernel/speculative_round.cuh`, `src/ops/wrapper/speculative_round.cpp`, `include/ninfer/ops/speculative_round.h` | tree prepare, tree accept, per-node proposals, full-block vs prefix accept | verify/accept owner (lead assignment) |
| `src/models/common/text_arch/execution/draft.cpp`, `pack_drafter.h/.cu` | call tree selection, publish plan, switch off by default | draft owner; `pack_drafter.*` is in this task's scope but the call site is not |
| `src/models/common/text_arch/execution/text.cpp/.h`, attention ops, QSA host metadata | attention visibility band, per-node positions | verify owner |
| `src/models/common/text_arch/program/{round_buffers.h,graphs.cpp,decode.cpp,execution_context.h}`, `planning/*` | frame layout, graphs, host mirrors, recipe/profile | lead / graphs owner |
| `include/ninfer/ops/sampling.h`, `src/ops/kernel/sampling.cuh`, wrappers | depth-keyed exp-race sampling / per-node histories (non-greedy only) | sampler owner |
| `src/core/controller_recipe.h`, `src/runtime/engine/model_instance.cpp` | knob + default emission (after gates) | lead |

No edits were made to any of the above by this task.

## 7. Validation

Performed in this task (no project build, no GPU process started):

- Host test (standalone g++ 16.2.0, MinGW-W64):
  `g++ -std=c++17 -O2 -Wall -Wextra -I src/ops/dflash2 src/ops/dflash2/tree16_host_test.cpp -o tree16_host_test`
  -> compile exit 0 (no warnings), run -> `tree16_host_test: OK (invariants + full-tree knapsack + linear + row_alpha + penalty rows + walk + 10k DFS + width policy + softmax/env)`.
  - Knapsack check: rows=3, budget=5, 25 random lattices; selected reach sum equals an independent
    exact DP over all 4,369 expanded candidate nodes (tolerance 1e-4).
- Host test with MSVC 14.52 (the project's host compiler; `cl /std:c++17 /EHsc /O2 /W4`):
  compile exit 0 and the same `OK` line. Only the usual `C4996 'getenv'` warning from the env
  helper (same call upstream and existing ninfer code use; no other diagnostics).
- CUDA TU syntax check (standalone nvcc 13.5.37, MSVC 14.52 BuildTools environment, no project
  CMake/ninja): `nvcc -std=c++17 -arch=sm_89 -Xcompiler /w -c src/ops/dflash2/dflash2_tree16.cu -I src/ops/dflash2`
  -> exit 0, 226512-byte object, no warnings.
- `git diff --check` run on the working tree: exit 0 (only Git's LF/CRLF notices); new files scanned
  for trailing whitespace and final newline: clean. No commit was made.
- Not run: GPU parity (no live GPU runs), any ninja/cmake build, E2E serve/bench.

Required validation before enabling anything (owner of T16-B..F):

1. Device parity of `df2_select_tree16_calibrated` vs `select_tree16_calibrated_host` (BF16 + Q4_0,
   rows 7/14, `log_z_tail` off/on), copying the upstream test block; then a determinism check.
2. When a tree verify exists: greedy tree rounds must reproduce the linear-chain output token-for-
   token on the release fixture (hash equality) under identical sampling/penalty settings; the
   accepted-path distribution must match sequential T=1 decode for stochastic mode (Strata's
   chi-square exp-race test).
3. Performance matrix on the 4090 box (4k/32k/80k/112k, DFlash2 q4_lite pack): accepted tokens,
   verify ms, draft ms, tok/s; compare against chain k7/k9. Decision rule: keep opt-in unless it
   clears the same gates as other defaults.
4. Memory/graph audit: <= 14 KiB extra lattice per drafter/tree, per-node K/V/state staging,
   number of captured verify graphs when width is EV-selected (Strata halves captures with 7 buckets;
   ninfer currently captures per `draft_window + 1` width).
5. `git diff --check` and full build (lead).

## 8. Risks and open questions

- **Numeric parity is the price of entry.** A greedy tree is only "lossless" if each node's target
  logits match T=1 decode bit-for-bit (or at least token-for-token on the acceptance path). ninfer's
  expert-tier routing, QSA selection, and PLE caches were tuned for a chain rectangle; the tree's
  larger column set and non-monotone depths can change routing, QSA eviction, and therefore tokens.
  This is the main correctness risk.
- **Cost.** ninfer's prior measurement put per-node cost at 0.0162 s (experts union grows with
  nodes). Tree-16 doubles the verify row count relative to an 8-row block; only a real end-to-end
  measurement on the 4090 answers whether the calibrated selector's extra acceptance pays.
- **Selector calibration inputs.** `tau`, `beta0/beta_deep`, `gamma` are defaults tuned by Strata on
  its artifact. Without `log_z_tail` (p_in_top = 1) ninfer's probabilities are overconfident
  relative to Strata's; the acceptance/EV behavior may differ. A calibration sweep is needed.
- **Rows cap.** `rows in [1, 14]` versus ninfer's pack path allowing up to 15 drafts; tree mode must
  clamp, so "Tree-16" is at most 16 nodes from 14 candidate rows. Upstream's `TreePlan16::kMaxT = 32`
  is plan capacity, not the selector budget (<= 16).
- **Non-greedy.** Without a depth-keyed exp-race sampler, stochastic tree verification does not
  preserve sequential sampling semantics. Scope the first enablement to greedy requests only.
- **Graphs.** Width selection across `{2,3,4,6,8,12,16}` means multiple verify graph captures or a
  dynamic-width verify; the current engine captures per draft window. Do not port the EV selector
  before deciding the capture strategy.
- **Interaction with teammates' changes.** `src/ops/dflash2/**` is disjoint from the other tasks'
  scopes; `sources.cmake` now adds one TU with no referenced symbols, so it should not affect their
  owners' builds except compile time. `git status` shows other tasks' in-flight edits
  (`host_arena_budget.h`, `model_instance.cpp`, `gated_delta_net/...`) which this task did not touch.

## 9. Files changed by this task

- `src/ops/dflash2/dflash2_tree16.h` (new)
- `src/ops/dflash2/dflash2_tree16.cu` (new)
- `src/ops/dflash2/tree16_host_test.cpp` (new; standalone, not in CMake)
- `src/ops/dflash2/strata/kernels/dflash2.hpp` (declaration added)
- `src/ops/dflash2/sources.cmake` (new TU added)
- `docs/maintainer/dflash2-tree16-v0247-port.md` (this file, new)
