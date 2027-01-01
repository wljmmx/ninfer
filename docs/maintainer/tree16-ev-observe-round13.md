# Tree-16 EV online observe wiring + verify-width trim evaluation (task-86, round 13)

Date: 2027-01-01. Worktree: `H:\TeleAgentWorks\perf-regress` (branch `perf-regress-2027-01-01`,
HEAD `bd2940486`; uncommitted, lead commits/pushes). No GPU run was performed in this task.

Scope of edits: `src/ops/dflash2/dflash2_tree16.h`,
`src/models/common/text_arch/execution/tree16_state.h`,
`src/models/common/text_arch/execution/draft.cpp`,
`src/models/common/text_arch/program/decode.cpp` (tree-related only),
`tests/ops/dflash2/test_tree16_ev_width.cpp`, this document.
Not touched: ffn / expert_stream / graphs / model_instance / engine_core /
prefill_staging_policy / qsa_* / round_buffers / text.cpp / target_verification.cpp /
tree16_gdn.* / core/gdn_replay_records.*.

Defaults unchanged: `NINFER_DF2_TREE16_CAL` unset = OFF, `NINFER_DF2_TREE16_EV` unset = OFF,
`NINFER_DF2_TREE16_SINK` unset = OFF, `kTree16CalAutoDefaultOn == false`.

## 1. EV online observe wiring (implemented)

### Flow (no new D2H copy, no new synchronization)

1. `dflash2_tree16.h`: new host-only `strata::spec::Tree16EvFeedback` (16-lane pending table).
   - `begin_round()` clears the pending slots.
   - `note_tree_round(lane, live_nodes)` stores the staged tree width T (`2 <= T <= 16`).
   - `observe_round(lane, selector, accepted, round_ms)` consumes the pending T once and calls
     `Tree16EvSelector::observe(T, round_ms, accepted, /*is_tree=*/true)`.
2. `tree16_state.h`: declares `tree16_ev_round_begin()`, `tree16_ev_note_tree_round(lane, T)`,
   `tree16_ev_observe_round(lane, accepted, round_ms)` in
   `ninfer::models::text_arch::execution`.
3. `draft.cpp`
   - Anonymous-namespace `tree16_ev_feedback()` (one static `Tree16EvFeedback`) next to the
     per-lane `tree16_ev_selector(lane)`.
   - Finish tree staging: after the existing `valid_nodes` readback reuse computes
     `tree_live_host[row] = live`, calls `tree16_ev_note_tree_round(lane, live)`. This only
     executes when `tree_ready.active` and `ensure_tree16_scratch` succeeded (the lane's target
     verify really ran the tree path) and when EV is on; a chain fallback / EV off / gate off
     records nothing.
   - Exported definitions after the anonymous namespace (in
     `ninfer::models::text_arch::execution`): all three are no-ops when
     `df2_tree16_ev_enabled()` is false.
   - `NINFER_DF2_TREE16_PROBE=1` additionally prints one line per observed lane per round:
     `[tree16] observe lane=<id> T=<live> ms=<round_ms> accepted=<n> cal=<tree_cal>`.
4. `decode.cpp` (DFlash round)
   - `execution::tree16_ev_round_begin()` immediately before the Forward
     `dflash_decode_batch(...)` call (host-only; works whether or not Forward is a captured graph).
   - In the existing per-row metadata loop after the row validation, calls
     `execution::tree16_ev_observe_round(static_cast<int>(lanes[row]), accepted_i, seconds * 1000.0)`.
     `accepted_i` is the host egress `accepted_drafts[row]` already read after the existing
     `wait_decode_stream`; `seconds` is the existing round wall clock from `started` (before
     ingress/Forward/Finish) to after the wait.

### Timing / semantics

- Feed value: **whole DFlash round host wall time in ms** (`seconds * 1000`), the same value
  already accumulated into `request.timings.decode_seconds`. It covers Forward draft, Finish
  target verify + accept, host staging and the existing wait. No CUDA events are added; the
  debug-only `PhaseTimer` / `NINFER_DFLASH_PHASE_TIMER` path is untouched.
- Strata semantics preserved by `Tree16EvSelector::observe`: EWMA of `ms[ctx_bucket][T]`
  (alpha 0.35 first 4 samples, then 0.12), tree acceptance calibration
  `tree_obs_hit/raw` from `accepted` (clamped to `T-1`) vs the chosen width's raw reach sum,
  1.6x single-round spike rejection, 12 ms first-sample jump guard, 0.12 ms monotone
  re-anchoring of unobserved widths. Context bucket comes from Forward's `set_context(frontier)`.
- Only actual tree rounds feed the selector. Chain rounds (EV off, linear-prefix fallback,
  readiness gate off, captured/non-tree) never create a pending entry and leave the selector
  untouched, so the default chain path is bit-identical and EV=0 pays only two
  `getenv`-cached bool checks + a 16-int clear per round.

## 2. Verify rectangle width trim (evaluated; not implemented)

Goal evaluated: when EV chooses T < k+1, run the target verify rectangle at `columns = T`
instead of `width = k+1` with `[T, width)` inert tail. Conclusion: **not implementable inside
task-86's write scope** without touching out-of-scope replay-record / round-buffer code; it is
also **not** simply a matter of passing T in `draft.cpp`. Concrete blockers:

1. **GDN replay records (hard blocker on the 35B model).** The Qwen4-35B-A3B pack has 30 GDN
   layers (`facts.has_linear_attention_layers`). `tree16_gdn_verify` (out of scope,
   `execution/tree16_gdn.cpp`) requires `records->spec.width == tree.columns` and
   `tree16_gdn_commit_path` requires `licensed_count <= records.spec.width`; the record planes
   are laid out as `{channels, spec.width, rows}` with `spec.width = draft_window + 1`
   (fixed in `core/gdn_replay_records.{h,cpp}` and the ExecutionCore replay-record plan).
   Trimming to T requires per-T record planes (or a resized/aliased layout) and a matching
   commit fold stride -> edits in `core/gdn_replay_records.*`, `execution/tree16_gdn.*`,
   `execution/tree16_gdn.h` and the execution/model setup, all outside the task-86 scope.
2. **Fixed-width round buffers and egress.** `round_buffers.cpp` (out of scope) binds
   `verify_ids/target_positions/target_argmax` as `[columns, batch]`,
   `target_logits` as `[output_rows, columns, batch]`, `target_hidden` as
   `[hidden, columns, batch]`, and host egress `licensed_tokens` as `[width, batch]`
   (row stride `width`). `decode.cpp`'s row loop validates `count_i <= width` and reads
   `licensed_tokens + row * width`; `PendingCandidate`/returned `row_stride` stay `width`.
   A trimmed rectangle therefore needs T-wide temporary tensors in `draft.cpp` Finish and a
   copy-back into the width-strided egress; for `batch > 1` rows can choose different EV T
   (one common rectangle width = max T, or disable trim for multi-row batches), so temporary
   `{..., T, batch}` allocations/copies are required for the general case.
3. **Accept path width sources.** `target_verification.cpp` (out of scope) derives tree accept
   columns from `frame.licensed_tokens.ne[0]` and requires `target_tokens.ne[0]`,
   `target_hidden.ne[1]` to equal it (`target_hidden.ne[2] == rows`). A T-shaped frame would
   satisfy this unchanged for `batch == 1` contiguous slices, but the in-`draft.cpp` tree commit
   recomputation, `df2_tree16_accept_greedy`, QSA commit args, GDN commit `path` stride and
   `QsaStreamTreeCommitArgs.columns` must all switch from `width` to T consistently.
4. **QSA tree paths.** `QsaStreamTreeCommitArgs.columns = width` in `draft.cpp` and the
   `qsa_tree16_*` commit helpers / stream commit (out of scope, `qsa_*` explicitly excluded)
   validate column/stride contracts; they need review/updates before a T-wide rectangle can be
   committed. The tree K/V scratch `tree_kv_layer_stride_bytes` could stay width-sized (only
   prefix columns written), but every metadata `columns` field must equal the verify width.
5. **PLE / text.cpp.** `text.cpp` derives `width = ids.ne[0]`, so a T-wide frame automatically
   gives active width T; the tree PLE window uses `width`/parents `[batch*width]` and
   `commit_verify_path` uses path columns. No hard width constant was found there, but it must
   be covered by PLE/accept tests after the GDN/record blockers above are resolved.
6. **What is already trimmed today.** The masked tree attention kernel reads
   `T = valid_nodes[b]` and returns zeros for `u >= T` (Q/key loops run over live nodes only);
   the GDN tree recurrence runs a per-row DFS over `live_nodes`; accept is bounded by `T-1`
   (`walk_tree16_greedy`/`df2_tree16_accept_greedy` columns=T/active_T=T). The remaining
   untrimmed waste is the **width-wide layer work** executed for all `width * batch` columns:
   RMSNorm/linear projections, MLP/FFN, GDN q/k/v/z projections and conv projections, PLE
   linear stages, QSA prepare/index work, target logits/argmax over all columns, etc.

### Savings estimate (if a future task implements trim)

Per-column layer work scales linearly with `width`; for `k = 12` (`width = 13`) and EV default
`max_width = 8` (`T in {2..8}`), column reduction is `1 - T/13`:
T=8 -> 38%, T=6 -> 54%, T=4 -> 69%, T=2 -> 85% fewer width-wide columns. Assuming target verify
is ~65% of an eager tree round and width-wide work is ~75-85% of verify, T=8 saves roughly
`0.65 * 0.8 * 0.38 ~ 20%` of round wall time (upper-bound, draft cost unchanged), i.e. EV's
round-11 101.6 tok/s d12 could move toward ~120-125 tok/s and d7 111.0 toward ~130+ (chain
references: 120.1/131.3). That would make EV competitive with the chain, but only after the
out-of-scope GDN record/round-buffer work; it is not achievable with a draft.cpp-only change.
Recommended follow-up: a dedicated task covering `core/gdn_replay_records.*`,
`execution/tree16_gdn.*`, `program/round_buffers.*`, `program/speculative/target_verification.cpp`
and `qsa_*` commit contract, with trim enabled only for `batch == 1` first.

## 3. Tests and build

- New host cases in `tests/ops/dflash2/test_tree16_ev_width.cpp` (`test_observe_feedback`):
  per-lane pending record/clear, T<2/invalid-lane rejection, chain lane no-op, one-shot
  consumption, `ms[ctx][T]` first-sample replacement, tree calibration EWMA update, and a
  synthetic sequence where a cheap observed T=2 round re-anchors the cost table and moves the
  chosen width (4 -> 3).
- g++ 13.3 (host, no GPU), `-std=c++20 -O2 -Wall -Wextra`:
  - `tree16_ev_width_test`: OK (EV palette/width, GDN/context/hysteresis, observe EWMA,
    observe feedback routing, auto gate and default-off switch).
  - `tree16_state_test`: OK (1,078,454 checks).
  - `tree16_verify_frame_test`: OK.
  - `tree16_plan_test`: OK.
  - `tree16_tail_sink_test`: OK.
- `git diff --check` clean (CRLF conversion warnings only).
- **Not yet built**: MSVC 14.52 / nvcc 13.5 target objects and `ninfer-serve.exe` were not
  rebuilt in this task (lead asked source edits + g++ host tests in `perf-regress`; the build
  tree `H:\repo-current\build-win` is synced by lead). Files needing sync/build:
  `src/ops/dflash2/dflash2_tree16.h`, `src/models/common/text_arch/execution/tree16_state.h`,
  `src/models/common/text_arch/execution/draft.cpp`,
  `src/models/common/text_arch/program/decode.cpp`,
  `tests/ops/dflash2/test_tree16_ev_width.cpp`; rebuild `pack_drafter` is not needed (header
  change is host-only, but `draft.cpp.obj` + `decode.cpp.obj` and the `ninfer_tree16_ev_width_test`
  target are). No GPU run.

## 4. GPU A/B commands and expectations (lead)

Same round-12/13 recipe: 262K/C8/rk4v4, `--prefill-chunk 4096`, `--spec dflash2 --draft-tokens 12`
(or d7), fresh serve, clean `NINFER_*`; short greedy 42/128 and 7K/64K prompts.

- **A chain baseline**: no `NINFER_DF2_TREE16_CAL` (or `=0`) -> round-12 refs 120.1 tok/s / 29.7% (d12),
  131.3 / 45.7% (d7); 7K/64K unchanged.
- **B EV, no feedback reference (round 11)**: `NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_EV=1`
  -> 101.6 / 23.1% (d12), 111.0 / 39.2% (d7) (observe was not wired then).
- **C EV + online observe (new)**: `NINFER_DF2_TREE16_CAL=1 NINFER_DF2_TREE16_EV=1
  NINFER_DF2_TREE16_PROBE=1`; expect per-round `[tree16] observe lane=0 T=.. ms=.. accepted=.. cal=..`
  lines after the first tree round, with `ev=<T> chain=0` in the existing PROBE line. The
  selector's `ms[T]` now follows the measured round wall time and `tree_cal` follows
  accepted/reach; expect width choice to adapt (mostly 4-8) and d7 short decode to move from
  111 toward the chain 131 (no trim yet, so expect only a partial move; verify no regression
  vs B and no extra per-round sync beyond the pre-existing `read_tree16_plan` readback).
  Diagnostic: compare `NINFER_SPEC_ROUND_TIMING=1` / `NINFER_DFLASH_PHASE_TIMER` timings and
  PROBE `observe ms` against round totals; the existing observe spike filter rejects a first
  sample above `ms[T-1] + 12`, so initial ms should be within ~10-12 ms of the priors
  (`base_ms=22`, `step_ms=1.5`); tune with env if the live round cost differs.
- **D tuning**: `NINFER_DF2_TREE16_EV_MAXT=16` (full palette), `NINFER_DF2_TREE16_EV_BASE_MS=..`,
  `NINFER_DF2_TREE16_EV_STEP_MS=..`, `NINFER_DF2_TREE16_EV_GDN_MS=..`,
  `NINFER_DF2_TREE16_EV_HYST=..`, `NINFER_DF2_TREE16_EV_CAL=..`.
- **Negative checks**: CAL unset + EV=1 (chain, no observe lines); CAL=1 EV=0 (full-width tree,
  no observe lines, behavior as round 11 B); non-greedy / grammar-masked rounds (chain, no
  observe); 7K/64K unchanged.
- **Trim**: `NINFER_DF2_TREE16_TRIM` is NOT implemented in this task (blockers in section 2);
  no trim arm in the A/B. If lead wants trim, schedule the follow-up above first.

## 5. Residual / next steps

- Observe wiring is delivered; MSVC/nvcc compile + link and GPU A/B remain for lead (sync the
  five files above into `H:\repo-current` build tree).
- Verify-width trim: blocked by out-of-scope GDN replay-record layout (hard), fixed-width
  round buffers/egress, and QSA commit contracts; savings estimate above (~20% round at T=8).
- EV still pays one `read_tree16_plan` D2H+sync per row in Forward (pre-existing); `observe`
  adds none.
- `tree16_ev_selector` env config is read once per process (static), unchanged from round 11.
- No default flips: CAL/EV/SINK remain OFF; `kTree16CalAutoDefaultOn` stays false.
