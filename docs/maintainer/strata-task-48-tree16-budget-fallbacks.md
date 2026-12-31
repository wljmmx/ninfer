# task-48: Tree-16 scratch budget in TierBudgetPlan + `tiers.policy.fallbacks` telemetry

Baseline: `542d10ced` (worktree not committed by this task). Scope touched:
`src/runtime/engine/tier_budget.h`, `src/runtime/engine/model_instance.h/.cpp`,
`include/ninfer/engine.h`, `src/runtime/engine/engine.cpp`,
`src/models/common/text_arch/program/program.h/.cpp` (getter + thread-local hand-off only),
`src/serve/generation_service.h`, `src/serve/control.cpp`
(one assignment; `control.h` already had `TierStateObservation::policy_fallbacks` and
`tier_state_json` already emitted the array), `tests/runtime/test_tier_budget.cpp`,
`tests/runtime/test_three_tier_telemetry.cpp`.
Lead-authorized follow-up wiring for the grant consumer: `program_impl.h` (+1 field),
`program.cpp` constructor body, `graphs.cpp` and `decode.cpp` (one argument each).

No GPU run, no full build, no commit, no deployment.

## 1. Tree-16 scratch headroom in the startup TierBudgetPlan

### 1.1 Request: default OFF is zero

`model_instance.cpp`, tier-plan block (`build_vram_facts`):

- Only when `strata::spec::df2_tree16_cal_enabled()` is true (`NINFER_DF2_TREE16_CAL` or alias
  `STRATA_DF2_TREE16_CAL`) is the request computed. With the flag off
  `tree16_scratch_request_bytes == 0`: no field is added to `VramTierFacts::workspace_bytes`,
  no candidate solve runs, the log is unchanged, and chain/T1/T2 stay byte-identical
  (t16d design section 3.1).
- Geometry is the startup upper bound: `tree16_qwen4_35b_state_geometry(8, kTree16VerifyColumns)`
  (8 = `PackDrafter::kMaxSequences`, 16 = `kTree16VerifyColumns`). The runtime drafter always
  plans for 8 lanes and up to 16 columns, independent of request concurrency, so C8 x 16 covers
  every per-round plan. `tree16_tier_request(plan)` gives:
  - C8 x 16: **74,096,640 B = 70.66 MiB** (the request used at startup)
  - C4 x 16: 37,048,320 B = 35.33 MiB
  - C1 x 16: 9,262,080 B = 8.83 MiB
  - `host_ram_bytes == 0`, `ssd_bytes == 0` (VRAM-only request; verified before use).
- Qwen4-35B is currently the only pack with Tree-16 kernels, so its geometry is used whenever
  the env switch is on. If another pack later enables Tree-16, it must provide its own layer /
  head / PLE geometry here (startup budget is an upper bound, not a per-round size).

### 1.2 Candidate solve and pure decision

`tier_budget.h` adds `Tree16HeadroomDecision` and `decide_tree16_headroom(baseline, with_tree, request)`.
After the baseline gate loop settles (KV replans, explicit EC trim, and band checks are already
applied), the startup block:

1. Keeps `baseline_gate = vram_gate` and the baseline facts untouched.
2. Builds `tree_facts = build_vram_facts(true)`: the scratch is added to
   `VramTierFacts::workspace_bytes` (a fixed item paid before the KV/EC solve), and KV is locked
   at the settled request (`kv_min = kv_request`, `kv_explicit = true`).
3. Solves the candidate and calls `decide_tree16_headroom`.

The decision grants only when all of these hold:

| Condition | Denial reason |
|---|---|
| `request == 0` | `no_request` |
| baseline rejected | `baseline_rejected` |
| baseline `below_band` or `free_after < 1200 MiB` | `baseline_below_band` |
| candidate rejected | `tree_budget_rejected` |
| candidate `reserve_lowered` | `reserve_lowered` |
| candidate `below_band` or `free_after < 1200 MiB` | `band_would_break` |
| candidate KV device < baseline KV device | `kv_device_reduced` |
| baseline explicit EC and candidate EC < baseline EC | `ec_reduced` |

Otherwise `granted = true`, `granted_bytes = request_bytes`, `reason = "granted"`.
Automatic EC is sized after the fixed scratch by the existing solver (fixed grows, auto EC may
shrink, `free_after` must still be >= 1200 MiB); explicit EC is protected byte-for-byte.

On grant: `vram_facts_final` / `vram_gate` become the candidate and
`ModelInstance::tree16_scratch_headroom_bytes_ = 74,096,640`; `[tier-plan] tree16 scratch
requested=70 MiB granted=70 MiB ...` is printed.
On denial: baseline facts/gate stay authoritative, the field is 0, `[tier-plan] tree16 scratch
requested=70 MiB granted=0 MiB reason=<reason> ...; chain verifier, band kept` is printed, and
(when the tree env is on) `tree16_scratch_blocked_chain` is recorded as a policy fallback.
The band is never lowered for optional scratch; the tree path degrades to the chain verifier.

### 1.3 Exposed headroom path

```
startup TierBudgetPlan (model_instance.cpp)
  -> ModelInstance::tree16_scratch_headroom_bytes_ / tree16_scratch_headroom_bytes()
  -> Engine::tree16_scratch_headroom_bytes()                       (include/ninfer/engine.h, engine.cpp)
  -> GenerationService::tree16_scratch_headroom_bytes()            (src/serve/generation_service.h)
  -> set_pending_tree16_scratch_headroom_bytes() before create_program
  -> Program::Program consumes/clears the thread-local, stored as Program::tree16_scratch_headroom_bytes_
     and copied into detail::ProgramImpl::tree16_scratch_headroom_bytes
  -> Program::tree16_scratch_headroom_bytes() getter               (program.h/.cpp)
  -> ExecutionCore::tree16_scratch_headroom_bytes at the two construction sites
     (graphs.cpp execution_core lambda, decode.cpp DFlashBatchContext)
  -> draft.cpp tree16_round_readiness(..., state.execution.tree16_scratch_headroom_bytes)
```

The thread-local hand-off defaults to 0 for every other `create_program` caller (tests/tools),
and `create_program` clears it via a scope guard on exception so a failed construction cannot
leak a grant into a later Program. Both startup `create_program` call sites (normal and the
`DeviceAllocationError` KV-min recovery path) set the pending value.

`dflash-tree` (task-53) added `ExecutionCore::tree16_scratch_headroom_bytes = 0` and changed
`draft.cpp` to pass `state.execution.tree16_scratch_headroom_bytes` into
`tree16_round_readiness`; this task filled the two aggregate construction sites above from the
ProgramImpl value. With grant 0 the unchanged `tree16_state_gate` returns `BudgetBlocked` and the
round stays on the chain verifier. `tree16_state.h`'s `tree16_round_readiness` signature is
unchanged.

## 2. `tiers.policy.fallbacks` telemetry

### 2.1 Recording architecture

- `model_instance.cpp`: `thread_local std::vector<std::string> tier_policy_fallback_buffer`;
  `record_tier_policy_fallback(token)` ignores empty tokens and deduplicates while preserving
  order of occurrence.
- `construct_model()` clears the buffer at entry and wraps every successful return path with
  `finish_with_fallbacks`, which copies the buffer into
  `ModelInstance::tier_policy_fallbacks_` (including retry paths that succeeded after a failed
  first attempt; only events that actually happened are recorded).
- `Engine::tier_policy_fallbacks()` returns the instance's startup tokens plus live Program/QSA
  signals, deduplicated in order.
- `control.cpp` sets `tiers.policy_fallbacks = service_->tier_policy_fallbacks()`; existing
  `tier_state_json` serializes it as `policy.fallbacks`. With no event the array is `[]` — never
  a fabricated token.
- No new public engine struct was added; existing `TierStateObservation::policy_fallbacks` is used.

### 2.2 Event tokens

Startup events recorded in `model_instance.cpp`:

| Token | Actual event |
|---|---|
| `vram_fixed_tight_baseline` | `soften_fixed_floor` accepted a fixed plan exceeding capacity by <=256 MiB (`vram_fixed_exceeded` within tolerance) |
| `vram_tight_baseline` | `soften_fixed_floor` accepted a fixed-only plan below the WDDM LOW floor |
| `kv_device_lowered` | gate loop successfully re-planned KV to a smaller Device budget (`KV device lowered`) |
| `ec_reduced` | explicit EC trimmed to the solver grant (gate or `attach_expert_cache` second gate), or `vram_gate.ec_reduced` after the gate |
| `vram_reserve_lowered` | final gate `reserve_lowered` |
| `vram_below_band` | final gate `below_band` |
| `qsa_non_streamed_paged_kv` | `QsaStreamTierUnavailable` catch replanned the scene as non-streamed paged KV |
| `routed_experts_streamed` | resident-MoE retry re-ran construction with `kExpertCacheAuto` |
| `routed_experts_host_ram` / `routed_experts_artifact` | KV/vision-startup fallback chose a non-resident expert path (host RAM replica / artifact only) |
| `program_kv_min_capacity_recovery` | `create_program` threw `DeviceAllocationError` and recovered with KV-min capacity |
| `f14_expert_cache_shrink` | `attach_expert_cache` OOM shrink retried with the reduced pool |
| `f19_expert_cache_regrow` | post-OOM F19 regrow succeeded |
| `ssd_store_capped` | `tier_plan.ssd.qsa_reduced || spill_reduced` |
| `ssd_store_refused` | `tier_plan.ssd` refused/rejected, or `Program::ssd_tier_stats()` reports a refusal reason/count |
| `ssd_qsa_backing_grow_refused` / `ssd_spill_grow_refused` | Program SSD grow-refusal counters > 0 |
| `graph_capture_skipped` | `graph_requested && !options.use_cuda_graph` after the graph/expert-cache decision |
| `tree16_scratch_blocked_chain` | Tree-16 env on and the startup scratch grant was denied |

Live events added in `engine.cpp` (`Engine::tier_policy_fallbacks()`):

| Token | Actual signal |
|---|---|
| `graph_released_for_memory` | `Program::decode_graphs_released()` (decode was left on the one-way eager path after a memory release / failed recapture) |
| `graph_eager_fallback` | `Program::decode_graphs_enabled() && !Program::has_captured_decode_graphs()` (graphs eligible but no family installed) |
| `ssd_store_refused` | `SsdTierStats` qsa/spill refusal_count > 0 or refusal reason is a refusal |
| `ssd_qsa_backing_grow_refused` / `ssd_spill_grow_refused` | `SsdTierStats::counters` grow refusals > 0 |
| `qsa_pageable_tier_fallback` | process-wide `qsa_tier_counters().pageable_fallbacks > 0` (note: process-wide atomic, not per-engine) |

### 2.3 Explicitly NOT wired here (out of task-48 write scope)

- **#8817 graph eviction** happens inside `graphs.cpp` / `decode_graph.cpp`
  (`evict_graph_family_for_wddm` / `wddm_graph_admission_gate`). Those files are not in this
  task's write scope, so no `graph_evicted_for_wddm` token is published yet. The existing
  `tier_vram_admission()` flags (`evict_graphs_before_instantiate`) are admission *decisions*,
  not evidence an eviction ran, and are deliberately not exposed as fallback events.
  Follow-up: record the token at the exact point `graphs.cpp` actually evicts a family and plumb
  it to `ModelInstance`/`Program` (or `Engine`), without changing this schema.
- **restore skip** lives in `resource_manager.h` (also outside scope) and is not published.
- `decode_graphs_enabled() && !has_captured_decode_graphs()` is an actual "graphs asked for,
  none installed" signal; if a recipe intentionally disables capture through a path that leaves
  `decode_graphs_enabled()` true, the token reports an eager outcome rather than a failed
  capture attempt. It is never emitted for the default eager path when `use_cuda_graph` is off.
- The QSA pageable counter is process-wide, so in a multi-engine process it can reflect another
  engine's fallback. This matches the existing `qsa_tier_counters()` telemetry semantics.

## 3. Validation (host only; no GPU, no full build, no commit)

- `tests/runtime/test_tier_budget.cpp` adds:
  - `test_tree16_scratch_request_sizes`: C8 74,096,640 B, C1 9,262,080 B, C4 37,048,320 B,
    host/SSD zero, explicit-grant/preserve-band flags.
  - `test_tree16_headroom_decision_branches`: every decision reason/boundary (no_request,
    granted with auto-EC shrink, baseline_rejected, baseline_below_band, tree_budget_rejected,
    reserve_lowered, band_would_break, ec_reduced, kv_device_reduced).
  - `test_tree16_headroom_solver_band`: real `solve_vram_tier` pairs — explicit EC roomy grant,
    explicit EC at 1300 top -> `ec_reduced`, explicit EC at floor 1273 -> `reserve_lowered`,
    auto EC paid by auto cache while `free_after` stays >=1200, auto EC floor ->
    `reserve_lowered`, below-band baseline -> `baseline_below_band`.
  - MSVC (`cl /std:c++latest /EHsc /W4`, independent compile): **ok**.
- `tests/runtime/test_host_arena_budget.cpp` (independent MSVC): **ok**.
- `tests/runtime/test_three_tier_telemetry.cpp`: added default `policy.fallbacks` empty-array
  check and populated `{"ec_reduced","kv_device_lowered"}` round-trip check; file compiles clean
  with MSVC `/Zs` (requires linking `ninfer_serve` to run, not run in this host-only pass).
- Syntax checks with MSVC `/TP /Zs /W4 /DNOMINMAX` + CUDA 13.5 includes:
  - `src/runtime/engine/model_instance.cpp` -> exit 0
  - `src/models/common/text_arch/program/program.cpp` -> exit 0
  - `src/models/common/text_arch/program/graphs.cpp` -> exit 0 (wiring)
  - `src/models/common/text_arch/program/decode.cpp` -> exit 0 (wiring)
  - `src/models/common/text_arch/execution/draft.cpp` (dflash-tree consumer) -> exit 0
  - `src/runtime/engine/engine.cpp` -> exit 0
  - `src/serve/control.cpp` (adds `third_party/cpp-httplib` include) -> exit 0
  - warnings only pre-existing `C4996 getenv`/unused parameter.
- `git diff --check`: exit 0 (only pre-existing CRLF warnings on other agents' files).

## 4. Default / regression expectations and limitations

- Default (tree env OFF): no Tree-16 workspace reservation; the startup `[tier-plan]` line and
  `policy.fallbacks` are unchanged (empty unless another real fallback occurred). The known
  default q4native 262K/C8 plan (`free_after=3116 MiB`) stays byte-identical.
- Tree env ON: candidate adds 70.66 MiB fixed workspace, locks KV, and is granted only if the
  baseline is not below band, the candidate is not rejected, the reserve is not lowered, KV is
  not reduced, explicit EC is not reduced, and candidate `free_after >= 1200 MiB`. Typical
  explicit EC 12224 MiB/free_after 3116 MiB setup has enough headroom (granted, free_after
  drops by ~70.66 MiB); a tight auto EC plan can shrink the automatic cache by up to 70.66 MiB
  while staying >=1200 MiB; tight explicit EC / floor / below-band plans keep the baseline and
  stay on the chain verifier. The startup plan does not allocate the scratch itself; the
  drafter's existing `ensure_tree16_scratch` allocates it when a tree round is active.
- The Tree-16 runtime is still default OFF and every current pack is gated by the policy gates
  (GDN/QSA/PLE flags in `Tree16VerifyModelFacts`); the grant is only the budget half of the
  wiring. Runtime readiness now consumes the Program grant (1.3) instead of self-granting; with
  grant 0 the state gate keeps the chain verifier.
- The candidate solve is evaluated once at startup after the baseline gate (including explicit
  EC trim). `attach_expert_cache()` later re-solves with actual free VRAM; this task did not add
  a second Tree-16 check inside `attach_expert_cache` or make it reserve tree scratch. That
  remains a follow-up risk if actual free VRAM is materially below the planning baseline.
- `policy.fallbacks` is an observed-event list, not a promise of every controller action; unknown
  or future fallback sites must record a token at the exact event site rather than being
  inferred.
