ninfer_add_test(ninfer_scheduler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_scheduler.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_cost_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_cost.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_resource_manager_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_resource_manager.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_capacity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_capacity.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_prefix_checkpoint_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefix_checkpoint.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_joint_planning_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_joint_planning.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_kv_capacity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_kv_capacity.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_sampling_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_grammar_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_grammar.cpp"
  LIBRARIES ninfer_grammar)

ninfer_add_test(ninfer_regex_choice_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_regex_choice.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

add_test(NAME ninfer_regex_choice_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "NINFER_REGEX_PROBE=$<TARGET_FILE:ninfer_regex_choice_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_regex_choice.py)

ninfer_add_test(ninfer_json_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_json_schema.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

add_test(NAME ninfer_json_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "NINFER_SCHEMA_PROBE=$<TARGET_FILE:ninfer_json_schema_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_json_schema.py)

# P7.1 (V10-55): the capacity bet. Pure (core/capacity_bet.h), so no Device and no fixture: the
# test is the decision's whole contract - which bet each mode takes at a tight budget, that no bet
# claims more than the Device has, and that a bigger Device never shrinks either side.
ninfer_add_test(ninfer_capacity_bet_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_capacity_bet.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# V10-82: the per-step cost of the two Host -> Device legs. Pure (core/transfer_cost.h), so the
# shape the bet compares on - nothing owed costs nothing, more traffic never costs less, and each
# leg is priced with its own rate - is asserted without a Device or a clock.
ninfer_add_test(ninfer_transfer_cost_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_transfer_cost.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# V10-83: the artifact read leg's probe. A source it owns (no artifact, no Device), because what it
# pins is the failure contract: a probe that cannot read must report zero and no shape, never a
# small number the bet would then price as traffic.
ninfer_add_test(ninfer_transfer_rate_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_transfer_rate.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# V10-75: the host tier's ask. Pure (runtime/engine/host_arena_budget.h), so the branch that a
# healthy box cannot reach - a measured zero commit budget - is still under test, and "the budget
# could not be measured" is asserted to be a different answer from "the budget is zero".
ninfer_add_test(ninfer_host_arena_budget_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_host_arena_budget.cpp")

# V11-02: the cost-aware draft window. Pure (core/draft_window.h), so the rule that decides how
# many draft rows pay for themselves - after strata's DraftPolicy::best_rows - is asserted against
# an independent enumeration, including the non-convex cost case a threshold rule cannot express.
ninfer_add_test(ninfer_draft_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_draft_window.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# Strata v0.2.47 STRATA_SPEC_COST (D2): the cost-aware adaptive MTP draft window
# (program/speculative/mtp_cost_window.h, after strata DraftPolicy::keep_draft/cost_ms/observe).
# Pure host policy, so the acceptance/cost/context-bucket table is asserted without a Device.
ninfer_add_test(ninfer_mtp_cost_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_mtp_cost_window.cpp")

# task-20: repeated cached request HTTP 500 "KV address space is not reservable for activation".
# A record imported without a backend keeps backend_frontier == 0 after its history gains one;
# under MTP the backend requirement is frontier - 1. Pure header, so the trim/activation
# arithmetic is pinned without a Device.
ninfer_add_test(ninfer_checkpoint_backend_requirement_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_checkpoint_backend_requirement.cpp")

# task-60: LMCache v2 restore / import + truncate reclaim page scan must stay within the mapped
# backend pages; a pure header so the bounded-page arithmetic is pinned on host.
ninfer_add_test(ninfer_checkpoint_mapping_bounds_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_checkpoint_mapping_bounds.cpp")

# task-23: pure N5 repeatable-mode policy (opt-in default OFF; not wired into normalize yet).
# Header only, so the env override list, draft clamp and conflict report are pinned on host.
ninfer_add_test(ninfer_repeatable_mode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_repeatable_mode.cpp")

# Strata v0.2.49 tier reset (b08e6074c + f4fdadaa3): pure core/tier_reset.h - the first-request
# residency plan, the guarded per-slot refill stepper (source fetched per fill, never held across
# the 32-slot staging ring) and the rebase decision. Header only, no Device.
ninfer_add_test(ninfer_tier_reset_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_tier_reset.cpp")

# task-29: pure prefill last-layer prune predicate (opt-in default OFF) and the DFlash2 tap-layer
# membership shared with the hc_tap_publish guard. Header only, no Device.
ninfer_add_test(ninfer_prefill_last_layer_prune_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_last_layer_prune.cpp")

# task-33: pure three-tier VRAM/RAM/SSD budget solver (no CUDA/OS; defaults 1300 MiB band,
# WDDM 850/1100, host arena 19000, SSD 2 GiB headroom unchanged).
ninfer_add_test(ninfer_tier_budget_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_tier_budget.cpp")

# Model-derived default expert-pool budget (Qwen4 family defaults): pure arithmetic over routed
# expert bytes / per-bank window and the existing device headroom and steady free band.
ninfer_add_test(ninfer_expert_budget_default_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_expert_budget_default.cpp")

# task-34: pure SSD third-tier policy (directory priority, volume quota/headroom, GC, sparse).
ninfer_add_test(ninfer_ssd_tier_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_ssd_tier_policy.cpp")

# task-35: checkpoint/state accounting: spilled pages do not occupy the host arena, restore-run
# estimation for spilled pages, and state replica classification.
ninfer_add_test(ninfer_checkpoint_accounting_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_checkpoint_accounting.cpp")

# task-38: NINFER_REPEATABLE normalize wiring: default OFF untouched; =1 applies the 20 env
# overrides + draft clamp + spill-pct conflict report on the real normalize_engine_options().
ninfer_add_test(ninfer_normalize_repeatable_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_normalize_repeatable.cpp"
  LIBRARIES ninfer_engine ninfer_runtime_support ninfer_core)

# task-61: idle QSA host-tier resize SSD refusal: the refused report keeps the old geometry,
# backoff / state-profile failure count / qsa_resize_ssd_refused fallback token / no fail-all
# decisions are inline in runtime/engine/engine_core.h (no Device); this host test calls them.
ninfer_add_test(ninfer_qsa_resize_refusal_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_qsa_resize_refusal.cpp"
  LIBRARIES ninfer_engine ninfer_runtime_support ninfer_core)

# task-61: captured Tree-16 negative gate (host half): env_on=false is the captured-round shape
# (draft.cpp: tree16_enabled() && !capturing) and must stay on the chain verifier even when every
# model capability and the VRAM scratch grant are present. Pure tree16_state.h header.
ninfer_add_test(ninfer_tree16_captured_chain_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_tree16_captured_chain.cpp")

# task-70: LMCache byte-record publishability: only 0 < valid_tokens < prompt_tokens is
# publishable. Pins the live "cache 0%" policy half: near-tail capture yes, prompt-frontier
# capture (== prompt) and finish/continuation records (> prompt) are skipped as "needs a suffix".
ninfer_add_test(ninfer_cache_prefix_publish_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_cache_prefix_publish.cpp")

# task-69: LOOP auto-discovery index placement. The stock auto-loaded adapter starts in T=1 bypass
# and must keep the recipe's Device leaf index; only an explicit T>=2 startup requests the
# mapped-host leaf/coarse planes that pay for the full-KV graph plan.
ninfer_add_test(ninfer_loop_index_placement_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_loop_index_placement.cpp"
  LIBRARIES ninfer_engine ninfer_runtime_support ninfer_core)

# task-74: DFlash2 hybrid Finish graph capture. Pure host env/threshold checks plus the real 262K
# profile subset: short Frontier profiles stay captured, capacity-wide 262K/32K buckets excluded
# by the threshold run eagerly. NINFER_DFLASH2_FINISH_GRAPH_HYBRID=0 restores all-bucket capture.
ninfer_add_test(ninfer_dflash2_finish_graph_hybrid_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_dflash2_finish_graph_hybrid.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

# task-77: prefill host staging arena retry/backoff + capacity/slack policy. Pure host header:
# one transient free-VRAM denial must not permanently downgrade prefill to the host alias.
ninfer_add_test(ninfer_prefill_staging_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_staging_policy.cpp")

# task-85: NINFER_VERIFY_HOST_LEG switch for the opt-in mapped host-alias wide-verify body.
ninfer_add_test(ninfer_verify_host_leg_switch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_verify_host_leg_switch.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
