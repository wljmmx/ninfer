# Host-only: DFlash2 Tree-16 T16-B plan contract (selector slot output -> TreePlan16 -> best spine).
# Pure host code, no CUDA/model; the calibrated selector itself is covered by
# src/ops/dflash2/tree16_host_test.cpp (standalone).
ninfer_add_op_test(ninfer_tree16_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_plan.cpp"
  LIBRARIES ninfer_ops)

# Host-only: Tree-16 T16-C verify frame + visibility/ancestor mask contract (chain degeneration,
# branching mask, non-monotone positions, random selector plans, tail/clamp, gate cases).
ninfer_add_op_test(ninfer_tree16_verify_frame_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_verify_frame.cpp"
  LIBRARIES ninfer_ops)

# Host-only: Tree-16 T16-D per-node state contract (35B 16-column KV/GDN/PLE VRAM scratch budget,
# exhaustive/random DFS schedule replay, greedy accept vs walk_tree16_greedy, tier budget gate).
ninfer_add_op_test(ninfer_tree16_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_state.cpp"
  LIBRARIES ninfer_ops)

# Host-only: Tree-16 T16 task-73 per-round metadata cache contract shared by the QSA tree verify
# and streamed accept commit hot paths (one device read per round, never per layer).
ninfer_add_op_test(ninfer_tree16_round_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_round_cache.cpp"
  LIBRARIES ninfer_ops)

# Host-only: T16 task-78 NINFER_DF2_TREE16_SINK opt-in switch (default off) + log_z_tail plumbing
# contract (PackDrafter::select_tree16 trailing const float*; both linear_topk overloads trailing
# Tensor* log_z_tail = nullptr). Numerical effect is covered by GPU A/B.
ninfer_add_op_test(ninfer_tree16_tail_sink_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_tail_sink.cpp"
  LIBRARIES ninfer_ops)

# Host-only: T16 task-81 EV tree-width clipping (Strata Rtx30SpecSelector port: palette/cap,
# reach decay, GDN rejection penalty, context buckets, hysteresis, online ms EWMA) and the ninfer
# auto gate (explicit env wins; unset stays OFF until kTree16CalAutoDefaultOn flips, then
# draft_conf<=0 && k>=8 && greedy/no-grammar).
ninfer_add_op_test(ninfer_tree16_ev_width_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_ev_width.cpp"
  LIBRARIES ninfer_ops)

# Host-only: T16 task-87 opt-in verify-rectangle trim (NINFER_DF2_TREE16_TRIM default off): trim
# env parsing, W=T rule (CAL+EV+trim+batch==1+2<=T<width+non-linear), Finish frame-columns gate,
# trimmed frame geometry (columns=T, no inert tail) and accept boundaries at active_T=T.
ninfer_add_op_test(ninfer_tree16_trim_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_trim.cpp"
  LIBRARIES ninfer_ops)
