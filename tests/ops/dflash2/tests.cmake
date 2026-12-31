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
