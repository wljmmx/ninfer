# Host-only: DFlash2 Tree-16 T16-B plan contract (selector slot output -> TreePlan16 -> best spine).
# Pure host code, no CUDA/model; the calibrated selector itself is covered by
# src/ops/dflash2/tree16_host_test.cpp (standalone).
ninfer_add_op_test(ninfer_tree16_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_plan.cpp"
  LIBRARIES ninfer_ops)
