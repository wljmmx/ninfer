ninfer_add_op_test(ninfer_qsa_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_input_projection.cpp"
  LIBRARIES ninfer_linear_test_support)

# The real Qwen4Exp artifact stores this layer's projections as Q4/Q5 row regions of shared
# parents, which the fused Op above does not register. Its separate-row route is pinned here.
ninfer_add_op_test(ninfer_qsa_input_proj_q4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_input_projection_q4.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_qsa_tail_extract_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tail_extract.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_indexer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_indexer.cpp"
  LIBRARIES ninfer_ops)

# Host-only: the canonical decode split window (splits independent of tokens*batch) and the
# partial workspace peak it prices. GPU equivalence is covered by the Op tests below.
ninfer_add_op_test(ninfer_qsa_sparse_gqa_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_sparse_gqa_plan.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_sparse_gqa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_gqa.cpp"
  LIBRARIES ninfer_ops)

# The merged batch's row equivalence: both arms are built with the same (tokens, batch, envelope)
# so sparse_gqa_plan resolves one plan for both; the single-row arm's other columns are inert.
ninfer_add_op_test(ninfer_qsa_batch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_batch.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_streamed_gqa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_streamed_gqa.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_streamed_indexer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_streamed_indexer.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_streamed_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_streamed_prepare.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_streamed_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_streamed_layer.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_stream_host_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_stream_host_tier.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_kv_stream_host_upload_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_host_upload.cpp"
  LIBRARIES ninfer_ops)

# Host-only: the host-tier demand query-window planner (task-41) - the guaranteed-fit window
# from the slot count and the per-query selection cap, and the cross-layer / C1..C8 window state
# machine that qsa_layer.cpp drives. Pure arithmetic, no GPU needed.
ninfer_add_op_test(ninfer_qsa_demand_group_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_demand_group_plan.cpp"
  LIBRARIES ninfer_ops)

# Host-only: the eager host-tier direct-branch incremental pin cursor (qsa_layer.cpp) - first pin,
# tail growth, repeated/short prefixes, window-epoch reset, active-row growth, loop passes, and a
# failing pin batch that must not advance the remembered prefix. Pure arithmetic, no GPU needed.
ninfer_add_op_test(ninfer_qsa_eager_pin_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_eager_pin.cpp"
  LIBRARIES ninfer_ops)

# Host-only: numeric core for the reserved rk4v4 INT8 IMMA prompt-attention path (task-9) -
# NINFER_QSA_RK4V4_I8 policy, split2 bounds, rk4v4 nibble convention, and the QK / PV / full
# attention-row simulations against an FP64 reference and against the current FP16 path.
ninfer_add_op_test(ninfer_qsa_rk4v4_i8_math_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_rk4v4_i8.cpp"
  LIBRARIES ninfer_ops)
