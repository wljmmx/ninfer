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

# Host-only: R4b compact active-row streamed index layout - logical row -> compact row/block
# mapping, checkpoint base conversion (inactive lanes rejected), kernel cache argument defaults,
# and the index bytes/headroom formulas used by the state-profile preflight.
ninfer_add_op_test(ninfer_qsa_index_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_index_layout.cpp"
  LIBRARIES ninfer_ops)

# Host-only: numeric core for the reserved rk4v4 INT8 IMMA prompt-attention path (task-9) -
# NINFER_QSA_RK4V4_I8 policy, split2 bounds, rk4v4 nibble convention, and the QK / PV / full
# attention-row simulations against an FP64 reference and against the current FP16 path.
ninfer_add_op_test(ninfer_qsa_rk4v4_i8_math_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_rk4v4_i8.cpp"
  LIBRARIES ninfer_ops)

# Host-only: streamed-KV slot-budget chunk planner (task-22, Strata f4206a902 A3) - the
# selected_blocks+2 budget, kv_stream_max_rows_per_chunk, and the 262K bench overflow threshold
# (n_slots=32768 -> 131072 tokens) that the direct branch's chunked resolve/attention fixes.
ninfer_add_op_test(ninfer_qsa_kv_stream_chunk_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_chunk_plan.cpp"
  LIBRARIES ninfer_ops)

# Host-only: streamed-KV host-pin fallback policy (task-22, Strata 71d0c1038 A7 part 3) -
# NINFER_QSA_DEVICE_RESIDENT / NINFER_QSA_HOST_PIN_FALLBACK precedence over explicit geometry envs
# and the device-resident slot-bytes arithmetic.
ninfer_add_op_test(ninfer_qsa_kv_stream_pin_fallback_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_pin_fallback.cpp"
  LIBRARIES ninfer_ops)

# Host-only: QSA three-tier policy (task-28) - direct-branch eligibility + demand routing, A3
# overflow-chunk opt-in, budget-aware n_slots/window selection (explicit env wins; performance
# window raise within pinned budget) and the A7 device-resident VRAM fit check.
ninfer_add_op_test(ninfer_qsa_tier_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_tier_policy.cpp"
  LIBRARIES ninfer_ops)

# Host-only: Tree-16 QSA tree-aware verify planner/reference (task-52) - frame validation,
# chain/staging plan, logical selection -> physical ancestor cells remap, single-path vs chain
# dense/sparse reference consistency, sibling isolation, accept commit plan (in place), and the
# qsa_tree16_device_ready == false gating marker.
ninfer_add_op_test(ninfer_qsa_tree16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_tree16.cpp"
  LIBRARIES ninfer_ops)
