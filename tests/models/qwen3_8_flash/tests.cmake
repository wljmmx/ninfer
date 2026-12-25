# port (sm_89): the QSA block-selection plan. The index plane, the tail state pool and the two
# stateful ops' scratch are sized from one place, and the transient side is delegated to the ops'
# own capacity queries so a controller dial that widens the interval can never leave the plan
# behind execution. It lives with the family because only this family has indexed layers.
ninfer_add_test(ninfer_qsa_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_plan.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)

# task-18: runtime resize of the streamed QSA host tier - pinned window rebuild + device slot
# reallocation on a tiny geometry (no weights); GPU-only, skips cleanly without a device.
ninfer_add_test(ninfer_qsa_stream_runtime_resize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_stream_runtime_resize.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)
set_tests_properties(ninfer_qsa_stream_runtime_resize_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")

ninfer_add_test(ninfer_qwen3_8_flash_config_bindings_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config_bindings.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_ple_disk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_disk.cpp"
  LIBRARIES ninfer_ple ninfer::json)

# NINFER_PLE_ROW_LRU=1: the PLE row cache's 8-way true-LRU eviction order versus the historical
# 4-way round-robin, plus the small-budget fallback and cached-vs-miss decoded words.
ninfer_add_test(ninfer_qwen3_8_flash_ple_row_lru_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_row_lru.cpp"
  LIBRARIES ninfer_ple ninfer::json)

# port (sm_89): the q4_g64 table encoding the shipped artifact declares. The host row decoder is
# checked word for word against the shipped q4 kernel (a one-hot linear) and against the artifact
# codecs' independent logical decoder, then end to end through the disk table's two-row planes.
ninfer_add_test(ninfer_qwen3_8_flash_ple_q4_row_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_q4_row.cpp"
  LIBRARIES ninfer_ple ninfer_ops ninfer_linear_test_support ninfer::json)
set_tests_properties(ninfer_qwen3_8_flash_ple_q4_row_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")

# port (sm_89): the PLE layer end to end at the artifact's geometry - one [12800,2560] projection,
# the per-stream gate, the four-tap convolution folded into the residual, and the history pool that
# advances by the accepted prefix. Numeric gates reuse the Ops' own criteria.
ninfer_add_test(ninfer_qwen3_8_flash_ple_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_layer.cpp"
  LIBRARIES ninfer_ple ninfer_ops)
set_tests_properties(ninfer_qwen3_8_flash_ple_layer_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")

# port (sm_89): PLE wired into the text block. A two-block stack whose second block carries PLE,
# driven through the owner text.cpp calls, with the embedding gathered from a real NF4 table on
# disk; the off path (no PLE block) is the baseline it compares word for word.
ninfer_add_test(ninfer_qwen3_8_flash_ple_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_block.cpp"
  LIBRARIES ninfer_ple ninfer_ops ninfer::json)
set_tests_properties(ninfer_qwen3_8_flash_ple_block_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")

# port (sm_89): multi-sequence passes. A verify rectangle applies the layer over every candidate
# column but may only advance the history by the accepted prefix, and a merged prefill advances each
# sequence's own slot; both are compared against the same sequences run alone.
ninfer_add_test(ninfer_qwen3_8_flash_ple_multiseq_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_multiseq.cpp"
  LIBRARIES ninfer_ple ninfer_ops ninfer::json)
set_tests_properties(ninfer_qwen3_8_flash_ple_multiseq_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")

ninfer_add_test(ninfer_qwen3_8_flash_parameters_banked_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_parameters_banked.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_qwen3_8_flash_projection_dispatch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection_dispatch.cpp"
  LIBRARIES ninfer_model_runtime)

# port (sm_89): A2 - one Qwen4Exp MoE layer end to end through ffn(). The routed term over three
# banks (gate/up each I rows, down [H,I]), the shared expert as its own Q5 projection pair, and the
# two residual seams that form implies (routed into the epilogue, shared through scaled_add).
ninfer_add_test(ninfer_qwen3_8_flash_moe_split_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_split_layer.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_qwen3_8_flash_moe_split_layer_test PROPERTIES
  SKIP_RETURN_CODE 77
  LABELS "gpu")
