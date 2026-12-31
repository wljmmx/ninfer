ninfer_add_op_test(ninfer_ple_conv_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_conv.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_ple_gate_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gate.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_ple_lookup_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lookup.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_ple_state_extract_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_extract.cpp"
  LIBRARIES ninfer_ops)

# task-51: host-only Tree-16 PLE per-node contract. Ancestor-path n-gram hash rows (chain equals
# ple_hash; siblings never share a tail), ancestor convolution sources (chain reduces to the
# contiguous prefix; single-path vs chain bit identical), accepted-path hash tail.
ninfer_add_op_test(ninfer_tree16_ple_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_ple.cpp"
  LIBRARIES ninfer_ple)
