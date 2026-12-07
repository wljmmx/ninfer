# The registry row of the qwen4exp schema's second released shape (Qwen4-35B-A3B). The geometry is
# the contract: an artifact of this schema is routed to a family row by what it declares.
ninfer_add_test(ninfer_qwen4_35b_family_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_family.cpp"
  LIBRARIES ninfer_model_runtime)