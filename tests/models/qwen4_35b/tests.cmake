# The registry row of the qwen4exp schema's second released shape (Qwen4-35B-A3B). The geometry is
# the contract: an artifact of this schema is routed to a family row by what it declares.
ninfer_add_test(ninfer_qwen4_35b_family_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_family.cpp"
  LIBRARIES ninfer_model_runtime)

# task-100 P1: separate optional MTP QSA cache plan and per-lane snapshot/rollback bookkeeping.
# CPU-only (layout planning + pure host state), no GPU or artifact.
ninfer_add_test(ninfer_qwen4_35b_mtp_qsa_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_qsa_state.cpp"
  LIBRARIES ninfer_engine ninfer_core)

# task-100 P1: allocate the separate MTP QSA cache on GPU and round-trip its per-lane raw tail
# snapshot bytes. Requires a CUDA device (returns 77 without one).
ninfer_add_test(ninfer_qwen4_35b_mtp_qsa_gpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_qsa_gpu.cpp"
  LIBRARIES ninfer_engine ninfer_core)
