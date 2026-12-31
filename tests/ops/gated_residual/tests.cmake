add_library(ninfer_hc_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/fixtures.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/oracle.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/runner.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/validation.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/fixtures.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/oracle.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/validation.cpp")
ninfer_test_includes(ninfer_hc_test_support)
ninfer_op_oracle_options(ninfer_hc_test_support)
target_link_libraries(ninfer_hc_test_support PUBLIC ninfer_ops)
foreach(form IN ITEMS expand_norm grouped_rmsnorm combine combine_norm)
  ninfer_add_op_test(ninfer_hc_${form}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${form}.cpp"
    LIBRARIES ninfer_hc_test_support)
endforeach()
ninfer_add_op_test(ninfer_hc_mix_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mix.cpp"
  LIBRARIES ninfer_hc_test_support)
# The artifact's separate-weight Q5 form: down/inject as row regions of one quantized object.
ninfer_add_op_test(ninfer_hc_mix_q5_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mix_q5.cpp"
  LIBRARIES ninfer_hc_test_support)
# Opt-in wide BF16-TC fused pair (T=9..24, NG4 T=25..32): pure host policy checks.
ninfer_add_op_test(ninfer_hc_fused_wide_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fused_wide_host.cpp"
  LIBRARIES ninfer_ops)
# Opt-in wide BF16-TC fused pair: GPU parity against the unfused route, FUSE_RED and
# injection-input alias checks (T=9..32, widths 512/2048/2560, ranks 64/256/320).
ninfer_add_op_test(ninfer_hc_fused_wide_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fused_wide.cpp"
  LIBRARIES ninfer_hc_test_support)
# Opt-in wide BF16-TC fused pair: the startup planner's scratch reservation (wide scratch over
# the mix scratch for the wide token counts a rectangle reaches; T=9..32; 512x64/2048x256/2560x320).
# Host-only, no CUDA device.
ninfer_add_op_test(ninfer_hc_fused_wide_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fused_wide_plan.cpp"
  LIBRARIES ninfer_ops)
