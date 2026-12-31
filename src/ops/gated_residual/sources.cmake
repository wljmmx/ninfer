target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/gated_residual.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fused.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mix/mix.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/operands_split.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mix/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mix/launch_q5.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernel/fused_gr.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wide_pair.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernel/fused_gr_wide.cu")
