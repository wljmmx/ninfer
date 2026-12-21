target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/ggml_experts.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ggml_grouped_prefill.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ggml_iq_fused.cu"
)
