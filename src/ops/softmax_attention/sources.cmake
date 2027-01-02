if(NINFER_TARGET STREQUAL "rtx2080ti")
  # The int8 / rank-compressed KV attention kernels drive the int8 tensor-core mma
  # (m16n8k32.s8) and need sm_80+. Turing (sm_75, the rtx2080ti target) has no INT8 tensor
  # core, so the real launch.cu cannot run there; the stub keeps the library linkable and
  # reports a clear error if a model asks for int8 KV attention on sm_75.
  set(NINFER_INT8_ATTENTION_LAUNCH
    "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/launch_sm75_stub.cu")
else()
  set(NINFER_INT8_ATTENTION_LAUNCH
    "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/launch.cu")
endif()

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/causal_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/launch.cu"
"${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/batch_wide_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/plan.cpp"
  "${NINFER_INT8_ATTENTION_LAUNCH}"
"${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/batch_wide_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/packed_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/context_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/sliding_window_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/dflash2_qwen4_block_attention.cu"
)

target_sources(ninfer_nvfp4_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/tiled_launch.cu"
)


