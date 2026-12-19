target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/weights.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/block_scaled/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/block_scaled/shared.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/groupwise_int/grouped_swiglu.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/groupwise_int/grouping.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/routing/route.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/host_handoff.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/pool_admit.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/pool_seat.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/expert_table.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/route_slots.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/prefetch_select.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/pred_ring.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/ring_admission.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/groupwise_int/token_swiglu.cu"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_route/bf16/shapes/h2048_e256_k8.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_route/bf16/shapes/h2560_e512_k10.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_route/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/fp8/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/nvfp4/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/q4_q6/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/topk_softmax_swiglu_moe/q8_q8/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/fp8/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/nvfp4/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/q4_q5/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/q4_q6/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/q4_q6/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/q8_q8/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/ggml/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cuda/ggml/shapes/h2560_i640_e512_k10/dispatch.cpp"
)
include("${CMAKE_CURRENT_LIST_DIR}/routed_swiglu/cpu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ggml/sources.cmake")

target_sources(ninfer_nvfp4_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/block_scaled/nvfp4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/cuda/block_scaled/fp8/launch.cu"
)


