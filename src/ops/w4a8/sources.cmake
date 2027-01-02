# The W4A8 routes drive the int8 tensor-core mma.sync m16n8k32 instruction, which needs
# sm_80 or higher. Turing (sm_75, the rtx2080ti target) has no INT8 tensor core, so the real
# w4a8_gemm.cu cannot be compiled for that architecture; the stub keeps the library linkable
# and makes every *_supported() query return false so the planner falls back to the bf16/q4/q5
# kernels Turing supports natively.
if(NINFER_TARGET STREQUAL "rtx2080ti")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/w4a8_stub.cu"
  )
else()
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/w4a8_gemm.cu"
  )
endif()
