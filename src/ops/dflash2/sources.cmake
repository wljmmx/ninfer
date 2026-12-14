# The pack-native DFlash2 drafter: a vendored port of Strata origin/main (engine 0.1.79)
# `engine/src/core/dflash2.cpp` (host driver, here pack_drafter.cu) and
# `engine/src/kernels/cuda/dflash2.cu` (the drafter's kernels, here dflash2_kernels.cu verbatim).
# The `strata/...` headers beside the sources are the vendored upstream headers the kernels include.
target_include_directories(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}")

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dflash2_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/pdl_host.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/pack_drafter.cu"
)
