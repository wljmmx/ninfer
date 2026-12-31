# The pack-native DFlash2 drafter: a vendored port of Strata origin/main (engine 0.1.79)
# `engine/src/core/dflash2.cpp` (host driver, here pack_drafter.cu) and
# `engine/src/kernels/cuda/dflash2.cu` (the drafter's kernels, here dflash2_kernels.cu verbatim).
# The `strata/...` headers beside the sources are the vendored upstream headers the kernels include.
target_include_directories(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}")

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dflash2_kernels.cu"
  # Tree-16 calibrated selector (Strata v0.2.47 b2f155e9c): separate TU so the vendored
  # dflash2_kernels.cu stays verbatim. Unused until a tree verification pass is wired; see
  # docs/maintainer/dflash2-tree16-v0247-port.md.
  "${CMAKE_CURRENT_LIST_DIR}/dflash2_tree16.cu"
  # Tree-16 PLE per-node convolution + norm (task-51): its own TU so the tree PLE work does not
  # widen the merge surface of the tree accept/selector file.
  "${CMAKE_CURRENT_LIST_DIR}/tree16_ple.cu"
  "${CMAKE_CURRENT_LIST_DIR}/pdl_host.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/pack_drafter.cu"
)
