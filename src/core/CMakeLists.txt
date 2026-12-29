# port (sm_89): the bench CPU execution layer. Upstream implements the topology and affinity
# API with hwloc; the Win32 implementation keeps the same header and semantics, which is the
# only platform this tree ships. Linux support is left to the bench tree.
add_library(ninfer_cpu STATIC
  cpu/system_windows.cpp
  cpu/task_pool.cpp
  cpu/executor.cpp
)
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE Threads::Threads)

add_library(ninfer_core STATIC
  arena.cu
cuda_host.cpp
memory.cpp
  memory_arena.cpp
  expert_cache.cpp
  expert_route_adaptive.cu
  vmm_pool.cpp
weight_bank.cpp
  device.cu
  dtype.cpp
  nf4.cpp
  host_worker_pool.cpp
  gdn_replay_records.cpp
  cyclic_kv_cache.cpp
  host_context_arena.cpp
  host_kv_arena.cpp
  kv_spill_file.cpp
  paged_kv_cache.cpp
  linear_attention_state.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  q8_0_transcode.cpp
  decode_graph.cpp
)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_archive(ninfer_core)
target_link_libraries(ninfer_core PUBLIC ninfer_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
# port (sm_89): VmmPool drives the driver VMM entry points directly.
target_link_libraries(ninfer_core PUBLIC CUDA::cuda_driver)
# core/resp.h is a header-only Winsock client: every translation unit that instantiates
# RespClient (directly or via checkpoint_tier.h / redis_kv_tier.h) references the ws2_32
# import symbols, and those units live in every library that consumes core headers
# (model_runtime's context_transaction.cpp is the one the test exes actually pull in).
# The dependency belongs to the header's owner, so propagate it like cudart: any exe
# that links core - directly or transitively - gets ws2_32 on Windows.
target_link_libraries(ninfer_core PUBLIC $<$<PLATFORM_ID:Windows>:ws2_32>)
