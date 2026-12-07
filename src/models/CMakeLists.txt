# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp config_json.cpp text_core.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops ninfer_ple)

add_library(ninfer_model_runtime STATIC)
target_sources(ninfer_model_runtime PRIVATE common/ple_stage.cpp common/qsa.cpp)
ninfer_internal_includes(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support
  # The Qwen4Exp text path drives PLE from run_layers (text.cpp), so the disk layer's window
  # owner is a link dependency of the runtime, not only of the PLE tests.
  PRIVATE ninfer_ple ninfer_media_decode ninfer_jinja ninfer_grammar ninfer_xgrammar)
target_include_directories(ninfer_model_runtime PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_model_runtime SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

include(common/text_arch/loading_sources.cmake)
include(common/text_arch/frontend_sources.cmake)
include(common/text_arch/execution_sources.cmake)
include(common/text_arch/program_sources.cmake)
# Each family's own loading and execution sources are listed by that family, so the shared text
# engine never names a family's files.
include(qwen3_8_flash/loading_sources.cmake)
include(qwen3_8_flash/execution_sources.cmake)

# port (sm_89): qwen4-exp PLE disk layer. The table/row-reader/prepare pipeline is CPU only;
# the optional GPU staging owner still links CUDA through ninfer_core. Upstream reads through
# io_uring (core/io) - this tree routes every row read through artifact::InputFile's
# NO_BUFFERING overlapped reads instead.
add_library(ninfer_ple STATIC
  # The shape contract lives with the layer that implements it: `ple_shape()` is what the readers,
  # the prepare service and the kernels size themselves from, so the PLE unit owns its definition.
  common/ple.cpp
  common/text_arch/ple/table.cpp
  common/text_arch/ple/hash.cpp
  common/text_arch/ple/read_queue.cpp
  common/text_arch/ple/page_prefetch.cpp
  common/text_arch/ple/row_reader.cpp
  common/text_arch/ple/prepare.cpp
  common/text_arch/ple/gpu.cpp
  common/text_arch/execution/ple_layer.cpp
)
ninfer_internal_includes(ninfer_ple)
target_link_libraries(ninfer_ple PUBLIC ninfer_artifact ninfer_core ninfer_ops)
