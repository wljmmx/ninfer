cmake_minimum_required(VERSION 3.28)

# P0.7: the build must notice a header edit. CMake's Ninja generator tracks nvcc dependencies
# through a depfile (`deps = gcc`); the default is on, but it is stated here because a build tree
# whose depfiles were deleted (copied, cleaned, or restored from an archive) keeps stale objects
# and silently links a binary built against an older struct layout - that is how the 35B crashed.
set(CMAKE_DEPENDS_USE_COMPILER ON)
set(CMAKE_CUDA_DEPFILE_FORMAT gcc)

# The current implementation supports two single-GPU targets: RTX 4090 class Ada
# devices (sm_89) and RTX 5090 class Blackwell devices (sm_120a). The target
# selection owns the architecture and validates it before CUDA compiler detection
# so CMake never injects a generic host-toolchain default or accepts an unsupported
# target.
include(cmake/NinferPlatform.cmake)

project(ninfer LANGUAGES C CXX CUDA)
ninfer_validate_target()

# --- Architecture feature gates ------------------------------------------------
# sm_120a adds Blackwell-only execution paths: TMA bulk tensor copies, warp-specialized
# producer/consumer kernels built on setmaxnreg + mbarrier, block-scaled
# kind::mxf8f6f4 / kind::mxf4nvf4 tensor core MMA, and the NVFP4 weight codecs.
# Ada (sm_89) and Turing (sm_75) implement none of those, so those paths are compiled
# out and dispatch falls back to the cp.async + ldmatrix + mma.sync execution models
# that both architectures support natively (including the plain E4M3 FP8 tensor core
# form; the K8V4 KV cache's CUDA 13 conversion intrinsics run on both as well, so its
# gate is defined unconditionally).
#
# sm_75 (RTX 2080 Ti, Turing) is a third target: on this branch it is a skeleton
# (see cmake/NinferPlatform.cmake and docs/maintainer/sm75-port-plan.md). Turing has
# no BF16/FP8 tensor cores and no cp.async (all sm_80+/sm_89+ features), so the sm_89
# fallback kernels do not run on it until the port lands; when it does, the same
# product surface as sm_89 applies, with the groupwise-int artifact as the primary
# 2080 Ti artifact. NVFP4 artifacts and NVFP4 KV storage are rejected with explicit
# errors, as on sm_89.
if(NINFER_TARGET STREQUAL "rtx5090")
  add_compile_definitions(NINFER_ARCH_SM120=1 NINFER_ENABLE_TMA=1 NINFER_ENABLE_NVFP4=1
    NINFER_ENABLE_K8V4=1)
  # audit K6: NINFER_ENABLE_BLOCK_SCALED_MOE_MMA (the block-scaled NVFP4 MoE expert kernels,
  # src/ops/moe/kernels/cuda/block_scaled/nvfp4/launch.cu) deliberately stays off until those
  # kernels have been run on real Blackwell hardware; add it to the definitions above to compile
  # them in. The sm_89/sm_75 builds never define the NVFP4 feature macro, so they cannot reach
  # them.
  set(NINFER_ENABLE_NVFP4 ON)
elseif(NINFER_TARGET STREQUAL "rtx2080ti")
  add_compile_definitions(NINFER_ARCH_SM75=1 NINFER_ENABLE_K8V4=1)
  set(NINFER_ENABLE_NVFP4 OFF)
else()
  add_compile_definitions(NINFER_ARCH_SM89=1 NINFER_ENABLE_K8V4=1)
  set(NINFER_ENABLE_NVFP4 OFF)
endif()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_APPS "Build the NInfer CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_BUILD_STRATA_DSV41
  "Make the separate Strata DSV41 standalone engine an on-demand build target" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Device code stays at 20 on purpose. nvcc 13.4 lists c++23 in --std and the help says it "also
# turns on the corresponding dialect flag for the host compiler", but the implementation does not
# follow: with -std=c++23 it still drives cudafe++ as "--ms_c++14" (verified with nvcc -v) and warns
# that the flag is being ignored. That is why .cu code then fails on std::string_view -- a C++17
# facility, absent from the C++14 mode it actually used. Forwarding the host spelling through
# -Xcompiler does not help (/std:c++latest and /std:c++23preview both end in cudafe++ dying).
# On MSVC the CXX standard above becomes /std:c++latest; there is no /std:c++23.
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS ninfer_link=1)
  set(CMAKE_JOB_POOL_LINK ninfer_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(NINFER_BUILD_PRODUCT_SUPPORT OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_PRODUCT_SUPPORT ON)
endif()

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  message(FATAL_ERROR
    "NInfer requires CUDA 12.8 or newer; found CUDA compiler "
    "${CMAKE_CUDA_COMPILER_VERSION}")
endif()

# --- Host toolchain tuning ----------------------------------------------------
if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  add_compile_options(
    # MSVC Host C/C++. /utf-8 forces UTF-8 source and execution charset: spdlog's bundled
    # fmt static-asserts Unicode support without it, and vendored sources contain UTF-8
    # string literals that code-page decoding would corrupt.
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:C,CXX>:/O2>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Ob3>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Oi>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Ot>
    $<$<COMPILE_LANGUAGE:C,CXX>:/arch:AVX2>

    # NVCC Host Pass-through
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Ob3>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Oi>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Ot>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>
  )
  # The static CUDA runtime drags in the static CRT (libcmt), which conflicts with
  # the dynamic CRT used by the product binaries; drop the static copy at link time.
  add_link_options("LINKER:/NODEFAULTLIB:LIBCMT")
endif()

# ptxas resource reporting: host-toolchain independent and has no codegen effect, so it
# applies on every platform. Exact register counts and spill reports are the baseline
# for per-architecture kernel tuning.
add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
  $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>
)

include(cmake/Dependencies.cmake)
include(cmake/NinferTargets.cmake)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

# The vendored Strata DSV41 engine is intentionally not added as a subdirectory. The NInfer root
# applies C++23 and global NINFER/CUDA compile options, while the upstream standalone target is
# configured for C++20 with its own per-ISA vector flags. Keep its build in a separate CMake tree.
# The target is on demand (not ALL), so the existing Qwen build and its outputs are unchanged.
if(NINFER_BUILD_STRATA_DSV41)
  set(_ninfer_dsv41_source
    "${CMAKE_CURRENT_SOURCE_DIR}/engines/strata-dsv41/engine/src/dsv41")
  set(_ninfer_dsv41_build "${CMAKE_BINARY_DIR}/strata-dsv41")
  set(_ninfer_dsv41_configure
    "${CMAKE_COMMAND}" -S "${_ninfer_dsv41_source}" -B "${_ninfer_dsv41_build}"
    -G "${CMAKE_GENERATOR}"
    "-DCMAKE_BUILD_TYPE=Release"
    "-DSTRATA_ENABLE_CUDA=ON"
    "-DSTRATA_ENABLE_HIP=OFF"
    "-DSTRATA_BUILD_TESTS=OFF"
    "-DSTRATA_BUILD_ID=715c2c3b1"
    "-DCMAKE_CUDA_ARCHITECTURES=${NINFER_CUDA_ARCHITECTURE}")
  if(CMAKE_GENERATOR_PLATFORM)
    list(APPEND _ninfer_dsv41_configure -A "${CMAKE_GENERATOR_PLATFORM}")
  endif()
  if(CMAKE_GENERATOR_TOOLSET)
    list(APPEND _ninfer_dsv41_configure -T "${CMAKE_GENERATOR_TOOLSET}")
  endif()
  if(CMAKE_CUDA_COMPILER)
    list(APPEND _ninfer_dsv41_configure "-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
  endif()
  if(CMAKE_CXX_COMPILER)
    list(APPEND _ninfer_dsv41_configure "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
  endif()
  add_custom_target(strata-dsv41
    COMMAND ${_ninfer_dsv41_configure}
    COMMAND "${CMAKE_COMMAND}" --build "${_ninfer_dsv41_build}"
            --config "$<CONFIG>" --target strata-dsv41 --parallel
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Building the vendored Strata DSV41 engine in its isolated C++20 build tree"
    VERBATIM
    USES_TERMINAL)
endif()
