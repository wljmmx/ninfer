find_package(Python3 REQUIRED COMPONENTS Interpreter)

include(cmake/NinferTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
# P2.7 retired the qwen3_5 family name (3e1f056b7); the old test kit under
# tests/models/qwen3_5 still includes the removed namespace and no longer compiles.
# Its replacement lives in tests/models/qwen3_8_flash.
# (include(models/qwen3_5/tests.cmake) is intentionally not restored.)
include(models/qwen3_8_flash/tests.cmake)
include(models/qwen4_35b/tests.cmake)
include(ops/tests.cmake)
