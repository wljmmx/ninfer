include(cmake/NinferBenchmarks.cmake)
include(ops/benchmarks.cmake)
include(inference/benchmarks.cmake)
include(context_cost/benchmarks.cmake)
# P2.7 retired the qwen3_5 family name (3e1f056b7); the round benches under
# bench/models/qwen3_5 still name the removed namespace and no longer compile.
# The product harness (ninfer_bench, bench/inference) is unaffected.
# include(models/qwen3_5/benchmarks.cmake)
