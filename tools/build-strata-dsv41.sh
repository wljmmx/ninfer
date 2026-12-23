#!/usr/bin/env bash
# Build the vendored official Strata DSV41 engine as its own C++20 CMake project.
# Usage: tools/build-strata-dsv41.sh [build-dir] [cuda-architectures]
# Set STRATA_DSV41_BUILD_TESTS=ON to build the upstream host/GPU tests as well.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$repo/engines/strata-dsv41/engine/src/dsv41"
build_dir="${1:-$repo/build-strata-dsv41}"
architectures="${2:-89}"
tests="${STRATA_DSV41_BUILD_TESTS:-OFF}"

if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
    echo "Vendored DSV41 source is missing: $source_dir" >&2
    exit 2
fi

cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_ENABLE_HIP=OFF \
    "-DSTRATA_BUILD_TESTS=$tests" \
    -DSTRATA_BUILD_ID=715c2c3b1 \
    "-DCMAKE_CUDA_ARCHITECTURES=$architectures"
cmake --build "$build_dir" --target strata-dsv41 --parallel

echo "Built: $build_dir/strata-dsv41"
