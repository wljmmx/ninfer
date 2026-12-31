// Standalone GGML Q8_0 SIMT baseline microbenchmark (development helper).
//
// It includes the production device header `ops/linear/ggml/ggml_gemv.cuh`
// and repeats the shipped `ggml_linear_kernel` launch geometry: four warps per
// 128-thread block, one warp per output row, one lane per 32-value Q8_0 group,
// and the `gemv_row<11>` dot. The kernel body is intentionally a small replica
// because `ggml_linear.cu` has host/cuBLAS dependencies; the arithmetic and
// memory access pattern come from the same production header. Not a CMake
// target and not part of the engine.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ops/linear/ggml/ggml_gemv.cuh"

namespace {

using ninfer::ops::detail::ggml::gemv_row;

__global__ void q8_simt_linear_kernel(const std::uint8_t* __restrict__ weights,
                                      const __nv_bfloat16* __restrict__ x,
                                      __nv_bfloat16* __restrict__ y,
                                      int k, int n, int columns, int row_bytes,
                                      int groups_per_block, int type_bytes) {
    const int warp = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= n) { return; }
    const std::uint8_t* row = weights + static_cast<std::size_t>(warp) * static_cast<std::size_t>(row_bytes);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int column = 0; column < columns; ++column) {
        const float acc = gemv_row<11>(row, x + static_cast<std::size_t>(column) * k, k,
                                       groups_per_block, type_bytes);
        if (lane == 0) {
            y[static_cast<std::size_t>(warp) + static_cast<std::size_t>(column) * n] =
                __float2bfloat16(acc);
        }
    }
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

std::vector<int> parse_tokens(const char* text) {
    std::vector<int> out;
    const char* p = text;
    while (p != nullptr && *p != '\0') {
        char* end = nullptr;
        const long value = std::strtol(p, &end, 10);
        if (end != p && value > 0) { out.push_back(static_cast<int>(value)); }
        if (end == nullptr || *end == '\0') { break; }
        p = end + 1;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    int rows = 5120;
    int k = 5120;
    const char* tokens_text = "1,2,4,8,16,32,64";
    const char* csv_path = nullptr;
    int warmup = 5;
    int repeat = 30;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--rows") { rows = std::atoi(next()); }
        else if (arg == "--k") { k = std::atoi(next()); }
        else if (arg == "--tokens") { tokens_text = next(); }
        else if (arg == "--csv") { csv_path = next(); }
        else if (arg == "--warmup") { warmup = std::atoi(next()); }
        else if (arg == "--repeat") { repeat = std::atoi(next()); }
        else {
            std::fprintf(stderr, "usage: %s --rows N --k K --tokens 1,8,16 --warmup W --repeat R [--csv FILE]\n", argv[0]);
            return 2;
        }
    }
    if (rows <= 0 || k <= 0 || (k % 32) != 0) {
        std::fprintf(stderr, "rows and k must be positive; k must be a multiple of 32\n");
        return 2;
    }
    const std::vector<int> tokens = parse_tokens(tokens_text);
    if (tokens.empty()) {
        std::fprintf(stderr, "no positive --tokens values\n");
        return 2;
    }
    int max_tokens = 0;
    for (const int value : tokens) { max_tokens = std::max(max_tokens, value); }

    const int row_bytes = (k / 32) * 34;
    const std::size_t weight_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_bytes);
    std::vector<std::uint8_t> weights(weight_bytes);
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < k / 32; ++block) {
            const std::size_t off = static_cast<std::size_t>(row) * row_bytes + static_cast<std::size_t>(block) * 34;
            // fp16 0.03125 (0x2800); non-trivial signed int8 codes.
            weights[off + 0] = 0x00;
            weights[off + 1] = 0x28;
            for (int j = 0; j < 32; ++j) {
                const int code = ((block * 13 + row * 7 + j * 17) % 255) - 127;
                weights[off + 2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
            }
        }
    }
    std::vector<__nv_bfloat16> x(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(k));
    for (int t = 0; t < max_tokens; ++t) {
        for (int i = 0; i < k; ++i) {
            const float value = 0.25f * std::sin(0.037f * static_cast<float>(i + 1) + 0.71f * static_cast<float>(t));
            x[static_cast<std::size_t>(t) * k + i] = __float2bfloat16(value);
        }
    }

    std::uint8_t* d_weights = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_y = nullptr;
    check(cudaMalloc(&d_weights, weight_bytes), "cudaMalloc weights");
    check(cudaMalloc(&d_x, x.size() * sizeof(__nv_bfloat16)), "cudaMalloc x");
    check(cudaMalloc(&d_y, static_cast<std::size_t>(rows) * max_tokens * sizeof(__nv_bfloat16)), "cudaMalloc y");
    check(cudaMemcpy(d_weights, weights.data(), weight_bytes, cudaMemcpyHostToDevice), "copy weights");
    check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy x");

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    const dim3 grid(static_cast<unsigned>((rows + 3) / 4));
    const dim3 block(128);

    FILE* csv = nullptr;
    if (csv_path != nullptr) {
        csv = std::fopen(csv_path, "w");
        if (csv == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", csv_path);
            return 1;
        }
        std::fprintf(csv, "rows,k,T,median_us,min_us,mean_us,logical_macs,weight_col_bytes\n");
    }

    for (const int token_count : tokens) {
        for (int w = 0; w < warmup; ++w) {
            q8_simt_linear_kernel<<<grid, block>>>(d_weights, d_x, d_y, k, rows, token_count,
                                                   row_bytes, 1, 34);
        }
        check(cudaGetLastError(), "warmup launch");
        check(cudaDeviceSynchronize(), "warmup sync");
        std::vector<float> samples;
        samples.reserve(static_cast<std::size_t>(std::max(repeat, 1)));
        for (int r = 0; r < std::max(repeat, 1); ++r) {
            check(cudaEventRecord(start), "event record");
            q8_simt_linear_kernel<<<grid, block>>>(d_weights, d_x, d_y, k, rows, token_count,
                                                   row_bytes, 1, 34);
            check(cudaEventRecord(stop), "event record");
            check(cudaEventSynchronize(stop), "event sync");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
            samples.push_back(ms * 1000.0f);
        }
        std::sort(samples.begin(), samples.end());
        double mean = 0.0;
        for (const float sample : samples) { mean += sample; }
        mean /= static_cast<double>(samples.size());
        const double median = samples[samples.size() / 2];
        const double minimum = samples.front();
        const double logical_macs = static_cast<double>(rows) * k * token_count;
        const double weight_col_bytes = static_cast<double>(weight_bytes) * token_count;
        std::printf("rows=%d k=%d T=%d median=%.2f us min=%.2f us mean=%.2f us\n",
                    rows, k, token_count, median, minimum, mean);
        if (csv != nullptr) {
            std::fprintf(csv, "%d,%d,%d,%.3f,%.3f,%.3f,%.0f,%.0f\n", rows, k, token_count,
                         median, minimum, mean, logical_macs, weight_col_bytes);
        }
    }
    if (csv != nullptr) { std::fclose(csv); }
    check(cudaEventDestroy(start), "event destroy");
    check(cudaEventDestroy(stop), "event destroy");
    check(cudaFree(d_y), "cudaFree y");
    check(cudaFree(d_x), "cudaFree x");
    check(cudaFree(d_weights), "cudaFree weights");
    return 0;
}
