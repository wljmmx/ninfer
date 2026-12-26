// Microbenchmark for the Q4-35B determinism unification:
//   linear: Q5 linear_add [2048,4096] at every route boundary (T=1..545)
//   router: topk_softmax_route (H=2048,E=256,K=8) at T=1..64
// Usage: ninfer_linrouter_determinism_bench --mode linear|router [--repeat N] [--warmup N] [--cold]

#include "core/arena.h"
#include "core/device.h"
#include "core/weight.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/moe.h"
#include "ninfer_bench_common.h"
#include "quantized_weight.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr std::int32_t kHidden = 2048;
constexpr std::int32_t kRows   = 2048;
constexpr std::int32_t kK      = 4096;
constexpr std::int32_t kExperts = 256;
constexpr std::int32_t kTopK    = 8;

const std::vector<std::int32_t> kLinearTokens{1,  2,  13,  14,  16,  17,  24,  25,  32,  33,
                                               48, 49, 64,  65,  96,  97,  128, 129, 160, 161,
                                               256, 257, 512, 513, 514, 545};
const std::vector<std::int32_t> kRouterTokens{1,  2,  4,  8,  13, 16, 17, 24, 25, 26,
                                               32, 33, 40, 48, 52, 56, 64, 65, 96};

struct Timed {
    double median_us = 0.0;
    double min_us    = 0.0;
    double mean_us   = 0.0;
};

Timed summarize(std::vector<float> samples) {
    if (samples.empty()) { throw std::runtime_error("no timing samples"); }
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (float value : samples) { sum += value; }
    return {static_cast<double>(samples[samples.size() / 2]) * 1000.0,
            static_cast<double>(samples.front()) * 1000.0, sum / samples.size() * 1000.0};
}

std::array<float, 2> measure_loop(int warmup, int repeat, cudaStream_t stream,
                                  const std::function<void()>& body) {
    for (int i = 0; i < warmup; ++i) { body(); }
    cudaStreamSynchronize(stream);
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin, stream));
    for (int i = 0; i < repeat; ++i) { body(); }
    CUDA_CHECK(cudaEventRecord(end, stream));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return {ms / static_cast<float>(repeat), ms};
}

void run_linear(int warmup, int repeat, bool cold) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::int32_t max_tokens = kLinearTokens.back();
    DeviceBuffer input            = make_bf16(static_cast<std::size_t>(kK) * max_tokens, 101U);
    DeviceBuffer residual         = make_bf16(static_cast<std::size_t>(kRows) * max_tokens, 103U);
    SavedBuffer residual_initial(residual);
    PackedQuantizedWeight packed =
        make_row_split_weight(QType::Q5_G64_FP16, kRows, kK, kK, 501U);
    const std::size_t workspace_capacity = ops::linear_add_workspace_capacity_bytes(
        QType::Q5_G64_FP16, kRows, kK, 1, max_tokens);
    WorkspaceArena workspace(workspace_capacity > 256 ? workspace_capacity : 256);
    L2FlushBuffer flush(256ULL << 20);
    std::printf("# linear_add q5 rows=%d k=%d mode=%s warmup=%d repeat=%d\n", kRows, kK,
                cold ? "cold" : "hot", warmup, repeat);
    for (const std::int32_t tokens : kLinearTokens) {
        Tensor x(input.p, DType::BF16, {kK, tokens});
        Tensor out(residual.p, DType::BF16, {kRows, tokens});
        workspace.reset();
        const auto body = [&] {
            ops::linear_add(x, packed.weight, out, workspace, stream);
        };
        Timed timing;
        if (!cold) {
            const auto [mean_ms, total_ms] = measure_loop(warmup, repeat, stream, body);
            timing = {mean_ms * 1000.0, mean_ms * 1000.0, mean_ms * 1000.0};
            std::printf("linear T=%-4d median=%8.3f us min=%8.3f us mean=%8.3f us\n", tokens,
                        timing.median_us, timing.min_us, timing.mean_us);
        } else {
            std::vector<float> samples;
            samples.reserve(static_cast<std::size_t>(repeat));
            cudaEvent_t begin, end;
            CUDA_CHECK(cudaEventCreate(&begin));
            CUDA_CHECK(cudaEventCreate(&end));
            for (int i = 0; i < warmup + repeat; ++i) {
                residual_initial.restore(stream);
                flush.evict(stream);
                CUDA_CHECK(cudaEventRecord(begin, stream));
                body();
                CUDA_CHECK(cudaEventRecord(end, stream));
                CUDA_CHECK(cudaEventSynchronize(end));
                float ms = 0.0F;
                CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                if (i >= warmup) { samples.push_back(ms); }
            }
            CUDA_CHECK(cudaEventDestroy(begin));
            CUDA_CHECK(cudaEventDestroy(end));
            timing = summarize(samples);
            std::printf("linear T=%-4d median=%8.3f us min=%8.3f us mean=%8.3f us\n", tokens,
                        timing.median_us, timing.min_us, timing.mean_us);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

void run_router(int warmup, int repeat) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    const CudaExecutionView execution{stream, props.multiProcessorCount, Device::cuda(device)};
    const std::int32_t max_tokens = kRouterTokens.back();
    constexpr std::int32_t kControlRows = kExperts + 1;
    DeviceBuffer control_data =
        make_bf16(static_cast<std::size_t>(kControlRows) * kHidden, 701U, -0.25F, 0.25F);
    DeviceBuffer input_data =
        make_bf16(static_cast<std::size_t>(kHidden) * max_tokens, 702U, -1.0F, 1.0F);
    Weight control{};
    control.payload         = control_data.p;
    control.payload_bytes   = static_cast<std::uint64_t>(kControlRows) * kHidden * sizeof(std::uint16_t);
    control.qtype           = QType::BF16;
    control.qdata           = control_data.p;
    control.n               = kControlRows;
    control.k               = kHidden;
    control.layout          = QuantLayout::Contiguous;
    control.ndim            = 2;
    control.shape[0]        = kControlRows;
    control.shape[1]        = kHidden;
    control.padded_shape[0] = kControlRows;
    control.padded_shape[1] = kHidden;
    control.device          = Device::cuda(device);
    const ops::RouteProfile profile{kHidden, kExperts, kTopK};
    const std::size_t workspace_max =
        ops::topk_softmax_route_workspace_capacity_bytes(profile, 1, max_tokens);
    DeviceBuffer workspace_data(workspace_max);
    std::printf("# router h=%d e=%d k=%d mode=hot warmup=%d repeat=%d\n", kHidden, kExperts, kTopK,
                warmup, repeat);
    for (const std::int32_t tokens : kRouterTokens) {
        const std::size_t workspace_bytes =
            ops::topk_softmax_route_workspace_capacity_bytes(profile, tokens, tokens);
        MemoryArena arena(MemorySpan{workspace_data.p, workspace_bytes, Device::cuda(device)});
        DeviceBuffer ids(static_cast<std::size_t>(kTopK) * tokens * sizeof(std::int32_t));
        DeviceBuffer coefficients(static_cast<std::size_t>(kTopK) * tokens * sizeof(float));
        DeviceBuffer shared(static_cast<std::size_t>(tokens) * sizeof(float));
        Tensor x(input_data.p, DType::BF16, {kHidden, tokens});
        Tensor ids_t(ids.p, DType::I32, {kTopK, tokens});
        Tensor coefficients_t(coefficients.p, DType::FP32, {kTopK, tokens});
        Tensor shared_t(shared.p, DType::FP32, {tokens});
        ops::ExpertRoutes routes{ids_t, coefficients_t};
        const auto body = [&] {
            ops::topk_softmax_route(x, profile, control, routes, shared_t, arena, execution);
        };
        const auto [mean_ms, total_ms] = measure_loop(warmup, repeat, stream, body);
        std::printf("router T=%-3d mean=%8.3f us\n", tokens, mean_ms * 1000.0);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "linear";
        int warmup       = 20;
        int repeat       = 200;
        bool cold        = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--mode" && i + 1 < argc) {
                mode = argv[++i];
            } else if (argument == "--warmup" && i + 1 < argc) {
                warmup = std::atoi(argv[++i]);
            } else if (argument == "--repeat" && i + 1 < argc) {
                repeat = std::atoi(argv[++i]);
            } else if (argument == "--cold") {
                cold = true;
            } else {
                throw std::invalid_argument("unknown argument: " + argument);
            }
        }
        if (mode == "linear") {
            run_linear(warmup, repeat, cold);
        } else if (mode == "router") {
            run_router(warmup, repeat);
        } else {
            throw std::invalid_argument("--mode must be linear or router");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "linrouter_determinism_bench: %s\n", error.what());
        return 1;
    }
}
