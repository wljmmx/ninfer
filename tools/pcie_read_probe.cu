// P3.0 probe: how fast can an sm_89 kernel stream weights straight out of mapped host memory?
// The decode path stages every non-resident expert through a pinned slab (~13.9 GB/s here); the
// alternative Strata uses is to let the GPU read the pinned tier in place. This measures the
// second option on this box: contiguous 1 MiB expert-shaped reads, 16x16 B per warp iteration.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_));                              \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

// Each block owns one 1 MiB slice per pass and reads it as float4; the sum is folded to one value
// so nothing can be optimised away, and the access pattern stays contiguous like an expert body.
__global__ void read_host(const float4* __restrict__ src, size_t floats4_per_block, unsigned passes,
                          float* __restrict__ sink) {
    const size_t base = (size_t)blockIdx.x * floats4_per_block;
    float acc = 0.0f;
    for (unsigned p = 0; p < passes; ++p) {
        for (size_t i = threadIdx.x; i < floats4_per_block; i += blockDim.x) {
            const float4 v = src[base + i];
            acc += v.x + v.y + v.z + v.w;
        }
    }
    if (acc == 1234.5678f) {  // never true; keeps the loads live
        sink[blockIdx.x] = acc;
    }
}

int main(int argc, char** argv) {
    const size_t gib = (argc > 1) ? (size_t)std::atoll(argv[1]) : 2;
    const size_t bytes = gib << 30;
    const unsigned passes = (argc > 2) ? (unsigned)std::atoi(argv[2]) : 8;

    void* host = nullptr;
    CK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    std::printf("pinned %.2f GiB\n", (double)bytes / (1 << 30));
    {
        auto* p = static_cast<float*>(host);
        for (size_t i = 0; i < bytes / sizeof(float); i += 4096) p[i] = 1.0f;
    }

    void* device = nullptr;
    CK(cudaHostGetDevicePointer(&device, host, 0));
    float* sink = nullptr;
    CK(cudaMalloc(&sink, 4096 * sizeof(float)));

    const size_t slice = 1u << 20;  // 1 MiB = one expert slot
    const size_t blocks = bytes / slice;
    const int threads = 256;
    const size_t floats4_per_block = slice / sizeof(float4);

    // warm the mapping, then time `passes` full sweeps of the whole buffer
    read_host<<<(unsigned)blocks, threads>>>(static_cast<const float4*>(device), floats4_per_block,
                                             1, sink);
    CK(cudaDeviceSynchronize());

    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    read_host<<<(unsigned)blocks, threads>>>(static_cast<const float4*>(device), floats4_per_block,
                                             passes, sink);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));

    const double moved = (double)bytes * passes;
    std::printf("blocks=%zu threads=%d passes=%u elapsed=%.3f ms -> %.2f GB/s from mapped host\n",
                blocks, threads, passes, ms, moved / (ms * 1e6));

    CK(cudaFree(sink));
    CK(cudaFreeHost(host));
    return 0;
}
