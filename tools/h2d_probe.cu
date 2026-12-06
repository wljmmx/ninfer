// P3.0 probe 2: what does the H2D leg actually deliver on this box?
// The decode path copies one expert slot (1 MiB) at a time through a pinned slab and the run logs
// report ~13.9 GB/s. This measures three shapes so the number can be attributed: one bulk copy,
// many 1 MiB copies on one stream, and many 1 MiB copies on four streams.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_));                              \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static float gbps(size_t bytes, float ms) { return (float)((double)bytes / (ms * 1e6)); }

int main(int argc, char** argv) {
    const size_t gib = (argc > 1) ? (size_t)std::atoll(argv[1]) : 1;
    const size_t bytes = gib << 30;
    const size_t slice = 1u << 20;
    const size_t slices = bytes / slice;
    const int streams_n = 4;

    void* host = nullptr;
    CK(cudaHostAlloc(&host, bytes, cudaHostAllocPortable));
    void* device = nullptr;
    CK(cudaMalloc(&device, bytes));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));

    CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    // shape 1: one bulk transfer
    CK(cudaEventRecord(a));
    CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    std::printf("bulk   %6.1f MiB : %8.3f ms -> %6.2f GB/s\n", (double)bytes / (1 << 20), ms,
                gbps(bytes, ms));

    // shape 2: the uploader's real shape, 1 MiB at a time on one stream
    CK(cudaEventRecord(a));
    for (size_t i = 0; i < slices; ++i)
        CK(cudaMemcpyAsync((char*)device + i * slice, (char*)host + i * slice, slice,
                           cudaMemcpyHostToDevice));
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    std::printf("1 MiB x %zu, 1 stream : %8.3f ms -> %6.2f GB/s\n", slices, ms, gbps(bytes, ms));

    // shape 3: the same 1 MiB slices spread over four streams
    cudaStream_t s[4];
    for (int i = 0; i < streams_n; ++i) CK(cudaStreamCreate(&s[i]));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (size_t i = 0; i < slices; ++i) {
        cudaStream_t st = s[i % streams_n];
        CK(cudaMemcpyAsync((char*)device + i * slice, (char*)host + i * slice, slice,
                           cudaMemcpyHostToDevice, st));
    }
    for (int i = 0; i < streams_n; ++i) CK(cudaStreamSynchronize(s[i]));
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    std::printf("1 MiB x %zu, 4 streams: %8.3f ms -> %6.2f GB/s\n", slices, ms, gbps(bytes, ms));

    for (int i = 0; i < streams_n; ++i) CK(cudaStreamDestroy(s[i]));
    CK(cudaFree(device));
    CK(cudaFreeHost(host));
    return 0;
}
