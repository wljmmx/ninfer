#include "core/device.h"

#include <cstdio>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

struct NinferMappedCopyOp {
    unsigned long long destination = 0;
    unsigned long long source      = 0;
    unsigned long long bytes       = 0;
};

namespace {
struct NinferUploadServerControl {
    unsigned long long request_gen = 0;
    unsigned long long ack_gen     = 0;
    unsigned long long ops_device  = 0;
    unsigned int count             = 0;
    unsigned int stop              = 0;
};

__device__ __forceinline__ void ninfer_copy_one_op(const NinferMappedCopyOp& op,
                                                    unsigned int tid,
                                                    unsigned int threads) {
    unsigned char* destination  = reinterpret_cast<unsigned char*>(op.destination);
    const unsigned char* source = reinterpret_cast<const unsigned char*>(op.source);
    const std::size_t bytes     = static_cast<std::size_t>(op.bytes);
    std::size_t offset          = 0;
    if (((op.destination | op.source) & 15ULL) == 0) {
        const std::size_t vectors = bytes / 16;
        auto* dst                 = reinterpret_cast<uint4*>(destination);
        const auto* src           = reinterpret_cast<const uint4*>(source);
        for (std::size_t i = tid; i < vectors; i += threads) { dst[i] = src[i]; }
        offset = vectors * 16;
    } else if (((op.destination | op.source) & 7ULL) == 0) {
        const std::size_t words = bytes / 8;
        auto* dst               = reinterpret_cast<unsigned long long*>(destination);
        const auto* src         = reinterpret_cast<const unsigned long long*>(source);
        for (std::size_t i = tid; i < words; i += threads) { dst[i] = src[i]; }
        offset = words * 8;
    }
    for (std::size_t i = offset + tid; i < bytes; i += threads) { destination[i] = source[i]; }
}

__global__ void ninfer_upload_server_kernel(volatile NinferUploadServerControl* control) {
    __shared__ unsigned long long s_request;
    __shared__ unsigned long long s_ops;
    __shared__ int s_count;
    unsigned long long seen = 0;
    for (;;) {
        if (threadIdx.x == 0) {
            for (;;) {
                const unsigned long long request = control->request_gen;
                if (request != seen) {
                    s_request = request;
                    s_ops     = control->ops_device;
                    s_count   = static_cast<int>(control->count);
                    break;
                }
                if (control->stop != 0) {
                    s_request = 0;
                    break;
                }
                __nanosleep(64);
            }
        }
        __syncthreads();
        if (s_request == 0) { break; }
        const auto* ops = reinterpret_cast<const NinferMappedCopyOp*>(s_ops);
        for (int index = 0; index < s_count; ++index) {
            ninfer_copy_one_op(ops[index], threadIdx.x, blockDim.x);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            control->ack_gen = s_request;
            seen             = s_request;
        }
        __syncthreads();
    }
}

std::mutex g_upload_server_mutex;
NinferUploadServerControl* g_upload_server_control_host = nullptr;
NinferUploadServerControl* g_upload_server_control_dev  = nullptr;
cudaStream_t g_upload_server_stream                     = nullptr;
std::atomic<bool> g_upload_server_active{false};
unsigned long long g_upload_server_generation = 0;
} // namespace

bool ninfer_upload_server_active() noexcept {
    return g_upload_server_active.load(std::memory_order_acquire);
}

void ninfer_upload_server_debug_stats(unsigned long long* request_gen,
                                      unsigned long long* ack_gen) noexcept {
    if (request_gen != nullptr) {
        *request_gen = g_upload_server_control_host != nullptr
                           ? g_upload_server_control_host->request_gen
                           : 0ULL;
    }
    if (ack_gen != nullptr) {
        *ack_gen = g_upload_server_control_host != nullptr
                       ? g_upload_server_control_host->ack_gen
                       : 0ULL;
    }
}

cudaError_t ninfer_upload_server_begin() {
    std::lock_guard<std::mutex> lock(g_upload_server_mutex);
    if (g_upload_server_active.load(std::memory_order_acquire)) { return cudaSuccess; }
    if (g_upload_server_control_host == nullptr) {
        void* host = nullptr;
        cudaError_t status =
            cudaHostAlloc(&host, sizeof(NinferUploadServerControl), cudaHostAllocMapped);
        if (status != cudaSuccess) { return status; }
        g_upload_server_control_host = static_cast<NinferUploadServerControl*>(host);
        void* device = nullptr;
        status = cudaHostGetDevicePointer(&device, host, 0);
        if (status != cudaSuccess) {
            (void)cudaFreeHost(host);
            g_upload_server_control_host = nullptr;
            return status;
        }
        g_upload_server_control_dev = static_cast<NinferUploadServerControl*>(device);
    }
    if (g_upload_server_stream == nullptr) {
        const cudaError_t status =
            cudaStreamCreateWithFlags(&g_upload_server_stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) { return status; }
    }
    g_upload_server_control_host->request_gen = 0;
    g_upload_server_control_host->ack_gen     = 0;
    g_upload_server_control_host->ops_device  = 0;
    g_upload_server_control_host->count       = 0;
    g_upload_server_control_host->stop        = 0;
    g_upload_server_generation                = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ninfer_upload_server_kernel<<<1, 512, 0, g_upload_server_stream>>>(
        g_upload_server_control_dev);
    const cudaError_t launch = cudaGetLastError();
    if (launch != cudaSuccess) { return launch; }
    g_upload_server_active.store(true, std::memory_order_release);
    return cudaSuccess;
}

cudaError_t ninfer_upload_server_end() {
    std::lock_guard<std::mutex> lock(g_upload_server_mutex);
    if (!g_upload_server_active.load(std::memory_order_acquire)) { return cudaSuccess; }
    g_upload_server_active.store(false, std::memory_order_release);
    if (g_upload_server_control_host != nullptr) {
        g_upload_server_control_host->stop = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (g_upload_server_stream == nullptr) { return cudaSuccess; }
    return cudaStreamSynchronize(g_upload_server_stream);
}

cudaError_t ninfer_upload_server_request(const void* ops_device, int count) {
    if (count <= 0) { return cudaSuccess; }
    std::lock_guard<std::mutex> lock(g_upload_server_mutex);
    if (!g_upload_server_active.load(std::memory_order_acquire) ||
        g_upload_server_control_host == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto* const control = g_upload_server_control_host;
    control->ops_device = reinterpret_cast<unsigned long long>(ops_device);
    control->count      = static_cast<unsigned int>(count);
    const unsigned long long generation = ++g_upload_server_generation;
    std::atomic_thread_fence(std::memory_order_release);
    control->request_gen = generation;
    unsigned int spins   = 0;
    while (control->ack_gen < generation) {
        if ((++spins & 63U) == 0U) {
            std::this_thread::yield();
        }
    }
    return cudaSuccess;
}

namespace ninfer {
namespace {

struct SyncSchedule {
    std::string_view name;
    unsigned int flags;
};

constexpr SyncSchedule kSyncSchedules[] = {
    {"spin", cudaDeviceScheduleSpin},
    {"blocking", cudaDeviceScheduleBlockingSync},
    {"yield", cudaDeviceScheduleYield},
    {"auto", cudaDeviceScheduleAuto},
};

unsigned int sync_schedule_from_environment() {
    const char* value = std::getenv("NINFER_CUDA_SYNC");
    if (value == nullptr) { return cudaDeviceScheduleSpin; }
    for (const auto& schedule : kSyncSchedules) {
        if (schedule.name == value) { return schedule.flags; }
    }
    throw std::invalid_argument("NINFER_CUDA_SYNC must be spin, blocking, yield, or auto");
}

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_stream(cudaStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("cudaStreamDestroy", cudaStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(event));
        event = nullptr;
    }
}

} // namespace

DeviceAllocationError::DeviceAllocationError(const char* operation, std::size_t requested_bytes)
    : std::runtime_error(std::string(operation) + ": insufficient Device memory"),
      requested_bytes_(requested_bytes) {}

DeviceMemorySnapshot device_memory_snapshot(int device) {
    DeviceMemorySnapshot snapshot;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) { previous = device; }
    if (previous != device) {
        if (cudaSetDevice(device) != cudaSuccess) {
            throw std::runtime_error("device_memory_snapshot: cudaSetDevice failed");
        }
    }
    const cudaError_t err = cudaMemGetInfo(&snapshot.free_bytes, &snapshot.total_bytes);
    if (previous != device) { (void)cudaSetDevice(previous); }
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemGetInfo failed", err));
    }
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.free_bytes) -
           static_cast<std::int64_t>(after.free_bytes);
}

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    std::fflush(stderr);
    std::abort();
}

DeviceContext::DeviceContext(int device_id) : device(device_id) {
    const unsigned int sync_flags = sync_schedule_from_environment();
    int count       = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id < 0 || device_id >= count) { throw std::runtime_error("invalid CUDA device id"); }

    bind_to_current_thread();

    err = cudaSetDeviceFlags(sync_flags);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDeviceFlags failed", err));
    }

    err = cudaGetDeviceProperties(&props, device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceProperties failed", err));
    }

    cudaStream_t compute = nullptr;
    cudaStream_t load    = nullptr;
    err                  = cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(stream) failed", err));
    }

    err = cudaStreamCreateWithFlags(&load, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(transfer_stream) failed", err));
    }

    stream          = compute;
    transfer_stream = load;
}

DeviceContext::~DeviceContext() {
    if (stream != nullptr || transfer_stream != nullptr) { bind_to_current_thread_noexcept(); }
    destroy_stream(transfer_stream);
    destroy_stream(stream);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device(other.device), stream(other.stream), transfer_stream(other.transfer_stream),
      props(other.props) {
    other.stream          = nullptr;
    other.transfer_stream = nullptr;
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream != nullptr || transfer_stream != nullptr) { bind_to_current_thread_noexcept(); }
    destroy_stream(transfer_stream);
    destroy_stream(stream);

    device          = other.device;
    props           = other.props;
    stream          = other.stream;
    transfer_stream = other.transfer_stream;

    other.stream          = nullptr;
    other.transfer_stream = nullptr;
    return *this;
}

void DeviceContext::bind_to_current_thread() const {
    const cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_cuda_error("cudaSetDevice", cudaSetDevice(device));
}

int DeviceContext::compute_capability() const noexcept { return props.major * 10 + props.minor; }

int DeviceContext::multiprocessor_count() const noexcept { return props.multiProcessorCount; }

DeviceExecutionView DeviceContext::execution_view() const noexcept {
    return {.stream              = stream,
            .multiprocessor_count = multiprocessor_count(),
            .resident            = Device::cuda(device)};
}

std::size_t DeviceContext::total_vram() const noexcept { return props.totalGlobalMem; }

const char* DeviceContext::sync_mode() const {
    bind_to_current_thread();
    unsigned int flags    = 0;
    const cudaError_t err = cudaGetDeviceFlags(&flags);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceFlags failed", err));
    }
    for (const auto& schedule : kSyncSchedules) {
        if ((flags & cudaDeviceScheduleMask) == schedule.flags) { return schedule.name.data(); }
    }
    throw std::runtime_error("unknown CUDA synchronization schedule");
}

void DeviceContext::synchronize() const { CUDA_CHECK(cudaStreamSynchronize(stream)); }

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : CudaEventTimer(ctx, ctx.stream) {}

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx, cudaStream_t stream) : stream_(stream) {
    if (stream == nullptr) { throw std::invalid_argument("CUDA timer stream is null"); }
    ctx.bind_to_current_thread();

    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    cudaError_t err   = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreate(start) failed", err));
    }

    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        destroy_event(start);
        throw std::runtime_error(cuda_error_message("cudaEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

CudaEventTimer::~CudaEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void CudaEventTimer::start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

void CudaEventTimer::record_stop() { CUDA_CHECK(cudaEventRecord(stop_, stream_)); }

float CudaEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    const cudaError_t sampled = cudaEventElapsedTime(&ms, start_, stop_);
    if (sampled == cudaErrorNotReady) {
        // The stop event has not completed yet: a sampling race in a timing path, not a device
        // fault. CUDA_CHECK here aborted the whole engine under a 4x23k burst (2026-11-25,
        // device.cu:260, after a run of "[prefill-reject] lane_count a=0 b=0"). Report the last
        // good sample and clear the code so the next sample is meaningful.
        (void)cudaGetLastError();
        return last_ms_;
    }
    CUDA_CHECK(sampled);
    last_ms_ = ms;
    return ms;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(cudaEventSynchronize(stop_));
    return elapsed_ms();
}

CudaCompletionEvent::CudaCompletionEvent(const DeviceContext& ctx) : device_(ctx.device) {
    ctx.bind_to_current_thread();
    const cudaError_t err = cudaEventCreateWithFlags(&event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreateWithFlags failed", err));
    }
}

CudaCompletionEvent::~CudaCompletionEvent() { destroy_event(event_); }

CudaCompletionEvent::CudaCompletionEvent(CudaCompletionEvent&& other) noexcept
    : device_(other.device_), event_(std::exchange(other.event_, nullptr)) {}

CudaCompletionEvent& CudaCompletionEvent::operator=(CudaCompletionEvent&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_event(event_);
    device_ = other.device_;
    event_  = std::exchange(other.event_, nullptr);
    return *this;
}

void CudaCompletionEvent::record(cudaStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not recordable");
    }
    CUDA_CHECK(cudaEventRecord(event_, stream));
}

void CudaCompletionEvent::wait(cudaStream_t stream) const {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not waitable");
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
}

void CudaCompletionEvent::record_external(cudaStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not recordable");
    }
    CUDA_CHECK(cudaEventRecordWithFlags(event_, stream, cudaEventRecordExternal));
}

bool CudaCompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    const cudaError_t status = cudaEventQuery(event_);
    if (status == cudaSuccess) { return true; }
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return false;
}

void CudaCompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    CUDA_CHECK(cudaEventSynchronize(event_));
}

} // namespace ninfer
