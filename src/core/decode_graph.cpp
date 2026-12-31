#include "core/decode_graph.h"

extern "C" void ninfer_layer_gpu_report();
// core-only test binaries link decode_graph.cpp without the model runtime (text.cpp defines the
// real reporter). Give the linker a fallback so those tests do not need a hand-written stub.
#if defined(_MSC_VER)
extern "C" void ninfer_layer_gpu_report_fallback() {}
#pragma comment(linker, "/alternatename:ninfer_layer_gpu_report=ninfer_layer_gpu_report_fallback")
#elif defined(__GNUC__) || defined(__clang__)
extern "C" __attribute__((weak)) void ninfer_layer_gpu_report() {}
#endif

#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

#include "core/device.h"
#include "core/nvtx.h"
#include "runtime/engine/host_arena_budget.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    try {
        body();
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        CUDA_CHECK(err);
    }

    graph_ = graph;
    // NINFER_DECODE_NODES (diagnostic): one decode step is captured as a graph, so the graph's node
    // count is the exact number of launches the host would otherwise submit per token - the number
    // that decides whether a step is submission bound. Printed once per process.
    static const bool report_nodes = std::getenv("NINFER_DECODE_NODES") != nullptr;
    static bool nodes_shown = false;
    if (report_nodes && !nodes_shown) {
        nodes_shown = true;
        std::size_t count = 0;
        if (cudaGraphGetNodes(graph_, nullptr, &count) == cudaSuccess && count > 0) {
            std::vector<cudaGraphNode_t> nodes(count);
            if (cudaGraphGetNodes(graph_, nodes.data(), &count) == cudaSuccess) {
                std::size_t kernels = 0, memsets = 0, memcpys = 0, other = 0;
                for (const auto& node : nodes) {
                    cudaGraphNodeType type{};
                    if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
                        ++other;
                        continue;
                    }
                    switch (type) {
                    case cudaGraphNodeTypeKernel: ++kernels; break;
                    case cudaGraphNodeTypeMemset: ++memsets; break;
                    case cudaGraphNodeTypeMemcpy: ++memcpys; break;
                    default: ++other; break;
                    }
                }
                std::fprintf(stderr,
                             "[decode-nodes] nodes=%zu kernel=%zu memset=%zu memcpy=%zu other=%zu\n",
                             count, kernels, memsets, memcpys, other);
                if (std::getenv("NINFER_DECODE_NODES_MEMSET") != nullptr) {
                    std::map<std::size_t, std::size_t> by_size;
                    for (const auto& node : nodes) {
                        cudaGraphNodeType type{};
                        if (cudaGraphNodeGetType(node, &type) != cudaSuccess ||
                            type != cudaGraphNodeTypeMemset) {
                            continue;
                        }
                        cudaMemsetParams params{};
                        if (cudaGraphMemsetNodeGetParams(node, &params) != cudaSuccess) {
                            continue;
                        }
                        const std::size_t bytes = params.width * params.height * params.elementSize;
                        ++by_size[bytes];
                    }
                    for (const auto& [bytes, n] : by_size) {
                        std::fprintf(stderr, "[decode-nodes] memset %8zu bytes x %zu\n", bytes, n);
                    }
                    std::fflush(stderr);
                }
                // Per-family inventory: the same node count grouped by kernel name, so the fusion
                // target is read off the graph instead of inferred from a profiler.
                std::map<std::string, std::size_t> families;
                for (const auto& node : nodes) {
                    cudaGraphNodeType type{};
                    if (cudaGraphNodeGetType(node, &type) != cudaSuccess ||
                        type != cudaGraphNodeTypeKernel) {
                        continue;
                    }
                    cudaKernelNodeParams params{};
                    if (cudaGraphKernelNodeGetParams(node, &params) != cudaSuccess) { continue; }
                    const char* name = "<unnamed>";
                    (void)cudaFuncGetName(&name, params.func);
                    std::string key(name);
                    const auto cut = key.find('(');
                    if (cut != std::string::npos) { key.resize(cut); }
                    if (std::getenv("NINFER_DECODE_NODES_FULL") == nullptr &&
                        key.size() > 72) {
                        key.resize(72);
                    }
                    ++families[key];
                }
                std::vector<std::pair<std::string, std::size_t>> ranked(families.begin(),
                                                                        families.end());
                std::sort(ranked.begin(), ranked.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
                for (std::size_t i = 0; i < ranked.size() && i < 18; ++i) {
                    std::fprintf(stderr, "[decode-nodes] %5zu  %s\n", ranked[i].second,
                                 ranked[i].first.c_str());
                }
                std::fflush(stderr);
            }
        }
    }
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept { destroy_graph(graph_); }

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

#if defined(_WIN32)
    // task-36 / Strata #8817: on Windows WDDM CUDA, instantiating a new graph with <192 MiB free
    // can push the driver into page-out / nvlddmkm Event 153. Give the caller one chance to
    // evict older graph families (ProgramImpl in graphs.cpp) before the instantiate call. The
    // hook is a scoped thread-local set by graphs.cpp so decode_graph.h keeps its ABI/signature.
    const auto admission = ninfer::runtime::wddm_graph_admission_gate;
    if (admission != nullptr) {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            if (ninfer::runtime::wddm_graph_needs_eviction(
                    static_cast<std::uint64_t>(free_bytes), true)) {
                std::fprintf(stderr,
                             "[graph] wddm admission: free=%llu MiB < %llu MiB; evicting older "
                             "graphs before instantiate\n",
                             static_cast<unsigned long long>(free_bytes >> 20),
                             static_cast<unsigned long long>(
                                 ninfer::runtime::kWddmGraphEvictFloorBytes >> 20));
                std::fflush(stderr);
                const bool evicted =
                    admission(ninfer::runtime::wddm_graph_admission_context,
                              static_cast<std::uint64_t>(free_bytes));
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                    std::fprintf(stderr,
                                 "[graph] wddm admission: evicted=%d free=%llu MiB after eviction\n",
                                 evicted ? 1 : 0,
                                 static_cast<unsigned long long>(free_bytes >> 20));
                } else {
                    (void)cudaGetLastError();
                }
                std::fflush(stderr);
            }
        } else {
            (void)cudaGetLastError();
        }
    }
#endif

    cudaGraphExec_t exec  = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, definition.graph_, 0);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        CUDA_CHECK(err);
    }
    exec_ = exec;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            const char* func_name = "<none>";
            cudaGraphNodeType node_type = cudaGraphNodeTypeEmpty;
            if (result.errorNode != nullptr) {
                (void)cudaGraphNodeGetType(result.errorNode, &node_type);
                if (node_type == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeParams params{};
                    if (cudaGraphKernelNodeGetParams(result.errorNode, &params) == cudaSuccess) {
                        const char* name = nullptr;
                        if (cudaFuncGetName(&name, params.func) == cudaSuccess && name != nullptr) {
                            func_name = name;
                        }
                    }
                }
            }
            std::fprintf(stderr,
                         "[graph-update] failed err=%s result=%d node_type=%d func=%s\n",
                         cudaGetErrorName(err), static_cast<int>(result.result),
                         static_cast<int>(node_type), func_name);
            std::fflush(stderr);
        }
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphUpload(exec_, stream));
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    static const bool time_graph = std::getenv("NINFER_DECODE_GPU_GRAPH") != nullptr;
    static bool launch_seen = false;
    if (!launch_seen) {
        launch_seen = true;
        std::fprintf(stderr, "[decode-gpu] first launch env=%d\n", time_graph ? 1 : 0);
        std::fflush(stderr);
    }
    static cudaEvent_t tg_begin = nullptr, tg_end = nullptr;
    static double tg_sum = 0.0;
    static std::uint64_t tg_steps = 0;
    if (time_graph) {
        if (tg_begin == nullptr) {
            (void)cudaEventCreate(&tg_begin);
            (void)cudaEventCreate(&tg_end);
        }
        (void)cudaEventRecord(tg_begin, stream);
    }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    if (time_graph) {
        (void)cudaEventRecord(tg_end, stream);
        (void)cudaEventSynchronize(tg_end);
        float ms = 0.0F;
        (void)cudaEventElapsedTime(&ms, tg_begin, tg_end);
        tg_sum += ms;
        ++tg_steps;
        if (tg_steps == 24) { ninfer_layer_gpu_report(); }
        if (tg_steps % 16 == 0) {
            std::fprintf(stderr, "[decode-gpu] steps=%llu mean=%.3f ms\n",
                         static_cast<unsigned long long>(tg_steps), tg_sum / double(tg_steps));
            std::fflush(stderr);
        }
    }
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

} // namespace ninfer
